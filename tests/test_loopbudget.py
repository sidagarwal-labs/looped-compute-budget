from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import gc
import io
import json
import math
from pathlib import Path
import random
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.parse
import urllib.request

import torch

from loopbudget import dashboard
from loopbudget import ensemble
from loopbudget import factory
from loopbudget import isoflop
from loopbudget import pointer
from loopbudget import scout
from loopbudget.analysis import (arm_scores, best_loops, compare_arms, evaluate_hypotheses,
                                 final_scores, loop_slope, onset_steps, select_learning_rates,
                                 select_onset_rates)
from loopbudget.cli import main
from loopbudget.explore import faithfulness, implied_answer
from loopbudget.data import (IGNORE, VOCAB, Problem, cascade_probabilities, encode,
                             evaluation_set, input_length, output_text, sample_train,
                             sample_with_cascade, split_of, to_tensors, training_pool)
from loopbudget.model import LoopedTransformer, exact_match, generate, loss_for
from loopbudget.report import collect, table
from loopbudget import scaling as synthesis
from loopbudget import train as training
from loopbudget.train import (DivergedError, TrainConfig, initial_state, learning_rate, sweep,
                              training_flops)
from scripts import run_experiment_9 as scaling


class ScalingStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_cells_match_flops_to_within_one_update_and_pools_keep_the_same_updates(self) -> None:
        plan = scaling.study_plan()
        for cell in plan["cells"]:
            config = TrainConfig(**cell["config"])
            shortfall = cell["target_flops"] - training_flops(config)
            self.assertGreaterEqual(shortfall, 0)
            self.assertLess(shortfall, training_flops(config) / config.steps)
        online, small, large = [TrainConfig(**c["config"]) for c in plan["cells"][-3:]]
        self.assertEqual(replace(small, train_pool_size=0), online)
        self.assertEqual(replace(large, train_pool_size=0), online)
        self.assertLess(online.steps, TrainConfig(**plan["cells"][4]["config"]).steps)

    def test_paired_decisions_exclude_degenerate_buckets_and_do_not_hide_large_gaps(self) -> None:
        baseline = {seed: {0: 100.0, 2: 100.0, 3: 50.0} for seed in range(5)}
        self.assertEqual(scaling.compare_cells(baseline, baseline, [2])["verdict"], "uninformative")
        floor = {seed: {0: 100.0, 2: 0.0, 3: 50.0} for seed in range(5)}
        self.assertEqual(scaling.compare_cells(baseline, floor, [2])["verdict"], "supported")
        with self.assertRaisesRegex(ValueError, "same confirmation seeds"):
            scaling.compare_cells(baseline, {0: baseline[0]}, [2])
        self.assertEqual(scaling.pick_rate({0.003: [20, 40, 60], 0.001: [40, 40, 40]}), 0.001)

    def test_resume_rejects_changed_plan_config_budget_and_test_sample(self) -> None:
        plan = scaling.study_plan(smoke=True)
        config = scaling.run_config(plan["cells"][0], 0.001, 201)
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frozen = root / "plan.json"
            scaling.freeze(frozen, plan)
            scaling.freeze(frozen, plan)
            with self.assertRaisesRegex(ValueError, "frozen study"):
                scaling.freeze(frozen, {**plan, "test_seed": 1})
            run = root / "run"
            metrics = training.train(config, run, cpu, lambda _: None)
            source = metrics["environment"]
            scaling.read_record(run, config, source)
            with self.assertRaisesRegex(ValueError, "Config or provenance"):
                scaling.read_record(run, replace(config, batch_size=8), source)
            changed = {**metrics, "sampled_examples": 1}
            training.write_json(run / "metrics.json", changed)
            with self.assertRaisesRegex(ValueError, "Incomplete training budget"):
                scaling.read_record(run, config, source)
            training.write_json(run / "metrics.json", {**metrics, "checkpoint_sha256": "0" * 64})
            with self.assertRaisesRegex(ValueError, "Changed checkpoint"):
                scaling.read_record(run, config, source)
            training.evaluate_run(run, "test", cpu, plan["test_per_bucket"], eval_seed=1)
            with self.assertRaisesRegex(ValueError, "Test evaluation"):
                scaling.test_score(run, config, plan)


class DataTests(unittest.TestCase):
    def test_pointer_queries_never_cross_graph_splits_or_reveal_the_endpoint(self) -> None:
        rng = random.Random(52)
        train = {pointer.sample(rng).successors for _ in range(100)}
        reserved = []
        for split in ("validation", "test"):
            buckets = pointer.evaluation(split, 12, 901)
            graphs = set()
            for hops, walks in buckets.items():
                for walk in walks:
                    self.assertNotIn(walk.successors, graphs)
                    self.assertEqual(pointer.split_of(walk.successors), split)
                    self.assertEqual(len(walk.prompt()), pointer.PROMPT)
                    self.assertEqual(len(set([walk.start, *walk.path()])), hops + 1)
                    graphs.add(walk.successors)
            reserved.append(graphs)
        self.assertTrue(train.isdisjoint(reserved[0] | reserved[1]))
        self.assertTrue(reserved[0].isdisjoint(reserved[1]))
        walk = pointer.Walk(tuple(range(1, 32)) + (0,), 30, 4)
        self.assertEqual(walk.path(), [31, 0, 1, 2])
        cpu = torch.device("cpu")
        direct, final = pointer.tensors([walk], cpu, False)
        trace, targets = pointer.tensors([walk], cpu, True)
        self.assertEqual(direct.tolist(), [walk.prompt()])
        self.assertEqual(final[final != IGNORE].tolist(), [2])
        self.assertEqual(trace[0, pointer.PROMPT:pointer.PROMPT + 3].tolist(), [31, 0, 1])
        self.assertEqual(targets[targets != IGNORE].tolist(), walk.path())
        self.assertTrue((targets[0, :pointer.PROMPT - 1] == IGNORE).all())

    def test_pointer_version_two_restricts_hops_without_changing_the_graph_stream(self) -> None:
        self.assertIs(pointer.task(), pointer.V1)
        spec = pointer.task(16, 8)
        self.assertEqual((spec.hops, spec.vocab_size, spec.prompt), (tuple(range(1, 9)), 24, 18))
        for nodes, max_hop in ((16, 9), (3, 1), (63, 2), (16, 1)):
            with self.assertRaises(ValueError):
                pointer.task(nodes, max_hop)
        free, limited = random.Random(5), random.Random(5)
        for _ in range(20):
            a, b = pointer.sample(free, spec=spec), pointer.sample(limited, spec=spec, max_hop=2)
            self.assertEqual((a.successors, a.start), (b.successors, b.start))
            self.assertIn(b.hops, (1, 2))
        probe = pointer.probe(spec, 3)
        self.assertEqual(len(probe), pointer.PROBE_SIZE)
        self.assertTrue(all(w.hops == 3 and pointer.split_of(w.successors) == "train" for w in probe))

    def test_trace_scores_its_own_predicted_prefix_not_the_teacher_path(self) -> None:
        walk = pointer.Walk(tuple(range(1, 32)) + (0,), 0, 2)
        model = mock.Mock()

        def predict(tokens, loops):
            logits = torch.zeros(1, tokens.shape[1], pointer.VOCAB_SIZE)
            # A wrong first hop would be hidden by teacher forcing the next one.
            logits[0, -1, 9 if tokens.shape[1] == pointer.PROMPT else int(tokens[0, -1]) + 1] = 1
            return logits

        model.side_effect = predict
        scores = pointer.score(model, {2: (walk,)}, torch.device("cpu"), trace=True)
        self.assertEqual(scores["buckets"]["2"]["correct"], 0)
        self.assertEqual(model.call_args.args[0][0, -1].item(), 9)

    def test_fixed_width_answers_and_cascade_labels(self) -> None:
        cases = [(4999, 5001, "4999+5001=", "10000~", 3),
                 (1234, 8765, "1234+8765=", "09999~", 4),
                 (5555, 5555, "5555+5555=", "11110~", 0),
                 (7, 2, "0007+0002=", "00009~", 1)]
        for a, b, prompt, answer, cascade in cases:
            problem = Problem(a, b, 4)
            self.assertEqual((problem.prompt, problem.answer, problem.cascade),
                             (prompt, answer, cascade))

    def test_ripple_counts_columns_a_carry_passes_through(self) -> None:
        self.assertEqual([Problem(a, b, 4).ripple for a, b in
                          [(4999, 5001), (1234, 8765), (5, 5), (95, 5), (1909, 1), (1990, 10)]],
                         [3, 0, 0, 1, 0, 1])
        problems = [Problem(a, b, 3) for a in range(1000) for b in range(0, 1000, 7)]
        self.assertTrue(all(p.ripple <= p.cascade and p.ripple < 3 for p in problems))

    def test_cascade_probabilities_and_sampler_match_exhaustive_enumeration(self) -> None:
        counts = Counter(Problem(a, b, 2).cascade for a in range(100) for b in range(100))
        for cascade, probability in enumerate(cascade_probabilities(2)):
            self.assertAlmostEqual(probability, counts[cascade] / 10_000)
        rng = random.Random(0)
        sampled = [sample_with_cascade(rng, 2, 2) for _ in range(3000)]
        self.assertTrue(all(problem.cascade == 2 for problem in sampled))
        self.assertEqual(len({(p.a, p.b) for p in sampled}), counts[2])

    def test_splits_are_symmetric_disjoint_and_kept_out_of_training(self) -> None:
        self.assertEqual(split_of(1234, 8765, 4), split_of(8765, 1234, 4))
        sets = {split: evaluation_set(split, 4, 40) for split in ("validation", "test")}
        self.assertEqual(sets["validation"], evaluation_set("validation", 4, 40))
        keys = {}
        for split, buckets in sets.items():
            self.assertEqual(sorted(buckets), [0, 1, 2, 3, 4])
            for cascade, problems in buckets.items():
                self.assertTrue(all(p.cascade == cascade and split_of(p.a, p.b, 4) == split
                                    for p in problems))
            keys[split] = {(min(p.a, p.b), max(p.a, p.b))
                           for problems in buckets.values() for p in problems}
            self.assertEqual(len(keys[split]), 5 * 40)
        self.assertTrue(keys["validation"].isdisjoint(keys["test"]))
        self.assertNotEqual(evaluation_set("test", 4, 20, 20261208),
                            evaluation_set("test", 4, 20, 20261209))
        rng = random.Random(1)
        self.assertTrue(all(split_of(p.a, p.b, 4) == "train"
                            for p in (sample_train(rng, 4) for _ in range(2000))))

    def test_repeated_evaluations_reuse_problems_without_leaking_bucket_mutations(self) -> None:
        first = evaluation_set("test", 8, 10, 333)
        original = list(first[3])
        first[3].clear()
        del first[0]
        with mock.patch("loopbudget.data.sample_with_cascade", side_effect=AssertionError("resampled")):
            again = evaluation_set("test", 8, 10, 333)
        self.assertEqual(again[3], original)
        self.assertEqual(len(again[0]), 10)
        self.assertNotEqual(evaluation_set("validation", 8, 10, 333)[3], original)
        self.assertEqual(evaluation_set("test", 8, 5, 333)[0], again[0][:5])

    def test_cascade_holdout_is_opt_in_and_leaves_default_runs_unchanged(self) -> None:
        default = TrainConfig()
        self.assertIsNone(default.max_cascade)
        self.assertEqual(training.run_name(default), "b2-l1-B24000-lr0.001-s0")
        first, second = random.Random(3), random.Random(3)
        self.assertEqual([sample_train(first, 4, default.max_cascade) for _ in range(500)],
                         [sample_train(second, 4) for _ in range(500)])
        held_out = replace(default, train_max_cascade=1)
        self.assertEqual(training.run_name(held_out), "b2-l1-B24000-lr0.001-s0-c1")
        rng = random.Random(4)
        sampled = [sample_train(rng, 4, held_out.max_cascade) for _ in range(3000)]
        self.assertEqual({p.cascade for p in sampled}, {0, 1})

    def test_only_answer_tokens_are_targets(self) -> None:
        problem = Problem(47, 58, 2)
        inputs, targets = to_tensors([problem], torch.device("cpu"))
        self.assertEqual(inputs[0].tolist(), encode(problem.prompt + problem.answer)[:-1])
        self.assertEqual(targets[0][targets[0] != IGNORE].tolist(), encode(problem.answer))

    def test_training_pools_are_nested_unique_and_exclude_held_out_pairs(self) -> None:
        small = training_pool(3, 32, 10, max_cascade=1)
        large = training_pool(3, 128, 10, max_cascade=1)
        self.assertEqual(small, large[:32])
        self.assertNotEqual(small, training_pool(3, 32, 11, max_cascade=1))
        pairs = {(min(p.a, p.b), max(p.a, p.b)) for p in large}
        self.assertEqual(len(pairs), 128)
        self.assertTrue(all(split_of(p.a, p.b, 3) == "train" and p.cascade <= 1 for p in large))
        with self.assertRaisesRegex(ValueError, "Found only"):
            training_pool(1, 55, 0)

    def test_answer_formats(self) -> None:
        expected = {"plain": ("10000~", "105~"), "reversed": ("00001~", "501~"),
                    "carries": ("1111=10000~", "11=105~")}
        for answer_format, (four, two) in expected.items():
            self.assertEqual(output_text(Problem(4999, 5001, 4), answer_format), four)
            self.assertEqual(output_text(Problem(47, 58, 2), answer_format), two)
            _, targets = to_tensors([Problem(47, 58, 2)], torch.device("cpu"), answer_format)
            self.assertEqual(targets[0][targets[0] != IGNORE].tolist(), encode(two))
        self.assertEqual(Problem(1909, 1, 4).carries, "1000")
        self.assertEqual([input_length(4, f) for f in ("plain", "reversed", "carries")],
                         [15, 15, 20])


class ModelAndTrainingTests(unittest.TestCase):
    def test_hop_frontier_adds_one_hop_per_passed_probe(self) -> None:
        config = TrainConfig(digits=0, answer_format="pointer", pointer_nodes=8, pointer_max_hop=4,
                             hop_frontier=2, width=16, heads=2, blocks=1, budget=10, batch_size=4,
                             evaluations=2, eval_per_bucket=4)
        batches = []

        def capture(walks, *args):
            batches.append([w.hops for w in walks])
            return tensors(walks, *args)

        tensors = pointer.tensors
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(pointer, "FRONTIER_TARGET", 0.0), \
                mock.patch.object(pointer, "tensors", side_effect=capture):
            result = training.train(config, Path(temp) / training.run_name(config), torch.device("cpu"),
                                    lambda _: None)
        self.assertEqual([(x["step"], x["hop"]) for x in result["frontier"]], [(0, 1), (2, 2), (4, 3), (6, 4)])
        for step, hops in enumerate(batches, 1):
            self.assertLessEqual(max(hops), min(4, 1 + (step - 1) // 2))
        self.assertEqual(result["config"]["hop_frontier"], 2)
        self.assertNotIn("hop_frontier", replace(config, hop_frontier=0).as_dict())
        for args in ({"pointer_max_hop": 0}, {"hop_frontier": -1}):
            with self.assertRaises(ValueError):
                replace(config, **args)
        with self.assertRaises(ValueError):
            TrainConfig(hop_frontier=5)
    def test_targeted_percentages_preserve_batch_stream_and_report_measured_exposure(self) -> None:
        base = TrainConfig(width=16, heads=2, blocks=2, budget=50, batch_size=8, evaluations=2,
                           eval_per_bucket=4)
        batches = []

        def capture(problems, device, answer_format):
            batches.append(problems)
            return to_tensors(problems, device, answer_format)

        with tempfile.TemporaryDirectory() as temp, mock.patch.object(training, "to_tensors", side_effect=capture):
            for dose in (0, 1, 5, 25):
                config = replace(base, hard_percent=dose)
                result = training.train(config, Path(temp) / training.run_name(config), torch.device("cpu"),
                                        lambda _: None)
                self.assertEqual(result["reserved_draws"], dose * 2)
                seen = batches[-base.steps:]
                for i, batch in enumerate(seen, 1):
                    count = i * 8 * dose // 100 - (i - 1) * 8 * dose // 100
                    self.assertEqual(batch[:8-count], batches[i-1][:8-count])
                    self.assertTrue(all(2 <= x.cascade < 4 and split_of(x.a, x.b, 4) == "train"
                                        for x in batch[8-count:]))
                counts = Counter(str(x.cascade) for batch in seen for x in batch)
                self.assertEqual(result["training_cascades"], {str(k): counts[str(k)] for k in range(5)})
            self.assertEqual(len(table(collect(Path(temp), "validation")).splitlines()), 6)
        for args in ({"hard_percent": 2}, {"hard_percent": 1, "hard_mix": True},
                     {"hard_percent": 1, "train_pool_size": 64}, {"answer_format": "trace"},
                     {"digits": 0, "answer_format": "pointer", "hard_percent": 25}):
            with self.assertRaises(ValueError):
                replace(base, **args)

    def test_placement_changes_only_the_order_of_eight_applications(self) -> None:
        base = TrainConfig(width=16, heads=2, blocks=4, loops=2, budget=192)
        cpu = torch.device("cpu")
        tokens = torch.tensor([[1, 2, 3]])
        control, _ = initial_state(base, cpu)
        for placement, sequence in [("early", "ABABABCD"), ("middle", "ABCBCBCD"),
                                    ("late", "ABCDCDCD"), ("whole", "ABCDABCD")]:
            config = replace(base, placement=placement, loops=2 if placement == "whole" else 3)
            model, _ = initial_state(config, cpu)
            self.assertEqual((config.steps, training_flops(config)), (24, training_flops(base)))
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(model.parameters(), control.parameters(), strict=True)))
            seen = []
            for name, block in zip("ABCD", model.blocks):
                block.register_forward_hook(lambda _m, _x, _y, name=name: seen.append(name))
            model(tokens).sum().backward()
            self.assertEqual("".join(seen), sequence)
            self.assertTrue(all(p.grad is not None for p in model.parameters()))
            seen.clear()
            torch.testing.assert_close(model(tokens, 1), control(tokens, 1))
            self.assertEqual("".join(seen), "ABCD")
        with self.assertRaisesRegex(ValueError, "multiple of four"):
            replace(base, blocks=2, placement="middle")

    def test_hard_mix_keeps_paired_examples_and_uses_only_training_cascades(self) -> None:
        base = TrainConfig(digits=4, blocks=4, placement="middle", loops=3, width=16, heads=2,
                           budget=64, batch_size=8, evaluations=2, eval_per_bucket=3)
        batches = []

        def capture(problems, device, answer_format):
            batches.append(problems)
            return to_tensors(problems, device, answer_format)

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(training, "to_tensors", side_effect=capture):
            cpu = torch.device("cpu")
            for config in (base, replace(base, hard_mix=True)):
                path = Path(directory) / training.run_name(config)
                result = training.train(config, path, cpu, lambda _: None)
                self.assertEqual(result["history"][-1]["block_steps"], config.budget)
                saved, model = training.load_run(path, cpu)
                self.assertEqual(saved, config)
                self.assertEqual(model.placement, "middle")
            self.assertEqual(len(batches), 2 * base.steps)
            for uniform, mixed in zip(batches[:base.steps], batches[base.steps:], strict=True):
                self.assertEqual(uniform[:6], mixed[:6])
                for p in mixed[6:]:
                    self.assertTrue(2 <= p.cascade < p.digits)
                    self.assertEqual(split_of(p.a, p.b, p.digits), "train")
            self.assertEqual(len(table(collect(Path(directory), "validation")).splitlines()), 4)
        with self.assertRaisesRegex(ValueError, "Hard mix"):
            replace(base, hard_mix=True, train_pool_size=5)

    def test_one_pass_exact_match_equals_greedy_generation(self) -> None:
        device = torch.device("cpu")
        for answer_format in ("plain", "carries"):
            with self.subTest(answer_format=answer_format):
                torch.manual_seed(0)
                model = LoopedTransformer(width=32, heads=2, blocks=1, loops=2)
                rng = random.Random(0)
                seen = [sample_train(rng, 2) for _ in range(8)]
                unseen = [sample_train(rng, 2) for _ in range(24)]
                inputs, targets = to_tensors(seen, device, answer_format)
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
                for _ in range(300):
                    optimizer.zero_grad(set_to_none=True)
                    loss_for(model, inputs, targets).backward()
                    optimizer.step()
                problems = seen + unseen
                outcomes = {}
                for loops in (2, 3):
                    outcomes[loops] = exact_match(model, problems, device, loops,
                                                  answer_format=answer_format)
                    greedy = [text == output_text(p, answer_format) for text, p in
                              zip(generate(model, problems, device, loops, answer_format),
                                  problems)]
                    self.assertEqual(outcomes[loops], greedy)
                self.assertTrue(any(outcomes[2]) and not all(outcomes[2]))

    def test_budget_buys_either_loops_or_steps_at_equal_compute(self) -> None:
        dense = TrainConfig(blocks=2, loops=1, budget=600, evaluations=1)
        looped = replace(dense, loops=3)
        written = replace(dense, answer_format="carries")
        self.assertEqual((dense.steps, looped.steps, written.steps), (300, 100, 225))
        self.assertAlmostEqual(training_flops(dense) / training_flops(looped), 1, delta=0.01)
        self.assertAlmostEqual(training_flops(dense) / training_flops(written), 1, delta=0.01)
        self.assertEqual(training.run_name(written), "b2-l1-B600-lr0.001-s0-carries")
        sizes = [sum(p.numel() for p in LoopedTransformer(128, 4, 2, loops).parameters())
                 for loops in (1, 3)]
        self.assertEqual(sizes[0], sizes[1])
        with self.assertRaises(ValueError):
            replace(dense, loops=4, budget=601)
        with self.assertRaises(ValueError):
            replace(written, budget=601)

    def test_learning_rate_warms_up_then_decays_to_final_fraction(self) -> None:
        config = TrainConfig(budget=200, blocks=2, loops=1, warmup=0.1, lr=1e-3, final_lr=0.1)
        self.assertAlmostEqual(learning_rate(config, 1), 1e-4)
        self.assertAlmostEqual(learning_rate(config, 10), 1e-3)
        self.assertAlmostEqual(learning_rate(config, 100), 1e-4)

    def test_init_seed_sets_weights_and_data_seed_sets_batches(self) -> None:
        device = torch.device("cpu")
        config = TrainConfig(width=32, heads=2, blocks=1)

        def state(changed: TrainConfig) -> tuple[torch.Tensor, list[Problem]]:
            model, rng = initial_state(changed, device)
            weights = torch.cat([p.detach().flatten() for p in model.parameters()])
            return weights, [sample_train(rng, 4) for _ in range(4)]

        weights, batch = state(config)
        new_data = state(replace(config, data_seed=1))
        new_init = state(replace(config, init_seed=1))
        self.assertTrue(torch.equal(weights, new_data[0]))
        self.assertNotEqual(batch, new_data[1])
        self.assertFalse(torch.equal(weights, new_init[0]))
        self.assertEqual(batch, new_init[1])

    def test_sweep_skips_finished_runs_and_reports_both_splits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory) / "runs"
            sweep = ["sweep", "--output", str(runs), "--blocks", "1", "--loops", "1", "2",
                     "--budgets", "8", "--digits", "3", "--width", "16", "--heads", "2",
                     "--batch-size", "4", "--evaluations", "2", "--eval-per-bucket", "5",
                     "--device", "cpu"]
            with redirect_stdout(io.StringIO()):
                main(sweep)
            log = Path(directory) / "sweep-pipeline.log"
            with redirect_stdout(io.StringIO()) as second:
                main(sweep + ["--log", str(log)])
            self.assertEqual(second.getvalue().count("skip finished"), 2)
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            self.assertRegex(lines[-1], r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d Done: 2 runs in ")
            self.assertEqual(dashboard.pipeline_summary(log, datetime.now())["status"], "done")
            with redirect_stdout(io.StringIO()):
                main(["evaluate", "--runs", str(runs), "--split", "test", "--per-bucket", "5",
                      "--eval-seed", "20261209", "--device", "cpu"])
            evaluated = json.loads((runs / "b1-l1-B8-lr0.001-s0-w16-h2-n3" / "eval-test.json")
                                   .read_text(encoding="utf-8"))
            self.assertEqual(evaluated["eval_seed"], 20261209)
            with redirect_stdout(io.StringIO()):
                main(["evaluate", "--runs", str(runs), "--split", "test", "--per-bucket", "5",
                      "--loops", "1", "3", "--device", "cpu"])
            with redirect_stdout(io.StringIO()) as printed:
                main(["explore", "--runs", str(runs), "--split", "test"])
            self.assertIn("| c3 r0 (n=5) |", printed.getvalue())
            self.assertIn("| 8 | 1x2 | ", printed.getvalue())
            self.assertIn("| 1 loops | 3 loops |", printed.getvalue())
            self.assertIn("| Seeds reaching | Optimizer steps |", printed.getvalue())
            for split in ("validation", "test"):
                csv_path, plot_path = Path(directory) / f"{split}.csv", Path(directory) / f"{split}.png"
                curves_path = Path(directory) / f"{split}-curves.png"
                with redirect_stdout(io.StringIO()) as printed:
                    main(["summarize", "--runs", str(runs), "--split", split,
                          "--csv", str(csv_path), "--plot", str(plot_path),
                          "--curves", str(curves_path)])
                self.assertIn("| 8 | 1 x 2 | 2 |", printed.getvalue())
                self.assertEqual(len(csv_path.read_text().splitlines()), 1 + 2 * 4)
                self.assertGreater(plot_path.stat().st_size, 0)
                self.assertGreater(curves_path.stat().st_size, 0)

    def test_diverged_run_is_recorded_skipped_and_scored_zero(self) -> None:
        base = TrainConfig(digits=3, width=16, heads=2, blocks=1, batch_size=4, evaluations=1,
                           eval_per_bucket=5)
        real_train = training.train

        def diverge_when_looped(config, output, device, log):
            if config.loops == 2:
                output.mkdir(parents=True)
                raise DivergedError("Non-finite training loss by step 2")
            return real_train(config, output, device, log)

        with tempfile.TemporaryDirectory() as directory:
            runs, cpu = Path(directory), torch.device("cpu")
            with mock.patch("loopbudget.train.train", side_effect=diverge_when_looped):
                sweep(base, runs, [1], [1, 2], [4], [1e-3], [0], cpu, lambda _: None)
            messages: list[str] = []
            sweep(base, runs, [1], [1, 2], [4], [1e-3], [0], cpu, messages.append)
            self.assertEqual(sum("skip finished" in m for m in messages), 2)
            scores, failed = final_scores(runs, "validation")
            self.assertEqual(failed, ["b1-l2-B4-lr0.001-s0-w16-h2-n3"])
            self.assertEqual(scores[(4, 1, 2, 1e-3)], {0: {k: 0.0 for k in range(4)}})
            self.assertIn((4, 1, 1, 1e-3), scores)
            self.assertEqual(onset_steps(runs, threshold=0.0),
                             {(1, 1, 1e-3): {0: 4}, (1, 2, 1e-3): {0: None}})
            self.assertEqual(onset_steps(runs, threshold=1.01)[(1, 1, 1e-3)], {0: None})

    def test_parallel_sweep_matches_the_sequential_one(self) -> None:
        base = TrainConfig(digits=3, width=16, heads=2, blocks=1, batch_size=4, evaluations=1,
                           eval_per_bucket=5)
        grid = ([1], [1, 2], [4], [1e-3], [0, 1])
        with tempfile.TemporaryDirectory() as directory:
            cpu, messages = torch.device("cpu"), []
            alone = sweep(base, Path(directory) / "alone", *grid, cpu, lambda _: None)
            shared = sweep(base, Path(directory) / "shared", *grid, cpu, messages.append, workers=2)
            for one, two in zip(alone, shared):
                first, second = (torch.load(run / "checkpoint.pt", weights_only=True)["model"]
                                 for run in (one, two))
                self.assertTrue(all(torch.equal(first[k], second[k]) for k in first))
                self.assertEqual(*[json.loads((run / "metrics.json").read_text())["validation"]
                                   for run in (one, two)])
            self.assertTrue(messages and all(m.startswith(("[w1] ", "[w2] ")) for m in messages))
            self.assertEqual(sorted(m.split("] ", 1)[1] for m in messages if "/4]" in m),
                             sorted(f"[{i}/4] {run.name}" for i, run in enumerate(shared, 1)))
            again: list[str] = []
            sweep(base, Path(directory) / "shared", *grid, cpu, again.append, workers=2)
            self.assertEqual(sum("skip finished" in m for m in again), 4)

    def test_a_failing_parallel_worker_stops_the_sweep(self) -> None:
        base = TrainConfig(digits=3, width=16, heads=2, blocks=1, batch_size=4, evaluations=1,
                           eval_per_bucket=5)
        with tempfile.TemporaryDirectory() as directory:
            blocker = Path(directory) / "not-a-directory"
            blocker.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Sweep worker \\d failed"):
                sweep(base, blocker, [1], [1, 2], [4], [1e-3], [0], torch.device("cpu"),
                      lambda _: None, workers=2)

    def test_training_stops_at_the_accuracy_target(self) -> None:
        base = TrainConfig(digits=3, width=16, heads=2, blocks=1, budget=4, batch_size=4,
                           evaluations=2, eval_per_bucket=5)
        with tempfile.TemporaryDirectory() as directory:
            cpu = torch.device("cpu")
            stopped = training.train(replace(base, stop_accuracy=0.0), Path(directory) / "a",
                                     cpu, lambda _: None)
            full = training.train(replace(base, stop_accuracy=1.0), Path(directory) / "b",
                                  cpu, lambda _: None)
            self.assertEqual(([h["step"] for h in stopped["history"]], stopped["stopped_at"]),
                             ([2], 2))
            self.assertEqual(([h["step"] for h in full["history"]], full["stopped_at"]),
                             ([2, 4], None))
            self.assertNotIn("stopped_at", training.train(base, Path(directory) / "c", cpu,
                                                          lambda _: None))
        with self.assertRaises(ValueError):
            replace(base, stop_accuracy=1.5)

    def test_graph_mode_rejects_cpu_before_creating_a_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with self.assertRaisesRegex(ValueError, "requires a CUDA device"):
                main(["train", "--cuda-graph", "--device", "cpu", "--output", str(output)])
            self.assertFalse(output.exists())

    def test_sweep_rejects_mixing_graph_and_eager_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            run = output / "previous"
            run.mkdir()
            for previous, requested in (({}, True), ({"cuda_graph": True}, False)):
                with self.subTest(previous=previous, requested=requested):
                    metrics = run / "metrics.json"
                    original = json.dumps({"config": previous})
                    metrics.write_text(original, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "separate sweep output"):
                        sweep(TrainConfig(cuda_graph=requested), output, [2], [1], [24],
                              [1e-3], [0], torch.device("cuda" if requested else "cpu"))
                    self.assertEqual(metrics.read_text(encoding="utf-8"), original)

    def test_pool_training_samples_only_the_pool_and_records_actual_exposure(self) -> None:
        config = TrainConfig(digits=3, width=16, heads=2, blocks=1, budget=8, batch_size=4,
                             evaluations=2, eval_per_bucket=5, train_pool_size=9)
        pool = training_pool(config.digits, config.train_pool_size, config.data_seed)
        batches = []

        def capture(problems, device, answer_format):
            batches.extend(problems)
            return to_tensors(problems, device, answer_format)

        with tempfile.TemporaryDirectory() as directory:
            root, cpu = Path(directory), torch.device("cpu")
            with mock.patch.object(training, "to_tensors", side_effect=capture):
                first = training.train(config, root / "first", cpu, lambda _: None)
            second = training.train(config, root / "second", cpu, lambda _: None)
            self.assertEqual(first["validation"], second["validation"])
            self.assertEqual(first["data_pool_sha256"], second["data_pool_sha256"])
            self.assertEqual(first["data_pool_unique_seen"], len(set(batches)))
            self.assertEqual(first["sampled_examples"], len(batches))
            self.assertEqual(len(batches), config.steps * config.batch_size)
            self.assertTrue(set(batches) <= set(pool))
            saved, _ = training.load_run(root / "first", cpu)
            self.assertEqual(saved, config)
        with self.assertRaisesRegex(ValueError, "train_pool_size"):
            replace(config, train_pool_size=-1)

    def test_scaling_runs_and_reports_do_not_merge_different_settings(self) -> None:
        base = TrainConfig(digits=3, width=16, heads=2, blocks=1, budget=4, batch_size=4,
                           evaluations=1, eval_per_bucket=3)
        with tempfile.TemporaryDirectory() as directory:
            root, cpu = Path(directory), torch.device("cpu")
            variants = [base, replace(base, width=32), replace(base, train_pool_size=9)]
            names = []
            for config in variants:
                names.extend(sweep(config, root, [1], [1], [4], [base.lr], [0], cpu,
                                   lambda _: None))
            self.assertEqual(len({run.name for run in names}), 3)
            rows = collect(root, "validation")
            text = table(rows)
            self.assertEqual(len(text.splitlines()), 5)
            self.assertIn("w32 h2 d3, online", text)
            self.assertIn("w16 h2 d3, pool 9", text)
            with self.assertRaisesRegex(ValueError, "Legacy arm analysis"):
                final_scores(root, "validation")
            with self.assertRaisesRegex(ValueError, "different training config"):
                sweep(replace(base, batch_size=8), root, [1], [1], [4], [base.lr], [0],
                      cpu, lambda _: None)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA graph tests require a GPU")
class CudaGraphTests(unittest.TestCase):
    def test_graph_matches_capturable_eager_through_schedule_and_validation(self) -> None:
        class CapturableStep:
            def __init__(self, model, config, device, running_loss):
                self.model, self.running_loss = model, running_loss
                self.lr = torch.tensor(config.lr, device=device)
                self.optimizer = torch.optim.AdamW(
                    model.parameters(), lr=self.lr, weight_decay=config.weight_decay,
                    capturable=True)

            def __call__(self, inputs, targets, lr):
                self.lr.fill_(lr)
                loss = loss_for(self.model, inputs, targets)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.running_loss.add_(loss.detach())

        config = TrainConfig(loops=3, budget=1800, evaluations=3, eval_per_bucket=5,
                             cuda_graph=True)
        with tempfile.TemporaryDirectory() as directory:
            root, device = Path(directory), torch.device("cuda")
            graph = training.train(config, root / "graph", device, lambda _: None)
            with mock.patch.object(training, "_CudaGraphStep", CapturableStep):
                eager = training.train(config, root / "eager", device, lambda _: None)
            self.assertEqual(graph["validation"], eager["validation"])
            for actual, expected in zip(graph["history"], eager["history"]):
                self.assertEqual({k: v for k, v in actual.items() if k != "train_seconds"},
                                 {k: v for k, v in expected.items() if k != "train_seconds"})
            _, actual_model = training.load_run(root / "graph", torch.device("cpu"))
            _, expected_model = training.load_run(root / "eager", torch.device("cpu"))
            for name, actual in actual_model.state_dict().items():
                torch.testing.assert_close(actual, expected_model.state_dict()[name],
                                           rtol=0, atol=0)

    def test_graph_sweep_stops_restarts_and_loads_for_cpu_evaluation(self) -> None:
        config = TrainConfig(digits=3, width=16, heads=2, blocks=1, loops=2, budget=16,
                             batch_size=4, evaluations=2, eval_per_bucket=5,
                             answer_format="carries", stop_accuracy=0.0, cuda_graph=True,
                             train_pool_size=11)
        with tempfile.TemporaryDirectory() as directory:
            root, device = Path(directory), torch.device("cuda")
            grid = ([1], [2], [16], [1e-3], [0, 1])
            runs = sweep(config, root, *grid, device, lambda _: None)
            self.assertEqual(runs[0].name, training.run_name(
                replace(config, cuda_graph=False)) + "-graph")
            for run in runs:
                metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(metrics["stopped_at"], 3)
                self.assertEqual([h["step"] for h in metrics["history"]], [3])
                self.assertGreater(metrics["cuda_graph_setup_seconds"], 0)
                self.assertEqual(metrics["sampled_examples"], 12)
                self.assertLessEqual(metrics["data_pool_unique_seen"], 11)
                saved, _ = training.load_run(run, torch.device("cpu"))
                self.assertEqual(saved, replace(config, init_seed=metrics["config"]["init_seed"],
                                               data_seed=metrics["config"]["data_seed"]))
                path = training.evaluate_run(run, "test", torch.device("cpu"), 5)
                report = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(report["results"]["2"]["buckets"]["0"]["n"], 5)
            messages = []
            sweep(config, root, *grid, device, messages.append)
            self.assertEqual(sum("skip finished" in message for message in messages), 2)

    def test_graph_divergence_is_recorded(self) -> None:
        config = TrainConfig(digits=3, width=16, heads=2, blocks=1, batch_size=4,
                             evaluations=1, eval_per_bucket=5, cuda_graph=True)
        real_loss = training.loss_for
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(training, "loss_for",
                                   side_effect=lambda *args: real_loss(*args) * float("nan")):
                runs = sweep(config, Path(directory), [1], [1], [4], [1e-3], [0],
                             torch.device("cuda"), lambda _: None)
            failure = json.loads((runs[0] / "failed.json").read_text(encoding="utf-8"))
            self.assertIn("Non-finite training loss", failure["error"])
            self.assertTrue(failure["config"]["cuda_graph"])
            self.assertFalse((runs[0] / "metrics.json").exists())

    def test_graph_sweep_does_not_accumulate_per_stream_gpu_workspaces(self) -> None:
        config = TrainConfig(digits=3, width=16, heads=2, blocks=1, batch_size=4, budget=1,
                             evaluations=1, eval_per_bucket=1, cuda_graph=True)
        allocated = []
        with tempfile.TemporaryDirectory() as directory:
            for index in range(4):
                training.train(config, Path(directory) / str(index), torch.device("cuda"),
                               lambda _: None)
                gc.collect()
                torch.cuda.synchronize()
                allocated.append(torch.cuda.memory_allocated())
        self.assertLessEqual(max(allocated[1:]) - allocated[0], 1024**2)


class AnalysisTests(unittest.TestCase):
    @staticmethod
    def arm(easy: float, hard: list[float]) -> dict[int, dict[int, float]]:
        return {seed: {0: easy, 1: easy, 2: h, 3: h, 4: h}
                for seed, h in zip(range(1, 6), hard)}

    def test_decision_rules(self) -> None:
        scores = {
            (100, 2, 1, 1e-3): self.arm(90, [40] * 5),
            (100, 2, 2, 1e-3): self.arm(90, [43] * 5),
            (100, 2, 3, 1e-3): self.arm(90, [60] * 5),
            (100, 6, 1, 1e-3): self.arm(95, [70] * 5),
            (200, 2, 1, 1e-3): self.arm(100, [100] * 5),
            (200, 2, 3, 1e-3): self.arm(100, [99] * 5),
            (300, 2, 1, 1e-3): self.arm(90, [40] * 5),
            (300, 2, 3, 1e-3): self.arm(90, [80, 80, 80, 30, 30]),
        }
        results = evaluate_hypotheses(scores)
        clear, saturated, split = results[100], results[200], results[300]
        self.assertEqual((clear["h1"]["verdict"], clear["h1"]["mean"], clear["h1"]["agreeing"]),
                         ("supported", 20, 5))
        self.assertEqual(clear["h2"]["best_loops"], {0: 1, 1: 1, 2: 3, 3: 3, 4: 3})
        self.assertEqual(clear["h2"]["verdict"], "supported")
        self.assertEqual({(b["loops"], b["cascade"]) for b in clear["h0"]["beaten_by"]},
                         {(3, 2), (3, 3), (3, 4)})
        self.assertEqual(clear["unique_minus_looped"][2]["mean"], 10)
        self.assertEqual([saturated[h]["verdict"] for h in ("h1", "h2", "h0")],
                         ["uninformative", "not supported", "holds"])
        self.assertEqual((split["h1"]["mean"], split["h1"]["agreeing"], split["h1"]["verdict"]),
                         (20, 3, "not supported"))

    def test_learning_rate_choice_prefers_macro_then_lower_rate(self) -> None:
        scores = {(24, 2, 1, 1e-3): {0: {0: 60.0, 1: 40.0}},
                  (24, 2, 1, 3e-4): {0: {0: 50.0, 1: 50.0}},
                  (24, 2, 1, 3e-3): {0: {0: 10.0, 1: 10.0}},
                  (24, 2, 3, 3e-4): {0: {0: 20.0, 1: 20.0}},
                  (24, 2, 3, 1e-3): {0: {0: 30.0, 1: 30.0}}}
        self.assertEqual(select_learning_rates(scores), {(2, 1): 3e-4, (2, 3): 1e-3})

    def test_arm_comparison(self) -> None:
        clear = compare_arms(self.arm(80, [60] * 5), self.arm(90, [40] * 5))
        self.assertEqual((clear["verdict"], clear["mean"], clear["agreeing"], clear["easy_gap"]),
                         ("supported", 20, 5, -10))
        split = compare_arms(self.arm(90, [80, 80, 80, 30, 30]), self.arm(90, [40] * 5))
        self.assertEqual((split["verdict"], split["agreeing"]), ("not supported", 3))
        worse = compare_arms(self.arm(90, [40] * 5), self.arm(90, [60, 60, 60, 60, 30]))
        self.assertEqual((worse["verdict"], worse["mean"]), ("baseline better", -14))
        self.assertEqual(compare_arms(self.arm(100, [99] * 5), self.arm(100, [100] * 5))["verdict"],
                         "uninformative")
        scores = {(48, 2, 1, 1e-3): self.arm(90, [40] * 5), (48, 2, 1, 3e-3): self.arm(90, [40] * 5)}
        with self.assertRaises(ValueError):
            arm_scores(scores, 48, 2, 1)
        self.assertEqual(arm_scores({(48, 2, 1, 1e-3): {1: {0: 5.0}}}, 48, 2, 1), {1: {0: 5.0}})

    def test_hard_cascades_can_exclude_the_single_answer_bucket(self) -> None:
        candidate = {seed: {0: 100, 1: 100, 2: 80, 3: 80, 4: 0} for seed in range(1, 6)}
        baseline = {seed: {0: 100, 1: 100, 2: 70, 3: 70, 4: 90} for seed in range(1, 6)}
        self.assertEqual(compare_arms(candidate, baseline)["verdict"], "baseline better")
        narrow = compare_arms(candidate, baseline, cascades=(2, 3))
        self.assertEqual((narrow["verdict"], narrow["mean"]), ("supported", 10))

    def test_best_loop_count_breaks_ties_toward_fewer_loops(self) -> None:
        by_loops = {1: self.arm(100, [50] * 5), 3: self.arm(100, [70] * 5),
                    6: self.arm(100, [70] * 5)}
        self.assertEqual(best_loops(by_loops, (2, 3)), 3)
        self.assertEqual(best_loops(by_loops, (0,)), 1)

    def test_loop_slope(self) -> None:
        def onsets(exponent: float) -> dict[int, dict[int, int | None]]:
            return {loops: {seed: round(3000 * loops ** exponent
                                        * (1 + 0.04 * ((seed + loops) % 3 - 1)))
                            for seed in range(1, 6)} for loops in (1, 2, 3, 4, 6)}

        cases = {0.0: ("supported", "step-invariant"), -1.0: ("rejected", "compute-invariant"),
                 -0.5: ("inconclusive", "between bands"), 0.6: ("supported", "slower per step")}
        for exponent, expected in cases.items():
            result = loop_slope(onsets(exponent), censor=8000)
            self.assertAlmostEqual(result["mean"], exponent, delta=0.05)
            self.assertEqual((result["verdict"], result["shape"]), expected)
        censored = onsets(0.0)
        censored[1][1] = None
        result = loop_slope(censored, censor=3200)
        self.assertGreater(result["low"], -0.3)
        self.assertEqual((result["verdict"], result["censored"][1]), ("inconclusive", 1))

    def test_onset_rate_choice_prefers_median_then_mean_then_lower_rate(self) -> None:
        onsets = {(2, 1, 1e-3): {1: 2000, 2: 2400, 3: None},
                  (2, 1, 3e-3): {1: 1000, 2: 2400, 3: 5000},
                  (2, 2, 5e-4): {1: 1000}, (2, 2, 1e-3): {1: 1000},
                  (2, 3, 1e-3): {1: None, 2: None, 3: None},
                  (2, 3, 2e-3): {1: 5900, 2: None, 3: None}}
        self.assertEqual(select_onset_rates(onsets, censor=6000),
                         {(2, 1): 3e-3, (2, 2): 5e-4, (2, 3): 2e-3})


class OracleCarryModel(torch.nn.Module):
    """Writes the true carries, then a sum computed from the carries it was given
    (faithful) or the true sum regardless of them (unfaithful)."""

    def __init__(self, faithful: bool) -> None:
        super().__init__()
        self.faithful = faithful

    def forward(self, tokens: torch.Tensor, loops: int | None = None) -> torch.Tensor:
        logits = torch.zeros(*tokens.shape, len(VOCAB))
        for row, sequence in enumerate(tokens.tolist()):
            prompt, written = "".join(VOCAB[t] for t in sequence).split("=", 1)
            a, b = prompt.split("+")
            problem = Problem(int(a), int(b), len(a))
            if len(written) < problem.digits:
                next_char = problem.carries[len(written)]
            elif len(written) == problem.digits:
                next_char = "="
            else:
                carries, answer = written.split("=")
                target = implied_answer(problem, carries) if self.faithful else problem.answer
                next_char = target[len(answer)]
            logits[row, -1, VOCAB.index(next_char)] = 1
        return logits


class FaithfulnessTests(unittest.TestCase):
    def test_implied_answer_follows_written_carries(self) -> None:
        problem = Problem(4999, 5001, 4)
        self.assertEqual(implied_answer(problem, problem.carries), "10000~")
        self.assertEqual(implied_answer(problem, "0111"), "10090~")
        self.assertEqual(implied_answer(problem, "1110"), "00000~")

    def test_probe_separates_faithful_and_unfaithful_models(self) -> None:
        config = TrainConfig(digits=2, answer_format="carries")
        for faithful in (True, False):
            with tempfile.TemporaryDirectory() as directory, mock.patch(
                    "loopbudget.explore.load_run",
                    return_value=(config, OracleCarryModel(faithful))):
                result = faithfulness(Path(directory), "test", torch.device("cpu"), 4)
                self.assertEqual(result["generated"], {"carries right, sum right": 12})
                self.assertEqual(result["flips"], 24)
                self.assertEqual((result["follows"], result["ignores"]),
                                 (24, 0) if faithful else (0, 24))
                self.assertTrue((Path(directory) / "faithfulness-test.json").exists())


LOG = """2026-12-08 10:00:00 Stage 1: rate grid
2026-12-08 10:00:00 [1/3] b2-l1-B100-lr0.001-s1
2026-12-08 10:00:00 b2-l1-B100-lr0.001-s1: parameters=1,000 steps=100 block_applications=2 device=cuda
2026-12-08 10:00:30   step=    50 loss=0.5000 natural=0.500 c0=0.90 c1=0.10
2026-12-08 10:01:00   step=   100 loss=0.2000 natural=0.800 c0=1.00 c1=0.60
2026-12-08 10:01:00 [2/3] b2-l3-B100-lr0.001-s1
2026-12-08 10:01:00 b2-l3-B100-lr0.001-s1: parameters=1,000 steps=40 block_applications=6 device=cuda
2026-12-08 10:01:20   step=    20 loss=nan natural=0.100 c0=0.20 c1=0.00
"""


class DashboardTests(unittest.TestCase):
    def test_campaign_wait_shows_next_comparison_not_a_completed_campaign(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            runs.mkdir()
            (runs / "campaign-controller.lock").touch()
            log = runs / "campaign-pipeline.log"
            log.write_text("2026-12-16 14:26:43 Waiting: this slot already ran\n", encoding="utf-8")
            folder = root / "results" / "campaign" / "round-01"
            folder.mkdir(parents=True)
            training.write_json(folder / "plan.json", {"round": 1, "slot": "2026-12-16T17:00:00+00:00",
                                                       "question": {"axis": "layers"}})
            receipt = {"outcome": {"verdict": "inconclusive"}, "lesson": "Try width",
                       "next": {"axis": "width", "digits": 8, "budget": 288000}}
            training.write_json(folder / "complete.json", receipt)
            now = datetime(2026, 12, 16, 23, 0)

            def overview():
                return dashboard.state(root, now, gpu=False)["campaign"]

            old = overview()
            self.assertEqual((old["status"], old["last"]["number"], old["next"]["axis"]),
                             ("waiting", 1, "width"))
            self.assertEqual(old["next_at"], "2026-12-17T05:00:00+00:00")
            training.write_json(folder.parent / "cadence.json", {"cadence": "continuous"})
            self.assertEqual(overview()["status"], "unverified")  # stale old wait, no new signal
            log.write_text("2026-12-16 22:59:58 Waiting: GPU busy with other work\n", encoding="utf-8")
            waiting = overview()
            self.assertEqual((waiting["status"], waiting["reason"], waiting["next_at"]),
                             ("waiting", "GPU busy with other work", None))
            self.assertEqual(dashboard.activity(root, now)["campaign"], {"status": "waiting"})
            (runs / "research.pause").touch()
            self.assertEqual(overview()["status"], "paused")
            self.assertEqual(dashboard.activity(root, now)["campaign"], {"status": "paused"})
            training.write_json(folder / "complete.json", {**receipt, "next": None, "lesson": "Plateau"})
            final = overview()
            self.assertEqual((final["status"], final["reason"], final["next"]), ("done", "Plateau", None))
            log.write_text("2026-12-16 22:59:59 Done: Plateau\n", encoding="utf-8")
            self.assertEqual(dashboard.activity(root, now)["campaign"], {"status": "done"})

    def test_activity_serves_only_the_latest_real_checkpoint_during_a_full_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            runs.mkdir()
            stamp = datetime.now().replace(microsecond=0) - timedelta(seconds=30)
            text = LOG + f"{stamp.isoformat(sep=' ')}   step= 30 loss=0.3 natural=0.5 c0=0.9\n"
            log = runs / "campaign-pipeline.log"
            log.write_text("old data\n" * 10000 + text, encoding="utf-8")
            (runs / "other-pipeline.log").write_text(text, encoding="utf-8")
            server = dashboard.DashboardServer(root, "127.0.0.1", 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_address[1]}/api/activity"
                with (server._lock, mock.patch.object(dashboard, "scan_runs") as scan,
                      mock.patch.object(dashboard, "gpu_status") as gpu,
                      urllib.request.urlopen(url, timeout=3) as response):
                    sample = json.load(response)
                    self.assertEqual(response.headers["Cache-Control"], "no-store")
                    scan.assert_not_called()
                    gpu.assert_not_called()
                self.assertGreater(datetime.fromisoformat(sample["now"]), stamp)
                self.assertEqual(sample["pipelines"], [{
                    "name": "campaign", "status": "running", "updated": stamp.isoformat(),
                    "active": [{"starting": False, "steps": 40, "validation_step": 30,
                                "history": [{"step": 30, "time": stamp.isoformat()}]}],
                }])
                self.assertFalse({"root", "gpu", "runs", "files"} & sample.keys())
                log.write_text(text + "2026-12-08 10:03:00   step=", encoding="utf-8")
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(url, timeout=3)
                self.assertEqual(error.exception.code, 503)
            finally:
                server.shutdown()
                server.server_close()

    def test_activity_never_renews_old_training_or_treats_a_finished_step_as_active(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            runs.mkdir()
            log = runs / "exp12-pipeline.log"
            log.write_text(LOG, encoding="utf-8")
            [stale] = dashboard.activity(root, datetime(2026, 12, 8, 10, 10))["pipelines"]
            self.assertEqual(stale["updated"], "2026-12-08T10:01:20")
            log.write_text(LOG + "2026-12-08 10:02:00   step= 40 loss=0.1 natural=0.9 c0=1.0\n",
                           encoding="utf-8")
            [scoring] = dashboard.activity(root, datetime(2026, 12, 8, 10, 2, 1))["pipelines"]
            self.assertEqual((scoring["status"], scoring["active"]), ("running", []))

    def test_campaign_round_progress_uses_its_own_pilots_and_scored_confirmations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "results" / "campaign" / "round-01"
            folder.mkdir(parents=True)
            (root / "runs").mkdir()
            (root / "runs" / "campaign-controller.lock").touch()
            now = datetime(2026, 12, 16, 15, 30)
            log = [{"name": "campaign", "status": "running", "active": [{"name": "live"}],
                    "runs_finished": 36, "event": "Stage pilot", "quiet_minutes": 0}]
            trials = [{"group": f"campaign-{name}", "status": status, "test": test} for name, status, test in [
                ("01-candidate-pilot", "training", None), ("01-reference-pilot", "done", None),
                ("01-reference", "done", None), ("01-candidate", "done", {"0": 0.0}),
                ("02-candidate-pilot", "done", None), ("02-reference", "done", {"0": 1.0})]]
            self.assertEqual(dashboard.campaign_summary(root, log, trials, now)["status"], "unverified")
            arm = {"config": {"width": 128, "blocks": 2, "loops": 4, "batch_size": 64},
                   "rates": [0.001, 0.003], "parameters": 400141, "steps": 36000}
            training.write_json(folder / "plan.json", {
                "round": 1, "why": "Compare widths", "question": {"axis": "width", "digits": 8, "budget": 288000},
                "design": {"arms": {"reference": arm, "candidate": arm}, "pilot_seeds": [1, 2],
                           "confirmation_seeds": [3, 4, 5, 6, 7]}})
            result = dashboard.campaign_summary(root, log, trials, now)
            current = result["current"]
            self.assertEqual((result["status"], current["active_arm"], result["next"]),
                             ("training", "candidate", None))
            self.assertEqual((current["pilot_done"], current["pilot_total"], current["test_done"],
                              current["test_total"]), (1, 8, 1, 10))

    def test_waiting_or_held_factory_is_not_displayed_as_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "exp13-pipeline.log"
            now = datetime(2026, 12, 15, 10, 1)
            for message, expected in (("Waiting: previous study", "waiting"), ("Stopped: GPU limit", "ended")):
                log.write_text("2026-12-15 10:00:58 " + message + "\n", encoding="utf-8")
                state = dashboard.pipeline_summary(log, now)
                self.assertEqual((state["status"], state["active"]), (expected, []))

    def _repository(self, root: Path) -> None:
        (root / "runs").mkdir()
        (root / "runs" / "exp9-pipeline.log").write_text(LOG, encoding="utf-8")
        done = root / "runs" / "exp9" / "b2-l1-B100-lr0.001-s1"
        done.mkdir(parents=True)
        bucket = {"n": 2, "correct": 2, "accuracy": 1.0}
        (done / "metrics.json").write_text(json.dumps({
            "config": {"batch_size": 64}, "steps": 100, "train_seconds": 60.0,
            "history": [{"step": 100, "train_loss": 0.2, "validation": {"0": 1.0, "1": 0.6}}],
            "validation": {"buckets": {"0": bucket, "1": {**bucket, "accuracy": 0.6}},
                           "summary": {"macro": 0.8}}}), encoding="utf-8")
        (done / "eval-test.json").write_text(json.dumps({"trained_loops": 1, "results": {"1": {
            "buckets": {"0": bucket, "1": bucket}, "summary": {"macro": 1.0}}}}), encoding="utf-8")
        (root / "runs" / "exp9" / "b2-l3-B100-lr0.001-s1").mkdir()
        failed = root / "runs" / "exp9" / "b2-l1-B100-lr0.01-s2"
        failed.mkdir()
        (failed / "failed.json").write_text("{}", encoding="utf-8")
        (root / "README.md").write_text(
            "## Status\n\n| Experiment | Question | Status |\n| --- | --- | --- |\n"
            "| [9. Test](docs/experiment-9.md) | Does it work? | Running |\n\n## Next\n",
            encoding="utf-8")
        (root / "results" / "experiment-9").mkdir(parents=True)
        (root / "results" / "experiment-9" / "analysis.md").write_text("# Result", encoding="utf-8")

    def test_pipeline_progress_and_eta_come_from_the_log(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "exp9-pipeline.log"
            log.write_text(LOG, encoding="utf-8")
            summary = dashboard.pipeline_summary(log, datetime(2026, 12, 8, 10, 1, 30))
            [current] = summary["active"]
            self.assertEqual((summary["status"], summary["runs_finished"], summary["runs_started"]),
                             ("running", 1, 2))
            self.assertEqual(current["name"], "b2-l3-B100-lr0.001-s1")
            # 20 steps took 20 s, so 10 s later the run is at about step 30 of 40.
            self.assertEqual((current["estimated_step"], current["eta_seconds"], current["progress"]),
                             (30, 10, 0.75))
            self.assertEqual(summary["stage_eta_seconds"], 10 + 60)  # one more 60 s run
            self.assertIsNone(current["history"][0]["train_loss"])
            stale = dashboard.pipeline_summary(log, datetime(2026, 12, 8, 11, 0))
            self.assertEqual((stale["status"], stale["active"]), ("stalled", []))
            log.write_text(LOG + "2026-12-08 10:02:00 Done: results/x.md\n", encoding="utf-8")
            finished = dashboard.pipeline_summary(log, datetime(2026, 12, 8, 10, 2))
            self.assertEqual((finished["status"], finished["active"]), ("done", []))
            # A later sweep appending to the same log is running again, not done.
            with log.open("a", encoding="utf-8") as handle:
                handle.write("2026-12-08 10:03:00 [1/1] b2-l1-B100-lr0.001-s7\n")
            rerun = dashboard.pipeline_summary(log, datetime(2026, 12, 8, 10, 3, 5))
            self.assertEqual((rerun["status"], [r["name"] for r in rerun["active"]]),
                             ("running", ["b2-l1-B100-lr0.001-s7"]))
            for stage in ("capacity", "length", "data", "compute"):
                label = f"Stage {stage}: validation-only rate selection"
                named = dashboard.parse_log(LOG.replace("Stage 1: rate grid", label))
                self.assertEqual(named["stage"], label)
                self.assertEqual(named["unfinished"][0]["stage"], label)

    def test_parallel_workers_each_have_a_live_run(self) -> None:
        start = "parameters=1,000 steps=100 block_applications=2 device=cuda"
        text = LOG + (
            "2026-12-08 10:01:00 Stage 2: parallel\n"
            "2026-12-08 10:01:00 [1/6] skip finished b2-l1-B100-lr0.001-s1\n"
            "2026-12-08 10:01:02 [w1] [2/6] b2-l1-B100-lr0.001-s2\n"
            "2026-12-08 10:01:02 [w2] [3/6] b2-l1-B100-lr0.001-s3\n"
            f"2026-12-08 10:01:02 [w1] b2-l1-B100-lr0.001-s2: {start}\n"
            f"2026-12-08 10:01:02 [w2] b2-l1-B100-lr0.001-s3: {start}\n"
            "2026-12-08 10:02:02 [w2]   step=   100 loss=0.2000 natural=0.900 c0=1.00 c1=0.80\n"
            "2026-12-08 10:02:02 [w2] [4/6] b2-l1-B100-lr0.001-s4\n"
            f"2026-12-08 10:02:02 [w2] b2-l1-B100-lr0.001-s4: {start}\n"
            "2026-12-08 10:02:42 [w1]   step=    50 loss=0.3000 natural=0.700 c0=0.97 c1=0.30\n"
            "2026-12-08 10:02:42 [w2]   step=    50 loss=0.4000 natural=0.600 c0=0.95 c1=0.20\n")
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "exp9-pipeline.log"
            log.write_text(text, encoding="utf-8")
            summary = dashboard.pipeline_summary(log, datetime(2026, 12, 8, 10, 3, 2))
            one, two = summary["active"]
            self.assertEqual([(r["worker"], r["name"], r["sweep"]) for r in (one, two)],
                             [(1, "b2-l1-B100-lr0.001-s2", (2, 6)),
                              (2, "b2-l1-B100-lr0.001-s4", (4, 6))])
            self.assertEqual([h["validation"]["1"] for h in one["history"]], [0.3])
            # w1 needed 100 s for 50 steps and w2 40 s; both are 20 s further on.
            self.assertEqual((one["estimated_step"], two["estimated_step"]), (60, 75))
            self.assertEqual((one["eta_seconds"], two["eta_seconds"]), (80, 20))
            # Two runs wait at the stage's mean duration (60 s), shared by two workers.
            self.assertEqual(summary["stage_eta_seconds"], (80 + 20 + 2 * 60) / 2)
            self.assertEqual((summary["runs_finished"], summary["sweep_position"]), (2, (4, 6)))
            # A third worker took run 5 but is still setting up: listed, counted as a mean run.
            log.write_text(text + "2026-12-08 10:03:00 [w3] [5/6] b2-l1-B100-lr0.001-s5\n",
                           encoding="utf-8")
            summary = dashboard.pipeline_summary(log, datetime(2026, 12, 8, 10, 3, 2))
            three = summary["active"][2]
            self.assertEqual((three["worker"], three["starting"], three["steps"],
                              three["elapsed_seconds"]), (3, True, None, 2))
            self.assertEqual(summary["sweep_position"], (5, 6))
            self.assertEqual(summary["stage_eta_seconds"], max(80, (80 + 20 + 60 + 60) / 3))
            log.write_text(text + "2026-12-08 10:03:00 Stage 2: parallel\n"
                           "2026-12-08 10:03:00 [6/6] b2-l1-B100-lr0.001-s6\n"
                           f"2026-12-08 10:03:00 b2-l1-B100-lr0.001-s6: {start}\n",
                           encoding="utf-8")
            restarted = dashboard.pipeline_summary(log, datetime(2026, 12, 8, 10, 3, 2))
            self.assertEqual([r["name"] for r in restarted["active"]], ["b2-l1-B100-lr0.001-s6"])

    def test_logs_mixing_utf8_and_utf16_are_parsed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "exp9-pipeline.log"
            head, tail = LOG.split("2026-12-08 10:01:00 [2/3]")
            log.write_bytes(head.encode() + ("2026-12-08 10:01:00 [2/3]" + tail).replace(
                "\n", "\r\n").encode("utf-16"))
            summary = dashboard.pipeline_summary(log, datetime(2026, 12, 8, 10, 1, 30))
            self.assertEqual((summary["runs_finished"], summary["runs_started"]), (1, 2))
            self.assertEqual(summary["active"][0]["name"], "b2-l3-B100-lr0.001-s1")

    def test_state_combines_runs_live_progress_and_readme_status(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._repository(root)
            result = dashboard.state(root, datetime(2026, 12, 8, 10, 1, 30), gpu=False)
            runs = {run["name"]: run for run in result["runs"]}
            self.assertEqual({name: run["status"] for name, run in runs.items()},
                             {"b2-l1-B100-lr0.001-s1": "done", "b2-l3-B100-lr0.001-s1": "training",
                              "b2-l1-B100-lr0.01-s2": "failed"})
            self.assertEqual((runs["b2-l1-B100-lr0.001-s1"]["validation_macro"],
                              runs["b2-l1-B100-lr0.001-s1"]["test_macro"]), (0.8, 1.0))
            self.assertEqual(runs["b2-l3-B100-lr0.001-s1"]["validation"], {"0": 0.2, "1": 0.0})
            self.assertEqual(result["status"], [{"experiment": "9. Test",
                                                 "report": "docs/experiment-9.md",
                                                 "question": "Does it work?", "status": "Running"}])

    def test_server_serves_only_reports_and_figures(self) -> None:
        with tempfile.TemporaryDirectory() as directory, mock.patch(
                "loopbudget.dashboard.gpu_status", return_value=None):
            root = Path(directory)
            self._repository(root)
            server = dashboard.DashboardServer(root, "127.0.0.1", 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"

            def get(path: str) -> tuple[int, bytes]:
                try:
                    with urllib.request.urlopen(base + path, timeout=10) as response:
                        return response.status, response.read()
                except urllib.error.HTTPError as error:
                    return error.code, b""

            try:
                self.assertEqual(get("/")[0], 200)
                self.assertEqual(len(json.loads(get("/api/state")[1])["runs"]), 3)
                self.assertEqual(get("/file?path=results/experiment-9/analysis.md"),
                                 (200, b"# Result"))
                for blocked in ("README.md", "../README.md", "results/../README.md",
                                "runs/exp9/b2-l1-B100-lr0.001-s1/metrics.json"):
                    self.assertEqual(get("/file?path=" + urllib.parse.quote(blocked))[0], 404)
                self.assertEqual(get("/api/run?id=exp9/b2-l1-B100-lr0.001-s1")[0], 200)
                self.assertEqual(get("/api/run?id=../README.md")[0], 404)
            finally:
                server.shutdown()
                server.server_close()

    def test_scaling_dimensions_and_graph_answer_format_are_visible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = "b2-l3-B48-lr0.001-s100-w256-h4-n8-p32768-carries-graph"
            (root / "runs" / "exp9" / name).mkdir(parents=True)
            [row] = dashboard.scan_runs(root / "runs", {})
            self.assertEqual((row["width"], row["heads"], row["digits"], row["train_pool_size"]),
                             (256, 4, 8, 32768))
            self.assertEqual((row["format"], row["cuda_graph"]), ("carries", True))


def synthetic_run(root: Path, experiment: str, name: str, *, loops: int, final_lr: float,
                  validation: float, evaluate: bool = True) -> None:
    run = root / "runs" / experiment / name
    run.mkdir(parents=True)
    config = {"digits": 4, "width": 128, "heads": 4, "blocks": 2, "loops": loops, "budget": 12000,
              "batch_size": 64, "lr": 0.003, "final_lr": final_lr, "init_seed": 7}
    metrics = {"config": config, "steps": 12000 // (2 * loops), "parameters": 400141,
               "approx_training_flops": 1.0e13, "history": [{"step": 12000 // (2 * loops)}],
               "validation": {"buckets": {"0": {"accuracy": validation}}}}
    (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    if evaluate:
        scores = {str(c): {"accuracy": 0.1 * c, "n": 400, "correct": 0} for c in range(5)}
        other = {str(c): {"accuracy": 0.9, "n": 400, "correct": 0} for c in range(5)}
        (run / "eval-test.json").write_text(json.dumps({
            "per_bucket": 400, "results": {"1": {"buckets": other}, str(loops): {"buckets": scores}}}),
            encoding="utf-8")


class SynthesisTests(unittest.TestCase):
    def test_collect_scores_trained_loops_on_the_primary_cascades_and_skips_unevaluated_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            synthetic_run(root, "exp1", "b2-l3-B12000-lr0.003-s7", loops=3, final_lr=0.1, validation=0.95)
            synthetic_run(root, "exp4", "b2-l2-B12000-lr0.003-s7", loops=2, final_lr=1.0, validation=0.5)
            synthetic_run(root, "exp6", "b2-l1-B12000-lr0.003-s7", loops=1, final_lr=0.1,
                          validation=0.95, evaluate=False)
            rows = synthesis.collect_runs(root)
        self.assertEqual([r["experiment"] for r in rows], [1, 4])
        first, second = rows
        self.assertAlmostEqual(first["primary"], 25.0)  # mean of cascades 2 and 3 at 3 loops, not 1
        self.assertEqual((first["depth"], first["block_steps"], first["schedule"]), (6, 12000, "cosine"))
        self.assertEqual((first["learned"], second["learned"], second["schedule"]),
                         (True, False, "constant"))

    def test_collect_keeps_only_frozen_selected_rates_for_experiment_11(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for loops in (1, 2, 3):
                synthetic_run(root, "exp11", f"b2-l{loops}-B12000-lr0.003-s7", loops=loops,
                              final_lr=0.1, validation=0.95)
            frozen = root / "results" / "experiment-11"
            frozen.mkdir(parents=True)
            (frozen / "rates-B12000.json").write_text(json.dumps(
                {"l1-B12000": {"lr": 0.003}, "l2-B12000": {"lr": 0.001}}), encoding="utf-8")
            rows = synthesis.collect_runs(root)
        self.assertEqual([(r["experiment"], r["loops"]) for r in rows], [(11, 1)])

    def test_primary_metric_excludes_the_single_answer_cascade(self) -> None:
        eight = {c: float(c) for c in range(9)}
        self.assertEqual(synthesis.primary_accuracy(8, eight), 4.5)
        self.assertEqual(synthesis.primary_accuracy(4, eight), 2.5)
        values = [10.0, 20.0, 30.0, 40.0, 50.0]
        mean, low, high = synthesis.mean_interval(values)
        half = 2.776 * 15.811388 / 5 ** 0.5
        self.assertAlmostEqual(mean, 30.0)
        self.assertAlmostEqual(low, 30.0 - half, places=2)
        self.assertAlmostEqual(high, 30.0 + half, places=2)

    def test_cells_never_merge_schedules_or_rates_but_join_seeds_across_experiments(self) -> None:
        base = {"digits": 4, "answer_format": "plain", "train_max_cascade": 20, "schedule": "cosine",
                "width": 128, "heads": 4, "blocks": 2, "loops": 1, "steps": 6000, "lr": 0.003,
                "pool": 0, "cuda_graph": False, "parameters": 400141, "depth": 2,
                "block_steps": 12000, "example_draws": 384000, "flops": 1e13, "learned": True}
        rows = [{**base, "experiment": 1, "seed": 1, "primary": 10.0},
                {**base, "experiment": 7, "seed": 6, "primary": 30.0},
                {**base, "experiment": 4, "seed": 1, "primary": 50.0, "schedule": "constant"},
                {**base, "experiment": 1, "seed": 1, "primary": 70.0, "lr": 0.001}]
        summary = synthesis.cells(rows)
        self.assertEqual(len(summary), 3)
        merged = next(c for c in summary if c["schedule"] == "cosine" and c["lr"] == 0.003)
        self.assertEqual((merged["seeds"], merged["mean"], merged["experiments"]), (2, 20.0, "1+7"))

    def test_run_table_round_trips_unknown_learning_status(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            synthetic_run(root, "exp1", "b2-l1-B12000-lr0.003-s7", loops=1, final_lr=0.1, validation=0.95)
            [row] = synthesis.collect_runs(root)
            unknown = {**row, "learned": None, "experiment": 3}
            synthesis.write_runs([row, unknown], root / "runs.csv")
            first, second = synthesis.read_runs(root / "runs.csv")
        self.assertEqual((first["learned"], second["learned"]), (True, None))
        self.assertEqual((first["primary"], first["test_c4"], first["test_c5"]), (row["primary"], 40.0, None))


class ResearchFactoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_admission_needs_fresh_exact_order_and_machine_headroom(self) -> None:
        now = datetime(2026, 12, 16, tzinfo=timezone.utc)
        snapshot = {"version": 1, "repository": "sidagarwal-labs/portfolio", "policy": {"recurring": True},
                    "generatedAt": now.isoformat(), "localResearch": dict(factory.ORDER)}
        self.assertIsNone(factory.order_hold(snapshot, now))
        for change in ({"policy": {"recurring": False}}, {"localResearch": None},
                       {"localResearch": {**factory.ORDER, "ticket": 170}},
                       {"localResearch": {**factory.ORDER, "enabled": False}},
                       {"generatedAt": (now - timedelta(minutes=31)).isoformat()},
                       {"generatedAt": (now + timedelta(minutes=2)).isoformat()}):
            self.assertIsNotNone(factory.order_hold({**snapshot, **change}, now))
        gpu = {"name": "NVIDIA GeForce RTX 2070", "memory_total": 8192, "memory_used": 900,
               "utilization": 5, "temperature": 58}
        self.assertIsNone(factory.device_hold(gpu, factory.DISK_RESERVE))
        self.assertIsNotNone(factory.device_hold(gpu, 1))
        for change in ({"temperature": 78}, {"memory_used": 6000}, {"utilization": 95}, {"temperature": None}):
            self.assertIsNotNone(factory.device_hold({**gpu, **change}, factory.DISK_RESERVE))
        self.assertIsNone(factory.device_hold({**gpu, "utilization": 99}, factory.DISK_RESERVE, training=True))
        self.assertIsNotNone(factory.device_hold({**gpu, "temperature": 86}, factory.DISK_RESERVE, training=True))

    def test_previous_study_lock_and_incomplete_evidence_prevent_handoff(self) -> None:
        from scripts import run_experiment_13 as study
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            runs.mkdir()
            log = runs / "exp12-pipeline.log"
            log.write_text("Stage data: report written\n", encoding="utf-8")
            self.assertIsNotNone(study.predecessor_hold(root))
            log.write_text("Done: results/experiment-12/analysis.md\n", encoding="utf-8")
            with study.study_lock(runs / "exp12.lock"):
                self.assertIn("exp12.lock", study.predecessor_hold(root))
            self.assertIsNone(study.predecessor_hold(root))
            with self.assertRaises(FileNotFoundError):
                study.verify_previous(root)
            (runs / "research.pause").touch()
            self.assertIn("pause", factory.local_hold(root))

    def test_factory_waits_without_reserving_the_gpu_then_hands_off_once(self) -> None:
        from scripts import run_experiment_13 as study
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            runs.mkdir()
            (runs / "exp12-pipeline.log").write_text("Done: results/experiment-12/analysis.md\n", encoding="utf-8")
            previous_lock = runs / "exp12.lock"
            previous_lock.write_text("pid=123\n", encoding="utf-8")
            messages = []

            def release(_seconds):
                self.assertFalse((runs / "exp13.lock").exists())
                previous_lock.unlink()

            with (mock.patch.object(study.subprocess, "check_output", return_value="HEAD"),
                  mock.patch.object(study, "environment", return_value={"git_commit": "abc", "git_dirty": False}),
                  mock.patch.object(study, "verify_source"), mock.patch.object(study, "verify_previous"),
                  mock.patch.object(factory, "published_hold", return_value=None),
                  mock.patch.object(factory, "local_hold", return_value=None),
                  mock.patch.object(factory.time, "sleep", side_effect=release),
                  mock.patch.object(study, "resolve_device", return_value=torch.device("cpu")),
                  mock.patch.object(study, "run_study") as start):
                study.watch(root, messages.append)
            self.assertIn("exp12.lock", messages[0])
            start.assert_called_once()
            self.assertFalse(list(runs.glob("*.lock")))

    def test_batch_exploration_keeps_compute_fixed_and_stops_on_lost_learning_or_plateau(self) -> None:
        from scripts import run_experiment_13 as study
        configs = [TrainConfig(**raw) for raw in study.study_plan()["configs"]]
        self.assertEqual(len({training_flops(c) for c in configs}), 1)
        self.assertEqual(len({c.steps * c.batch_size for c in configs}), 1)
        self.assertGreater(configs[0].steps, configs[-1].steps)

        def row(batch, seconds, hard):
            return {"batch": batch, "wall_seconds": seconds, "validation_hard": hard, "validation_c0": 98}

        rows = [row(64, 200, 80), row(128, 160, 78)]
        self.assertEqual(study.pilot_decision(rows, 64, 0)["incumbent"], 128)
        rows.append(row(256, 100, 60))
        decision = study.pilot_decision(rows, 128, 0)
        self.assertEqual((decision["incumbent"], decision["consecutive_misses"]), (128, 1))
        rows.append(row(512, 158, 90))
        self.assertEqual(study.pilot_decision(rows, 128, 1)["stop"], "two misses")
        rows[-1]["validation_c0"] = 40
        self.assertEqual(study.pilot_decision(rows, 128, 0)["stop"], "learning limit")

    def test_efficiency_confirmation_requires_paired_speed_and_accuracy(self) -> None:
        from scripts import run_experiment_13 as study
        seeds = [901, 902, 903, 904, 905]
        rows = [{"batch": b, "seed": seed, "validation_c0": 99, "test_hard": 85,
                 "wall_seconds": 100 if b == 64 else 80} for seed in seeds for b in (64, 128)]
        self.assertTrue(study.compare(rows, seeds)["supported"])
        rows[-1]["test_hard"] = 65
        self.assertFalse(study.compare(rows, seeds)["supported"])
        rows[-1]["seed"] = seeds[0]
        with self.assertRaisesRegex(ValueError, "do not pair"):
            study.compare(rows, seeds)


class ScoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_prefix_matches_the_full_trajectory_not_a_compressed_schedule(self) -> None:
        config = TrainConfig(digits=3, width=16, heads=2, loops=3, budget=156, batch_size=4,
                             train_pool_size=28, evaluations=10, eval_per_bucket=4, init_seed=81)
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            history = training.train(config, Path(directory), cpu, lambda _: None)["history"]
        with mock.patch.object(torch, "save", side_effect=AssertionError("saved prefix weights")):
            for count in (1, 2):
                point = training.validation_prefix(config, cpu, count, lambda _: None)
                for field in ("step", "lr", "train_loss", "validation"):
                    self.assertEqual(point[field], history[count - 1][field])
                self.assertLess(point["step"], config.steps)
        with self.assertRaisesRegex(ValueError, "intermediate checkpoint"):
            training.validation_prefix(config, cpu, 10)

    def test_bound_skips_hopeless_rates_but_preserves_ties_and_extensions(self) -> None:
        # A lower rate can still tie at perfect accuracy and must not be skipped.
        values = {1: [60, 100], 2: [80, 80], 3: [59], 0.5: [90, 90]}
        calls = []

        def score(rate, seed):
            calls.append((rate, seed))
            return values[rate][seed]

        picked = scout.bounded_rate([1, 2, 3], {1: 0.5}, [0, 1], score, loss=False)
        self.assertEqual(picked, (0.5, 90))
        self.assertNotIn((3, 1), calls)
        self.assertIn((1, 1), calls)
        losses = {1: [0.4, 0.3, 0.2], 2: [0.5, 0.7], 3: [0.0, 0.6, 0.6]}
        self.assertEqual(scout.bounded_rate([1, 2, 3], {}, [0, 1, 2],
                                           lambda r, s: losses[r][s], loss=True), (1, 0.3))
        with self.assertRaisesRegex(ValueError, "Invalid validation"):
            scout.bounded_rate([1], {}, [0, 1], lambda *_: float("nan"), loss=True)

    def test_costed_scale_point_reuses_real_budgets_and_refuses_stacked_maxima(self) -> None:
        from scripts import run_experiment_12 as study, screen_scaling as screen
        plan = study.study_plan()
        fields = [study.cell_fields(c) for c in plan["cells"]]
        endpoints = scout.scale_endpoints(fields)
        for key in ("blocks", "width", "loops", "train_pool_size", "example_draws", "digits"):
            self.assertEqual(max(c[key] for c in fields if c["cell"] in endpoints), max(c[key] for c in fields))
        point = screen.scale_point(plan, 256, 2, 4, 12, 1_048_576, 24_000)
        config = TrainConfig(**point["config"])
        self.assertEqual((config.steps, config.budget), (24_000, 192_000))
        self.assertEqual(point["parameters"], next(c["parameters"] for c in fields if c["width"] == 256))
        with self.assertRaisesRegex(ValueError, "envelope"):
            screen.scale_point(plan, 512, 8, 16, 16, 1_048_576, 384_000)

    def test_quick_screen_isolated_replay_and_two_seed_coverage(self) -> None:
        from scripts import run_experiment_12 as study, screen_scaling as screen
        plan = study.study_plan(smoke=True)
        plan["selection_seeds"] = [601, 602]
        cell = plan["cells"][0]
        cell["config"]["evaluations"] = 10
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            self.assertEqual(screen.quick_cell(root, cell, plan, {})["status"], "pending")
            self.assertFalse((root / "runs").exists())
            (root / "runs").mkdir()
            with study.study_lock(root / "runs" / "research-factory.lock"):
                with self.assertRaisesRegex(RuntimeError, "Study lock exists"):
                    screen.quick_cell(root, cell, plan, {}, train=True)
            result = screen.quick_cell(root, cell, plan, {}, train=True)
            self.assertEqual(result["trials"], 2 * len(cell["grid"]))
            self.assertEqual(result["updates_per_trial"], 3)
            self.assertEqual(screen.quick_cell(root, cell, plan, {}), result)
            self.assertEqual(screen.quick_cell(root, cell, plan, {}, percent=20)["status"], "pending")
            longer = screen.quick_cell(root, cell, plan, {}, train=True, percent=20)
            self.assertEqual(longer["updates_per_trial"], 5)
            self.assertEqual(screen.quick_cell(root, cell, plan, {}, percent=20), longer)
            self.assertFalse(list(root.rglob("eval-test*")))
            self.assertFalse(list(root.rglob("checkpoint.pt")))
            self.assertFalse(list(root.rglob("metrics.json")))

    def test_shortlist_never_uses_test_scores_for_selection_and_charges_full_restarts(self) -> None:
        from scripts.benchmark_scout import shortlist
        group = [{"cell": name, "quick_accuracy": preview, "test_mean": test, "quick_seconds": 5,
                  "full_seconds": 60, "confirm_seconds": 40}
                 for name, preview, test in [("a", 70, 40), ("b", 60, 50), ("c", 50, 90)]]
        result = shortlist(group, "quick")
        self.assertEqual(result["top"], ["a", "b"])
        self.assertEqual(result["gap"], 40)
        self.assertAlmostEqual(result["saving"], 100 * (1 - 215/300))
        self.assertLess(shortlist(group[:2], "quick")["saving"], 0)


class MultidimensionalScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_screen_keeps_full_cell_budgets_but_uses_under_ten_percent_of_updates(self) -> None:
        from scripts import run_experiment_12 as study, screen_scaling as screen
        plan = study.study_plan()
        configs = screen.screen_configs(plan)
        self.assertEqual(len(configs), len(plan["cells"]))
        minimum_updates = 0
        for cell in plan["cells"]:
            config = configs[cell["id"]]
            seed = plan["selection_seeds"][0]
            self.assertEqual(config, replace(TrainConfig(**cell["config"]), init_seed=seed, data_seed=seed))
            repeats = len(cell["grid"]) * len(plan["selection_seeds"]) + len(plan["confirmation_seeds"])
            minimum_updates += repeats * config.steps
        self.assertLess(sum(c.steps for c in configs.values()), 0.10 * minimum_updates)

    def test_screen_is_validation_only_restartable_and_excludes_the_registered_worker(self) -> None:
        from scripts import run_experiment_12 as study, screen_scaling as screen
        plan = study.study_plan(smoke=True)
        plan["cells"] = [c for c in plan["cells"] if c["id"] in ("baseline", "digits-4")]
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            runs = root / "runs"
            runs.mkdir()
            with study.study_lock(runs / "exp12-smoke.lock"):
                with self.assertRaisesRegex(RuntimeError, "Study lock exists"):
                    screen.train_screen(root, plan)
                self.assertEqual(screen.preview(root, plan, training.environment(torch.device("cpu"))), [])
            rows = screen.train_screen(root, plan)
            self.assertEqual(len(rows), 2)
            self.assertFalse(list(runs.rglob("eval-test*.json")))
            self.assertFalse((runs / "exp12-smoke-select").exists())
            self.assertFalse((runs / "exp12-smoke").exists())
            with mock.patch.object(training, "train", side_effect=AssertionError("unexpected retraining")):
                self.assertEqual(screen.train_screen(root, plan), rows)

    def test_scaling_plan_preserves_exposure_and_separates_the_matched_budget_sweep(self) -> None:
        from scripts import run_experiment_12 as study
        from loopbudget.model import CONTEXT
        plan = study.study_plan()
        cells = {c["id"]: TrainConfig(**c["config"]) for c in plan["cells"]}
        baseline = cells["baseline"]
        self.assertFalse(set(plan["selection_seeds"]) & set(plan["confirmation_seeds"]))
        for name, config in cells.items():
            self.assertLessEqual(config.length, CONTEXT)
            if not name.startswith("high-loops-") and name != "budget-bridge":
                self.assertEqual(config.steps, baseline.steps)
                self.assertEqual(config.batch_size, baseline.batch_size)
            if name.startswith("high-loops-"):
                self.assertEqual(config.budget, 4 * baseline.budget)
                self.assertEqual((config.width, config.blocks, config.digits),
                                 (baseline.width, baseline.blocks, baseline.digits))
        for name, field in (("width-512", "width"), ("digits-16", "digits"),
                            ("pool-1048576", "train_pool_size")):
            self.assertEqual(replace(cells[name], **{field: getattr(baseline, field)}), baseline)
        depth = cells["blocks-8"]
        self.assertEqual(replace(depth, blocks=baseline.blocks, budget=baseline.budget), baseline)
        flops = [training_flops(c) for name, c in cells.items() if name.startswith("high-loops-")]
        self.assertLess((max(flops) - min(flops)) / max(flops), 0.004)

    def test_staged_selection_confirmation_and_mixed_length_exports_reject_tampering(self) -> None:
        from scripts import run_experiment_12 as study, screen_scaling as screen
        plan = study.study_plan(smoke=True)
        plan["cells"] = [c for c in plan["cells"] if c["id"] in ("baseline", "digits-4")]
        plan["stages"] = ["capacity", "length"]
        device = torch.device("cpu")
        source = training.environment(device)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            results.mkdir()
            for stage in plan["stages"]:
                choices = study.select_stage(root, results, plan, stage, source, device, lambda _: None)
                evidence = study.confirm_stage(root, plan, stage, choices, source, device, lambda _: None)
                study.freeze(results / f"complete-{stage}.json", evidence)
            rows = study.collect(root, results, plan, source)
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertEqual(row["test_c4"] is None, row["digits"] == 3)
                self.assertEqual(row["common_accuracy"], row["test_c2"])
            self.assertFalse(list((root / "runs" / "exp12-smoke-select").glob("*\\eval-test*.json")))
            preview = screen.preview(root, plan, source)
            self.assertEqual([r["cell"] for r in preview], ["baseline", "digits-4"])
            for row in preview:
                self.assertEqual((row["seed"], row["lr"]), (plan["selection_seeds"][0], 0.001))
            study.write_results(root, results, plan, source)
            self.assertIn("SMOKE ONLY", (results / "analysis.md").read_text(encoding="utf-8"))
            self.assertTrue((results / "scaling.png").is_file())
            choices = study.select_stage(root, results, plan, "capacity", source, device, lambda _: None)
            changed_path = next(iter(choices["baseline"]["selection_sha256"]))
            (root / changed_path).write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Changed rate-selection evidence"):
                study.collect(root, results, plan, source)


class IsoflopTests(unittest.TestCase):
    LATTICE = [(loops, budget) for budget in (24_000, 48_000, 96_000, 192_000, 384_000)
               for loops in (1, 2, 4, 8)]

    def test_loss_evaluation_matches_the_training_loss_and_is_written_once(self) -> None:
        torch.manual_seed(0)
        config = TrainConfig(digits=3, width=16, heads=2, blocks=1, loops=2, budget=8,
                             batch_size=4, evaluations=1, eval_per_bucket=5)
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            training.train(config, run, device, log=lambda message: None)
            path = training.evaluate_losses(run, "test", device, 6, eval_seed=11)
            report = json.loads(path.read_text(encoding="utf-8"))
            _, model = training.load_run(run, device)
            model.eval()
            for cascade, problems in evaluation_set("test", 3, 6, 11).items():
                inputs, targets = to_tensors(problems, device)
                with torch.no_grad():
                    expected = loss_for(model, inputs, targets).item()
                self.assertAlmostEqual(report["losses"][str(cascade)], expected, places=5)
            self.assertEqual((report["trained_loops"], report["eval_seed"], report["per_bucket"]),
                             (2, 11, 6))
            with self.assertRaises(FileExistsError):
                training.evaluate_losses(run, "test", device, 6, eval_seed=11)

    def test_quadratic_optimum_interpolates_or_falls_back_to_the_best_point(self) -> None:
        xs = [0.0, 1.0, 2.0, 3.0]
        x, interior = isoflop.quadratic_optimum(xs, [(x - 1.3) ** 2 for x in xs])
        self.assertAlmostEqual(x, 1.3)
        self.assertTrue(interior)
        x, interior = isoflop.quadratic_optimum(xs, [-(x - 2.2) ** 2 for x in xs], minimize=False)
        self.assertAlmostEqual(x, 2.2)
        self.assertEqual(isoflop.quadratic_optimum(xs, [4.0, 3.0, 2.0, 1.0]), (3.0, False))
        self.assertEqual(isoflop.quadratic_optimum(xs, [1.0, 2.0, 2.0, 1.0]), (0.0, False))
        values = {(loops, 1): (math.log2(loops) - 1.5) ** 2 for loops in (1, 2, 4, 8)}
        [(best, interior)] = isoflop.optimal_loops(values).values()
        self.assertAlmostEqual(best, 2 ** 1.5)

    def test_h16_needs_every_seed_to_agree_and_a_twofold_change(self) -> None:
        budgets = [24_000, 48_000, 96_000, 192_000, 384_000]
        rising = dict(zip(budgets, [1.5, 2.0, 3.0, 4.0, 6.0]))
        falling = dict(zip(budgets, [6.0, 4.0, 3.0, 2.0, 1.5]))
        decision = isoflop.decide_h16(rising, [rising, rising])
        self.assertEqual(decision["verdict"], "supported")
        self.assertAlmostEqual(decision["ratio"], 4.0)
        self.assertEqual(isoflop.decide_h16(rising, [rising, falling])["verdict"], "not supported")
        self.assertEqual(isoflop.decide_h16(falling, [falling, falling])["verdict"],
                         "optimal loops shrink with compute")
        shallow = dict(zip(budgets, [2.0, 2.2, 2.5, 3.0, 3.5]))
        self.assertEqual(isoflop.decide_h16(shallow, [shallow, shallow])["verdict"], "not supported")

    def test_h17_compares_update_and_compute_thresholds_per_rate(self) -> None:
        def runs(learned):
            return [{"lr": lr, "updates": budget // (2 * loops), "block_steps": budget,
                     "learned": learned(lr, loops, budget)}
                    for lr in (1e-3, 3e-3) for loops, budget in self.LATTICE]

        by_updates = isoflop.decide_h17(runs(lambda lr, l, b: b // (2 * l) >= (6000 if lr == 1e-3 else 3000)))
        self.assertEqual((by_updates["verdict"], by_updates["errors"]["updates"]), ("supported", 0))
        self.assertGreater(by_updates["errors"]["block_steps"], 0)
        self.assertEqual(by_updates["by_rate"][3e-3]["updates"]["threshold"], 3000)
        by_compute = isoflop.decide_h17(runs(lambda lr, l, b: b >= 96_000))
        self.assertEqual(by_compute["verdict"], "compute gates learning")

    def test_separable_fit_recovers_known_constants_and_its_optimal_loop_count(self) -> None:
        updates = [budget // (2 * loops) for loops, budget in self.LATTICE]
        loops = [loops for loops, _ in self.LATTICE]
        u0 = math.exp(sum(math.log(u) for u in updates) / len(updates))
        truth = {"E": 0.05, "A": 0.4, "B": 0.3, "alpha": 0.5, "beta": 1.0, "u0": u0}
        losses = isoflop.predict_separable(truth, updates, loops)
        fit = isoflop.fit_separable(updates, loops, losses)
        for key in ("E", "A", "B", "alpha", "beta"):
            self.assertAlmostEqual(fit[key], truth[key], places=4)
        self.assertAlmostEqual(fit["exponent"], 1 / 3, places=4)
        budget = 96_000
        candidates = [2 ** (i / 1000) for i in range(0, 6001)]
        predicted = isoflop.predict_separable(fit, [budget / (2 * l) for l in candidates], candidates)
        brute = candidates[int(predicted.argmin())]
        self.assertAlmostEqual(isoflop.separable_optimal_loops(fit, budget), brute, delta=0.01 * brute)

    def test_runner_selects_the_lowest_validation_loss_and_breaks_ties_low(self) -> None:
        from scripts import run_experiment_11 as study
        self.assertEqual(study.pick_rate({1e-3: [0.5, 0.7], 3e-3: [0.4, 0.6], 6e-3: [0.9, 0.1]}), 3e-3)
        self.assertEqual(study.pick_rate({6e-3: [0.2], 1e-3: [0.2]}), 1e-3)
        plan = study.study_plan()
        self.assertEqual(sorted(c["updates"] for c in plan["cells"])[::19], [1500, 192_000])


class StackedTrainingTests(unittest.TestCase):
    BASE = TrainConfig(digits=3, width=16, heads=2, blocks=1, loops=2, budget=96, batch_size=4,
                       evaluations=2, eval_per_bucket=4)

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_batch_encoding_matches_the_reference_tensors(self) -> None:
        rng = random.Random(3)
        for digits, answer_format in ((4, "plain"), (12, "reversed"), (6, "carries")):
            problems = [sample_train(rng, digits, None) for _ in range(9)]
            inputs, targets = to_tensors(problems, torch.device("cpu"), answer_format)
            sequences = ensemble.encode_batch(problems, answer_format)
            scored = torch.arange(targets.shape[1]) >= len(problems[0].prompt) - 1
            self.assertTrue(torch.equal(sequences[:, :-1], inputs))
            self.assertTrue(torch.equal(sequences[:, 1:].masked_fill(~scored, IGNORE), targets))

    def test_stacked_adamw_matches_each_clipped_member_and_freezes_inactive_ones(self) -> None:
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            rng, rates = random.Random(4), [1e-3, 3e-3, 1e-2]
            models = []
            for seed in range(len(rates)):
                torch.manual_seed(seed)
                models.append(LoopedTransformer(16, 2, 1, 2))
            stacked = ensemble.StackedTransformer([LoopedTransformer(16, 2, 1, 2) for _ in rates])
            with torch.no_grad():
                for k, model in enumerate(models):
                    for name, p in model.named_parameters():
                        stacked.weight(name)[k].copy_(p)
            optimizers = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01) for m, lr in zip(models, rates)]
            optimizer = ensemble.StackedAdamW(list(stacked.parameters()), len(rates), 0.01)
            optimizer.lr.copy_(torch.tensor(rates))
            for _ in range(4):
                batches = [to_tensors([sample_train(rng, 3, None) for _ in range(4)], torch.device("cpu"))
                           for _ in rates]
                for model, opt, (inputs, targets) in zip(models, optimizers, batches):
                    opt.zero_grad()
                    loss_for(model, inputs, targets).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), ensemble.MAX_NORM)
                    opt.step()
                losses = ensemble.member_losses(stacked(torch.stack([b[0] for b in batches])),
                                                torch.stack([b[1] for b in batches]))
                for p in stacked.parameters():
                    p.grad = None
                losses.sum().backward()
                grads = [p.grad for p in stacked.parameters()]
                with torch.no_grad():
                    norm = torch.stack([g.pow(2).flatten(1).sum(1) for g in grads]).sum(0).sqrt()
                    for g in grads:
                        g.mul_(ensemble._per_member((ensemble.MAX_NORM / (norm + 1e-6)).clamp(max=1.0), g))
                optimizer.step(grads)
            for k, model in enumerate(models):
                for name, p in model.named_parameters():
                    torch.testing.assert_close(stacked.weight(name)[k], p.detach(), rtol=0, atol=1e-10)
            before = [p.detach().clone() for p in stacked.parameters()]
            optimizer.step([torch.ones_like(p) for p in stacked.parameters()], torch.tensor([True, False, True]))
            self.assertEqual(optimizer.steps.tolist(), [5, 4, 5])
            for p, old in zip(stacked.parameters(), before):
                self.assertTrue(torch.equal(p[1], old[1]))
                self.assertFalse(torch.equal(p[0], old[0]))
        finally:
            torch.set_default_dtype(default)

    def test_group_members_write_the_records_train_writes(self) -> None:
        from scripts.run_experiment_10 import read_record
        cpu = torch.device("cpu")
        configs = [replace(self.BASE, lr=1e-3, init_seed=1, data_seed=1),
                   replace(self.BASE, lr=3e-3, init_seed=1, data_seed=1),
                   replace(self.BASE, lr=1e-3, init_seed=2, data_seed=2)]
        source = training.environment(cpu)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            group = [root / "group" / training.run_name(c) for c in configs]
            results = ensemble.train_group(configs, group, cpu, log=lambda _: None)
            for config, run, result in zip(configs, group, results):
                reference = training.train(config, root / "single" / training.run_name(config), cpu,
                                           log=lambda _: None)
                self.assertEqual(set(result) - {"ensemble"}, set(reference))
                self.assertEqual(result["config"], reference["config"])
                self.assertEqual([h["step"] for h in result["history"]], [h["step"] for h in reference["history"]])
                for mine, theirs in zip(result["history"], reference["history"]):
                    self.assertAlmostEqual(mine["train_loss"], theirs["train_loss"], places=4)
                self.assertFalse(read_record(run, config, source)["failed"])
            with self.assertRaises(FileExistsError):
                ensemble.train_group(configs, group, cpu, log=lambda _: None)

    def test_a_diverged_member_fails_alone(self) -> None:
        from scripts.run_experiment_10 import read_record
        cpu = torch.device("cpu")
        configs = [replace(self.BASE, init_seed=seed, data_seed=seed) for seed in (1, 2, 3)]
        real = ensemble.initial_state

        def poisoned(config, device):
            model, rng = real(config, device)
            if config.init_seed == 2:
                with torch.no_grad():
                    model.head.weight.fill_(math.nan)
            return model, rng

        with tempfile.TemporaryDirectory() as directory:
            runs = [Path(directory) / training.run_name(c) for c in configs]
            with mock.patch.object(ensemble, "initial_state", side_effect=poisoned):
                results = ensemble.train_group(configs, runs, cpu, log=lambda _: None)
            self.assertIsNone(results[1])
            self.assertTrue(read_record(runs[1], configs[1], training.environment(cpu))["failed"])
            for k in (0, 2):
                self.assertTrue(all(math.isfinite(h["train_loss"]) for h in results[k]["history"]))
                self.assertFalse(read_record(runs[k], configs[k], training.environment(cpu))["failed"])

    def test_wsd_holds_the_peak_then_decays_linearly_to_the_cosine_floor(self) -> None:
        config = replace(self.BASE, budget=2000, schedule="wsd")
        start = config.steps - round(training.WSD_COOLDOWN * config.steps)
        warmup = max(1, round(config.warmup * config.steps))
        cosine = replace(config, schedule="cosine")
        self.assertEqual([learning_rate(config, s) for s in range(1, warmup + 1)],
                         [learning_rate(cosine, s) for s in range(1, warmup + 1)])
        self.assertEqual({learning_rate(config, s) for s in range(warmup, start + 1)}, {config.lr})
        decay = [learning_rate(config, s) for s in range(start, config.steps + 1)]
        self.assertTrue(all(a > b for a, b in zip(decay, decay[1:])))
        self.assertAlmostEqual(decay[-1], config.final_lr * config.lr)
        self.assertAlmostEqual(learning_rate(config, (start + config.steps) / 2), (decay[0] + decay[-1]) / 2)
        self.assertTrue(training.run_name(config).endswith("-wsd"))
        self.assertNotIn("schedule", cosine.as_dict())
        self.assertEqual(TrainConfig(**config.as_dict()), config)
        with self.assertRaises(ValueError):
            replace(config, schedule="linear")

    def test_queued_study_waits_for_the_campaigns_final_done_and_holds_no_lock(self) -> None:
        from scripts import after_campaign
        from scripts import run_experiment_14 as study
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            runs.mkdir()
            log = runs / "campaign-pipeline.log"
            self.assertIn("Done", after_campaign.campaign_hold(root))
            log.write_text("2026-12-30 12:00:03 Done: Registered campaign limit reached.\n"
                           "2026-12-31 02:23:15 Stage research: verifying prior evidence\n", encoding="utf-8")
            self.assertIn("Done", after_campaign.campaign_hold(root))
            with log.open("a", encoding="utf-8") as file:
                file.write("2027-01-02 09:00:00 Done: Campaign window closed\n\n")
            (runs / "factory-readme.lock").touch()
            self.assertIsNone(after_campaign.campaign_hold(root))
            (runs / "exp12.lock").touch()
            self.assertIn("exp12.lock", after_campaign.campaign_hold(root))

            def release(_seconds):
                self.assertFalse((runs / "exp14.lock").exists())
                self.assertFalse((runs / "research-factory.lock").exists())
                (runs / "exp12.lock").unlink()

            with (mock.patch.object(study.subprocess, "check_output", return_value="HEAD"),
                  mock.patch.object(study, "environment", return_value={"git_commit": "abc", "git_dirty": False}),
                  mock.patch.object(study, "verify_source"),
                  mock.patch.object(factory, "published_hold", return_value=None),
                  mock.patch.object(factory, "local_hold", return_value=None),
                  mock.patch.object(factory.time, "sleep", side_effect=release),
                  mock.patch.object(study, "resolve_device", return_value=torch.device("cpu")),
                  mock.patch.object(study, "run_study") as start):
                messages = []
                study.watch(root, messages.append)
            self.assertIn("exp12.lock", messages[0])
            start.assert_called_once()
            self.assertEqual(sorted(p.name for p in runs.glob("*.lock")), ["factory-readme.lock"])

    def test_between_rounds_study_defers_the_campaign_only_after_its_current_round(self) -> None:
        from scripts import after_campaign
        from scripts import run_experiment_14 as study
        from scripts import run_campaign
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            runs.mkdir()
            log = runs / "campaign-pipeline.log"
            for name in ("campaign-controller.lock", "factory-readme.lock", "exp14.lock"):
                (runs / name).touch()
            self.assertIn("deferred", after_campaign.boundary_hold(root, "exp14.lock"))
            log.write_text("2026-12-31 05:00:00 Published: verified through round 92\n", encoding="utf-8")
            self.assertIn("deferred", after_campaign.boundary_hold(root, "exp14.lock"))
            self.assertIn("exp14.lock", after_campaign.boundary_hold(root, "other.lock"))
            (runs / "exp14.lock").unlink()
            # The campaign defers with exactly this message while any study lock exists.
            (runs / "exp14.lock").touch()
            end, window, _ = run_campaign.campaign.limits()
            self.assertEqual(run_campaign.disposition(root, end - window - timedelta(hours=1)),
                             ("wait", after_campaign.DEFERRED.removeprefix("Waiting: ")))
            (runs / "exp14.lock").unlink()

            def round_ends(_seconds):
                # The running round ignores study locks; the next round sees one and defers.
                self.assertTrue((runs / "exp14.lock").exists())
                self.assertFalse((runs / "research-factory.lock").exists())
                if (runs / "exp12.lock").exists():
                    (runs / "exp12.lock").unlink()
                else:
                    with log.open("a", encoding="utf-8") as file:
                        file.write(f"2026-12-31 05:00:31 {after_campaign.DEFERRED}\n")

            def run_study(*_args):
                self.assertTrue((runs / "exp14.lock").exists())
                self.assertTrue((runs / "research-factory.lock").exists())

            (runs / "exp12.lock").touch()
            with (mock.patch.object(study.subprocess, "check_output", return_value="HEAD"),
                  mock.patch.object(study, "environment", return_value={"git_commit": "abc", "git_dirty": False}),
                  mock.patch.object(study, "verify_source"),
                  mock.patch.object(factory, "published_hold", return_value=None),
                  mock.patch.object(factory, "local_hold", return_value=None),
                  mock.patch.object(factory.time, "sleep", side_effect=round_ends) as sleep,
                  mock.patch.object(study, "resolve_device", return_value=torch.device("cpu")),
                  mock.patch.object(study, "run_study", side_effect=run_study) as start):
                messages = []
                study.watch(root, messages.append, between_rounds=True)
            self.assertEqual(sleep.call_count, 2)
            self.assertIn("exp14.lock", messages[0])
            self.assertIn("exp12.lock", messages[1])
            start.assert_called_once()
            self.assertEqual(sorted(p.name for p in runs.glob("*.lock")),
                             ["campaign-controller.lock", "factory-readme.lock"])

    def test_replicas_adopt_the_fastest_faithful_trainer(self) -> None:
        from scripts import run_experiment_14 as study

        def summary(shift, bias, speed, verdicts=5):
            return {"median_shift": shift, "mean_log_loss_ratio": bias, "speedup": speed, "verdict_matches": verdicts}

        faithful = summary(0.1, 0.01, 2.0)
        self.assertEqual(study.decide({"fp32": faithful, "fp16": summary(0.3, 0.03, 3.5)})["adopted"], "fp16")
        self.assertEqual(study.decide({"fp32": faithful, "fp16": summary(0.4, 0.03, 3.5)})["adopted"], "fp32")
        self.assertEqual(study.decide({"fp32": faithful, "fp16": summary(0.1, 0.07, 3.5)})["adopted"], "fp32")
        self.assertEqual(study.decide({"fp32": faithful, "fp16": summary(0.1, 0.01, 3.5, 3)})["adopted"], "fp32")
        slow = study.decide({"fp32": summary(0.1, 0.01, 1.2), "fp16": summary(0.1, 0.01, 1.4)})
        self.assertEqual((slow["adopted"], slow["wsd_precision"]), ("production", "fp32"))
        drifted = study.decide({"fp32": summary(None, 0.01, 2.0), "fp16": summary(0.1, 0.01, 3.5)})
        self.assertEqual((drifted["h23a_fp32_faithful"], drifted["h23b_fp16_faithful"], drifted["adopted"],
                          drifted["wsd_precision"]), (False, False, "production", None))
        self.assertTrue(study.decide_wsd(summary(0.3, -0.2, 1), 0.1)["h24_wsd_equivalent"])
        for case, floor in ((summary(0.4, 0.0, 1), 0.1), (summary(0.1, 0.06, 1), 0.1), (summary(0.1, 0.0, 1), None)):
            self.assertFalse(study.decide_wsd(case, floor)["h24_wsd_equivalent"])

    def test_replica_contrast_pairs_tests_by_arm_and_seed(self) -> None:
        from scripts import run_experiment_14 as study
        reference = {"round": 81, "outcome": {"verdict": "interior", "optimal_loops": 2.0},
                     "selection": {"rates": {"loops-1": 3e-3, "loops-2": 1e-3}}, "pilots": [{"wall_seconds": 30}],
                     "tests": [{"arm": "loops-1", "seed": 1, "test_loss": 0.5, "wall_seconds": 10},
                               {"arm": "loops-2", "seed": 1, "test_loss": 0.4, "wall_seconds": 10}]}
        replica = {"round": 81, "label": "fp16", "outcome": {"verdict": "interior", "optimal_loops": 4.0},
                   "selection": {"rates": {"loops-1": 3e-3, "loops-2": 3e-3}}, "pilots": [{"wall_seconds": 6}],
                   "tests": [{"arm": "loops-1", "seed": 1, "test_loss": 0.5 * math.exp(0.1), "wall_seconds": 4},
                             {"arm": "loops-2", "seed": 1, "diverged": True, "wall_seconds": 2}]}
        result = study.contrast(reference, replica)
        self.assertEqual((result["shift"], result["rate_matches"], result["pairs"]), (1.0, 1, 1))
        self.assertAlmostEqual(result["mean_log_loss_ratio"], 0.1)
        missing = study.contrast(reference, {**replica, "outcome": {"verdict": "diverged"}})
        self.assertIsNone(missing["shift"])
        self.assertFalse(missing["verdict_match"])
        summary = study.summarize([result, result, missing])
        self.assertEqual(summary["median_shift"], 1.0)
        self.assertAlmostEqual(summary["speedup"], 50 / 12)
        self.assertIsNone(study.summarize([result, missing])["median_shift"])

    def test_update_gate_fits_a_threshold_and_scores_by_the_registered_rules(self) -> None:
        from scripts import update_gate as gate
        runs = [{"updates": u, "flops": 1e14, "digits": 8, "width": 128, "loops": 1, "learned": u >= 8_000}
                for u in (1_000, 2_000, 4_000, 6_000, 7_000, 9_000, 11_000, 16_000, 32_000) for _ in range(3)]
        beta = gate.fit(runs, "gate")
        self.assertLess(abs(math.log2(gate.threshold(beta, 8, 128) / 8_000)), 0.5)
        self.assertEqual(gate.gate_class({1: 0.9, 2: 0.4, 4: 0.1, 8: 0.0}, [1, 2, 4, 8]), "closed")
        self.assertEqual(gate.gate_class({1: 0.9, 2: 0.8, 4: 0.3, 8: 0.1}, [1, 2, 4, 8]), "partial")
        self.assertEqual(gate.gate_class({2: 0.9, 4: 0.8, 8: 0.7, 16: 0.6}, [2, 4, 8, 16]), "open")

        def called(kind, right, runs=12, better=True):
            low, high = (0.1, 0.9) if better else (0.9, 0.1)
            return {"gate_class": kind, "class_correct": right, "gate_log_loss": low, "compute_log_loss": high,
                    "run_losses": {"gate": [low] * runs, "compute": [high] * runs, "free": [0.5] * runs},
                    "run_hits": [True] * runs}

        five = [called("closed", True)] * 3 + [called("open", True), called("open", False)]
        result = gate.verdicts(five)
        self.assertEqual((result["h25_1"], result["h25_2"], result["h25_2_correct"]), ("supported", "supported", 4))
        self.assertEqual(gate.verdicts(five[2:])["h25_2"], "not supported")
        self.assertTrue(gate.verdicts(five[:3])["h25_2"].startswith("inconclusive"))
        self.assertTrue(gate.verdicts(five[:3])["h25_1"].startswith("inconclusive"))
        self.assertEqual(gate.verdicts([called("closed", True, better=False)] * 4)["h25_1"], "not supported")
        partial = {**called("partial", None), "class_correct": None}
        self.assertTrue(gate.verdicts([partial] * 4)["h25_2"].startswith("inconclusive"))

    def test_update_gate_reports_pilot_only_slices_without_scoring_them(self) -> None:
        from scripts import update_gate as gate
        record = json.loads((gate.OUT / "forecast.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(gate, "CAMPAIGN", Path(temp)):
            for number, line, target, verdict in ((99, "D", 8, "cost-limited"), (100, "F", 2, "diverged")):
                folder = gate.CAMPAIGN / f"round-{number}"
                folder.mkdir()
                plan = {"policy": gate.looplaw.POLICY, "slot": "2027-01-02T00:00:00+00:00",
                        "question": gate.looplaw._question(line, target, [])}
                done = {"tests": [], "outcome": {"verdict": verdict}}
                (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
                (folder / "complete.json").write_text(json.dumps(done), encoding="utf-8")
            result = gate.score(record)
        self.assertEqual((result["runs"], result["slices"]), (0, []))
        self.assertEqual([(s["slice"], s["verdict"]) for s in result["unscored"]],
                         [(19, "cost-limited"), (21, "diverged")])


if __name__ == "__main__":
    unittest.main()
