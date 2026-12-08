from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import torch

from loopbudget.analysis import (arm_scores, best_loops, compare_arms, evaluate_hypotheses,
                                 final_scores, loop_slope, onset_steps, select_learning_rates,
                                 select_onset_rates)
from loopbudget.cli import main
from loopbudget.explore import faithfulness, implied_answer
from loopbudget.data import (IGNORE, VOCAB, Problem, cascade_probabilities, encode,
                             evaluation_set, input_length, output_text, sample_train,
                             sample_with_cascade, split_of, to_tensors)
from loopbudget.model import LoopedTransformer, exact_match, generate, loss_for
from loopbudget import train as training
from loopbudget.train import (DivergedError, TrainConfig, initial_state, learning_rate, sweep,
                              training_flops)


class DataTests(unittest.TestCase):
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
        rng = random.Random(1)
        self.assertTrue(all(split_of(p.a, p.b, 4) == "train"
                            for p in (sample_train(rng, 4) for _ in range(2000))))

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
            with redirect_stdout(io.StringIO()) as second:
                main(sweep)
            self.assertEqual(second.getvalue().count("skip finished"), 2)
            with redirect_stdout(io.StringIO()):
                main(["evaluate", "--runs", str(runs), "--split", "test", "--per-bucket", "5",
                      "--device", "cpu"])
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
            self.assertEqual(failed, ["b1-l2-B4-lr0.001-s0"])
            self.assertEqual(scores[(4, 1, 2, 1e-3)], {0: {k: 0.0 for k in range(4)}})
            self.assertIn((4, 1, 1, 1e-3), scores)
            self.assertEqual(onset_steps(runs, threshold=0.0),
                             {(1, 1, 1e-3): {0: 4}, (1, 2, 1e-3): {0: None}})
            self.assertEqual(onset_steps(runs, threshold=1.01)[(1, 1, 1e-3)], {0: None})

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


if __name__ == "__main__":
    unittest.main()
