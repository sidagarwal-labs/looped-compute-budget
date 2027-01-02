from datetime import timedelta
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from loopbudget import campaign, compute95, coverage, dashboard, frontier, looplaw, transferlaw
from loopbudget.data import evaluation_set
from scripts import run_campaign as runner


def origin(verdict="candidate", batch=64):
    return {"loop_verdict": verdict, "batch": batch}


def history_for(start, verdicts):
    history = []
    for verdict in verdicts:
        question, _ = campaign.next_question(start, history)
        if question is None:
            raise AssertionError("Unexpected end of research path")
        history.append({"question": question, "outcome": {"verdict": verdict}})
    return history


class CampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_coverage_starts_only_after_review_and_respects_cost_and_remaining_admissions(self):
        previous = Path(__file__).resolve().parents[1] / "results" / "campaign"
        history = []
        for n in range(1, coverage.AFTER + 1):
            path = previous / f"round-{n:02}"
            history.append(runner.summary(runner.read(path / "plan.json"), runner.read(path / "complete.json")))
        settings = dict(agenda=True, scale=True, c95=True)
        self.assertIsNone(campaign.next_question(origin(), history, **settings)[0])
        with self.assertRaisesRegex(ValueError, "reviewed"):
            campaign.next_question(origin(), history[:-1], **settings, transfer=True)
        plans = []
        for number in range(73, 81):
            p = runner.register(origin(), history, {}, campaign.START, "prev", transfer=True, timed=True, **settings)
            design = p["design"]
            plans.append(design)
            self.assertEqual(p["start"], number - frontier.AFTER)
            self.assertEqual(p["question"], coverage.question(number))
            arms = list(design["arms"].values())
            self.assertLessEqual(max(a["flops"] for a in arms) / min(a["flops"] for a in arms), 1.025)
            self.assertLessEqual(len(arms) * (len(design["pilot_seeds"]) + len(design["confirmation_seeds"])), 18)
            if design["task"] == "addition":
                self.assertEqual({a["config"]["loops"] for a in arms}, {1, 3, 5})
                self.assertEqual(len({a["parameters"] for a in arms}), 1)
                self.assertEqual({a["config"]["hard_percent"] for a in arms}, {p["question"]["percent"]})
            else:
                self.assertEqual(arms[0]["steps"], arms[1]["steps"])
                self.assertEqual(len(arms[0]["block_order"]), len(arms[1]["block_order"]))
                self.assertEqual(arms[1]["parameters"], arms[2]["parameters"])
            history.append(runner.summary(p, {"outcome": {"verdict": "inconclusive"}}))
        for panel in (plans[:4], plans[5:]):
            self.assertEqual(len({tuple(d["confirmation_seeds"]) for d in panel}), 1)
            self.assertEqual(len({d["test_seed"] for d in panel}), 1)
        self.assertEqual(len({d["arms"]["candidate"]["parameters"] for d in plans[5:]}), 3)
        self.assertIsNone(campaign.next_question(origin(), history, transfer=True, **settings)[0])
        history.pop()
        history[-1]["extra_starts"] = 1
        self.assertIsNone(campaign.next_question(origin(), history, transfer=True, **settings)[0])
        history = history[:74]
        for r in history[-2:]:
            r["outcome"]["verdict"] = "cost-limited"
        self.assertIsNone(campaign.next_question(origin(), history, transfer=True, **settings)[0])

    def test_coverage_forecast_never_fits_holdouts_or_turns_pilots_into_results(self):
        def entry(number, gaps):
            return {"question": coverage.question(number), "outcome": {
                "paired_gaps": gaps, "eligible": [True] * 5, "verdict": "inconclusive"}}

        endpoints = [entry(73, [.05] * 5), entry(74, [-.01] * 5)]
        before = coverage.forecast(endpoints)
        self.assertIn("supported", before[0])
        after = coverage.forecast(endpoints + [entry(75, [.3] * 5), entry(76, [-.2] * 5)])
        self.assertTrue(all(new.startswith(frozen) for new, frozen in zip(after, before)))
        transfer = endpoints + [entry(n, ([.017] if n == 76 else [.037]) * 5) for n in range(75, 81)]
        self.assertIn("criterion met", coverage.forecast(transfer)[-1])
        transfer[-1]["outcome"] = {"verdict": "cost-limited"}
        self.assertIn("criterion not met", coverage.forecast(transfer)[-1])
        self.assertIn("opposite direction", coverage.forecast([entry(73, [0] * 5), entry(74, [.05] * 5)])[0])
        endpoints[1]["outcome"] = {"verdict": "cost-limited"}
        self.assertIn("unscored", coverage.forecast(endpoints)[0])

    def test_coverage_confirmation_rejects_duplicate_seeds_and_ignores_trace_loss_for_direction(self):
        q = coverage.question(77)
        plan = coverage.design(q, 77)
        pilots = [{"seed": plan["pilot_seeds"][0], "arm": name, "lr": arm["rates"][0],
                   "validation_one_hop": 100, "validation_hard": 100, "validation_loss": 0.1, "wall_seconds": 200}
                  for name, arm in plan["arms"].items()]
        self.assertIsNone(campaign.select(plan, pilots)["skip"])
        for p in pilots:
            p["wall_seconds"] = 610
        self.assertEqual(campaign.select(plan, pilots)["skip"], "cost-limited")
        seeds = plan["confirmation_seeds"]
        rows = [{"arm": key, "seed": s, "validation_one_hop": 99, "test_hard": acc, "test_loss": loss,
                 "wall_seconds": 100} for s in seeds for key, acc, loss in
                (("reference", 70, 0.1), ("candidate", 80, 0.2), ("control", 65, 0.01))]
        self.assertEqual(runner.outcome(q, rows, seeds)["verdict"], "candidate")
        rows[-1]["seed"] = seeds[0]
        with self.assertRaisesRegex(ValueError, "confirmation"):
            runner.outcome(q, rows, seeds)

    def test_previous_evidence_controls_batch_transfer_and_first_unseen_budget(self):
        self.assertNotEqual(campaign.next_question(origin("candidate"), [])[0]["budget"],
                            campaign.next_question(origin("reference"), [])[0]["budget"])
        start = origin(batch=128)
        q, _ = campaign.next_question(start, [])
        self.assertEqual((q["axis"], q["digits"]), ("transfer", 12))
        for verdict, expected in (("candidate", 128), ("inconclusive", 64)):
            follow, _ = campaign.next_question(start, history_for(start, [verdict]))
            self.assertEqual((follow["axis"], follow["batch"]), ("loops", expected))

    def test_scale_panel_pairs_seeds_and_preserves_old_stop_and_new_limit(self):
        closed = Path(__file__).resolve().parents[1] / "results" / "campaign"
        old = []
        for n in range(1, frontier.AFTER + 1):
            folder = closed / f"round-{n:02}"
            old.append(runner.summary(runner.read(folder / "plan.json"), runner.read(folder / "complete.json")))
        self.assertIsNone(campaign.next_question(origin(), old, agenda=True)[0])
        plan = runner.register(origin(), old, {}, campaign.START, "parent", timed=True, scale=True)
        self.assertEqual((plan["round"], plan["start"]), (39, 1))
        first = plan["design"]
        following = old + [runner.summary(plan, {"outcome": {"verdict": "inconclusive"}})]
        second = runner.register(origin(), following, {}, campaign.START, "next", timed=True, scale=True)["design"]
        for key in ("pilot_seeds", "confirmation_seeds", "test_seed"):
            self.assertEqual(first[key], second[key])
        arms = list(first["arms"].values()) + list(second["arms"].values())
        self.assertEqual(len({tuple(a["block_order"]) for a in arms}), 4)
        for key in ("steps", "draws", "parameters", "flops"):
            self.assertEqual(len({a[key] for a in arms}), 1)
        exhausted = old + [{"extra_starts": 1}] * (campaign.MAX_ROUNDS // 2)
        self.assertIsNone(campaign.next_question(origin(), exhausted, scale=True)[0])

    def test_scale_saturation_increases_length_and_underlearning_prioritizes_data(self):
        def path(verdicts):
            rounds = []
            for v in verdicts:
                q, _ = frontier.next_question(rounds)
                rounds.append({"round": frontier.AFTER + len(rounds) + 1, "question": q, "outcome": {"verdict": v}})
            return frontier.next_question(rounds)[0]

        hard = path(["ceiling", "inconclusive"])
        self.assertEqual((hard["axis"], hard["digits"]), ("placement", 12))
        more = path(["learning-limited", "inconclusive"])
        a, b = frontier.models(more)
        self.assertEqual(more["axis"], "exposure")
        self.assertGreater(b.steps, a.steps)
        self.assertEqual(a.placement, b.placement)
        pool = path(["reference", "inconclusive"])
        self.assertEqual((pool["layout"], pool["axis"]), ("late", "pool"))
        a, b = frontier.models(pool)
        self.assertEqual(a.steps, b.steps)
        self.assertGreater(b.train_pool_size, a.train_pool_size)
        bigger = path(["reference", "inconclusive", "candidate"])
        self.assertEqual(bigger["axis"], "double-pool")
        larger_base, enlarged = frontier.models(bigger)
        self.assertEqual(b, larger_base)
        self.assertGreater(enlarged.train_pool_size, larger_base.train_pool_size)
        self.assertEqual(path(["reference", "inconclusive", "candidate", "candidate"])["axis"], "stream")
        wide = path(["candidate", "inconclusive", "inconclusive", "candidate"])
        self.assertEqual(wide["axis"], "wider")
        a, b = frontier.models(wide)
        self.assertGreater(b.width, a.width)
        self.assertEqual(a.steps, b.steps)
        self.assertIsNone(path(["cost-limited", "cost-limited"]))

    def test_scale_selects_on_validation_loss_and_separates_accuracy_from_loss(self):
        q, _ = frontier.next_question([])
        plan = campaign.design(q, 39)
        rows = [{"arm": name, "seed": seed, "lr": rate, "validation_c0": 100, "wall_seconds": 100,
                 "validation_hard": 75 if rate == min(arm["rates"]) else 85, "validation_loss": rate * 100}
                for name, arm in plan["arms"].items() for rate in arm["rates"] for seed in plan["pilot_seeds"]]
        self.assertEqual(campaign.select(plan, rows)["rates"]["reference"], min(plan["arms"]["reference"]["rates"]))
        tests = [{"arm": arm, "seed": s, "test_hard": acc, "test_loss": loss, "validation_c0": 100,
                  "wall_seconds": 50} for s in plan["confirmation_seeds"]
                 for arm, acc, loss in (("reference", 88, 0.14), ("candidate", 80, 0.10))]
        result = runner.outcome(q, tests, plan["confirmation_seeds"])
        self.assertEqual((result["verdict"], result["lower_loss_pairs"], result["positive_pairs"]),
                         ("candidate", 5, 0))
        for row in tests:
            row["test_hard"] = 96
        self.assertEqual(runner.outcome(q, tests, plan["confirmation_seeds"])["verdict"], "ceiling")
        for row in rows:
            row["wall_seconds"] = 620
        self.assertEqual(campaign.select(plan, rows)["skip"], "cost-limited")

    def test_c95_preserves_the_panel_and_resumes_the_original_queue_within_budget(self):
        rounds = [{"round": 46, "question": {"axis": "placement", "digits": 12},
                   "outcome": {"verdict": "inconclusive"}}]
        self.assertEqual(frontier.next_question(rounds, c95=True), frontier.next_question(rounds))
        second, _ = frontier.next_question(rounds)
        rounds.append({"round": 47, "question": second, "outcome": {"verdict": "inconclusive"}})
        deferred = frontier.next_question(rounds)
        for digits in (8, 12, 16):
            plans = []
            for _ in range(2):
                q, _ = frontier.next_question(rounds, c95=True)
                number = rounds[-1]["round"] + 1
                self.assertEqual(q["digits"], digits)
                plans.append(campaign.design(q, number))
                rounds.append({"round": number, "question": q, "outcome": {"verdict": "inconclusive"}})
            for key in ("pilot_seeds", "confirmation_seeds", "test_seed"):
                self.assertEqual(plans[0][key], plans[1][key])
            arms = [arm for plan in plans for arm in plan["arms"].values()]
            self.assertEqual({a["config"]["loops"] for a in arms}, {1, 2, 3, 5})
            self.assertEqual(len({a["parameters"] for a in arms}), 1)
            for a in arms:
                c = runner.TrainConfig(**a["config"])
                self.assertTrue(c.hard_mix and c.record_validation_outcomes)
                self.assertEqual((c.placement, a["rates"]), ("middle", [0.001]))
                self.assertEqual(c.steps * c.applications, c.evaluations * frontier.C95_INTERVAL)
        self.assertEqual(frontier.next_question(rounds, c95=True), deferred)
        for r in rounds[-2:]:
            r["outcome"]["verdict"] = "cost-limited"
        self.assertIsNone(frontier.next_question(rounds, c95=True)[0])
        exhausted = [{}] * frontier.AFTER + [{"extra_starts": 1}] * (campaign.MAX_ROUNDS // 2)
        self.assertIsNone(campaign.next_question(origin(), exhausted, scale=True, c95=True)[0])

    def test_c95_handoff_must_preserve_the_predecessor_and_allowance(self):
        source = Path(__file__).resolve().parents[1] / "results" / "campaign"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "results" / "campaign"
            for name in ("cadence.json", "factory.json", "timing.json", "scale.json", "round-02/complete.json",
                         "round-05/complete.json", "round-34/recovery.json", "round-34/complete.json",
                         "round-38/complete.json"):
                target = folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                # Legacy handoffs sign the Windows worker's original bytes, not Git's normalized blobs.
                target.write_text((source / name).read_text(encoding="utf-8"), encoding="utf-8", newline="\r\n")
            previous = folder / "round-46"
            previous.mkdir()
            runner.freeze(previous / "plan.json", {"round": 46})
            runner.freeze(previous / "complete.json", {"next": {"axis": "edges"}})
            handoff = {"order": 177, "policy": frontier.C95_POLICY, "after_round": 46,
                       "previous_revision": runner.SCALE_CONTROLLER, "controller_revision": "e" * 40,
                       "parent_sha256": runner.sha256(previous / "complete.json"),
                       "max_starts": campaign.MAX_ROUNDS, "end": campaign.END.isoformat()}
            path = folder / "c95.json"
            runner.freeze(path, handoff)
            with patch.object(runner, "PLACEMENT_PLAN_SHA256", runner.sha256(previous / "plan.json")):
                self.assertEqual(runner.controller(runner.continuation(root)), handoff["controller_revision"])
                for changed in ({"parent_sha256": "0" * 64}, {"max_starts": campaign.MAX_ROUNDS + 1}):
                    path.write_text(json.dumps({**handoff, **changed}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Invalid C95 handoff"):
                        runner.continuation(root)

    def test_c95_measures_real_carries_and_does_not_impute_or_count_transient_hits_twice(self):
        config = runner.TrainConfig(digits=3, blocks=4, placement="middle", loops=3, budget=19_200,
                                    evaluations=4, eval_per_bucket=20, record_validation_outcomes=True)
        problems = evaluation_set("validation", 3, config.eval_per_bucket)[2]
        miss = next(i for i, p in enumerate(problems) if p.ripple == 2)
        nearly = "".join("0" if i == miss else "1" for i in range(len(problems)))
        perfect = "1" * len(problems)
        history = [{"step": 600 * i, "block_steps": 4800 * i,
                    "validation": {"2": bits.count("1") / len(problems)}, "outcomes": {"2": bits}}
                   for i, bits in enumerate((nearly, perfect, nearly, perfect), 1)]
        record = {"history": history, "validation": {"buckets": {"2": {"correct": len(problems), "outcomes": perfect}}}}
        row = compute95.profile(config, record)["2"]
        self.assertEqual((row["cascade_first"], row["ripple_first"], row["ripple_repeat"]), (4800, 9600, None))
        self.assertEqual(compute95.median_hit([None, 9600, None, 4800, 14400]), 14400)
        self.assertIsNone(compute95.median_hit([None, 9600, None, 4800, None]))
        history[0]["outcomes"]["2"] = perfect
        with self.assertRaisesRegex(ValueError, "outcomes"):
            compute95.profile(config, record)
        history.pop(0)
        with self.assertRaisesRegex(ValueError, "checkpoints"):
            compute95.profile(config, record)

    def test_c95_can_distinguish_two_perfect_endpoints_but_never_declares_censored_pairs_wins(self):
        q = {"grid": "scale", "axis": "c95-deep", "layout": "middle",
             "batch": 64, "digits": 8, "budget": 192_000}
        plan = campaign.design(q, 48)
        pilots = [{"arm": arm, "seed": seed, "lr": 0.001, "validation_c0": 100, "wall_seconds": 200,
                   "validation_hard": 100, "validation_loss": 0.001}
                  for arm in plan["arms"] for seed in plan["pilot_seeds"]]
        self.assertIsNone(campaign.select(plan, pilots)["skip"])
        for p in pilots:
            p["wall_seconds"] = 1000
        self.assertEqual(campaign.select(plan, pilots)["skip"], "cost-limited")
        seeds = plan["confirmation_seeds"]
        rows = [{"arm": arm, "seed": seed, "test_hard": 100, "test_loss": 0.00001, "validation_c0": 100,
                 "estimated_flops": plan["arms"][arm]["flops"], "wall_seconds": 200,
                 "c95": {str(k): {"ripple_n": 80, "ripple_repeat": long if k == 6 else 48000}
                         for k in plan["primary_cascades"]}}
                for seed in seeds for arm, long in (("reference", 96000), ("candidate", 48000))]
        rows[0]["c95"]["6"]["ripple_repeat"] = None
        finding = runner.outcome(q, rows, seeds)
        self.assertEqual((finding["verdict"], finding["c95"]["candidate"]), ("candidate", 4))
        rows[3]["c95"]["6"]["ripple_repeat"] = None
        self.assertEqual(runner.outcome(q, rows, seeds)["verdict"], "inconclusive")
        for row in rows:
            row["c95"]["6"]["ripple_repeat"] = 48000 if row["arm"] == "reference" else 96000
        self.assertEqual(runner.outcome(q, rows, seeds)["verdict"], "reference")

    def test_loop_outcome_changes_shared_depth_and_layer_outcome_changes_width_control(self):
        for result, loops in (("candidate", 4), ("reference", 2), ("inconclusive", 2)):
            history = history_for(origin(), [result])
            q, _ = campaign.next_question(origin(), history)
            reference, candidate = campaign.design(q, 2)["arms"].values()
            self.assertEqual(reference["config"]["loops"], loops)
            self.assertEqual((candidate["config"]["blocks"], candidate["config"]["loops"]), (2 * loops, 1))
            self.assertEqual((reference["steps"], reference["flops"]), (candidate["steps"], candidate["flops"]))
            for winner in ("reference", "candidate"):
                history = history_for(origin(), [result, winner])
                q, _ = campaign.next_question(origin(), history)
                left, right = campaign.design(q, 3)["arms"].values()
                self.assertEqual(left, candidate if winner == "candidate" else reference)
                self.assertEqual(left["steps"], right["steps"])
                self.assertLess(abs(right["flops"] / left["flops"] - 1), 0.025)
                self.assertGreater(right["config"]["width"], left["config"]["width"])

    def test_new_evidence_changes_the_follow_up_without_treating_a_lucky_seed_as_a_win(self):
        start = origin()
        q, _ = campaign.next_question(start, [])
        seeds = list(range(5))
        for scores, verdict, depth in (([92] * 5, "candidate", 4), ([64] * 5, "reference", 2),
                                       ([100, 85, 80, 80, 80], "inconclusive", 2)):
            rows = [{"arm": arm, "seed": seed, "test_hard": value, "test_loss": 0.04,
                     "validation_c0": 100, "wall_seconds": 20}
                    for seed in seeds for arm, value in (("reference", 80), ("candidate", scores[seed]))]
            result = runner.outcome(q, rows, seeds)
            self.assertEqual(result["verdict"], verdict)
            follow, _ = campaign.next_question(start, [{"question": q, "outcome": result}])
            self.assertEqual(follow["loops"], depth)

    def test_saturation_hardens_the_task_underlearning_increases_budget_and_plateau_stops(self):
        start = origin()
        first, _ = campaign.next_question(start, [])
        harder, _ = campaign.next_question(start, history_for(start, ["ceiling"]))
        longer, _ = campaign.next_question(start, history_for(start, ["learning-limited"]))
        self.assertGreater(harder["digits"], first["digits"])
        self.assertGreater(longer["budget"], first["budget"])
        for path in (["time limit"], ["learning-limited", "inconclusive"], ["ceiling", "ceiling"]):
            self.assertIsNone(campaign.next_question(start, history_for(start, path))[0])
        for winner in ("reference", "candidate"):
            path = history_for(start, [winner] * 42)
            self.assertIsNone(campaign.next_question(start, path)[0])
            self.assertEqual(len({(r["question"]["digits"], r["question"]["budget"]) for r in path
                                  if r["question"]["axis"] == "loops"}), 14)

    def test_factory_retires_only_the_uninformative_line_and_preserves_global_stops(self):
        start = origin("inconclusive")
        reviewed = history_for(start, ["candidate", "inconclusive", "reference", "inconclusive", "inconclusive"])
        self.assertIsNone(campaign.next_question(start, reviewed)[0])
        first, _ = campaign.next_question(start, reviewed, agenda=True)
        self.assertEqual((first["axis"], first["loops"], first["budget"]), ("width", 4, 288000))
        original = campaign.design(reviewed[2]["question"], 3)
        replication = campaign.design(first, 6)
        for key, arm in replication["arms"].items():
            old = original["arms"][key]
            self.assertEqual(arm["config"], old["config"])
            self.assertLess(min(arm["rates"]), min(old["rates"]))
            self.assertIn(min(old["rates"]), arm["rates"])
        self.assertTrue(set(original["confirmation_seeds"]).isdisjoint(replication["confirmation_seeds"]))
        self.assertNotEqual(original["test_seed"], replication["test_seed"])

        for verdict, expected in (("inconclusive", 12), ("reference", 37), ("time limit", 1)):
            history = reviewed.copy()
            tested = []
            for _ in range(campaign.MAX_ROUNDS):
                q, _ = campaign.next_question(start, history, agenda=True)
                if q is None:
                    break
                tested.append((q["axis"], q["digits"], q["budget"]))
                history.append({"question": q, "outcome": {"verdict": verdict}})
            self.assertEqual(len(tested), expected)
            self.assertEqual(len(set(tested)), expected)
            if verdict == "inconclusive":
                self.assertEqual([q[0] for q in tested[:3]], ["width", "width", "layers"])
                self.assertEqual(tested[-1][1], 12)

    def test_screen_skips_unlearned_or_unaffordable_comparisons_before_test(self):
        plan = campaign.design(campaign.next_question(origin(), [])[0], 1)
        pilots = [{"arm": arm, "seed": seed, "lr": lr, "validation_c0": 98,
                   "validation_hard": 85, "wall_seconds": 200}
                  for arm, settings in plan["arms"].items() for seed in plan["pilot_seeds"]
                  for lr in settings["rates"]]
        self.assertIsNone(campaign.select(plan, pilots)["skip"])
        for row in pilots:
            if row["arm"] == "candidate":
                row["validation_c0"] = 60
        self.assertEqual(campaign.select(plan, pilots)["skip"], "learning-limited")
        for row in pilots:
            row["wall_seconds"] = 1000
        self.assertEqual(campaign.select(plan, pilots)["skip"], "time limit")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            campaign.select(plan, pilots[:-1])

    def test_trial_must_fit_before_and_after_a_resource_wait(self):
        config = runner.TrainConfig(digits=12, blocks=8, loops=1, budget=336_000)
        reserve = campaign.trial_reserve("candidate", 1.04e15, [
            {"arm": "candidate", "wall_seconds": 508}, {"arm": "reference", "wall_seconds": 790}])
        with (tempfile.TemporaryDirectory() as directory, patch.object(runner.efficiency, "verify_source"),
              patch.object(runner.factory, "published_hold", return_value=None),
              patch.object(runner.efficiency, "sweep", side_effect=AssertionError("launched a late trial"))):
            root = Path(directory)
            for left in (75, reserve + 10):
                clock = [0]

                def wait(seconds):
                    clock[0] += seconds

                with (patch.object(runner.factory, "local_hold", side_effect=["insufficient free GPU memory", None]),
                      patch.object(runner.time, "sleep", side_effect=wait),
                      patch.object(runner.time, "monotonic", side_effect=lambda: clock[0]),
                      self.assertRaises(runner.factory.AdmissionTimeout)):
                    runner.efficiency.measure(root, {"smoke": False}, config, {}, torch.device("cpu"),
                                              left, lambda _: None, pilot=False, reserve=reserve)
                self.assertEqual(clock[0], max(0, left - reserve))
            self.assertFalse((root / "runs").exists())

    def test_late_successful_resource_check_does_not_authorize_training(self):
        with (patch.object(runner.time, "monotonic", side_effect=[0, 31]),
              self.assertRaises(runner.factory.AdmissionTimeout)):
            runner.factory.wait_until_ready(lambda: None, 90, lambda _: None, reserve=60)

    def test_deferral_requires_a_clean_boundary_even_when_the_prior_checks_pass(self):
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "runs").mkdir()
            prior = root / "results" / "experiment-13"
            prior.mkdir(parents=True)
            runner.freeze(prior / "complete.json", {})
            plan = runner.register(origin(), [], {}, campaign.START, None, smoke=True, timed=True)
            plan["round"] = runner.RECOVERED_ROUND + 1
            plan["start"] = plan["round"] + 1
            with patch.object(runner.efficiency, "measure", side_effect=runner.factory.AdmissionTimeout()):
                runner.execute(root, plan, [], device, 0, lambda _: None)
            now = campaign.START + timedelta(minutes=30)
            change = {"timing_revision": "a" * 40}
            with (patch.object(runner, "continuation", return_value=change),
                  patch.object(runner.factory, "local_hold", return_value=None),
                  patch.object(runner.factory, "published_hold", return_value="order disabled") as order):
                self.assertEqual(runner.disposition(root, now), ("wait", "order disabled"))
                order.return_value = None
                self.assertEqual(runner.disposition(root, now)[0], "ready")
                self.assertEqual(runner.disposition(root, campaign.END)[0], "done")
                partial = root / "runs" / f"campaign-{plan['round']:02}-reference" / "unexpected"
                partial.mkdir(parents=True)
                with (patch.object(runner.efficiency, "measure", side_effect=AssertionError("unsafe retry")),
                      self.assertRaisesRegex(ValueError, "partial or extra")):
                    runner.execute(root, plan, [], device, 0, lambda _: None, resume=True)
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    runner.disposition(root, now)

    def test_safe_handoff_replays_17_trials_and_runs_only_the_last_one(self):
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = runner.register(origin(), [], runner.environment(device), campaign.START, None,
                                   smoke=True, timed=True)
            folder = root / "results" / "campaign" / "round-01"
            measure = runner.efficiency.measure
            seen = []

            def held(*args, **kwargs):
                seen.append((kwargs["group"], args[2].init_seed, args[2].lr))
                if len(seen) == 18:
                    raise runner.factory.AdmissionTimeout("hold consumed the remaining window")
                return measure(*args, **kwargs)

            deadline = time.monotonic() + campaign.WINDOW.total_seconds()
            history = []
            with patch.object(runner.efficiency, "measure", side_effect=held):
                runner.execute(root, plan, history, device, deadline, lambda _: None)
                pending, used = campaign.window_files(root, 1)
                self.assertEqual(runner.read(pending)["completed"], 17)
                self.assertFalse((folder / "complete.json").exists())
                self.assertFalse(history)
                preserved = {p: runner.sha256(p) for p in root.rglob("*") if p.is_file() and p != pending}
                runner.execute(root, plan, history, device, deadline, lambda _: None, resume=True)
                self.assertEqual(len(seen), 19)
                self.assertEqual(seen[-1], seen[-2])
                self.assertTrue(used.exists())
                self.assertFalse(pending.exists())
                self.assertTrue(all(runner.sha256(p) == digest for p, digest in preserved.items()))
                self.assertEqual(campaign.starts(history), 2)
                self.assertEqual(len(runner.read(folder / "complete.json")["tests"]), 10)
                with self.assertRaisesRegex(ValueError, "consumed"):
                    runner.execute(root, plan, history, device, deadline, lambda _: None, resume=True)
            receipt = runner.read(used)
            self.assertLess(receipt["remaining_seconds"], campaign.WINDOW.total_seconds())
            receipt["remaining_seconds"] += 1
            used.write_text(json.dumps(receipt), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Changed continuation"):
                runner.compare_round(root, folder, plan, None, 0, print)

    def test_in_flight_timeout_and_exhausted_start_allowance_cannot_create_retries(self):
        device = torch.device("cpu")
        for failure, expected in [(TimeoutError("training interrupted"), TimeoutError),
                                  (runner.factory.AdmissionTimeout("held"), ValueError)]:
            with (tempfile.TemporaryDirectory() as directory,
                  patch.object(runner.efficiency, "measure", side_effect=failure)):
                root = Path(directory)
                (root / "runs").mkdir()
                plan = runner.register(origin(), [], {}, campaign.START, None, smoke=True, timed=True)
                plan["start"] = campaign.MAX_ROUNDS
                with self.assertRaises(expected):
                    runner.execute(root, plan, [], device, 0, lambda _: None)
                self.assertFalse(any(path.exists() for path in campaign.window_files(root, 1)))
        exhausted = [{"extra_starts": 1}] + [{}] * (campaign.MAX_ROUNDS - 2)
        self.assertIsNone(campaign.next_question(origin(), exhausted, agenda=True)[0])

    def test_single_slot_controller_waits_for_previous_work_and_rejects_partial_rounds(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runner.factory, "published_hold", return_value=None), \
                patch.object(runner.factory, "local_hold", return_value=None):
            root = Path(temp)
            now = campaign.START
            self.assertEqual(runner.disposition(root, now)[0], "wait")
            previous = root / "results" / "experiment-13"
            previous.mkdir(parents=True)
            (previous / "complete.json").write_text("{}", encoding="utf-8")
            (root / "runs").mkdir()
            with runner.study_lock(root / "runs" / "research-factory.lock"):
                self.assertEqual(runner.disposition(root, now)[0], "wait")
            self.assertEqual(runner.disposition(root, now)[0], "ready")
            folder = root / "results" / "campaign" / "round-01"
            folder.mkdir(parents=True)
            runner.freeze(folder / "plan.json", {"slot": now.isoformat()})
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                runner.disposition(root, now)
            runner.freeze(folder / "complete.json", {"next": {"axis": "layers"}})
            self.assertEqual(runner.disposition(root, now + timedelta(minutes=10))[0], "wait")
            self.assertEqual(runner.disposition(root, now + campaign.SLOT)[0], "ready")
            self.assertEqual(runner.disposition(root, campaign.END - timedelta(hours=1))[0], "done")

    def test_read_only_replay_never_scores_missing_test_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            device = torch.device("cpu")
            source = runner.environment(device)
            plan = runner.efficiency.study_plan(smoke=True)
            config = runner.TrainConfig(**plan["configs"][0])
            runner.efficiency.measure(root, plan, config, source, device, time.monotonic() + 60,
                                      lambda _: None, pilot=False)
            path = next(root.rglob("eval-test.json"))
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                runner.recorded(root, "exp13", plan, config, source, False)
            self.assertFalse(path.exists())

    def test_continuous_handoff_admits_same_slot_without_overriding_holds_or_stops(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runner.factory, "published_hold", return_value=None), \
                patch.object(runner.factory, "local_hold", return_value=None) as resource:
            root = Path(temp)
            previous = root / "results" / "experiment-13"
            previous.mkdir(parents=True)
            runner.freeze(previous / "complete.json", {})
            runs = root / "runs"
            runs.mkdir()
            folder = root / "results" / "campaign" / "round-01"
            folder.mkdir(parents=True)
            now = campaign.START + timedelta(hours=2)
            runner.freeze(folder / "plan.json", {"slot": campaign.START.isoformat()})
            runner.freeze(folder / "complete.json", {"next": {"axis": "layers"}})
            self.assertEqual(runner.disposition(root, now)[0], "wait")
            change = {"cadence": "continuous", "after_round": 1, "previous_revision": runner.ORIGINAL_CONTROLLER,
                      "controller_revision": "b" * 40, "parent_sha256": runner.sha256(folder / "complete.json")}
            runner.freeze(folder.parent / "cadence.json", change)
            self.assertEqual(runner.disposition(root, now), ("ready", now.isoformat()))
            with runner.study_lock(runs / "research-factory.lock"):
                self.assertEqual(runner.disposition(root, now)[0], "wait")
            resource.return_value = "GPU busy with other work"
            self.assertEqual(runner.disposition(root, now), ("wait", resource.return_value))
            self.assertEqual(runner.disposition(root, campaign.END)[0], "done")
            folder2 = folder.parent / "round-02"
            folder2.mkdir()
            runner.freeze(folder2 / "complete.json", {"next": None, "lesson": "plateau"})
            self.assertEqual(runner.disposition(root, now), ("done", "plateau"))
            (folder / "complete.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cadence handoff"):
                runner.disposition(root, now)

    def test_continuous_replay_preserves_prior_round_and_requires_the_new_revision(self):
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, "compare_round") as compare:
            root = Path(temp)
            folder = root / "results" / "campaign"
            source = {"git_commit": runner.ORIGINAL_CONTROLLER, "git_dirty": False, "device": "cuda"}
            compare.return_value = {"outcome": {"verdict": "ceiling"}}
            with patch.object(runner, "verify_source"):
                plan = runner.register(origin(), [], source, campaign.START, None)
                runner.execute(root, plan, [], device, 0, lambda _: None)
                history, parent = runner.replay(root, origin())
                change = {"cadence": "continuous", "after_round": 1, "previous_revision": source["git_commit"],
                          "controller_revision": "e" * 40, "parent_sha256": parent}
                runner.freeze(folder / "cadence.json", change)
                migrated = {**source, "git_commit": change["controller_revision"]}
                plan = runner.register(origin(), history, migrated, campaign.START + timedelta(hours=1),
                                       parent, continuous=True)
                runner.execute(root, plan, history, device, 0, lambda _: None)
            self.assertEqual(len(runner.replay(root, origin())[0]), 2)
            self.assertEqual(runner.sha256(folder / "round-01" / "complete.json"), parent)
            plan["source"]["git_commit"] = "a" * 40
            (folder / "round-02" / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "order, predecessor or question"):
                runner.replay(root, origin())

    def test_supervisor_waits_between_eligible_rounds_and_exits_on_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            messages = []
            states = [("wait", "Experiment 13"), ("ready", "slot 1"),
                      ("wait", "slot consumed"), ("ready", "slot 2"), ("done", "plateau")]
            with (patch.object(runner, "disposition", side_effect=states),
                  patch.object(runner, "verify_source") as verify,
                  patch.object(runner.subprocess, "run") as launch,
                  patch.object(runner.time, "sleep")):
                runner.watch(root, {}, messages.append)
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(messages[-1], "Done: plateau")

    def test_factory_handoff_only_opens_the_reviewed_boundary_and_keeps_safety_holds(self):
        with (tempfile.TemporaryDirectory() as temp,
              patch.object(runner.factory, "local_hold", return_value=None),
              patch.object(runner.factory, "published_hold", return_value=None) as order):
            root = Path(temp)
            now = campaign.START + 3 * campaign.SLOT
            runs = root / "runs"
            runs.mkdir()
            prior = root / "results" / "experiment-13"
            prior.mkdir(parents=True)
            runner.freeze(prior / "complete.json", {})
            folder = root / "results" / "campaign"
            for number in range(1, 6):
                current = folder / f"round-{number:02}"
                current.mkdir(parents=True)
                runner.freeze(current / "plan.json", {"slot": campaign.START.isoformat(), "round": number,
                                                       "question": {"axis": "layers", "digits": 8}})
                runner.freeze(current / "complete.json", {"next": None, "lesson": "review",
                                                           "outcome": {"verdict": "inconclusive"}})
            parent = current / "complete.json"
            digest = runner.sha256(parent)
            runner.freeze(folder / "cadence.json", {
                "after_round": 2, "cadence": "continuous", "parent_sha256": digest,
                "previous_revision": runner.ORIGINAL_CONTROLLER, "controller_revision": runner.CONTINUOUS_CONTROLLER})
            self.assertEqual(runner.disposition(root, now), ("done", "review"))
            runner.freeze(folder / "factory.json", {
                "policy": "rate-controls-v1", "order": 177, "after_round": 5, "parent_sha256": digest,
                "previous_revision": runner.CONTINUOUS_CONTROLLER, "controller_revision": "e" * 40})
            with self.assertRaisesRegex(ValueError, "Invalid factory handoff"):
                runner.disposition(root, now)
            with patch.object(runner, "REVIEWED_SHA256", digest):
                self.assertEqual(runner.disposition(root, now)[0], "ready")
                order.return_value = "order held"
                self.assertEqual(runner.disposition(root, now), ("wait", "order held"))
                (runs / "campaign-controller.lock").touch()
                pipeline = {"name": "campaign", "status": "waiting", "event": "Waiting: order held",
                            "quiet_minutes": 0, "active": []}
                state = dashboard.campaign_summary(root, [pipeline], [], now)
                self.assertEqual((state["status"], state["next"]["axis"]), ("waiting", "width"))
                self.assertEqual(runner.sha256(parent), digest)
                successor = folder / "round-06"
                successor.mkdir()
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    runner.disposition(root, now)
                runner.freeze(successor / "complete.json", {"next": None, "lesson": "time limit"})
                self.assertEqual(runner.disposition(root, now), ("done", "time limit"))

    def test_factory_publication_failure_requests_input_without_blocking_next_comparison(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            change = {"controller_revision": "a" * 40, "factory_revision": "e" * 40}
            folder = root / "results" / "campaign"
            for number in range(1, 6):
                done = folder / f"round-{number:02}"
                done.mkdir(parents=True)
                (done / "complete.json").touch()
            states = [("ready", "deferred"), ("ready", "first"), ("ready", "second"), ("done", "end")]

            def launch(*args, **kwargs):
                active = folder / f"round-{len(list(folder.glob('round-*/complete.json'))) + 1:02}"
                if active.exists() or active.name == "round-07":
                    active.mkdir(exist_ok=True)
                    (active / "complete.json").touch()
                else:
                    active.mkdir()

            with (patch.object(runner, "continuation", return_value=change),
                  patch.object(runner, "disposition", side_effect=states),
                  patch.object(runner, "verify_source"), patch.object(runner, "verify_handoff"),
                  patch.object(runner, "replay", side_effect=[([{}] * 6, "a"), ([{}] * 7, "b")]),
                  patch.object(runner, "report"), patch.object(runner.time, "sleep"),
                  patch.object(runner.subprocess, "run", side_effect=launch),
                  patch.object(runner.factory_review, "publish", side_effect=[OSError("offline"), None]) as publish,
                  patch.object(runner.factory_review, "notify") as notify):
                runner.watch(root, {"git_commit": "e" * 40}, lambda _: None)
            self.assertEqual([c.args[1] for c in publish.call_args_list], [6, 7])
            self.assertEqual([c.args[0] for c in notify.call_args_list], ["publication", "finished"])

    def test_readme_publishes_only_after_the_report_and_leaves_main_clean_on_failure(self):
        publisher = runner.factory_review
        source = Path(__file__).resolve().parents[1] / "results" / "campaign"
        with tempfile.TemporaryDirectory() as temp, patch.object(publisher, "REPO", str(Path(temp) / "remote")):
            root = (Path(temp) / "study").resolve()
            folder = root / "results" / "campaign"
            (folder / "round-39").mkdir(parents=True)

            def git(*args):
                return publisher.command("git", "--no-pager", *args, cwd=root)

            git("init", "--quiet", "--bare", publisher.REPO + ".git")
            git("init", "--quiet", "-b", "main")
            git("config", "user.name", "Test factory")
            git("config", "user.email", "factory@example.invalid")
            git("remote", "add", "origin", publisher.REPO + ".git")
            page = root / "README.md"
            original = "Human intro\n\n<!-- factory:latest -->\nOld\n<!-- /factory:latest -->\n\nManual notes\n"
            page.write_text(original, encoding="utf-8")
            (folder / "scale.json").write_bytes((source / "scale.json").read_bytes())
            git("add", "--", "README.md", "results/campaign/scale.json")
            git("commit", "-m", "Register the study", "-m", publisher.TRAILER)
            git("push", "origin", "HEAD:refs/heads/main")
            for name in ("plan.json", "selection.json", "complete.json"):
                (folder / "round-39" / name).write_bytes((source / "round-39" / name).read_bytes())
            (folder / "scale.md").write_text("## Round 39\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "published"):
                publisher.published_scale(root)
            publisher.publish(root, 39)
            revision, number = publisher.published_scale(root)
            (folder / "round-40").mkdir()
            pending = folder / "round-40" / "plan.json"
            pending.write_text("in progress", encoding="utf-8")
            summary = runner.readme_summary(root, revision, number)
            self.assertIn("**inconclusive**", summary)
            self.assertIn("0.0307 vs. 0.1016", summary)
            command = publisher.command

            def offline(*args, **kwargs):
                if "push" in args:
                    raise OSError("offline")
                return command(*args, **kwargs)

            with patch.object(publisher, "command", side_effect=offline), self.assertRaisesRegex(OSError, "offline"):
                publisher.publish_readme(root, revision, number, summary)
            self.assertEqual(git("rev-parse", "HEAD"), revision)
            self.assertFalse(git("status", "--porcelain", "--untracked-files=no"))
            with patch.object(publisher, "notify") as notify:
                runner.watch_readme(root, lambda _: None)
                notify.assert_not_called()
            self.assertEqual(git("diff", "--name-only", revision, "HEAD"), "README.md")
            self.assertEqual(publisher.synced_main(root), git("rev-parse", "refs/remotes/origin/main"))
            self.assertEqual(page.read_text(encoding="utf-8"), original.replace("Old", summary))
            self.assertFalse(publisher.publish_readme(root, revision, number, summary))
            self.assertEqual(pending.read_text(encoding="utf-8"), "in progress")

    def test_readme_rejects_partial_tests_and_distinguishes_a_validation_only_stop(self):
        folder = Path(__file__).resolve().parents[1] / "results" / "campaign"
        records = {name: runner.read(folder / "round-39" / name)
                   for name in ("plan.json", "selection.json", "complete.json")}
        records["scale.json"] = runner.read(folder / "scale.json")

        def show(*args, **kwargs):
            return json.dumps(records[args[-1].split("/")[-1]])

        selection, complete = records["selection.json"], records["complete.json"]
        with patch.object(runner.factory_review, "command", side_effect=show):
            complete["tests"].pop()
            with self.assertRaisesRegex(ValueError, "confirmation seeds"):
                runner.readme_summary(folder, "revision", 39)
            for pilot in selection["pilots"]:
                pilot["wall_seconds"] = 1000
            selection["selection"]["skip"] = "cost-limited"
            complete.update(tests=[], outcome={"verdict": "cost-limited"}, next=None, lesson="private notes")
            text = runner.readme_summary(folder, "revision", 39)
            self.assertIn("Validation screen only", text)
            self.assertNotIn("Hard loss", text)
            self.assertNotIn("Next question", text)
            self.assertNotIn("private notes", text)

    def test_readme_does_not_guess_which_text_it_can_replace(self):
        start, end = "<!-- factory:latest -->", "<!-- /factory:latest -->"
        for text in ("no markers", start, end + start, start + end + start + end):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "markers"):
                runner.factory_review.replace_latest(text, "new comparison")

    def test_long_carry_forecast_requires_both_gains_in_the_same_learned_pairs(self):
        plan = {"round": 52, "question": {"grid": "scale", "axis": "passes", "digits": 12, "layout": "middle"},
                "design": {"confirmation_seeds": list(range(5))}}

        def score(common, hard, misses=0):
            # Six short buckets at 0.10 and four long at 0.20 give a reference hard loss of 0.14.
            tests = [{"arm": arm, "seed": seed, "common_loss": s, "test_loss": h,
                      "validation_c0": 89 if seed < misses and arm == "candidate" else 100}
                     for seed in range(5) for arm, s, h in (("reference", 0.10, 0.14), ("candidate", common, hard))]
            return runner.long_carry_score(plan, {"tests": tests, "outcome": {"verdict": "inconclusive"}})

        self.assertEqual(score(0.10, 0.136, 1), "supported (4/5 pairs)")
        self.assertIn("unscored", score(0.10, 0.136, 2))
        self.assertIn("inconclusive", score(0.09, 0.126))  # Uniform 10% reduction.
        self.assertIn("inconclusive", score(0.15, 0.17))  # Shorter cascades just got worse.
        self.assertIn("opposed", score(0.08, 0.124))
        with self.assertRaisesRegex(ValueError, "cascade loss"):
            score(0.1, 0.05)

    def test_readme_rechecks_prior_forecasts_without_counting_other_rounds_or_pilots(self):
        pin = "a" * 40
        records = {"scale.json": {"controller_revision": pin}}
        for n, digits, axis in ((42, 8, "passes"), (43, 12, "passes"), (44, 16, "passes"), (45, 12, "mix")):
            q = {"grid": "scale", "axis": axis, "digits": digits, "layout": "late",
                 "batch": 64, "budget": 8 * frontier.STEPS[digits]}
            design = campaign.design(q, n)
            records[f"round-{n}/plan.json"] = {"round": n, "question": q, "design": design,
                                              "source": {"git_commit": pin, "git_dirty": False}}
            pilots = [{"arm": arm, "seed": s, "lr": lr, "validation_c0": 100, "validation_hard": 70,
                       "validation_loss": lr * 100, "wall_seconds": 700 if n == 44 else 100}
                      for arm, spec in design["arms"].items() for lr in spec["rates"] for s in design["pilot_seeds"]]
            picked = campaign.select(design, pilots)
            records[f"round-{n}/selection.json"] = {"pilots": pilots, "selection": picked}
            tests = []
            if not picked["skip"]:
                for seed in design["confirmation_seeds"]:
                    for arm, loss in (("reference", 0.14), ("candidate", 0.12)):
                        tests.append({"seed": seed, "arm": arm, "lr": picked["rates"][arm], "test_loss": loss,
                                      "common_loss": 0.1, "test_hard": 75, "validation_c0": 100, "wall_seconds": 90})
            result = ({"verdict": picked["skip"]} if picked["skip"] else
                      runner.outcome(q, tests, design["confirmation_seeds"]))
            records[f"round-{n}/complete.json"] = {"outcome": result, "tests": tests, "next": None}

        def show(*args, **kwargs):
            return json.dumps(records[args[-1].split(":results/campaign/")[1]])

        with patch.object(runner.factory_review, "command", side_effect=show):
            first = runner.readme_summary(Path.cwd(), "revision", 42)
            self.assertIn("12 digits untested; 16 digits untested", first)
            later = runner.readme_summary(Path.cwd(), "revision", 45)
            self.assertIn("[12 digits](results/campaign/round-43/complete.json) supported (5/5 pairs)", later)
            self.assertIn("[16 digits](results/campaign/round-44/complete.json) unscored (cost-limited)", later)
            records["round-43/complete.json"]["tests"].pop()
            with self.assertRaisesRegex(ValueError, "confirmation seeds"):
                runner.readme_summary(Path.cwd(), "revision", 45)

    def test_replay_recomputes_measured_decision_and_rejects_rewritten_learning(self):
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = runner.register(origin(), [], runner.environment(device), campaign.START, None, smoke=True)
            runner.execute(root, plan, [], device, time.monotonic() + 120, lambda _: None)
            with patch.object(runner.efficiency, "measure", side_effect=AssertionError("unexpected training")):
                history, digest = runner.replay(root, origin(), smoke=True)
            self.assertEqual(len(history), 1)
            second = runner.register(origin(), history, runner.environment(device),
                                     campaign.START + campaign.SLOT, digest, smoke=True)
            self.assertEqual(second["parent_sha256"], digest)
            self.assertFalse(set(plan["design"]["confirmation_seeds"]) & set(second["design"]["confirmation_seeds"]))
            self.assertNotEqual(plan["design"]["test_seed"], second["design"]["test_seed"])
            path = root / "results" / "campaign" / "round-01" / "complete.json"
            outcome = runner.read(path)
            outcome["lesson"] = "ignore the evidence"
            path.write_text(json.dumps(outcome), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "do not reproduce"):
                runner.replay(root, origin(), smoke=True)


class LoopLawTests(unittest.TestCase):
    """H22: IsoFLOP slices after the closed Round 80."""

    SETTINGS = dict(agenda=True, scale=True, c95=True, transfer=True, law=True)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @staticmethod
    def scored(q, optimal, verdict="interior"):
        flops = looplaw.training_flops(looplaw.TrainConfig(digits=q["digits"], width=q["width"], budget=q["budget"]))
        return {"question": q, "outcome": {"verdict": verdict, "optimal_loops": optimal, "flops": flops,
                                           "seed_optima": [optimal] * 3}}

    def test_ladder_starts_after_the_limit_shifts_windows_and_honors_stops(self):
        with self.assertRaisesRegex(ValueError, "coverage registration"):
            campaign.next_question(origin(), [{}] * 80, scale=True, c95=True, law=True)
        with self.assertRaisesRegex(ValueError, "Round 80"):
            looplaw.next_question([{}] * 79)
        recent = []
        seen = []
        while True:
            q, why = campaign.next_question(origin(), [{}] * 80 + recent, **self.SETTINGS)
            if q is None:
                break
            seen.append((q["line"], q["target"]))
            if q["line"] == "E" and q["target"] == 2:
                recent.append({"question": q, "outcome": {"verdict": "cost-limited"}})
                continue
            if q["line"] == "A" and q["target"] == 2:
                self.assertEqual(q["loops"], [2, 4, 8, 16])
                self.assertIn("window shifts up", why)
            recent.append(self.scored(q, 5.0 if q["line"] == "A" else 2.0))
        self.assertEqual(seen[:5], [("A", 1), ("B", 1), ("C", 1), ("D", 1), ("E", 1)])
        self.assertNotIn(("E", 4), seen)
        self.assertEqual(len(seen), len(looplaw.LADDER) - 1)
        self.assertEqual(seen[-6:], list(looplaw.HELD))
        self.assertIn("All registered", why)
        stalled = recent[:3] + [{"question": recent[3]["question"], "outcome": {"verdict": "cost-limited"}}] * 2
        self.assertIn("Two projected", looplaw.next_question([{}] * 80 + stalled)[1])
        full = [{"question": recent[0]["question"], "outcome": {"verdict": "interior"}}] * looplaw.MAX_STARTS
        self.assertIn("start limit", looplaw.next_question([{}] * 80 + full)[1])
        full = full[:-1]
        full[0] = {**full[0], "extra_starts": 1}
        self.assertIsNone(looplaw.next_question([{}] * 80 + full)[0])

    def test_designs_match_compute_and_pair_seeds_by_task_length(self):
        designs = {}
        plan = runner.register(origin(), [{}] * 80, {}, campaign.START, "parent", timed=True, continuous=True, **self.SETTINGS)
        for line, target in (("A", 1), ("D", 16), ("E", 4), ("B", 2), ("F", 2)):
            q = looplaw._question(line, target, [])
            design = looplaw.design(q, 81)
            designs[line] = design
            arms = list(design["arms"].values())
            self.assertEqual(set(design["arms"]), {f"loops-{n}" for n in (1, 2, 4, 8)})
            self.assertLessEqual(max(a["flops"] for a in arms) / min(a["flops"] for a in arms), 1.025)
            self.assertAlmostEqual(arms[0]["flops"] / (target * 1e14), 1, delta=0.03)
            self.assertEqual(len({a["parameters"] for a in arms}), 1)
            for a in arms:
                self.assertEqual(a["steps"] * 2 * a["config"]["loops"], q["budget"])
            self.assertFalse(set(design["pilot_seeds"]) & set(design["confirmation_seeds"]))
            looplaw.design(q, 81, smoke=True)
        self.assertEqual((plan["policy"], plan["start"], plan["prediction"]), (looplaw.POLICY, 1, None))
        for key in ("confirmation_seeds", "test_seed"):
            self.assertEqual(designs["A"][key], designs["D"][key])
            self.assertEqual(designs["A"][key], designs["E"][key])
            self.assertNotEqual(designs["A"][key], designs["B"][key])
        q = looplaw._question("A", 1, [])
        with self.assertRaisesRegex(ValueError, "Unregistered"):
            looplaw.design({**q, "budget": q["budget"] + looplaw.QUANTUM}, 81)

    def test_outcome_locates_the_vertex_and_reports_edges(self):
        q = looplaw._question("A", 1, [])
        seeds = [1, 2, 3]

        def rows(loss):
            return [{"arm": f"loops-{n}", "seed": s, "test_loss": loss(n) * (1 + s / 100), "test_hard": 80.0,
                     "wall_seconds": 10.0, "estimated_flops": 1e14, "validation_c0": 100.0}
                    for n in q["loops"] for s in seeds]

        result = runner.outcome(q, rows(lambda n: 0.1 * math.exp(0.2 * (math.log2(n) - 1.5) ** 2)), seeds)
        self.assertEqual(result["verdict"], "interior")
        self.assertAlmostEqual(result["optimal_loops"], 2 ** 1.5, places=6)
        self.assertEqual(result["learned"], [3, 3, 3, 3])
        edge = runner.outcome(q, rows(lambda n: 0.1 / n), seeds)
        self.assertEqual((edge["verdict"], edge["optimal_loops"]), ("upper edge", 8.0))
        # A concave fit falls back to the best measured count, which can be a middle one.
        middle = runner.outcome(q, rows(lambda n: {1: 0.004, 2: 0.001, 4: 0.129, 8: 0.226}[n]), seeds)
        self.assertEqual((middle["verdict"], middle["optimal_loops"], middle["interior"]),
                         ("no interior fit", 2.0, False))
        broken = rows(lambda n: 0.1)
        broken[1]["seed"] = 1
        with self.assertRaisesRegex(ValueError, "duplicate"):
            looplaw.outcome(q, broken, seeds)

    def test_decisions_wait_for_finished_lines_and_score_held_out_forecasts(self):
        n128 = looplaw.parameters(128)

        def law(q):
            c = math.log2(looplaw.training_flops(looplaw.TrainConfig(
                digits=q["digits"], width=q["width"], budget=q["budget"])) / 1e15)
            return 2 ** (1.8 + 0.5 * c + math.log2(q["digits"] / 8)
                         - 0.3 * math.log2(looplaw.parameters(q["width"]) / n128))

        recent = []
        while (q := looplaw.next_question([{}] * 80 + recent)[0]) is not None:
            if q["line"] in looplaw.HOLDOUT:
                self.assertAlmostEqual(q["forecast"]["joint"], law(q), places=6)
            if len(recent) == 10:
                interim = looplaw.forecast(recent)
                self.assertIn("pending (2 of 3", interim[0])
                self.assertIn("**pending**", interim[1])
            recent.append(self.scored(q, law(q)))
        text = "\n".join(looplaw.forecast(recent))
        self.assertIn("H22.1 replication (8 digits, width 128): **supported**. Exponent +0.500", text)
        self.assertIn("**supported: longer additions need more loops**. Mean +1.00", text)
        self.assertIn("**supported: parameters substitute for loops**", text)
        self.assertIn("+0.500 log2(C/1 PF) +1.000 log2(digits/8) -0.300 log2(N/N128)", text)
        self.assertIn("H22.4 held-out prediction: **supported**. Joint law closer on 6/6", text)
        missed = [dict(r) for r in recent]
        for r in missed[-6:]:
            r["outcome"] = {**r["outcome"], "optimal_loops": r["question"]["forecast"]["compute"]}
        self.assertIn("H22.4 held-out prediction: **not supported**", "\n".join(looplaw.forecast(missed)))

    def test_selection_excludes_diverged_pilots_and_projects_the_phase_window(self):
        q = looplaw._question("A", 1, [])
        plan = looplaw.design(q, 81)
        pilots = [{"arm": name, "lr": rate, "seed": seed, "validation_loss": rate, "validation_hard": 100.0,
                   "validation_c0": 100.0, "wall_seconds": 100.0}
                  for name, arm in plan["arms"].items() for rate in arm["rates"] for seed in plan["pilot_seeds"]]
        self.assertEqual(campaign.select(plan, pilots), {"rates": {n: 0.001 for n in plan["arms"]}, "skip": None})
        lowest = next(r for r in pilots if r["arm"] == "loops-1" and r["lr"] == 0.001)
        lowest.pop("validation_loss")
        lowest["diverged"] = True
        self.assertEqual(campaign.select(plan, pilots)["rates"]["loops-1"], 0.003)
        for r in pilots:
            if r["arm"] == "loops-8":
                r["diverged"] = True
        self.assertEqual(campaign.select(plan, pilots), {"rates": {"loops-1": 0.003, "loops-2": 0.001,
                                                                    "loops-4": 0.001, "loops-8": None},
                                                         "skip": "diverged"})
        healthy = [{**r, "wall_seconds": 1500.0, "diverged": False, "validation_loss": r["lr"]} for r in pilots]
        self.assertEqual(campaign.select(plan, healthy)["skip"], "cost-limited")

    def test_diverged_pilots_are_kept_as_evidence_but_confirmations_still_stop(self):
        q = looplaw._question("A", 1, [])
        plan = looplaw.design(q, 81)
        source = {"git_commit": "f" * 40, "git_dirty": False, "device": "cuda"}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = runner.run_config(plan["arms"]["loops-8"], 0.006, plan["pilot_seeds"][0])
            for pilot in (True, False):
                run = runner.trial_directory(root, "campaign-81-loops-8", plan, config, pilot)
                run.mkdir(parents=True)
                runner.freeze(run / "failed.json", {"config": config.as_dict(), "error": "Non-finite training loss",
                                                    "environment": source})
                runner.freeze(run / "wall.json", {"seconds": 12.5})
            row = runner.recorded(root, "campaign-81-loops-8", plan, config, source, True)
            self.assertEqual((row["diverged"], row["wall_seconds"], row["updates"]), (True, 12.5, config.steps))
            with self.assertRaisesRegex(ValueError, "Divergence"):
                runner.recorded(root, "campaign-81-loops-8", plan, config, source, False)
            with self.assertRaisesRegex(ValueError, "Divergence"):
                runner.recorded(root, "campaign-81-loops-8", {**plan, "diverged_pilots": None}, config, source, True)

    def test_handoff_requires_the_closed_limit_stop_and_the_registered_allowance(self):
        source = Path(__file__).resolve().parents[1] / "results" / "campaign"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "results" / "campaign"
            for name in ("cadence.json", "factory.json", "timing.json", "scale.json", "c95.json", "coverage.json",
                         "round-02/complete.json", "round-05/complete.json", "round-34/recovery.json",
                         "round-34/complete.json", "round-38/complete.json", "round-46/plan.json",
                         "round-46/complete.json", "round-72/complete.json", "round-80/complete.json"):
                target = folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text((source / name).read_text(encoding="utf-8"), encoding="utf-8", newline="\r\n")
            self.assertEqual(runner.controller(runner.continuation(root)), runner.COVERAGE_CONTROLLER)
            handoff = {"policy": looplaw.POLICY, "order": 177, "after_round": 80,
                       "parent_sha256": runner.LIMIT_STOP_SHA256, "previous_revision": runner.COVERAGE_CONTROLLER,
                       "controller_revision": "f" * 40, "max_starts": 60, "end": looplaw.END.isoformat()}
            path = folder / "looplaw.json"
            runner.freeze(path, handoff)
            self.assertEqual(runner.controller(runner.continuation(root)), "f" * 40)
            for changed in ({"parent_sha256": "0" * 64}, {"max_starts": 61}, {"end": "2027-03-01T00:00:00+00:00"},
                            {"controller_revision": runner.COVERAGE_CONTROLLER}):
                path.write_text(json.dumps({**handoff, **changed}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Invalid loop-law handoff"):
                    runner.continuation(root)
            (folder / "coverage.json").unlink()
            with self.assertRaisesRegex(ValueError, "Missing coverage policy"):
                runner.continuation(root)

    def test_scheduler_opens_only_the_registered_boundary_and_orders_rounds_numerically(self):
        start = campaign.START.isoformat()
        with (tempfile.TemporaryDirectory() as temp,
              patch.object(runner.factory, "local_hold", return_value=None),
              patch.object(runner.factory, "published_hold", return_value=None)):
            root = Path(temp)
            runs = root / "runs"
            runs.mkdir()
            (root / "results" / "experiment-13").mkdir(parents=True)
            runner.freeze(root / "results" / "experiment-13" / "complete.json", {})
            folder = root / "results" / "campaign"
            for name, value in (("cadence.json", {"cadence": "continuous"}),
                                ("factory.json", {"policy": "rate-controls-v1"}),
                                ("timing.json", {"policy": "reserved-windows-v1", "after_round": 34}),
                                ("scale.json", {"policy": frontier.POLICY, "after_round": frontier.AFTER}),
                                ("coverage.json", {"policy": coverage.POLICY, "after_round": coverage.AFTER})):
                folder.mkdir(parents=True, exist_ok=True)
                runner.freeze(folder / name, value)
            for number in range(1, 81):
                current = folder / f"round-{number:02}"
                current.mkdir()
                runner.freeze(current / "plan.json", {"slot": start, "round": number,
                                                       "question": {"axis": "layers", "digits": 8}})
                runner.freeze(current / "complete.json", {"next": None, "lesson": "limit",
                                                           "outcome": {"verdict": "inconclusive"}})
            now = looplaw.END - timedelta(days=21)
            change = {"controller_revision": "a" * 40, "scale_revision": "b" * 40, "coverage_revision": "c" * 40}
            with patch.object(runner, "continuation", return_value=change):
                self.assertEqual(runner.disposition(root, now), ("done", "Campaign window closed"))
                runner.freeze(folder / "looplaw.json", {"policy": looplaw.POLICY, "after_round": looplaw.AFTER})
                self.assertEqual(runner.disposition(root, now), ("done", "limit"))
                change["law_revision"] = "d" * 40
                self.assertEqual(runner.disposition(root, now), ("ready", now.isoformat()))
                self.assertEqual(runner.disposition(root, looplaw.END - timedelta(hours=7))[0], "done")
                (runs / "campaign-controller.lock").touch()
                pipeline = {"name": "campaign", "status": "waiting", "event": "Waiting: ready",
                            "quiet_minutes": 0, "active": []}
                state = dashboard.campaign_summary(root, [pipeline], [], now)
                self.assertEqual((state["status"], state["starts"], state["limit"], state["law"]),
                                 ("waiting", 0, 60, True))
                self.assertEqual((state["next"]["line"], state["next"]["target"]), ("A", 1))
                self.assertEqual(state["end"], looplaw.END.isoformat())
                for number in range(81, 102):
                    current = folder / f"round-{number}"
                    current.mkdir()
                    runner.freeze(current / "plan.json", {"slot": start, "round": number})
                    runner.freeze(current / "complete.json", {"next": None if number == 99 else {"line": "A"},
                                                               "lesson": "out of order"})
                self.assertEqual(campaign.round_folders(folder)[-1].name, "round-101")
                self.assertEqual(runner.disposition(root, now), ("ready", now.isoformat()))

    def test_readme_and_report_replay_each_slice_in_registered_order(self):
        source = {"git_commit": "f" * 40, "git_dirty": False, "device": "cuda"}
        plan = runner.register(origin(), [{}] * 80, source, campaign.START, "parent", timed=True, continuous=True, **self.SETTINGS)
        design, q = plan["design"], plan["question"]
        pilots = [{"arm": name, "lr": rate, "seed": seed, "validation_loss": rate, "wall_seconds": 100.0,
                   "validation_c0": 100.0, "validation_hard": 90.0}
                  for name, arm in design["arms"].items() for rate in arm["rates"] for seed in design["pilot_seeds"]]
        selection = campaign.select(design, pilots)
        tests = [{"arm": name, "lr": selection["rates"][name], "seed": seed, "wall_seconds": 100.0,
                  "test_loss": 0.1 * math.exp(0.2 * (math.log2(arm["config"]["loops"]) - 1.5) ** 2),
                  "test_hard": 90.0, "estimated_flops": arm["flops"], "validation_c0": 100.0}
                 for seed in design["confirmation_seeds"] for name, arm in design["arms"].items()]
        result = runner.outcome(q, tests, design["confirmation_seeds"])
        upcoming, lesson = looplaw.next_question([{}] * 80 + [{"question": q, "outcome": result}])
        records = {"scale.json": {"controller_revision": "s" * 40},
                   "looplaw.json": {"policy": looplaw.POLICY, "after_round": 80, "controller_revision": "f" * 40,
                                    "previous_revision": runner.COVERAGE_CONTROLLER,
                                    "parent_sha256": runner.LIMIT_STOP_SHA256},
                   "round-81/plan.json": plan, "round-81/selection.json": {"pilots": pilots, "selection": selection},
                   "round-81/complete.json": {"tests": tests, "outcome": result, "next": upcoming, "lesson": lesson}}
        records = json.loads(json.dumps(records))

        def show(*args, **kwargs):
            return json.dumps(records[args[-1].split(":results/campaign/")[1]])

        with patch.object(runner.factory_review, "command", side_effect=show):
            text = runner.readme_summary(Path("."), "revision", 81)
            self.assertIn("**interior, L\\* = 2.83 loops**", text)
            self.assertIn("H22.1 replication: pending (1 of 3", text)
            self.assertIn(looplaw.title(upcoming), text)
            records["round-81/complete.json"]["outcome"]["optimal_loops"] = 4.0
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                runner.readme_summary(Path("."), "revision", 81)
            records["round-81/plan.json"]["question"] = looplaw._question("B", 1, [])
            with self.assertRaisesRegex(ValueError, "registered order"):
                runner.readme_summary(Path("."), "revision", 81)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "round-81").mkdir()
            complete = {"tests": tests, "outcome": result, "next": upcoming, "lesson": lesson}
            runner.freeze(folder / "round-81" / "plan.json", plan)
            runner.freeze(folder / "round-81" / "selection.json", {"pilots": pilots, "selection": selection})
            runner.freeze(folder / "round-81" / "complete.json", complete)
            report = "\n".join(runner.law_report(folder, [{}] * 80 + [runner.summary(plan, complete)]))
            self.assertIn("1 of 60 starts used", report)
            self.assertIn("| 81 | A | 8 | 128 | 0.1 | 1/2/4/8 | 2.83 | interior |", report)
            self.assertIn("| 8 | 0.001 |", report)
            self.assertIn(lesson, report)


class TransferLawTests(unittest.TestCase):
    def test_frozen_forecasts_use_only_the_old_core_and_gate_and_respect_the_original_stop(self):
        folder = Path(__file__).resolve().parents[1] / "results" / "campaign"
        history = []
        for n in range(81, 107):
            path = folder / f"round-{n}"
            history.append(runner.summary(runner.read(path / "plan.json"), runner.read(path / "complete.json")))
        fits = looplaw.laws(history[:20])
        gate = runner.read(folder.parent / "update-gate" / "forecast.json")["coefficients"]["gate"]
        for frozen, old in ((transferlaw.GATE, gate), (transferlaw.JOINT, fits["joint"]),
                            (transferlaw.COMPUTE, fits["compute"])):
            for actual, expected in zip(frozen, old, strict=True):
                self.assertAlmostEqual(actual, expected, places=12)
        history = [{}] * 80 + history
        self.assertIsNone(campaign.next_question(origin(), history, **LoopLawTests.SETTINGS)[0])
        seen = set()
        for i in range(16):
            plan = runner.register(origin(), history, {}, campaign.START, "parent", timed=True, followup=True,
                                   **LoopLawTests.SETTINGS)
            q, design = plan["question"], plan["design"]
            self.assertEqual(plan["start"], 29 + i)
            self.assertNotIn(q["digits"], (8, 12, 16))
            self.assertEqual(q["forecast"]["bounded"], max(1, q["forecast"]["raw"]))
            seeds = design["pilot_seeds"] + design["confirmation_seeds"]
            self.assertEqual(len(set(seeds)), 7)
            self.assertFalse(seen.intersection(seeds))
            seen.update(seeds)
            feasible = [a["config"]["loops"] for a in design["arms"].values()
                        if a["steps"] >= 4 * q["forecast"]["threshold"]]
            self.assertEqual(q["forecast"]["reserve"], max(feasible, default=1))
            history.append({"question": q, "outcome": {"verdict": "lower edge"}})
        self.assertIsNone(campaign.next_question(origin(), history, followup=True, **LoopLawTests.SETTINGS)[0])

    def test_transfer_handoff_binds_controller_and_all_predictions(self):
        source = Path(__file__).resolve().parents[1] / "results" / "campaign"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "results" / "campaign"
            for name in ("cadence.json", "factory.json", "timing.json", "scale.json", "c95.json", "coverage.json",
                         "looplaw.json", "round-02/complete.json", "round-05/complete.json", "round-34/recovery.json",
                         "round-34/complete.json", "round-38/complete.json", "round-46/plan.json",
                         "round-46/complete.json", "round-72/complete.json", "round-80/complete.json",
                         "round-106/complete.json"):
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text((source / name).read_text(encoding="utf-8"), encoding="utf-8", newline="\r\n")
            handoff = runner.transfer_receipt("b" * 40)
            target = folder / "transferlaw.json"
            runner.freeze(target, handoff)
            self.assertEqual(runner.controller(runner.continuation(root)), "b" * 40)
            handoff["questions"][-1]["forecast"]["reserve"] = 8
            target.write_text(json.dumps(handoff), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid loop-transfer"):
                runner.continuation(root)

    def test_transfer_verdicts_separate_interpolation_choice_and_learning_floor(self):
        recent = []
        for i in range(16):
            q = transferlaw.question(i)
            means = [{"loops": k, "test_loss_geomean": 0.1 if k == q["forecast"]["reserve"] else 1.0}
                     for k in q["loops"]]
            recent.append({"question": q, "outcome": {"verdict": "interior", "means": means,
                           "optimal_loops": q["forecast"]["bounded"], "learned": [5, 3, 0, 0]}})
        self.assertIn("pending", transferlaw.forecast(recent[:-1])[0])
        text = transferlaw.forecast(recent)
        self.assertIn("**supported**", text[0])
        self.assertIn("**supported**", text[1])
        for row in recent:
            row["outcome"]["optimal_loops"] = row["question"]["forecast"]["compute"]
            row["outcome"]["learned"] = [5, 2, 0, 0]
        text = transferlaw.forecast(recent)
        self.assertIn("not supported", text[0])
        self.assertIn("inconclusive", text[1])
        recent[0]["outcome"] = {"verdict": "cost-limited"}
        self.assertEqual(transferlaw.next_question(recent[:8])[0]["line"], "I")
        del recent[8]  # The first line's larger budget was retired, so no H result is available.
        self.assertIn("inconclusive", transferlaw.forecast(recent)[0])
        recent[1]["outcome"] = {"verdict": "cost-limited"}
        self.assertIn("Two projected", transferlaw.next_question(recent[:2])[1])

    def test_transfer_report_and_readme_verify_the_new_phase_only(self):
        source = {"git_commit": "b" * 40, "git_dirty": False, "device": "cuda"}
        history = [{}] * 80 + [{"question": {"axis": "isoflop"}, "outcome": {"verdict": "interior"}}] * 26
        plan = runner.register(origin(), history, source, campaign.START, runner.LAW_STOP_SHA256,
                               followup=True, timed=True, **LoopLawTests.SETTINGS)
        design = plan["design"]
        pilots = [{"arm": name, "lr": rate, "seed": seed, "validation_loss": rate, "wall_seconds": 70.0}
                  for name, arm in design["arms"].items() for rate in arm["rates"] for seed in design["pilot_seeds"]]
        selection = campaign.select(design, pilots)
        tests = [{"arm": name, "lr": selection["rates"][name], "seed": seed, "wall_seconds": 70.0,
                  "test_loss": 0.1 * (1 + (arm["config"]["loops"] - 2)**2), "test_hard": 90.0,
                  "estimated_flops": arm["flops"], "validation_c0": 100.0}
                 for seed in design["confirmation_seeds"] for name, arm in design["arms"].items()]
        outcome = runner.outcome(plan["question"], tests, design["confirmation_seeds"])
        done = {"outcome": outcome, "tests": tests}
        history.append(runner.summary(plan, done))
        done["next"], done["lesson"] = transferlaw.next_question(history[106:])
        records = {"scale.json": {"controller_revision": "s" * 40},
                   "looplaw.json": {"controller_revision": runner.LAW_CONTROLLER},
                   "transferlaw.json": runner.transfer_receipt(source["git_commit"]), "round-107/plan.json": plan,
                   "round-107/selection.json": {"pilots": pilots, "selection": selection},
                   "round-107/complete.json": done}
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "round-107").mkdir()
            for name, value in records.items():
                runner.freeze(folder / name, value)
            runner.report(folder, origin(), history)
            self.assertFalse((folder / "loop-law.md").exists())
            self.assertIn("Measured winner: 2", (folder / "transfer-law.md").read_text(encoding="utf-8"))
            with patch.object(runner.factory_review, "command",
                              side_effect=lambda *args, **kw: json.dumps(records[args[-1].split("campaign/")[1]])):
                self.assertIn("H27", runner.readme_summary(folder, "revision", 107))
                plan["question"]["forecast"]["bounded"] = 5
                with self.assertRaisesRegex(ValueError, "registered order"):
                    runner.readme_summary(folder, "revision", 107)
