from datetime import timedelta
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from loopbudget import campaign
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

    def test_previous_evidence_controls_batch_transfer_and_first_unseen_budget(self):
        self.assertNotEqual(campaign.next_question(origin("candidate"), [])[0]["budget"],
                            campaign.next_question(origin("reference"), [])[0]["budget"])
        start = origin(batch=128)
        q, _ = campaign.next_question(start, [])
        self.assertEqual((q["axis"], q["digits"]), ("transfer", 12))
        for verdict, expected in (("candidate", 128), ("inconclusive", 64)):
            follow, _ = campaign.next_question(start, history_for(start, [verdict]))
            self.assertEqual((follow["axis"], follow["batch"]), ("loops", expected))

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
