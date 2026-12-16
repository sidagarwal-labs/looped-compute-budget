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
