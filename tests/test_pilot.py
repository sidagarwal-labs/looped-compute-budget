from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from pilot.looped_addition import (
    AdditionModel, Config, Example, IGNORE, batch, encode, examples,
    evaluate, generate, has_carry, load_checkpoint, loss_for, partition, train,
)


class AdditionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)

    def test_splits_are_disjoint_including_swapped_operands(self) -> None:
        sets = {
            split: {item.key for item in examples(split, 128, 2, 2026)}
            for split in ("train", "validation", "test", "longer")
        }
        for name, keys in sets.items():
            self.assertEqual(len(keys), 128)
            for other, other_keys in sets.items():
                if name != other:
                    self.assertTrue(keys.isdisjoint(other_keys))
        self.assertEqual(examples("train", 16, 2, 7), examples("train", 16, 2, 7))
        self.assertEqual(partition(17, 28), partition(28, 17))
        with self.assertRaises(ValueError):
            examples("train", 100, 1, 7)

    def test_answer_alignment_padding_and_carry(self) -> None:
        items = [Example(47, 58, 2), Example(0, 1, 2)]
        inputs, targets = batch(items, torch.device("cpu"))
        for i, item in enumerate(items):
            selected = targets[i][targets[i] != IGNORE].tolist()
            self.assertEqual(selected, encode(item.answer))
            first = len(item.prompt) - 1
            self.assertTrue((targets[i, :first] == IGNORE).all())
            self.assertEqual(inputs[i, first].item(), encode("=")[0])
        self.assertTrue(has_carry(items[0]))
        self.assertFalse(has_carry(items[1]))
        self.assertEqual(items[0].answer, "105~")

    def test_future_tokens_do_not_change_past_logits_even_with_loops(self) -> None:
        torch.manual_seed(1)
        model = AdditionModel(Config(width=32, heads=2, blocks=1, loops=3)).eval()
        original = torch.tensor([encode("47+58=105~")])
        changed = original.clone()
        changed[0, 6:] = torch.tensor(encode("999~"))
        with torch.no_grad():
            torch.testing.assert_close(model(original)[:, :6], model(changed)[:, :6],
                                       rtol=0, atol=1e-6)

    def test_loop_uses_same_parameters_and_backpropagates_through_reuse(self) -> None:
        config = Config(width=32, heads=2, blocks=1, loops=3)
        shared = AdditionModel(config)
        once = AdditionModel(replace(config, architecture="dense", loops=1))
        self.assertEqual(sum(p.numel() for p in shared.parameters()),
                         sum(p.numel() for p in once.parameters()))
        inputs, targets = batch([Example(47, 58, 2)], torch.device("cpu"))
        loss_for(shared, inputs, targets).backward()
        for parameter in shared.blocks.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        with self.assertRaises(ValueError):
            once(inputs, loops=2)

    def test_tiny_batch_can_be_learned_and_generated_without_answers(self) -> None:
        torch.manual_seed(3)
        model = AdditionModel(Config(width=32, heads=2, blocks=1, loops=2))
        items = [Example(47, 58, 2), Example(12, 23, 2), Example(0, 1, 2)]
        inputs, targets = batch(items, torch.device("cpu"))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        initial = loss_for(model, inputs, targets).item()
        for _ in range(200):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model, inputs, targets)
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), initial / 10)
        self.assertEqual(generate(model, items, torch.device("cpu")),
                         [item.answer for item in items])

    def test_scoring_requires_the_complete_answer_and_stop_token(self) -> None:
        model = AdditionModel(Config(width=16, heads=2, blocks=1, loops=2))
        items = [Example(47, 58, 2), Example(0, 1, 2), Example(12, 23, 2),
                 Example(99, 1, 2), Example(9, 1, 2)]
        answers = ["105~", "1", "035~", "1000~", "wrong"]
        with patch("pilot.looped_addition.generate", return_value=answers):
            score = evaluate(model, items, torch.device("cpu"), len(items))
        self.assertEqual(score["n"], 5)
        self.assertEqual(score["correct"], 1)
        self.assertEqual(score["accuracy"], 1 / 5)
        self.assertEqual(score["carry_n"], 3)
        self.assertEqual(score["carry_accuracy"], 1 / 3)
        self.assertEqual([sample["correct"] for sample in score["samples"]],
                         [True, False, False, False, False])

    def test_resume_matches_uninterrupted_cpu_training(self) -> None:
        config = Config(width=16, heads=2, blocks=1, loops=2, train_size=16,
                        eval_size=4, batch_size=4)
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            full, resumed = Path(directory) / "full", Path(directory) / "resumed"
            train(config, full, 4, 2, device)
            train(config, resumed, 2, 2, device)
            train(config, resumed, 4, 2, device, resume=True)
            left = load_checkpoint(full / "checkpoint.pt")
            right = load_checkpoint(resumed / "checkpoint.pt")
            self.assertEqual(left["step"], right["step"])
            for key, tensor in left["model"].items():
                torch.testing.assert_close(tensor, right["model"][key], rtol=0, atol=0)
            self.assertEqual(left["history"], right["history"])
            with self.assertRaises(ValueError):
                train(config, resumed, 4, 2, device)
            with self.assertRaises(ValueError):
                train(config, resumed, 4, 2, device, resume=True)


if __name__ == "__main__":
    unittest.main()
