"""A small causal Transformer whose stored blocks can be applied several times."""

from functools import lru_cache
import math

import torch
from torch import nn
from torch.nn import functional as F

from loopbudget.data import IGNORE, VOCAB, Problem, encode, output_text, to_tensors


CONTEXT = 64
PLACEMENTS = ("whole", "early", "middle", "late")


@lru_cache(maxsize=128)
def block_order(blocks: int, loops: int, placement: str) -> tuple[int, ...]:
    """Indices of stored blocks in execution order; loops includes the first pass."""
    if blocks < 1 or loops < 1 or placement not in PLACEMENTS:
        raise ValueError("Use positive blocks and loops and a known loop placement")
    indices = tuple(range(blocks))
    if placement == "whole":
        return indices * loops
    if blocks % 4:
        raise ValueError("Partial looping needs a multiple of four stored blocks")
    start = {"early": 0, "middle": blocks // 4, "late": blocks // 2}[placement]
    end = start + blocks // 2
    return indices[:start] + indices[start:end] * loops + indices[end:]


class Block(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        n, length, width = hidden.shape
        q, k, v = [
            value.reshape(n, length, self.heads, width // self.heads).transpose(1, 2)
            for value in self.qkv(self.norm1(hidden)).chunk(3, dim=-1)
        ]
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        hidden = hidden + self.projection(attended.transpose(1, 2).reshape(n, length, width))
        return hidden + self.mlp(self.norm2(hidden))


class LoopedTransformer(nn.Module):
    """Repeat the full stack or a contiguous half; one pass is an ordinary Transformer."""

    def __init__(self, width: int, heads: int, blocks: int, loops: int,
                 placement: str = "whole", vocab_size: int = len(VOCAB)) -> None:
        super().__init__()
        if min(width, heads, blocks, loops) < 1 or width % heads or width % 2:
            raise ValueError("Use positive sizes with an even width divisible by heads")
        self.loops = loops
        self.placement = placement
        self.order = block_order(blocks, loops, placement)
        self.embedding = nn.Embedding(vocab_size, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size)
        positions = torch.arange(CONTEXT).float().unsqueeze(1)
        rates = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000.0) / width))
        positional = torch.zeros(CONTEXT, width)
        positional[:, 0::2] = torch.sin(positions * rates)
        positional[:, 1::2] = torch.cos(positions * rates)
        self.register_buffer("positional", positional)

    def forward(self, tokens: torch.Tensor, loops: int | None = None) -> torch.Tensor:
        order = self.order if loops is None else block_order(len(self.blocks), loops, self.placement)
        if tokens.shape[1] > CONTEXT:
            raise ValueError(f"Sequence exceeds context limit {CONTEXT}")
        hidden = self.embedding(tokens) + self.positional[:tokens.shape[1]]
        for index in order:
            hidden = self.blocks[index](hidden)
        return self.head(self.norm(hidden))


def loss_for(model: LoopedTransformer, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(model(inputs).flatten(0, 1), targets.reshape(-1),
                           ignore_index=IGNORE)


@torch.no_grad()
def exact_match(model: LoopedTransformer, problems: list[Problem], device: torch.device,
                loops: int | None = None, batch_size: int = 1024,
                answer_format: str = "plain") -> list[bool]:
    """Whether greedy decoding would reproduce each full output, reasoning included.

    With causal attention and fixed-width outputs, every teacher-forced argmax being
    right is the same event as greedy generation being right, so one pass suffices.
    """
    model.eval()
    correct: list[bool] = []
    for offset in range(0, len(problems), batch_size):
        inputs, targets = to_tensors(problems[offset:offset + batch_size], device, answer_format)
        right = (model(inputs, loops).argmax(dim=-1) == targets) | (targets == IGNORE)
        correct.extend(right.all(dim=1).tolist())
    return correct


@torch.no_grad()
def generate(model: LoopedTransformer, problems: list[Problem], device: torch.device,
             loops: int | None = None, answer_format: str = "plain") -> list[str]:
    """Greedy outputs from the prompt alone (slow; used for checks and examples)."""
    model.eval()
    tokens = torch.tensor([encode(problem.prompt) for problem in problems], device=device)
    start = tokens.shape[1]
    for _ in range(len(output_text(problems[0], answer_format))):
        next_token = model(tokens, loops)[:, -1].argmax(dim=-1)
        tokens = torch.cat((tokens, next_token[:, None]), dim=1)
    return ["".join(VOCAB[token] for token in row) for row in tokens[:, start:].tolist()]
