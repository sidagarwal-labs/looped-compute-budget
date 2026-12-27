"""Fixed-width addition problems, carry-cascade labels, and leak-free splits."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from itertools import accumulate, product
import random

import torch


VOCAB = "0123456789+=~"
EOS = VOCAB.index("~")
IGNORE = -100
SPLIT_SALT = "looped-compute-budget/v1"
EVAL_SEED = 20261208
EVAL_SPLITS = ("validation", "test")
ANSWER_FORMATS = ("plain", "reversed", "carries")


@dataclass(frozen=True, slots=True)
class Problem:
    a: int
    b: int
    digits: int

    @property
    def prompt(self) -> str:
        return f"{self.a:0{self.digits}d}+{self.b:0{self.digits}d}="

    @property
    def answer(self) -> str:
        # Fixed width (digits + 1) so every problem has the same token count.
        return f"{self.a + self.b:0{self.digits + 1}d}~"

    @property
    def cascade(self) -> int:
        """Longest run of adjacent columns whose digits sum to exactly 9.

        Deciding a carry means looking down through every such column:
        4999+5001 has cascade 3, and 1234+8765 has cascade 4 although it never carries.
        """
        return longest_run([
            (self.a // 10**column) % 10 + (self.b // 10**column) % 10 == 9
            for column in range(self.digits)
        ])

    @property
    def ripple(self) -> int:
        """Longest run of sum-9 columns that a carry actually passes through.

        4999+5001 has ripple 3; 1234+8765 has ripple 0. Never exceeds the cascade.
        """
        carry, flags = 0, []
        for column in range(self.digits):
            total = (self.a // 10**column) % 10 + (self.b // 10**column) % 10
            flags.append(total == 9 and carry == 1)
            carry = int(total + carry >= 10)
        return longest_run(flags)

    @property
    def carries(self) -> str:
        """Carry out of each column, least significant column first: 4999+5001 -> 1111."""
        carry, bits = 0, []
        for column in range(self.digits):
            carry = int((self.a // 10**column) % 10 + (self.b // 10**column) % 10 + carry >= 10)
            bits.append(str(carry))
        return "".join(bits)


def output_text(problem: Problem, answer_format: str = "plain") -> str:
    """What the model must write after the prompt, e.g. for 4999+5001=:

    - plain: the sum, most significant digit first: 10000~
    - reversed: least significant digit first, so carries flow forward: 00001~
    - carries: each column's carry bit, then the plain sum: 1111=10000~ (written reasoning)
    """
    if answer_format == "plain":
        return problem.answer
    if answer_format == "reversed":
        return problem.answer[-2::-1] + "~"
    if answer_format == "carries":
        return f"{problem.carries}={problem.answer}"
    raise ValueError(f"answer_format must be one of {ANSWER_FORMATS}")


def input_length(digits: int, answer_format: str = "plain") -> int:
    """Tokens fed to the model per training example (prompt and output, minus the last)."""
    blank = Problem(0, 0, digits)
    return len(blank.prompt) + len(output_text(blank, answer_format)) - 1


def longest_run(flags: list[bool] | tuple[bool, ...]) -> int:
    longest = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest


def split_of(a: int, b: int, digits: int) -> str:
    # a+b and b+a hash identically, so a swapped problem never crosses splits.
    low, high = sorted((a, b))
    digest = hashlib.sha256(f"{SPLIT_SALT}:{digits}:{low}:{high}".encode("ascii")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10
    return "validation" if bucket == 0 else "test" if bucket == 1 else "train"


def sample_train(rng: random.Random, digits: int, max_cascade: int | None = None) -> Problem:
    """Uniform random operands, rejecting validation/test pairs and, if set, longer cascades."""
    while True:
        problem = Problem(rng.randrange(10**digits), rng.randrange(10**digits), digits)
        if max_cascade is not None and problem.cascade > max_cascade:
            continue
        if split_of(problem.a, problem.b, digits) == "train":
            return problem


def training_pool(digits: int, size: int, seed: int,
                  max_cascade: int | None = None) -> list[Problem]:
    """A reproducible, nested pool of unique unordered training pairs."""
    if not 1 <= digits <= 20 or (max_cascade is not None and max_cascade < 0):
        raise ValueError("Use digits between 1 and 20 and a non-negative max_cascade")
    operands = 10**digits
    if size < 1 or size > operands * (operands + 1) // 2:
        raise ValueError("training pool size exceeds the possible unordered operand pairs")
    rng = random.Random(f"pool:{digits}:{seed}")
    chosen: list[Problem] = []
    seen: set[int] = set()
    for _ in range(100 * size + 10_000):
        problem = sample_train(rng, digits, max_cascade)
        # One collision-free integer per unordered pair keeps the large pools compact.
        key = min(problem.a, problem.b) * operands + max(problem.a, problem.b)
        if key not in seen:
            seen.add(key)
            chosen.append(problem)
            if len(chosen) == size:
                return chosen
    raise ValueError(f"Found only {len(chosen)} unique training pairs for a pool of {size}; "
                     "lower train_pool_size or raise digits")


@lru_cache(maxsize=None)
def _patterns(digits: int) -> dict[int, tuple[tuple[tuple[bool, ...], ...], tuple[float, ...], float]]:
    """Group sum-9 patterns with their sampling CDF and total probability per cascade."""
    grouped: dict[int, tuple[list, list]] = {k: ([], []) for k in range(digits + 1)}
    for pattern in product((False, True), repeat=digits):
        nines = sum(pattern)
        patterns, weights = grouped[longest_run(pattern)]
        patterns.append(pattern)
        weights.append(0.1**nines * 0.9 ** (digits - nines))
    return {k: (tuple(p), tuple(accumulate(w)), sum(w)) for k, (p, w) in grouped.items()}


def cascade_probabilities(digits: int) -> list[float]:
    """Probability of each cascade length when both operands are uniform."""
    return [probability for _, _, probability in _patterns(digits).values()]


def sample_with_cascade(rng: random.Random, digits: int, cascade: int) -> Problem:
    """Uniform over all operand pairs whose cascade equals `cascade`."""
    if not 0 <= cascade <= digits:
        raise ValueError(f"cascade must be between 0 and {digits}")
    patterns, cumulative, _ = _patterns(digits)[cascade]
    a = b = 0
    for column, nine in enumerate(rng.choices(patterns, cum_weights=cumulative)[0]):
        while True:
            x, y = rng.randrange(10), rng.randrange(10)
            if (x + y == 9) == nine:
                break
        a += x * 10**column
        b += y * 10**column
    return Problem(a, b, digits)


def sample_hard_train(rng: random.Random, digits: int) -> Problem:
    """Choose a nontrivial cascade uniformly, then draw only from its training split."""
    cascade = rng.randrange(2, digits)
    while True:
        problem = sample_with_cascade(rng, digits, cascade)
        if split_of(problem.a, problem.b, digits) == "train":
            return problem


def evaluation_set(split: str, digits: int, per_bucket: int,
                   seed: int = EVAL_SEED) -> dict[int, list[Problem]]:
    """The same unique problems for every run: `per_bucket` per cascade length 0..digits."""
    return {k: list(problems) for k, problems in enumerate(_evaluation_buckets(split, digits, per_bucket, seed))}


@lru_cache(maxsize=4)
def _evaluation_buckets(split: str, digits: int, per_bucket: int,
                        seed: int) -> tuple[tuple[Problem, ...], ...]:
    """Reuse immutable problems across runs, never scores or callers' mutable lists."""
    if split not in EVAL_SPLITS:
        raise ValueError(f"split must be one of {EVAL_SPLITS}")
    if per_bucket < 1:
        raise ValueError("per_bucket must be positive")
    rng = random.Random(f"{seed}:{split}:{digits}")
    buckets = []
    for cascade in range(digits + 1):
        chosen: list[Problem] = []
        seen: set[tuple[int, int]] = set()
        for _ in range(100 * per_bucket + 10_000):
            problem = sample_with_cascade(rng, digits, cascade)
            key = (min(problem.a, problem.b), max(problem.a, problem.b))
            if key in seen or split_of(problem.a, problem.b, digits) != split:
                continue
            seen.add(key)
            chosen.append(problem)
            if len(chosen) == per_bucket:
                break
        else:
            raise ValueError(f"Found only {len(chosen)} unique {split} problems with "
                             f"cascade {cascade}; lower per_bucket or raise digits")
        buckets.append(tuple(chosen))
    return tuple(buckets)


def encode(text: str) -> list[int]:
    return [VOCAB.index(char) for char in text]


def to_tensors(problems: list[Problem], device: torch.device,
               answer_format: str = "plain") -> tuple[torch.Tensor, torch.Tensor]:
    """Inputs and next-token targets; only output tokens are scored."""
    if len({problem.digits for problem in problems}) != 1:
        raise ValueError("A batch must use a single digit count")
    sequences = torch.tensor([encode(p.prompt + output_text(p, answer_format)) for p in problems])
    targets = sequences[:, 1:].clone()
    targets[:, :len(problems[0].prompt) - 1] = IGNORE
    return sequences[:, :-1].to(device), targets.to(device)
