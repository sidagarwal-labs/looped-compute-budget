"""Queue one command behind the running loop-law campaign, without importing torch.

    python scripts/after_campaign.py --root ROOT --log runs/exp14-pipeline.log \
        --until 2027-02-02T22:00:00+00:00 -- -B -u scripts/run_experiment_14.py --watch --root ROOT

It holds no lock while it waits, so the campaign never defers to it, and it stays small in
memory. The campaign has finished when the last line of its supervisor log reports "Done:"
and no controller or study lock remains. The command then runs with this Python, once.

boundary_hold() serves a study that instead runs between two campaign rounds: the study holds
its own lock, which the campaign checks only before starting a round.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time

CODE_ROOT = Path(__file__).resolve().parent.parent
STANDING_LOCKS = ("factory-readme.lock",)  # Held for as long as the README publisher runs.
POLL_SECONDS = 300
TIMESTAMP = len("2026-12-31 00:00:00 ")


def last_line(path: Path) -> str:
    with path.open("rb") as file:
        file.seek(0, 2)
        file.seek(max(0, file.tell() - 8192))
        lines = file.read().decode("utf-8", errors="replace").splitlines()
    return next((line for line in reversed(lines) if line.strip()), "")


def campaign_hold(root: Path) -> str | None:
    runs = root / "runs"
    locks = sorted(p.name for p in runs.glob("*.lock") if p.name not in STANDING_LOCKS)
    if locks:
        return f"lock(s) held: {', '.join(locks)}"
    path = runs / "campaign-pipeline.log"
    if not path.is_file() or not last_line(path)[TIMESTAMP:].startswith("Done: "):
        return "the loop-law campaign has not reported Done"
    return None


# What the campaign supervisor logs while a study lock defers its next round.
DEFERRED = "Waiting: existing study or controller owns the GPU queue"


def boundary_hold(root: Path, own: str) -> str | None:
    """Hold until the current round has ended and the campaign has deferred to the lock `own`."""
    runs = root / "runs"
    ignored = (*STANDING_LOCKS, "campaign-controller.lock", own)
    locks = sorted(p.name for p in runs.glob("*.lock") if p.name not in ignored)
    if locks:
        return f"lock(s) held: {', '.join(locks)}"
    path = runs / "campaign-pipeline.log"
    line = last_line(path)[TIMESTAMP:] if path.is_file() else ""
    if line != DEFERRED and not line.startswith("Done: "):
        return "the loop-law campaign has not yet deferred at a round boundary"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True, help="relative to --root")
    parser.add_argument("--until", type=datetime.fromisoformat, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.until.tzinfo is None:
        parser.error("give a timezone-aware --until and a command after --")
    root = args.root.resolve()
    path = root / args.log

    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    path.parent.mkdir(parents=True, exist_ok=True)
    previous = None
    while hold := campaign_hold(root):
        if datetime.now(timezone.utc) >= args.until:
            log(f"Stopped: {hold} by {args.until.isoformat()}")
            return 1
        if hold != previous:
            log(f"Waiting: {hold}")
        previous = hold
        time.sleep(POLL_SECONDS)
    log("Stage handoff: the loop-law campaign is done; starting the queued study")
    return subprocess.run([sys.executable, *command], cwd=CODE_ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
