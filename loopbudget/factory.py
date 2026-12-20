"""Read-only admission checks for locally registered research. No remote commands."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import time
from typing import Callable
from urllib.error import URLError
from urllib.request import urlopen

from loopbudget.dashboard import gpu_status


STATUS = "https://raw.githubusercontent.com/sidagarwal-labs/portfolio/factory-status/status.json"
ORDER = {"id": "looped-compute-budget", "repository": "sidagarwal-labs/looped-compute-budget",
         "ticket": 177, "enabled": True}
POLL_SECONDS = 300
DISK_RESERVE = 10 * 2**30


class AdmissionTimeout(TimeoutError):
    """The next trial has not started. Never use this for a training timeout."""


def order_hold(snapshot: dict, now: datetime) -> str | None:
    if (not isinstance(snapshot, dict) or snapshot.get("version") != 1
            or snapshot.get("repository") != "sidagarwal-labs/portfolio"
            or not isinstance(snapshot.get("policy"), dict)
            or snapshot["policy"].get("recurring") is not True
            or snapshot.get("localResearch") != ORDER
            or snapshot["localResearch"]["enabled"] is not True):
        return "factory order #177 is disabled, missing or unverified"
    try:
        stamp = datetime.fromisoformat(snapshot["generatedAt"])
    except (KeyError, TypeError, ValueError):
        return "invalid factory timestamp"
    if stamp.tzinfo is None or not -60 <= (now - stamp).total_seconds() <= 1800:
        return "stale or future factory snapshot"
    return None


def published_hold() -> str | None:
    try:
        with urlopen(STATUS, timeout=15) as response:
            snapshot = json.loads(response.read(4 * 1024 * 1024))
    except (URLError, TimeoutError, UnicodeDecodeError, json.JSONDecodeError) as error:
        return f"factory snapshot unavailable: {error}"
    return order_hold(snapshot, datetime.now(timezone.utc))


def device_hold(gpu: dict | None, disk_free: int, *, training: bool = False) -> str | None:
    if disk_free < DISK_RESERVE:
        return "less than 10 GiB free on the results drive"
    if not gpu or gpu.get("name") != "NVIDIA GeForce RTX 2070":
        return "expected local RTX 2070 telemetry is unavailable"
    for key in ("temperature", "memory_used", "memory_total", "utilization"):
        value = gpu.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            return f"invalid GPU reading: {key}"
    if gpu["temperature"] >= (86 if training else 78):
        return "GPU temperature limit"
    if gpu["memory_total"] - gpu["memory_used"] < (1024 if training else 3072):
        return "insufficient free GPU memory"
    if gpu["utilization"] > 100:
        return "invalid GPU utilization"
    if not training and gpu["utilization"] > 30:
        return "GPU busy with other work"
    return None


def local_hold(root: Path, *, training: bool = False) -> str | None:
    if not training and (root / "runs" / "research.pause").exists():
        return "local pause requested"
    return device_hold(gpu_status(), shutil.disk_usage(root).free, training=training)


def wait_until_ready(check: Callable[[], str | None], deadline: float,
                     log: Callable[[str], None], poll: int = POLL_SECONDS, *, reserve: float = 0) -> None:
    if not math.isfinite(reserve) or reserve < 0:
        raise ValueError("Expected a finite nonnegative admission reserve")
    latest_start = deadline - reserve
    previous = None
    while time.monotonic() < latest_start:
        hold = check()
        if time.monotonic() >= latest_start:
            break
        if not hold:
            return
        if hold != previous or reserve:
            log(f"Waiting: {hold}")
        # The first utilization sample can still include the just-finished trial.
        delay = min(3, poll) if reserve and previous is None and hold == "GPU busy with other work" else poll
        previous = hold
        time.sleep(max(0, min(delay, latest_start - time.monotonic())))
    raise AdmissionTimeout(f"Research window expired: {previous or 'no time remaining'}")
