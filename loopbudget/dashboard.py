"""Read-only live dashboard: python -m loopbudget dashboard, then open http://127.0.0.1:8050.

It reads only what the runners already write: runs/*.log (pipeline progress and the runs in
training, including parallel sweep workers), runs/**/metrics.json and eval-test.json (finished
runs), README.md (status table), and results/ and docs/ (reports and figures). Nothing is
written.
"""

from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlparse


LINE = re.compile(r"^(?:(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) )?(.*)$")
WORKER = re.compile(r"^\[w(\d+)\] (.*)$")
START = re.compile(r"^(\S+): parameters=([\d,]+) steps=([\d,]+) block_applications=(\d+)")
STEP = re.compile(r"^\s+step=\s*(\d+) loss=(\S+) natural=(\S+)((?: c\d+=\S+)+)")
SWEEP = re.compile(r"^\[(\d+)/(\d+)\] (skip finished )?(\S+)$")
STAGE = re.compile(r"^(Stage (?:\d+|[a-z]+:)|Training:|Waiting|Done)")
RUN_NAME = re.compile(r"^b(\d+)-l(\d+)-B(\d+)-lr([\d.e-]+)-s(\d+)")
QUIET_MINUTES = 15
FILE_TYPES = {".md": "text/plain; charset=utf-8", ".csv": "text/plain; charset=utf-8",
              ".json": "application/json", ".png": "image/png"}
PAGE = Path(__file__).with_name("dashboard.html")


class _Cache:
    """Parsed file contents, re-read only when the file's size or modification time changes."""

    def __init__(self) -> None:
        self._items: dict[Path, tuple[tuple[int, int], object]] = {}
        self._lock = threading.Lock()

    def get(self, path: Path, parse):
        try:
            info = path.stat()
        except OSError:
            return None
        stamp = (info.st_mtime_ns, info.st_size)
        with self._lock:
            hit = self._items.get(path)
        if hit and hit[0] == stamp:
            return hit[1]
        try:
            value = parse(_decode(path.read_bytes()))
        except (OSError, ValueError):
            return None
        with self._lock:
            self._items[path] = (stamp, value)
        return value


CACHE = _Cache()


def _decode(data: bytes) -> str:
    """Text of a log that may mix UTF-8 and UTF-16 (Windows PowerShell 5.1 appends UTF-16)."""
    if b"\x00" in data:
        # The logs are ASCII, so dropping the byte-order marks and zero high bytes recovers them.
        data = data.replace(b"\xff\xfe", b"").replace(b"\x00", b"")
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n")


def parse_log(text: str) -> dict:
    """Runs started by a runner log, each with its logged validation checkpoints.

    Lines from parallel sweep workers start with "[w<worker>] "; each worker's lines are read
    like a sequential log of their own. A run counts as started at its "[i/n] name" line and
    has no step count until it logs its size (a new worker process first loads CUDA and data).
    `position` is the furthest "[i/n]" line of the latest sweep in the current stage."""
    runs: list[dict] = []
    latest: dict[int | None, dict] = {}
    stage = event = first = last = position = None
    done = False
    for line in text.splitlines():
        stamp, message = LINE.match(line).groups()
        if not message.strip():
            continue
        when = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S") if stamp else None
        first, last = first or when, when or last
        worker = None
        if match := WORKER.match(message):
            worker, message = int(match[1]), match[2]
        if not message.startswith(" "):
            # The parent logs only between parallel phases, so a switch between parent and
            # worker lines means the other side's unfinished runs were abandoned (a restart).
            latest = {k: v for k, v in latest.items() if (k is None) == (worker is None)}
        run = latest.get(worker)
        if match := STEP.match(message):
            if run and run["steps"] is not None:
                loss = float(match[2])
                run["history"].append({
                    "step": int(match[1]), "time": when,
                    "train_loss": loss if math.isfinite(loss) else None,
                    "natural": float(match[3]),
                    "validation": dict(re.findall(r"c(\d+)=(\S+)", match[4]))})
                run["validation_step"] = int(match[1])
                run["finished"] = int(match[1]) >= run["steps"]
            continue
        if message.startswith("  stopped:") or message.startswith("  diverged:"):
            if run:
                run["finished"] = True
            continue
        if message.startswith(" "):
            continue
        if match := SWEEP.match(message):
            done = False
            sweep = (int(match[1]), int(match[2]))
            # Parallel workers may log their "[i/n]" lines slightly out of order.
            if position is None or sweep[0] == 1 or sweep[1] != position[1]:
                position = sweep
            position = max(position, sweep)
            if not match[3]:
                latest[worker] = {"name": match[4], "steps": None, "block_applications": None,
                                  "queued": when, "started": None, "sweep": sweep,
                                  "stage": stage, "worker": worker, "history": [],
                                  "finished": False}
                runs.append(latest[worker])
        elif match := START.match(message):
            done = False
            if not (run and run["name"] == match[1] and run["steps"] is None):
                latest[worker] = run = {"name": match[1], "queued": when, "sweep": None,
                                        "stage": stage, "worker": worker, "history": [],
                                        "finished": False}
                runs.append(run)
            run.update(steps=int(match[3].replace(",", "")), block_applications=int(match[4]),
                       started=when)
        else:
            event = message
            done = message.startswith("Done")
            if STAGE.match(message):
                stage, position = message, None
    for run in runs:
        for point in run["history"]:
            point["validation"] = {k: float(v) for k, v in point["validation"].items()}
    return {"runs": runs, "unfinished": [r for r in latest.values() if not r["finished"]],
            "stage": stage, "event": event, "first": first, "last": last, "position": position,
            "done": done}


def _duration(run: dict) -> float | None:
    if run["started"] and run["history"] and run["history"][-1]["time"]:
        return (run["history"][-1]["time"] - run["started"]).total_seconds()
    return None


def _status(parsed: dict, quiet_minutes: float) -> str:
    """done (wrote Done), running (logged recently), waiting, ended, or stalled (mid-run)."""
    if parsed["done"]:
        return "done"
    if parsed["event"] and parsed["event"].startswith("Stopped:"):
        return "ended"
    if not parsed["unfinished"] and parsed["event"] and parsed["event"].startswith("Waiting"):
        return "waiting"
    if quiet_minutes < QUIET_MINUTES:
        return "running"
    return "stalled" if parsed["unfinished"] else "ended"


def _progress(run: dict, now: datetime) -> dict:
    """A run in training, with its step and end time extrapolated from its logged pace."""
    history = run["history"]
    done = eta = progress = per_step = None
    since = run["started"] or run["queued"]
    elapsed = (now - since).total_seconds() if since else None
    if run["started"] and history and history[-1]["time"]:
        per_step = (history[-1]["time"] - run["started"]).total_seconds() / history[-1]["step"]
        done = min(run["steps"], history[-1]["step"]
                   + (now - history[-1]["time"]).total_seconds() / max(per_step, 1e-9))
        eta = max(0.0, (run["steps"] - done) * per_step)
        progress = done / run["steps"]
    return {"name": run["name"], "worker": run["worker"], "steps": run["steps"],
            "starting": run["steps"] is None,
            "block_applications": run["block_applications"],
            "validation_step": run.get("validation_step"), "estimated_step": done,
            "progress": progress, "eta_seconds": eta, "seconds_per_step": per_step,
            "sweep": run["sweep"], "started": _iso(since), "elapsed_seconds": elapsed,
            "history": [{**point, "time": _iso(point["time"])} for point in history]}


def _stage_eta(parsed: dict, active: list[dict]) -> float | None:
    """Seconds until the current sweep ends: the active runs' remaining time plus the runs not
    yet started at the mean duration of this stage's finished runs, shared over the workers.
    An active run without a pace yet counts as a whole mean run."""
    position = parsed["position"]
    if not active or not position or position[1] <= 1:
        return None
    stage = parsed["unfinished"][-1]["stage"]
    durations = [d for run in parsed["runs"] if run["stage"] == stage and run["finished"]
                 and (d := _duration(run))]
    if not durations:
        return None
    mean = sum(durations) / len(durations)
    etas = [mean if run["eta_seconds"] is None else run["eta_seconds"] for run in active]
    waiting = position[1] - position[0]
    return max(max(etas), (sum(etas) + waiting * mean) / len(etas))


def _recent_log(log: Path) -> dict | None:
    """Read enough for the current trial, independent of the accumulated run history."""
    try:
        with log.open("rb") as stream:
            size = stream.seek(0, 2)
            offset = max(0, size - 64 * 1024)
            stream.seek(offset)
            text = _decode(stream.read(size - offset))
    except FileNotFoundError:
        return None
    if offset:
        text = text.partition("\n")[2]
    if not text.endswith("\n"):
        raise ValueError("Incomplete pipeline observation")
    parsed = parse_log(text)
    if parsed["last"] is None:
        raise ValueError("Missing pipeline timestamp")
    return parsed


def pipeline_summary(log: Path, now: datetime, *, recent_only: bool = False) -> dict | None:
    parsed = _recent_log(log) if recent_only else CACHE.get(log, parse_log)
    if parsed is None:
        return None
    updated = parsed["last"] or datetime.fromtimestamp(log.stat().st_mtime)
    quiet = max(0.0, (now - updated).total_seconds() / 60)
    status = _status(parsed, quiet)
    runs = parsed["runs"]
    active = ([_progress(run, now) for run in parsed["unfinished"]]
              if status == "running" else [])
    active.sort(key=lambda run: (run["worker"] or 0))
    return {"name": log.stem.removesuffix("-pipeline"), "log": log.name, "status": status,
            "stage": parsed["stage"], "event": parsed["event"],
            "started": _iso(parsed["first"]), "updated": _iso(updated),
            "quiet_minutes": round(quiet, 1), "runs_started": len(runs),
            "runs_finished": sum(run["finished"] for run in runs), "active": active,
            "sweep_position": parsed["position"],
            "stage_eta_seconds": _stage_eta(parsed, active)}


def _iso(when: datetime | None) -> str | None:
    return when.isoformat(timespec="seconds") if when else None


def _buckets(scores: dict) -> dict:
    return {k: v["accuracy"] for k, v in sorted(scores.get("buckets", {}).items())}


def _test(directory: Path) -> dict | None:
    evaluation = CACHE.get(directory / "eval-test.json", json.loads)
    if not evaluation:
        return None
    scores = evaluation["results"].get(str(evaluation.get("trained_loops")))
    if scores is None:
        scores = next(iter(evaluation["results"].values()))
    return {"buckets": _buckets(scores), "macro": scores["summary"]["macro"]}


def run_row(directory: Path, runs_root: Path, live: dict[str, dict]) -> dict:
    """One run: its arm, status, and latest validation and test accuracy per cascade."""
    blocks, loops, budget, lr, seed = RUN_NAME.match(directory.name).groups()
    held_out = re.search(r"-c(\d+)(?:-|$)", directory.name)
    answer_format = re.search(r"-(carries|reversed|pointer|trace)(?:-|$)", directory.name)
    placement = re.search(r"-(early|middle|late)(?:-|$)", directory.name)

    def dimension(flag: str, default: int) -> int:
        match = re.search(rf"-{flag}(\d+)(?:-|$)", directory.name)
        return int(match[1]) if match else default

    row = {"id": directory.relative_to(runs_root).as_posix(),
           "group": directory.parent.relative_to(runs_root).as_posix(),
           "name": directory.name, "blocks": int(blocks), "loops": int(loops),
           "budget": int(budget), "lr": float(lr), "seed": int(seed),
           "format": answer_format[1] if answer_format else "plain",
           "placement": placement[1] if placement else "whole", "hard_mix": "-hardmix" in directory.name,
           "hard_percent": dimension("mix", -1),
           "width": dimension("w", 128), "heads": dimension("h", 4),
           "digits": dimension("n", 4), "train_pool_size": dimension("p", 0),
           "cuda_graph": directory.name.endswith("-graph"),
           "parameters": None, "sampled_examples": None, "approx_training_flops": None,
           "train_max_cascade": int(held_out[1]) if held_out else None,
           "status": "incomplete", "steps": None, "step": None, "validation": None,
           "validation_macro": None, "test": None, "test_macro": None, "train_seconds": None,
           "updated": _iso(datetime.fromtimestamp(directory.stat().st_mtime))}
    metrics = CACHE.get(directory / "metrics.json", json.loads)
    if metrics:
        final = metrics.get("validation") or {}
        config = metrics["config"]
        row.update({name: config.get(name, row[name])
                    for name in ("width", "heads", "digits", "train_pool_size", "cuda_graph",
                                 "placement", "hard_mix", "hard_percent")})
        row["format"] = config.get("answer_format", row["format"])
        row.update(status="done", steps=metrics["steps"],
                   step=metrics["history"][-1]["step"] if metrics["history"] else None,
                   validation=_buckets(final),
                   validation_macro=final.get("summary", {}).get("macro"),
                   train_seconds=metrics.get("train_seconds"),
                   parameters=metrics.get("parameters"),
                   sampled_examples=metrics.get("sampled_examples"),
                   approx_training_flops=metrics.get("approx_training_flops"),
                   updated=_iso(datetime.fromtimestamp((directory / "metrics.json").stat().st_mtime)))
        test = _test(directory)
        if test:
            row.update(test=test["buckets"], test_macro=test["macro"])
    elif (directory / "failed.json").exists():
        row["status"] = "failed"
    elif directory.name in live:
        current = live[directory.name]
        row.update(status="training", steps=current["steps"], step=current["validation_step"])
        if current["history"]:
            latest = current["history"][-1]["validation"]
            row.update(validation=latest, validation_macro=sum(latest.values()) / len(latest))
    return row


def scan_runs(runs_root: Path, live: dict[str, dict]) -> list[dict]:
    directories = [p for p in runs_root.rglob("b*-l*-B*-lr*-s*")
                   if p.is_dir() and RUN_NAME.match(p.name)]
    # A live run name can also exist, finished, in another experiment's directory.
    claimed: dict[str, Path] = {}
    for directory in directories:
        if directory.name in live and not (directory / "metrics.json").exists():
            best = claimed.get(directory.name)
            if best is None or directory.stat().st_mtime > best.stat().st_mtime:
                claimed[directory.name] = directory
    rows = []
    for directory in directories:
        owned = {k: v for k, v in live.items() if claimed.get(k) == directory}
        rows.append(run_row(directory, runs_root, owned))
    return sorted(rows, key=lambda row: (row["group"], row["name"]))


def run_detail(root: Path, run_id: str, live: dict[str, dict]) -> dict | None:
    directory = _inside(root / "runs", run_id)
    if directory is None or not directory.is_dir() or not RUN_NAME.match(directory.name):
        return None
    metrics = CACHE.get(directory / "metrics.json", json.loads)
    detail = {"id": run_id, "config": None, "history": [], "test": _test(directory),
              "depth": None, "live": False}
    if metrics:
        detail.update(config=metrics["config"], parameters=metrics.get("parameters"),
                      history=[{"step": h["step"], "train_loss": h["train_loss"],
                                "validation": h["validation"]} for h in metrics["history"]])
        depth = CACHE.get(directory / "eval-test-depth.json", json.loads)
        if depth:
            detail["depth"] = {loops: {"buckets": _buckets(scores),
                                       "macro": scores["summary"]["macro"]}
                               for loops, scores in depth["results"].items()}
    elif directory.name in live:
        detail.update(live=True, history=live[directory.name]["history"])
    return detail


def gpu_status() -> dict | None:
    fields = "name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    try:
        output = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    values = [value.strip() for value in output.splitlines()[0].split(",")]

    def number(text: str) -> float | None:
        try:
            return float(text)
        except ValueError:
            return None

    return {"name": values[0], "utilization": number(values[1]), "memory_used": number(values[2]),
            "memory_total": number(values[3]), "temperature": number(values[4]),
            "power": number(values[5])}


def status_table(readme: Path) -> list[dict]:
    """Rows of the README's status table: experiment, linked report, question, status."""
    rows, inside = [], False
    try:
        lines = readme.read_text(encoding="utf-8").splitlines()
    except OSError:
        return rows
    for line in lines:
        if line.startswith("## "):
            inside = line.strip() == "## Status"
            continue
        if not inside or not line.startswith("|") or set(line) <= set("|- "):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 3 or cells[0] == "Experiment":
            continue
        link = re.match(r"\[(.+?)\]\((.+?)\)", cells[0])
        rows.append({"experiment": link[1] if link else cells[0],
                     "report": link[2] if link else None,
                     "question": cells[1], "status": cells[2]})
    return rows


def result_files(root: Path) -> dict:
    reports = sorted(p.relative_to(root).as_posix() for p in (root / "docs").glob("*.md"))
    results = sorted(p.relative_to(root).as_posix() for p in (root / "results").rglob("*")
                     if p.suffix in (".md", ".png"))
    return {"docs": reports, "results": results}


def campaign_summary(root: Path, pipelines: list[dict], runs: list[dict], now: datetime) -> dict | None:
    """Combine the supervisor's last event with frozen round plans, not the all-time sweep count."""
    folder = root / "results" / "campaign"
    pipeline = next((p for p in pipelines if p["name"] == "campaign"), None)
    if pipeline is None and not folder.is_dir():
        return None
    from loopbudget import campaign, coverage, frontier, looplaw, transferlaw

    def record(path: Path) -> dict:
        value = CACHE.get(path, json.loads)
        if not isinstance(value, dict):
            raise ValueError(f"Missing or incomplete {path.parent.name}/{path.name}")
        return value

    current = last = upcoming = None
    cadence_path = folder / "cadence.json"
    continuous = cadence_path.is_file()
    agenda = (folder / "factory.json").is_file()
    scale = (folder / "scale.json").is_file()
    transfer = (folder / "coverage.json").is_file()
    law = (folder / "looplaw.json").is_file()
    end, window, limit = campaign.limits(law)
    controller = (root / "runs" / "campaign-controller.lock").is_file()
    paused = (root / "runs" / "research.pause").exists()
    starts = None
    try:
        if continuous and record(cadence_path)["cadence"] != "continuous":
            raise ValueError("Unknown schedule")
        if agenda and (not continuous or record(folder / "factory.json")["policy"] != "rate-controls-v1"):
            raise ValueError("Unknown factory handoff")
        if (folder / "timing.json").is_file():
            timing = record(folder / "timing.json")
            if not agenda or timing["policy"] != "reserved-windows-v1":
                raise ValueError("Unknown admission policy")
            starts = timing["after_round"] + 1  # The separately authorized recovery used a start.
        if scale:
            handoff = record(folder / "scale.json")
            if starts is None or handoff["policy"] != frontier.POLICY or handoff["after_round"] != frontier.AFTER:
                raise ValueError("Unknown scale handoff")
        if transfer:
            handoff = record(folder / "coverage.json")
            if not scale or handoff["policy"] != coverage.POLICY or handoff["after_round"] != coverage.AFTER:
                raise ValueError("Unknown coverage handoff")
        if law:
            handoff = record(folder / "looplaw.json")
            if not transfer or handoff["policy"] != looplaw.POLICY or handoff["after_round"] != looplaw.AFTER:
                raise ValueError("Unknown loop-law handoff")
        for number, directory in enumerate(campaign.round_folders(folder), 1):
            plan = record(directory / "plan.json")
            if current or directory.name != f"round-{number:02}" or plan["round"] != number:
                raise ValueError("Unexpected round order")
            question = plan["question"]
            if "start" in plan:
                _, used = campaign.window_files(root, number)
                starts = plan["start"] + int(used.is_file())
            receipt = directory / "complete.json"
            if receipt.is_file():
                result = record(receipt)
                if "continuation" in result:
                    starts = result["continuation"]["start"]
                last = {"number": number, "axis": question["axis"], "outcome": result["outcome"],
                        "digits": question.get("digits"), "lesson": result["lesson"], "slot": plan["slot"]}
                if question.get("grid") == "scale":
                    last["title"] = frontier.TITLES[question["axis"]]
                elif question.get("grid") == "coverage":
                    last["title"] = coverage.title(question)
                elif question.get("grid") == "loop-law":
                    last["title"] = looplaw.title(question)
                upcoming = result["next"]
                continue
            design = plan["design"]
            arms = design["arms"]
            prefix = f"campaign-{number:02}-"
            expected = (set(coverage.ARMS) if question.get("grid") == "coverage" else
                        {looplaw.arm(n) for n in question["loops"]} if question.get("grid") == "loop-law"
                        else {"reference", "candidate"})
            if set(arms) != expected:
                raise ValueError("Unexpected round arms")
            groups = {prefix + arm for arm in arms}
            trials = [r for r in runs if r["group"].removesuffix("-pilot") in groups]
            pilots = [r for r in trials if r["group"].endswith("-pilot")]
            active = next((r for r in trials if r["status"] == "training"), None)
            current = {
                "number": number, "question": question, "why": plan["why"],
                "arms": {key: {**{k: arm["config"][k] for k in ("width", "blocks", "loops", "batch_size")},
                               "placement": arm["config"].get("placement", "whole"),
                               "pool": arm["config"].get("train_pool_size", 0),
                               "hard_mix": arm["config"].get("hard_mix", False),
                               "hard_percent": arm["config"].get("hard_percent", -1),
                               "format": arm["config"].get("answer_format", "plain"),
                               "order": "".join(chr(65 + i) for i in arm.get("block_order", [])),
                               "parameters": arm["parameters"], "steps": arm["steps"]}
                         for key, arm in arms.items()},
                "pilot_total": len(design["pilot_seeds"]) * sum(len(a["rates"]) for a in arms.values()),
                "pilot_done": sum(r["status"] == "done" for r in pilots),
                "test_total": len(design["confirmation_seeds"]) * len(arms),
                "test_done": sum(r["test"] is not None for r in trials if r["group"] in groups),
                "selected": (directory / "selection.json").is_file(),
                "active_arm": active["group"][len(prefix):].removesuffix("-pilot") if active else None,
            }
            upcoming = None  # A subsequent question does not exist until this round is evaluated.
        next_at = None
        if agenda and not current and last and last["number"] == campaign.REVIEWED_ROUNDS:
            upcoming, last["lesson"] = campaign.factory_question([])
        if scale and not current and last and last["number"] == frontier.AFTER:
            starts = 0
            upcoming, last["lesson"] = frontier.next_question([])
        if transfer and not current and last and last["number"] == coverage.AFTER:
            upcoming = coverage.question(coverage.AFTER + 1)
            last["lesson"] = "Coverage study registered after resource review."
        if law and not current and last and last["number"] == looplaw.AFTER:
            starts = 0
            upcoming = looplaw.next_question([{}] * looplaw.AFTER)[0]
            last["lesson"] = "Loop-law study registered after the start limit."
        if (folder / "transferlaw.json").is_file():
            handoff = record(folder / "transferlaw.json")
            if not law or handoff["policy"] != transferlaw.POLICY or handoff["after_round"] != transferlaw.AFTER:
                raise ValueError("Unknown loop-transfer handoff")
            if not current and last and last["number"] == transferlaw.AFTER:
                upcoming, last["lesson"] = transferlaw.next_question([])
        question = current["question"] if current else upcoming
        if question and question.get("grid") == "coverage":
            title = coverage.title(question)
        elif question and question.get("grid") == "loop-law":
            title = looplaw.title(question)
        else:
            title = frontier.TITLES[question["axis"]] if scale and question else None
        if upcoming and last and not continuous:
            next_at = (datetime.fromisoformat(last["slot"]) + campaign.SLOT).isoformat()
    except (KeyError, TypeError, ValueError) as error:
        return {"status": "unverified", "reason": f"Cannot read campaign records: {error}"}

    event = (pipeline or {}).get("event") or ""
    if event.startswith("Stopped:"):
        status, reason = "stopped", event.removeprefix("Stopped: ")
    elif agenda and upcoming and pipeline and pipeline["status"] == "done":
        status, reason = "unverified", "Factory handoff registered. No new supervisor activity yet."
    elif pipeline and pipeline["status"] == "done":
        status, reason = "done", event.removeprefix("Done: ")
    elif not current and last and not upcoming:
        status, reason = "done", last["lesson"]
    elif pipeline and pipeline["active"]:
        status, reason = "training", "Pause requested for the next trial." if paused else ""
    elif paused:
        status, reason = "paused", "Local pause requested. No new trials will start."
    elif not pipeline or not controller:
        status, reason = "unverified", "No supervisor log or lock. Check the local worker."
    elif continuous and pipeline["quiet_minutes"] >= QUIET_MINUTES:
        status, reason = "unverified", f"No recent supervisor update. Last event: {event}"
    elif not current and now.astimezone() + window > end:
        status, reason = "done", "Not enough time left in the campaign for another full round."
    elif pipeline["status"] == "waiting":
        status = "waiting"
        reason = event.removeprefix("Waiting: ")
        if reason == "this slot already ran":
            reason = "The previous comparison used this window. No training is running."
    elif pipeline["status"] in ("stalled", "ended"):
        status, reason = "unverified", f"No recent training progress. Last event: {event}"
    else:
        status, reason = "checking", "Checking results and eligibility for the next trial."
    return {"status": status, "reason": reason, "continuous": continuous, "factory": agenda, "current": current,
            "starts": starts, "scale": scale, "coverage": transfer, "law": law, "title": title,
            "last": last, "next": upcoming if status not in ("done", "stopped") else None,
            "next_at": next_at, "end": end.isoformat(), "limit": limit}


def _inside(base: Path, relative: str) -> Path | None:
    path = (base / relative).resolve()
    return path if path.is_relative_to(base.resolve()) else None


def readable_file(root: Path, relative: str) -> Path | None:
    """A report or figure under results/ or docs/; None for anything else."""
    path = _inside(root, relative)
    if path is None or path.suffix not in FILE_TYPES or not path.is_file():
        return None
    allowed = [(root / name).resolve() for name in ("results", "docs")]
    return path if any(path.is_relative_to(base) for base in allowed) else None


def state(root: Path, now: datetime | None = None, gpu: bool = True) -> dict:
    now = now or datetime.now()
    runs_root = root / "runs"
    logs = sorted(runs_root.glob("*.log")) if runs_root.is_dir() else []
    pipelines = [summary for log in logs if not log.stem.endswith("-console")
                 and (summary := pipeline_summary(log, now))]
    live = {run["name"]: run for p in pipelines for run in p["active"]}
    runs = scan_runs(runs_root, live) if runs_root.is_dir() else []
    return {"now": _iso(now), "root": str(root), "gpu": gpu_status() if gpu else None,
            "pipelines": pipelines, "campaign": campaign_summary(root, pipelines, runs, now),
            "runs": runs, "status": status_table(root / "README.md"),
            "files": result_files(root)}


def activity(root: Path, now: datetime | None = None) -> dict:
    """The factory needs checkpoint evidence, not the dashboard's run inventory or device data."""
    now = now or datetime.now()
    pipelines = [p for name in ("exp12", "exp13", "campaign")
                 if (p := pipeline_summary(root / "runs" / f"{name}-pipeline.log", now, recent_only=True))]
    sample = {"now": _iso(now), "pipelines": []}
    # Idle reports require the same campaign, lock and pause checks as the dashboard.
    if not any(p["status"] == "running" for p in pipelines):
        summary = campaign_summary(root, pipelines, [], now)
        if summary:
            sample["campaign"] = {"status": summary["status"]}
    for pipeline in pipelines:
        active = []
        for run in pipeline["active"]:
            trial = {k: run[k] for k in ("starting", "steps", "validation_step")}
            trial["history"] = [{"step": p["step"], "time": p["time"]} for p in run["history"][-1:]]
            active.append(trial)
        sample["pipelines"].append({"name": pipeline["name"], "status": pipeline["status"],
                                    "updated": pipeline["updated"], "active": active})
    return sample


class _Handler(BaseHTTPRequestHandler):
    server: "DashboardServer"

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        url = urlparse(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        root = self.server.root
        if url.path == "/":
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/activity":
            try:
                sample = activity(root)
            except (OSError, ValueError):
                self._send(503, b"Research observation unavailable", "text/plain")
            else:
                self._json(sample)
        elif url.path == "/api/state":
            self._json(self.server.cached_state())
        elif url.path == "/api/run":
            live = {run["name"]: run for p in self.server.cached_state()["pipelines"]
                    for run in p["active"]}
            detail = run_detail(root, query.get("id", ""), live)
            if detail is None:
                self._send(404, b"no such run", "text/plain")
            else:
                self._json(detail)
        elif url.path == "/file":
            path = readable_file(root, query.get("path", ""))
            if path is None:
                self._send(404, b"not found", "text/plain")
            else:
                self._send(200, path.read_bytes(), FILE_TYPES[path.suffix])
        else:
            self._send(404, b"not found", "text/plain")

    def _json(self, value: dict) -> None:
        self._send(200, json.dumps(value, allow_nan=False).encode(), "application/json")

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, root: Path, host: str, port: int, refresh: float = 3.0) -> None:
        super().__init__((host, port), _Handler)
        self.root, self.refresh = root.resolve(), refresh
        self._state: tuple[float, dict] | None = None
        self._lock = threading.Lock()

    def cached_state(self) -> dict:
        with self._lock:
            if self._state is None or time.monotonic() - self._state[0] > self.refresh:
                snapshot = state(self.root)
                self._state = (time.monotonic(), snapshot)
            return self._state[1]


def serve(root: Path, host: str = "127.0.0.1", port: int = 8050) -> None:
    server = DashboardServer(root, host, port)
    print(f"Dashboard for {server.root} at http://{host}:{server.server_address[1]} (Ctrl+C stops)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
