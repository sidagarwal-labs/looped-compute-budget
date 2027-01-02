"""Noninteractive publication for the local factory. Never read commands from GitHub."""

from collections.abc import Callable
from functools import partial
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from loopbudget import campaign, coverage, factory, frontier, looplaw, transferlaw


REPO = f"https://github.com/{factory.ORDER['repository']}"
ORDER = f"repos/sidagarwal-labs/portfolio/issues/{factory.ORDER['ticket']}"
TRAILER = "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
NOTICES = {
    "finished": "The registered comparisons or the start allowance are exhausted. No new work will start. "
                "Should the next registration prioritize more paired seeds, a different task, or finish here?",
    "window": "There is no longer room for a full comparison before the registered cutoff. "
              "The window does not renew. Leave any proposed new scope and budget here.",
    "timing": "The validation pilots exceeded the registered time projection. Confirmation was not started. "
              "Should a new registration use smaller budgets or a cheaper comparison?",
    "stopped": "The local controller stopped on an execution, safety or evidence check. "
               "Inspect the local dashboard before deciding whether to retire this comparison. "
               "No partial trial will be retried automatically.",
    "publication": "Verified results are saved locally but publication could not be confirmed. "
                   "Please check the research branch and publishing access. Eligible local trials can continue.",
    "readme": "The research README refresh is pending. Check the local publication log and the research "
              "checkout. The verified campaign report remains the source of results.",
}


def command(*args: str, cwd: Path | None = None, payload: str | None = None, index: Path | None = None) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never",
           "GH_PROMPT_DISABLED": "1", "GH_NO_UPDATE_NOTIFIER": "1"}
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    return subprocess.run(args, cwd=cwd, env=env, text=True, encoding="utf-8", input=payload,
                          stdin=subprocess.DEVNULL if payload is None else None,
                          stdout=subprocess.PIPE, check=True, timeout=45).stdout.strip()


def comment(body: str) -> str:
    api = ("gh", "api", "--hostname", "github.com")
    if command(*api, "user", "--jq", ".login") != "sidagarwal-labs":
        raise ValueError("Unexpected factory publisher identity")
    url = command(*api, f"{ORDER}/comments", "--method", "POST", "--input", "-", "--jq", ".html_url",
                  payload=json.dumps({"body": body}))
    if not url.startswith(f"https://github.com/{ORDER.removeprefix('repos/')}#issuecomment-"):
        raise ValueError("GitHub did not confirm the factory comment")
    return url


def notify(event: str, log: Callable[[str], None]) -> None:
    # Only public, fixed messages leave this machine, never raw worker errors or paths.
    body = (f"**Research factory: operator input requested**\n\n{NOTICES[event]}\n\n"
            f"[Evidence]({REPO}/tree/main/results/campaign) | "
            f"[Policy]({REPO}/blob/main/docs/scaling-campaign.md#factory-queue)\n\n"
            "Leave feedback on this issue. Replies do not run commands or authorize more compute.")
    try:
        link = comment(body)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        log(f"Factory notice not delivered ({event}): {error}")
    else:
        log(f"Factory notice: {link}")


def synced_main(root: Path) -> str:
    git = partial(command, "git", "--no-pager", cwd=root)
    if (Path(git("rev-parse", "--show-toplevel")).resolve() != root
            or git("branch", "--show-current") != "main"
            or git("remote", "get-url", "--push", "--all", "origin") != REPO + ".git"
            or git("diff", "--cached", "--name-only")):
        raise ValueError("Expected owned research main with no staged changes")
    parent = git("rev-parse", "HEAD")
    if git("ls-remote", "--exit-code", REPO + ".git", "refs/heads/main") != f"{parent}\trefs/heads/main":
        raise ValueError("Research main has unpublished or remote changes; never merge automatically")
    return parent


def publish(root: Path, through: int) -> None:
    """Publish only replayed receipts and the generated review, never an unrelated local commit."""
    scale = (root / "results" / "campaign" / "scale.json").is_file()
    law = (root / "results" / "campaign" / "looplaw.json").is_file()
    first = frontier.AFTER + 1 if scale else campaign.REVIEWED_ROUNDS + 1
    limit = (looplaw.AFTER + looplaw.MAX_STARTS if law else
             frontier.AFTER + campaign.MAX_ROUNDS if scale else campaign.MAX_ROUNDS)
    if not first <= through <= limit:
        raise ValueError("No registered factory results to publish")

    git = partial(command, "git", "--no-pager", cwd=root)
    parent = synced_main(root)
    if through > transferlaw.AFTER and law:
        if not (root / "results" / "campaign" / "transferlaw.json").is_file():
            raise ValueError("Missing loop-transfer registration")
        first = transferlaw.AFTER + 1
        files = ["results/campaign/transfer-law.md"]
    elif through > looplaw.AFTER and law:
        first = looplaw.AFTER + 1
        files = ["results/campaign/loop-law.md"]
    elif through > coverage.AFTER and (root / "results" / "campaign" / "coverage.json").is_file():
        first = coverage.AFTER + 1
        files = ["results/campaign/coverage.md"]
    else:
        files = ["results/campaign/scale.md" if scale else "results/campaign/factory.md"]
    for number in range(first, through + 1):
        files.extend(f"results/campaign/round-{number:02}/{name}.json" for name in ("plan", "selection", "complete"))
    if any(not (root / path).is_file() or (root / path).resolve() != root / path for path in files):
        raise ValueError("Expected regular, local factory evidence files")
    if not git("status", "--porcelain", "--", *files):
        return
    git("add", "--", *files)
    git("commit", "--only", "-m", f"Publish verified factory results through round {through}",
        "-m", TRAILER, "--", *files)
    head = git("rev-parse", "HEAD")
    if (git("show", "-s", "--format=%P", head) != parent
            or set(git("diff", "--name-only", parent, head).splitlines()) - set(files)):
        raise ValueError("Unexpected commit or file outside reviewed evidence; refusing push")
    git("push", "origin", f"{head}:refs/heads/main")


def published_scale(root: Path) -> tuple[str, int]:
    """Follow successful pushes only, not the working copy or an unpushed result."""
    release = command("git", "--no-pager", "log", "-1", "--format=%H %s", "refs/remotes/origin/main",
                      "--", "results/campaign/scale.md", "results/campaign/coverage.md",
                      "results/campaign/loop-law.md", "results/campaign/transfer-law.md", cwd=root)
    match = re.fullmatch(r"([0-9a-f]{40}) Publish verified factory results through round (\d+)", release)
    if not match or not frontier.AFTER < int(match[2]) <= looplaw.AFTER + looplaw.MAX_STARTS:
        raise ValueError("Expected a published placement and scale report")
    return match[1], int(match[2])


def replace_latest(text: str, summary: str) -> str:
    start, end = "<!-- factory:latest -->", "<!-- /factory:latest -->"
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
        raise ValueError("Expected one ordered pair of README factory markers")
    return text[:text.index(start) + len(start)] + "\n" + summary + "\n" + text[text.index(end):]


def publish_readme(root: Path, revision: str, through: int, summary: str) -> bool:
    """Prepare one README-only commit without touching the supervisor's index or advancing main offline."""
    git = partial(command, "git", "--no-pager", cwd=root)
    path = root / "README.md"
    if path.resolve() != path or not path.is_file() or git("status", "--porcelain", "--", "README.md"):
        raise ValueError("Expected a clean, regular README")
    text = path.read_text(encoding="utf-8")
    updated = replace_latest(text, summary)
    if text == updated:
        return False
    parent = synced_main(root)
    if (parent != revision or published_scale(root) != (revision, through)
            or git("hash-object", "--path=README.md", "--stdin", payload=text) != git("rev-parse", f"{parent}:README.md")):
        raise ValueError("Expected the published comparison and its original README at the tip of main")

    blob = git("hash-object", "-w", "--path=README.md", "--stdin", payload=updated)
    with tempfile.TemporaryDirectory(prefix="factory-readme-") as temp:
        index = Path(temp) / "index"
        git("read-tree", parent, index=index)
        git("update-index", "--cacheinfo", f"100644,{blob},README.md", index=index)
        tree = git("write-tree", index=index)
    head = git("commit-tree", tree, "-p", parent, "-m", f"Refresh README from verified round {through}", "-m", TRAILER)
    if git("diff", "--name-only", parent, head) != "README.md":
        raise ValueError("Refusing to publish changes outside the README")
    git("push", "origin", f"{head}:refs/heads/main")
    if git("branch", "--show-current") != "main" or git("rev-parse", "HEAD") != parent:
        raise ValueError("Checkout changed during README publication; inspect before advancing")
    git("merge", "--ff-only", head)
    return True
