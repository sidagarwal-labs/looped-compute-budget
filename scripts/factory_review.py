"""Noninteractive publication for the local factory. Never read commands from GitHub."""

from collections.abc import Callable
import json
import os
from pathlib import Path
import subprocess

from loopbudget import campaign, factory, frontier


REPO = f"https://github.com/{factory.ORDER['repository']}"
ORDER = f"repos/sidagarwal-labs/portfolio/issues/{factory.ORDER['ticket']}"
TRAILER = "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
NOTICES = {
    "finished": "The registered comparisons or the 42-start allowance are exhausted. No new work will start. "
                "Should the next registration prioritize more paired seeds, a different task, or finish here?",
    "window": "There is no longer room for a full comparison before the January 5 cutoff. "
              "The window does not renew. Leave any proposed new scope and budget here.",
    "timing": "The validation pilots exceeded the registered time projection. Confirmation was not started. "
              "Should a new registration use smaller budgets or a cheaper comparison?",
    "stopped": "The local controller stopped on an execution, safety or evidence check. "
               "Inspect the local dashboard before deciding whether to retire this comparison. "
               "No partial trial will be retried automatically.",
    "publication": "Verified results are saved locally but publication could not be confirmed. "
                   "Please check the research branch and publishing access. Eligible local trials can continue.",
}


def command(*args: str, cwd: Path | None = None, payload: str | None = None) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never",
           "GH_PROMPT_DISABLED": "1", "GH_NO_UPDATE_NOTIFIER": "1"}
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


def publish(root: Path, through: int) -> None:
    """Publish only replayed receipts and the generated review, never an unrelated local commit."""
    scale = (root / "results" / "campaign" / "scale.json").is_file()
    first = frontier.AFTER + 1 if scale else campaign.REVIEWED_ROUNDS + 1
    limit = frontier.AFTER + campaign.MAX_ROUNDS if scale else campaign.MAX_ROUNDS
    if not first <= through <= limit:
        raise ValueError("No registered factory results to publish")

    def git(*args: str) -> str:
        return command("git", "--no-pager", *args, cwd=root)

    if (Path(git("rev-parse", "--show-toplevel")).resolve() != root
            or git("branch", "--show-current") != "main"
            or git("remote", "get-url", "--push", "--all", "origin") != REPO + ".git"
            or git("diff", "--cached", "--name-only")):
        raise ValueError("Expected owned research main with no staged changes")
    parent = git("rev-parse", "HEAD")
    if git("ls-remote", "--exit-code", REPO + ".git", "refs/heads/main") != f"{parent}\trefs/heads/main":
        raise ValueError("Research main has unpublished or remote changes; never merge automatically")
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
