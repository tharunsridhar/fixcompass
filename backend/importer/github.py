"""Download merged pull requests that close an issue, one saved file for each page of results."""

import json
import re
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import config
import requests

API_URL = "https://api.github.com/graphql"
QUERY_FILE = Path(__file__).with_name("search.graphql")
SEARCH_LIMIT = 1000  # one search never returns more results than this
ATTEMPTS = 5
TIMEOUT_SECONDS = 60


class GitHubError(Exception):
    """GitHub, or the request to it, cannot be used as asked."""


def _now() -> datetime:
    return datetime.now(UTC)


def _quiet(message: str) -> None:
    pass


def check_repo(repo: str) -> tuple[str, str]:
    """Split owner/name, refusing anything that could be read as a path or an option."""
    found = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9-]*)/([A-Za-z0-9_.-]+)", repo)
    if not found or ".." in repo or found.group(2) == ".":
        raise GitHubError(f"Not a repository name: {repo!r}. Use owner/name.")
    return found.group(1), found.group(2)


def repo_folder(repo: str) -> str:
    owner, name = check_repo(repo)
    return f"{owner}__{name}"


def _check_range(date_from: str, date_to: str, today: date) -> tuple[str, str]:
    try:
        first, last = date.fromisoformat(date_from), date.fromisoformat(date_to)
    except ValueError:
        raise GitHubError("Dates must look like 2026-05-31.") from None
    if first > last:
        raise GitHubError("The first date is after the last date.")
    if last >= today:
        raise GitHubError(
            f"The range ends on {last}, which has not finished (UTC). Saved pages are never "
            "fetched again, so use a last date before today."
        )
    return first.isoformat(), last.isoformat()


def _rate_limit_wait(response: Any, body: Any, attempt: int, now: datetime) -> float | None:
    """Seconds to wait if this reply is a rate limit, otherwise None."""
    headers = response.headers
    errors = body.get("errors") if isinstance(body, dict) else None
    limited = response.status_code == 429 or any(
        error.get("type") == "RATE_LIMITED" for error in errors or []
    )
    if response.status_code == 403:
        text = str(body.get("message", "")) if isinstance(body, dict) else ""
        limited = (
            "retry-after" in headers
            or headers.get("x-ratelimit-remaining") == "0"
            or "rate limit" in text.lower()
        )
    if not limited:
        return None
    if str(headers.get("retry-after", "")).isdigit():
        return float(headers["retry-after"])
    reset = str(headers.get("x-ratelimit-reset", ""))
    if headers.get("x-ratelimit-remaining") == "0" and reset.isdigit():
        return max(float(reset) - now.timestamp(), 0) + 1
    return 60.0 * 2**attempt


def graphql(
    query: str,
    variables: dict[str, Any],
    token: str,
    *,
    post: Callable[..., Any] = requests.post,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], datetime] = _now,
    report: Callable[[str], None] = _quiet,
) -> dict[str, Any]:
    """Send one query and return the whole reply. Waits out rate limits and short failures."""
    token = token.strip()
    problem = "no attempt was made"
    for attempt in range(ATTEMPTS):
        try:
            response = post(
                API_URL,
                json={"query": query, "variables": variables},
                headers={"Authorization": f"Bearer {token}"},
                timeout=TIMEOUT_SECONDS,
            )
        except requests.RequestException as error:
            # The error text can repeat the request headers, so only its type is shown.
            problem = f"could not reach GitHub ({type(error).__name__})"
            wait = 2.0**attempt
        else:
            try:
                body = response.json()
            except ValueError:
                body = None
            limit = _rate_limit_wait(response, body, attempt, clock())
            if limit is not None:
                problem, wait = "GitHub rate limit", limit
            elif response.status_code >= 500:
                problem, wait = f"GitHub server error {response.status_code}", 2.0**attempt
            elif response.status_code == 401:
                raise GitHubError("GitHub rejected the token (401). Check GITHUB_TOKEN.")
            elif response.status_code != 200 or not isinstance(body, dict):
                message = body.get("message", "") if isinstance(body, dict) else "unreadable reply"
                raise GitHubError(f"GitHub replied {response.status_code}: {message}".replace(token, "***"))
            elif not body.get("errors") and not isinstance(body.get("data"), dict):
                raise GitHubError(
                    f"GitHub sent no data: {body.get('message', 'unreadable reply')}".replace(token, "***")
                )
            elif body.get("errors"):
                messages = "; ".join(str(error.get("message", error)) for error in body["errors"])
                raise GitHubError(f"GitHub query failed: {messages}".replace(token, "***"))
            else:
                return body
        if attempt < ATTEMPTS - 1:
            report(f"{problem}; waiting {wait:.0f} seconds")
            sleep(wait)
    raise GitHubError(f"Gave up after {ATTEMPTS} attempts: {problem}.")


def _read_page(path: Path) -> dict[str, Any] | None:
    """A saved page, or None if it is missing or only partly written."""
    try:
        reply = json.loads(path.read_text(encoding="utf-8"))
        search = reply["data"]["search"]
        search["nodes"], search["pageInfo"]["hasNextPage"], search["pageInfo"]["endCursor"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return reply


def _save_page(path: Path, reply: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".tmp")
    unfinished.write_text(json.dumps(reply, ensure_ascii=False), encoding="utf-8")
    unfinished.replace(path)


def fetch(
    repo: str,
    date_from: str,
    date_to: str,
    out_dir: Path,
    *,
    token: str | None = None,
    post: Callable[..., Any] = requests.post,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], datetime] = _now,
    report: Callable[[str], None] = _quiet,
) -> int:
    """Save every page of the search and return how many pull requests the pages hold.

    Pages already saved are read from disk, so a second run downloads nothing new.
    """
    owner, name = check_repo(repo)
    first, last = _check_range(date_from, date_to, clock().date())
    search_text = f"repo:{owner}/{name} is:pr is:merged linked:issue merged:{first}..{last}"
    query = QUERY_FILE.read_text(encoding="utf-8")
    after: str | None = None
    number = 1
    total = 0
    while True:
        path = Path(out_dir) / f"{owner}__{name}_{first}_{last}_p{number:02d}.json"
        reply = _read_page(path)
        if reply is None:
            if token is None:
                token = config.load().github_token()
            variables = {"q": search_text, "after": after}
            reply = graphql(query, variables, token, post=post, sleep=sleep, clock=clock, report=report)
            found = reply["data"]["search"]["issueCount"]
            if found > SEARCH_LIMIT:
                raise GitHubError(
                    f"The search found {found} results and returns at most {SEARCH_LIMIT}. "
                    "Use a smaller date range."
                )
            _save_page(path, reply)
            report(f"saved {path.name}")
        else:
            report(f"kept {path.name}")
        search = reply["data"]["search"]
        total += len(search["nodes"])
        if not search["pageInfo"]["hasNextPage"]:
            return total
        after = search["pageInfo"]["endCursor"]
        number += 1


def _pull_request_fields() -> str:
    """The fields of one pull request, copied from the search query so both always match."""
    query = QUERY_FILE.read_text(encoding="utf-8")
    start = query.index("{", query.index("... on PullRequest")) + 1
    depth, position = 1, start
    while depth:
        depth += {"{": 1, "}": -1}.get(query[position], 0)
        position += 1
    return query[start : position - 1]


def _in_repository(
    repo: str, kind: str, fields: str, number: int, token: str, **options: Any
) -> dict[str, Any]:
    owner, name = check_repo(repo)
    query = (
        "query($owner: String!, $name: String!, $number: Int!) { repository(owner: $owner, name: $name) "
        f"{{ {kind}(number: $number) {{ {fields} }} }} }}"
    )
    variables = {"owner": owner, "name": name, "number": number}
    reply = graphql(query, variables, token, **options)
    found = (reply["data"].get("repository") or {}).get(kind)
    if not found:
        raise GitHubError(f"{repo} has no {kind} number {number}, or you cannot see it.")
    return found


def pull_request(repo: str, number: int, token: str, **options: Any) -> dict[str, Any]:
    """One pull request with the same fields the search returns."""
    return _in_repository(repo, "pullRequest", _pull_request_fields(), number, token, **options)


def issue(repo: str, number: int, token: str, **options: Any) -> dict[str, Any]:
    return _in_repository(repo, "issue", "number title body state", number, token, **options)


def newest_commit(repo_dir: Path) -> str:
    """Fetch, then return the newest commit of the default branch."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(repo_dir), *args], capture_output=True, text=True, encoding="utf-8"
        )

    fetched = git("fetch", "--quiet", "origin")
    if fetched.returncode != 0:
        raise GitHubError(f"git fetch failed: {fetched.stderr.strip()}")
    found = git("rev-parse", "--verify", "--quiet", "origin/HEAD^{commit}")
    if found.returncode != 0:
        git("remote", "set-head", "origin", "--auto")
        found = git("rev-parse", "--verify", "--quiet", "origin/HEAD^{commit}")
    if found.returncode != 0:
        raise GitHubError(f"Could not find the default branch of {repo_dir}.")
    return found.stdout.strip()


def ensure_commit(repo_dir: Path, sha: str) -> None:
    """Fetch one old commit if the clone does not have it."""
    if not re.fullmatch(r"[0-9a-fA-F]{40}", sha):
        raise GitHubError("A commit id must be 40 hexadecimal characters.")
    has = ["git", "-C", str(repo_dir), "cat-file", "-e", f"{sha}^{{commit}}"]
    if subprocess.run(has, capture_output=True).returncode == 0:
        return
    subprocess.run(["git", "-C", str(repo_dir), "fetch", "--quiet", "origin", sha], capture_output=True)
    if subprocess.run(has, capture_output=True).returncode != 0:
        raise GitHubError(f"Commit {sha} is not in {repo_dir} and could not be fetched.")


def clone(
    repo: str,
    repos_dir: Path = config.REPOS_DIR,
    *,
    url: str | None = None,
    report: Callable[[str], None] = _quiet,
) -> Path:
    """Make a full clone once. Old commits are needed, so the history is never cut short."""
    target = Path(repos_dir) / repo_folder(repo)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        report(f"cloning {repo}")
        source = url or f"https://github.com/{repo}.git"
        done = subprocess.run(
            ["git", "clone", "--quiet", "--", source, str(target)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if done.returncode != 0:
            raise GitHubError(f"git clone failed: {done.stderr.strip()}")
    check = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
        capture_output=True,
    )
    if check.returncode != 0 or not (target / ".git").is_dir():
        raise GitHubError(f"{target} is not a complete clone. Delete that folder and try again.")
    return target
