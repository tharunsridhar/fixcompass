"""One saved result as text for the terminal."""

from typing import Any

from agent.loop import MAX_STEPS


def result_view(result: dict[str, Any]) -> str:
    usage = result["usage"]
    tokens = usage["input_tokens"] + usage["output_tokens"]
    steps = max((step["n"] for step in result["steps"]), default=0)
    issue = result["issue"]
    lines = [
        f'{result["repo"]}  issue #{issue["number"]}  "{issue["title"]}"',
        f"{result['provider']} / {result['model']}   steps {steps}/{MAX_STEPS}   "
        f"tokens {tokens:,}   {result['seconds']:.0f}s",
        "",
    ]
    if result["files"]:
        width = max(len(item["path"]) for item in result["files"])
        lines.append(f" #  {'file':<{width}}  why")
        lines += [f" {item['rank']}  {item['path']:<{width}}  {item['reason']}" for item in result["files"]]
    else:
        detail = f": {result['error']}" if result["error"] else ""
        lines.append(f"No files. Status {result['status']}{detail}")
    checked = result["evaluation"]
    if checked:
        counted = "counted" if checked["counted_in_score"] else f"not counted: {checked['filter_reason']}"
        lines += ["", f"Check against the real fix ({counted})"]
        lines += [f" found   {path}" for path in checked["found"]]
        lines += [f" missed  {path}" for path in checked["missed"]]
        lines.append(f" recall@5  {checked['recall_at_5']:.2f}")
    return "\n".join(lines)
