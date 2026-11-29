"""A new rule is kept only if it makes more validate cases better than worse."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from schema import Case, Rule

MARGIN = 2  # starting value. Raise it if repeated runs without rules differ by this much.
MINIMUM_CASES = 5


class GateError(ValueError):
    """The scores needed for a decision are not all there."""


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reason: str
    gained: int = 0
    lost: int = 0


def matches(rule: Rule, title: str, body: str) -> bool:
    """True if any trigger appears in the issue as a whole word, ignoring case."""
    text = f"{title}\n{body}".lower()
    for trigger in rule.trigger:
        word = trigger.strip().lower()
        if word and re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text):
            return True
    return False


def _key(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def early_rejection(
    rule: Rule, known: Sequence[Rule], cases: Sequence[Case], matching: Sequence[Case]
) -> str | None:
    """A reason to reject the rule before any model call, or None."""
    for other in known:
        if _key(other.advice) == _key(rule.advice) and other.id != rule.id:
            return f"duplicate of rule {other.id}"
    text = " ".join([rule.advice, *rule.trigger]).lower()
    if re.search(r"#\d+|\b(?:issue|pull request|pr)\s*(?:number\s*)?\d+", text):
        return "names an issue number"
    for case in cases:
        for path in case.answer_files:
            for name in (path.lower(), path.split("/")[-1].lower()):
                if re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", text):
                    return "names an answer file"
    if len(matching) < MINIMUM_CASES:
        return f"matches {len(matching)} validate cases, fewer than {MINIMUM_CASES}"
    return None


def decide(before: Mapping[str, float], after: Mapping[str, float], margin: int = MARGIN) -> Decision:
    """Compare recall at 5 on the same cases without and with the new rule."""
    if set(before) != set(after) or not before:
        missing = sorted(set(before) ^ set(after))
        raise GateError(f"Both runs need a score for the same cases. Missing: {missing[:5]}")
    gained = sum(after[key] > before[key] for key in before)
    lost = sum(after[key] < before[key] for key in before)
    accepted = gained - lost >= margin
    reason = f"gained {gained}, lost {lost}, margin {margin}"
    return Decision(accepted, reason, gained, lost)
