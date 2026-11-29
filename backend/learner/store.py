"""Rules and rule sets on disk. Both files are only ever added to."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from importer.filters import read_jsonl
from schema import Rule

from learner.gate import Decision


class StoreError(ValueError):
    """The saved rules do not hold what was asked for."""


def _append(path: Path, row: dict[str, Any]) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


@dataclass
class RuleStore:
    rules_file: Path
    sets_file: Path

    def decisions(self) -> list[dict[str, Any]]:
        return read_jsonl(self.rules_file)

    def rules(self) -> list[Rule]:
        """Every readable rule ever proposed, rejected ones included."""
        return [Rule.from_dict(row["rule"]) for row in self.decisions()]

    def sets(self) -> dict[int, list[str]]:
        found: dict[int, list[str]] = {0: []}
        for row in read_jsonl(self.sets_file):
            found[row["version"]] = row["rule_ids"]
        return found

    def latest(self) -> int:
        return max(self.sets())

    def next_id(self) -> str:
        return f"r{len(self.decisions()) + 1}"

    def load(self, version: int | str) -> list[Rule]:
        """The rules of one version, or every readable rule for "all"."""
        rules = self.rules()
        if version == "all":
            return rules
        sets = self.sets()
        if not isinstance(version, int) or version not in sets:
            raise StoreError(f"There is no rule set version {version}. The latest is {self.latest()}.")
        by_id = {rule.id: rule for rule in rules}
        return [by_id[rule_id] for rule_id in sets[version]]

    def _new_set(self, rule_ids: Sequence[str], reason: str) -> int:
        version = self.latest() + 1
        _append(self.sets_file, {"version": version, "rule_ids": list(rule_ids), "reason": reason})
        return version

    def save_decision(self, rule: Rule, decision: Decision) -> int:
        """Save the rule and what was decided. An accepted rule makes a new version."""
        rule.status = "active" if decision.accepted else "rejected"
        row = {
            "rule": rule.to_dict(),
            "gained": decision.gained,
            "lost": decision.lost,
            "reason": decision.reason,
        }
        current = self.sets()[self.latest()]
        _append(self.rules_file, row)
        if decision.accepted:
            return self._new_set([*current, rule.id], f"accepted {rule.id}")
        return self.latest()

    def rollback(self, version: int) -> int:
        """Make a new version with the rules of an older one."""
        sets = self.sets()
        if version not in sets:
            raise StoreError(f"There is no rule set version {version}. The latest is {self.latest()}.")
        return self._new_set(sets[version], f"rollback to {version}")
