"""One agent setup (model, rules, run) used for one case or many."""

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import config
from eval import bm25, runs
from importer.filters import is_answer
from learner.gate import matches
from schema import Rule
from usage import Tracker

from agent import loop, prompts
from agent.llm import LLM
from agent.providers import registry


class AgentSession:
    def __init__(
        self,
        selection: registry.Selection,
        run_id: str,
        *,
        run_label: str = "",
        rules: Sequence[Rule] = (),
        rule_set_version: int | str = 0,
        report: Callable[[str], None] = lambda message: None,
        sleep: Callable[[float], None] = time.sleep,
        cache_dir: Path | None = None,
        usage_file: Path | None = None,
    ) -> None:
        self.selection = selection
        self.run_id = run_id
        self.run_label = run_label
        self.rules = list(rules)
        self.rule_set_version = rule_set_version
        self.report = report
        self.tracker = Tracker(
            usage_file or config.USAGE_FILE,
            selection.info.name,
            selection.model,
            config.load(),
            sleep=sleep,
            report=report,
        )
        self.tracker.run_id = run_id
        self.llm = LLM(
            registry.create(selection),
            selection.identity(),
            cache_dir or config.CACHE_DIR,
            run_label=run_label,
            tracker=self.tracker,
            sleep=sleep,
            report=report,
        )

    @property
    def settings(self) -> dict[str, Any]:
        """What must stay the same for a run to be continued."""
        return {
            "method": "agent",
            "provider": self.selection.info.name,
            "model": self.selection.model,
            "prompt_version": prompts.PROMPT_VERSION,
            "rule_set_version": self.rule_set_version,
            "tool_mode": self.selection.tool_mode,
        }

    def run(
        self,
        *,
        mode: str,
        repo: str,
        repo_dir: Path,
        issue_no: int,
        title: str,
        body: str,
        base_sha: str,
        pr_number: int | None = None,
        label: str = "",
    ) -> dict[str, Any]:
        started = time.monotonic()
        text, truncated = prompts.issue_text(title, body)
        applied = [rule for rule in self.rules if rule.repo == repo and matches(rule, title, body)]
        name = label or f"{repo}#{pr_number or issue_no}"
        self.tracker.case = f"{repo}#{pr_number or issue_no}"

        def on_step(number: int, tool: str, outcome: loop.Outcome) -> None:
            tokens = outcome.usage["input_tokens"] + outcome.usage["output_tokens"]
            self.report(self.tracker.step_line(name, f"step {number}/{loop.MAX_STEPS}", tool, tokens))

        # The same ranking as the keyword baseline, taken further down the list.
        candidates = bm25.rank_files(repo_dir, base_sha, text, k=prompts.CANDIDATES, keep=is_answer)
        outcome = loop.run(
            self.llm,
            str(repo_dir),
            base_sha,
            text,
            rules=applied,
            candidates=candidates,
            on_step=on_step,
        )
        return runs.new_result(
            **self.settings,
            run_id=self.run_id,
            run_label=self.run_label,
            mode=mode,
            repo=repo,
            issue={"number": issue_no, "title": title},
            pr_number=pr_number,
            base_sha=base_sha,
            status=outcome.status,
            files=outcome.files,
            rules_applied=[rule.id for rule in applied],
            steps=outcome.steps,
            issue_truncated=truncated,
            usage=outcome.usage,
            answered_by=outcome.answered_by,
            limits=self.tracker.limits(),
            seconds=round(time.monotonic() - started, 1),
            error=outcome.error,
        )
