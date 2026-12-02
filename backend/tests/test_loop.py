import json

import pytest
from agent import loop, prompts, session, tools
from agent.llm import LLM, FatalError, RequestTooLarge
from agent.providers import registry
from agent.providers.base import REFUSED, ProviderError, Reply, ToolCall
from agent.providers.fake import FakeProvider, calls, says
from eval import bm25, runs
from importer import filters
from schema import Rule

GOOD = {"files": [{"path": "src/store.py", "reason": "Saves the history"}]}


def submit(files=GOOD, **values):
    return calls(("submit", files), **values)


def look(**values):
    return calls(("search_code", {"query": "history"}), **values)


def run(tiny_repo, tmp_path, replies, **options):
    provider = FakeProvider(replies, can_trim_history=options.pop("trim", True))
    llm = LLM(provider, {"provider": "fake"}, tmp_path / "cache", sleep=lambda seconds: None)
    issue = options.pop("issue", "History lost")
    return loop.run(llm, str(tiny_repo.path), tiny_repo.old, issue, **options), provider


def test_lp_01_a_normal_submit(tiny_repo, tmp_path):
    first = look(input_tokens=10, output_tokens=2, model="m")
    outcome, provider = run(tiny_repo, tmp_path, [first, submit(input_tokens=20, model="m")])
    assert outcome.status == "submitted"
    assert outcome.files == [{"rank": 1, "path": "src/store.py", "reason": "Saves the history"}]
    assert [(step["n"], step["tool"], step["ok"]) for step in outcome.steps] == [
        (1, "search_code", True),
        (2, "submit", True),
    ]
    assert outcome.usage == {"requests": 2, "input_tokens": 30, "output_tokens": 2, "cached_replies": 0}
    assert outcome.answered_by == ["m"]
    last = provider.requests[1]["history"][-1]
    assert last["role"] == "tool" and last["content"].endswith("[11 steps left]")


@pytest.mark.parametrize(
    "files",
    [
        [{"path": "src/added_later.py", "reason": "r"}],
        [],
        [{"path": f"f{number}", "reason": "r"} for number in range(6)],
        [{"path": "src", "reason": "a folder"}],
        [{"path": "../x", "reason": "r"}],
        [{"path": "src/store.py"}],
        [{"path": "src/store.py", "reason": "r"}, {"path": "./src/store.py", "reason": "r"}],
        ["src/store.py"],
        "src/store.py",
    ],
)
def test_lp_02_one_correction_then_invalid_submit(tiny_repo, tmp_path, files):
    bad = submit({"files": files})
    outcome, _ = run(tiny_repo, tmp_path, [bad, submit()])
    assert outcome.status == "submitted"
    outcome, provider = run(tiny_repo, tmp_path / "b", [bad, submit({"files": files}, prefix="again")])
    assert outcome.status == "invalid_submit" and outcome.files == []
    assert "submit once more" in provider.requests[1]["history"][-1]["content"]


def test_lp_03_never_submitting_hits_the_step_limit(tiny_repo, tmp_path):
    replies = [look(prefix=str(number)) for number in range(12)]
    outcome, provider = run(tiny_repo, tmp_path, replies)
    assert outcome.status == "step_limit" and len(provider.requests) == 12
    assert "call submit now" in provider.requests[11]["history"][-1]["content"]


def test_lp_04_a_reply_without_a_tool_call_gets_a_reminder(tiny_repo, tmp_path):
    outcome, provider = run(tiny_repo, tmp_path, [says("It is probably store.py"), submit()])
    assert outcome.status == "submitted"
    assert provider.requests[1]["history"][-1] == {
        "role": "user",
        "content": f"{prompts.REMINDER} [11 steps left]",
    }


@pytest.mark.parametrize(
    "reply, message",
    [
        (calls(("delete_all", {})), "There is no tool"),
        (calls(("read_file", {"path": "nope"})), "There is no file"),
        (calls(("read_file", {"path": "/etc/passwd"})), "Refused path"),
    ],
)
def test_lp_05_and_06_a_failing_tool_does_not_stop_the_run(tiny_repo, tmp_path, reply, message):
    outcome, provider = run(tiny_repo, tmp_path, [reply, submit()])
    assert outcome.status == "submitted" and outcome.steps[0]["ok"] is False
    assert message in provider.requests[1]["history"][-1]["content"]


def test_unreadable_arguments_are_reported_to_the_model(tiny_repo, tmp_path):
    broken = Reply("", [ToolCall("x", "submit", {}, "not valid JSON")], {"role": "assistant"})
    outcome, provider = run(tiny_repo, tmp_path, [broken, submit()])
    assert outcome.status == "submitted"
    assert "not valid JSON" in provider.requests[1]["history"][-1]["content"]


def test_every_call_gets_a_result(tiny_repo, tmp_path):
    two = calls(("list_dir", {"path": ""}), ("file_history", {"path": "src/store.py"}))
    outcome, provider = run(tiny_repo, tmp_path, [two, submit()])
    history = provider.requests[1]["history"]
    assert [message.get("tool_call_id") for message in history[-2:]] == ["call-1", "call-2"]


def test_a_refusal_ends_the_run(tiny_repo, tmp_path):
    outcome, _ = run(tiny_repo, tmp_path, [says("", stop=REFUSED)])
    assert outcome.status == "refused" and outcome.files == []


def test_a_provider_that_keeps_failing_gives_provider_error(tiny_repo, tmp_path):
    outcome, _ = run(tiny_repo, tmp_path, [ProviderError("down", 500)] * 4)
    assert outcome.status == "provider_error" and "down" in outcome.error


def big_history(tiny_repo):
    (tiny_repo.path / "big.txt").write_text(("history " * 40 + "\n") * 80, encoding="utf-8")
    from conftest import git

    git(tiny_repo.path, "add", "-A")
    git(tiny_repo.path, "commit", "-q", "-m", "big")
    tiny_repo.old = git(tiny_repo.path, "rev-parse", "HEAD")
    reads = [calls(("read_file", {"path": "big.txt"}), prefix=str(number)) for number in range(8)]
    return [*reads, submit()]


def test_lp_07_trimming_keeps_every_call_id(tiny_repo, tmp_path):
    outcome, provider = run(tiny_repo, tmp_path, big_history(tiny_repo))
    history = provider.requests[-1]["history"]
    results = [message for message in history if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in results] == [f"{n}-1" for n in range(8)]
    assert results[0]["content"].startswith(loop.REMOVED)
    assert not results[-1]["content"].startswith(loop.REMOVED)
    assert len(history) == 1 + 8 * 2
    assert outcome.status == "submitted"


def test_lp_08_history_that_cannot_be_trimmed_is_unchanged(tiny_repo, tmp_path):
    _, provider = run(tiny_repo, tmp_path, big_history(tiny_repo), trim=False)
    results = [m for m in provider.requests[-1]["history"] if m["role"] == "tool"]
    assert not any(message["content"].startswith(loop.REMOVED) for message in results)


def test_lp_10_the_prompt_holds_no_answer(tiny_repo, tmp_path):
    _, provider = run(tiny_repo, tmp_path, [submit()])
    first = provider.requests[0]
    text = first["system"] + json.dumps(first["history"])
    assert "src/store.py" not in text and "SECRET_FIX_MARKER" not in text


def agent(monkeypatch, replies, rules=(), run_id="r1"):
    provider = FakeProvider(replies)
    monkeypatch.setattr(registry, "create", lambda selection: provider)
    selection = registry.Selection(registry.PROVIDERS["fake"], "fake-model", "", "native")
    return session.AgentSession(selection, run_id, rules=rules, rule_set_version=1), provider


def predict(made, tiny_repo, title="History lost", body="after refresh"):
    return made.run(
        mode="eval",
        repo="owner/name",
        repo_dir=tiny_repo.path,
        issue_no=12,
        pr_number=15,
        title=title,
        body=body,
        base_sha=tiny_repo.old,
    )


def rule(number, trigger, repo="owner/name"):
    return Rule(f"r{number}", repo, [trigger], f"advice number {number}", "owner/name#1", "active")


def test_lp_09_only_matching_rules_are_sent(monkeypatch, tiny_repo):
    rules = [rule(1, "refresh"), rule(2, "printer"), rule(3, "refresh", repo="other/repo")]
    made, provider = agent(monkeypatch, [submit()], rules)
    result = predict(made, tiny_repo)
    system = provider.requests[0]["system"]
    assert "advice number 1" in system
    assert "advice number 2" not in system and "advice number 3" not in system
    assert result["rules_applied"] == ["r1"]


@pytest.mark.parametrize("text", [prompts.system_prompt(12), prompts.final_system()])
def test_the_model_is_told_to_leave_out_files_that_never_count(text):
    assert prompts.LEAVE_OUT in text


def test_lp_11_a_long_issue_is_cut(monkeypatch, tiny_repo):
    made, provider = agent(monkeypatch, [submit()])
    result = predict(made, tiny_repo, body="x" * 9_000)
    sent = provider.requests[0]["history"][0]["content"]
    assert result["issue_truncated"] and "[issue text cut here]" in sent
    assert sent.startswith(prompts.issue_text("History lost", "x" * 9_000)[0])


def test_the_agent_starts_with_the_keyword_ranking(monkeypatch, tiny_repo):
    made, provider = agent(monkeypatch, [submit()])
    predict(made, tiny_repo)
    text = prompts.issue_text("History lost", "after refresh")[0]
    ranked = bm25.rank_files(
        tiny_repo.path, tiny_repo.old, text, k=prompts.CANDIDATES, keep=filters.is_answer
    )
    assert ranked and all(filters.is_answer(path) for path in ranked)
    assert provider.requests[0]["history"][0]["content"] == prompts.with_candidates(text, ranked)


def test_the_files_given_at_the_start_are_still_there_for_the_last_steps(tiny_repo, tmp_path):
    replies = [says("thinking")] * 10 + [submit()]
    outcome, provider = run(tiny_repo, tmp_path, replies, candidates=["src/store.py"])
    assert outcome.status == "submitted"
    asked = provider.requests[10]["history"][0]["content"]
    assert "best first:\nsrc/store.py" in asked
    assert "Files you saw, those you read first:\nsrc/store.py" in asked


def test_without_candidates_the_first_message_is_only_the_issue():
    assert prompts.with_candidates("History lost", []) == "History lost"


def test_out_01_a_saved_result_has_every_field(monkeypatch, tiny_repo):
    made, _ = agent(monkeypatch, [look(), submit()])
    result = predict(made, tiny_repo)
    runs.evaluate(result, ["src/store.py"], None)
    expected = {
        "schema_version",
        "run_id",
        "mode",
        "repo",
        "issue",
        "pr_number",
        "base_sha",
        "provider",
        "model",
        "prompt_version",
        "rule_set_version",
        "status",
        "files",
        "rules_applied",
        "steps",
        "tool_mode",
        "issue_truncated",
        "usage",
        "limits",
        "seconds",
        "evaluation",
        "error",
    }
    assert expected <= set(json.loads(json.dumps(result)))
    assert result["evaluation"]["recall_at_5"] == 1.0
    assert (result["provider"], result["prompt_version"]) == ("fake", prompts.PROMPT_VERSION)


def test_out_02_a_provider_error_is_not_scored(monkeypatch, tiny_repo):
    made, _ = agent(monkeypatch, [ProviderError("down", 503)] * 4)
    made.llm.sleep = lambda seconds: None
    result = predict(made, tiny_repo)
    runs.evaluate(result, ["src/store.py"], None)
    assert result["status"] == "provider_error" and result["evaluation"] is None
    assert runs.scores([result]) == {}
    assert runs.summarize("agent", [result])["errors"] == 1


@pytest.mark.parametrize("status", ["step_limit", "invalid_submit", "refused"])
def test_other_endings_score_zero(status):
    result = runs.new_result(status=status, repo="o/n", pr_number=1)
    runs.evaluate(result, ["a.py"], None)
    assert runs.scores([result]) == {"o/n#1": 0.0}


def test_the_tools_offered_to_the_model():
    assert [tool.name for tool in tools.TOOLS] == [
        "search_code",
        "list_dir",
        "read_file",
        "file_history",
        "submit",
    ]


def sizes(provider):
    return [loop.request_estimate(item["system"], item["history"]) for item in provider.requests]


def test_the_real_token_count_makes_later_requests_smaller(tiny_repo, tmp_path):
    reads = big_history(tiny_repo)
    _, plain = run(tiny_repo, tmp_path / "a", reads)
    for reply in reads:
        reply.input_tokens = loop.TRIM_TOKENS  # the provider counts far more than the estimate
    _, counted = run(tiny_repo, tmp_path / "b", reads)
    assert sizes(counted)[-1] < sizes(plain)[-1]
    assert len(counted.requests[-1]["history"]) == len(plain.requests[-1]["history"])


def test_a_request_that_is_too_large_is_made_smaller(tiny_repo, tmp_path):
    reads = big_history(tiny_repo)
    too_large = ProviderError("Request too large", 413)
    outcome, provider = run(tiny_repo, tmp_path, [*reads[:3], too_large, *reads[3:]])
    assert outcome.status == "submitted"
    assert sizes(provider)[4] < sizes(provider)[3]


def test_a_request_that_never_fits_stops(tiny_repo, tmp_path):
    with pytest.raises(RequestTooLarge):
        run(tiny_repo, tmp_path, [ProviderError("Request too large", 413)] * 3)


def test_history_that_cannot_be_trimmed_does_not_retry(tiny_repo, tmp_path):
    with pytest.raises(RequestTooLarge):
        run(tiny_repo, tmp_path, [ProviderError("Request too large", 413)], trim=False)


@pytest.mark.parametrize("json_mode", [False, True])
def test_new_results_that_are_too_long_are_shortened(json_mode):
    long = "x" * 40_000 + "\n[3 steps left]"
    if json_mode:
        result = {"role": "user", "content": f"{loop.JSON_RESULT_STARTS[0]}\n{long}"}
    else:
        result = {"role": "tool", "tool_call_id": "c1", "content": long}
    history = [{"role": "user", "content": "issue"}, result]
    loop.trim("system", history, 1)
    assert loop.request_estimate("system", history) <= loop.TRIM_TOKENS
    assert loop.SHORTENED.strip() in history[1]["content"]
    assert history[1]["content"].endswith("[3 steps left]")
    assert history[1].get("tool_call_id") == result.get("tool_call_id")
    if json_mode:
        assert history[1]["content"].startswith(loop.JSON_RESULT_STARTS[0])


@pytest.mark.parametrize("length", [10, 400, 430, 500, 900])
def test_shortening_ends_when_nothing_gets_shorter(length):
    history = [
        {"role": "user", "content": "issue"},
        {"role": "tool", "tool_call_id": "c1", "content": "x" * length + "\n[3 steps left]"},
    ]
    loop.trim("system", history, 1, scale=1_000)
    assert len(history[1]["content"]) <= length + len("\n[3 steps left]")


def offered(provider):
    return [[tool.name for tool in request["tools"]] for request in provider.requests]


def test_only_submit_is_offered_on_the_last_step(tiny_repo, tmp_path):
    replies = [look(prefix="1"), look(prefix="2"), submit()]
    outcome, provider = run(tiny_repo, tmp_path, replies, max_steps=3)
    assert outcome.status == "submitted"
    assert len(offered(provider)[0]) == 5
    assert offered(provider)[1:] == [["submit"], ["submit"]]


def test_history_that_cannot_be_edited_keeps_every_tool(tiny_repo, tmp_path):
    replies = [look(prefix="1"), submit()]
    _, provider = run(tiny_repo, tmp_path, replies, max_steps=2, trim=False)
    assert [len(names) for names in offered(provider)] == [5, 5]


REFUSED_CALL = ProviderError("Failed to call a function. code: tool_use_failed", 400)


def test_a_refused_tool_call_uses_a_step_and_continues(tiny_repo, tmp_path):
    outcome, provider = run(tiny_repo, tmp_path, [REFUSED_CALL, submit()])
    assert outcome.status == "submitted" and outcome.error is None
    assert provider.requests[1]["history"][-1] == {
        "role": "user",
        "content": f"{prompts.REMINDER} [11 steps left]",
    }


def test_a_refused_tool_call_on_the_last_step_is_a_step_limit(tiny_repo, tmp_path):
    outcome, _ = run(tiny_repo, tmp_path, [look(), REFUSED_CALL], max_steps=2)
    assert outcome.status == "step_limit" and "tool_use_failed" in outcome.error


def test_another_bad_request_still_stops(tiny_repo, tmp_path):
    with pytest.raises(FatalError):
        run(tiny_repo, tmp_path, [ProviderError("no such model", 400)])


def test_a_removed_result_keeps_a_note_of_what_it_showed(tiny_repo, tmp_path):
    replies = big_history(tiny_repo)
    _, provider = run(tiny_repo, tmp_path, [look(prefix="first"), *replies])
    results = [m for m in provider.requests[-1]["history"] if m["role"] == "tool"]
    assert results[0]["content"].startswith(f"{loop.REMOVED} search found: ")
    assert "src/store.py" in results[0]["content"]
    assert results[1]["content"].startswith(f"{loop.REMOVED} read big.txt, lines 1 to ")
    assert len(results[1]["content"]) <= len(loop.REMOVED) + 1 + loop.NOTE_CHARS


@pytest.mark.parametrize(
    "name, result, ok, note",
    [
        (
            "search_code",
            "a/b.py:3:x = 1\na/b.py:9:y\n[2 more matching lines not shown]\nlikely file: c.py",
            True,
            "search found: a/b.py, c.py",
        ),
        ("search_code", "Nothing found.", True, "search found: nothing"),
        (
            "read_file",
            "a.py, lines 1 to 3 of 3\n1: class Store:\n2:     def save(self):\n3:         pass",
            True,
            "read a.py, lines 1 to 3 of 3; defines Store, save",
        ),
        ("list_dir", "src/\nREADME.md", True, "list_dir showed: src/ README.md"),
        ("read_file", "There is no file 'x'.", False, "read_file failed: There is no file 'x'."),
    ],
)
def test_notes(name, result, ok, note):
    assert loop.note_for(name, result, ok) == note


def test_json_mode_results_keep_their_start_and_note():
    start = loop.JSON_RESULT_STARTS[0]
    history = [
        {"role": "user", "content": "issue"},
        {"role": "user", "content": f"{start}\n{'x' * 40_000}"},
        {"role": "assistant", "content": "next"},
    ]
    loop.trim("system", history, 2, notes={1: "read a.py"})
    assert history[1]["content"] == f"{start}\n{loop.REMOVED} read a.py"


def test_a_refused_call_on_the_next_to_last_step_leaves_a_try(tiny_repo, tmp_path):
    outcome, provider = run(tiny_repo, tmp_path, [REFUSED_CALL, submit()], max_steps=2)
    assert outcome.status == "submitted"
    assert "call submit now" in provider.requests[1]["history"][-1]["content"]


@pytest.mark.parametrize(
    "left, text",
    [
        (3, "[3 steps left]"),
        (2, "[2 steps left: call submit now]"),
        (1, "[1 step left: call submit now]"),
        (0, "[no steps left]"),
    ],
)
def test_the_steps_left_notes(left, text):
    assert prompts.steps_left(left) == text


@pytest.mark.parametrize(
    "message",
    [
        "Parsing failed. The model generated output that could not be parsed.",
        "code: output_parse_failed",
    ],
)
def test_an_unreadable_reply_from_the_service_uses_a_step(tiny_repo, tmp_path, message):
    outcome, _ = run(tiny_repo, tmp_path, [ProviderError(message, 400), submit()])
    assert outcome.status == "submitted"


def test_near_the_end_the_reminder_asks_for_the_answer(tiny_repo, tmp_path):
    outcome, provider = run(tiny_repo, tmp_path, [look(), says("hmm"), submit()], max_steps=3)
    assert outcome.status == "submitted"
    last = provider.requests[2]["history"][-1]["content"]
    assert last == f"{prompts.LAST_REMINDER} [1 step left: call submit now]"


def test_the_last_steps_start_again_with_a_summary(tiny_repo, tmp_path):
    replies = [look(prefix="1"), calls(("read_file", {"path": "src/store.py"}), prefix="2"), submit()]
    outcome, provider = run(tiny_repo, tmp_path, replies, max_steps=4)
    assert outcome.status == "submitted"
    history = provider.requests[2]["history"]
    assert [message["role"] for message in history] == ["user"]
    text = history[0]["content"]
    assert text.startswith("History lost")
    assert "search found: src/store.py" in text and "read src/store.py, lines 1 to 2 of 2" in text
    assert prompts.LAST_REMINDER in text


def test_a_provider_whose_history_cannot_be_edited_does_not_start_again(tiny_repo, tmp_path):
    _, provider = run(tiny_repo, tmp_path, [look(), submit()], max_steps=3, trim=False)
    assert len(provider.requests[1]["history"]) == 3


def test_the_last_steps_have_their_own_instructions_and_file_list(tiny_repo, tmp_path):
    replies = [
        calls(("list_dir", {"path": "src"}), prefix="1"),
        calls(("read_file", {"path": "src/view.py"}), prefix="2"),
        submit(),
    ]
    _, provider = run(tiny_repo, tmp_path, replies, max_steps=4)
    first, final = provider.requests[0], provider.requests[2]
    assert "search_code" in first["system"] and "search_code" not in final["system"]
    listed = final["history"][0]["content"].split("those you read first:\n")[1].split("\n\n")[0]
    assert listed.split("\n") == ["src/view.py", "src/store.py"]


def test_every_wrong_path_is_named_at_once(tiny_repo, tmp_path):
    bad = {"files": [{"path": "a.py", "reason": "r"}, {"path": "b.py", "reason": "r"}]}
    _, provider = run(tiny_repo, tmp_path, [submit(bad), submit(prefix="again")])
    sent = provider.requests[1]["history"][-1]["content"]
    assert "'a.py', 'b.py'" in sent


@pytest.mark.parametrize(
    "name, arguments, result, files",
    [
        ("search_code", {"query": "x"}, "a/b.py:1:x\nlikely file: c.py", ["a/b.py", "c.py"]),
        ("read_file", {"path": "./a.py"}, "a.py, lines 1 to 1 of 1", ["a.py"]),
        ("list_dir", {"path": "src"}, "src/app/\nsrc/store.py\n[3 more entries not shown]", ["src/store.py"]),
        ("list_dir", {}, "README.md\nsrc/", ["README.md"]),
    ],
)
def test_the_files_a_result_showed(name, arguments, result, files):
    assert loop.files_in(name, arguments, result) == files
