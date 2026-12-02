# FixCompass

A command line tool that reads a GitHub issue and names up to 5 files most likely to need changes. It learns rules from its misses and keeps a rule only if it passes a test.

## Status
- In development
- Every command is built and tested with a fake model and saved replies
- Only a few runs with a real model so far, so there is no agent score yet
- The keyword baseline has been measured, see [Results](#results)
- The agent has not been shown to beat the keyword baseline

## Demo
[Watch the demo video](https://github.com/tharunsridhar/fixcompass/releases/download/v0.1.0/fixcompass-open-issue.mp4) (MP4, under 2 minutes, from the `v0.1.0` release).

- A live run on 2026-11-30 on [django-guardian issue 1072](https://github.com/django-guardian/django-guardian/issues/1072), open and unfixed at the time
- `qwen/qwen3.8-27b` on Groq. Parts of the video are sped up, including the waits for the free plan's limits
- The video starts the run with a small helper script, not part of this repository, that reads the issue without a GitHub token. The usual command is [`locate`](#name-files-for-an-open-issue)
- The 5 files are suggestions with no fix to score against. A manual check of the code found 2 likely right, 1 useful for reference only and 2 likely wrong

![Five files suggested for the open django-guardian issue 1072](docs/images/open-issue.png)

<details>
<summary>Step by step log of this run</summary>

![Tool calls, token counts and waits during the run](docs/images/agent-progress.png)

</details>

## Example run
`openai/gpt-oss-120b` on Groq, 2026-11-29, [django-guardian pull request 1030](https://github.com/django-guardian/django-guardian/pull/1030). The agent saw the issue and the code before the fix.

![Five files named for django-guardian issue 1028, both changed files found](docs/images/example-run.png)

- This is one case, picked for the demo. It is not a measure of accuracy
- It succeeded after two problems found in earlier runs were fixed

## How it works
- Collects merged pull requests that close one issue
- Filters them into clean test cases, and counts why the others are dropped
- Gives the agent the code as it was before the fix, through read-only tools
- Scores the files it names against the files the fix changed
- Never counts test files, documents, lock files or built files as answers, and tells the agent not to name them
- Proposes a rule from a miss, and keeps it only if it helps on other cases

## Requirements
- Python 3.13 or 3.14
- Git
- A GitHub token: fine-grained, public repositories, read-only, with an expiry date
- A model: a key for Groq, Claude, OpenAI, Gemini, OpenRouter or xAI, or a local server (Ollama, LM Studio, llama.cpp, vLLM)
- Tried with Groq (`openai/gpt-oss-120b` and `qwen/qwen3.8-27b`). No other provider or local server yet

## Install
Commands are for Windows PowerShell. On Linux, activate with `source .venv/bin/activate` and set `export PYTHONPATH=backend`.

```powershell
git clone https://github.com/tharunsridhar/fixcompass
cd fixcompass
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "backend"
```

- Set `PYTHONPATH` again in every new terminal
- Run all commands from the project folder
- On Windows, clone into a folder with a short path, or `pip install` can fail on a long file name

## Run with Docker
Needs only Docker. Keys are passed in when it runs and are never built into the image.

```powershell
docker build -t fixcompass .
docker run --rm fixcompass --help
Copy-Item .env.example .env
docker run --rm --env-file .env fixcompass doctor
```

- Add your keys to `.env` before the last command
- Or skip the build and use the published image: `docker pull ghcr.io/tharunsridhar/fixcompass:v0.1.0`
- Pushing a version tag creates a GitHub release and publishes the image to GitHub's container registry

## Commands

![List of FixCompass commands](docs/images/commands.png)

## Set up

```powershell
Copy-Item .env.example .env
python -m cli setup
```

- `setup` asks where your model runs, then saves the provider, key and model in `.env`
- Add your token to `.env` after `GITHUB_TOKEN=`
- Never commit `.env`

```powershell
python -m cli doctor
```

`doctor` checks Git, the token, the provider, the model and tool calling, and says how to fix what fails.

## Try it on one pull request

```powershell
python -m cli check-pr amd/gaia 8541
```

- Shows the filter verdict and base commit, runs the agent, and scores the answer
- The first run clones the repository, which can be large
- `--no-run` shows only the verdict and needs no model

## Name files for an open issue

```powershell
python -m cli locate --repo owner/name --issue 12
```

Replace `owner/name` and `12`. It uses the newest code, so there is no score.

## Change the model
- For one command: add `--provider` and `--model`
- For every command: set `LLM_PROVIDER` and `LLM_MODEL` in `.env`, or run `setup` again
- `python -m cli providers` shows which providers have a key
- `python -m cli models` lists the models your provider offers
- Local servers use their usual address. Set `LLM_BASE_URL` to change it
- For a model without tool calling, set `LLM_TOOL_MODE=json`. Don't compare scores across modes

## Run a study

```powershell
python -m cli fetch --repo amd/gaia --from 2026-05-01 --to 2026-05-31
python -m cli filter
python -m cli split
python -m cli eval --method bm25 --split validate --run-id keywords
python -m cli eval --method agent --split validate --run-id plain
python -m cli compare keywords plain
python -m cli learn --limit 10
python -m cli eval --method agent --split validate --rules 1 --run-id ruled
```

- Fetch month by month, using ranges that have ended (UTC). One search returns at most 1,000 pull requests
- `split` takes the oldest 300 cases: 150 to learn, 75 to validate, 75 to test
- Agent runs show the expected usage and ask before starting. `--yes` skips the question
- When an agent `eval` finishes, it also runs keyword search (BM25) on the same scored cases and shows the [score against it](#score-against-bm25)
- A run stopped by a limit or Ctrl+C continues with the same `--run-id`
- With `--wait`, `eval` and `learn` pause at a usage limit and continue by themselves. Your computer must stay on
- `--rules all` applies every proposed rule. `rollback --to 1` restores an older rule set
- `python -m cli usage` shows what you have used today

![Counts from the filter and split commands on amd/gaia](docs/images/filter-split.png)

![Requests and tokens used in one day, by model](docs/images/usage.png)

## Results
Keyword ranking (BM25), which uses no model. Repository `amd/gaia`, measured on 2026-12-01.

| Cases | Merged | Recall at 5 | All files found |
|---|---|---|---|
| Oldest 30 | 1 May to 4 June 2026 | 0.37 | 0.27 |
| 75 validate | 6 October to 1 November 2026 | 0.31 | 0.23 |

- Recall at 5 is the share of changed files found among the 5 named
- BM25 ranks only files that can count as answers, so no tests, documents, lock files or built files
- Figures published before this change (0.10 and 0.15) let BM25 name those files, so they were too low
- From 1 May to 15 November 2026, 395 pull requests passed the filters
- There is no agent score over many cases, and no rule results yet
- Three `amd/gaia` runs with `qwen/qwen3.8-27b` on an earlier version of the agent ended at the step limit with no answer

### Agent and keyword search on the same 5 cases
The 5 oldest `amd/gaia` cases. The agent is `openai/gpt-oss-120b` on Groq, run once before and once after it was told not to name test files, documents, lock files or built files.

| Method | Measured | Recall at 5 | Changed files found | Against BM25: better, worse, same |
|---|---|---|---|---|
| Agent, earlier instructions | 2026-11-30 | 0.09 | 2 of 17 | 0, 2, 3 |
| Agent, current instructions | 2026-12-01 | 0.27 | 5 of 17 | 2, 1, 2 |
| Keyword search (BM25) | 2026-12-01 | 0.26 | 4 of 17 | |

- With the current instructions the agent is level with BM25: 0.27 against 0.26
- The agent used 159,936 tokens on these cases. BM25 used none
- With the current instructions the agent submitted an answer on 5 of 5 cases and found at least one changed file on 3
- Files that never count fell from 5 of 25 agent picks to 3. All 3 were on one case, so the instruction is not always followed
- One run of each cannot show how much of the gain comes from the new instructions and how much is chance
- Five cases are far too few to say which method is better

### Score against BM25
An agent `eval` prints this after its summary. For the run with the current instructions:

```text
Against keyword search (BM25) on the same cases: 5
recall@5   agent: 0.27   bm25: 0.26   difference: +0.02
cases      better: 2   worse: 1   same: 2
```

- Difference is the agent's recall at 5 minus BM25's, worked out before rounding. Above zero means the agent found more of the changed files
- Better, worse and same count cases by their own recall at 5
- Only cases the run was scored on are compared, so a case that ended in a provider error is left out of both
- No model is called for BM25. The score is also saved in the run's `summary.json` as `against_bm25`
- To add it to an older run, repeat its `eval` command with the same `--run-id`. Saved cases are not run again
- That works only while the agent's instructions are the same as when the run was saved
- A keyword run saved before BM25 skipped files that never count cannot be continued. Use a new `--run-id`

## Safety
- The tools read one old commit only and never run code from a repository
- Issue and file text are treated as data
- Keys are not printed or saved in runs, caches or logs

## Limits
- Only pull requests that close exactly one issue become cases
- Only modified files count as answers. Added, renamed and deleted files are skipped
- Free model plans may allow only a few agent runs a day

## Development

```powershell
pip install -r requirements-dev.txt
pytest
ruff check backend
mypy backend
```

- Normal tests use no network, key or money
- `pytest -m live` uses real GitHub and models, with keys loaded into the terminal
