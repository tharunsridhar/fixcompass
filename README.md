# FixCompass

A command line tool that reads a GitHub issue and names up to 5 files most likely to need changes. It learns rules from its misses and keeps a rule only if it passes a test.

## Status
- In development
- Every command is built and tested with a fake model and saved replies
- No real model has been run yet, so there are no agent results
- The keyword baseline has been measured, see [Results](#results)

## How it works
- Collects merged pull requests that close one issue
- Filters them into clean test cases, and counts why the others are dropped
- Gives the agent the code as it was before the fix, through read-only tools
- Scores the files it names against the files the fix changed
- Proposes a rule from a miss, and keeps it only if it helps on other cases

## Requirements
- Python 3.13 or 3.14
- Git
- A GitHub token: fine-grained, public repositories, read-only, with an expiry date
- A model: a key for Groq, Claude, OpenAI, Gemini, OpenRouter or xAI, or a local server (Ollama, LM Studio, llama.cpp, vLLM)
- Tested with a real model or local server: none yet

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
- A run stopped by a limit or Ctrl+C continues with the same `--run-id`
- `--rules all` applies every proposed rule. `rollback --to 1` restores an older rule set
- `python -m cli usage` shows what you have used today

## Results
Keyword ranking (BM25), which uses no model. Repository `amd/gaia`, measured on 2026-11-29.

| Cases | Merged | Recall at 5 | All files found |
|---|---|---|---|
| Oldest 30 | 1 May to 4 June 2026 | 0.10 | 0.07 |
| 75 validate | 6 October to 1 November 2026 | 0.15 | 0.12 |

- Recall at 5 is the share of changed files found among the 5 named
- From 1 May to 15 November 2026, 395 pull requests passed the filters
- There are no agent or rule results yet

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
