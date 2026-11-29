# FixCompass

A command line tool that will read a GitHub issue and name the files most likely to need changes.

## Status
- In development
- Settings are read from the terminal or a `.env` file
- Shared data shapes can be saved as JSON and read back
- `fetch` downloads merged pull requests that close an issue
- `filter` turns them into clean test cases and counts why others were rejected
- `eval --method bm25` scores keyword ranking, the baseline
- `compare` shows what changed between two runs

## Planned
- Name up to 5 files for one issue
- Learn rules from the files it missed
- Keep a rule only if it passes a test

## Run the tests
- Needs Python 3.13 or 3.14 and Git
- Commands are for Windows PowerShell. On Linux, activate with `source .venv/bin/activate`

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pytest
```

## Fetch data
- Needs `GITHUB_TOKEN` in `.env`: a read-only token for public repositories
- Use a date range that has already ended

```powershell
$env:PYTHONPATH = "backend"
python -m cli fetch --repo amd/gaia --from 2026-05-01 --to 2026-05-31
```

## Score the baseline

```powershell
python -m cli filter
python -m cli eval --method bm25 --limit 30
```

On 30 `amd/gaia` cases merged in May 2026, measured on 2026-11-29, keyword ranking scored 0.10 average recall at 5.
