# FixCompass

A command line tool that will read a GitHub issue and name the files most likely to need changes.

## Status
- In development
- Settings are read from the terminal or a `.env` file
- Shared data shapes can be saved as JSON and read back
- No command works yet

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
