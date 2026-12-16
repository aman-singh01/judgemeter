# Contributing to judgemeter

Thanks for looking. Bug reports, a clearer explanation, and new checks are all welcome. I review when I can and do not promise a timeline.

## Set up

```bash
git clone https://github.com/aman-singh01/judgemeter.git
cd judgemeter
pip install -e ".[dev]"
```

## Before you open a pull request

```bash
pytest
ruff check .
ruff format --check .
```

The tests include a check that the browser app (`docs/index.html`) gives the same numbers as the Python library. It needs Node; without Node that test is skipped. If you change a calculation in one place, change it in the other and keep that test passing.

## What a good change looks like

- One topic per pull request, with a test for the behaviour you add or fix.
- Statistics are explained in plain words in the README. If you add a check, say what it measures and what it cannot tell you.
- Add a line to `CHANGELOG.md` under "Unreleased".
- Use made-up or public data in tests and examples. Do not add anyone's private data.

## Reporting a bug

Open an issue with the smallest input that shows it. Please include your Python version and the command you ran.
