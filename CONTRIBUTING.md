# Contributing

Contributions that make PGHD workflows easier to reproduce, inspect and test are welcome.
For a new research definition, dataset adapter or change in analytical assumptions, describe
the intended behaviour and supporting evidence in an issue before implementing a large change.

## Set up and test

Use Python 3.11 or later. CI runs on Python 3.11 and 3.14.

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev,experiment]"
env -u PYTHONPATH .venv/bin/python -m pytest -m "not real_data"
```

The `experiment` extra enables the random-forest tests as well as the other modelling tests.
The command above runs the synthetic suite, including the fictional wearable demonstration;
it requires no research dataset downloads or credentials. On Windows, use the corresponding
commands under `.venv\Scripts` and clear `PYTHONPATH` if it is set.

CI also builds and installs the package with `python -m pip install ".[dev,experiment]"`,
checks dependencies with `python -m pip check`, and checks the `pghd-ready --help` entry point.
The workflow runs for pull requests and branch pushes, including pushes to `main`, so forks
can check changes before opening a pull request.

Tests marked `real_data` are optional local checks. They require a separately obtained
CGMacros dataset under `data/raw/cgmacros` and must respect its licence. Run them locally with
`env -u PYTHONPATH .venv/bin/python -m pytest -m real_data`; they are excluded from CI.

## Prepare a pull request

- Keep the change focused and open a branch from the current `main`.
- Explain the problem, the resulting behaviour, and how you verified it. Include relevant
  test commands and results; add a synthetic regression case for a bug fix.
- Update the relevant configuration examples or methods documentation when behaviour changes.
- Keep shared core code independent of particular datasets and conditions. Record assumptions,
  transformations and exclusions explicitly rather than silently correcting source values.

## Data in contributions

Use fictional data for examples and tests. Never commit raw research datasets, participant-level
outputs, identifiers, personal health data or credentials. Do not paste them into issues, pull
requests, logs or screenshots. Keep downloaded and processed research data local in the ignored
data directories. Aggregate results should include enough method and provenance information to
interpret them without exposing individual records.
