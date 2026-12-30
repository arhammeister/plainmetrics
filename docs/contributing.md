# Contributing to plainmetrics

Thank you for helping. You do not need to be an econometrics expert: clearer
wording, examples and bug reports are as useful as new tests.

## Ways to help

- **Report a bug or a confusing explanation.** Open an issue with the code
  you ran and the output you got.
- **Improve wording.** If an explanation would confuse a first-year student,
  it needs fixing. Small wording pull requests are welcome.
- **Add a test.** See "Adding a test" below.
- **Translate.** Explanations live in English in each test module, and
  translations live in `src/plainmetrics/_i18n.py`, keyed by each result's
  `key` and `outcome`. Bahasa Indonesia is started; new languages are welcome.

Issues labelled `good first issue` are a gentle place to start. The list we
started with is in [GOOD_FIRST_ISSUES.md](https://github.com/arhammeister/plainmetrics/blob/main/GOOD_FIRST_ISSUES.md).

## Set up

```bash
git clone https://github.com/arhammeister/plainmetrics
cd plainmetrics
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
ruff check .
```

## Adding a test

1. Put it in the module for its topic under `src/plainmetrics/`, or a new
   module if none fits.
2. Use statsmodels or scipy for the statistics. Our job is the explanation,
   not a new implementation, unless there is a clear reason (see `reset`).
3. Return a `Result` with every text field filled in: `checks`, `verdict`,
   `meaning` and `next_step`.
4. Export it from `src/plainmetrics/__init__.py`.
5. Add tests in `tests/`:
   - one that checks the statistic and p-value match statsmodels (or a
     hand calculation)
   - one on data where the right answer is known (a problem built in, and
     none built in), with a fixed random seed
6. Add a docs page under `docs/tests/` and a line to the table in README.md.

## Test policy

Every new feature or test function comes with automated tests, and a pull
request is not merged until they pass in CI. For a new statistical test we
ask for at least:

- a test that the statistic and p-value match statsmodels, scipy or a hand
  calculation, and
- a test on data with a known answer (a problem built in, and none built
  in), using a fixed random seed.

Bug fixes come with a test that fails before the fix and passes after it.
Code must pass `ruff check .` and `ruff format --check .`.

## Writing rules for explanations

- Plain English. If you must use a term (heteroskedasticity, unit root),
  explain it in the same sentence.
- One idea per sentence. Short sentences.
- Never say a test "proves" anything. A test that does not reject says "no
  clear sign of", not "there is no".
- Always name the p-value and the significance level in the verdict.
- Label rules of thumb as rules of thumb.
- Give a next step the reader can act on, with code where it helps.
- No hype, no exclamation marks, no long dashes.

## Pull requests

- Keep each pull request to one change.
- Run `pytest` before you push. CI runs it on several Python versions.
- Describe what a user would see before and after your change.

By contributing you agree that your work is released under the MIT License.
Please follow our [Code of Conduct](https://github.com/arhammeister/plainmetrics/blob/main/CODE_OF_CONDUCT.md).
