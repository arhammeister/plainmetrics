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

## Our quality standard

Every release meets all of these. A change that would lower any of them is
not merged.

1. **Correct.** Every statistic is checked in the tests against a reference:
   statsmodels, scipy, linearmodels, ArviZ, an R package's published
   algorithm, or a hand calculation written out in the test.
2. **Tested.** Every new function has unit tests, including data with a
   known answer. CI must be green, and test coverage may not fall below
   90% (CI enforces this).
3. **Plain language.** Explanations aim for about a grade 8 reading level.
   A test (`tests/test_readability.py`) checks the average Flesch-Kincaid
   grade. No unexplained jargon, and every result says what to do next.
4. **Documented in four parts** (the Diataxis model): a getting-started
   tutorial, how-to recipes, a reference page per test, and short
   explanations of each technique.
5. **Easy to use.** One-call entry points (`explain`, `diagnose`,
   `normality_tests`, `bayes.diagnose`), sensible defaults, error messages
   that say how to fix the problem, worked examples on real datasets, and
   tidy output in Jupyter.
6. **Stable.** Nothing that worked in an earlier release is removed or
   rewritten from scratch; new versions add. We follow semantic versioning
   and keep the changelog in the Keep a Changelog format.
7. **Checked three times** before a release: the test suite, a read-through
   of the explanations, and a final run of the release checklist below.

## Release standards

Each release carries the records that the software industry checks for:

- **Build provenance (SLSA):** GitHub artifact attestations for the wheel
  and sdist. Verify a download with
  `gh attestation verify <file> --repo arhammeister/plainmetrics`.
- **PyPI attestations (PEP 740):** made by the publish workflow through
  trusted publishing. No API token is stored anywhere.
- **Software bill of materials:** a CycloneDX SBOM and SHA-256 checksums
  attached to every GitHub release.
- **Static checks:** ruff (lint and format) and mypy type checking in CI and
  in the pre-commit hooks.
- **OpenSSF:** the Scorecard runs on every push to main; we aim for a score
  of 7 or more and the OpenSSF Best Practices "passing" badge.
- **Hosted docs:** the docs build with `mkdocs build --strict` in CI;
  `.readthedocs.yaml` holds the Read the Docs settings.

## Git workflow

- Work on a short-lived branch named for its change, for example
  `feat/quantile-checks` or `fix/vif-names`, and open a pull request into
  `main`. Merge only when every CI job is green.
- Write commit messages in the
  [Conventional Commits](https://www.conventionalcommits.org/) style:
  `feat: add Hosmer-Lemeshow test`, `fix: keep alpha out of VIF names`,
  `docs: ...`, `test: ...`, `ci: ...`, `chore: ...`. A change that breaks
  existing code gets `!` after the type and a `BREAKING CHANGE:` footer.
- Install the hooks once with `pip install pre-commit && pre-commit install`.
  They run the same lint, format and type checks as CI before each commit.
- Versions are tagged `vMAJOR.MINOR.PATCH` on `main`. The tag must match
  the version in `pyproject.toml`; the publish workflow refuses a mismatch.

## Release checklist

1. All CI jobs green on `main`, including coverage, type check and docs.
2. `version` in `pyproject.toml` and `__version__` in
   `src/plainmetrics/__init__.py` both set to the new version.
3. `CHANGELOG.md`: move "Unreleased" items under the new version with
   today's date.
4. Read through the new explanations at all three reading levels and in
   Bahasa Indonesia.
5. Create a GitHub release with the tag `vX.Y.Z` on `main` and the
   changelog section as the notes. Publishing the release uploads to PyPI
   and attaches the SBOM, checksums and built files.
6. Check the publish run, then `pip install plainmetrics==X.Y.Z` in a clean
   environment.

## Pull requests

- Keep each pull request to one change.
- Run `pytest` before you push. CI runs it on several Python versions.
- Describe what a user would see before and after your change.

By contributing you agree that your work is released under the MIT License.
Please follow our [Code of Conduct](https://github.com/arhammeister/plainmetrics/blob/main/CODE_OF_CONDUCT.md).
