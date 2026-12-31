# Integration notes: conjoint analysis (plainmetrics 0.4.0)

Branch `wt/conjoint`. New files only; no shared file was edited.

Files:

- `src/plainmetrics/conjoint.py` (public API: `conjoint`, `conjoint_design`, re-exports `choice_conjoint`;
  result classes; rating-based checks; registers the advice family)
- `src/plainmetrics/_conjoint_core.py` (coding, least squares, conditional logit, D-efficiency, Fedorov exchange)
- `src/plainmetrics/_conjoint_cbc.py` (choice-based conjoint)
- `src/plainmetrics/_conjoint_report.py` (shared text, shared checks, market simulator, sources)
- `src/plainmetrics/_conjoint_advice.py` (advice handler, family `"conjoint"`)
- `src/plainmetrics/_conjoint_plots.py` (plots; matplotlib imported lazily)
- `src/plainmetrics/data/tea_conjoint.csv` + `.txt`, `src/plainmetrics/data/train_choice.csv` + `.txt`
- `tests/test_conjoint.py`
- `examples/conjoint_example.py`
- `docs/how-to/conjoint.md`, `docs/reference/conjoint.md`, `docs/explanation/conjoint.md`, `docs/id/conjoint.md`

## 1. Public names

In `src/plainmetrics/__init__.py`:

```python
from .conjoint import (
    ChoiceConjointResult,
    ConjointDesign,
    ConjointResult,
    SimulationResult,
    choice_conjoint,
    conjoint,
    conjoint_design,
)
```

Add to `__all__`: `"conjoint"`, `"choice_conjoint"`, `"conjoint_design"`, `"ConjointResult"`,
`"ChoiceConjointResult"`, `"ConjointDesign"`, `"SimulationResult"`.

Importing `plainmetrics.conjoint` registers the advice family (`register_advice("conjoint", ...)`), adds the
sources to `_advice_core.SOURCES` **and** `_advice_core.CITE`, and adds `ISSUES["conjoint"]` (all with
`setdefault`). See section 5 for why `CITE` and `ISSUES` are needed.

## 2. CHANGELOG ("Unreleased", Added)

- `pm.conjoint()`: rating- or ranking-based conjoint analysis. Part-worths for the whole sample and for each
  person, attribute importance (per person then averaged, and aggregate), best and worst profile, fit
  (R2, Pearson and Kendall), holdout validation, cluster-robust standard errors, and checks for too few
  profiles, careless respondents, differences between people, reversed price utilities, level balance, the
  number-of-levels effect and a dominant attribute. Matches R's conjoint package.
- `fit.simulate()`: market simulator with first-choice, share-of-preference (BTL) and logit rules.
- `pm.choice_conjoint()`: choice-based conjoint (CBC) with McFadden's conditional logit, robust standard
  errors by respondent, willingness to pay with delta-method intervals, a "none of these" option, McFadden
  pseudo R2, hit rate, holdout sets and share simulation with confidence intervals. Matches R's
  `survival::clogit`.
- `pm.conjoint_design()`: full factorial or D-efficient fractional designs, with level balance and
  D-efficiency (finds 100%-efficient orthogonal arrays such as the L9).
- `pm.advise()` now weighs conjoint checks: aggregate versus individual results and segments, removing poorly
  fitting respondents, reversed part-worths, reporting willingness to pay, rating versus choice conjoint.
- Datasets `tea_conjoint` (R conjoint package) and `train_choice` (R mlogit package).

## 3. mkdocs nav

```yaml
  - How-to recipes:
      - Conjoint analysis: how-to/conjoint.md
  - Reference:
      - Conjoint analysis: reference/conjoint.md
  - Explanation:
      - Conjoint analysis: explanation/conjoint.md
  - Bahasa Indonesia:
      - Analisis konjoin: id/conjoint.md
```

## 4. README and getting started

README row for the "What is included" table:

```markdown
| What do customers value? Which product would they pick? | `conjoint(data, ...)`, `choice_conjoint(data, ...)`, `conjoint_design(...)` | rating and choice-based conjoint, part-worths, importance, willingness to pay, market simulator (new in 0.4.0) |
```

README bullet (if a list of 0.4.0 methods is used):

- **Conjoint analysis**: `pm.conjoint()` (ratings or ranks) and `pm.choice_conjoint()` (choices) give
  part-worths, attribute importance, willingness to pay and a market simulator, checked against R.

Getting-started section (English):

````markdown
## Conjoint analysis: what do customers value?

Conjoint analysis shows what people value in a product. People rate (or choose between) whole products made
of attributes such as price or flavour, and plainmetrics splits their answers into part-worths: how much each
level adds to the appeal of a product.

```python
import plainmetrics as pm

tea = pm.datasets.load("tea_conjoint")  # 100 people rated 13 teas from 0 to 10
fit = pm.conjoint(tea, "rating", ["price", "variety", "kind", "aroma"], respondent="respondent")
print(fit)                       # part-worths, importance, fit and checks, in plain words
fit.importance                   # variety 32.2%, kind 27.1%, price 24.8%, aroma 15.9%
fit.simulate({"A": {"price": "low", "variety": "black", "kind": "leafy", "aroma": "yes"},
              "B": {"price": "high", "variety": "green", "kind": "bags", "aroma": "no"}})
print(pm.advise(fit))            # what to do about the checks
```

For choices instead of ratings, use `pm.choice_conjoint()`; with a numeric price it also gives willingness to
pay. `pm.conjoint_design()` builds the profiles for your questionnaire.
````

## 5. Wiring for shared files

No change is required for the feature to work, but two things in the shared helpers deserve a fix by the
integrator (they will hit every new family):

1. `DecisionReport._clear_line()` in `_advice_core.py` does `ISSUES[c]` for every family whose handler
   returned `None`. A family registered with `register_advice` that is not in `ISSUES` raises `KeyError` when
   all its checks are fine. The conjoint module works around it with `ISSUES.setdefault("conjoint", ...)`.
   Suggested fix in `_clear_line`:

   ```python
   names = [ISSUES.get(c, (c, c))[1 if language == "id" else 0] for c in self.clear]
   ```

2. `Decision.explain()` prints `CITE[s]` for each source key, so a module that only adds to `SOURCES` (as the
   brief says) gets a `KeyError` when the advice is printed. The conjoint module also fills `CITE` with
   `setdefault`. Suggested: document `CITE` next to `SOURCES` in the brief / `_methods_core` docstring, or
   fall back with `CITE.get(s, s)`.

Optional: `pm.kmeans` (from the cluster module) is named in the advice text and code for segmentation
(`pm.kmeans(fit.individual_partworths.drop(columns='constant'), k=3)`). If the cluster module ships under
another name or signature, change that one string in `_conjoint_advice.py` (option B of
`conjoint_heterogeneity`) and the two mentions in `conjoint.py` (`_check_heterogeneity` next step) and the docs.

## 6. Datasets

| Name | Content | Source |
|---|---|---|
| `tea_conjoint` | 100 people x 13 tea profiles, ratings 0-10; attributes price, variety, kind, aroma (1,300 rows) | R package conjoint 1.42 (Bak & Bartlomowicz), data `tea` (tprof, tprefm, tlevn); GPL. Survey by M. Baran (2007). |
| `train_choice` | 235 people, 2,929 choice tasks between two train trips (5,858 rows); price (euros), time, change, comfort | R package mlogit 2.0-0, data `Train` (Ben-Akiva et al., 1993; Meijer & Rouwendal, 2006); GPL (>= 2). Price converted from cents of guilders to euros. |

**Licence note for the owner (please decide before release):** plainmetrics is MIT-licensed, while both
datasets come from GPL-licensed R packages (conjoint: GPL; mlogit: GPL >= 2). Plain data tables are often not
protected by copyright, the tea data is a small survey table, and the Train data originally comes from the
Journal of Applied Econometrics data archive, which publishes data for reuse in research. Still, shipping
GPL-sourced files inside an MIT package should be a conscious choice. Each `.txt` file records the source,
the licence and the changes made. If you prefer not to ship them, the tests and examples need a replacement
dataset with the same columns (the reference numbers in the tests would then have to be recomputed in R).

## 7. Reference checks

All R runs: R 4.3.3. "conjoint src" = the R files of CRAN conjoint 1.42 sourced directly (ENGINE.R,
caUtilities.R, caImportance.R, caPartUtilities.R, caTotalUtilities.R, caMaxUtility.R, caBTL.R, caLogit.R),
because the package's other dependencies are not installed; these functions use only base R `lm()`.

| Quantity | Reference | Ours | Reference value | Tolerance |
|---|---|---|---|---|
| Tea: constant + 11 part-worths (effects) | conjoint src `caUtilities(tprefm, tprof, tlevn)` | 3.5533620690, 0.2402298851, ... -0.4107758621 | identical (12 values) | 1e-10 |
| Tea: average importance (%) | conjoint src `caImportance` | 24.7552, 32.2151, 27.1479, 15.8819 (printed 24.76, 32.22, 27.15, 15.88) | 24.76, 32.22, 27.15, 15.88 (R rounds to 2 dp) | 0.005 |
| Tea: individual part-worths, respondents 1-3 (36 values) | conjoint src `caPartUtilities` | e.g. 3.394, -1.517, ... | identical (R rounds to 3 dp) | 5e-4 |
| Tea: total utilities, respondents 1-2 (26 values) | conjoint src `caTotalUtilities` | e.g. 6.866, 2.490, ... | identical (3 dp) | 5e-4 |
| Tea: first-choice shares of tsimp | conjoint src `caMaxUtility` | 11, 28, 26, 35 | 11, 28, 26, 35 | 1e-10 |
| Tea: BTL shares | conjoint src `caBTL` | 18.8488411111, 28.9597988600, 30.1361818763, 22.0551781526 | same | 1e-8 |
| Tea: logit shares (negative-utility respondents excluded) | conjoint src `caLogit` | 13.0433789752, 34.8378441401, 35.7907088294, 16.3280680553 | same | 1e-8 |
| Tea: mean total utility of tsimp | conjoint src `totalsimutility` | 2.1905862069, 3.6914827586, 3.1025862069, 3.5921379310 | same | 1e-9 |
| Tea: pooled R2, adj R2, F | `summary(lm(rating ~ price+variety+kind+aroma))`, contr.sum | 0.0900256674, 0.0850954659, 18.2600381705 | same | 1e-10 / 1e-8 |
| Tea: pooled SEs (8) | same lm | 0.09068414, 0.13245266, ... | same (printed 8 dp) | 5e-8 |
| Tea: profile-level Pearson r, Kendall tau, p-values | `cor`, `cor.test` (exact Kendall) on profile means vs `predict` | 0.834237315659, 0.74358974359, p 0.000391386196, 0.000145264972 | same | 1e-10; p rel 1e-6 |
| Tea: mean individual R2; resp. 1 R2, adj R2, Pearson | per-respondent `lm` | 0.785325784546; 0.818436416712, 0.564247400109, 0.90467475742 | same | 1e-10 |
| Tea: resp. 1 Kendall tau; mean Kendall | `cor(..., round(fitted, 9), method="kendall")` | 0.6636194; 0.7192681 | same | 1e-7 |
| Tea: respondents with adj R2 <= 0 | per-respondent `lm` | 10 | 10 | exact |
| Tea: heterogeneity F, df, RSS | `anova(lm(y ~ id + attrs), lm(y ~ id*(attrs)))` | 2.23373, 693, 500, 8658.774666, 2113.982759 | same | 1e-5 |
| Tea: dummy-coded coefficients and SEs (16) | `lm` with contr.treatment | 4.956137931, -0.383344828, ... | same | 1e-10 |
| Tea: cluster-robust SEs (8), robust p (8), derived SEs (leafy, high) | `sandwich::vcovCL(m, cluster=~respondent)`, `lmtest::coeftest` | 0.14301008, 0.13027517, ...; 0.148866729596, 0.119225872534 | same | 1e-10; p rel 1e-6 |
| Tea: holdout (profiles 11-13) coefficients (8) | `lm` on the other 10 profiles | 3.258399123, 0.348201754, ... | same | 1e-10 |
| Tea: holdout profile-level r, tau | `cor` on holdout profile means | -0.0970224549, -0.3333333333 | same | 1e-10 |
| Tea: holdout mean per-person r, tau, hit rate | per-respondent `lm` + `predict` (rounded 8 dp; 93 people with defined r) | 0.4098319, 0.3295315, 0.6316667 | same | 1e-7 |
| Tea: ranks -> scores | conjoint `caRankToScore` (n + 1 - rank) | part-worths from 14 - rating equal those from rating | identical | 1e-10 |
| Train: conditional logit coefficients (5), SEs (5) | `survival::clogit(chosen ~ time + change + comfort + price + strata(choice_set), method="exact")`, comfort contr.sum | -0.0300091058, -0.3458840736, -1.2888271376, 0.3117273933, -0.3381505350 | same | 1e-8 |
| Train: log-likelihood (null, final) | same clogit `$loglik` | -2030.22809186, -1693.91773450 | same | 1e-6 |
| Train: cluster-robust SEs (5) | `clogit(... + cluster(respondent), method="breslow")` | 0.00307783, 0.07506006, 0.12238328, 0.06319640, 0.03078913 | same | 1e-8 |
| Train: WTP (4) and delta-method SEs (4) | `-b/b_price`, `msm::deltamethod` with the robust vcov | -0.0887448124, -1.0228701059, 4.7332603826, 6.7009412882; SE 0.0098375797, 0.2234664281, 0.5660157626, 0.6766774128 | same | 1e-8 |
| Train: dummy-coded coefficients and SEs (10) | clogit with contr.treatment | ..., 1.6005545308, 2.2659268818, ... | same | 1e-8 |
| Train: coefficients and log-likelihood | statsmodels `ConditionalLogit(...).fit(method="newton")` (second opinion) | as above | same | 1e-9 / 1e-8 |
| Train + 'none' row (every 7th set made to choose 'none'; made-up choices, only to check the numbers): coefficients (6), SEs (6), log-likelihoods | clogit with hand-made effects columns and a `none` dummy | -2.141417408 (none), ... | same | 1e-8 / 1e-6 |
| Logit share SE (delta method) | numerical derivative of the share | | | rel 1e-4 |
| L9 orthogonal array (3^4 in 9 runs) D-efficiency | Taguchi L9 table (published orthogonal array) | 100.0% | 100% by definition of orthogonal + balanced (Kuhfeld et al., 1994) | 1e-9 |
| `conjoint_design` 3^4 in 9 runs | the L9 above | 100.0%, max correlation 0, every level 3 times | 100% | 1e-9 |
| `conjoint_design` 2^3 in 4 runs | half fraction (orthogonal) | 100.0% | 100% | 1e-9 |
| D-efficiency of the tea profiles (tprof, 13 runs) | independent R code: `contr.poly(k) * sqrt(k)` coding, `100 / (N * det(solve(crossprod(X)))^(1/p))` | 95.6352084900 | 95.63520849 | 1e-8 |
| D-efficiency of `conjoint_design({price: 4, brand: 3, size: 2 levels}, 12, seed=1)` | same R code on the 12 profiles | 98.3314621037 | 98.3314621037 | 1e-8 |

## 8. Gaps

- Hierarchical Bayes CBC (individual part-worths from choices) and latent-class CBC: not built (needs MCMC or
  EM machinery and a reference such as R bayesm, which is not installed). The advice names them as option C.
- Choice-set (CBC) design generation: `conjoint_design` builds full-profile designs only.
- WTP intervals by Fieller's method or Krinsky-Robb simulation: only the delta method (checked against
  `msm::deltamethod`).
- Randomized first choice and other simulator rules beyond first choice, BTL and logit.
- Interaction effects between attributes, adaptive conjoint (ACA) and MaxDiff.
- The published Bak & Bartlomowicz (2012) article could not be opened here (behind Scribd); the tea results are
  checked against the conjoint package's own functions instead. The importance values match what the package
  prints (24.76 / 32.22 / 27.15 / 15.88).
- The brief cites "Wittink et al. 1989"; the article's published date is 1990 (Marketing Letters 1(2),
  113-123), so plainmetrics cites 1990.
- mkdocs is not installed in this environment, so the strict docs build was not run; every relative link in the
  four pages was checked by hand and points to an existing file.

## 9. Tests and quality

- `tests/test_conjoint.py`: 50 tests, about 5-25 s depending on machine load (all R reference values are
  hard-coded with the R call in a comment; R is not needed to run them).
- Coverage (lines and branches): conjoint.py 98%, _conjoint_core.py 99%, _conjoint_cbc.py 98%,
  _conjoint_report.py 99%, _conjoint_advice.py 100%, _conjoint_plots.py 97%.
- In the worktree: `ruff check src tests` passes, `ruff format --check src tests` passes,
  `mypy --disallow-untyped-defs --disallow-incomplete-defs` on the six modules passes, the project's `mypy`
  passes (38 files), and the full suite `PYTHONPATH=$PWD/src python -m pytest -q` gives 253 passed.
- Syntax also compiles under Python 3.11 (no 3.10 interpreter here; ruff targets py310). The module imports
  without matplotlib (plots import it lazily); the plot test uses `pytest.importorskip("matplotlib")`.
- `examples/conjoint_example.py` uses `pm.conjoint`, `pm.choice_conjoint` and `pm.conjoint_design`, so it runs
  once the names are exported (section 1). It was run here with the names imported from
  `plainmetrics.conjoint` and finishes without errors.
