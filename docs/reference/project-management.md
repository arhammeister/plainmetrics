# Reference: project management

Two modules, added in 0.5.0:

- `plainmetrics.projects`: `cpm`, `pert`, `crash`, `gantt` (the schedule).
- `plainmetrics.project_control`: `schedule_risk`, `earned_value`, `resource_plan`,
  `critical_chain`, `risk_register`, `compare_projects`, `npv`, `irr`, `cost_estimate`.

Every function except `gantt`, `npv` and `irr` returns a **CalcResult**. Print it for the plain
reading, or use:

| Part | What it holds |
| --- | --- |
| `result.values` | the key numbers by name, for code (`result.values["duration"]`) |
| `result.tables` | every table by name; `result.table_named("schedule")` gets one |
| `result.figures` | the numbers shown on the "Key figures" line |
| `result.explain(language="id")` | the reading in Bahasa Indonesia (`"en"` or `"both"` also work) |
| `result.summary()` | one line: mark and answer |
| `result.to_markdown()`, `result.to_dict()` | for reports and for code |
| `result.plot()` | the chart, where the tool has one (needs matplotlib) |

The mark at the start is `[=]` for a plain answer, `[!!]` for a warning (for example a deadline
that will probably be missed) and `[ok]` for good news.

## The activity table

`cpm`, `pert`, `crash`, `schedule_risk`, `resource_plan` and `critical_chain` read one table: a pandas
DataFrame, a list of dictionaries or a dictionary of columns. One row per activity.

| Column (found by itself) | Other names understood | Used by |
| --- | --- | --- |
| `activity` | task, name, id, code, aktivitas, kegiatan, tugas, kode | all |
| `predecessors` | predecessor, depends_on, after, pendahulu, setelah | all (leave empty for none) |
| `duration` | time, days, weeks, durasi, waktu, lama, normal_time | cpm, crash, resource_plan, critical_chain |
| `optimistic`, `most_likely`, `pessimistic` | a / m / b, optimis / paling_mungkin / pesimis | pert, schedule_risk |
| `crash_duration`, `cost`, `crash_cost` | crash_time, normal_cost, biaya, biaya_crash | crash |
| `cost_low`, `cost_likely`, `cost_high` | biaya_rendah, biaya_mungkin, biaya_tinggi | schedule_risk (optional) |

Predecessors are written like `"A, B"` (commas, semicolons or `/`), or as a list. An empty cell,
`-` or `start` means none. Links are finish-to-start. A table may hold up to 5,000 activities.
Give your own column names with `activity=`, `predecessors=`, `duration=` and so on.

## cpm

```text
cpm(activities, *, activity=None, predecessors=None, duration=None, unit="days") -> CalcResult
```

Critical path method: forward and backward passes. **Returns** `values["duration"]` (project length),
`values["critical_paths"]` (up to 20 paths, each a list of names), `values["unit"]`; table `schedule`
with `early_start`, `early_finish`, `late_start`, `late_finish`, `total_float`, `free_float` and
`critical` for every activity. `plot()` draws a Gantt chart. **Matches** the Milwaukee Paper example in
Heizer, Render & Munson (15 weeks, critical path A-C-E-G-H) and a hand pass in R.

## pert

```text
pert(activities, deadline=None, *, activity=None, predecessors=None, optimistic=None,
     most_likely=None, pessimistic=None, unit="days") -> CalcResult
```

Expected time (a + 4m + b) / 6 and variance ((b - a) / 6)² for each activity; the project variance is the
sum over the critical path (the path with the largest variance when there are several). **Returns**
`expected_duration`, `variance`, `sd`, `critical_paths`, `path_used`; with a deadline also `z` and
`probability` (normal distribution, R `pnorm`), and the table `finish_times` (the finish for 50%, 80%,
90% and 95% confidence). Warning when the chance is below 50%. **Matches** Heizer, Render & Munson
(variance 3.11, P(16 weeks) = 71.5%).

## crash

```text
crash(activities, target=None, *, indirect_cost=None, activity=None, predecessors=None,
      duration=None, crash_duration=None, cost=None, crash_cost=None, unit="days") -> CalcResult
```

The cheapest cuts to reach `target`, solved exactly as a linear programme (scipy HiGHS), with a
straight-line cost per period between normal and crash. **Returns** `normal_length`, `fastest_length`,
`normal_cost`; with a target `target`, `extra_cost`, `total_direct_cost`, `cuts` (per activity) and
the table `plan`; always the table `tradeoff` (lowest extra cost for every whole-period length). With
`indirect_cost` (overhead per period) also `best_length` and `best_total_cost`, and the best length is
used when no target is given. **Matches** Heizer, Render & Munson (13 weeks for 2,250), R `lpSolve`, and a
brute-force search over every set of whole-period cuts.

## gantt

```text
gantt(schedule, ax=None, *, title=None) -> matplotlib Axes
```

Bars from the early start (critical in red, float in grey) for a `cpm` or `pert` result or an activity
table; bars from the new starts (moved activities in orange) for a `resource_plan` result.

## schedule_risk

```text
schedule_risk(activities, deadline=None, *, n=10000, distribution="pert", seed=20270101, budget=None,
              activity=None, predecessors=None, unit="days", optimistic=None, most_likely=None,
              pessimistic=None) -> CalcResult
```

Monte Carlo simulation: each run draws every activity time from a beta-PERT (mean (a + 4m + b) / 6) or
`"triangular"` distribution and works out the project length on every path. `n` is 100 to 1,000,000 runs
(and at most 10,000,000 random times in all). **Returns** `mean`, `sd`, `p10`, `p50`, `p80`, `p90`,
`p95`, `planned` (the length with most likely times), `draws`, `n`; with a deadline `probability`;
with cost columns `cost_mean`, `cost_p50`, `cost_p80`, `cost_p90`, `cost_draws` and, with `budget`,
`budget_probability`. Tables `finish_times`, `activities` (the **criticality index**: share of runs in
which each activity was critical) and `costs`. Warning when the chance of the deadline is below 80%.
`plot()` draws the histogram. **Matches** the closed-form beta-PERT means and variances within
simulation error.

## earned_value

```text
earned_value(pv, ev=None, ac=None, *, bac=None, unit="months") -> CalcResult
```

`pv`, `ev`, `ac` are numbers (with `bac`) or lists of cumulative amounts per period (the plan to the end,
the actual amounts so far), or one DataFrame with PV, EV and AC columns (`pv` / `planned_value` / `bcws`,
`ev` / `earned_value` / `bcwp`, `ac` / `actual_cost` / `acwp`). **Returns** `sv`, `cv`, `spi`, `cpi`,
`eac` (BAC / CPI), `eac_atypical` (AC + BAC − EV), `eac_cpi_spi` (AC + (BAC − EV) / (CPI × SPI)), `etc`,
`vac`, `tcpi`, `tcpi_eac`; with a plan per period also Lipke's earned schedule `es`, `sv_t`, `spi_t`,
`ieac_t` (forecast duration), `planned_duration`, `actual_time`, and the table `periods`. `plot()` draws
the S-curve. **Matches** the PMBOK Guide and PMI Practice Standard for EVM formulas and Lipke (2003).

## resource_plan

```text
resource_plan(activities, resource="resource", limit=None, *, activity=None, predecessors=None,
              duration=None, unit="days") -> CalcResult
```

Whole-period durations and a column with the amount of the resource each activity uses per period.
With `limit`: serial schedule generation (least late start first, then least float), which may make
the project longer. Without: Burgess smoothing inside the float (lowest sum of squared loads; the end
date stays). **Returns** `peak_before`, `peak_after`, `length`, `original_length`, `limit`, `starts`;
tables `schedule` and `loading`. Warning when the limit makes the project longer. `plot()` draws the
loading before and after. **Matches** hand-worked examples (Meredith & Mantel, ch. 9 methods).

## critical_chain

```text
critical_chain(activities, *, cut=0.5, buffer="half", activity=None, predecessors=None, duration=None,
               unit="days") -> CalcResult
```

Removes the share `cut` of each estimate as hidden safety and pools it: a project buffer at the end
and a feeding buffer where a non-critical chain joins the critical chain. `buffer="half"` uses half
of the removed safety (Goldratt's cut and paste); `"ssq"` the square root of the sum of squares
(Leach). **Returns** `chain`, `chain_length`, `project_buffer`, `finish`, `usual_length`; tables
`activities` and `buffers`. The chain comes from precedence alone (resource clashes are for 0.6.0).

## risk_register

```text
risk_register(risks, *, risk=None, probability="probability", impact="impact", cost=None, scale=5,
              cuts=(4, 12)) -> CalcResult
```

Probability as a whole level from 1 to `scale` or a share from 0 to 1; impact as a whole level.
Score = probability level × impact level; up to `cuts[0]` is low, up to `cuts[1]` medium, above is
high. With `cost`, EMV = probability × cost (a level counts as the middle of its band, for example
level 4 of 5 = 0.7). **Returns** `high`, `medium`, `low`, `top`, `scale`, `cuts` and `emv_total`;
tables `register` (highest score first) and `matrix` (risks per cell). Warning when any risk is high.
`plot()` draws the heat map.

## npv, irr, compare_projects

```text
npv(rate, cash_flows) -> float
irr(cash_flows) -> float
compare_projects(cash_flows, rate=0.1, *, scores=None, weights=None) -> CalcResult
```

Cash flows start with year 0 (the investment, negative). `npv` matches `numpy_financial.npv` and R;
`irr` matches `numpy_financial.irr` and R `uniroot` (NaN when the flows never change sign; with several
rates, the one closest to 0). `compare_projects` takes a DataFrame (one column per project; empty cells
at the bottom are fine) or a dict of lists and gives the table `projects` (NPV, IRR, payback and
discounted payback interpolated within the year, profitability index, rank by NPV). With `scores` (one
row per project, one column per criterion) and `weights` (a dict, a list, a pandas Series or a `pm.ahp`
result) it adds the table `scoring`. Warning when no project has a positive NPV.

## cost_estimate

```text
cost_estimate(data, cost, size, new_size, *, level=0.8) -> CalcResult
```

Fits log(cost) = log(a) + b log(size) on past projects (at least 4) and predicts `new_size` with a
prediction interval. **Returns** `estimate` (median), `mean_estimate` (Duan's smearing), `low`, `high`,
`a`, `b`, `r_squared`, `level`, `outside_range`; table `model`. Warning when `new_size` is outside the
past sizes. **Matches** R `lm(log(cost) ~ log(size))` and `predict(..., interval = "prediction")`.

## Limits and errors

Every input is checked: text where numbers belong, missing or negative values, loops in the
predecessors, unknown predecessor names, optimistic > most likely > pessimistic and similar mistakes
raise a `ValueError` (or `TypeError`) that says what to change. R scripts for the reference numbers are
in `tests/reference/project_control.R`.
