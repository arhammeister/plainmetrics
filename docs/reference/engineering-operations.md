# Reference: engineering, quality, logistics and operations tools

Every function returns an `OpsReport` (a `MethodReport`): `print(report)`, `report.explain(language="id")`,
`report.to_markdown()`, `report.values` (key numbers by name), `report.value(name)`, `report.tables`
(DataFrames by name), `report.results` (checks, for `pm.advise`), and `report.plot()` where noted.
Numbers are checked against R or textbook examples in `tests/test_engineering_ops.py`
(script `tests/reference/engineering_ops.R`).

## Statistical process control (`plainmetrics.spc`)

| Function | What it does | Key values | Matches |
|---|---|---|---|
| `control_chart(data, chart="auto", value=None, subgroup=None, size=None, sizes=None, **options)` | picks or draws any chart below | as the chart | |
| `xbar_r_chart(data, value, subgroup, size, phase1, center, sigma, rules)` | X-bar and R charts; sigma = R-bar/d2 | center, sigma, lcl, ucl, r_bar, r_ucl, out_of_control | qcc `xbar`, Montgomery 6.2 |
| `xbar_s_chart(...)` | X-bar and S; sigma = S-bar/c4 | center, sigma, ucl, s_bar | qcc, Montgomery 6.3 |
| `imr_chart(data, value, phase1, center, sigma, rules)` | individuals and moving range | center, sigma, mr_bar, mr_ucl | qcc `xbar.one` |
| `p_chart(defectives, sizes, ...)`, `np_chart(defectives, size)`, `c_chart(defects)`, `u_chart(defects, sizes)` | attribute charts | center, lcl, ucl | qcc, Montgomery 7 |
| `cusum_chart(data, target, sigma, k=0.5, h=5)` | tabular CUSUM | c_plus, c_minus, K, H | Montgomery Example 9.1 |
| `ewma_chart(data, target, sigma, lam=0.2, L=3)` | EWMA | ewma | Montgomery Example 9.2 |
| `run_rules(values, center, sigma, rules)` | Western Electric / Nelson rules; returns a DataFrame | | |
| `chart_arl(n=5, L=3, shifts=None)` | OC curve and average run length (plot) | arl0 | Montgomery 6.2.6 |
| `control_constants(n=None)` | d2, d3, c4, A2, A3, D3, D4, B3, B4; returns a DataFrame | | Montgomery App. VI |
| `pareto(counts, names=None, cutoff=0.8)` | vital few causes (plot) | vital_few, vital_share | |

`rules`: `"western_electric"` (default), `"nelson"`, `"limits"`. `phase1=k` sets limits from the first
`k` subgroups and monitors the rest. Charts have `.plot()`.

## Capability (`plainmetrics.process_capability`)

- `capability(data, lsl=None, usl=None, target=None, value=None, subgroup=None, size=None, method="normal", confidence=0.95)`:
  values cp, cpk, pp, ppk, cpm, ci (dict of intervals), ppm_within, ppm_overall, ppm_observed,
  sigma_level, sigma_within, sigma_overall, boxcox_lambda. `method`: "normal", "boxcox", "percentile". Plot.
- `dpmo(defects, units, opportunities=1)`: dpu, dpo, dpmo, yield, sigma_level.
- `sigma_level(dpmo, shift=1.5)`: a number.

## Measurement systems (`plainmetrics.msa`)

- `gage_rr(data, part, operator, measurement, tolerance=None, interaction_alpha=0.25, study_k=6)`: tables anova and
  components; values grr_percent, grr_tolerance_percent, ndc, var_* components. Plot.
- `gage_linearity(data, reference, measurement, process_variation=None)`: slope, intercept, slope_p, average_bias.

## Reliability (`plainmetrics.life_data`)

- `weibull(times, failed=None, method="mle", three_parameter=False, at=None, confidence=0.95)`: beta, eta, gamma, b10,
  b1, mttf, median_life, ci, loglik. Matches `survreg(dist = "weibull")`. Plot (probability plot).
- `exponential_life(times, failed=None, confidence=0.95, at=None)`: failure_rate, mtbf, mtbf_ci, reliability.
- `lognormal_life(times, failed=None, at=None)`: mu, sigma, median_life, mean_life, b10. Matches `survreg(dist = "lognormal")`.
- `b_life(eta, beta, p=0.10, gamma=0)`: a number.
- `system_reliability(structure)`: reliability. Blocks `{"series": [...]}`, `{"parallel": [...]}`, `{"k_of_n": (k, [...])}`.
- `availability(mtbf, mttr, mldt=0)`: availability.
- `crow_amsaa(failure_times, end_time=None)`: beta, lambda, current_mtbf.

## Forecasting (`plainmetrics.forecasting`)

- `forecast(series, method="auto", horizon=1, window=3, weights=None, alpha=None, beta=None, gamma=None, season=None, seasonal="additive", value=None)`:
  methods naive, moving_average, weighted, ses, holt, holt_winters, croston, trend. Values forecast (list),
  method, smoothing constants, mad, mse, rmse, mape, bias, tracking_signal. Tables fitted, forecast, comparison (auto). Plot.
  Matches `HoltWinters`, `forecast::ses(initial = "simple")`, `forecast::croston`.
- `forecast_accuracy(actual, predicted, limit=4)`.

## Inventory (`plainmetrics.inventory`)

`eoq(demand, order_cost, holding_cost, unit_cost=None, lead_time_days=None, working_days=250)`,
`eoq_discounts(demand, order_cost, holding_rate, price_breaks)`,
`production_order_quantity(demand, setup_cost, holding_cost, production_rate, demand_rate)`,
`safety_stock(daily_demand, lead_time, service_level=0.95, demand_sd=0, lead_time_sd=0)`,
`order_up_to(demand_per_period, demand_sd, review_period, lead_time, service_level=0.95, on_hand=None)`,
`newsvendor(price, cost, salvage=0, mean=None, sd=None, demand=None)`,
`abc_analysis(annual_value=None, names=None, cutoffs=(0.8, 0.95), demand=None, xyz_cutoffs=(0.5, 1.0), unit_cost=None)`,
`risk_pooling(demand_sds, lead_time=1, service_level=0.95, correlation=0)`, `bullwhip(demand, orders)`.

## Queues (`plainmetrics.queueing`)

- `queue(arrival_rate, service_rate, servers=1, model="auto", capacity=None, service_sd=None, wait_cost=None, server_cost=None)`:
  models M/M/c, M/D/1, M/G/1, M/M/c/K. Values utilization, L, Lq, W, Wq, P0, P_wait (and P_full).
- `littles_law(L=None, arrival_rate=None, W=None)`.

## Optimisation (`plainmetrics.optimize`)

- `linear_program(objective, constraints, goal="max", variables=None, constraint_names=None, integer=False, upper=None)`:
  objective, solution, shadow_prices (lpSolve's duals), binding; tables variables (reduced costs) and constraints.
- `transportation(costs, supply, demand, sources=None, destinations=None)`: total_cost, plan.
- `assignment(costs, goal="min", workers=None, jobs=None)`: total, assignment.

## Operations (`plainmetrics.operations`)

`break_even`, `capacity`, `decision_table` (maximax, maximin, Hurwicz, Laplace, minimax regret, EMV, EVPI),
`schedule_jobs` (FCFS, SPT, LPT, EDD, CR), `johnson_rule`, `line_balancing`, `learning_curve`, `oee`, `fmea`,
`center_of_gravity`, `time_study`, `work_sampling_size`, `overbooking`, `servqual`.

## Decisions with several criteria (`plainmetrics.mcdm`)

`ahp(criteria, alternatives=None, names=None, method="eigen")` (weights, lambda_max, ci, cr, scores, best;
table inconsistency), `ahp_group(matrices)`, `fuzzy_ahp(matrix)`, `topsis(scores, weights, benefit=None)`,
`saw(scores, weights, benefit=None)`, `weight_sensitivity(scores, weights, benefit=None, criterion=None, method="topsis")`,
`RANDOM_INDEX` (Saaty).

## Simulation (`plainmetrics.simulation`)

- `monte_carlo(model, inputs, n=10000, seed=12345, target=None, percentiles=(5, 10, 50, 80, 90, 95))`: mean, sd,
  standard_error, percentiles, p_above, p_below; table sensitivity; `fitted` holds every run. Plot.
- `tornado(model, base, low, high)`. Plot.
- `draw(spec, n, rng=None)`: distributions normal, uniform, triangular, pert, lognormal, exponential, poisson,
  binomial, weibull, discrete, empirical.
