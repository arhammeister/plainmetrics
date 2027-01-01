# Reference: engineering fields, geology and geophysics

Every function below is reachable as `pm.<name>` and returns a `FieldReport` (a `MethodReport`) unless noted:
`print(report)`, `report.explain(language="id")`, `report.to_markdown()`, `report.values` (key numbers by name,
also `report["name"]`), `report.tables` (DataFrames by name) and `report.plot()` where a picture helps.
Bad input raises `pm.DataProblem` with a plain English and Indonesian message.

Numbers are checked in `tests/test_fields_shared.py`, `tests/test_fields_engineering.py` and
`tests/test_fields_geoscience.py`; the R script is `tests/reference/fields_geo.R`. The "Checked against" column
names the reference each test compares with.

## Extremes (`plainmetrics.extremes`)

| Function | What it does | Checked against |
|---|---|---|
| `fit_gev(maxima, return_periods, level, unit)` | GEV by maximum likelihood; return levels with delta-method ranges | R `evd::fgev`, Coles (2001) Port Pirie |
| `fit_gumbel(maxima, ...)` | Gumbel by maximum likelihood | R `evd::fgev(shape = 0)` |
| `fit_gpd(values, threshold, per_year, ..., rate_uncertainty=True)` | peaks over threshold, generalised Pareto | Coles eq. 4.13, R `evd::fpot` |
| `return_levels(fit, return_periods, level)` | design values from any fit | as the fit |
| `flood_frequency(peaks, method="gev"/"gumbel"/"lp3", ...)` | one call to a design table | LP3 by the frequency-factor method (Chow) |
| `idf_curves(data, return_periods, depth, unit)` | Gumbel per duration and the Sherman curve i = a T^b / (d + c)^e | method of moments (Chow 1964) |
| `plotting_positions(values, method="weibull"/"gringorten"/"cunnane"/"hazen")` | exceedance chance of each value | formulas |
| `mean_excess(values, thresholds)` | mean excess plot to pick a threshold | definition |
| `gumbel_frequency_factor(T)` | K_T for mean + K_T sd | Chow (1951) |

## Geostatistics (`plainmetrics.geostat`)

| Function | What it does | Checked against |
|---|---|---|
| `variogram(data, value, x, y, cutoff, width)` | Matheron semivariogram | R `gstat::variogram` |
| `fit_variogram(empirical, model="auto"/"spherical"/"exponential"/"gaussian", nugget)` | weighted least squares, weights N/h^2 | R `gstat::fit.variogram` (fit.method 7) |
| `krige(data, value, new, model, method="ordinary"/"universal"/"simple", mean, block)` | kriging estimates and variances, point or block | R `gstat::krige` |
| `idw(data, value, new, power)` | inverse-distance weighting | R `gstat::idw` |
| `cross_validate(data, value, how="kriging"/"idw", ...)` | leave-one-out errors | R `gstat::krige.cv` |
| `compare_interpolators(data, value, powers, model)` | kriging vs IDW by leave-one-out RMSE | as above |
| `grade_tonnage(grades, tonnage, cutoffs, unit)` | tonnage, grade and metal above cut-offs | definition |

Up to 3000 points per call.

## Signals (`plainmetrics.spectral`)

| Function | What it does | Checked against |
|---|---|---|
| `spectrum(x, fs, method="welch"/"periodogram", segment, window, detrend)` | one-sided power spectral density | R `spec.pgram` (x 2/fs) |
| `filter_signal(x, fs, kind="lowpass"/"highpass"/"bandpass"/"bandstop", cutoff, order)` | zero-phase Butterworth in Hz | SciPy `sosfiltfilt` |
| `signal_autocorrelation(x, max_lag, fs)` | autocorrelation by lag in seconds | R `acf` |
| `snr(signal, noise, reference)` | signal-to-noise ratio in dB | definition |
| `sta_lta(x, fs, sta, lta, on, off)` | classic STA/LTA trigger | ObsPy `classic_sta_lta` |
| `wavelet_energy(x, levels, fs)` | Haar wavelet energy by scale | R `waveslim::dwt` |

`pm.butterworth` (band-pass in periods, for economic cycles) stays as it is.

## Uncertainty and reliability (`plainmetrics.uncertainty`)

Inputs are a number (fixed), `(mean, sd)` (normal), a tuple as in `pm.monte_carlo` (`("normal", m, sd)`,
`("lognormal", m, sd)`, `("gumbel", m, sd)`, `("uniform", lo, hi)`, `("triangular", lo, mode, hi)`) or a dict
`{"dist": ..., ...}`.

| Function | What it does | Checked against |
|---|---|---|
| `latin_hypercube(inputs, n, seed)` | Latin hypercube sample (DataFrame) | R `lhs` stratification |
| `propagate(func, inputs, method="lhs"/"taylor", n, seed, correlation, limit)` | GUM first-order and sampling propagation; contributions | GUM (JCGM 100) examples |
| `sobol_indices(func, inputs, n, seed)` | first-order (Saltelli) and total (Jansen) indices | Ishigami function, exact values |
| `stress_strength(strength, stress)` | chance that load beats strength | normal and lognormal closed forms |
| `form(limit_state, inputs)` | FORM reliability index and design point | Haldar & Mahadevan (2000) example |
| `fault_tree(tree, probabilities)` | exact top-event chance, minimal cut sets, importance | enumeration, hand values |

Plain Monte Carlo and tornado charts: `pm.monte_carlo`, `pm.tornado`. Weibull and system reliability:
`pm.weibull`, `pm.system_reliability`.

## Petroleum and mining (`plainmetrics.petroleum`)

| Function | What it does | Checked against |
|---|---|---|
| `decline_curve(time, rate, model="auto"/"exponential"/"hyperbolic"/"harmonic", economic_limit, produced)` | Arps fit, forecast, EUR | closed forms vs numerical integration |
| `porosity_density(rhob, matrix, fluid)`, `porosity_sonic(dt, matrix, fluid)` | porosity from logs (arrays) | formulas |
| `shale_volume(gr, clean, shale, method="linear"/"larionov_tertiary"/"larionov_older")` | shale volume (array) | formulas |
| `archie(rt, porosity, rw, a, m, n)` | water saturation (array) | formula |
| `well_log(data, depth, gr, rhob, dt, rt, rw, matrix, cutoffs, a, m, n)` | net pay and averages | synthetic log with known pay |
| `permeability_stats(permeability, thickness, porosity)` | averages, Dykstra-Parsons, Lorenz | formulas |

## Fatigue (`plainmetrics.fatigue`)

| Function | What it does | Checked against |
|---|---|---|
| `sn_curve(stress, cycles, runout, level)` | Basquin fit with prediction band | R `lm` on logs, `predict(interval = "prediction")` |
| `rainflow(history, bins)` | ASTM E1049 rainflow count | ASTM example, `rainflow` package |
| `miner(stress, counts, curve, repeats_per_year)` | Palmgren-Miner damage and life | formula |

## Environmental (`plainmetrics.environmental`)

| Function | What it does | Checked against |
|---|---|---|
| `seasonal_kendall(values, season, alpha, unit)` | seasonal Kendall test and seasonal Sen slope | `pymannkendall.seasonal_test` |
| `censored_stats(values, detected, limit_marker)` | Kaplan-Meier for values below a detection limit | R `survival::survfit` on flipped data |

Plain trend test: `pm.mann_kendall`; robust slope: `pm.theil_sen`.

## Estimation, surveying and navigation (`plainmetrics.estimation`)

| Function | What it does | Checked against |
|---|---|---|
| `least_squares(design, observations, weights, names, alpha)` | weighted adjustment, variance factor chi-square test | statsmodels WLS |
| `kalman_filter(observations, transition, observation_matrix, process_noise, measurement_noise, initial_state, initial_covariance)` | Kalman filter and RTS smoother for your own model | statsmodels `KalmanSmoother` |
| `fit_trajectory(time, position, degree, at)` | position, velocity and acceleration with standard errors | OLS |

For time-series models whose noise is estimated from the data, use `pm.kalman`.

## Diagnostics and benchmarks (`plainmetrics.diagnostic`)

| Function | What it does | Checked against |
|---|---|---|
| `roc_curve(score, truth, other, level)` | ROC, AUC with DeLong interval, DeLong test of two scores | R `pROC` |
| `diagnostic_test(tp, fp, fn, tn, predicted, actual, prevalence)` | sensitivity, specificity, predictive values, likelihood ratios | R `binom.test` (Clopper-Pearson) |
| `agreement(rater1, rater2, weights)` | Cohen's kappa (weighted optional) | statsmodels, scikit-learn |
| `benchmark(a, b, paired, level, lower_is_better)` | ratio of geometric means | R `t.test` on logs |

## Circular data (`plainmetrics.circular`)

| Function | What it does | Checked against |
|---|---|---|
| `circular_stats(angles, unit, axial, alpha, bins)` | mean direction, resultant length, spread, kappa, Rayleigh test, rose diagram | R `circular` |
| `kuiper_test(angles, ...)` | uniformity test (Stephens' V*) | R `circular::kuiper.test` |
| `watson_williams(*groups, ...)` | equal mean directions | R `circular::watson.williams.test` |

## Orientation (`plainmetrics.orientation`)

| Function | What it does | Checked against |
|---|---|---|
| `orientation_stats(a, b, kind="planes"/"lines", convention="strike"/"dip_direction", level)` | Fisher mean, alpha95, k, eigenvalues, Woodcock K and C, girdle axis, stereonet | mplstereonet |
| `plane_to_pole(strike, dip)`, `pole_to_plane(trend, plunge)`, `to_vectors(trend, plunge)` | conversions (DataFrame / array) | round trips |

Strike uses the right-hand rule: the plane dips to the right of the strike direction.

## Compositions (`plainmetrics.compositional`)

| Function | What it does | Checked against |
|---|---|---|
| `closure`, `clr`, `alr`, `ilr`, `ilr_inverse` | log-ratio transforms (array or DataFrame) | `composition_stats`, formulas |
| `compositional_summary(data, columns, zeros)` | geometric-mean centre, variation matrix, log-ratio PCA | formulas |
| `ternary(data, columns, labels)` | ternary coordinates and diagram | vertices |
| `folk_sandstone(quartz, feldspar, rock_fragments)` | Folk (1974) class names | class boundaries |

`zeros="replace"` uses multiplicative replacement (Martin-Fernandez et al., 2003).

## Sediments and stratigraphy (`plainmetrics.sediment`)

| Function | What it does | Checked against |
|---|---|---|
| `grain_size(sizes, weights, unit="mm"/"um"/"phi")` | Folk-Ward and moment statistics, class names | normal distribution in phi |
| `markov_facies(sequence, embedded, alpha)` | transition counts and chi-square test (quasi-independence for embedded chains) | R `loglin` |
| `diversity(counts, names, rarefy_to)` | Shannon, Simpson, Fisher's alpha, rarefaction | R `vegan` |

## Geochemistry and geochronology (`plainmetrics.geochem`)

| Function | What it does | Checked against |
|---|---|---|
| `anomaly_threshold(values, log, unit)` | five threshold rules | R `quantile`, `mad` |
| `pollution_indices(concentration, background, reference, reference_background)` | Igeo classes and enrichment factor | Muller (1969) |
| `point_count(counts, names, level)` | modal percentages, Clopper-Pearson and Van der Plas-Tobi 2 sigma | R `binom.test` |
| `weighted_mean(values, errors, sigma, level)` | inverse-variance mean, MSWD and its acceptable range | Wendt & Carl (1991) |
| `york_fit(x, sx, y, sy, r)` | York regression with correlated errors | York et al. (2004) Pearson data, SciPy ODR |

## Hydrogeology (`plainmetrics.hydrogeology`)

| Function | What it does | Checked against |
|---|---|---|
| `theis_drawdown(time, rate, distance, T, S)` | Theis solution (array) | W(u) table |
| `pumping_test(time, drawdown, rate, distance, method="both"/"theis"/"cooper-jacob")` | T and S by Theis fit and Cooper-Jacob line | exact recovery |
| `water_chemistry(data, unit="mg/L"/"meq/L")` | charge balance, Piper percentages, water type | hand values |

## Hazards (`plainmetrics.hazard`)

| Function | What it does | Checked against |
|---|---|---|
| `b_value(magnitudes, mc, dm, years, correction)` | Aki-Utsu b value with Shi-Bolt error, Mc by maximum curvature | formula |
| `omori(times, start, end)` | modified Omori law by maximum likelihood | simulated sequences |
| `recurrence(return_period, window, probability_target)` | Poisson chance over a window | 475 years = 10% in 50 years |
| `psha(rate, b, m_min, m_max, distances, gmpe, levels, weights)` | hazard curve for one zone with your GMPE | closed-form case |
| `slope_stability(cohesion, friction_angle, unit_weight, depth, slope_angle, water_ratio)` | infinite slope: FS, chance of failure, FORM beta | formula, FORM vs sampling |

## Inversion and geophysics (`plainmetrics.inversion`, `plainmetrics.geophysics`)

| Function | What it does | Checked against |
|---|---|---|
| `linear_inversion(g, d, sigma, alpha, order)` | least squares or Tikhonov with L-curve, resolution, model errors | normal equations |
| `roughening_matrix(n, order)` | finite-difference operator (array) | definition |
| `regional_residual(x, y, field, degree)` | polynomial regional and residual | exact planes |
| `upward_continuation(field, spacing, height, pad)` | FFT upward continuation | point source, analytic |
| `spectral_depth(field, spacing, k_range)` | depth from the radial power spectrum | point source at 100 m |
| `euler_deconvolution(x, field, vertical_gradient, structural_index, window)` | source position and depth along a profile | horizontal cylinder |
| `apparent_resistivity(voltage, current, array, a, n, mn)` | geometric factors for Wenner, Schlumberger, dipole-dipole, pole-dipole, pole-pole | formulas |
| `resistivity_sounding(spacing, apparent, array)` | two-layer VES fit | exact recovery |
| `refraction(offset, time, crossover)` | two-layer refraction: v1, v2, depth | exact recovery |
| `locate_event(stations, arrivals, velocity, start, sigma)` | Geiger location with standard errors | exact recovery |

## Sample data

`pm.datasets.load(name)` for `ore_grades`, `joint_orientations`, `well_log`, `pumping_test`,
`earthquake_catalogue`, `annual_max_rain` and `stream_sediments`. All are simulated; `pm.datasets.describe(name)`
gives the settings. They are made by `tools/make_field_datasets.py`.
