# How-to: recipes for engineering fields, geology and geophysics

Each recipe is a short job you can copy. The functions are shared across fields: the same extreme-value fit
serves floods, wind loads and solar flares, and the same uncertainty tools serve bridges and satellites. So
look for your job, not only your field's name. For process control, reliability (Weibull), Monte Carlo,
forecasting, logistics and project tools, see the engineering and operations pages.

```python
import numpy as np
import pandas as pd
import plainmetrics as pm
```

## Shared techniques

### Design value for a rare flood, wind gust or wave

```python
rain = pm.datasets.load("annual_max_rain")["rain_mm"]
print(pm.fit_gev(rain, return_periods=(10, 50, 100), unit="mm"))   # general shape
print(pm.fit_gumbel(rain, unit="mm"))                             # lighter tail, fewer parameters
print(pm.flood_frequency(rain, method="lp3", unit="mm"))          # log-Pearson III (US Bulletin 17 style)
```

With daily data instead of yearly maxima, pick a threshold with `pm.mean_excess(values)` and fit
`pm.fit_gpd(values, threshold=..., per_year=365.25)`.

### Rainfall intensity-duration-frequency (IDF) curves

```python
rng = np.random.default_rng(1)
maxima = pd.DataFrame({d: rng.gumbel(60 / d**0.6, 8 / d**0.6, 30) for d in (0.25, 0.5, 1, 2, 6, 24)})
print(pm.idf_curves(maxima, unit="mm/h"))      # columns are durations in hours, rows are years
```

### Map a value between measurements (kriging, IDW)

```python
ore = pm.datasets.load("ore_grades")
model = pm.fit_variogram(pm.variogram(ore, "grade"))
new = pd.DataFrame({"x": [200, 500], "y": [300, 400]})
print(pm.krige(ore, "grade", new=new, model=model))                    # ordinary kriging
print(pm.krige(ore, "grade", new=new, model=model, method="universal")) # with a linear trend
print(pm.krige(ore, "grade", new=new, model=model, block=(50, 50)))      # 50 m x 50 m block averages
print(pm.cross_validate(ore, "grade", how="idw", power=2))
print(pm.grade_tonnage(ore["grade"], tonnage=1e5, unit="g/t"))
```

### Power spectrum, filtering and event picking of a signal

```python
fs = 200.0
t = np.arange(0, 20, 1 / fs)
x = np.sin(2 * np.pi * 12 * t) + 0.5 * np.random.default_rng(2).normal(size=t.size)
print(pm.spectrum(x, fs=fs))                                    # peak near 12 Hz
clean = pm.filter_signal(x, fs=fs, kind="bandpass", cutoff=(8, 16))
print(pm.snr(clean.values["filtered"], noise=x - clean.values["filtered"]))
print(pm.sta_lta(x, fs=fs, sta=0.5, lta=5))                      # seismic or acoustic triggers
print(pm.wavelet_energy(x, fs=fs))
```

### Uncertainty: how sure is the result of a formula?

```python
def stress(load, area):
    return load / area

inputs = {"load": ("normal", 100, 10), "area": ("uniform", 0.9, 1.1)}
print(pm.propagate(stress, inputs, method="taylor"))            # GUM first-order formula
print(pm.propagate(stress, inputs, n=5000, seed=1))              # Latin hypercube
print(pm.sobol_indices(stress, inputs, seed=1))                  # which input matters most
print(pm.stress_strength(strength=("normal", 150, 15), stress=("normal", 100, 10)))
print(pm.form(lambda r, s: r - s, {"r": ("lognormal", 150, 15), "s": ("gumbel", 100, 12)}))
```

### Chance of a system failure from its parts (fault tree)

```python
tree = ("or", "power", ("and", "pump_a", "pump_b"))          # power fails, or both pumps fail
print(pm.fault_tree(tree, {"pump_a": 0.01, "pump_b": 0.02, "power": 0.001}))
```

## Civil, environmental and water

```python
pumping = pm.datasets.load("pumping_test")
print(pm.pumping_test(pumping["time_day"], pumping["drawdown_m"], rate=500, distance=30))

print(pm.seasonal_kendall(np.random.default_rng(3).normal(size=48), season=np.tile(range(12), 4)))
print(pm.censored_stats(["<0.5", 0.8, 1.2, "<0.5", 2.0, 0.9, 1.5, "<0.5", 3.1, 1.1]))
print(pm.slope_stability(cohesion=(10, 2), friction_angle=(30, 3), unit_weight=19, depth=3, slope_angle=30))
water = pd.DataFrame({"Ca": [80], "Mg": [15], "Na": [20], "K": [3], "HCO3": [300], "Cl": [30], "SO4": [25]})
print(pm.water_chemistry(water))
```

## Mechanical, materials and aerospace: fatigue

```python
stress = [300, 300, 250, 250, 200, 200, 150, 150]
cycles = [2.1e4, 3.0e4, 7.5e4, 9.8e4, 2.9e5, 3.6e5, 1.6e6, 2.2e6]
curve = pm.sn_curve(stress, cycles)
history = np.random.default_rng(4).normal(0, 60, 5000).cumsum() % 400
counted = pm.rainflow(history)
print(pm.miner(counted.tables["cycles"]["range"], counted.tables["cycles"]["count"], curve))
```

## Electrical, computing and instruments

```python
truth = np.r_[np.ones(40), np.zeros(60)]
score = truth + np.random.default_rng(5).normal(0, 0.8, 100)
print(pm.roc_curve(score, truth))                                # AUC with DeLong interval
print(pm.diagnostic_test(tp=45, fp=5, fn=10, tn=140))
print(pm.agreement(["ok", "bad", "ok", "ok"], ["ok", "bad", "bad", "ok"]))
print(pm.benchmark([1.2, 1.3, 1.1, 1.4, 1.2], [1.0, 1.1, 0.9, 1.0, 1.05]))
```

## Surveying, navigation and space

```python
design = np.array([[1, 0], [0, 1], [1, 1], [1, -1]])
print(pm.least_squares(design, [10.02, 4.98, 15.01, 5.03]))    # network adjustment with a variance test
t = np.arange(10.0)
print(pm.fit_trajectory(t, 2 + 3 * t + 0.5 * 9.8 * t**2, degree=2))   # velocity and acceleration
z = t + np.random.default_rng(6).normal(0, 0.5, 10)
print(pm.kalman_filter(z, transition=[[1, 1], [0, 1]], observation_matrix=[[1, 0]],
                       process_noise=np.eye(2) * 1e-3, measurement_noise=[[0.25]],
                       initial_state=[0, 1], initial_covariance=np.eye(2)))
```

For satellite parts, use `pm.form` and `pm.propagate` for margins, `pm.fault_tree` for redundancy,
`pm.fit_gpd` for solar-flare or radiation peaks, and the engineering-operations Weibull tools for part life.

## Petroleum and mining

```python
logs = pm.datasets.load("well_log")
print(pm.well_log(logs, dt="dt"))
print(pm.decline_curve(np.arange(1, 37), 1000 * (1 + 0.5 * 0.08 * np.arange(1, 37)) ** (-1 / 0.5)))
print(pm.permeability_stats([12, 45, 150, 80, 5, 300, 20], thickness=[2, 1, 3, 2, 1, 2, 1]))
```

## Geology

```python
joints = pm.datasets.load("joint_orientations")
print(pm.orientation_stats(joints["strike"], joints["dip"]))
print(pm.circular_stats([350, 10, 20, 5, 355, 15]))               # palaeocurrents
print(pm.watson_williams([10, 20, 15, 25], [40, 50, 45, 55]))
rock = pd.DataFrame({"SiO2": [60, 55, 70], "Al2O3": [15, 17, 14], "FeO": [7, 9, 3], "MgO": [3, 5, 1]})
print(pm.compositional_summary(rock))
print(pm.folk_sandstone(quartz=[80], feldspar=[15], rock_fragments=[5]))
phi = np.arange(-1, 5.01, 0.5)
print(pm.grain_size(phi, [1, 2, 5, 10, 18, 22, 18, 11, 7, 3, 2, 1, 0], unit="phi"))
print(pm.markov_facies(list("ABCABCABACBCABCACBABCBACABCABCBACABACBCAB")))
print(pm.diversity({"A": 25, "B": 10, "C": 8, "D": 5, "E": 1}, rarefy_to=30))
sed = pm.datasets.load("stream_sediments")
print(pm.anomaly_threshold(sed["cu_ppm"], unit="ppm"))
print(pm.pollution_indices(sed["cu_ppm"], background=25, reference=sed["fe_pct"], reference_background=3.5))
print(pm.weighted_mean([100.1, 100.5, 99.8], [0.3, 0.4, 0.3]))    # ages with MSWD
```

## Geophysics

```python
print(pm.apparent_resistivity([0.12], [0.5], "wenner", [10]))
print(pm.refraction(np.arange(5, 121, 5.0), np.minimum(np.arange(5, 121, 5.0) / 500, 0.0387 + np.arange(5, 121, 5.0) / 2000)))
stations = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0], [5, -5, 0]])
arrivals = 1 + np.linalg.norm(stations - [4, 6, 3], axis=1) / 6
print(pm.locate_event(stations, arrivals, velocity=6))
g = np.random.default_rng(7).normal(size=(30, 10))
print(pm.linear_inversion(g, g @ np.ones(10), sigma=0.1))
```

Potential fields: `pm.regional_residual(x, y, field)` removes a smooth trend, `pm.upward_continuation(grid,
spacing, height)` smooths a grid, `pm.spectral_depth(grid, spacing)` estimates source depth, and
`pm.euler_deconvolution(x, profile)` finds source positions along a line. Vertical electrical soundings:
`pm.resistivity_sounding(spacing, apparent_resistivity, "schlumberger")`.
