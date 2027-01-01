"""Every app form for the engineering fields, geology and geophysics runs on small data."""

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics import _gui_forms_fields_geo as forms_file
from plainmetrics._gui_registry import form, run_form

rng = np.random.default_rng(11)
N = 60
t = np.arange(N, dtype=float)
ore = pm.datasets.load("ore_grades")
logs = pm.datasets.load("well_log")
pump = pm.datasets.load("pumping_test")
quake = pm.datasets.load("earthquake_catalogue")
joints = pm.datasets.load("joint_orientations")

GENERIC = pd.DataFrame(
    {
        "peak": np.round(80 + 20 * rng.gumbel(size=N), 1),
        "signal": np.sin(2 * np.pi * 5 * t / 50) + rng.normal(0, 0.3, N),
        "noise": rng.normal(0, 0.3, N),
        "season": np.tile(np.arange(12), 5),
        "strength": rng.normal(150, 15, N),
        "stress": rng.normal(100, 10, N),
        "score": rng.normal(size=N) + np.repeat([0, 1.5], N // 2),
        "truth": np.repeat([0, 1], N // 2),
        "rater1": rng.choice(["a", "b", "c"], N),
        "a": 1 + rng.random(N),
        "b": 1.2 + rng.random(N),
        "angle": np.mod(rng.vonmises(0.5, 4, N) * 180 / np.pi, 360),
        "group": np.repeat(["g1", "g2"], N // 2),
        "facies": list("ABCACBABCABCABACBCABCBACABCABCBACABACBCABCABCBACABACBCABCABCB"[:N]),
        "conc": np.exp(rng.normal(3, 0.4, N)),
        "fe": np.exp(rng.normal(1.2, 0.2, N)),
        "count": rng.integers(1, 40, N),
        "mag": np.round(1.95 + rng.exponential(0.43, N), 1),
        "aft": np.sort(rng.exponential(5, N)),
        "SiO2": rng.uniform(50, 70, N),
        "Al2O3": rng.uniform(12, 18, N),
        "FeO": rng.uniform(2, 9, N),
    }
)
GENERIC["rater2"] = np.where(rng.random(N) < 0.7, GENERIC["rater1"], "b")
GENERIC["history"] = np.cumsum(rng.normal(0, 30, N))
GENERIC["cens"] = [f"<{v:.1f}" if v < 0.5 else f"{v:.2f}" for v in rng.lognormal(0, 0.6, N)]
GENERIC["age"] = 100 + rng.normal(0, 0.3, N)
GENERIC["age_err"] = np.full(N, 0.3)

stress = np.repeat([300, 250, 200, 150], 3)
sn = pd.DataFrame({"s": stress, "n": 10 ** (15.5 - 4 * np.log10(stress) + rng.normal(0, 0.1, stress.size))})
idf = pd.DataFrame({str(d): 60 / d**0.6 * (1 + 0.2 * rng.gumbel(size=25)) for d in (5, 10, 30, 60, 120)})
dec = pd.DataFrame(
    {"t": np.arange(1, 25.0), "q": 1000 * np.exp(-0.05 * np.arange(1, 25.0)) * (1 + rng.normal(0, 0.02, 24))}
)
traj = pd.DataFrame({"t": t[:15], "pos": 2 + 3 * t[:15] + 4.9 * t[:15] ** 2 + rng.normal(0, 0.5, 15)})
grain = pd.DataFrame({"phi": np.arange(-1, 5.01, 0.5), "w": [1, 2, 5, 10, 18, 22, 18, 11, 7, 3, 2, 1, 0.5]})
folk = pd.DataFrame({"q": [96, 80, 60], "f": [2, 15, 35], "r": [2, 5, 5]})
water = pd.DataFrame(
    {
        "Ca": [80, 20],
        "Mg": [15, 10],
        "Na": [20, 250],
        "K": [3, 8],
        "HCO3": [300, 250],
        "Cl": [30, 300],
        "SO4": [25, 40],
    }
)
off = np.arange(5, 121, 5.0)
refr = pd.DataFrame({"off": off, "tt": np.minimum(off / 500, 0.0387 + off / 2000)})
ves_s = np.geomspace(1, 300, 20)
from plainmetrics import geophysics as _gp  # noqa: E402

ves = pd.DataFrame({"ab2": ves_s, "rho": _gp._two_layer(ves_s, 50, 500, 8, "schlumberger")})
res = pd.DataFrame(
    {
        "v": [0.1, 0.2, 0.15, 0.3],
        "i": [0.5, 0.5, 0.5, 0.5],
        "a": [10, 20, 30, 40],
        "n": [1, 2, 3, 1],
        "mn": [2, 2, 2, 2],
    }
)
xs = np.arange(-500, 501, 10.0)
prof = pd.DataFrame({"x": xs, "g": 80 / ((xs - 30) ** 2 + 80**2)})
grid = pd.DataFrame({"x": rng.uniform(0, 100, 40), "y": rng.uniform(0, 100, 40)})
grid["g"] = 2 + 0.1 * grid.x - 0.05 * grid.y + rng.normal(0, 0.01, 40)
st = pd.DataFrame({"x": [0, 10, 0, 10, 5, -5.0], "y": [0, 0, 10, 10, -5, 5.0], "z": [0.0] * 6})
st["arr"] = 1 + np.linalg.norm(st[["x", "y", "z"]].to_numpy() - [4, 6, 3], axis=1) / 6

CASES = {
    "flood_frequency": (GENERIC, {"peaks": "peak", "unit": "mm"}),
    "fit_gpd": (GENERIC, {"values": "peak", "threshold": 85.0, "per_year": 10.0}),
    "idf_curves": (idf, {"durations": list(idf.columns)}),
    "krige": (ore, {"value": "grade", "x": "x", "y": "y"}),
    "variogram": (ore, {"value": "grade", "x": "x", "y": "y"}),
    "compare_interpolators": (ore.head(60), {"value": "grade", "x": "x", "y": "y"}),
    "grade_tonnage": (ore, {"grades": "grade", "tonnage": 1000.0}),
    "spectrum": (GENERIC, {"x": "signal", "fs": 10.0}),
    "filter_signal": (GENERIC, {"x": "signal", "fs": 10.0, "kind": "bandpass", "low": 0.5, "high": 2.0}),
    "signal_autocorrelation": (GENERIC, {"x": "signal", "max_lag": 10}),
    "snr": (GENERIC, {"signal": "signal", "noise": "noise"}),
    "sta_lta": (GENERIC, {"x": "signal", "fs": 10.0, "sta": 0.5, "lta": 2.0}),
    "wavelet_energy": (GENERIC, {"x": "signal"}),
    "stress_strength": (GENERIC, {"strength": "strength", "stress": "stress"}),
    "sn_curve": (sn, {"stress": "s", "cycles": "n"}),
    "rainflow": (GENERIC, {"history": "history"}),
    "seasonal_kendall": (GENERIC, {"values": "peak", "season": "season"}),
    "censored_stats": (GENERIC, {"values": "cens"}),
    "slope_stability": (
        None,
        {
            "cohesion": 10.0,
            "cohesion_sd": 2.0,
            "friction_angle": 30.0,
            "unit_weight": 19.0,
            "depth": 3.0,
            "slope_angle": 30.0,
        },
    ),
    "pumping_test": (pump, {"time": "time_day", "drawdown": "drawdown_m", "rate": 500.0, "distance": 30.0}),
    "water_chemistry": (water, {"unit": "mg/L"}),
    "roc_curve": (GENERIC, {"score": "score", "truth": "truth"}),
    "diagnostic_test": (None, {"tp": 45, "fp": 5, "fn": 10, "tn": 140}),
    "agreement": (GENERIC, {"rater1": "rater1", "rater2": "rater2"}),
    "benchmark": (GENERIC, {"a": "a", "b": "b"}),
    "well_log": (logs, {"depth": "depth", "gr": "gr", "rhob": "rhob", "rt": "rt"}),
    "decline_curve": (dec, {"time": "t", "rate": "q"}),
    "permeability_stats": (GENERIC, {"permeability": "count"}),
    "fit_trajectory": (traj, {"time": "t", "position": "pos"}),
    "orientation_stats": (joints, {"a": "strike", "b": "dip"}),
    "circular_stats": (GENERIC, {"angles": "angle"}),
    "kuiper_test": (GENERIC, {"angles": "angle"}),
    "watson_williams": (GENERIC, {"angles": "angle", "group": "group"}),
    "compositional_summary": (GENERIC, {"columns": ["SiO2", "Al2O3", "FeO"]}),
    "ternary": (GENERIC, {"columns": ["SiO2", "Al2O3", "FeO"]}),
    "folk_sandstone": (folk, {"quartz": "q", "feldspar": "f", "rock_fragments": "r"}),
    "grain_size": (grain, {"sizes": "phi", "weights": "w", "unit": "phi"}),
    "markov_facies": (GENERIC, {"sequence": "facies"}),
    "diversity": (GENERIC.head(12), {"counts": "count", "rarefy_to": 30}),
    "anomaly_threshold": (GENERIC, {"values": "conc"}),
    "pollution_indices": (
        GENERIC,
        {"concentration": "conc", "background": 20.0, "reference": "fe", "reference_background": 3.0},
    ),
    "point_count": (GENERIC.head(4), {"counts": "count"}),
    "weighted_mean": (GENERIC.head(8), {"values": "age", "errors": "age_err"}),
    "york_fit": (GENERIC.head(10).assign(sx=0.1, sy=0.2), {"x": "a", "sx": "sx", "y": "b", "sy": "sy"}),
    "b_value": (quake, {"magnitudes": "magnitude", "years": 10.0}),
    "omori": (GENERIC, {"times": "aft", "end": 40.0}),
    "recurrence": (None, {"return_period": 475.0}),
    "refraction": (refr, {"offset": "off", "time": "tt"}),
    "apparent_resistivity": (
        res,
        {"voltage": "v", "current": "i", "array": "dipole-dipole", "a": "a", "n": "n"},
    ),
    "resistivity_sounding": (ves, {"spacing": "ab2", "apparent": "rho"}),
    "regional_residual": (grid, {"x": "x", "y": "y", "field": "g"}),
    "euler_deconvolution": (prof, {"x": "x", "field": "g"}),
    "locate_event": (st, {"x": "x", "y": "y", "z": "z", "arrival": "arr", "velocity": 6.0}),
}


@pytest.fixture(autouse=True)
def _agg():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    yield
    plt.close("all")


def test_every_form_has_a_case():
    methods = {k.split(".", 1)[1] for k in forms_file.KEYS}
    assert methods == set(CASES)


@pytest.mark.parametrize("key", forms_file.KEYS)
def test_form_runs(key):
    data, values = CASES[key.split(".", 1)[1]]
    f = form(key)
    out = run_form(f, data, values)
    assert out.ok, (out.problems, out.error)
    assert out.result is not None and str(out.result)
    assert "pm." in out.code
    if f.plot is not None:
        assert hasattr(f.plot(out.result), "savefig")


def test_bad_input_is_a_message_not_a_crash():
    out = run_form(form("geology.orientation_stats"), joints, {"a": "strike"})
    assert not out.ok and out.problems
    bad = run_form(
        form("geophysics.refraction"), refr.assign(tt=refr.off / 2000), {"offset": "off", "time": "tt"}
    )
    assert not bad.ok and bad.error
    slope = run_form(form("civil.slope_stability"), None, {"cohesion": 10.0})
    assert not slope.ok
