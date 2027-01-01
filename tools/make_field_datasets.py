"""Make the small synthetic sample datasets for the 0.5.0 field and geoscience modules.

Every file is simulated (no real measurements), so it is free to use (MIT, like the package).
Run from the repository root: ``python tools/make_field_datasets.py``. The output is fixed by the seeds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special, stats

OUT = Path(__file__).resolve().parents[1] / "src" / "plainmetrics" / "data"

FOOTER = "Not real data; free to use for any purpose (MIT, like the package)."


def _write(name: str, frame: pd.DataFrame, about: str) -> None:
    frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")
    (OUT / f"{name}.txt").write_text(about.strip() + "\n", encoding="utf-8")


def fault_orientations() -> None:
    """Two joint sets measured in the field, right-hand-rule strike and dip."""
    rng = np.random.default_rng(20270103)
    rows = []
    for name, strike, dip, n in (("J1", 120, 45, 40), ("J2", 20, 75, 30)):
        s = strike + rng.vonmises(0, 60, n) * 180 / np.pi
        d = np.clip(dip + rng.normal(0, 4, n), 1, 89)
        rows += [
            {"set": name, "strike": round(float(a) % 360, 0), "dip": round(float(b), 0)}
            for a, b in zip(s, d, strict=True)
        ]
    _write(
        "joint_orientations",
        pd.DataFrame(rows),
        f"""
Synthetic joint measurements from an outcrop: two joint sets, 70 planes.

Source: simulated for plainmetrics 0.5.0, seed 20270103. Set J1 strikes about 120 and dips about 45;
set J2 strikes about 20 and dips about 75 (right-hand rule: the dip is to the right of the strike).
{FOOTER}
Columns:
  set     joint set label (J1 or J2)
  strike  strike in degrees (0-360, right-hand rule)
  dip     dip in degrees (0-90)
Used for: pm.orientation_stats (Fisher mean, alpha95, stereonet) and pm.circular_stats.
""",
    )


def well_log() -> None:
    """A 200 m logged interval: shale, a gas sand and a water sand."""
    rng = np.random.default_rng(20270104)
    depth = np.arange(1500, 1700, 0.5)
    sand = ((depth > 1560) & (depth < 1585)) | ((depth > 1620) & (depth < 1650))
    gas = (depth > 1560) & (depth < 1585)
    vsh = np.where(sand, 0.1, 0.8) + rng.normal(0, 0.04, depth.size)
    gr = 20 + np.clip(vsh, 0, 1) * 100
    phi = np.where(sand, 0.24, 0.08) + rng.normal(0, 0.01, depth.size)
    rhob = 2.65 - phi * (2.65 - 1.0)
    dt = 55.5 + phi * (189 - 55.5)
    sw = np.where(gas, 0.25, 1.0)
    rt = 0.05 / (phi**2 * sw**2) * np.exp(rng.normal(0, 0.05, depth.size))
    _write(
        "well_log",
        pd.DataFrame({"depth": depth, "gr": gr, "rhob": rhob, "dt": dt, "rt": rt}),
        f"""
Synthetic well log over 1500-1700 m: shale with a gas sand (1560-1585 m) and a water sand (1620-1650 m).

Source: simulated for plainmetrics 0.5.0, seed 20270104, with Archie a = 1, m = n = 2 and
formation water resistivity 0.05 ohm m; matrix density 2.65 g/cc, fluid 1.0 g/cc; sonic matrix
55.5 and fluid 189 microseconds per foot. {FOOTER}
Columns:
  depth   measured depth in metres
  gr      gamma ray in API units (clean sand about 30, shale about 100)
  rhob    bulk density in g/cc
  dt      sonic slowness in microseconds per foot
  rt      deep resistivity in ohm m
Used for: pm.well_log (net pay), pm.shale_volume, pm.porosity_density, pm.porosity_sonic, pm.archie.
""",
    )


def pumping_test() -> None:
    """Drawdown in an observation well 30 m from a well pumped at 500 m3/day."""
    rng = np.random.default_rng(20270105)
    t_min = np.array(
        [
            1,
            2,
            3,
            4,
            5,
            6,
            8,
            10,
            12,
            15,
            20,
            25,
            30,
            40,
            50,
            60,
            80,
            100,
            120,
            150,
            180,
            240,
            300,
            360,
            480,
            600,
            720,
        ]
    )
    t = t_min / 1440
    u = 30**2 * 1.7e-4 / (4 * 400 * t)
    s = 500 / (4 * np.pi * 400) * special.exp1(u) + rng.normal(0, 0.002, t.size)
    _write(
        "pumping_test",
        pd.DataFrame({"time_min": t_min, "time_day": t, "drawdown_m": np.round(np.maximum(s, 0), 4)}),
        f"""
Synthetic constant-rate pumping test: drawdown in an observation well 30 m from the pumped well.

Source: simulated for plainmetrics 0.5.0 from the Theis solution with pumping rate 500 m3/day,
transmissivity 400 m2/day and storativity 0.00017, plus 2 mm of reading noise, seed 20270105. {FOOTER}
Columns:
  time_min    minutes since pumping started
  time_day    the same time in days (use this with m3/day and m2/day)
  drawdown_m  drawdown in metres
Used for: pm.pumping_test(time_day, drawdown_m, rate=500, distance=30).
""",
    )


def earthquake_catalogue() -> None:
    """Ten years of background quakes plus one aftershock sequence."""
    rng = np.random.default_rng(20270106)
    beta = np.log(10) * 1.0
    n_bg = 1400
    t_bg = np.sort(rng.uniform(0, 3652.5, n_bg))
    m_bg = 1.95 + rng.exponential(1 / beta, n_bg)
    # Detection is incomplete below magnitude 2.5: keep small events only sometimes.
    keep = (m_bg >= 2.45) | (rng.random(n_bg) < stats.norm.cdf((m_bg - 2.3) / 0.15))
    t_bg, m_bg = t_bg[keep], m_bg[keep]
    main_t, k, c, p = 2000.0, 60.0, 0.05, 1.1
    lam_max, t, after = k / c**p, 0.0, []
    while t < 365:
        t += rng.exponential(1 / lam_max)
        if t < 365 and rng.random() < (k / (t + c) ** p) / lam_max:
            after.append(main_t + t)
    m_after = 2.45 + rng.exponential(1 / beta, len(after))
    times = np.concatenate([t_bg, [main_t], after])
    mags = np.concatenate([m_bg, [5.8], m_after])
    order = np.argsort(times)
    _write(
        "earthquake_catalogue",
        pd.DataFrame(
            {
                "time_day": np.round(times[order], 4),
                "magnitude": np.round(mags[order], 1),
                "aftershock": np.isin(np.round(times[order], 8), np.round(np.asarray(after), 8)).astype(int),
            }
        ),
        f"""
Synthetic earthquake catalogue: 10 years of background events (b = 1.0, complete above about
magnitude 2.5) with a magnitude 5.8 main shock on day 2000 followed by a year of aftershocks
(Omori K = 60, c = 0.05 day, p = 1.1).

Source: simulated for plainmetrics 0.5.0, seed 20270106. {FOOTER}
Columns:
  time_day    days since the start of the catalogue
  magnitude   magnitude, rounded to 0.1
  aftershock  1 for events of the aftershock sequence, else 0
Used for: pm.b_value (magnitude of completeness and b-value), pm.omori (times after day 2000),
pm.recurrence.
""",
    )


def annual_max_rain() -> None:
    """Sixty years of annual maximum daily rainfall."""
    rng = np.random.default_rng(20270107)
    rain = stats.genextreme.rvs(-0.1, loc=80, scale=20, size=60, random_state=rng)
    _write(
        "annual_max_rain",
        pd.DataFrame({"year": np.arange(1965, 2025), "rain_mm": np.round(rain, 1)}),
        f"""
Synthetic annual maximum daily rainfall at one gauge, 1965-2024.

Source: simulated for plainmetrics 0.5.0 from a GEV distribution (location 80 mm, scale 20 mm,
shape 0.1 in the hydrology sign convention, a heavy upper tail), seed 20270107. {FOOTER}
Columns:
  year     calendar year
  rain_mm  largest one-day rainfall of the year in millimetres
Used for: pm.fit_gev, pm.fit_gumbel, pm.flood_frequency, pm.return_levels.
""",
    )


def stream_sediments() -> None:
    """Copper and iron in stream sediments, with a few anomalous samples."""
    rng = np.random.default_rng(20270108)
    n = 120
    fe = np.round(np.exp(rng.normal(np.log(3.5), 0.2, n)), 2)
    cu = np.exp(rng.normal(np.log(25), 0.35, n))
    cu[rng.choice(n, 6, replace=False)] *= rng.uniform(4, 10, 6)
    _write(
        "stream_sediments",
        pd.DataFrame(
            {"sample": [f"SS{i + 1:03d}" for i in range(n)], "cu_ppm": np.round(cu, 1), "fe_pct": fe}
        ),
        f"""
Synthetic stream-sediment survey: copper (ppm) and iron (%) in 120 samples, with 6 samples
enriched 4 to 10 times in copper (the "anomalies").

Source: simulated for plainmetrics 0.5.0 (log-normal background around 25 ppm Cu and 3.5% Fe),
seed 20270108. {FOOTER}
Columns:
  sample   sample code
  cu_ppm   copper in parts per million
  fe_pct   iron in percent (a reference element for enrichment factors)
Used for: pm.anomaly_threshold, pm.pollution_indices.
""",
    )


if __name__ == "__main__":
    for make in (
        fault_orientations,
        well_log,
        pumping_test,
        earthquake_catalogue,
        annual_max_rain,
        stream_sediments,
    ):
        make()
    print("done")
