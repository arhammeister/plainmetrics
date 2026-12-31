"""Writes tests/data/process_sim.csv, the simulated data behind tests/test_process.py."""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 300
x = rng.normal(size=n)
w = rng.normal(2, 1, size=n)
z = rng.integers(0, 2, size=n).astype(float)
cov = rng.normal(size=n)
m1 = 0.5 * x + 0.3 * x * (w - 2) + 0.2 * w + rng.normal(size=n)
m2 = 0.4 * m1 + 0.3 * x + rng.normal(size=n)
y = 0.4 * m1 + 0.3 * m2 + 0.2 * x + 0.25 * m1 * (w - 2) + 0.2 * cov + 0.3 * x * z + rng.normal(size=n)
df = pd.DataFrame({"x": x, "w": w, "z": z, "cov": cov, "m1": m1, "m2": m2, "y": y})
df.to_csv(Path(__file__).parent.parent / "data" / "process_sim.csv", index=False)
