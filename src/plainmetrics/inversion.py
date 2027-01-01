"""Linear inverse problems: least squares, Tikhonov regularisation and the L-curve (added in 0.5.0).

For geophysics (tomography, gravity and magnetic source estimation, deconvolution),
hydrogeology and any engineering problem written as data = G @ model:

- :func:`linear_inversion`: weighted least-squares or Tikhonov (zeroth, first or
  second order) solution, the model resolution matrix, model covariance, the
  L-curve corner when the regularisation weight is not given, and Monte Carlo
  model uncertainty from noisy data.

Follows Aster, Borchers & Thurber (2019), *Parameter Estimation and Inverse
Problems*, chapters 2-4; the regularised solution equals the stacked least-squares
system [G; alpha L] m = [d; 0] (checked against NumPy's ``lstsq``) and with
alpha = 0 reduces to ordinary least squares.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._field_core import (
    FieldReport,
    Section,
    fmt,
    line,
    make_report,
    numbers,
    problem,
)

__all__ = ["linear_inversion", "roughening_matrix"]


def roughening_matrix(n: int, order: int = 1) -> np.ndarray:
    """Finite-difference operator L of the given order (0 = identity, 1 = slope, 2 = curvature)."""
    if order == 0:
        return np.eye(n)
    if order not in (1, 2) or n <= order:
        raise problem(
            "order must be 0, 1 or 2, and smaller than the number of model values.",
            "order harus 0, 1, atau 2, dan lebih kecil dari jumlah nilai model.",
        )
    return np.diff(np.eye(n), n=order, axis=0)


def _solve(gw: np.ndarray, dw: np.ndarray, lmat: np.ndarray, alpha: float) -> np.ndarray:
    a = np.vstack([gw, alpha * lmat])
    b = np.concatenate([dw, np.zeros(lmat.shape[0])])
    return np.asarray(np.linalg.lstsq(a, b, rcond=None)[0])


def _corner(rho: np.ndarray, eta: np.ndarray) -> int:
    """Index of maximum curvature of the log-log L-curve."""
    x, y = np.log(rho), np.log(eta)
    dx, dy = np.gradient(x), np.gradient(y)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    k = (dx * ddy - dy * ddx) / np.maximum((dx**2 + dy**2) ** 1.5, 1e-300)
    return int(np.argmax(k[1:-1]) + 1) if k.size > 2 else 0


def linear_inversion(
    g: Any,
    d: Any,
    sigma: Any = None,
    alpha: float | None = None,
    order: int = 0,
    n_alphas: int = 40,
    n_simulations: int = 200,
    seed: int | None = 1,
) -> FieldReport:
    """Solve data = G @ model by least squares, with Tikhonov regularisation when needed.

    Parameters
    ----------
    g : 2-D array (n data x m model values)
        The forward operator (for example ray lengths in each cell for tomography).
    d : array-like (n)
        Observed data.
    sigma : array-like (n) or float, optional
        Data standard errors; each row is weighted by 1/sigma.
    alpha : float, optional
        Regularisation weight. 0 = plain least squares; None = choose it at the
        corner of the L-curve when the problem is underdetermined or ill-
        conditioned (condition number above 1e6), else 0.
    order : {0, 1, 2}, default 0
        0 prefers small models, 1 flat models, 2 smooth models.
    n_alphas : int, default 40
        Points on the L-curve.
    n_simulations : int, default 200
        Monte Carlo repeats with new data noise (needs ``sigma``), for model
        uncertainty that includes the regularisation's effect.

    Returns
    -------
    FieldReport
        ``.values``: ``model``, ``alpha``, ``misfit_chi2``, ``condition_number``,
        ``resolution`` (diagonal of the model resolution matrix; 1 = fully
        resolved), ``model_sd``; ``.tables["model"]`` and ``.tables["l_curve"]``.
    """
    gm = np.atleast_2d(np.asarray(g, dtype=float))
    dv = numbers(d, "d", drop_missing=False)
    if not np.all(np.isfinite(gm)):
        raise problem("G has missing or infinite values.", "G memiliki nilai kosong atau tak hingga.")
    n, m = gm.shape
    if dv.size != n:
        raise problem(
            f"G has {n} rows but there are {dv.size} data values.",
            f"G memiliki {n} baris tetapi ada {dv.size} nilai data.",
        )
    if sigma is None:
        s = np.ones(n)
    else:
        s = np.broadcast_to(np.asarray(sigma, dtype=float), (n,)).astype(float)
        if np.any(s <= 0) or not np.all(np.isfinite(s)):
            raise problem("sigma must be above 0.", "sigma harus di atas 0.")
    gw, dw = gm / s[:, None], dv / s
    lmat = roughening_matrix(m, int(order))
    sv = np.linalg.svd(gw, compute_uv=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 and sv.size == min(n, m) else float("inf")
    alphas = np.geomspace(max(sv[0], 1e-12) * 1e-6, max(sv[0], 1e-12) * 10, int(n_alphas))
    rho, eta = [], []
    for a_ in alphas:
        mm = _solve(gw, dw, lmat, float(a_))
        rho.append(float(np.linalg.norm(gw @ mm - dw)))
        eta.append(float(np.linalg.norm(lmat @ mm)))
    lc = pd.DataFrame({"alpha": alphas, "misfit_norm": rho, "model_norm": eta})
    if alpha is None:
        alpha_used = (
            float(alphas[_corner(np.maximum(rho, 1e-300), np.maximum(eta, 1e-300))])
            if (m > n or cond > 1e6)
            else 0.0
        )
    else:
        alpha_used = float(alpha)
        if alpha_used < 0:
            raise problem("alpha cannot be negative.", "alpha tidak boleh negatif.")
    model = _solve(gw, dw, lmat, alpha_used)
    # Generalised inverse G# = (G'G + a^2 L'L)^+ G' (weighted), resolution R = G# G.
    ginv = np.linalg.pinv(gw.T @ gw + alpha_used**2 * lmat.T @ lmat) @ gw.T
    res = ginv @ gw
    cov = ginv @ ginv.T  # unit-variance weighted data
    chi2 = float(np.sum((gw @ model - dw) ** 2))
    values: dict[str, Any] = {
        "model": model,
        "alpha": alpha_used,
        "misfit_chi2": chi2,
        "dof": n - m if n > m else 0,
        "condition_number": cond,
        "resolution": np.diag(res),
        "model_sd": np.sqrt(np.maximum(np.diag(cov), 0)),
    }
    if sigma is not None and n_simulations > 0:
        rng = np.random.default_rng(seed)
        sims = np.array(
            [_solve(gw, (dv + rng.normal(0, s)) / s, lmat, alpha_used) for _ in range(int(n_simulations))]
        )
        values["model_sd_mc"] = sims.std(axis=0, ddof=1)
    tab = pd.DataFrame({"model": model, "sd": values["model_sd"], "resolution": np.diag(res)})
    if "model_sd_mc" in values:
        tab["sd_monte_carlo"] = values["model_sd_mc"]
    poorly = int(np.sum(np.diag(res) < 0.5))
    lines = [
        line(
            "{n} data, {m} model values, condition number {c}. {how_en}",
            "{n} data, {m} nilai model, bilangan kondisi {c}. {how_id}",
            n=n,
            m=m,
            c=fmt(cond),
            how_en=f"Tikhonov order {order} with alpha = {fmt(alpha_used)}."
            if alpha_used > 0
            else "Plain least squares (no regularisation).",
            how_id=f"Tikhonov orde {order} dengan alpha = {fmt(alpha_used)}."
            if alpha_used > 0
            else "Kuadrat terkecil biasa (tanpa regularisasi).",
        ),
        line(
            "Data misfit chi-square = {chi} (with correct sigma it should be near the number of data, {n}).",
            "Ketidakcocokan data chi-kuadrat = {chi} (dengan sigma yang benar seharusnya dekat jumlah data, {n}).",
            chi=fmt(chi2),
            n=n,
        ),
        line(
            "{p} of {m} model values are poorly resolved (resolution below 0.5): there the result shows the regularisation more than the data.",
            "{p} dari {m} nilai model kurang terselesaikan (resolusi di bawah 0,5): di sana hasilnya lebih mencerminkan regularisasi daripada data.",
            p=poorly,
            m=m,
        ),
    ]

    def draw(ax: Any, **_: Any) -> None:
        ax.loglog(lc["misfit_norm"], lc["model_norm"], "-o", ms=3)
        if alpha_used > 0:
            ax.loglog(
                np.linalg.norm(gw @ model - dw),
                np.linalg.norm(lmat @ model),
                "r*",
                ms=12,
                label="chosen alpha",
            )
            ax.legend()
        ax.set_xlabel("Data misfit ||G m - d||")
        ax.set_ylabel("Model size or roughness ||L m||")
        ax.set_title("L-curve")

    return make_report(
        (
            "Linear inversion" + (" (Tikhonov)" if alpha_used > 0 else " (least squares)"),
            "Inversi linear" + (" (Tikhonov)" if alpha_used > 0 else " (kuadrat terkecil)"),
        ),
        (
            "Finds the model that explains the data, adding a preference for small or smooth models when the data alone cannot decide.",
            "Mencari model yang menjelaskan data, dengan menambahkan preferensi model kecil atau halus ketika data saja tidak dapat memutuskan.",
        ),
        [Section(("Result", "Hasil"), lines, tab)],
        values=values,
        tables={"model": tab, "l_curve": lc, "resolution_matrix": pd.DataFrame(res)},
        plotter=draw,
    )
