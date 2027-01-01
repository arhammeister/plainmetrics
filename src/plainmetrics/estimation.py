"""Estimation for engineers: least-squares adjustment, Kalman filtering and trajectory fitting (added in 0.5.0).

For surveying and geomatics, aerospace and space (orbit and tracking), electrical
(state estimation), mechanical and robotics work:

- :func:`least_squares`: weighted least-squares adjustment of observation equations,
  with the a-posteriori variance factor and its chi-square ("global") test, as in
  Ghilani (2017), *Adjustment Computations*;
- :func:`kalman_filter`: linear Kalman filter and Rauch-Tung-Striebel smoother for
  your own state-space model (F, H, Q, R);
- :func:`fit_trajectory`: position over time as a polynomial, giving velocity and
  acceleration with standard errors.

The econometric structural time-series filter stays in ``pm.filters.kalman``.
Results match statsmodels' ``WLS`` and its state-space Kalman filter and smoother.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._field_core import (
    FieldReport,
    Section,
    fmt,
    line,
    make_report,
    numbers,
    problem,
    same_length,
)
from ._result import p_phrase

__all__ = ["fit_trajectory", "kalman_filter", "least_squares"]


def _matrix(a: Any, name: str, shape: tuple[int | None, int | None] | None = None) -> np.ndarray:
    try:
        m = np.atleast_2d(np.asarray(a, dtype=float))
    except (TypeError, ValueError) as exc:
        raise problem(f"{name} must be a table of numbers.", f"{name} harus tabel angka.") from exc
    if not np.all(np.isfinite(m)):
        raise problem(
            f"{name} has missing or infinite values.", f"{name} memiliki nilai kosong atau tak hingga."
        )
    if shape is not None:
        r, c = shape
        if (r is not None and m.shape[0] != r) or (c is not None and m.shape[1] != c):
            want = f"{r if r is not None else 'any'} x {c if c is not None else 'any'}"
            raise problem(
                f"{name} must be {want}; got {m.shape[0]} x {m.shape[1]}.",
                f"{name} harus {want}; yang ada {m.shape[0]} x {m.shape[1]}.",
            )
    return m


def least_squares(
    design: Any,
    observations: Any,
    weights: Any = None,
    names: list[str] | None = None,
    alpha: float = 0.05,
) -> FieldReport:
    """Weighted least-squares adjustment: best values of the unknowns from more observations than needed.

    Parameters
    ----------
    design : 2-D array (n observations x u unknowns)
        Observation equations A, so that observations = A @ unknowns + errors.
    observations : array-like (n)
        The measured values b (for example height differences in a level net).
    weights : array-like (n) or 2-D (n x n), optional
        Weight of each observation, 1 / variance (or a full weight matrix).
        Default: all 1. With weights from real standard errors the variance
        factor should be near 1.
    names : list of str, optional
        Names of the unknowns.
    alpha : float, default 0.05
        Level of the chi-square test of the variance factor.

    Returns
    -------
    FieldReport
        ``.tables["estimates"]`` (value and standard error of each unknown),
        ``.tables["residuals"]`` (residual and standardised residual of each
        observation), ``.values``: ``variance_factor``, ``dof``, ``chi2``,
        ``p_value``.
    """
    from ._compat import check_alpha

    alpha = check_alpha(alpha)
    a = _matrix(design, "design")
    b = numbers(observations, "observations", drop_missing=False)
    n, u = a.shape
    if b.size != n:
        raise problem(
            f"There are {n} observation equations but {b.size} observations.",
            f"Ada {n} persamaan observasi tetapi {b.size} observasi.",
        )
    if n <= u:
        raise problem(
            f"Least squares needs more observations ({n}) than unknowns ({u}).",
            f"Kuadrat terkecil memerlukan lebih banyak observasi ({n}) daripada yang tidak diketahui ({u}).",
        )
    if weights is None:
        w = np.eye(n)
    else:
        wv = np.asarray(weights, dtype=float)
        w = (
            np.diag(numbers(wv, "weights", positive=True, drop_missing=False))
            if wv.ndim == 1
            else _matrix(wv, "weights", (n, n))
        )
    nmat = a.T @ w @ a
    if np.linalg.matrix_rank(nmat) < u:
        raise problem(
            "The unknowns cannot all be found from these observations (the design has a datum defect). Fix one point or add observations.",
            "Tidak semua yang tidak diketahui dapat dicari dari observasi ini (desain memiliki cacat datum). Tetapkan satu titik atau tambah observasi.",
        )
    qxx = np.linalg.inv(nmat)
    x = qxx @ a.T @ w @ b
    v = a @ x - b
    dof = n - u
    s0sq = float(v @ w @ v / dof)
    chi2 = dof * s0sq
    p = float(2 * min(stats.chi2.cdf(chi2, dof), stats.chi2.sf(chi2, dof)))
    cov = s0sq * qxx
    qvv = np.linalg.inv(w) - a @ qxx @ a.T
    std_res = v / np.sqrt(np.maximum(np.diag(qvv) * s0sq, 1e-300))
    labels = names or [f"x{i + 1}" for i in range(u)]
    if len(labels) != u:
        raise problem(f"names must list {u} names.", f"names harus berisi {u} nama.")
    est = pd.DataFrame({"estimate": x, "se": np.sqrt(np.diag(cov))}, index=labels)
    res = pd.DataFrame({"observed": b, "adjusted": a @ x, "residual": v, "standardised": std_res})
    worst = int(np.argmax(np.abs(std_res)))
    ok = p >= alpha
    lines = [
        line(
            "{u} unknowns from {n} observations ({d} spare, the degrees of freedom).",
            "{u} yang tidak diketahui dari {n} observasi ({d} cadangan, derajat bebas).",
            u=u,
            n=n,
            d=dof,
        ),
        line(
            "Variance factor = {s} ({p}): {verdict_en}.",
            "Faktor varians = {s} ({p}): {verdict_id}.",
            s=fmt(s0sq),
            p=p_phrase(p),
            verdict_en="the observations agree with their stated precision"
            if ok
            else "the observations do not agree with their stated precision; look for a blunder or wrong weights",
            verdict_id="observasi sesuai dengan presisi yang dinyatakan"
            if ok
            else "observasi tidak sesuai dengan presisi yang dinyatakan; cari kesalahan besar atau bobot yang salah",
        ),
        line(
            "Largest standardised residual: observation {i} ({r}). Values beyond about 3 point to a blunder.",
            "Residual terstandar terbesar: observasi {i} ({r}). Nilai di atas sekitar 3 menunjukkan kesalahan besar.",
            i=worst + 1,
            r=fmt(float(std_res[worst]), 2),
        ),
    ]
    return make_report(
        ("Least-squares adjustment", "Perataan kuadrat terkecil"),
        (
            "Finds the values of the unknowns that fit all observations best, and checks the observations against their precision.",
            "Mencari nilai yang tidak diketahui yang paling cocok dengan semua observasi, dan memeriksa observasi terhadap presisinya.",
        ),
        [Section(("Estimates", "Taksiran"), lines, est), Section(("Residuals", "Residual"), [], res)],
        values={
            "variance_factor": s0sq,
            "dof": dof,
            "chi2": chi2,
            "p_value": p,
            "estimates": x,
            "covariance": cov,
        },
        tables={"estimates": est, "residuals": res},
    )


def kalman_filter(
    observations: Any,
    transition: Any,
    observation_matrix: Any,
    process_noise: Any,
    measurement_noise: Any,
    initial_state: Any,
    initial_covariance: Any,
    state_names: list[str] | None = None,
) -> FieldReport:
    """Linear Kalman filter and Rauch-Tung-Striebel smoother for your own state-space model.

    Model: state_t = F state_{t-1} + w (cov Q); observation_t = H state_t + v (cov R).

    Parameters
    ----------
    observations : array (T) or (T x m)
        Measurements over time; missing values (NaN) are skipped, so gaps are fine.
    transition : F (k x k)
    observation_matrix : H (m x k)
    process_noise : Q (k x k)
    measurement_noise : R (m x m)
    initial_state, initial_covariance : x0 (k) and P0 (k x k)
        Belief about the state before the first observation (at t = 0).
    state_names : list of str, optional

    Returns
    -------
    FieldReport
        ``.tables["filtered"]`` (best estimate using data up to each time),
        ``.tables["smoothed"]`` (using all data) with standard deviations, and
        ``.values["loglik"]``. Matches statsmodels' state-space filter and smoother.

    Examples
    --------
    Constant-velocity tracking with position measurements every second:

    >>> import numpy as np, plainmetrics as pm
    >>> F = [[1, 1], [0, 1]]; H = [[1, 0]]                       # doctest: +SKIP
    >>> rep = pm.kalman_filter(z, F, H, np.eye(2) * 0.01, [[4.0]], [0, 0], np.eye(2) * 100)  # doctest: +SKIP
    """
    f = _matrix(transition, "transition")
    k = f.shape[0]
    _matrix(f, "transition", (k, k))
    h = _matrix(observation_matrix, "observation_matrix", (None, k))
    m = h.shape[0]
    q = _matrix(process_noise, "process_noise", (k, k))
    r = _matrix(measurement_noise, "measurement_noise", (m, m))
    x0 = numbers(initial_state, "initial_state", drop_missing=False)
    p0 = _matrix(initial_covariance, "initial_covariance", (k, k))
    if x0.size != k:
        raise problem(f"initial_state must have {k} values.", f"initial_state harus berisi {k} nilai.")
    z = np.asarray(observations, dtype=float)
    z = z.reshape(-1, 1) if z.ndim == 1 else z
    if z.shape[1] != m:
        raise problem(
            f"Each observation must have {m} value(s), one per row of H.",
            f"Setiap observasi harus berisi {m} nilai, satu per baris H.",
        )
    if np.isinf(z).any():
        raise problem("observations contain an infinite value.", "observations berisi nilai tak hingga.")
    t_n = z.shape[0]
    xf = np.zeros((t_n, k))
    pf = np.zeros((t_n, k, k))
    xp = np.zeros((t_n, k))
    pp = np.zeros((t_n, k, k))
    x, p = x0.copy(), p0.copy()
    loglik = 0.0
    for t in range(t_n):
        x = f @ x
        p = f @ p @ f.T + q
        xp[t], pp[t] = x, p
        obs = ~np.isnan(z[t])
        if obs.any():
            hh, rr = h[obs], r[np.ix_(obs, obs)]
            innov = z[t, obs] - hh @ x
            s = hh @ p @ hh.T + rr
            gain = p @ hh.T @ np.linalg.inv(s)
            x = x + gain @ innov
            p = (np.eye(k) - gain @ hh) @ p
            sign, logdet = np.linalg.slogdet(s)
            loglik += -0.5 * (obs.sum() * np.log(2 * np.pi) + logdet + innov @ np.linalg.solve(s, innov))
        xf[t], pf[t] = x, p
    xs, ps = xf.copy(), pf.copy()
    for t in range(t_n - 2, -1, -1):
        c = pf[t] @ f.T @ np.linalg.inv(pp[t + 1])
        xs[t] = xf[t] + c @ (xs[t + 1] - xp[t + 1])
        ps[t] = pf[t] + c @ (ps[t + 1] - pp[t + 1]) @ c.T
    labels = state_names or [f"state{i + 1}" for i in range(k)]
    if len(labels) != k:
        raise problem(f"state_names must list {k} names.", f"state_names harus berisi {k} nama.")

    def frame(xx: np.ndarray, pc: np.ndarray) -> pd.DataFrame:
        d = pd.DataFrame(xx, columns=labels)
        for i, nm in enumerate(labels):
            d[f"{nm}_sd"] = np.sqrt(np.maximum(pc[:, i, i], 0))
        return d

    filt, smooth = frame(xf, pf), frame(xs, ps)

    def draw(ax: Any, **_: Any) -> None:
        tt = np.arange(t_n)
        ax.plot(tt, z[:, 0], ".", label="observations")
        ax.plot(tt, (xf @ h.T)[:, 0], "-", label="filtered")
        ax.plot(tt, (xs @ h.T)[:, 0], "-", label="smoothed")
        ax.set_xlabel("Time step")
        ax.legend()

    last = filt.iloc[-1]
    return make_report(
        ("Kalman filter and smoother", "Filter dan penghalus Kalman"),
        (
            "Combines a model of how the state moves with noisy measurements, step by step, to track the state and its uncertainty.",
            "Menggabungkan model pergerakan keadaan dengan pengukuran yang berderau, langkah demi langkah, untuk melacak keadaan dan ketidakpastiannya.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "{t} time steps, {k} state(s), {m} measurement(s) per step; {miss} step(s) had no measurement.",
                        "{t} langkah waktu, {k} keadaan, {m} pengukuran per langkah; {miss} langkah tanpa pengukuran.",
                        t=t_n,
                        k=k,
                        m=m,
                        miss=int(np.sum(np.all(np.isnan(z), axis=1))),
                    ),
                    line(
                        "Latest estimate of {nm}: {v} (sd {sd}).",
                        "Taksiran terakhir {nm}: {v} (sd {sd}).",
                        nm=labels[0],
                        v=fmt(float(last[labels[0]])),
                        sd=fmt(float(last[f"{labels[0]}_sd"])),
                    ),
                    line(
                        "Use the filtered values for real-time decisions and the smoothed values to look back. If the estimates lag the data, raise the process noise Q.",
                        "Pakai nilai terfilter untuk keputusan waktu nyata dan nilai terhaluskan untuk melihat ke belakang. Jika taksiran tertinggal dari data, naikkan derau proses Q.",
                    ),
                ],
                filt.tail(5),
            )
        ],
        values={"loglik": float(loglik), "final_state": xf[-1], "final_covariance": pf[-1]},
        tables={"filtered": filt, "smoothed": smooth},
        plotter=draw,
    )


def fit_trajectory(time: Any, position: Any, degree: int = 2, at: float | None = None) -> FieldReport:
    """Fit position against time with a polynomial and read off velocity and acceleration.

    Parameters
    ----------
    time, position : array-like
        Time stamps and measured positions (one coordinate; call once per axis).
    degree : int, default 2
        2 = constant acceleration (ballistic flight, braking), 1 = constant speed,
        3 = changing acceleration.
    at : float, optional
        Time at which to report position, velocity and acceleration (default the
        last time).

    Returns
    -------
    FieldReport
        ``.values``: ``position``, ``velocity``, ``acceleration`` at ``at`` with
        their standard errors; ``.tables["coefficients"]``.
    """
    t = numbers(time, "time", drop_missing=False)
    y = numbers(position, "position", drop_missing=False)
    same_length(time=t, position=y)
    degree = int(degree)
    if not 1 <= degree <= 5 or t.size <= degree + 1:
        raise problem(
            f"degree must be 1 to 5 and there must be more than degree + 1 points ({t.size} given).",
            f"degree harus 1 sampai 5 dan jumlah titik harus lebih dari degree + 1 ({t.size} diberikan).",
        )
    t_at = float(t[-1]) if at is None else float(at)
    tc = t - t_at  # centre at the reporting time, so coefficient j is the j-th derivative / j!
    xmat = np.vander(tc, degree + 1, increasing=True)
    coef, *_ = np.linalg.lstsq(xmat, y, rcond=None)
    resid = y - xmat @ coef
    dof = t.size - degree - 1
    s2 = float(resid @ resid / dof)
    cov = s2 * np.linalg.inv(xmat.T @ xmat)
    se = np.sqrt(np.diag(cov))
    fact = np.array([1.0, 1.0, 2.0, 6.0, 24.0, 120.0])[: degree + 1]
    deriv = coef * fact
    deriv_se = se * fact
    names = ["position", "velocity", "acceleration", "jerk", "snap", "crackle"][: degree + 1]
    tab = pd.DataFrame({"estimate": deriv, "se": deriv_se}, index=names)
    values: dict[str, Any] = {nm: float(deriv[i]) for i, nm in enumerate(names)}
    values.update({f"{nm}_se": float(deriv_se[i]) for i, nm in enumerate(names)})
    values["residual_sd"] = float(np.sqrt(s2))
    lines = [
        line(
            "At time {t}: position {p} (se {pse}), velocity {v} (se {vse}).",
            "Pada waktu {t}: posisi {p} (se {pse}), kecepatan {v} (se {vse}).",
            t=fmt(t_at),
            p=fmt(float(deriv[0])),
            pse=fmt(float(deriv_se[0])),
            v=fmt(float(deriv[1])),
            vse=fmt(float(deriv_se[1])),
        ),
    ]
    if degree >= 2:
        lines.append(
            line(
                "Acceleration {a} (se {ase}).",
                "Percepatan {a} (se {ase}).",
                a=fmt(float(deriv[2])),
                ase=fmt(float(deriv_se[2])),
            )
        )
    lines.append(
        line(
            "Typical misfit of the points: {s}. Extrapolating far beyond the data quickly becomes unreliable.",
            "Ketidakcocokan khas titik-titik: {s}. Ekstrapolasi jauh di luar data cepat menjadi tidak andal.",
            s=fmt(float(np.sqrt(s2))),
        )
    )

    def draw(ax: Any, **_: Any) -> None:
        tt = np.linspace(t.min(), t.max(), 200)
        ax.plot(t, y, "o", label="measured")
        ax.plot(tt, np.vander(tt - t_at, degree + 1, increasing=True) @ coef, "-", label="fit")
        ax.set_xlabel("Time")
        ax.set_ylabel("Position")
        ax.legend()

    return make_report(
        ("Trajectory fit", "Pemasangan lintasan"),
        (
            "Fits a smooth curve through measured positions and reads off how fast the object moves and speeds up.",
            "Memasang kurva halus melalui posisi terukur dan membaca seberapa cepat objek bergerak dan bertambah cepat.",
        ),
        [Section(("Motion", "Gerak"), lines, tab)],
        values=values,
        tables={"coefficients": tab},
        plotter=draw,
    )
