"""Geostatistics: variograms, kriging and inverse-distance weighting (added in 0.5.0).

Built once for mining, petroleum, geology, geophysics, soil, environmental and civil work:

- :func:`variogram`: how quickly values stop looking alike as points move apart;
- :func:`fit_variogram`: a spherical, exponential or Gaussian model through it;
- :func:`krige`: best linear estimates on new points or blocks, with their variance
  (simple, ordinary or universal kriging);
- :func:`idw`: inverse-distance weighting, the simple alternative;
- :func:`cross_validate` and :func:`compare_interpolators`: leave-one-out checks;
- :func:`grade_tonnage`: tonnage and mean grade above each cut-off.

Conventions follow R's ``gstat`` (models "Sph", "Exp", "Gau" with the same range
parameter, default cut-off one third of the diagonal, 15 lags, weighted
least-squares fit with weights N/h^2). Numbers are checked against ``gstat``
``variogram``, ``fit.variogram``, ``krige``, ``krige.cv`` and ``idw``.
Kriging uses every data point (a global neighbourhood), so it is meant for up to a
few thousand points.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize

from ._field_core import (
    FieldReport,
    Section,
    choice,
    fmt,
    line,
    make_report,
    numbers,
    positive_number,
    problem,
    same_length,
)

__all__ = [
    "VariogramModel",
    "compare_interpolators",
    "cross_validate",
    "fit_variogram",
    "grade_tonnage",
    "idw",
    "krige",
    "variogram",
]

MODELS = ("spherical", "exponential", "gaussian")
#: Largest number of data points for kriging (the system is n x n).
MAX_POINTS = 3000


@dataclass
class VariogramModel:
    """A fitted variogram model (gstat convention for ``range``).

    ``gamma(h) = nugget + psill * f(h / range)`` for h > 0, with f the spherical,
    exponential (1 - exp(-h/a)) or Gaussian (1 - exp(-(h/a)^2)) shape.
    """

    model: str
    nugget: float
    psill: float
    range: float

    @property
    def sill(self) -> float:
        return self.nugget + self.psill

    def gamma(self, h: np.ndarray) -> np.ndarray:
        h = np.asarray(h, dtype=float)
        r = h / self.range
        if self.model == "spherical":
            f = np.where(r < 1, 1.5 * r - 0.5 * r**3, 1.0)
        elif self.model == "exponential":
            f = 1 - np.exp(-r)
        else:
            f = 1 - np.exp(-(r**2))
        return np.asarray(np.where(h > 0, self.nugget + self.psill * f, 0.0))

    def covariance(self, h: np.ndarray) -> np.ndarray:
        return self.sill - self.gamma(h)

    @property
    def practical_range(self) -> float:
        """Distance where the model reaches 95% of its partial sill."""
        return {"spherical": 1.0, "exponential": 3.0, "gaussian": np.sqrt(3.0)}[self.model] * self.range


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------


def _xyz(data: Any, value: Any, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coordinates and values from a DataFrame and column names, or from three arrays."""
    if isinstance(data, pd.DataFrame):
        for col in (value, x, y):
            if col not in data.columns:
                from ._hints import did_you_mean

                raise problem(
                    f"There is no column {col!r}.{did_you_mean(col, data.columns)}",
                    f"Tidak ada kolom {col!r}.{did_you_mean(col, data.columns)}",
                )
        d = data[[x, y, value]].apply(pd.to_numeric, errors="coerce").dropna()
        xs, ys, zs = (numbers(d[c], str(c), min_n=0) for c in (x, y, value))
    else:
        xs = numbers(x, "x", drop_missing=False)
        ys = numbers(y, "y", drop_missing=False)
        zs = numbers(value if data is None else data, "values", drop_missing=False)
        same_length(x=xs, y=ys, values=zs)
    if zs.size < 5:
        raise problem(
            f"Geostatistics needs at least 5 points; got {zs.size}.",
            f"Geostatistik memerlukan paling sedikit 5 titik; yang ada {zs.size}.",
        )
    return xs, ys, zs


def _new_points(new: Any, x: str, y: str) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(new, pd.DataFrame):
        if x not in new.columns or y not in new.columns:
            raise problem(
                f"The new points need columns {x!r} and {y!r}.",
                f"Titik baru memerlukan kolom {x!r} dan {y!r}.",
            )
        return numbers(new[x], "new x", drop_missing=False), numbers(new[y], "new y", drop_missing=False)
    arr = np.asarray(new, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
        raise problem(
            "Give the new points as a DataFrame with x and y columns, or as rows of (x, y).",
            "Berikan titik baru sebagai DataFrame dengan kolom x dan y, atau baris (x, y).",
        )
    return arr[:, 0], arr[:, 1]


def _new_xy(new: Any, xs: np.ndarray, ys: np.ndarray, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    """The places to estimate: ``new`` (same coordinate names as the data, or x/y), or a grid."""
    if new is None:
        g = _grid(xs, ys)
        return g["x"].to_numpy(float), g["y"].to_numpy(float)
    if isinstance(new, pd.DataFrame) and isinstance(x, str) and isinstance(y, str) and x in new and y in new:
        return _new_points(new, x, y)
    return _new_points(new, "x", "y")


def _grid(xs: np.ndarray, ys: np.ndarray, n: int = 40) -> pd.DataFrame:
    gx, gy = np.meshgrid(np.linspace(xs.min(), xs.max(), n), np.linspace(ys.min(), ys.max(), n))
    return pd.DataFrame({"x": gx.ravel(), "y": gy.ravel()})


def _dist(ax: np.ndarray, ay: np.ndarray, bx: np.ndarray, by: np.ndarray) -> np.ndarray:
    return np.asarray(np.hypot(ax[:, None] - bx[None, :], ay[:, None] - by[None, :]))


# --------------------------------------------------------------------------------------------------
# Experimental variogram
# --------------------------------------------------------------------------------------------------


def _empirical(
    xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, cutoff: float | None, width: float | None
) -> pd.DataFrame:
    diag = float(np.hypot(np.ptp(xs), np.ptp(ys)))
    if diag == 0:
        raise problem("All the points are at the same place.", "Semua titik berada di tempat yang sama.")
    cutoff = diag / 3 if cutoff is None else positive_number(cutoff, "cutoff")
    width = cutoff / 15 if width is None else positive_number(width, "width")
    i, j = np.triu_indices(zs.size, k=1)
    h = np.hypot(xs[i] - xs[j], ys[i] - ys[j])
    g = 0.5 * (zs[i] - zs[j]) ** 2
    keep = (h > 0) & (h <= cutoff)
    h, g = h[keep], g[keep]
    lag = np.ceil(h / width).astype(int)  # (0, w] -> 1, (w, 2w] -> 2, as gstat
    rows = []
    for k in np.unique(lag):
        m = lag == k
        rows.append({"np": int(m.sum()), "dist": float(h[m].mean()), "gamma": float(g[m].mean())})
    return pd.DataFrame(rows)


def variogram(
    data: Any,
    value: Any = None,
    x: Any = "x",
    y: Any = "y",
    *,
    cutoff: float | None = None,
    width: float | None = None,
) -> FieldReport:
    """Experimental (Matheron) semivariogram: half the mean squared difference by distance.

    Parameters
    ----------
    data : DataFrame, or array of values
        A table with coordinate and value columns, or the values themselves
        (then give ``x`` and ``y`` as arrays).
    value : str
        Column with the values (for example ``"grade"``).
    x, y : str or array-like, default "x", "y"
        Coordinate columns (or arrays). Use metres, not degrees.
    cutoff : float, optional
        Largest distance used; default one third of the diagonal of the area.
    width : float, optional
        Width of each distance class; default ``cutoff / 15``.

    Returns
    -------
    FieldReport
        ``.tables["variogram"]`` with ``np`` (pairs), ``dist`` and ``gamma``,
        as R's ``gstat::variogram``.
    """
    xs, ys, zs = _xyz(data, value, x, y)
    emp = _empirical(xs, ys, zs, cutoff, width)
    var = float(np.var(zs, ddof=1))

    def draw(ax: Any, **_: Any) -> None:
        ax.plot(emp["dist"], emp["gamma"], "o")
        ax.axhline(var, ls="--", color="grey", label="variance of the data")
        ax.set_xlabel("Distance")
        ax.set_ylabel("Semivariance")
        ax.legend()

    rises = bool(len(emp) >= 3 and emp["gamma"].iloc[: len(emp) // 3].mean() < 0.8 * var)
    sections = [
        Section(
            ("The variogram", "Variogram"),
            [
                line(
                    "{n} points, {pairs} pairs in {k} distance classes.",
                    "{n} titik, {pairs} pasangan dalam {k} kelas jarak.",
                    n=zs.size,
                    pairs=int(emp["np"].sum()),
                    k=len(emp),
                ),
                line(
                    "Low values at short distances mean that nearby points look alike, so kriging can use them.",
                    "Nilai rendah pada jarak pendek berarti titik yang berdekatan mirip, sehingga kriging dapat memakainya.",
                )
                if rises
                else line(
                    "Close points are not much more alike than far ones, so kriging will add little over the plain mean.",
                    "Titik dekat tidak jauh lebih mirip daripada titik jauh, sehingga kriging hanya sedikit lebih baik dari rata-rata.",
                ),
            ],
            emp,
        ),
        Section(
            ("What to do next", "Langkah berikutnya"),
            [
                line(
                    "Fit a model with pm.fit_variogram(result), then estimate new points with pm.krige.",
                    "Pasang model dengan pm.fit_variogram(hasil), lalu taksir titik baru dengan pm.krige.",
                )
            ],
        ),
    ]
    return make_report(
        ("Experimental variogram", "Variogram eksperimental"),
        (
            "Measures how different two values are, on average, at each distance apart.",
            "Mengukur seberapa berbeda dua nilai, rata-rata, pada setiap jarak.",
        ),
        sections,
        values={"n": int(zs.size), "variance": var, "cutoff": float(emp["dist"].max())},
        tables={"variogram": emp},
        fitted=emp,
        plotter=draw,
    )


# --------------------------------------------------------------------------------------------------
# Model fit
# --------------------------------------------------------------------------------------------------


def _fit_one(emp: pd.DataFrame, model: str, nugget: bool) -> tuple[VariogramModel, float]:
    h = emp["dist"].to_numpy(float)
    g = emp["gamma"].to_numpy(float)
    w = np.sqrt(emp["np"].to_numpy(float) / h**2)
    g0 = float(min(g[0], g.max() * 0.5)) if nugget else 0.0
    start = np.array([max(float(g.max()) - g0, 1e-12), float(h.max()) / 3, g0])

    def resid(t: np.ndarray) -> np.ndarray:
        vm = VariogramModel(model, t[2] if nugget else 0.0, t[0], t[1])
        return np.asarray(w * (vm.gamma(h) - g))

    lower = [0.0, 1e-9 * float(h.max()), 0.0]
    upper = [np.inf, np.inf, np.inf]
    if not nugget:
        start, lower, upper = start[:2], lower[:2], upper[:2]
    best = None
    for scale in (1.0, 0.5, 2.0):
        s = start.copy()
        s[1] = start[1] * scale
        try:
            res = optimize.least_squares(
                resid, s, bounds=(lower, upper), x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12
            )
        except ValueError:  # pragma: no cover - start outside bounds cannot happen
            continue
        if best is None or res.cost < best.cost:
            best = res
    assert best is not None  # noqa: S101 - at least one start always runs
    t = best.x
    vm = VariogramModel(model, float(t[2]) if nugget else 0.0, float(t[0]), float(t[1]))
    return vm, float(2 * best.cost)


def _as_table(emp: Any) -> pd.DataFrame:
    if isinstance(emp, FieldReport) and "variogram" in emp.tables:
        return emp.tables["variogram"]
    if isinstance(emp, pd.DataFrame) and {"np", "dist", "gamma"} <= set(emp.columns):
        return emp
    raise problem(
        "fit_variogram needs the result of pm.variogram (or a table with np, dist and gamma columns).",
        "fit_variogram memerlukan hasil pm.variogram (atau tabel dengan kolom np, dist, dan gamma).",
    )


def fit_variogram(empirical: Any, model: str = "auto", nugget: bool = True) -> FieldReport:
    """Fit a variogram model by weighted least squares (weights N/h^2, as ``gstat`` fit.method 7).

    Parameters
    ----------
    empirical : FieldReport or DataFrame
        The result of :func:`variogram`.
    model : {"auto", "spherical", "exponential", "gaussian"}, default "auto"
        "auto" fits all three and keeps the one with the smallest weighted error.
    nugget : bool, default True
        Allow a jump at distance 0 (measurement error and very short-scale change).

    Returns
    -------
    FieldReport
        ``.values``: ``model``, ``nugget``, ``psill``, ``range``, ``sill``,
        ``practical_range``; ``.fitted`` is a :class:`VariogramModel`.
    """
    emp = _as_table(empirical)
    if len(emp) < 3:
        raise problem(
            "The variogram has fewer than 3 distance classes; use more points or a larger cutoff.",
            "Variogram memiliki kurang dari 3 kelas jarak; pakai lebih banyak titik atau cutoff yang lebih besar.",
        )
    model = choice(model, ("auto", *MODELS), "model")
    tried = MODELS if model == "auto" else (model,)
    fits = {m: _fit_one(emp, m, nugget) for m in tried}
    best = min(fits, key=lambda m: fits[m][1])
    vm, sse = fits[best]
    comp = pd.DataFrame(
        [
            {"model": m, "nugget": f.nugget, "psill": f.psill, "range": f.range, "weighted_sse": s}
            for m, (f, s) in fits.items()
        ]
    )
    share = vm.nugget / vm.sill if vm.sill > 0 else 0.0

    def draw(ax: Any, **_: Any) -> None:
        hh = np.linspace(0, float(emp["dist"].max()) * 1.05, 200)
        ax.plot(emp["dist"], emp["gamma"], "o", label="data")
        ax.plot(hh[1:], vm.gamma(hh[1:]), "-", label=vm.model)
        ax.set_xlabel("Distance")
        ax.set_ylabel("Semivariance")
        ax.legend()

    lines = [
        line(
            "Best model: {m}. Nugget = {n}, partial sill = {p}, range = {r} (values stop looking alike after about {pr}).",
            "Model terbaik: {m}. Nugget = {n}, sill parsial = {p}, range = {r} (nilai tidak lagi mirip setelah sekitar {pr}).",
            m=vm.model,
            n=fmt(vm.nugget),
            p=fmt(vm.psill),
            r=fmt(vm.range),
            pr=fmt(vm.practical_range),
        ),
        line(
            "The nugget is {pct}% of the sill. Above about 50%, short-distance noise is large and maps will look smooth and uncertain.",
            "Nugget adalah {pct}% dari sill. Di atas sekitar 50%, gangguan jarak pendek besar dan peta akan halus serta kurang pasti.",
            pct=fmt(100 * share, 0),
        ),
    ]
    return make_report(
        ("Variogram model", "Model variogram"),
        (
            "Puts a smooth curve through the variogram so kriging can use any distance.",
            "Memasang kurva halus pada variogram agar kriging dapat memakai jarak berapa pun.",
        ),
        [
            Section(("The model", "Model"), lines, comp),
            Section(
                ("What to do next", "Langkah berikutnya"),
                [
                    line(
                        "Check .plot(): the curve should pass through the first few dots. Then run pm.krige with model=this result.",
                        "Periksa .plot(): kurva harus melewati beberapa titik pertama. Lalu jalankan pm.krige dengan model=hasil ini.",
                    )
                ],
            ),
        ],
        values={
            "model": vm.model,
            "nugget": vm.nugget,
            "psill": vm.psill,
            "range": vm.range,
            "sill": vm.sill,
            "practical_range": vm.practical_range,
            "nugget_share": share,
        },
        tables={"models": comp, "variogram": emp},
        fitted=vm,
        plotter=draw,
    )


def _model_of(model: Any, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> VariogramModel:
    if model is None:
        return fit_variogram(_empirical(xs, ys, zs, None, None)).fitted  # type: ignore[no-any-return]
    if isinstance(model, VariogramModel):
        return model
    if isinstance(model, FieldReport) and isinstance(model.fitted, VariogramModel):
        return model.fitted
    if isinstance(model, dict):
        try:
            return VariogramModel(
                choice(str(model["model"]), MODELS, "model"),
                float(model.get("nugget", 0.0)),
                positive_number(model["psill"], "psill"),
                positive_number(model["range"], "range"),
            )
        except KeyError as exc:
            raise problem(
                "A variogram model needs 'model', 'psill' and 'range' (and optionally 'nugget').",
                "Model variogram memerlukan 'model', 'psill', dan 'range' (dan boleh 'nugget').",
            ) from exc
    raise problem(
        "model must be the result of pm.fit_variogram, a dict, or None (fit automatically).",
        "model harus hasil pm.fit_variogram, dict, atau None (dipasang otomatis).",
    )


# --------------------------------------------------------------------------------------------------
# Kriging
# --------------------------------------------------------------------------------------------------


def _drift(x: np.ndarray, y: np.ndarray, method: str) -> np.ndarray:
    if method == "universal":
        return np.column_stack([np.ones_like(x), x, y])
    return np.ones((x.size, 1))


def _block_offsets(block: Sequence[float] | float | None) -> np.ndarray | None:
    if block is None:
        return None
    b = np.atleast_1d(np.asarray(block, dtype=float))
    if b.size == 1:
        b = np.repeat(b, 2)
    if b.size != 2 or np.any(b <= 0) or not np.all(np.isfinite(b)):
        raise problem(
            "block must be one size or (width, height), above 0.",
            "block harus satu ukuran atau (lebar, tinggi), di atas 0.",
        )
    # 4 x 4 points at the centres of a regular 4 x 4 split of the block.
    u = (np.arange(4) + 0.5) / 4 - 0.5
    gx, gy = np.meshgrid(u * b[0], u * b[1])
    return np.column_stack([gx.ravel(), gy.ravel()])


def _krige_core(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    vm: VariogramModel,
    method: str,
    mean: float | None,
    offsets: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    n = zs.size
    c = vm.covariance(_dist(xs, ys, xs, ys))
    if offsets is None:
        c0 = vm.covariance(_dist(xs, ys, nx, ny))  # n x m
        cself = np.full(nx.size, vm.sill)
    else:
        k = offsets.shape[0]
        px = (nx[:, None] + offsets[None, :, 0]).ravel()
        py = (ny[:, None] + offsets[None, :, 1]).ravel()
        c0 = vm.covariance(_dist(xs, ys, px, py)).reshape(n, nx.size, k).mean(axis=2)
        # Block averages carry no nugget (it is point-support noise), as in gstat.
        inner = vm.psill - (
            vm.gamma(_dist(offsets[:, 0], offsets[:, 1], offsets[:, 0], offsets[:, 1])) - vm.nugget
        )
        inner[np.diag_indices_from(inner)] = vm.psill
        cself = np.full(nx.size, float(inner.mean()))
    if method == "simple":
        mu = float(np.mean(zs)) if mean is None else float(mean)
        w = np.linalg.solve(c, c0)
        pred = mu + w.T @ (zs - mu)
        var = cself - np.sum(w * c0, axis=0)
        return np.asarray(pred), np.asarray(var)
    f = _drift(xs, ys, method)
    p = f.shape[1]
    a = np.zeros((n + p, n + p))
    a[:n, :n] = c
    a[:n, n:] = f
    a[n:, :n] = f.T
    if offsets is None:
        f0 = _drift(nx, ny, method).T
    else:
        cols = [_drift(nx + dx, ny + dy, method) for dx, dy in offsets]
        f0 = np.mean(cols, axis=0).T
    b = np.vstack([c0, f0])
    try:
        sol = np.linalg.solve(a, b)
    except np.linalg.LinAlgError as exc:
        raise problem(
            "The kriging equations could not be solved; two points may share the same place. Average them first.",
            "Persamaan kriging tidak dapat diselesaikan; mungkin ada dua titik di tempat yang sama. Rata-ratakan dulu.",
        ) from exc
    w = sol[:n]
    pred = w.T @ zs
    var = cself - np.sum(sol * b, axis=0)
    return np.asarray(pred), np.asarray(var)


def krige(
    data: Any,
    value: Any = None,
    new: Any = None,
    x: Any = "x",
    y: Any = "y",
    *,
    model: Any = None,
    method: str = "ordinary",
    mean: float | None = None,
    block: Sequence[float] | float | None = None,
) -> FieldReport:
    """Kriging: estimate values at new points (or blocks) from nearby measurements, with their variance.

    Parameters
    ----------
    data : DataFrame (or array of values with ``x`` and ``y`` arrays)
    value : str
        Column to estimate.
    new : DataFrame with ``x`` and ``y`` columns, rows of (x, y), or None
        Where to estimate. None makes a 40 x 40 grid over the data.
    x, y : str, default "x", "y"
    model : result of :func:`fit_variogram`, dict or None
        None fits the best of spherical, exponential and Gaussian automatically.
    method : {"ordinary", "universal", "simple"}, default "ordinary"
        "ordinary": unknown constant mean (the usual choice). "universal": the
        mean follows a straight-line trend in x and y. "simple": known mean
        (``mean=``, default the data mean).
    block : float or (width, height), optional
        Estimate block averages (for example mining blocks) instead of points.
        Each block is represented by the centres of a 4 x 4 split; block
        averages carry no nugget, as in ``gstat``.

    Returns
    -------
    FieldReport
        ``.tables["predictions"]`` with x, y, prediction, variance and sd;
        matches ``gstat::krige``.
    """
    xs, ys, zs = _xyz(data, value, x, y)
    if zs.size > MAX_POINTS:
        raise problem(
            f"Kriging here uses every point and is limited to {MAX_POINTS} points; you have {zs.size}. Use a sample.",
            f"Kriging di sini memakai semua titik dan dibatasi {MAX_POINTS} titik; Anda memiliki {zs.size}. Pakai sampel.",
        )
    method = choice(method, ("ordinary", "universal", "simple"), "method")
    vm = _model_of(model, xs, ys, zs)
    nx, ny = _new_xy(new, xs, ys, x, y)
    pred, var = _krige_core(xs, ys, zs, nx, ny, vm, method, mean, _block_offsets(block))
    var = np.maximum(var, 0.0)
    table = pd.DataFrame({"x": nx, "y": ny, "prediction": pred, "variance": var, "sd": np.sqrt(var)})

    def draw(ax: Any, **_: Any) -> None:
        sc = ax.scatter(table["x"], table["y"], c=table["prediction"], s=12, marker="s")
        ax.plot(xs, ys, "k+", ms=5, label="data")
        ax.figure.colorbar(sc, ax=ax, label="prediction")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="datalim")

    word = {
        "ordinary": ("Ordinary", "Ordinary"),
        "universal": ("Universal", "Universal"),
        "simple": ("Simple", "Simple"),
    }[method]
    what = ("blocks", "blok") if block is not None else ("points", "titik")
    return make_report(
        (f"{word[0]} kriging", f"Kriging {word[1].lower()}"),
        (
            "Estimates each new place as a weighted average of the measurements, giving more weight to close ones, and says how sure each estimate is.",
            "Menaksir setiap tempat baru sebagai rata-rata tertimbang pengukuran, dengan bobot lebih besar untuk yang dekat, dan menyatakan kepastian setiap taksiran.",
        ),
        [
            Section(
                ("Estimates", "Taksiran"),
                [
                    line(
                        "{m} {w_en} estimated from {n} measurements with a {model} variogram.",
                        "{m} {w_id} ditaksir dari {n} pengukuran dengan variogram {model}.",
                        m=nx.size,
                        w_en=what[0],
                        w_id=what[1],
                        n=zs.size,
                        model=vm.model,
                    ),
                    line(
                        "Estimates range from {lo} to {hi}. The standard deviation (sd) is larger far from the data: treat those places with care.",
                        "Taksiran berkisar dari {lo} sampai {hi}. Simpangan baku (sd) lebih besar jauh dari data: perlakukan tempat itu dengan hati-hati.",
                        lo=fmt(float(pred.min())),
                        hi=fmt(float(pred.max())),
                    ),
                ],
                table.head(10),
            ),
            Section(
                ("What to do next", "Langkah berikutnya"),
                [
                    line(
                        "Check the method with pm.cross_validate before you trust the map; draw it with .plot().",
                        "Periksa metodenya dengan pm.cross_validate sebelum memercayai peta; gambarkan dengan .plot().",
                    )
                ],
            ),
        ],
        values={
            "n": int(zs.size),
            "m": int(nx.size),
            "mean_prediction": float(pred.mean()),
            "max_sd": float(np.sqrt(var).max()),
        },
        tables={"predictions": table},
        fitted=vm,
        plotter=draw,
    )


def _idw_core(
    xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, nx: np.ndarray, ny: np.ndarray, power: float
) -> np.ndarray:
    d = _dist(nx, ny, xs, ys)
    out = np.empty(nx.size)
    for i in range(nx.size):
        hit = d[i] == 0
        if hit.any():
            out[i] = float(zs[hit].mean())
        else:
            w = d[i] ** (-power)
            out[i] = float(np.sum(w * zs) / np.sum(w))
    return out


def idw(
    data: Any,
    value: Any = None,
    new: Any = None,
    x: Any = "x",
    y: Any = "y",
    *,
    power: float = 2.0,
) -> FieldReport:
    """Inverse-distance weighting: each new place is a weighted mean of all points, weight 1/distance^power.

    Simple and fast, but it gives no uncertainty and does not learn how values
    vary in space. Matches ``gstat::idw(idp = power)``.
    """
    xs, ys, zs = _xyz(data, value, x, y)
    power = positive_number(power, "power")
    nx, ny = _new_xy(new, xs, ys, x, y)
    pred = _idw_core(xs, ys, zs, nx, ny, power)
    table = pd.DataFrame({"x": nx, "y": ny, "prediction": pred})

    def draw(ax: Any, **_: Any) -> None:
        sc = ax.scatter(table["x"], table["y"], c=table["prediction"], s=12, marker="s")
        ax.plot(xs, ys, "k+", ms=5)
        ax.figure.colorbar(sc, ax=ax, label="prediction")
        ax.set_aspect("equal", adjustable="datalim")

    return make_report(
        ("Inverse-distance weighting (IDW)", "Pembobotan jarak terbalik (IDW)"),
        (
            "Estimates each new place from all points, giving close points much more weight.",
            "Menaksir setiap tempat baru dari semua titik, dengan bobot jauh lebih besar untuk titik dekat.",
        ),
        [
            Section(
                ("Estimates", "Taksiran"),
                [
                    line(
                        "{m} places estimated from {n} points with power {p}.",
                        "{m} tempat ditaksir dari {n} titik dengan pangkat {p}.",
                        m=nx.size,
                        n=zs.size,
                        p=fmt(power, 1),
                    ),
                    line(
                        "IDW gives no uncertainty. To compare it with kriging, run pm.compare_interpolators.",
                        "IDW tidak memberi ketidakpastian. Untuk membandingkannya dengan kriging, jalankan pm.compare_interpolators.",
                    ),
                ],
                table.head(10),
            )
        ],
        values={"n": int(zs.size), "m": int(nx.size), "power": power},
        tables={"predictions": table},
        plotter=draw,
    )


def _loo(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    how: str,
    vm: VariogramModel | None,
    power: float,
    method: str,
) -> pd.DataFrame:
    if how == "kriging" and method != "simple":
        assert vm is not None  # noqa: S101
        return _loo_fast(xs, ys, zs, vm, method)
    rows = []
    for i in range(zs.size):
        m = np.ones(zs.size, bool)
        m[i] = False
        if how == "idw":
            p = float(_idw_core(xs[m], ys[m], zs[m], xs[i : i + 1], ys[i : i + 1], power)[0])
            v = float("nan")
        else:
            assert vm is not None  # noqa: S101
            pp, vv = _krige_core(xs[m], ys[m], zs[m], xs[i : i + 1], ys[i : i + 1], vm, method, None, None)
            p, v = float(pp[0]), float(max(vv[0], 0.0))
        rows.append(
            {"x": xs[i], "y": ys[i], "observed": zs[i], "predicted": p, "variance": v, "residual": zs[i] - p}
        )
    out = pd.DataFrame(rows)
    out["zscore"] = out["residual"] / np.sqrt(out["variance"])
    return out


def _loo_fast(
    xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, vm: VariogramModel, method: str
) -> pd.DataFrame:
    """Leave-one-out kriging from one inverse of the full system (Dubrule, 1983).

    With A the kriging matrix (covariances and drift) and B = A^-1, the error at point i is
    (B [z; 0])_i / B_ii and its kriging variance 1 / B_ii: the same numbers as refitting n times.
    """
    n = zs.size
    f = _drift(xs, ys, method)
    p = f.shape[1]
    a = np.zeros((n + p, n + p))
    a[:n, :n] = vm.covariance(_dist(xs, ys, xs, ys))
    a[:n, n:] = f
    a[n:, :n] = f.T
    try:
        inv = np.linalg.inv(a)
    except np.linalg.LinAlgError as exc:
        raise problem(
            "The kriging equations could not be solved; two points may share the same place. Average them first.",
            "Persamaan kriging tidak dapat diselesaikan; mungkin ada dua titik di tempat yang sama. Rata-ratakan dulu.",
        ) from exc
    d = np.diag(inv)[:n]
    resid = (inv[:n, :n] @ zs) / d
    var = np.maximum(1 / d, 0.0)
    out = pd.DataFrame(
        {"x": xs, "y": ys, "observed": zs, "predicted": zs - resid, "variance": var, "residual": resid}
    )
    out["zscore"] = out["residual"] / np.sqrt(out["variance"])
    return out


def _cv_summary(t: pd.DataFrame) -> dict[str, float]:
    r = t["residual"].to_numpy(float)
    out = {
        "mean_error": float(r.mean()),
        "rmse": float(np.sqrt(np.mean(r**2))),
        "mae": float(np.mean(np.abs(r))),
        "correlation": float(np.corrcoef(t["observed"], t["predicted"])[0, 1]),
    }
    z = t["zscore"].to_numpy(float)
    if np.all(np.isfinite(z)):
        out["mean_squared_z"] = float(np.mean(z**2))
    return out


def cross_validate(
    data: Any,
    value: Any = None,
    x: Any = "x",
    y: Any = "y",
    *,
    how: str = "kriging",
    model: Any = None,
    method: str = "ordinary",
    power: float = 2.0,
) -> FieldReport:
    """Leave-one-out check: remove each point, estimate it from the others, and compare.

    Parameters
    ----------
    how : {"kriging", "idw"}, default "kriging"
    model, method : as in :func:`krige`
    power : float, as in :func:`idw`

    Returns
    -------
    FieldReport
        ``.values``: ``mean_error`` (should be near 0), ``rmse``, ``mae``,
        ``correlation`` and, for kriging, ``mean_squared_z`` (near 1 when the
        kriging variance is honest). Matches ``gstat::krige.cv``.
    """
    xs, ys, zs = _xyz(data, value, x, y)
    how = choice(how, ("kriging", "idw"), "how")
    method = choice(method, ("ordinary", "universal", "simple"), "method")
    power = positive_number(power, "power")
    vm = _model_of(model, xs, ys, zs) if how == "kriging" else None
    t = _loo(xs, ys, zs, how, vm, power, method)
    s = _cv_summary(t)
    lines = [
        line(
            "Typical error (RMSE) = {rmse}; average error = {me} (near 0 means no bias).",
            "Galat khas (RMSE) = {rmse}; galat rata-rata = {me} (dekat 0 berarti tidak bias).",
            rmse=fmt(s["rmse"]),
            me=fmt(s["mean_error"]),
        ),
        line(
            "Measured and estimated values correlate at {r}.",
            "Nilai terukur dan taksiran berkorelasi {r}.",
            r=fmt(s["correlation"]),
        ),
    ]
    if "mean_squared_z" in s:
        msz = s["mean_squared_z"]
        honest = 0.5 <= msz <= 1.5
        lines.append(
            line(
                "Mean squared z = {z}: the kriging variance is about right."
                if honest
                else "Mean squared z = {z}: the kriging variance is {how} the real errors; refit the variogram.",
                "Rata-rata z kuadrat = {z}: varians kriging sudah sesuai."
                if honest
                else "Rata-rata z kuadrat = {z}: varians kriging {how2} galat sebenarnya; pasang ulang variogram.",
                z=fmt(msz),
                how="smaller than" if msz > 1.5 else "larger than",
                how2="lebih kecil dari" if msz > 1.5 else "lebih besar dari",
            )
        )
    return make_report(
        ("Leave-one-out cross-validation", "Validasi silang tinggalkan-satu"),
        (
            "Hides each point in turn and estimates it from the rest, to see how well the method predicts.",
            "Menyembunyikan setiap titik bergantian dan menaksirnya dari sisanya, untuk melihat seberapa baik metode memprediksi.",
        ),
        [Section(("How well it predicts", "Seberapa baik prediksinya"), lines, pd.DataFrame([s]))],
        values=s,
        tables={"cv": t, "summary": pd.DataFrame([s])},
        fitted=vm,
    )


def compare_interpolators(
    data: Any,
    value: Any = None,
    x: Any = "x",
    y: Any = "y",
    *,
    powers: Sequence[float] = (1.0, 2.0, 3.0),
    model: Any = None,
) -> FieldReport:
    """Compare ordinary kriging with IDW (several powers) by leave-one-out errors and pick the best."""
    xs, ys, zs = _xyz(data, value, x, y)
    vm = _model_of(model, xs, ys, zs)
    rows = [
        {
            "method": f"ordinary kriging ({vm.model})",
            **_cv_summary(_loo(xs, ys, zs, "kriging", vm, 2.0, "ordinary")),
        }
    ]
    for p in powers:
        rows.append(
            {
                "method": f"IDW power {fmt(float(p), 1)}",
                **_cv_summary(_loo(xs, ys, zs, "idw", None, positive_number(p, "power"), "ordinary")),
            }
        )
    t = pd.DataFrame(rows).drop(columns=["mean_squared_z"], errors="ignore")
    best = t.loc[t["rmse"].idxmin(), "method"]
    return make_report(
        ("Kriging or IDW?", "Kriging atau IDW?"),
        (
            "Runs a leave-one-out check for each method and compares the typical error.",
            "Menjalankan validasi tinggalkan-satu untuk setiap metode dan membandingkan galat khasnya.",
        ),
        [
            Section(
                ("Comparison", "Perbandingan"),
                [
                    line(
                        "Smallest typical error (RMSE): {b}.",
                        "Galat khas (RMSE) terkecil: {b}.",
                        b=best,
                    ),
                    line(
                        "If the errors are close, kriging is still useful because it also maps the uncertainty.",
                        "Jika galatnya dekat, kriging tetap berguna karena juga memetakan ketidakpastian.",
                    ),
                ],
                t,
            )
        ],
        values={"best": str(best)},
        tables={"comparison": t},
        fitted=vm,
    )


def grade_tonnage(
    grades: Any, tonnage: Any = 1.0, cutoffs: Sequence[float] | None = None, unit: str = ""
) -> FieldReport:
    """Grade-tonnage table: tonnage, mean grade and metal content above each cut-off grade.

    Parameters
    ----------
    grades : array-like
        Estimated block grades (for example from :func:`krige` with ``block=``).
    tonnage : float or array-like, default 1.0
        Tonnes per block (one number, or one per block).
    cutoffs : sequence of float, optional
        Default: 20 cut-offs from the lowest to the highest grade.
    unit : str, optional
        Grade unit, for example "g/t" or "%".
    """
    g = numbers(grades, "grades", min_n=2, drop_missing=False)
    t = np.atleast_1d(np.asarray(tonnage, dtype=float))
    if t.size == 1:
        t = np.full(g.size, float(t[0]))
    t = numbers(t, "tonnage", nonnegative=True, drop_missing=False)
    same_length(grades=g, tonnage=t)
    cuts = (
        np.linspace(g.min(), g.max(), 20, endpoint=False) if cutoffs is None else numbers(cutoffs, "cutoffs")
    )
    rows = []
    for c in np.sort(cuts):
        m = g >= c
        tons = float(t[m].sum())
        mg = float(np.sum(g[m] * t[m]) / tons) if tons > 0 else float("nan")
        rows.append(
            {
                "cutoff": float(c),
                "tonnage": tons,
                "mean_grade": mg,
                "metal": tons * mg if tons > 0 else 0.0,
                "share_of_tonnage": tons / float(t.sum()),
            }
        )
    tab = pd.DataFrame(rows)

    def draw(ax: Any, **_: Any) -> None:
        ax.plot(tab["cutoff"], tab["tonnage"], "-", label="tonnage")
        ax.set_xlabel(f"Cut-off grade {unit}".strip())
        ax.set_ylabel("Tonnage above cut-off")
        ax2 = ax.twinx()
        ax2.plot(tab["cutoff"], tab["mean_grade"], "--", color="C1", label="mean grade")
        ax2.set_ylabel("Mean grade above cut-off")

    mid = tab.iloc[len(tab) // 2]
    return make_report(
        ("Grade-tonnage curve", "Kurva kadar-tonase"),
        (
            "Shows how much material, and of what grade, is above each cut-off: the basis of a resource statement.",
            "Menunjukkan berapa banyak material, dan berapa kadarnya, di atas setiap kadar batas: dasar pernyataan sumber daya.",
        ),
        [
            Section(
                ("Table", "Tabel"),
                [
                    line(
                        "At a cut-off of {c} {u}, {pct}% of the tonnage remains, with a mean grade of {g} {u}.",
                        "Pada kadar batas {c} {u}, tersisa {pct}% tonase, dengan kadar rata-rata {g} {u}.",
                        c=fmt(mid["cutoff"]),
                        u=unit,
                        pct=fmt(100 * mid["share_of_tonnage"], 0),
                        g=fmt(mid["mean_grade"]),
                    ),
                    line(
                        "Kriged block grades are smoother than real blocks, so tonnage at high cut-offs is usually understated.",
                        "Kadar blok hasil kriging lebih halus daripada blok sebenarnya, sehingga tonase pada kadar batas tinggi biasanya terlalu kecil.",
                    ),
                ],
                tab,
            )
        ],
        values={
            "total_tonnage": float(t.sum()),
            "mean_grade": float(np.sum(g * t) / t.sum()) if t.sum() > 0 else float("nan"),
        },
        tables={"grade_tonnage": tab},
        plotter=draw,
    )
