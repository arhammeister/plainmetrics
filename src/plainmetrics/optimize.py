"""Linear programming, transportation and assignment problems (added in 0.5.0).

- :func:`linear_program` - product mix and other LP/IP models, with shadow
  prices (dual values), slack and reduced costs.
- :func:`transportation` - cheapest way to ship from sources to destinations.
- :func:`assignment` - best one-to-one matching of workers to jobs (Hungarian method).

Solved with SciPy's HiGHS solver (``scipy.optimize.linprog`` / ``milp`` and
``linear_sum_assignment``); results match R's ``lpSolve::lp``,
``lp.transport`` and ``lp.assign`` (Heizer et al., 2020, Module B and C;
Taylor, *Introduction to Management Science*, 13th ed., 2019).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize

from ._msgresult import M
from ._ops_core import OpsReport, Section, check_choice, fmt, labels, ops_report

__all__ = ["linear_program", "transportation", "assignment"]

_SENSES = {"<=": "<=", "le": "<=", ">=": ">=", "ge": ">=", "=": "=", "==": "=", "eq": "="}


def linear_program(
    objective: Sequence[float] | Mapping[str, float],
    constraints: Sequence[tuple[Sequence[float] | Mapping[str, float], str, float]],
    goal: str = "max",
    variables: Sequence[str] | None = None,
    constraint_names: Sequence[str] | None = None,
    integer: bool | Sequence[bool] = False,
    upper: Sequence[float | None] | None = None,
) -> OpsReport:
    """Solve a linear (or integer) program in one call.

    Parameters
    ----------
    objective : list or dict
        Profit (or cost) per unit of each decision variable, for example
        ``{"tables": 70, "chairs": 50}``.
    constraints : list of (coefficients, sense, right-hand side)
        For example ``([4, 3], "<=", 240)`` for 240 carpentry hours, or with a
        dict of coefficients by variable name. ``sense`` is "<=", ">=" or "=".
    goal : {"max", "min"}, default "max"
    variables : list of str, optional
        Variable names when ``objective`` is a list.
    constraint_names : list of str, optional
        Names of the constraints (for example "carpentry", "painting").
    integer : bool or list of bool, default False
        Whole-number variables. Shadow prices are only given for continuous models.
    upper : list, optional
        Upper bound for each variable (None for no bound). Every variable is at least 0.

    Returns
    -------
    OpsReport
        ``values`` has "objective", "solution" (dict) and, for continuous models,
        "shadow_prices" (extra objective per extra unit of each constraint's
        right-hand side). ``tables["constraints"]`` shows usage, slack and shadow
        prices; ``tables["variables"]`` values and reduced costs.

    Notes
    -----
    Heizer et al. (2020), Module B, Shader Electronics: maximise 7x1 + 5x2 subject
    to 4x1 + 3x2 <= 240 and 2x1 + x2 <= 100 gives x1 = 30, x2 = 40 and a profit
    of 410.
    """
    sense_goal = check_choice(goal, "goal", ("max", "min"))
    if isinstance(objective, Mapping):
        names = [str(k) for k in objective]
        c = np.array([float(v) for v in objective.values()])
    else:
        c = np.asarray(objective, dtype=float)
        names = labels(c.size, variables, "variables")
    n = c.size
    if n == 0 or not np.all(np.isfinite(c)):
        raise ValueError("objective must have at least one number per variable, all finite.")
    if not constraints:
        raise ValueError("Give at least one constraint, for example ([4, 3], '<=', 240).")
    if len(constraints) > 10_000:
        raise ValueError("Too many constraints for this tool (limit 10,000).")
    rows, senses, rhs = [], [], []
    for k, con in enumerate(constraints):
        if len(con) != 3:
            raise ValueError(f"Constraint {k + 1} must be (coefficients, sense, right-hand side).")
        coef, sense, b = con
        if isinstance(coef, Mapping):
            unknown = set(map(str, coef)) - set(names)
            if unknown:
                raise ValueError(f"Constraint {k + 1} uses unknown variables: {sorted(unknown)}.")
            row = np.array([float(coef.get(v, 0.0)) for v in names])
        else:
            row = np.asarray(coef, dtype=float)
            if row.size != n:
                raise ValueError(f"Constraint {k + 1} has {row.size} coefficients; there are {n} variables.")
        s = _SENSES.get(str(sense).strip().lower())
        if s is None:
            raise ValueError(f"Constraint {k + 1}: sense must be '<=', '>=' or '='; got {sense!r}.")
        rows.append(row)
        senses.append(s)
        rhs.append(float(b))
    A = np.vstack(rows)
    bvec = np.array(rhs)
    cnames = labels(len(rows), constraint_names, "constraint_names")
    ints = np.broadcast_to(np.asarray(integer, dtype=bool), (n,))
    ub = [None] * n if upper is None else list(upper)
    if len(ub) != n:
        raise ValueError(f"upper must have {n} entries.")
    bounds = [(0, None if u is None else float(u)) for u in ub]
    sign = -1.0 if sense_goal == "max" else 1.0
    le = [i for i, s in enumerate(senses) if s == "<="]
    ge = [i for i, s in enumerate(senses) if s == ">="]
    eq = [i for i, s in enumerate(senses) if s == "="]
    A_ub = np.vstack([A[le], -A[ge]]) if le or ge else None
    b_ub = np.concatenate([bvec[le], -bvec[ge]]) if le or ge else None
    A_eq = A[eq] if eq else None
    b_eq = bvec[eq] if eq else None
    shadow: np.ndarray | None = None
    reduced: np.ndarray | None = None
    if ints.any():
        lo = np.full(len(rows), -np.inf)
        hi = np.full(len(rows), np.inf)
        for i, s in enumerate(senses):
            if s in ("<=", "="):
                hi[i] = bvec[i]
            if s in (">=", "="):
                lo[i] = bvec[i]
        res = optimize.milp(
            sign * c,
            constraints=optimize.LinearConstraint(A, lo, hi),
            integrality=ints.astype(int),
            bounds=optimize.Bounds(
                [b[0] for b in bounds], [np.inf if b[1] is None else b[1] for b in bounds]
            ),
        )
        ok, x = res.status == 0, res.x
    else:
        res = optimize.linprog(
            sign * c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs"
        )
        ok, x = res.status == 0, res.x
        if ok:
            shadow = np.zeros(len(rows))
            marg_ub = res.ineqlin.marginals if A_ub is not None else np.array([])
            # Shadow price = change in the objective per extra unit of the right-hand side (as lpSolve's duals).
            for j, i in enumerate(le):
                shadow[i] = sign * marg_ub[j]
            for j, i in enumerate(ge):
                shadow[i] = -sign * marg_ub[len(le) + j]
            for j, i in enumerate(eq):
                shadow[i] = sign * res.eqlin.marginals[j]
            reduced = sign * res.lower.marginals
    if not ok:
        status = getattr(res, "status", -1)
        why = {
            2: (
                "no solution satisfies every constraint (the problem is infeasible)",
                "tidak ada solusi yang memenuhi semua batasan (infeasible)",
            ),
            3: (
                "the objective can grow without limit (unbounded): a constraint is missing",
                "fungsi tujuan bisa membesar tanpa batas (unbounded): ada batasan yang hilang",
            ),
        }.get(status, ("the solver could not finish", "solver tidak dapat menyelesaikan"))
        raise ValueError(f"No optimal solution: {why[0]}. Check the constraints and their directions.")
    x = np.asarray(x, dtype=float)
    x = np.where(np.abs(x) < 1e-9, 0.0, x)
    obj = float(c @ x)
    used = A @ x
    slack = np.where(np.array(senses) == ">=", used - bvec, bvec - used)
    cons = pd.DataFrame(
        {
            "constraint": cnames,
            "used": used,
            "sense": senses,
            "limit": bvec,
            "slack": np.where(np.abs(slack) < 1e-9, 0.0, slack),
        }
    )
    if shadow is not None:
        cons["shadow_price"] = np.where(np.abs(shadow) < 1e-12, 0.0, shadow)
    var = pd.DataFrame({"variable": names, "value": x, "objective_coef": c})
    if reduced is not None:
        var["reduced_cost"] = np.where(np.abs(reduced) < 1e-12, 0.0, reduced)
    binding = cons.loc[cons["slack"].abs() < 1e-9, "constraint"].tolist()
    lines = [
        M(
            "Best plan: {plan}; {goal} = {obj}.",
            "Rencana terbaik: {plan}; {goal} = {obj}.",
            plan=", ".join(f"{v} = {fmt(val, 3)}" for v, val in zip(names, x, strict=True)),
            goal=M("maximum", "maksimum") if sense_goal == "max" else M("minimum", "minimum"),
            obj=fmt(obj, 3),
        ),
        M(
            "Binding constraints (fully used): {b}.",
            "Batasan yang mengikat (terpakai penuh): {b}.",
            b=", ".join(binding) or "-",
        ),
    ]
    if shadow is not None:
        best_i = int(np.argmax(np.abs(shadow)))
        if abs(shadow[best_i]) > 1e-12:
            lines.append(
                M(
                    "One more unit of {k} would change the objective by {v} (its shadow price); constraints with slack are worth 0.",
                    "Tambahan satu unit {k} akan mengubah nilai tujuan sebesar {v} (shadow price); batasan yang masih longgar bernilai 0.",
                    k=cnames[best_i],
                    v=fmt(float(shadow[best_i]), 3),
                )
            )
    else:
        lines.append(
            M(
                "Whole-number model: shadow prices do not apply. Solve without integer=... to see them for the relaxed model.",
                "Model bilangan bulat: shadow price tidak berlaku. Selesaikan tanpa integer=... untuk melihatnya pada model relaksasi.",
            )
        )
    return ops_report(
        method=("Linear programming", "Pemrograman linear"),
        about=(
            "Finds the best plan (most profit or least cost) that stays within every limit on resources.",
            "Mencari rencana terbaik (laba terbesar atau biaya terkecil) yang tetap dalam setiap batas sumber daya.",
        ),
        sections=[
            Section(
                ("Solution", "Solusi"),
                list(lines),
                table=var,
                table_id_columns={
                    "variable": "variabel",
                    "value": "nilai",
                    "objective_coef": "koef_tujuan",
                    "reduced_cost": "biaya_tereduksi",
                },
                digits=4,
            ),
            Section(
                ("Constraints", "Batasan"),
                [],
                table=cons,
                table_id_columns={
                    "constraint": "batasan",
                    "used": "terpakai",
                    "sense": "arah",
                    "limit": "batas",
                    "slack": "slack",
                },
                digits=4,
            ),
        ],
        values={
            "objective": obj,
            "solution": dict(zip(names, x.tolist(), strict=True)),
            "shadow_prices": None
            if shadow is None
            else dict(zip(cnames, cons["shadow_price"].tolist(), strict=True)),
            "binding": binding,
        },
        tables={"variables": var, "constraints": cons},
    )


def transportation(
    costs: Any,
    supply: Sequence[float],
    demand: Sequence[float],
    sources: Sequence[Any] | None = None,
    destinations: Sequence[Any] | None = None,
) -> OpsReport:
    """Transportation problem: the cheapest shipping plan from sources to destinations.

    Parameters
    ----------
    costs : 2-D list or DataFrame
        Cost to ship one unit from each source (row) to each destination (column).
    supply, demand : list
        Units available at each source and needed at each destination. If they
        differ, a dummy destination or source with zero cost takes up the gap.

    Notes
    -----
    Heizer et al. (2020), Module C, Arizona Plumbing: the optimal cost is
    $3,900 (matches ``lpSolve::lp.transport``).
    """
    if isinstance(costs, pd.DataFrame):
        sources = list(costs.index) if sources is None else sources
        destinations = list(costs.columns) if destinations is None else destinations
        costs = costs.to_numpy()
    C = np.asarray(costs, dtype=float)
    s = np.asarray(supply, dtype=float)
    d = np.asarray(demand, dtype=float)
    if C.ndim != 2 or C.shape != (s.size, d.size):
        raise ValueError(f"costs must be a table of {s.size} sources x {d.size} destinations.")
    if not (np.all(np.isfinite(C)) and np.all(s >= 0) and np.all(d >= 0)):
        raise ValueError("Costs must be numbers and supply and demand cannot be negative.")
    src = labels(s.size, sources, "sources")
    dst = labels(d.size, destinations, "destinations")
    note = None
    if s.sum() > d.sum() + 1e-9:
        C = np.column_stack([C, np.zeros(s.size)])
        d = np.append(d, s.sum() - d.sum())
        dst = [*dst, "(unused supply)"]
        note = M(
            "Supply is larger than demand; the extra stays at the sources (shown as 'unused supply').",
            "Pasokan lebih besar dari permintaan; kelebihannya tetap di sumber (ditampilkan sebagai 'unused supply').",
        )
    elif d.sum() > s.sum() + 1e-9:
        C = np.vstack([C, np.zeros(d.size)])
        s = np.append(s, d.sum() - s.sum())
        src = [*src, "(unmet demand)"]
        note = M(
            "Demand is larger than supply; the shortfall is shown as 'unmet demand'.",
            "Permintaan lebih besar dari pasokan; kekurangannya ditampilkan sebagai 'unmet demand'.",
        )
    m, n = C.shape
    A_eq = []
    for i in range(m):
        row = np.zeros(m * n)
        row[i * n : (i + 1) * n] = 1
        A_eq.append(row)
    for j in range(n):
        row = np.zeros(m * n)
        row[j::n] = 1
        A_eq.append(row)
    res = optimize.linprog(
        C.ravel(), A_eq=np.array(A_eq), b_eq=np.concatenate([s, d]), bounds=(0, None), method="highs"
    )
    if res.status != 0:
        raise ValueError("The transportation problem could not be solved; check supply and demand.")
    X = np.round(res.x.reshape(m, n), 9)
    plan = pd.DataFrame(X, index=src, columns=dst)
    total = float((C * X).sum())
    lines = [M("Lowest total shipping cost: {t}.", "Biaya pengiriman total terendah: {t}.", t=fmt(total, 2))]
    routes = [
        M("{a} -> {b}: {q} units.", "{a} -> {b}: {q} unit.", a=src[i], b=dst[j], q=fmt(X[i, j], 2))
        for i in range(m)
        for j in range(n)
        if X[i, j] > 1e-9
    ]
    lines += routes[:20]
    if note is not None:
        lines.append(note)
    return ops_report(
        method=("Transportation problem", "Masalah transportasi"),
        about=(
            "Finds how much to ship on each route so every destination gets what it needs at the lowest cost.",
            "Mencari berapa banyak dikirim di setiap rute agar setiap tujuan mendapat kebutuhannya dengan biaya terendah.",
        ),
        sections=[Section(("Shipping plan", "Rencana pengiriman"), list(lines), table=plan, digits=2)],
        values={"total_cost": total, "plan": plan.to_dict()},
        tables={"plan": plan},
    )


def assignment(
    costs: Any,
    goal: str = "min",
    workers: Sequence[Any] | None = None,
    jobs: Sequence[Any] | None = None,
) -> OpsReport:
    """Assignment problem: give each worker (or machine) one job at the lowest total cost or highest total value.

    Uses the Hungarian method (``scipy.optimize.linear_sum_assignment``).
    A non-square table leaves some workers or jobs unassigned.
    """
    if isinstance(costs, pd.DataFrame):
        workers = list(costs.index) if workers is None else workers
        jobs = list(costs.columns) if jobs is None else jobs
        costs = costs.to_numpy()
    C = np.asarray(costs, dtype=float)
    if C.ndim != 2 or min(C.shape) < 1 or not np.all(np.isfinite(C)):
        raise ValueError("costs must be a table of numbers: one row per worker, one column per job.")
    how = check_choice(goal, "goal", ("min", "max"))
    wk = labels(C.shape[0], workers, "workers")
    jb = labels(C.shape[1], jobs, "jobs")
    r, cidx = optimize.linear_sum_assignment(C, maximize=how == "max")
    pairs = pd.DataFrame({"worker": [wk[i] for i in r], "job": [jb[j] for j in cidx], "cost": C[r, cidx]})
    total = float(C[r, cidx].sum())
    lines = [
        M(
            "Best assignment, total {goal} {t}: {pairs}.",
            "Penugasan terbaik, total {goal} {t}: {pairs}.",
            goal=M("cost", "biaya") if how == "min" else M("value", "nilai"),
            t=fmt(total, 2),
            pairs=", ".join(f"{a} -> {b}" for a, b in zip(pairs["worker"], pairs["job"], strict=True)),
        )
    ]
    return ops_report(
        method=("Assignment problem (Hungarian method)", "Masalah penugasan (metode Hungaria)"),
        about=(
            "Matches each worker or machine to one job so the total cost is lowest (or the total value highest).",
            "Memasangkan setiap pekerja atau mesin ke satu pekerjaan agar total biaya terendah (atau total nilai tertinggi).",
        ),
        sections=[
            Section(
                ("Assignment", "Penugasan"),
                list(lines),
                table=pairs,
                table_id_columns={"worker": "pekerja", "job": "pekerjaan", "cost": "biaya"},
                digits=2,
            )
        ],
        values={"total": total, "assignment": dict(zip(pairs["worker"], pairs["job"], strict=True))},
        tables={"assignment": pairs},
    )
