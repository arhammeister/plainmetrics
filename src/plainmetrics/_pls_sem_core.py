"""Numbers behind :func:`plainmetrics.pls_sem`: model syntax, the PLS algorithm and the bootstrap.

The algorithm follows R seminr 2.6.0 (``estimate_pls`` with ``composite()``
constructs, Ray, Danks & Calero Valdez, 2022) and the PLS-SEM primer of
Hair, Hult, Ringle and Sarstedt (2022), so the numbers agree with seminr to
about 1e-10 on the same data.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

_NAME = re.compile(r"^[A-Za-z_.][A-Za-z0-9_.]*$")


@dataclass
class Spec:
    """A parsed PLS-SEM model."""

    #: construct names in the order they are used
    constructs: list[str]
    #: indicators (column names) of each construct
    items: dict[str, list[str]]
    #: "A" (reflective, correlation weights) or "B" (formative, regression weights)
    modes: dict[str, str]
    #: structural paths as (from, to)
    paths: list[tuple[str, str]]
    #: constructs defined in the measurement model but in no path
    unused: list[str] = field(default_factory=list)
    #: higher-order constructs: name -> its lower-order constructs (whose scores are its items)
    hoc: dict[str, list[str]] = field(default_factory=dict)
    #: indicators and modes of the lower-order constructs of the higher-order constructs
    loc_items: dict[str, list[str]] = field(default_factory=dict)
    loc_modes: dict[str, str] = field(default_factory=dict)
    #: interaction terms (moderation): name "A*B" -> (independent variable A, moderator B)
    interactions: dict[str, tuple[str, str]] = field(default_factory=dict)

    @property
    def all_items(self) -> list[str]:
        return [i for c in self.constructs for i in self.items[c]]

    def without(self, path: tuple[str, str]) -> Spec:
        """The same model without one path (constructs left in no path are dropped)."""
        paths = [p for p in self.paths if p != path]
        used = {c for p in paths for c in p}
        cons = [c for c in self.constructs if c in used]
        return Spec(
            constructs=cons,
            items={c: self.items[c] for c in cons},
            modes={c: self.modes[c] for c in cons},
            paths=paths,
            hoc={h: locs for h, locs in self.hoc.items() if h in cons},
            loc_items=self.loc_items,
            loc_modes=self.loc_modes,
            interactions={k: v for k, v in self.interactions.items() if k in cons},
        )

    def without_interactions(self) -> Spec:
        """The model without its interaction terms: the first stage of the two-stage approach."""
        paths = [p for p in self.paths if p[0] not in self.interactions]
        used = {c for p in paths for c in p}
        cons = [c for c in self.constructs if c in used]
        return Spec(
            constructs=cons,
            items={c: self.items[c] for c in cons},
            modes={c: self.modes[c] for c in cons},
            paths=paths,
        )

    def first_stage(self) -> Spec:
        """The first stage of the disjoint two-stage approach for higher-order constructs.

        Each higher-order construct is replaced by its lower-order
        constructs: its antecedents point to every lower-order construct and
        every lower-order construct points to its outcomes (seminr
        ``prepare_higher_order_model``; Sarstedt et al., 2019).
        """
        paths = list(self.paths)
        for h, locs in self.hoc.items():
            ante = [a for a, b in paths if b == h]
            if ante:
                paths += [(a, loc) for a in ante for loc in locs]
                paths = [p for p in paths if p[1] != h]
            outs = [b for a, b in paths if a == h]
            if outs:
                paths += [(loc, b) for loc in locs for b in outs]
                paths = [p for p in paths if p[0] != h]
        seen: set[tuple[str, str]] = set()
        clean = []
        for pth in paths:
            if pth not in seen and pth[0] not in self.hoc and pth[1] not in self.hoc:
                seen.add(pth)
                clean.append(pth)
        used = {c for pth in clean for c in pth}
        order = [c for c in self.constructs if c not in self.hoc]
        for locs in self.hoc.values():
            order += [loc for loc in locs if loc not in order]
        cons = [c for c in order if c in used]
        items = {
            c: (self.items[c] if c in self.items and c not in self.hoc else self.loc_items[c]) for c in cons
        }
        modes = {
            c: (self.modes[c] if c in self.modes and c not in self.hoc else self.loc_modes[c]) for c in cons
        }
        return Spec(constructs=cons, items=items, modes=modes, paths=clean)


# ---------------------------------------------------------------------------------------------------
# Model syntax
# ---------------------------------------------------------------------------------------------------

_MODE_WORDS = {
    "a": "A",
    "reflective": "A",
    "mode_a": "A",
    "composite_a": "A",
    "b": "B",
    "formative": "B",
    "mode_b": "B",
    "composite_b": "B",
}


def _check_name(name: str, what: str, line: str) -> str:
    name = name.strip()
    if not name or not _NAME.match(name):
        raise ValueError(
            f"Could not read the {what} {name!r} in {line.strip()!r}. Names may use letters, digits, '_' "
            "and '.', and must not start with a digit."
        )
    return name


def _split_plus(text: str, what: str, line: str) -> list[str]:
    parts = [p.strip() for p in text.split("+")]
    if any(not p for p in parts):
        raise ValueError(f"There is an empty name (two '+' in a row or a '+' at an end) in {line.strip()!r}.")
    return [_check_name(p, what, line) for p in parts]


def interaction_name(term: str, line: str) -> str:
    """'A:B' or 'A*B' as the canonical interaction name 'A*B'; other names are checked and returned."""
    term = term.strip()
    for sep in (":", "*"):
        if sep in term:
            parts = [x.strip() for x in term.split(sep)]
            if len(parts) != 2:
                raise ValueError(
                    f"Only two-way interactions such as 'A:B' are supported, not {term!r} in {line.strip()!r}."
                )
            a = _check_name(parts[0], "construct name", line)
            b = _check_name(parts[1], "construct name", line)
            if a == b:
                raise ValueError(f"An interaction needs two different constructs, not {term!r}.")
            return f"{a}*{b}"
    return _check_name(term, "construct name", line)


def _split_terms(text: str, line: str) -> list[str]:
    parts = [p.strip() for p in text.split("+")]
    if any(not p for p in parts):
        raise ValueError(f"There is an empty name (two '+' in a row or a '+' at an end) in {line.strip()!r}.")
    return [interaction_name(p, line) for p in parts]


def _lines(text: str) -> list[str]:
    out = []
    for raw in text.replace(";", "\n").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def parse_text(text: str) -> tuple[dict[str, tuple[str, list[str]]], list[tuple[str, str]]]:
    """Read lavaan-like lines into a measurement dict and a list of paths.

    ``Image =~ IMAG1 + IMAG2`` is a reflective (mode A) construct,
    ``Quality <~ q1 + q2`` a formative (mode B) one, and
    ``Satisfaction ~ Image + Expectation`` a set of structural paths.
    """
    measurement: dict[str, tuple[str, list[str]]] = {}
    paths: list[tuple[str, str]] = []
    for line in _lines(text):
        if "=~" in line or "<~" in line:
            op = "=~" if "=~" in line else "<~"
            lhs, rhs = line.split(op, 1)
            if "=~" in rhs or "<~" in rhs or "~" in rhs:
                raise ValueError(f"Only one '=~' or '<~' may appear on a line: {line!r}.")
            name = _check_name(lhs, "construct name", line)
            items = _split_plus(rhs, "indicator", line)
            if name in measurement:
                raise ValueError(f"The construct {name!r} is defined twice in the measurement model.")
            measurement[name] = ("A" if op == "=~" else "B", items)
        elif "~" in line:
            lhs, rhs = line.split("~", 1)
            if "~" in rhs:
                raise ValueError(f"Only one '~' may appear on a structural line: {line!r}.")
            if ":" in lhs or "*" in lhs:
                raise ValueError(
                    f"The interaction term {lhs.strip()} can only be a predictor, not an outcome."
                )
            outcome = _check_name(lhs, "construct name", line)
            for pred in _split_terms(rhs, line):
                paths.append((pred, outcome))
        else:
            raise ValueError(
                f"Could not read the line {line!r}. Use 'Construct =~ item1 + item2' (reflective), "
                "'Construct <~ item1 + item2' (formative) or 'Outcome ~ Predictor1 + Predictor2' (paths)."
            )
    return measurement, paths


def _measurement_from(obj: Any) -> tuple[dict[str, tuple[str, list[str]]], list[tuple[str, str]]]:
    if isinstance(obj, str):
        return parse_text(obj)
    if isinstance(obj, dict):
        out: dict[str, tuple[str, list[str]]] = {}
        for name, value in obj.items():
            name = _check_name(str(name), "construct name", str(name))
            if isinstance(value, str):
                items, mode = [value], "A"
            elif isinstance(value, dict):
                if "items" not in value:
                    raise ValueError(
                        f"The entry for {name!r} needs an 'items' list, for example "
                        "{'items': ['q1', 'q2'], 'mode': 'B'}."
                    )
                items = [value["items"]] if isinstance(value["items"], str) else list(value["items"])
                mode_word = str(value.get("mode", "A")).strip().lower()
                if mode_word not in _MODE_WORDS:
                    raise ValueError(
                        f"Unknown mode {value.get('mode')!r} for {name!r}. Use 'A' (reflective) or 'B' (formative)."
                    )
                mode = _MODE_WORDS[mode_word]
            elif isinstance(value, (list, tuple)):
                items, mode = [str(v) for v in value], "A"
            else:
                raise TypeError(
                    f"The measurement entry for {name!r} should be a list of column names or a dict with "
                    "'items' and 'mode'."
                )
            if not items:
                raise ValueError(f"The construct {name!r} has no indicators.")
            out[name] = (mode, [str(i) for i in items])
        return out, []
    raise TypeError(
        "measurement should be a string such as 'Image =~ IMAG1 + IMAG2' or a dict such as "
        "{'Image': ['IMAG1', 'IMAG2']}."
    )


def _structural_from(obj: Any) -> list[tuple[str, str]]:
    if obj is None:
        return []
    if isinstance(obj, str):
        meas, paths = parse_text(obj)
        if meas:
            raise ValueError(
                "The structural model should hold only '~' lines; put '=~' and '<~' lines in measurement."
            )
        return paths
    if isinstance(obj, dict):
        out = []
        for outcome, preds in obj.items():
            preds_list = [preds] if isinstance(preds, str) else list(preds)
            for p in preds_list:
                out.append((interaction_name(str(p), str(p)), str(outcome)))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for pair in obj:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(
                    "A list of paths should hold (from, to) pairs, such as [('Image', 'Satisfaction')]."
                )
            out.append((interaction_name(str(pair[0]), str(pair[0])), str(pair[1])))
        return out
    raise TypeError(
        "structural should be a string such as 'Satisfaction ~ Image + Expectation', a dict "
        "{'Satisfaction': ['Image', 'Expectation']} or a list of (from, to) pairs."
    )


def _has_cycle(constructs: list[str], paths: list[tuple[str, str]]) -> bool:
    succ: dict[str, list[str]] = {c: [] for c in constructs}
    for a, b in paths:
        succ[a].append(b)
    state: dict[str, int] = {}

    def visit(c: str) -> bool:
        state[c] = 1
        for d in succ[c]:
            if state.get(d) == 1 or (d not in state and visit(d)):
                return True
        state[c] = 2
        return False

    return any(c not in state and visit(c) for c in constructs)


def build_spec(measurement: Any, structural: Any, columns: list[str]) -> Spec:
    """Check a model against the data and return a :class:`Spec`."""
    meas, paths_in_meas = _measurement_from(measurement)
    paths = paths_in_meas + _structural_from(structural)
    if not meas:
        raise ValueError("The measurement model is empty. Add lines such as 'Image =~ IMAG1 + IMAG2'.")
    if not paths:
        raise ValueError(
            "There are no structural paths. PLS-SEM needs at least one, such as 'Satisfaction ~ Image', "
            "either in structural= or as '~' lines in the measurement text."
        )
    seen: set[tuple[str, str]] = set()
    clean: list[tuple[str, str]] = []
    for a, b in paths:
        if a == b:
            raise ValueError(f"The path {a} -> {b} points a construct at itself.")
        if (a, b) in seen:
            continue
        seen.add((a, b))
        clean.append((a, b))
    interactions: dict[str, tuple[str, str]] = {}
    for a, b in clean:
        if "*" in b:
            raise ValueError(f"The interaction term {b} can only be a predictor, not an outcome.")
        if "*" in a:
            iv, mod = a.split("*")
            for c in (iv, mod):
                if c not in meas:
                    raise ValueError(
                        f"The interaction {a} uses {c}, which the measurement model does not define. "
                        f"Defined constructs: {', '.join(meas)}."
                    )
            interactions[a] = (iv, mod)
    in_paths = [c for p in clean for c in p if c not in interactions]
    unknown = sorted({c for c in in_paths if c not in meas})
    if unknown:
        raise ValueError(
            f"The structural model uses {', '.join(unknown)}, which the measurement model does not define. "
            f"Defined constructs: {', '.join(meas)}."
        )
    used = [c for c in meas if c in set(in_paths)]
    for name, (iv, mod) in interactions.items():
        for c in (iv, mod):
            if not any(c in pth for pth in clean if name not in pth):
                raise ValueError(
                    f"{c} is part of the interaction {name} but has no path of its own. Add it to the structural "
                    f"model too, usually as a predictor of the same outcome (the two-stage approach estimates it "
                    "first)."
                )
        if f"{name}_intxn" in columns:
            raise ValueError(f"The data already has a column {name}_intxn; rename it.")
    hoc: dict[str, list[str]] = {}
    for c in used:
        inner = [i for i in meas[c][1] if i in meas]
        if inner and len(inner) < len(meas[c][1]):
            raise ValueError(
                f"{c} mixes constructs ({', '.join(inner)}) and columns as its items. A higher-order construct "
                "must be built from constructs only, for example 'Perception =~ Quality + Value'."
            )
        if inner:
            if len(inner) < 2:
                raise ValueError(f"The higher-order construct {c} needs at least two lower-order constructs.")
            nested = [i for i in inner if any(j in meas for j in meas[i][1])]
            if nested:
                raise ValueError(
                    f"{c} is built from {', '.join(nested)}, which is itself higher-order; only two levels are supported."
                )
            clash = [i for i in inner if i in columns]
            if clash:
                raise ValueError(
                    f"The lower-order construct name(s) {', '.join(clash)} are also column names in the data. Rename "
                    "the construct(s), because their scores become the items of the higher-order construct."
                )
            in_model = [i for i in inner if i in set(in_paths)]
            if in_model:
                raise ValueError(
                    f"{', '.join(in_model)} appear in the structural model, but they are lower-order constructs of "
                    f"{c}. Put the paths on {c} instead."
                )
            hoc[c] = inner
    locs = {i for v in hoc.values() for i in v}
    if hoc and interactions:
        raise ValueError(
            "A model with both higher-order constructs and interaction terms is not supported yet; estimate the "
            "higher-order construct first and use its scores."
        )
    unused = [c for c in meas if c not in set(in_paths) and c not in locs]
    if _has_cycle(used + list(interactions), clean):
        raise ValueError(
            "The structural model has a loop (a construct affects itself through other constructs). "
            "PLS-SEM here needs a recursive model: remove one path of the loop."
        )
    owner: dict[str, str] = {}
    for c in [*[u for u in used if u not in hoc], *[loc for v in hoc.values() for loc in v]]:
        for item in meas[c][1]:
            if item in owner:
                where = "twice" if owner[item] == c else f"in both {owner[item]} and {c}"
                raise ValueError(
                    f"The indicator {item!r} is used {where}. Each column may measure one construct only "
                    "(for a higher-order construct, list its lower-order constructs: 'HOC =~ LOC1 + LOC2')."
                )
            owner[item] = c
    missing = [i for i in owner if i not in columns]
    if missing:
        raise KeyError(
            f"These indicators are not columns of the data: {', '.join(missing)}. "
            f"Columns in the data: {', '.join(map(str, columns))}."
        )
    items = {c: list(meas[c][1]) for c in used}
    modes = {c: ("A" if len(meas[c][1]) == 1 else meas[c][0]) for c in used}
    for name in interactions:
        items[name] = [f"{name}_intxn"]
        modes[name] = "A"
    return Spec(
        constructs=used + list(interactions),
        items=items,
        modes=modes,
        paths=clean,
        unused=unused,
        interactions=interactions,
        hoc=hoc,
        loc_items={loc: list(meas[loc][1]) for v in hoc.values() for loc in v},
        loc_modes={loc: ("A" if len(meas[loc][1]) == 1 else meas[loc][0]) for v in hoc.values() for loc in v},
    )


# ---------------------------------------------------------------------------------------------------
# The PLS algorithm (seminr simplePLS)
# ---------------------------------------------------------------------------------------------------


class PLSError(ValueError):
    """The model cannot be estimated on these data."""


def standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    centered = x - mean
    sd = np.sqrt((centered * centered).sum(axis=0) / max(1, x.shape[0] - 1))
    if np.any(sd == 0):
        raise PLSError("zero variance")
    return centered / sd, mean, sd


@dataclass
class Layout:
    """Index arrays for a :class:`Spec`."""

    spec: Spec
    blocks: list[np.ndarray]
    mask: np.ndarray  # items x constructs, 1 where an item belongs to a construct
    adj: np.ndarray  # constructs x constructs, adj[i, j] = 1 for a path i -> j
    endogenous: list[int]
    preds: dict[int, np.ndarray]

    @classmethod
    def of(cls, spec: Spec) -> Layout:
        cons = spec.constructs
        idx = {c: k for k, c in enumerate(cons)}
        blocks = []
        start = 0
        mask = np.zeros((len(spec.all_items), len(cons)))
        for k, c in enumerate(cons):
            n_items = len(spec.items[c])
            blocks.append(np.arange(start, start + n_items))
            mask[start : start + n_items, k] = 1.0
            start += n_items
        adj = np.zeros((len(cons), len(cons)))
        for a, b in spec.paths:
            adj[idx[a], idx[b]] = 1.0
        endogenous = [j for j in range(len(cons)) if adj[:, j].any()]
        preds = {j: np.flatnonzero(adj[:, j]) for j in endogenous}
        return cls(spec=spec, blocks=blocks, mask=mask, adj=adj, endogenous=endogenous, preds=preds)


@dataclass
class Fit:
    weights: np.ndarray
    loadings: np.ndarray
    scores: np.ndarray
    paths: np.ndarray
    r2: np.ndarray  # per construct, NaN for exogenous
    iterations: int
    converged: bool
    z: np.ndarray  # standardized data
    mean: np.ndarray
    sd: np.ndarray


def _corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.T @ b) / (a.shape[0] - 1)


def estimate(
    x: np.ndarray, lay: Layout, scheme: str, max_iter: int, tol: float, score_scale: np.ndarray | None = None
) -> Fit:
    """One run of the PLS algorithm on raw data ``x`` (items in ``lay`` order).

    ``score_scale`` multiplies the final construct scores before loadings and
    paths are computed; seminr's ``adjust_interaction`` uses it to give an
    interaction term the standard deviation of its product indicator.
    """
    z, mean, sd = standardize(x)
    n = z.shape[0]
    m = lay.mask.shape[1]
    modes = [lay.spec.modes[c] for c in lay.spec.constructs]
    w = lay.mask.copy()
    adj = lay.adj
    both = adj + adj.T
    block_inv: dict[int, np.ndarray] = {}
    for k, blk in enumerate(lay.blocks):
        if modes[k] == "B" and len(blk) > 1:
            rb = _corr(z[:, blk], z[:, blk])
            try:
                block_inv[k] = np.linalg.inv(rb)
            except np.linalg.LinAlgError as err:
                raise PLSError("singular formative block") from err
    iterations = 0
    converged = False
    for step in range(max_iter + 1):
        iterations = step
        y = z @ w
        y, _, _ = standardize(y)
        r = _corr(y, y)
        if scheme == "path":
            inner = r * adj.T
            for j in lay.endogenous:
                p = lay.preds[j]
                xp = y[:, p]
                inner[p, j] = np.linalg.solve(xp.T @ xp, xp.T @ y[:, j])
        elif scheme == "factor":
            inner = r * both
        else:  # centroid
            inner = np.sign(r) * both
        proxy = y @ inner
        proxy, _, _ = standardize(proxy)
        last = w
        w = np.zeros_like(last)
        for k, blk in enumerate(lay.blocks):
            cov = (z[:, blk].T @ proxy[:, k]) / (n - 1)
            if k in block_inv:
                cov = block_inv[k] @ cov
            w[blk, k] = cov
        s = np.sqrt(((z @ w) ** 2).sum(axis=0) / max(1, n - 1))
        if np.any(s == 0):  # pragma: no cover - defensive: a proxy with no variation
            raise PLSError("zero weights")
        w = w / s
        diff = float(np.abs(w - last).sum())
        if diff < tol:
            converged = True
            break
    scores = z @ w
    if score_scale is not None:
        scores = scores * score_scale
    loadings = _corr(z, scores) * lay.mask
    paths = np.zeros((m, m))
    r2 = np.full(m, np.nan)
    for j in lay.endogenous:
        p = lay.preds[j]
        xp = scores[:, p]
        xty = xp.T @ scores[:, j]
        coef = np.linalg.solve(xp.T @ xp, xty)
        paths[p, j] = coef
        r2[j] = float(coef @ xty) / (n - 1)
    return Fit(
        weights=w,
        loadings=loadings,
        scores=scores,
        paths=paths,
        r2=r2,
        iterations=iterations,
        converged=converged,
        z=z,
        mean=mean,
        sd=sd,
    )


def total_effects(paths: np.ndarray) -> np.ndarray:
    """All direct plus indirect effects: B + B^2 + B^3 + ... (seminr total_effects)."""
    m = paths.shape[0]
    return np.linalg.solve(np.eye(m) - paths, np.eye(m)) - np.eye(m)


def htmt(z: np.ndarray, lay: Layout) -> np.ndarray:
    """HTMT matrix (lower triangle filled, NaN elsewhere), with absolute correlations as seminr does."""
    c = np.abs(_corr(z, z))
    m = len(lay.blocks)
    within = np.ones(m)
    for k, blk in enumerate(lay.blocks):
        if len(blk) > 1:
            sub = c[np.ix_(blk, blk)]
            iu = np.triu_indices(len(blk), 1)
            within[k] = float(sub[iu].mean())
    out = np.full((m, m), np.nan)
    for i in range(m):
        for j in range(i):
            hetero = float(c[np.ix_(lay.blocks[i], lay.blocks[j])].mean())
            out[i, j] = hetero / np.sqrt(within[i] * within[j])
    return out


def item_vifs(z: np.ndarray, lay: Layout) -> np.ndarray:
    """VIF of each indicator among the other indicators of its construct (1 for single items)."""
    out = np.ones(z.shape[1])
    for blk in lay.blocks:
        if len(blk) > 1:
            rb = _corr(z[:, blk], z[:, blk])
            out[blk] = np.diag(np.linalg.pinv(rb))
    return out


def impute(x: np.ndarray) -> np.ndarray:
    """Replace missing values by the column mean (seminr mean_replacement)."""
    if not np.isnan(x).any():
        return x
    out = x.copy()
    means = np.nanmean(out, axis=0)
    rows, cols = np.nonzero(np.isnan(out))
    out[rows, cols] = means[cols]
    return out


def simple_paths(lay: Layout) -> list[list[int]]:
    """Every chain of two or more paths through the structural model (specific indirect effects)."""
    m = lay.adj.shape[0]
    succ = [list(np.flatnonzero(lay.adj[i])) for i in range(m)]
    found: list[list[int]] = []

    def walk(chain: list[int]) -> None:
        for nxt in succ[chain[-1]]:
            new = [*chain, int(nxt)]
            if len(new) >= 3:
                found.append(new)
            walk(new)

    for start in range(m):
        walk([start])
    return found


@dataclass
class Boot:
    """Bootstrap draws (only resamples that could be estimated)."""

    paths: np.ndarray  # B x m x m
    loadings: np.ndarray  # B x p x m
    weights: np.ndarray  # B x p x m
    htmt: np.ndarray  # B x m x m
    total: np.ndarray  # B x m x m
    requested: int
    failed: int
    seed: int | None


def run_model(
    x: np.ndarray, cols: list[str], spec: Spec, scheme: str, max_iter: int, tol: float
) -> tuple[Fit, np.ndarray, Fit | None]:
    """Estimate ``spec`` on data whose columns are ``cols``.

    With higher-order constructs this runs the disjoint two-stage approach:
    the first stage gives the scores of the lower-order constructs, which
    become the items of the higher-order constructs in the second stage
    (seminr ``higher_composite(..., method = two_stage)``). Returns the
    (second-stage) fit, the data it used and the first-stage fit (or None).
    """
    if spec.interactions:
        base = spec.without_interactions()
        x1 = x[:, [cols.index(i) for i in base.all_items]]
        fit1 = estimate(x1, Layout.of(base), scheme, max_iter, tol)
        products = {
            f"{name}_intxn": fit1.scores[:, base.constructs.index(iv)]
            * fit1.scores[:, base.constructs.index(mod)]
            for name, (iv, mod) in spec.interactions.items()
        }
        x2 = np.column_stack(
            [products[i] if i in products else x1[:, base.all_items.index(i)] for i in spec.all_items]
        )
        scale = np.ones(len(spec.constructs))
        for name in spec.interactions:
            scale[spec.constructs.index(name)] = float(np.std(products[f"{name}_intxn"], ddof=1))
        return estimate(x2, Layout.of(spec), scheme, max_iter, tol, scale), x2, fit1
    if not spec.hoc:
        x2 = x[:, [cols.index(i) for i in spec.all_items]]
        return estimate(x2, Layout.of(spec), scheme, max_iter, tol), x2, None
    first = spec.first_stage()
    x1 = x[:, [cols.index(i) for i in first.all_items]]
    fit1 = estimate(x1, Layout.of(first), scheme, max_iter, tol)
    locs = {loc for v in spec.hoc.values() for loc in v}
    parts = []
    for item in spec.all_items:
        if item in locs:
            parts.append(fit1.scores[:, first.constructs.index(item)])
        else:
            parts.append(x1[:, first.all_items.index(item)])
    x2 = np.column_stack(parts)
    return estimate(x2, Layout.of(spec), scheme, max_iter, tol), x2, fit1


def bootstrap(
    x_raw: np.ndarray,
    lay: Layout,
    fit_fn: Callable[[np.ndarray], Fit],
    n_boot: int,
    seed: int | None,
) -> Boot:
    """Resample rows with replacement and refit the model each time (``fit_fn``).

    Missing values (when ``missing="mean"``) are filled in within each
    resample, as seminr's ``bootstrap_model`` does.
    """
    rng = np.random.default_rng(seed)
    n = x_raw.shape[0]
    keep_p, keep_l, keep_w, keep_h, keep_t = [], [], [], [], []
    failed = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb = impute(x_raw[idx])
        try:
            with np.errstate(all="raise"):
                fit = fit_fn(xb)
                h = htmt(fit.z, lay)
        except (PLSError, np.linalg.LinAlgError, FloatingPointError):
            failed += 1
            continue
        keep_p.append(fit.paths)
        keep_l.append(fit.loadings)
        keep_w.append(fit.weights)
        keep_h.append(h)
        keep_t.append(total_effects(fit.paths))
    if len(keep_p) < 2:
        raise PLSError(
            f"Only {len(keep_p)} of {n_boot} bootstrap resamples could be estimated, too few to work with. "
            "Check for indicators with almost no variation or with very few answers."
        )
    return Boot(
        paths=np.array(keep_p),
        loadings=np.array(keep_l),
        weights=np.array(keep_w),
        htmt=np.array(keep_h),
        total=np.array(keep_t),
        requested=n_boot,
        failed=failed,
        seed=seed,
    )


def boot_summary(original: float, draws: np.ndarray, ci: float) -> dict[str, float]:
    """Bootstrap mean, SD, t, two p-values and the percentile interval of one estimate.

    ``t`` is the estimate divided by the bootstrap SD (seminr, SmartPLS);
    ``p`` is two-sided from ``t`` with the normal curve, the basis of the
    1.65 / 1.96 / 2.57 critical values in Hair et al. (2022); ``p_boot``
    is seminr's percentile p-value, 2 * min(share <= 0, share > 0).
    """
    from scipy import stats

    draws = draws[np.isfinite(draws)]
    sd = float(np.std(draws, ddof=1)) if draws.size > 1 else float("nan")
    t = original / sd if sd > 0 else float("nan")
    lo, hi = np.quantile(draws, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {
        "boot_mean": float(np.mean(draws)),
        "se": sd,
        "t": t,
        "p": float(2 * stats.norm.sf(abs(t))) if np.isfinite(t) else float("nan"),
        "p_boot": float(2 * min(np.mean(draws <= 0), np.mean(draws > 0))),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def frame_numeric(data: pd.DataFrame, items: list[str]) -> np.ndarray:
    """The indicator columns as a float array, with a clear error for text columns."""
    bad = [
        c
        for c in items
        if not pd.api.types.is_numeric_dtype(data[c]) and not pd.api.types.is_bool_dtype(data[c])
    ]
    if bad:
        raise TypeError(
            f"These indicators are not numbers: {', '.join(bad)}. PLS-SEM needs numeric answers (for "
            "example 1-7 Likert scores); convert or recode them first."
        )
    return data[items].to_numpy(dtype=float)


# ---------------------------------------------------------------------------------------------------
# PLSpredict (Shmueli et al., 2016; 2019), as seminr predict_pls()
# ---------------------------------------------------------------------------------------------------


def r_cut_folds(n: int, k: int) -> np.ndarray:
    """Fold number (0-based) of positions 1..n, as R's ``cut(seq(1, n), breaks = k, labels = FALSE)``."""
    pos = np.arange(1, n + 1, dtype=float)
    if k == 1:
        return np.zeros(n, dtype=int)
    breaks = np.linspace(1.0, float(n), k + 1)
    dx = float(n - 1)
    breaks[0] -= dx / 1000
    breaks[-1] += dx / 1000
    # right-closed intervals (b[i-1], b[i]]
    return np.searchsorted(breaks, pos, side="left") - 1


def causal_order(lay: Layout) -> list[int]:
    """Endogenous constructs in an order where every antecedent comes first."""
    done = {j for j in range(lay.adj.shape[0]) if j not in lay.preds}
    order: list[int] = []
    todo = list(lay.endogenous)
    while todo:
        for j in todo:
            if all(int(p) in done for p in lay.preds[j]):
                order.append(j)
                done.add(j)
                todo.remove(j)
                break
    return order


@dataclass
class Prediction:
    """Out-of-sample predictions of the endogenous indicators."""

    items: list[str]
    actual: np.ndarray
    pls: np.ndarray
    lm: np.ndarray
    naive: np.ndarray
    folds: int
    repeats: int


def plspredict(
    x: np.ndarray,
    lay: Layout,
    scheme: str,
    max_iter: int,
    tol: float,
    folds: int | None,
    repeats: int,
    seed: int | None,
    technique: str = "DA",
) -> Prediction:
    """k-fold cross-validated predictions of the endogenous indicators by PLS and by a linear model.

    ``technique="DA"`` (seminr's default ``predict_DA``) predicts each
    endogenous construct from the scores of its direct antecedents;
    ``"EA"`` (``predict_EA``) from the exogenous constructs only, chained
    through the model. The LM benchmark regresses the indicators of each
    endogenous construct on the indicators of the same antecedents (DA) or
    of all exogenous constructs (EA). ``folds=None`` is leave-one-out.
    The naive benchmark is the training-sample mean of each indicator, used
    for Q2_predict (Shmueli et al., 2019).
    """
    n = x.shape[0]
    spec = lay.spec
    exo = [j for j in range(lay.adj.shape[0]) if j not in lay.preds]
    endo_items = [int(i) for j in lay.endogenous for i in lay.blocks[j]]
    order = causal_order(lay)
    k = n if folds is None else folds
    reps = 1 if folds is None else repeats
    rng = np.random.default_rng(seed)
    pls_all = np.zeros((reps, n, len(endo_items)))
    lm_all = np.zeros_like(pls_all)
    naive_all = np.zeros_like(pls_all)
    fold_of_pos = r_cut_folds(n, k)
    lm_cols: dict[int, np.ndarray] = {}
    for j in lay.endogenous:
        src = lay.preds[j] if technique == "DA" else np.array(exo)
        lm_cols[j] = np.concatenate([lay.blocks[int(c)] for c in src])
    for r in range(reps):
        rows = np.arange(n) if folds is None else rng.permutation(n)
        for f in range(k):
            test = rows[fold_of_pos == f]
            train = np.setdiff1d(np.arange(n), test)
            fit = estimate(x[train], lay, scheme, max_iter, tol)
            z_test = (x[test] - fit.mean) / fit.sd
            s = z_test @ fit.weights
            pred = s.copy()
            if technique == "DA":
                for j in lay.endogenous:
                    p = lay.preds[j]
                    pred[:, j] = s[:, p] @ fit.paths[p, j]
            else:
                for j in order:
                    p = lay.preds[j]
                    pred[:, j] = pred[:, p] @ fit.paths[p, j]
            item_z = pred @ fit.loadings.T
            item_pred = item_z * fit.sd + fit.mean
            pls_all[r, test] = item_pred[:, endo_items]
            for j in lay.endogenous:
                cols = lm_cols[j]
                xt = np.column_stack([np.ones(len(train)), x[np.ix_(train, cols)]])
                xs = np.column_stack([np.ones(len(test)), x[np.ix_(test, cols)]])
                beta, *_ = np.linalg.lstsq(xt, x[np.ix_(train, lay.blocks[j])], rcond=None)
                pos = [endo_items.index(int(i)) for i in lay.blocks[j]]
                lm_all[r][np.ix_(test, pos)] = xs @ beta
            naive_all[r, test] = x[np.ix_(train, endo_items)].mean(axis=0)
    items = [spec.all_items[i] for i in endo_items]
    return Prediction(
        items=items,
        actual=x[:, endo_items],
        pls=pls_all.mean(axis=0),
        lm=lm_all.mean(axis=0),
        naive=naive_all.mean(axis=0),
        folds=k,
        repeats=reps,
    )
