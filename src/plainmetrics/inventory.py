"""Inventory management: how much to order and when (added in 0.5.0).

- :func:`eoq` - economic order quantity, orders per year, total cost and reorder point.
- :func:`eoq_discounts` - EOQ with quantity discounts (all-units price breaks).
- :func:`production_order_quantity` - POQ, when stock arrives gradually from production.
- :func:`safety_stock` - safety stock and reorder point for a service level, with
  uncertain demand and/or lead time.
- :func:`order_up_to` - periodic review (R, S) order-up-to level.
- :func:`newsvendor` - one-time order of a perishable or seasonal item.
- :func:`abc_analysis` - ABC (by annual value) and XYZ (by demand variability) classes.
- :func:`risk_pooling` - safety stock saved by pooling stock in one warehouse.
- :func:`bullwhip` - how much order swings grow along the supply chain.

Formulas follow Heizer, Render & Munson, *Operations Management* (13th ed.,
2020), ch. 12, Chopra & Meindl, *Supply Chain Management* (7th ed., 2019),
ch. 11-13, and Silver, Pyke & Thomas (2017); the tests reproduce the
textbooks' worked examples.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._msgresult import M
from ._ops_core import OpsReport, Section, fmt, labels, numbers, ops_report, positive, probability

__all__ = [
    "eoq",
    "eoq_discounts",
    "production_order_quantity",
    "safety_stock",
    "order_up_to",
    "newsvendor",
    "abc_analysis",
    "risk_pooling",
    "bullwhip",
]


def _days(working_days: float | None) -> float | None:
    return None if working_days is None else positive(working_days, "working_days")


def eoq(
    demand: float,
    order_cost: float,
    holding_cost: float,
    unit_cost: float | None = None,
    lead_time_days: float | None = None,
    working_days: float = 250,
) -> OpsReport:
    """Economic order quantity: the order size that makes ordering plus holding cost smallest.

    Parameters
    ----------
    demand : float
        Demand per year (units).
    order_cost : float
        Cost of placing one order (setup cost).
    holding_cost : float
        Cost of holding one unit for a year.
    unit_cost : float, optional
        Price per unit, to add purchase cost to the total.
    lead_time_days : float, optional
        Days between ordering and delivery, for the reorder point.
    working_days : float, default 250
        Working days per year.

    Notes
    -----
    Q* = sqrt(2 D S / H); orders per year D / Q*; total cost (D / Q) S + (Q / 2) H
    (+ P D); reorder point d L with d = D / working days (Heizer et al., 2020,
    eq. 12-1 to 12-6). Heizer's example: D = 1,000, S = 10, H = 0.50 gives
    Q* = 200 and 5 orders a year.
    """
    D = positive(demand, "demand")
    S = positive(order_cost, "order_cost")
    H = positive(holding_cost, "holding_cost")
    days = positive(working_days, "working_days")
    q = float(np.sqrt(2 * D * S / H))
    n = D / q
    cycle = days / n
    ordering = D / q * S
    holding = q / 2 * H
    total = ordering + holding + (0.0 if unit_cost is None else positive(unit_cost, "unit_cost") * D)
    rop = None
    if lead_time_days is not None:
        rop = D / days * positive(lead_time_days, "lead_time_days", allow_zero=True)
    lines = [
        M(
            "Order {q} units at a time: about {n} orders a year, one every {t} working days.",
            "Pesan {q} unit setiap kali: sekitar {n} kali pesan per tahun, satu kali setiap {t} hari kerja.",
            q=fmt(q, 1),
            n=fmt(n, 2),
            t=fmt(cycle, 1),
        ),
        M(
            "Yearly ordering cost {o} and holding cost {h} are equal at this quantity; total cost {tc}.",
            "Biaya pesan tahunan {o} dan biaya simpan {h} sama besar pada jumlah ini; total biaya {tc}.",
            o=fmt(ordering, 2),
            h=fmt(holding, 2),
            tc=fmt(total, 2),
        ),
    ]
    if rop is not None:
        lines.append(
            M(
                "Reorder when stock falls to {r} units (demand during the lead time). Add safety stock with pm.safety_stock().",
                "Pesan ulang saat stok turun ke {r} unit (permintaan selama lead time). Tambahkan safety stock dengan pm.safety_stock().",
                r=fmt(rop, 1),
            )
        )
    lines.append(
        M(
            "The total cost curve is flat near the EOQ: ordering 10% more or less raises cost by only about 0.5%.",
            "Kurva total biaya datar di sekitar EOQ: memesan 10% lebih banyak atau lebih sedikit hanya menaikkan biaya sekitar 0,5%.",
        )
    )
    return ops_report(
        method=("Economic order quantity (EOQ)", "Economic order quantity (EOQ)"),
        about=(
            "Finds the order size that balances the cost of ordering often against the cost of holding stock.",
            "Mencari jumlah pesanan yang menyeimbangkan biaya sering memesan dengan biaya menyimpan stok.",
        ),
        sections=[Section(("Order quantity", "Jumlah pesanan"), list(lines))],
        values={
            "eoq": q,
            "orders_per_year": n,
            "days_between_orders": cycle,
            "ordering_cost": ordering,
            "holding_cost": holding,
            "total_cost": total,
            "reorder_point": rop,
        },
    )


def eoq_discounts(
    demand: float,
    order_cost: float,
    holding_rate: float,
    price_breaks: Sequence[tuple[float, float]],
) -> OpsReport:
    """EOQ with quantity discounts (all-units price breaks).

    Parameters
    ----------
    demand : float
        Demand per year.
    order_cost : float
        Cost per order.
    holding_rate : float
        Yearly holding cost as a share of the unit price (0.20 for 20%).
    price_breaks : list of (minimum quantity, price)
        For example ``[(0, 5.00), (1000, 4.80), (2000, 4.75)]``.

    Notes
    -----
    For each price, Q = sqrt(2 D S / (I P)), raised to the smallest quantity
    that earns that price; the quantity with the lowest total cost
    (D / Q) S + (Q / 2) I P + P D wins (Heizer et al., 2020, Example 7:
    the best order is 1,000 units at a total of $24,725).
    """
    D = positive(demand, "demand")
    S = positive(order_cost, "order_cost")
    rate = probability(holding_rate, "holding_rate")
    if not price_breaks:
        raise ValueError("Give at least one price break, for example [(0, 5.00), (1000, 4.80)].")
    breaks = sorted(
        (positive(q, "minimum quantity", allow_zero=True), positive(p, "price")) for q, p in price_breaks
    )
    rows = []
    for i, (qmin, price) in enumerate(breaks):
        qmax = breaks[i + 1][0] if i + 1 < len(breaks) else np.inf
        q_star = float(np.sqrt(2 * D * S / (rate * price)))
        # Raise the EOQ to the band's minimum; an EOQ above the band means a cheaper band covers it.
        q = np.nan if q_star >= qmax else max(q_star, qmin)
        cost = np.nan if np.isnan(q) else D / q * S + q / 2 * rate * price + price * D
        rows.append(
            {"min_quantity": qmin, "price": price, "eoq": q_star, "order_quantity": q, "total_cost": cost}
        )
    tab = pd.DataFrame(rows)
    best = tab.loc[tab["total_cost"].idxmin()]
    lines = [
        M(
            "Best: order {q} units at {p} each, for a total yearly cost of {c}.",
            "Terbaik: pesan {q} unit dengan harga {p} per unit, total biaya tahunan {c}.",
            q=fmt(float(best["order_quantity"]), 1),
            p=fmt(float(best["price"]), 2),
            c=fmt(float(best["total_cost"]), 2),
        ),
        M(
            "Each row's EOQ is raised to the smallest quantity that earns its price; rows whose EOQ is too large for their band are skipped.",
            "EOQ tiap baris dinaikkan ke jumlah terkecil yang mendapat harganya; baris yang EOQ-nya terlalu besar untuk rentangnya dilewati.",
        ),
    ]
    return ops_report(
        method=("EOQ with quantity discounts", "EOQ dengan diskon kuantitas"),
        about=(
            "Checks whether a bigger order is worth it to get a lower price.",
            "Memeriksa apakah pesanan lebih besar layak demi harga yang lebih murah.",
        ),
        sections=[
            Section(
                ("Price breaks", "Tingkat harga"),
                list(lines),
                table=tab,
                table_id_columns={
                    "min_quantity": "jumlah_min",
                    "price": "harga",
                    "order_quantity": "jumlah_pesan",
                    "total_cost": "total_biaya",
                },
                digits=2,
            )
        ],
        values={
            "order_quantity": float(best["order_quantity"]),
            "price": float(best["price"]),
            "total_cost": float(best["total_cost"]),
        },
        tables={"price_breaks": tab},
    )


def production_order_quantity(
    demand: float, setup_cost: float, holding_cost: float, production_rate: float, demand_rate: float
) -> OpsReport:
    """Production order quantity (POQ): the batch size when stock builds up while it is produced.

    Parameters
    ----------
    demand : float
        Demand per year.
    setup_cost, holding_cost : float
        Cost per setup and holding cost per unit per year.
    production_rate, demand_rate : float
        Daily production rate p and daily demand rate d (p > d).

    Notes
    -----
    Q* = sqrt(2 D S / (H (1 - d / p))); maximum stock Q (1 - d / p)
    (Heizer et al., 2020, eq. 12-7: D = 1,000, S = 10, H = 0.50, p = 8, d = 4
    gives Q* = 282.8).
    """
    D = positive(demand, "demand")
    S = positive(setup_cost, "setup_cost")
    H = positive(holding_cost, "holding_cost")
    p = positive(production_rate, "production_rate")
    d = positive(demand_rate, "demand_rate")
    if d >= p:
        raise ValueError("production_rate must be greater than demand_rate, or stock never builds up.")
    q = float(np.sqrt(2 * D * S / (H * (1 - d / p))))
    imax = q * (1 - d / p)
    total = D / q * S + imax / 2 * H
    lines = [
        M(
            "Produce {q} units per run; stock peaks at {m} units. Yearly setup plus holding cost {c}.",
            "Produksi {q} unit per batch; stok tertinggi {m} unit. Biaya setup ditambah simpan per tahun {c}.",
            q=fmt(q, 1),
            m=fmt(imax, 1),
            c=fmt(total, 2),
        )
    ]
    return ops_report(
        method=("Production order quantity (POQ)", "Production order quantity (POQ)"),
        about=(
            "The best batch size when items are made and used at the same time.",
            "Ukuran batch terbaik bila barang dibuat dan dipakai pada saat yang sama.",
        ),
        sections=[Section(("Batch size", "Ukuran batch"), list(lines))],
        values={"poq": q, "max_inventory": imax, "total_cost": total, "runs_per_year": D / q},
    )


def safety_stock(
    daily_demand: float,
    lead_time: float,
    service_level: float = 0.95,
    demand_sd: float = 0.0,
    lead_time_sd: float = 0.0,
) -> OpsReport:
    """Safety stock and reorder point for a target service level (chance of no stock-out per cycle).

    Parameters
    ----------
    daily_demand : float
        Average demand per period (day or week).
    lead_time : float
        Average lead time in the same periods.
    service_level : float, default 0.95
        Chance of not running out during a lead time.
    demand_sd : float, default 0
        Standard deviation of demand per period.
    lead_time_sd : float, default 0
        Standard deviation of the lead time.

    Notes
    -----
    sigma during lead time = sqrt(L sigma_d^2 + d^2 sigma_L^2); safety stock
    = z sigma; reorder point = d L + safety stock (Heizer et al., 2020,
    eq. 12-14 to 12-16; Chopra & Meindl, 2019, eq. 12.13).
    """
    d = positive(daily_demand, "daily_demand", allow_zero=True)
    L = positive(lead_time, "lead_time", allow_zero=True)
    sl = probability(service_level, "service_level")
    sd = positive(demand_sd, "demand_sd", allow_zero=True)
    sdl = positive(lead_time_sd, "lead_time_sd", allow_zero=True)
    sigma = float(np.sqrt(L * sd**2 + d**2 * sdl**2))
    if sigma == 0:
        raise ValueError(
            "Give demand_sd and/or lead_time_sd: with no uncertainty there is no need for safety stock."
        )
    z = float(stats.norm.ppf(sl))
    ss = z * sigma
    rop = d * L + ss
    lines = [
        M(
            "Keep {ss} units of safety stock (z = {z} for a {sl}% service level).",
            "Simpan {ss} unit safety stock (z = {z} untuk tingkat layanan {sl}%).",
            ss=fmt(ss, 1),
            z=fmt(z, 3),
            sl=fmt(100 * sl, 1),
        ),
        M(
            "Reorder when stock falls to {r} units: {dl} expected lead-time demand plus the safety stock.",
            "Pesan ulang saat stok turun ke {r} unit: {dl} perkiraan permintaan selama lead time ditambah safety stock.",
            r=fmt(rop, 1),
            dl=fmt(d * L, 1),
        ),
        M(
            "Raising the service level costs more and more stock: going from 95% to 99% needs {x}x the safety stock.",
            "Menaikkan tingkat layanan butuh stok yang makin banyak: dari 95% ke 99% butuh {x} kali safety stock.",
            x=fmt(float(stats.norm.ppf(0.99) / stats.norm.ppf(0.95)), 2),
        ),
    ]
    return ops_report(
        method=("Safety stock and reorder point", "Safety stock dan titik pesan ulang"),
        about=(
            "Extra stock that protects against running out when demand or delivery time varies.",
            "Stok tambahan yang melindungi dari kehabisan saat permintaan atau waktu pengiriman berubah-ubah.",
        ),
        sections=[Section(("Safety stock", "Safety stock"), list(lines))],
        values={"safety_stock": ss, "reorder_point": rop, "z": z, "sigma_lead_time": sigma},
    )


def order_up_to(
    demand_per_period: float,
    demand_sd: float,
    review_period: float,
    lead_time: float,
    service_level: float = 0.95,
    on_hand: float | None = None,
) -> OpsReport:
    """Periodic review (R, S) policy: every R periods, order up to level S.

    Notes
    -----
    S = d (R + L) + z sigma_d sqrt(R + L) (Heizer et al., 2020, eq. 12-18;
    Silver, Pyke & Thomas, 2017, ch. 6). With ``on_hand`` the order today is
    S - on_hand.
    """
    d = positive(demand_per_period, "demand_per_period", allow_zero=True)
    sd = positive(demand_sd, "demand_sd", allow_zero=True)
    R = positive(review_period, "review_period")
    L = positive(lead_time, "lead_time", allow_zero=True)
    z = float(stats.norm.ppf(probability(service_level, "service_level")))
    ss = z * sd * float(np.sqrt(R + L))
    S = d * (R + L) + ss
    order = None if on_hand is None else max(0.0, S - float(on_hand))
    lines = [
        M(
            "Every {R} periods, order enough to bring stock up to {S} units (safety stock {ss}).",
            "Setiap {R} periode, pesan secukupnya agar stok naik sampai {S} unit (safety stock {ss}).",
            R=fmt(R, 1),
            S=fmt(S, 1),
            ss=fmt(ss, 1),
        )
    ]
    if order is not None:
        lines.append(M("Order {q} units now.", "Pesan {q} unit sekarang.", q=fmt(order, 1)))
    return ops_report(
        method=("Periodic review (order-up-to) policy", "Kebijakan tinjauan berkala (order-up-to)"),
        about=(
            "For stock that is checked on a fixed schedule, how high to fill it each time.",
            "Untuk stok yang diperiksa dengan jadwal tetap, setinggi apa stok diisi setiap kali.",
        ),
        sections=[Section(("Order-up-to level", "Tingkat order-up-to"), list(lines))],
        values={"order_up_to": S, "safety_stock": ss, "order_now": order},
    )


def newsvendor(
    price: float,
    cost: float,
    salvage: float = 0.0,
    mean: float | None = None,
    sd: float | None = None,
    demand: Any = None,
) -> OpsReport:
    """Newsvendor: how many to order once for a season, a day or an event.

    Parameters
    ----------
    price, cost, salvage : float
        Selling price, purchase cost and value of each leftover unit.
    mean, sd : float, optional
        Normal demand.
    demand : list, optional
        Past demand values (an empirical distribution), instead of mean and sd.

    Notes
    -----
    Underage cost Cu = price - cost, overage cost Co = cost - salvage; the best
    quantity is the critical-ratio quantile Cu / (Cu + Co) of demand (Chopra &
    Meindl, 2019, sec. 13.3). Expected sales and leftovers use the normal loss
    function, or the empirical demand values.
    """
    p = positive(price, "price")
    c = positive(cost, "cost")
    s = positive(salvage, "salvage", allow_zero=True)
    if not s < c < p:
        raise ValueError("Need salvage < cost < price, or there is no trade-off to optimise.")
    cu, co = p - c, c - s
    cr = cu / (cu + co)
    if demand is not None:
        dem = numbers(demand, "demand", min_size=2, nonnegative=True)
        q = float(np.quantile(dem, cr, method="inverted_cdf"))
        sales = float(np.minimum(dem, q).mean())
        mu = float(dem.mean())
    else:
        if mean is None or sd is None:
            raise ValueError("Give mean=... and sd=... for normal demand, or demand=[...] with past values.")
        mu = positive(mean, "mean")
        sig = positive(sd, "sd")
        z = float(stats.norm.ppf(cr))
        q = mu + z * sig
        loss = sig * float(stats.norm.pdf(z) - z * stats.norm.sf(z))
        sales = mu - loss
    left = q - sales
    profit = p * sales + s * left - c * q
    lines = [
        M(
            "Order {q} units. Critical ratio {cr}: the cost of having too few ({cu}) against too many ({co}) per unit.",
            "Pesan {q} unit. Rasio kritis {cr}: biaya kekurangan ({cu}) dibanding kelebihan ({co}) per unit.",
            q=fmt(q, 1),
            cr=fmt(cr, 3),
            cu=fmt(cu, 2),
            co=fmt(co, 2),
        ),
        M(
            "Expected sales {sa}, expected leftovers {le}, expected profit {pr}.",
            "Perkiraan penjualan {sa}, perkiraan sisa {le}, perkiraan laba {pr}.",
            sa=fmt(sales, 1),
            le=fmt(left, 1),
            pr=fmt(profit, 2),
        ),
        M(
            "{more} than average demand ({mu}) because running short costs {more2} than a leftover.",
            "{more} dari rata-rata permintaan ({mu}) karena kekurangan lebih {more2} daripada kelebihan.",
            more=M("Order more", "Pesan lebih banyak") if q >= mu else M("Order less", "Pesan lebih sedikit"),
            mu=fmt(mu, 1),
            more2=M("more", "mahal") if q >= mu else M("less", "murah"),
        ),
    ]
    return ops_report(
        method=("Newsvendor model", "Model newsvendor"),
        about=(
            "The best one-time order when leftovers lose value and lost sales lose profit.",
            "Pesanan sekali terbaik bila sisa barang kehilangan nilai dan penjualan yang hilang mengurangi laba.",
        ),
        sections=[Section(("Order quantity", "Jumlah pesanan"), list(lines))],
        values={
            "order_quantity": q,
            "critical_ratio": cr,
            "expected_sales": sales,
            "expected_leftover": left,
            "expected_profit": profit,
        },
    )


def abc_analysis(
    annual_value: Any = None,
    names: Sequence[Any] | None = None,
    cutoffs: tuple[float, float] = (0.80, 0.95),
    demand: pd.DataFrame | None = None,
    xyz_cutoffs: tuple[float, float] = (0.5, 1.0),
    unit_cost: Any = None,
) -> OpsReport:
    """ABC classes by yearly value, and XYZ classes by demand variability.

    Parameters
    ----------
    annual_value : dict, Series or list, optional
        Yearly value used (demand x unit cost) of each item.
    names : list, optional
        Item names for a plain list.
    cutoffs : (float, float), default (0.80, 0.95)
        Cumulative value shares that end class A and class B.
    demand : DataFrame, optional
        Demand per period, one column per item (rows are periods). Gives XYZ
        classes from the coefficient of variation; with ``unit_cost`` it also
        gives the yearly value for ABC.
    xyz_cutoffs : (float, float), default (0.5, 1.0)
        Coefficient of variation that ends X (steady) and Y (variable).
    unit_cost : dict, Series or list, optional
        Unit cost of each item in ``demand``.
    """
    cv = None
    if demand is not None:
        if not isinstance(demand, pd.DataFrame):
            raise TypeError("demand must be a DataFrame with one column per item.")
        dem = demand.apply(pd.to_numeric, errors="coerce")
        if dem.isna().any().any():
            raise ValueError("demand has missing or non-numeric cells.")
        mean = dem.mean()
        cv = (dem.std(ddof=1) / mean.replace(0, np.nan)).fillna(np.inf)
        if annual_value is None:
            if unit_cost is None:
                raise ValueError("Give unit_cost=... with demand=..., or give annual_value=... directly.")
            uc = (
                pd.Series(unit_cost, index=dem.columns)
                if not isinstance(unit_cost, dict)
                else pd.Series(unit_cost)
            )
            annual_value = dem.sum() * uc.reindex(dem.columns).astype(float)
    if annual_value is None:
        raise ValueError("Give annual_value=... (yearly usage value of each item).")
    if isinstance(annual_value, dict):
        names, annual_value = list(annual_value.keys()), list(annual_value.values())
    elif isinstance(annual_value, pd.Series):
        names, annual_value = list(annual_value.index), annual_value.to_numpy()
    v = numbers(annual_value, "annual_value", nonnegative=True, min_size=2)
    nm = labels(v.size, names, "names")
    a_cut, b_cut = (float(c) for c in cutoffs)
    if not 0 < a_cut < b_cut < 1:
        raise ValueError("cutoffs must be two shares in increasing order, for example (0.80, 0.95).")
    order = np.argsort(-v, kind="stable")
    tab = pd.DataFrame({"item": [nm[i] for i in order], "annual_value": v[order]})
    total = v.sum()
    if total == 0:
        raise ValueError("All values are zero.")
    tab["share"] = tab["annual_value"] / total
    tab["cumulative_share"] = tab["share"].cumsum()
    prev = tab["cumulative_share"].shift(fill_value=0.0)
    tab["abc"] = np.where(prev < a_cut - 1e-12, "A", np.where(prev < b_cut - 1e-12, "B", "C"))
    if cv is not None:
        x_cut, y_cut = (float(c) for c in xyz_cutoffs)
        cvs = cv.reindex(tab["item"]).to_numpy(dtype=float)
        tab["cv"] = cvs
        tab["xyz"] = np.where(cvs <= x_cut, "X", np.where(cvs <= y_cut, "Y", "Z"))
    counts = tab["abc"].value_counts().reindex(["A", "B", "C"], fill_value=0)
    shares = tab.groupby("abc")["share"].sum().reindex(["A", "B", "C"], fill_value=0)
    lines = [
        M(
            "Class A: {na} items ({pa}% of items) carry {va}% of the value. Watch these closely: count them often and order carefully.",
            "Kelas A: {na} barang ({pa}% dari barang) membawa {va}% nilai. Awasi ketat: hitung sering dan pesan dengan cermat.",
            na=int(counts["A"]),
            pa=fmt(100 * counts["A"] / v.size, 1),
            va=fmt(100 * shares["A"], 1),
        ),
        M(
            "Class B: {nb} items, {vb}% of the value. Class C: {nc} items, {vc}% of the value; simple rules are enough.",
            "Kelas B: {nb} barang, {vb}% nilai. Kelas C: {nc} barang, {vc}% nilai; aturan sederhana sudah cukup.",
            nb=int(counts["B"]),
            vb=fmt(100 * shares["B"], 1),
            nc=int(counts["C"]),
            vc=fmt(100 * shares["C"], 1),
        ),
    ]
    if cv is not None:
        lines.append(
            M(
                "XYZ: X items have steady demand (forecast well), Y items vary, Z items are erratic (keep a buffer or make to order).",
                "XYZ: barang X permintaannya stabil (mudah diramal), Y bervariasi, Z tidak menentu (siapkan penyangga atau buat sesuai pesanan).",
            )
        )
    return ops_report(
        method=("ABC analysis", "Analisis ABC"),
        about=(
            "Sorts items by how much money they tie up, so attention goes where it matters most.",
            "Mengurutkan barang menurut besar uang yang tertanam, agar perhatian diberikan pada yang paling penting.",
        ),
        sections=[
            Section(
                ("Classes", "Kelas"),
                list(lines),
                table=tab,
                table_id_columns={
                    "item": "barang",
                    "annual_value": "nilai_tahunan",
                    "share": "porsi",
                    "cumulative_share": "porsi_kumulatif",
                    "abc": "kelas",
                },
                digits=3,
            )
        ],
        values={
            "classes": dict(zip(tab["item"], tab["abc"], strict=True)),
            "count": counts.to_dict(),
            "value_share": shares.to_dict(),
        },
        tables={"abc": tab},
    )


def risk_pooling(
    demand_sds: Any, lead_time: float = 1.0, service_level: float = 0.95, correlation: float = 0.0
) -> OpsReport:
    """Safety stock saved by serving several regions from one central stock (risk pooling).

    Notes
    -----
    Separate stocks need z sqrt(L) sum(sigma_i); one pooled stock needs
    z sqrt(L) sqrt(sum sigma_i^2 + 2 rho sum_{i<j} sigma_i sigma_j) (Chopra &
    Meindl, 2019, sec. 12.4).
    """
    s = numbers(demand_sds, "demand_sds", min_size=2, nonnegative=True)
    L = positive(lead_time, "lead_time")
    rho = float(correlation)
    if not -1 <= rho <= 1:
        raise ValueError("correlation must be between -1 and 1.")
    z = float(stats.norm.ppf(probability(service_level, "service_level")))
    separate = z * np.sqrt(L) * float(s.sum())
    var = float((s**2).sum() + rho * (s.sum() ** 2 - (s**2).sum()))
    pooled = z * np.sqrt(L) * float(np.sqrt(max(var, 0.0)))
    saved = separate - pooled
    lines = [
        M(
            "Separate stocks need {a} units of safety stock; one pooled stock needs {b}: {s} fewer ({p}% less).",
            "Stok terpisah butuh {a} unit safety stock; satu stok gabungan butuh {b}: berkurang {s} ({p}% lebih sedikit).",
            a=fmt(separate, 1),
            b=fmt(pooled, 1),
            s=fmt(saved, 1),
            p=fmt(100 * saved / separate if separate else 0.0, 1),
        ),
        M(
            "The saving shrinks as regional demands move together (higher correlation).",
            "Penghematan mengecil bila permintaan antarwilayah bergerak bersama (korelasi lebih tinggi).",
        ),
    ]
    return ops_report(
        method=("Risk pooling", "Risk pooling (penggabungan risiko)"),
        about=(
            "Compares safety stock kept in many local warehouses with one central warehouse.",
            "Membandingkan safety stock di banyak gudang lokal dengan satu gudang pusat.",
        ),
        sections=[Section(("Safety stock", "Safety stock"), list(lines))],
        values={"separate_safety_stock": separate, "pooled_safety_stock": pooled, "saving": saved},
    )


def bullwhip(demand: Any, orders: Any) -> OpsReport:
    """Bullwhip ratio: how much more orders swing than the demand behind them.

    Ratio = variance of orders / variance of demand; above 1 means swings grow
    up the supply chain (Lee, Padmanabhan & Whang, 1997).
    """
    d = numbers(demand, "demand", min_size=3)
    o = numbers(orders, "orders", min_size=3)
    vd = float(d.var(ddof=1))
    if vd == 0:
        raise ValueError("demand does not vary, so the ratio cannot be computed.")
    ratio = float(o.var(ddof=1)) / vd
    lines = [
        M(
            "Orders vary {r} times as much as demand.",
            "Pesanan bervariasi {r} kali lipat dari permintaan.",
            r=fmt(ratio, 2),
        ),
        M(
            "Above 1 is the bullwhip effect. Sharing demand data, smaller and more frequent orders and stable prices calm it.",
            "Di atas 1 adalah efek bullwhip. Berbagi data permintaan, pesanan lebih kecil dan sering, serta harga yang stabil meredamnya.",
        )
        if ratio > 1
        else M(
            "No bullwhip effect: orders are as calm as demand.",
            "Tidak ada efek bullwhip: pesanan setenang permintaan.",
        ),
    ]
    return ops_report(
        method=("Bullwhip ratio", "Rasio bullwhip"),
        about=(
            "Measures whether small changes in customer demand turn into big swings in orders upstream.",
            "Mengukur apakah perubahan kecil permintaan pelanggan menjadi lonjakan besar pesanan di hulu.",
        ),
        sections=[Section(("Bullwhip", "Bullwhip"), list(lines))],
        values={"ratio": ratio, "var_demand": vd, "var_orders": float(o.var(ddof=1))},
    )
