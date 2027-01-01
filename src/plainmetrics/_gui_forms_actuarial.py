"""Forms for the no-code app: Actuarial & insurance (part m of 0.5.0). Most used first."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ._gui_calc import grid, grid_code, module_form
from ._gui_parts import NUMBER, choice, column, columns, integer, number
from ._gui_registry import Field, register, text

ACT = "actuarial"

_AGE = integer("age", "Age now", "Usia sekarang", 40, required=True, minimum=0, maximum=130)
_RATE = number(
    "rate",
    "Interest rate (0.06 = 6%)",
    "Suku bunga (0,06 = 6%)",
    0.06,
    required=True,
    minimum=-0.5,
    maximum=1,
)
_TERM = integer(
    "term", "Term in years (empty = for life)", "Jangka tahun (kosong = seumur hidup)", minimum=1, maximum=130
)
_BENEFIT = number("benefit", "Benefit paid", "Manfaat yang dibayar", 100000, required=True, minimum=0)
_KIND = choice(
    "kind",
    "Kind of policy",
    "Jenis polis",
    [
        ("whole", "whole life", "seumur hidup"),
        ("term", "term (pays only within the term)", "berjangka (bayar hanya dalam jangka)"),
        (
            "endowment",
            "endowment (pays on death or at the end)",
            "dwiguna (bayar saat meninggal atau di akhir)",
        ),
        (
            "pure_endowment",
            "pure endowment (pays only if alive at the end)",
            "dwiguna murni (bayar hanya jika hidup di akhir)",
        ),
    ],
)
_TABLE = text(
    "Upload a life table with an age column and qx (or lx).",
    "Unggah tabel mortalitas dengan kolom usia dan qx (atau lx).",
)
_TRIANGLE_HELP = text(
    "One row per accident year, cumulative amounts, oldest year first. Example first two rows: "
    "5012 8269 10907 / 106 4285",
    "Satu baris per tahun kejadian, jumlah kumulatif, tahun tertua dulu. Contoh dua baris pertama: "
    "5012 8269 10907 / 106 4285",
)


def _kw(values: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None and v != ""}


def _triangle(data: pd.DataFrame | None, values: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    tri = pd.DataFrame(grid(values.pop("triangle")))
    tri.index = range(1, len(tri) + 1)
    tri.columns = range(1, tri.shape[1] + 1)
    return tri, _kw(values)


def _column_of(name: str) -> Any:
    def prepare(data: pd.DataFrame | None, values: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        assert data is not None  # noqa: S101 - the form needs data, so the app checks it is loaded
        col = values.pop(name)
        return data[col], _kw(values)

    return prepare


def _ae(data: pd.DataFrame | None, values: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    assert data is not None  # noqa: S101 - the form needs data
    actual, expected = data[values.pop("actual")], data[values.pop("expected")]
    return actual, {"expected": expected, **_kw(values)}


def _ruin(data: pd.DataFrame | None, values: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    mean = values.pop("mean_claim")
    return "exponential", {"params": {"scale": mean}, **_kw(values)}


def _coverage(data: pd.DataFrame | None, values: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    from .loss_models import fit_losses

    assert data is not None  # noqa: S101 - the form needs data
    fit = fit_losses(data[values.pop("losses")])
    return fit, _kw(values)


_life = [
    (
        "life_table",
        "mortality.life_table",
        "Life table and life expectancy",
        "Tabel mortalitas dan harapan hidup",
        "From qx, lx, or deaths and exposure: survival, deaths and life expectancy at each age.",
        "Dari qx, lx, atau kematian dan eksposur: peluang hidup, kematian dan harapan hidup tiap usia.",
        [
            column(
                "qx",
                "qx column (chance of dying within a year)",
                "Kolom qx (peluang meninggal dalam setahun)",
                NUMBER,
                required=False,
            ),
            column("lx", "lx column (number alive)", "Kolom lx (jumlah yang hidup)", NUMBER, required=False),
            column("deaths", "Deaths column", "Kolom kematian", NUMBER, required=False),
            column(
                "exposure",
                "Exposure column (person-years)",
                "Kolom eksposur (tahun-orang)",
                NUMBER,
                required=False,
            ),
        ],
        10,
        ("life table", "tabel mortalitas", "life expectancy", "harapan hidup"),
    ),
    (
        "annuity",
        "life_insurance.annuity",
        "Life annuity value",
        "Nilai anuitas hidup",
        "What a payment of 1 a year for life (or for a term) is worth today.",
        "Berapa nilai sekarang pembayaran 1 per tahun seumur hidup (atau berjangka).",
        [
            _AGE,
            _RATE,
            _TERM,
            choice(
                "timing",
                "Payments at",
                "Pembayaran pada",
                [
                    ("due", "start of each year", "awal tahun"),
                    ("immediate", "end of each year", "akhir tahun"),
                ],
            ),
            integer("frequency", "Payments per year", "Pembayaran per tahun", 1, minimum=1, maximum=365),
        ],
        20,
        ("annuity", "anuitas", "pension", "pensiun"),
    ),
    (
        "life_insurance",
        "life_insurance.life_insurance",
        "Life insurance value (APV)",
        "Nilai asuransi jiwa (APV)",
        "What a policy paying on death (or survival) is worth today.",
        "Berapa nilai sekarang polis yang membayar saat meninggal (atau hidup).",
        [_AGE, _RATE, _KIND, _TERM, _BENEFIT],
        30,
        ("insurance", "asuransi jiwa", "apv"),
    ),
    (
        "net_premium",
        "life_insurance.net_premium",
        "Fair yearly premium",
        "Premi tahunan yang wajar",
        "The level yearly premium that pays for the policy (equivalence principle).",
        "Premi tahunan tetap yang membiayai polis (prinsip ekuivalensi).",
        [_AGE, _RATE, _KIND, _TERM, _BENEFIT],
        40,
        ("premium", "premi", "net premium", "premi bersih"),
    ),
    (
        "policy_reserve",
        "life_insurance.policy_reserve",
        "Policy reserve year by year",
        "Cadangan polis tiap tahun",
        "How much the insurer must hold for the policy at each year.",
        "Berapa dana yang harus disimpan perusahaan untuk polis tiap tahun.",
        [_AGE, _RATE, _KIND, _TERM, _BENEFIT],
        45,
        ("reserve", "cadangan", "prospective"),
    ),
    (
        "pension_value",
        "life_insurance.pension_value",
        "Pension value and saving needed",
        "Nilai pensiun dan tabungan yang dibutuhkan",
        "What a pension from retirement is worth today, and the yearly saving that pays for it.",
        "Berapa nilai pensiun sejak usia pensiun hari ini, dan tabungan tahunan untuk membiayainya.",
        [
            _AGE,
            integer(
                "retirement_age", "Retirement age", "Usia pensiun", 60, required=True, minimum=1, maximum=130
            ),
            _RATE,
            number("annual_pension", "Yearly pension", "Pensiun per tahun", 12000, required=True, minimum=0),
        ],
        50,
        ("pension", "pensiun", "retirement"),
    ),
]

for name, target, t_en, t_id, s_en, s_id, fields, order, words in _life:
    register(
        module_form(
            key=f"{ACT}.{name}",
            module=ACT,
            target=target,
            title=text(t_en, t_id),
            summary=text(
                f"{s_en} {_TABLE.en}" if name != "life_table" else s_en,
                f"{s_id} {_TABLE.id}" if name != "life_table" else s_id,
            ),
            fields=fields,
            order=order,
            keywords=words,
        )
    )

_triangle_field = Field(
    "triangle", "textarea", text("Claims triangle", "Segitiga klaim"), help=_TRIANGLE_HELP
)

register(
    module_form(
        key=f"{ACT}.chain_ladder",
        module=ACT,
        target="reserving.chain_ladder",
        title=text(
            "Claims reserve: chain ladder with Mack error", "Cadangan klaim: chain ladder dengan galat Mack"
        ),
        summary=text(
            "Project each accident year to its final cost; IBNR and how sure it is.",
            "Proyeksikan tiap tahun kejadian ke biaya akhirnya; IBNR dan seberapa pasti.",
        ),
        fields=[_triangle_field, number("tail", "Tail factor", "Faktor ekor", 1.0, minimum=1, maximum=10)],
        order=60,
        prepare=_triangle,
        code_first=lambda v: f"pm.as_triangle({grid_code(v['triangle'])})",
        keywords=("chain ladder", "ibnr", "reserve", "cadangan", "mack", "triangle", "segitiga"),
    )
)

register(
    module_form(
        key=f"{ACT}.bootstrap_reserve",
        module=ACT,
        target="reserving.bootstrap_reserve",
        title=text("Claims reserve: bootstrap range", "Cadangan klaim: rentang bootstrap"),
        summary=text(
            "Simulate the reserve many times to get percentiles (75%, 95%, 99.5%).",
            "Simulasikan cadangan berkali-kali untuk mendapat persentil (75%, 95%, 99,5%).",
        ),
        fields=[
            _triangle_field,
            integer("n", "Number of runs", "Jumlah simulasi", 1000, minimum=100, maximum=100000),
        ],
        order=65,
        prepare=_triangle,
        code_first=lambda v: f"pm.as_triangle({grid_code(v['triangle'])})",
        keywords=("bootstrap", "odp", "reserve", "cadangan"),
    )
)

register(
    module_form(
        key=f"{ACT}.fit_losses",
        module=ACT,
        target="loss_models.fit_losses",
        title=text("Fit a loss distribution", "Mencocokkan distribusi kerugian"),
        summary=text(
            "Which curve (gamma, lognormal, Pareto, ...) fits your claim sizes best?",
            "Kurva mana (gamma, lognormal, Pareto, ...) paling cocok dengan besar klaim Anda?",
        ),
        fields=[
            column("column", "Claim amounts", "Besar klaim", NUMBER),
            number(
                "truncation",
                "Deductible the data start from (optional)",
                "Deductible awal data (opsional)",
                minimum=0,
            ),
        ],
        order=70,
        keywords=("loss", "severity", "kerugian", "klaim", "distribution", "distribusi"),
    )
)

register(
    module_form(
        key=f"{ACT}.coverage",
        module=ACT,
        target="loss_models.coverage",
        title=text("Deductible, limit and coinsurance", "Deductible, batas dan koasuransi"),
        summary=text(
            "Fits your claim sizes, then works out what the policy pays on average.",
            "Mencocokkan besar klaim, lalu menghitung rata-rata yang dibayar polis.",
        ),
        fields=[
            column("losses", "Claim amounts", "Besar klaim", NUMBER),
            number("deductible", "Deductible", "Deductible", 0.0, minimum=0),
            number("limit", "Policy limit (empty = none)", "Batas polis (kosong = tanpa batas)", minimum=0),
            number(
                "coinsurance",
                "Insurer's share (1 = all)",
                "Bagian penanggung (1 = semua)",
                1.0,
                minimum=0.01,
                maximum=1,
            ),
            number("inflation", "Inflation (0.05 = 5%)", "Inflasi (0,05 = 5%)", 0.0, minimum=-0.5, maximum=5),
        ],
        order=72,
        prepare=_coverage,
        code_first=lambda v: f"pm.fit_losses(data[{v['losses']!r}])",
        skip=("losses",),
        keywords=("deductible", "limit", "coinsurance", "koasuransi", "risiko sendiri"),
    )
)

register(
    module_form(
        key=f"{ACT}.risk_measures",
        module=ACT,
        target="risk_theory.risk_measures",
        title=text("Value at risk (VaR) and TVaR", "Value at risk (VaR) dan TVaR"),
        summary=text(
            "How big a loss you should be ready for in a bad year (1 in 20, 1 in 100, 1 in 200).",
            "Seberapa besar kerugian yang perlu disiapkan di tahun buruk (1 dari 20, 1 dari 100, 1 dari 200).",
        ),
        fields=[column("losses", "Losses", "Kerugian", NUMBER)],
        order=75,
        prepare=_column_of("losses"),
        code_first=lambda v: f"data[{v['losses']!r}]",
        skip=("losses",),
        keywords=("var", "tvar", "risk", "risiko", "solvency"),
    )
)

register(
    module_form(
        key=f"{ACT}.credibility",
        module=ACT,
        target="insurance_pricing.credibility",
        title=text("Credibility premium (Buhlmann)", "Premi kredibilitas (Buhlmann)"),
        summary=text(
            "Blend each group's own experience with the whole book's.",
            "Gabungkan pengalaman tiap kelompok dengan pengalaman seluruh portofolio.",
        ),
        fields=[
            choice(
                "method",
                "Method",
                "Metode",
                [
                    ("buhlmann", "Buhlmann", "Buhlmann"),
                    ("buhlmann_straub", "Buhlmann-Straub (with weights)", "Buhlmann-Straub (dengan bobot)"),
                ],
            ),
            column("group", "Group (policy, region, ...)", "Kelompok (polis, wilayah, ...)"),
            column("value", "Loss ratio or claim cost", "Rasio kerugian atau biaya klaim", NUMBER),
            column(
                "weight",
                "Weight (premium or exposure, optional)",
                "Bobot (premi atau eksposur, opsional)",
                NUMBER,
                required=False,
            ),
        ],
        order=80,
        keywords=("credibility", "kredibilitas", "buhlmann", "experience rating"),
    )
)

register(
    module_form(
        key=f"{ACT}.pricing_glm",
        module=ACT,
        target="insurance_pricing.pricing_glm",
        title=text("Rating factors with a GLM", "Faktor tarif dengan GLM"),
        summary=text(
            "How much each rating factor (age group, region, ...) changes claims: relativities.",
            "Seberapa besar tiap faktor tarif (kelompok usia, wilayah, ...) mengubah klaim: relativitas.",
        ),
        fields=[
            columns("rating_factors", "Rating factors", "Faktor tarif", ("text", "yes_no")),
            choice(
                "kind",
                "What to model",
                "Yang dimodelkan",
                [
                    ("frequency", "claim frequency (Poisson)", "frekuensi klaim (Poisson)"),
                    ("severity", "claim size (gamma)", "besar klaim (gamma)"),
                    ("pure_premium", "cost per exposure (Tweedie)", "biaya per eksposur (Tweedie)"),
                ],
            ),
            column("claims", "Number of claims", "Jumlah klaim", NUMBER, required=False),
            column("exposure", "Exposure (policy-years)", "Eksposur (tahun-polis)", NUMBER, required=False),
            column("amount", "Claim amount", "Besar klaim", NUMBER, required=False),
        ],
        order=85,
        keywords=("glm", "tarif", "rating", "relativity", "poisson", "tweedie"),
    )
)

register(
    module_form(
        key=f"{ACT}.actual_vs_expected",
        module=ACT,
        target="mortality.actual_vs_expected",
        title=text("Experience study: actual vs expected", "Studi pengalaman: aktual vs harapan"),
        summary=text(
            "Are deaths (or claims) higher or lower than the table expects? A/E with its range.",
            "Apakah kematian (atau klaim) lebih tinggi atau lebih rendah dari harapan tabel? A/E dengan rentangnya.",
        ),
        fields=[
            column("actual", "Actual count", "Jumlah aktual", NUMBER),
            column("expected", "Expected count", "Jumlah harapan", NUMBER),
        ],
        order=55,
        prepare=_ae,
        code_first=lambda v: f"data[{v['actual']!r}], expected=data[{v['expected']!r}]",
        skip=("actual", "expected"),
        keywords=("experience", "a/e", "pengalaman", "mortality"),
    )
)

register(
    module_form(
        key=f"{ACT}.ruin_probability",
        module=ACT,
        target="risk_theory.ruin_probability",
        title=text("Probability of ruin", "Peluang kebangkrutan (ruin)"),
        summary=text(
            "The chance an insurer's surplus ever runs out, for claims of a given average size.",
            "Peluang dana surplus perusahaan asuransi pernah habis, untuk klaim dengan rata-rata tertentu.",
        ),
        fields=[
            number("mean_claim", "Average claim", "Rata-rata klaim", 1000, required=True, minimum=0),
            number(
                "loading",
                "Premium loading (0.2 = 20% above expected claims)",
                "Loading premi (0,2 = 20% di atas klaim harapan)",
                0.2,
                required=True,
                minimum=0.001,
                maximum=10,
            ),
            number("initial_surplus", "Money at the start", "Dana awal", 0.0, minimum=0),
        ],
        order=90,
        prepare=_ruin,
        code_first=lambda v: f"'exponential', params={{'scale': {v['mean_claim']!r}}}",
        skip=("mean_claim",),
        keywords=("ruin", "lundberg", "kebangkrutan", "surplus"),
    )
)
