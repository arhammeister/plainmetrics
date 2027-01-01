"""Forms for the no-code app: engineering fields, geology and geophysics (parts j and l).

One technique is one tested ``pm.*`` function; a field module reuses it with its own form. A form never
does statistics itself: ``run`` only calls plainmetrics functions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pandas as pd

from ._gui_parts import NUMBER, choice, column, flag, integer, number
from ._gui_registry import Field, Form, Text, call_form, register, text

ANY: tuple[str, ...] = ()
NUMS = ("number", "yes_no", "constant")  # small tables of numbers can look like yes/no or one value
LABELS = ("text", "yes_no", "number")
KEYS: list[str] = []  # every form this file adds (the tests run each one)


def _figure(result: Any) -> Any:
    """The result's picture as a matplotlib Figure, for the app."""
    ax = result.plot()
    fig = getattr(ax, "figure", None)
    if fig is None:  # a polar picture (rose diagram) replaces the first axes
        import matplotlib.pyplot as plt

        fig = plt.gcf()
    return fig


def series(name: str, en: str, id_: str, accepts: tuple[str, ...] = NUMS, *, required: bool = True) -> Field:
    """A column box whose values (not its name) go to the function."""
    return column(name, en, id_, accepts, required=required, send_as="series")


def _one_call(
    modules: Sequence[str],
    method: str,
    function: str,
    title: Text,
    summary: Text,
    fields: Sequence[Field],
    *,
    data_arg: str | None = None,
    order: int = 100,
    keywords: Sequence[str] = (),
    plot: bool = True,
    fixed: dict[str, Any] | None = None,
) -> None:
    for m in modules:
        KEYS.append(f"{m}.{method}")
        register(
            call_form(
                key=f"{m}.{method}",
                module=m,
                function=function,
                title=title,
                summary=summary,
                fields=fields,
                data_arg=data_arg,
                fixed=fixed,
                order=order,
                plot=_figure if plot else None,
                keywords=keywords,
            )
        )


def _custom(
    modules: Sequence[str],
    method: str,
    title: Text,
    summary: Text,
    fields: Sequence[Field],
    run: Callable[[pd.DataFrame | None, dict[str, Any]], Any],
    code: Callable[[dict[str, Any]], str],
    *,
    needs_data: bool = True,
    order: int = 100,
    keywords: Sequence[str] = (),
    plot: bool = True,
) -> None:
    for m in modules:
        KEYS.append(f"{m}.{method}")
        register(
            Form(
                key=f"{m}.{method}",
                module=m,
                title=title,
                summary=summary,
                fields=tuple(fields),
                run=run,
                code=code,
                needs_data=needs_data,
                order=order,
                plot=_figure if plot else None,
                keywords=tuple(keywords),
            )
        )


def _pm() -> Any:
    import plainmetrics

    return plainmetrics


def _data(data: pd.DataFrame | None) -> pd.DataFrame:
    if data is None:  # pragma: no cover - the app refuses to run a data form without data
        raise ValueError("Load your data first. / Muat data Anda dulu.")
    return data


# ---------------------------------------------------------------------------------------------------
# Shared techniques, offered in several field modules
# ---------------------------------------------------------------------------------------------------

EXTREMES = ("civil", "aerospace", "mechanical", "geology")
_one_call(
    EXTREMES,
    "flood_frequency",
    "flood_frequency",
    text("Return periods: 10-, 50-, 100-year values", "Periode ulang: nilai 10, 50, 100 tahun"),
    text(
        "From the largest value of each year (flood, rain, wind, load) to design values with ranges.",
        "Dari nilai terbesar tiap tahun (banjir, hujan, angin, beban) ke nilai rencana beserta rentangnya.",
    ),
    [
        series("peaks", "Yearly maximum values", "Nilai maksimum tahunan"),
        choice(
            "method",
            "Curve",
            "Kurva",
            [
                ("gev", "GEV (general)", "GEV (umum)"),
                ("gumbel", "Gumbel", "Gumbel"),
                ("lp3", "Log-Pearson III", "Log-Pearson III"),
            ],
        ),
        Field(
            "unit",
            "text",
            text("Unit (e.g. mm, m3/s)", "Satuan (mis. mm, m3/s)"),
            required=False,
            default="m3/s",
        ),
    ],
    order=10,
    keywords=("extreme", "ekstrem", "flood", "banjir", "gev", "gumbel", "return period", "periode ulang"),
)

_one_call(
    ("civil", "aerospace"),
    "fit_gpd",
    "fit_gpd",
    text("Peaks over a threshold (generalised Pareto)", "Puncak di atas ambang (Pareto umum)"),
    text(
        "Uses every value above a high line, for daily data or solar and radiation peaks.",
        "Memakai setiap nilai di atas garis tinggi, untuk data harian atau puncak surya dan radiasi.",
    ),
    [
        series("values", "All values (for example daily)", "Semua nilai (mis. harian)"),
        number("threshold", "Threshold", "Ambang", required=True),
        number("per_year", "Values per year", "Jumlah nilai per tahun", 365.25, minimum=1),
    ],
    order=20,
    keywords=("pot", "gpd", "threshold", "ambang"),
)


def _idf(data: pd.DataFrame | None, v: dict[str, Any]) -> Any:
    table = _data(data)[list(v["durations"])]
    table.columns = [float(c) for c in table.columns]
    return _pm().idf_curves(table, unit=v.get("unit", "mm/h"))


_custom(
    ("civil",),
    "idf_curves",
    text("Rainfall IDF curves", "Kurva IDF hujan"),
    text(
        "Intensity-duration-frequency curves from yearly maxima; column names are durations in minutes.",
        "Kurva intensitas-durasi-frekuensi dari maksimum tahunan; nama kolom adalah durasi dalam menit.",
    ),
    [
        Field(
            "durations",
            "columns",
            text("Columns named by duration (5, 10, 30, 60 ...)", "Kolom bernama durasi (5, 10, 30, 60 ...)"),
            accepts=NUMBER,
        ),
        Field("unit", "text", text("Unit", "Satuan"), required=False, default="mm/h"),
    ],
    _idf,
    lambda v: f"pm.idf_curves(data[{list(v['durations'])!r}].rename(columns=float))",
    order=25,
    keywords=("idf", "rain", "hujan", "intensity", "intensitas"),
)

GEOSTAT = ("civil", "petroleum_mining", "geology", "geophysics")
XY = [
    column("x", "Easting (x)", "Timur (x)", NUMBER),
    column("y", "Northing (y)", "Utara (y)", NUMBER),
]


def _krige(data: pd.DataFrame | None, v: dict[str, Any]) -> Any:
    return _pm().krige(_data(data), v["value"], x=v["x"], y=v["y"], method=v.get("method", "ordinary"))


_custom(
    GEOSTAT,
    "krige",
    text("Map values between points (kriging)", "Petakan nilai di antara titik (kriging)"),
    text(
        "Fits a variogram and estimates a grid with how unsure each estimate is.",
        "Memasang variogram dan menaksir grid beserta ketidakpastian setiap taksiran.",
    ),
    [
        column("value", "Measured value (grade, level, ...)", "Nilai terukur (kadar, muka air, ...)", NUMBER),
        *XY,
        choice(
            "method",
            "Kriging type",
            "Jenis kriging",
            [
                ("ordinary", "Ordinary", "Biasa"),
                ("universal", "Universal (with a trend)", "Universal (dengan tren)"),
            ],
        ),
    ],
    _krige,
    lambda v: (
        f"pm.krige(data, {v['value']!r}, x={v['x']!r}, y={v['y']!r}"
        + (f", method={v['method']!r}" if v.get("method", "ordinary") != "ordinary" else "")
        + ")"
    ),
    order=30,
    keywords=("kriging", "variogram", "map", "peta", "interpolation", "interpolasi", "geostatistics"),
)

_one_call(
    GEOSTAT,
    "variogram",
    "variogram",
    text("Variogram: how far values stay alike", "Variogram: sejauh mana nilai tetap mirip"),
    text(
        "Half the mean squared difference of pairs by distance, with range and nugget after fitting.",
        "Setengah rata-rata selisih kuadrat pasangan menurut jarak, dengan range dan nugget setelah dipasang.",
    ),
    [column("value", "Measured value", "Nilai terukur", NUMBER), *XY],
    data_arg="data",
    order=31,
    keywords=("variogram", "semivariogram", "range", "nugget"),
)

_one_call(
    GEOSTAT,
    "compare_interpolators",
    "compare_interpolators",
    text(
        "Kriging or inverse distance: which predicts better?",
        "Kriging atau jarak terbalik: mana yang lebih baik?",
    ),
    text(
        "Leave-one-out errors of kriging and IDW with several powers.",
        "Galat tinggalkan-satu dari kriging dan IDW dengan beberapa pangkat.",
    ),
    [column("value", "Measured value", "Nilai terukur", NUMBER), *XY],
    data_arg="data",
    order=32,
    plot=False,
    keywords=("idw", "cross validation", "validasi silang"),
)

_one_call(
    ("petroleum_mining", "geology"),
    "grade_tonnage",
    "grade_tonnage",
    text("Grade-tonnage curve", "Kurva kadar-tonase"),
    text(
        "Tonnage, mean grade and metal above each cut-off grade.",
        "Tonase, kadar rata-rata dan logam di atas setiap kadar batas.",
    ),
    [
        series("grades", "Block or sample grades", "Kadar blok atau sampel"),
        number("tonnage", "Tonnes per block", "Ton per blok", 1.0, minimum=0),
    ],
    order=35,
    keywords=("cut-off", "cutoff", "resource", "sumber daya"),
)

SIGNALS = ("electrical", "geophysics", "mechanical", "aerospace")
FS = number("fs", "Samples per second (Hz)", "Sampel per detik (Hz)", 1.0, minimum=1e-9)
_one_call(
    SIGNALS,
    "spectrum",
    "spectrum",
    text("Power spectrum (which frequencies?)", "Spektrum daya (frekuensi mana?)"),
    text(
        "Welch or periodogram estimate of how a signal's power spreads over frequencies.",
        "Taksiran Welch atau periodogram tentang sebaran daya sinyal menurut frekuensi.",
    ),
    [
        series("x", "Signal", "Sinyal"),
        FS,
        choice(
            "method",
            "Method",
            "Metode",
            [("welch", "Welch (smooth)", "Welch (halus)"), ("periodogram", "Periodogram", "Periodogram")],
        ),
    ],
    order=40,
    keywords=("fft", "psd", "frequency", "frekuensi", "vibration", "getaran"),
)


def _filter(data: pd.DataFrame | None, v: dict[str, Any]) -> Any:
    kind = v.get("kind", "lowpass")
    cut: float | tuple[float, float] = (
        (float(v["low"]), float(v["high"])) if kind in ("bandpass", "bandstop") else float(v["low"])
    )
    return _pm().filter_signal(_data(data)[v["x"]], fs=v["fs"], kind=kind, cutoff=cut)


def _filter_code(v: dict[str, Any]) -> str:
    kind = v.get("kind", "lowpass")
    cut = f"({v['low']!r}, {v['high']!r})" if kind in ("bandpass", "bandstop") else repr(v["low"])
    return f"pm.filter_signal(data[{v['x']!r}], fs={v['fs']!r}, kind={kind!r}, cutoff={cut})"


_custom(
    SIGNALS,
    "filter_signal",
    text("Filter a signal (Butterworth)", "Saring sinyal (Butterworth)"),
    text(
        "Keep or remove frequencies without shifting the signal in time.",
        "Pertahankan atau buang frekuensi tanpa menggeser sinyal dalam waktu.",
    ),
    [
        column("x", "Signal", "Sinyal", NUMBER),
        number("fs", "Samples per second (Hz)", "Sampel per detik (Hz)", required=True, minimum=1e-9),
        choice(
            "kind",
            "Filter",
            "Saringan",
            [
                ("lowpass", "Low-pass", "Lolos-rendah"),
                ("highpass", "High-pass", "Lolos-tinggi"),
                ("bandpass", "Band-pass", "Lolos-pita"),
                ("bandstop", "Band-stop", "Henti-pita"),
            ],
        ),
        number(
            "low", "Cut-off (Hz); lower edge for a band", "Batas (Hz); tepi bawah untuk pita", required=True
        ),
        number("high", "Upper edge (Hz), for a band", "Tepi atas (Hz), untuk pita"),
    ],
    _filter,
    _filter_code,
    order=41,
    keywords=("filter", "saring", "noise", "derau", "butterworth"),
)

_one_call(
    SIGNALS,
    "signal_autocorrelation",
    "signal_autocorrelation",
    text("Autocorrelation of a signal", "Autokorelasi sinyal"),
    text(
        "How much a signal repeats itself after each lag.",
        "Seberapa besar sinyal mengulang dirinya setelah setiap jeda.",
    ),
    [series("x", "Signal", "Sinyal"), integer("max_lag", "Largest lag", "Jeda terbesar", minimum=1), FS],
    order=42,
    keywords=("acf", "period", "periode"),
)

_one_call(
    ("electrical", "geophysics"),
    "snr",
    "snr",
    text("Signal-to-noise ratio (dB)", "Rasio sinyal terhadap derau (dB)"),
    text("Power of the signal over the power of the noise.", "Daya sinyal dibagi daya derau."),
    [series("signal", "Signal", "Sinyal"), series("noise", "Noise", "Derau", required=False)],
    order=43,
    plot=False,
    keywords=("snr", "decibel", "desibel", "noise", "derau"),
)

_one_call(
    ("geophysics", "electrical"),
    "sta_lta",
    "sta_lta",
    text("Detect events (STA/LTA trigger)", "Deteksi kejadian (pemicu STA/LTA)"),
    text(
        "Flags moments when short-term energy jumps above the long-term level (earthquakes, faults).",
        "Menandai saat energi jangka pendek melonjak di atas tingkat jangka panjang (gempa, gangguan).",
    ),
    [
        series("x", "Signal", "Sinyal"),
        number("fs", "Samples per second (Hz)", "Sampel per detik (Hz)", required=True, minimum=1e-9),
        number("sta", "Short window (s)", "Jendela pendek (s)", 1.0, minimum=1e-9),
        number("lta", "Long window (s)", "Jendela panjang (s)", 10.0, minimum=1e-9),
    ],
    order=44,
    keywords=("trigger", "pemicu", "seismic", "seismik", "pick"),
)

_one_call(
    SIGNALS,
    "wavelet_energy",
    "wavelet_energy",
    text("Wavelet energy by scale", "Energi wavelet per skala"),
    text(
        "Splits a signal into scales and shows where its energy sits.",
        "Memecah sinyal ke skala dan menunjukkan letak energinya.",
    ),
    [series("x", "Signal", "Sinyal"), FS],
    order=45,
    keywords=("wavelet", "haar", "scale", "skala"),
)

RELIABILITY = ("mechanical", "civil", "aerospace")
_one_call(
    RELIABILITY,
    "stress_strength",
    "stress_strength",
    text("Stress-strength: chance of failure", "Tegangan-kekuatan: peluang gagal"),
    text(
        "From measured strengths and loads to reliability, reliability index and safety factor.",
        "Dari kekuatan dan beban terukur ke keandalan, indeks keandalan dan faktor keamanan.",
    ),
    [
        series("strength", "Strength (capacity)", "Kekuatan (kapasitas)"),
        series("stress", "Load (stress)", "Beban (tegangan)"),
    ],
    order=50,
    plot=False,
    keywords=("reliability", "keandalan", "safety factor", "faktor keamanan", "interference"),
)

FATIGUE = ("mechanical", "aerospace", "civil")
_one_call(
    FATIGUE,
    "sn_curve",
    "sn_curve",
    text("Fatigue S-N curve (Basquin)", "Kurva fatik S-N (Basquin)"),
    text(
        "Fits stress against cycles to failure, with a prediction band.",
        "Memasang tegangan terhadap siklus sampai gagal, dengan pita prediksi.",
    ),
    [
        series("stress", "Stress amplitude", "Amplitudo tegangan"),
        series("cycles", "Cycles to failure", "Siklus sampai gagal"),
    ],
    order=55,
    keywords=("fatigue", "fatik", "basquin", "wohler"),
)

_one_call(
    FATIGUE,
    "rainflow",
    "rainflow",
    text("Rainflow cycle counting", "Penghitungan siklus rainflow"),
    text(
        "Turns an irregular load history into counted cycles (ASTM E1049).",
        "Mengubah riwayat beban tak teratur menjadi siklus terhitung (ASTM E1049).",
    ),
    [series("history", "Load or stress history", "Riwayat beban atau tegangan")],
    order=56,
    keywords=("rainflow", "cycles", "siklus", "astm"),
)

# ---------------------------------------------------------------------------------------------------
# Civil and environmental
# ---------------------------------------------------------------------------------------------------

_one_call(
    ("civil",),
    "seasonal_kendall",
    "seasonal_kendall",
    text("Seasonal trend test (seasonal Kendall)", "Uji tren musiman (Kendall musiman)"),
    text(
        "Is there a steady rise or fall once seasons are set aside?",
        "Adakah kenaikan atau penurunan tetap setelah musim disisihkan?",
    ),
    [
        series("values", "Measurements in time order", "Pengukuran urut waktu"),
        series("season", "Season (month, quarter)", "Musim (bulan, kuartal)", LABELS),
    ],
    order=60,
    plot=False,
    keywords=("trend", "tren", "mann-kendall", "water quality", "kualitas air"),
)

_one_call(
    ("civil", "geology"),
    "censored_stats",
    "censored_stats",
    text("Values below a detection limit (<0.5)", "Nilai di bawah batas deteksi (<0,5)"),
    text(
        "Mean, median and percentiles when some values are written like <0.5.",
        "Rata-rata, median dan persentil ketika sebagian nilai ditulis seperti <0,5.",
    ),
    [series("values", "Values (numbers or text like <0.5)", "Nilai (angka atau teks seperti <0,5)", ANY)],
    order=61,
    plot=False,
    keywords=("detection limit", "batas deteksi", "censored", "tersensor", "nondetect"),
)


def _slope(data: pd.DataFrame | None, v: dict[str, Any]) -> Any:
    def pair(name: str) -> Any:
        sd = v.get(f"{name}_sd")
        return (v[name], sd) if sd else v[name]

    return _pm().slope_stability(
        cohesion=pair("cohesion"),
        friction_angle=pair("friction_angle"),
        unit_weight=v["unit_weight"],
        depth=pair("depth"),
        slope_angle=v["slope_angle"],
        water_ratio=v.get("water_ratio", 0.0),
    )


def _slope_code(v: dict[str, Any]) -> str:
    def pair(name: str) -> str:
        sd = v.get(f"{name}_sd")
        return f"({v[name]!r}, {sd!r})" if sd else repr(v[name])

    return (
        f"pm.slope_stability(cohesion={pair('cohesion')}, friction_angle={pair('friction_angle')}, "
        f"unit_weight={v['unit_weight']!r}, depth={pair('depth')}, slope_angle={v['slope_angle']!r}, "
        f"water_ratio={v.get('water_ratio', 0.0)!r})"
    )


_custom(
    ("civil", "geology"),
    "slope_stability",
    text("Slope stability with uncertain soil", "Stabilitas lereng dengan tanah tak pasti"),
    text(
        "Infinite-slope factor of safety, chance of failure and reliability index.",
        "Faktor keamanan lereng tak hingga, peluang longsor dan indeks keandalan.",
    ),
    [
        number("cohesion", "Cohesion (kPa), mean", "Kohesi (kPa), rata-rata", required=True, minimum=0),
        number("cohesion_sd", "Cohesion sd (kPa)", "Sd kohesi (kPa)", minimum=0),
        number(
            "friction_angle",
            "Friction angle (deg), mean",
            "Sudut geser (derajat), rata-rata",
            required=True,
            minimum=0,
            maximum=89,
        ),
        number("friction_angle_sd", "Friction angle sd", "Sd sudut geser", minimum=0),
        number("unit_weight", "Unit weight (kN/m3)", "Berat isi (kN/m3)", 19.0, minimum=0),
        number(
            "depth",
            "Depth to slip surface (m), mean",
            "Kedalaman bidang gelincir (m), rata-rata",
            required=True,
            minimum=0,
        ),
        number("depth_sd", "Depth sd (m)", "Sd kedalaman (m)", minimum=0),
        number(
            "slope_angle", "Slope angle (deg)", "Sudut lereng (derajat)", required=True, minimum=0, maximum=89
        ),
        number(
            "water_ratio",
            "Water table ratio (0 dry, 1 full)",
            "Rasio muka air (0 kering, 1 penuh)",
            0.0,
            minimum=0,
            maximum=1,
        ),
    ],
    _slope,
    _slope_code,
    needs_data=False,
    order=62,
    keywords=("landslide", "longsor", "factor of safety", "faktor keamanan", "geotechnical", "geoteknik"),
)

PUMP = ("civil", "geology")
_one_call(
    PUMP,
    "pumping_test",
    "pumping_test",
    text("Pumping test (Theis, Cooper-Jacob)", "Uji pemompaan (Theis, Cooper-Jacob)"),
    text(
        "Transmissivity and storativity of an aquifer from drawdown over time.",
        "Transmisivitas dan storativitas akuifer dari penurunan muka air terhadap waktu.",
    ),
    [
        series("time", "Time since pumping started", "Waktu sejak pemompaan dimulai"),
        series("drawdown", "Drawdown", "Penurunan muka air"),
        number("rate", "Pumping rate", "Debit pemompaan", required=True, minimum=1e-12),
        number(
            "distance", "Distance to the pumped well", "Jarak ke sumur pompa", required=True, minimum=1e-12
        ),
    ],
    order=63,
    keywords=("aquifer", "akuifer", "groundwater", "air tanah", "theis"),
)

_one_call(
    PUMP,
    "water_chemistry",
    "water_chemistry",
    text("Water chemistry: ion balance and water type", "Kimia air: keseimbangan ion dan tipe air"),
    text(
        "Needs columns named Ca, Mg, Na, K, HCO3, Cl, SO4 (CO3 optional).",
        "Perlu kolom bernama Ca, Mg, Na, K, HCO3, Cl, SO4 (CO3 boleh tidak ada).",
    ),
    [choice("unit", "Unit", "Satuan", [("mg/L", "mg/L", "mg/L"), ("meq/L", "meq/L", "meq/L")])],
    data_arg="data",
    order=64,
    keywords=("piper", "hydrochemistry", "hidrokimia", "ion balance"),
)

# ---------------------------------------------------------------------------------------------------
# Electrical and computing
# ---------------------------------------------------------------------------------------------------

EE = ("electrical",)
_one_call(
    EE,
    "roc_curve",
    "roc_curve",
    text("ROC curve and AUC", "Kurva ROC dan AUC"),
    text(
        "How well a score separates two groups (faults, diagnoses, classes).",
        "Seberapa baik skor memisahkan dua kelompok (gangguan, diagnosis, kelas).",
    ),
    [
        series("score", "Score", "Skor"),
        series("truth", "True group (0/1)", "Kelompok sebenarnya (0/1)", ("yes_no", "number")),
    ],
    order=70,
    keywords=("auc", "classifier", "klasifikasi", "sensitivity", "sensitivitas"),
)

_one_call(
    EE,
    "diagnostic_test",
    "diagnostic_test",
    text("Accuracy of a yes/no test", "Akurasi uji ya/tidak"),
    text(
        "Sensitivity, specificity and predictive values from the four counts.",
        "Sensitivitas, spesifisitas dan nilai prediksi dari empat hitungan.",
    ),
    [
        integer("tp", "True positives", "Positif benar", required=True, minimum=0),
        integer("fp", "False positives", "Positif palsu", required=True, minimum=0),
        integer("fn", "False negatives", "Negatif palsu", required=True, minimum=0),
        integer("tn", "True negatives", "Negatif benar", required=True, minimum=0),
    ],
    order=71,
    plot=False,
    keywords=("confusion matrix", "sensitivity", "specificity", "spesifisitas"),
)

_one_call(
    EE,
    "agreement",
    "agreement",
    text("Agreement of two raters (Cohen's kappa)", "Kesepakatan dua penilai (kappa Cohen)"),
    text(
        "How much two raters or methods agree beyond chance.",
        "Seberapa besar dua penilai atau metode sepakat di luar kebetulan.",
    ),
    [
        series("rater1", "First rater", "Penilai pertama", LABELS),
        series("rater2", "Second rater", "Penilai kedua", LABELS),
        Field(
            "weights",
            "choice",
            text("Weights, for ordered categories", "Bobot, untuk kategori berurutan"),
            choices=(("linear", text("Linear", "Linear")), ("quadratic", text("Quadratic", "Kuadratik"))),
            required=False,
        ),
    ],
    order=72,
    plot=False,
    keywords=("kappa", "inter-rater", "antar-penilai"),
)

_one_call(
    EE,
    "benchmark",
    "benchmark",
    text("Compare run times of two systems", "Bandingkan waktu jalan dua sistem"),
    text(
        "Ratio of geometric means with a range, for latency, energy or run time.",
        "Rasio rata-rata geometrik dengan rentang, untuk latensi, energi atau waktu jalan.",
    ),
    [
        series("a", "System A", "Sistem A"),
        series("b", "System B", "Sistem B"),
        flag("paired", "Same runs on both (paired)", "Percobaan sama pada keduanya (berpasangan)"),
    ],
    order=73,
    plot=False,
    keywords=("benchmark", "latency", "latensi", "a/b"),
)

# ---------------------------------------------------------------------------------------------------
# Petroleum and mining; aerospace
# ---------------------------------------------------------------------------------------------------

PM_ = ("petroleum_mining",)
_one_call(
    PM_ + ("geophysics",),
    "well_log",
    "well_log",
    text("Well logs to net pay", "Log sumur ke net pay"),
    text(
        "Shale volume, porosity, water saturation and net pay from raw logs.",
        "Volume serpih, porositas, saturasi air dan net pay dari log mentah.",
    ),
    [
        column("depth", "Depth", "Kedalaman", NUMBER),
        column("gr", "Gamma ray", "Gamma ray", NUMBER, required=False),
        column("rhob", "Bulk density", "Densitas bulk", NUMBER, required=False),
        column("dt", "Sonic", "Sonik", NUMBER, required=False),
        column("rt", "Deep resistivity", "Resistivitas dalam", NUMBER, required=False),
        number("rw", "Formation water resistivity (Rw)", "Resistivitas air formasi (Rw)", 0.05, minimum=1e-9),
    ],
    data_arg="data",
    order=80,
    plot=False,
    keywords=("archie", "porosity", "porositas", "saturation", "saturasi", "petrophysics", "petrofisika"),
)

_one_call(
    PM_,
    "decline_curve",
    "decline_curve",
    text("Decline curve (Arps) and reserves", "Kurva penurunan (Arps) dan cadangan"),
    text(
        "Fits how a well's rate falls and forecasts what is left (EUR).",
        "Memasang penurunan laju sumur dan meramal sisanya (EUR).",
    ),
    [
        series("time", "Time (months)", "Waktu (bulan)"),
        series("rate", "Rate", "Laju"),
        choice(
            "model",
            "Model",
            "Model",
            [
                ("auto", "Best fit", "Paling cocok"),
                ("exponential", "Exponential", "Eksponensial"),
                ("hyperbolic", "Hyperbolic", "Hiperbolik"),
                ("harmonic", "Harmonic", "Harmonik"),
            ],
        ),
        number("economic_limit", "Economic limit rate", "Laju batas ekonomis", minimum=0),
    ],
    order=81,
    keywords=("arps", "eur", "production", "produksi", "reserves", "cadangan"),
)

_one_call(
    PM_,
    "permeability_stats",
    "permeability_stats",
    text("Permeability averages and heterogeneity", "Rata-rata dan heterogenitas permeabilitas"),
    text(
        "Arithmetic, harmonic and geometric means, Dykstra-Parsons and Lorenz.",
        "Rata-rata aritmetik, harmonik, geometrik, Dykstra-Parsons dan Lorenz.",
    ),
    [
        series("permeability", "Permeability (mD)", "Permeabilitas (mD)"),
        series("thickness", "Layer thickness", "Tebal lapisan", required=False),
    ],
    order=82,
    keywords=("dykstra", "lorenz", "heterogeneity", "heterogenitas"),
)

_one_call(
    ("aerospace",),
    "fit_trajectory",
    "fit_trajectory",
    text("Trajectory: position, velocity, acceleration", "Lintasan: posisi, kecepatan, percepatan"),
    text(
        "Fits position against time and reads off velocity and acceleration with errors.",
        "Memasang posisi terhadap waktu dan membaca kecepatan serta percepatan beserta galatnya.",
    ),
    [
        series("time", "Time", "Waktu"),
        series("position", "Position", "Posisi"),
        integer("degree", "Polynomial degree", "Derajat polinomial", 2, minimum=1, maximum=5),
    ],
    order=60,
    keywords=("tracking", "pelacakan", "velocity", "kecepatan", "orbit"),
)

# ---------------------------------------------------------------------------------------------------
# Geology
# ---------------------------------------------------------------------------------------------------

G = ("geology",)
_one_call(
    G,
    "orientation_stats",
    "orientation_stats",
    text("Strike and dip: mean plane and stereonet", "Jurus dan kemiringan: bidang rata-rata dan stereonet"),
    text(
        "Fisher mean, 95% cone, cluster or girdle, for beds, joints, faults or lineations.",
        "Rata-rata Fisher, kerucut 95%, kluster atau sabuk, untuk perlapisan, kekar, sesar atau liniasi.",
    ),
    [
        series("a", "Strike (or dip direction / trend)", "Jurus (atau arah kemiringan / trend)"),
        series("b", "Dip (or plunge)", "Kemiringan (atau plunge)"),
        choice(
            "kind", "Measured", "Yang diukur", [("planes", "Planes", "Bidang"), ("lines", "Lines", "Garis")]
        ),
        choice(
            "convention",
            "Angle type",
            "Jenis sudut",
            [
                ("strike", "Strike (right-hand rule)", "Jurus (aturan tangan kanan)"),
                ("dip_direction", "Dip direction", "Arah kemiringan"),
            ],
        ),
    ],
    order=10,
    keywords=("stereonet", "fisher", "structural", "struktur", "strike", "dip", "jurus"),
)

_one_call(
    G,
    "circular_stats",
    "circular_stats",
    text("Directions: mean and rose diagram", "Arah: rata-rata dan diagram mawar"),
    text(
        "Mean direction, spread and Rayleigh test, for palaeocurrents or wind.",
        "Arah rata-rata, sebaran dan uji Rayleigh, untuk arus purba atau angin.",
    ),
    [
        series("angles", "Directions (degrees)", "Arah (derajat)"),
        flag("axial", "Axial data (no head or tail)", "Data aksial (tanpa kepala/ekor)"),
    ],
    order=11,
    keywords=("rose", "mawar", "palaeocurrent", "arus purba", "rayleigh", "azimuth"),
)

_one_call(
    G,
    "kuiper_test",
    "kuiper_test",
    text("Are directions spread evenly? (Kuiper)", "Apakah arah tersebar merata? (Kuiper)"),
    text("Tests uniformity round the circle.", "Menguji keseragaman di sekeliling lingkaran."),
    [series("angles", "Directions (degrees)", "Arah (derajat)"), flag("axial", "Axial data", "Data aksial")],
    order=12,
    plot=False,
    keywords=("uniform", "seragam", "kuiper"),
)


def _ww(data: pd.DataFrame | None, v: dict[str, Any]) -> Any:
    d = _data(data)[[v["angles"], v["group"]]].dropna()
    groups = list(d.groupby(v["group"], sort=True))
    return _pm().watson_williams(
        *[g[v["angles"]] for _, g in groups],
        labels=[str(k) for k, _ in groups],
        axial=bool(v.get("axial", False)),
    )


_custom(
    G,
    "watson_williams",
    text("Do groups share one mean direction?", "Apakah kelompok berarah rata-rata sama?"),
    text(
        "Watson-Williams test for two or more groups of directions.",
        "Uji Watson-Williams untuk dua kelompok arah atau lebih.",
    ),
    [
        column("angles", "Directions (degrees)", "Arah (derajat)", NUMBER),
        column("group", "Group", "Kelompok", LABELS),
        flag("axial", "Axial data", "Data aksial"),
    ],
    _ww,
    lambda v: (
        f"groups = data.groupby({v['group']!r})[{v['angles']!r}]\n"
        "pm.watson_williams(*[g for _, g in groups], labels=[str(k) for k, _ in groups])"
    ),
    order=13,
    plot=False,
    keywords=("watson", "two-sample", "dua sampel"),
)

_one_call(
    G,
    "compositional_summary",
    "compositional_summary",
    text(
        "Compositions (oxides, minerals): centre and biplot", "Komposisi (oksida, mineral): pusat dan biplot"
    ),
    text(
        "Geometric-mean centre, variation and log-ratio PCA of parts that add to 100%.",
        "Pusat rata-rata geometrik, variasi dan PCA log-rasio dari bagian yang berjumlah 100%.",
    ),
    [
        Field("columns", "columns", text("Parts (columns)", "Bagian (kolom)"), accepts=NUMBER),
        choice(
            "zeros",
            "Zeros",
            "Nilai nol",
            [("error", "Stop and tell me", "Berhenti dan beri tahu"), ("replace", "Replace them", "Ganti")],
        ),
    ],
    data_arg="data",
    order=20,
    keywords=("coda", "log-ratio", "clr", "ilr", "geochemistry", "geokimia"),
)

_one_call(
    G,
    "ternary",
    "ternary",
    text("Ternary diagram", "Diagram terner"),
    text(
        "Three parts on a triangle (QFL, sand-silt-clay).",
        "Tiga bagian pada segitiga (QFL, pasir-lanau-lempung).",
    ),
    [Field("columns", "columns", text("Exactly 3 parts", "Tepat 3 bagian"), accepts=NUMBER)],
    data_arg="data",
    order=21,
    keywords=("ternary", "terner", "qfl", "triangle", "segitiga"),
)

_one_call(
    G,
    "folk_sandstone",
    "folk_sandstone",
    text("Sandstone name (Folk)", "Nama batupasir (Folk)"),
    text(
        "Folk (1974) class from quartz, feldspar and rock fragments.",
        "Kelas Folk (1974) dari kuarsa, feldspar dan fragmen batuan.",
    ),
    [
        series("quartz", "Quartz", "Kuarsa"),
        series("feldspar", "Feldspar", "Feldspar"),
        series("rock_fragments", "Rock fragments", "Fragmen batuan"),
    ],
    order=22,
    plot=False,
    keywords=("petrography", "petrografi", "arkose", "litharenite"),
)

_one_call(
    G,
    "grain_size",
    "grain_size",
    text("Grain size (sieve) statistics", "Statistik ukuran butir (ayakan)"),
    text(
        "Folk-Ward mean, sorting, skewness and kurtosis, with the cumulative curve.",
        "Rata-rata, sortasi, kemencengan dan kurtosis Folk-Ward, dengan kurva kumulatif.",
    ),
    [
        series("sizes", "Sieve size", "Ukuran ayakan"),
        series("weights", "Weight retained", "Berat tertahan"),
        choice(
            "unit",
            "Size unit",
            "Satuan ukuran",
            [("mm", "mm", "mm"), ("um", "micrometres", "mikrometer"), ("phi", "phi", "phi")],
        ),
    ],
    order=23,
    keywords=("sieve", "ayakan", "sorting", "sortasi", "folk ward", "granulometry"),
)

_one_call(
    G,
    "markov_facies",
    "markov_facies",
    text("Facies order (Markov chain)", "Urutan fasies (rantai Markov)"),
    text(
        "Is the order of beds random, or do some facies follow others?",
        "Apakah urutan lapisan acak, atau fasies tertentu mengikuti yang lain?",
    ),
    [series("sequence", "Facies from bottom to top", "Fasies dari bawah ke atas", LABELS)],
    order=24,
    plot=False,
    keywords=("stratigraphy", "stratigrafi", "markov", "cyclothem", "siklus"),
)

_one_call(
    G,
    "diversity",
    "diversity",
    text("Diversity of fossil or species counts", "Keragaman hitungan fosil atau spesies"),
    text("Shannon, Simpson, Fisher's alpha and rarefaction.", "Shannon, Simpson, alfa Fisher dan rarefaksi."),
    [
        series("counts", "Counts", "Hitungan"),
        series("names", "Species names", "Nama spesies", LABELS, required=False),
        integer("rarefy_to", "Rarefy to n individuals", "Rarefaksi ke n individu", minimum=1),
    ],
    order=25,
    plot=False,
    keywords=("shannon", "simpson", "palaeontology", "paleontologi", "rarefaction"),
)

_one_call(
    G,
    "anomaly_threshold",
    "anomaly_threshold",
    text("Geochemical anomalies: where does background end?", "Anomali geokimia: di mana latar berakhir?"),
    text(
        "Thresholds by five common rules, with a probability plot.",
        "Ambang dengan lima aturan umum, dengan plot probabilitas.",
    ),
    [
        series("values", "Concentration", "Konsentrasi"),
        flag("log", "Use logs (skewed data)", "Pakai log (data menceng)", default=True),
    ],
    order=30,
    keywords=("anomaly", "anomali", "threshold", "ambang", "exploration", "eksplorasi"),
)

_one_call(
    G,
    "pollution_indices",
    "pollution_indices",
    text("Pollution: Igeo and enrichment factor", "Pencemaran: Igeo dan faktor pengayaan"),
    text(
        "Geo-accumulation classes and enrichment against a reference element.",
        "Kelas geo-akumulasi dan pengayaan terhadap unsur acuan.",
    ),
    [
        series("concentration", "Metal concentration", "Konsentrasi logam"),
        number("background", "Background of the metal", "Nilai latar logam", required=True, minimum=1e-12),
        series("reference", "Reference element (Al, Fe)", "Unsur acuan (Al, Fe)", required=False),
        number(
            "reference_background", "Background of the reference", "Nilai latar unsur acuan", minimum=1e-12
        ),
    ],
    order=31,
    plot=False,
    keywords=("igeo", "enrichment", "pengayaan", "heavy metal", "logam berat"),
)

_one_call(
    G,
    "point_count",
    "point_count",
    text("Point counting (modal analysis)", "Hitung titik (analisis modal)"),
    text("Mineral percentages with their uncertainty.", "Persentase mineral beserta ketidakpastiannya."),
    [
        series("counts", "Points counted", "Titik terhitung"),
        series("names", "Mineral names", "Nama mineral", LABELS, required=False),
    ],
    order=32,
    plot=False,
    keywords=("modal", "thin section", "sayatan tipis", "mineral"),
)

_one_call(
    G,
    "weighted_mean",
    "weighted_mean",
    text("Weighted mean age with MSWD", "Umur rata-rata berbobot dengan MSWD"),
    text(
        "Inverse-variance mean of ages (U-Pb, Ar-Ar) and whether they agree.",
        "Rata-rata berbobot umur (U-Pb, Ar-Ar) dan apakah umur-umur itu sepakat.",
    ),
    [
        series("values", "Ages", "Umur"),
        series("errors", "Errors", "Galat"),
        choice("sigma", "Errors are", "Galat berupa", [(1, "1 sigma", "1 sigma"), (2, "2 sigma", "2 sigma")]),
    ],
    order=33,
    plot=False,
    keywords=("geochronology", "geokronologi", "mswd", "age", "umur"),
)

_one_call(
    G,
    "york_fit",
    "york_fit",
    text("Isochron line (York regression)", "Garis isokron (regresi York)"),
    text("A straight line when both x and y have errors.", "Garis lurus ketika x dan y sama-sama bergalat."),
    [
        series("x", "x", "x"),
        series("sx", "Error of x", "Galat x"),
        series("y", "y", "y"),
        series("sy", "Error of y", "Galat y"),
    ],
    order=34,
    keywords=("isochron", "isokron", "york", "errors in variables"),
)

HAZ = ("geology", "geophysics", "civil")
_one_call(
    HAZ,
    "b_value",
    "b_value",
    text("Earthquake sizes: b value", "Ukuran gempa: nilai b"),
    text(
        "How much more common small quakes are, with the magnitude of completeness.",
        "Seberapa lebih sering gempa kecil, dengan magnitudo kelengkapan.",
    ),
    [
        series("magnitudes", "Magnitudes", "Magnitudo"),
        number("mc", "Completeness magnitude (empty = find it)", "Magnitudo kelengkapan (kosong = cari)"),
        number("years", "Years covered", "Lama tahun"),
    ],
    order=40,
    keywords=("gutenberg", "richter", "seismicity", "kegempaan", "magnitude"),
)

_one_call(
    HAZ,
    "omori",
    "omori",
    text("Aftershock decay (Omori)", "Peluruhan gempa susulan (Omori)"),
    text(
        "How fast aftershocks die away after a main shock.",
        "Seberapa cepat gempa susulan mereda setelah gempa utama.",
    ),
    [
        series("times", "Time since the main shock", "Waktu sejak gempa utama"),
        number("end", "End of the window", "Akhir jendela", minimum=0),
    ],
    order=41,
    keywords=("aftershock", "susulan", "omori"),
)

_one_call(
    HAZ,
    "recurrence",
    "recurrence",
    text("Return period to chance over a lifetime", "Periode ulang ke peluang selama umur"),
    text(
        "Chance of at least one event in a window (Poisson).",
        "Peluang paling sedikit satu kejadian dalam jendela waktu (Poisson).",
    ),
    [
        number("return_period", "Return period (years)", "Periode ulang (tahun)", minimum=1e-9),
        number("window", "Window (years)", "Jendela (tahun)", 50.0, minimum=1e-9),
        number(
            "probability_target",
            "Or: chance wanted in the window (0-1)",
            "Atau: peluang yang diinginkan (0-1)",
            minimum=0,
            maximum=1,
        ),
    ],
    order=42,
    plot=False,
    keywords=("return period", "periode ulang", "poisson", "475"),
)

# ---------------------------------------------------------------------------------------------------
# Geophysics
# ---------------------------------------------------------------------------------------------------

GP = ("geophysics",)
_one_call(
    GP,
    "refraction",
    "refraction",
    text("Seismic refraction, two layers", "Refraksi seismik, dua lapis"),
    text(
        "Velocities and depth to the refractor from first arrivals.",
        "Kecepatan dan kedalaman refraktor dari waktu tiba pertama.",
    ),
    [
        series("offset", "Offset (m)", "Jarak (m)"),
        series("time", "First-arrival time (s)", "Waktu tiba pertama (s)"),
    ],
    order=10,
    keywords=("refraction", "refraksi", "velocity", "kecepatan", "seismic", "seismik"),
)

ARRAYS = [
    ("wenner", "Wenner", "Wenner"),
    ("schlumberger", "Schlumberger", "Schlumberger"),
    ("dipole-dipole", "Dipole-dipole", "Dipol-dipol"),
    ("pole-dipole", "Pole-dipole", "Pol-dipol"),
    ("pole-pole", "Pole-pole", "Pol-pol"),
]
_one_call(
    GP,
    "apparent_resistivity",
    "apparent_resistivity",
    text("Apparent resistivity from V and I", "Resistivitas semu dari V dan I"),
    text(
        "Geometric factor times voltage over current for common arrays.",
        "Faktor geometri kali tegangan dibagi arus untuk susunan umum.",
    ),
    [
        series("voltage", "Voltage (V)", "Tegangan (V)"),
        series("current", "Current (A)", "Arus (A)"),
        choice("array", "Array", "Susunan", ARRAYS),
        series("a", "Spacing a (m); AB/2 for Schlumberger", "Spasi a (m); AB/2 untuk Schlumberger"),
        series("n", "n (dipole arrays)", "n (susunan dipol)", required=False),
        series("mn", "MN (Schlumberger)", "MN (Schlumberger)", required=False),
    ],
    order=20,
    plot=False,
    keywords=("resistivity", "resistivitas", "geoelectric", "geolistrik", "ves"),
)

_one_call(
    GP,
    "resistivity_sounding",
    "resistivity_sounding",
    text("Resistivity sounding (VES), two layers", "Sounding resistivitas (VES), dua lapis"),
    text(
        "Top layer resistivity and thickness, and the layer below.",
        "Resistivitas dan tebal lapisan atas, serta lapisan di bawahnya.",
    ),
    [
        series("spacing", "AB/2 or a (m)", "AB/2 atau a (m)"),
        series("apparent", "Apparent resistivity", "Resistivitas semu"),
        choice("array", "Array", "Susunan", ARRAYS[1::-1]),
    ],
    order=21,
    keywords=("ves", "sounding", "geolistrik", "layer", "lapisan"),
)

_one_call(
    GP,
    "regional_residual",
    "regional_residual",
    text("Regional and residual (gravity, magnetics)", "Regional dan residual (gravitasi, magnetik)"),
    text(
        "Removes a smooth polynomial trend to show local anomalies.",
        "Membuang tren polinomial halus untuk menampakkan anomali lokal.",
    ),
    [
        *[Field(f.name, "column", f.label, accepts=NUMBER, send_as="series") for f in XY],
        series("field", "Field value", "Nilai medan"),
        integer("degree", "Trend degree", "Derajat tren", 1, minimum=1, maximum=4),
    ],
    order=30,
    keywords=("gravity", "gravitasi", "magnetic", "magnetik", "bouguer", "residual"),
)

_one_call(
    GP,
    "euler_deconvolution",
    "euler_deconvolution",
    text("Euler deconvolution along a profile", "Dekonvolusi Euler sepanjang lintasan"),
    text("Where the sources are and how deep.", "Di mana sumber berada dan seberapa dalam."),
    [
        series("x", "Distance along the profile", "Jarak sepanjang lintasan"),
        series("field", "Field value", "Nilai medan"),
        number(
            "structural_index",
            "Structural index (0 contact, 1 dyke/cylinder, 2 pipe, 3 sphere)",
            "Indeks struktur (0 kontak, 1 dike/silinder, 2 pipa, 3 bola)",
            1.0,
            minimum=0,
            maximum=3,
        ),
        integer("window", "Window (points)", "Jendela (titik)", 10, minimum=3),
    ],
    order=31,
    keywords=("euler", "depth", "kedalaman", "source", "sumber"),
)


def _locate(data: pd.DataFrame | None, v: dict[str, Any]) -> Any:
    d = _data(data)
    stations = d[[v["x"], v["y"], v["z"]]].to_numpy(float)
    return _pm().locate_event(stations, d[v["arrival"]].to_numpy(float), velocity=v["velocity"])


_custom(
    GP,
    "locate_event",
    text("Locate an earthquake or acoustic event", "Tentukan lokasi gempa atau kejadian akustik"),
    text(
        "Geiger's method from station positions and arrival times (one velocity).",
        "Metode Geiger dari posisi stasiun dan waktu tiba (satu kecepatan).",
    ),
    [
        column("x", "Station x", "x stasiun", NUMBER),
        column("y", "Station y", "y stasiun", NUMBER),
        column("z", "Station depth z (down)", "Kedalaman stasiun z (ke bawah)", NUMS),
        column("arrival", "Arrival time", "Waktu tiba", NUMBER),
        number("velocity", "Wave speed", "Kecepatan gelombang", required=True, minimum=1e-12),
    ],
    _locate,
    lambda v: (
        f"pm.locate_event(data[[{v['x']!r}, {v['y']!r}, {v['z']!r}]].to_numpy(), "
        f"data[{v['arrival']!r}], velocity={v['velocity']!r})"
    ),
    order=40,
    plot=False,
    keywords=("hypocentre", "hiposenter", "geiger", "location", "lokasi", "microseismic"),
)
