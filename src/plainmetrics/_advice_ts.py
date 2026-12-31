"""Decision advice for the time series, system, panel, frontier and curve-fitting checks added in 0.4.0.

Each handler weighs the checks of one family and returns a :class:`Decision` with options A, B, C...,
a pick and its sources, or ``None`` when nothing needs a decision. :func:`register` adds them to
:mod:`plainmetrics.advisor`.
"""

from __future__ import annotations

from ._advice_core import CITE, ISSUES, SOURCES, Decision, Msg, Option, join
from ._result import Result

M = Msg

_SOURCES = {
    "box_jenkins": (
        "Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). Time Series Analysis: Forecasting "
        "and Control (5th ed.). Wiley.",
        "Box et al., 2015",
    ),
    "lutkepohl": (
        "Lütkepohl, H. (2005). New Introduction to Multiple Time Series Analysis. Springer.",
        "Lütkepohl, 2005",
    ),
    "hyndman": (
        "Hyndman, R. J., & Athanasopoulos, G. (2021). Forecasting: Principles and Practice (3rd ed.). OTexts.",
        "Hyndman & Athanasopoulos, 2021",
    ),
    "johansen_1995": (
        "Johansen, S. (1995). Likelihood-Based Inference in Cointegrated Vector Autoregressive Models. Oxford "
        "University Press.",
        "Johansen, 1995",
    ),
    "engle_1982": (
        "Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of "
        "United Kingdom inflation. Econometrica, 50(4), 987-1007.",
        "Engle, 1982",
    ),
    "bollerslev_1986": (
        "Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of "
        "Econometrics, 31(3), 307-327.",
        "Bollerslev, 1986",
    ),
    "engle_ng": (
        "Engle, R. F., & Ng, V. K. (1993). Measuring and testing the impact of news on volatility. Journal of "
        "Finance, 48(5), 1749-1778.",
        "Engle & Ng, 1993",
    ),
    "gjr": (
        "Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). On the relation between the expected value and "
        "the volatility of the nominal excess return on stocks. Journal of Finance, 48(5), 1779-1801.",
        "Glosten et al., 1993",
    ),
    "pss": (
        "Pesaran, M. H., Shin, Y., & Smith, R. J. (2001). Bounds testing approaches to the analysis of level "
        "relationships. Journal of Applied Econometrics, 16(3), 289-326.",
        "Pesaran et al., 2001",
    ),
    "hamilton_1989": (
        "Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the "
        "business cycle. Econometrica, 57(2), 357-384.",
        "Hamilton, 1989",
    ),
    "ang_bekaert": (
        "Ang, A., & Bekaert, G. (2002). Regime switches in interest rates. Journal of Business & Economic "
        "Statistics, 20(2), 163-182.",
        "Ang & Bekaert, 2002",
    ),
    "zellner": (
        "Zellner, A. (1962). An efficient method of estimating seemingly unrelated regressions and tests for "
        "aggregation bias. Journal of the American Statistical Association, 57(298), 348-368.",
        "Zellner, 1962",
    ),
    "breusch_pagan_1980": (
        "Breusch, T. S., & Pagan, A. R. (1980). The Lagrange multiplier test and its applications to model "
        "specification in econometrics. Review of Economic Studies, 47(1), 239-253.",
        "Breusch & Pagan, 1980",
    ),
    "wooldridge_2010": (
        "Wooldridge, J. M. (2010). Econometric Analysis of Cross Section and Panel Data (2nd ed.). MIT Press.",
        "Wooldridge, 2010",
    ),
    "arellano_bond": (
        "Arellano, M., & Bond, S. (1991). Some tests of specification for panel data: Monte Carlo evidence and an "
        "application to employment equations. Review of Economic Studies, 58(2), 277-297.",
        "Arellano & Bond, 1991",
    ),
    "roodman": (
        "Roodman, D. (2009). A note on the theme of too many instruments. Oxford Bulletin of Economics and "
        "Statistics, 71(1), 135-158.",
        "Roodman, 2009",
    ),
    "kumbhakar_lovell": (
        "Kumbhakar, S. C., & Lovell, C. A. K. (2000). Stochastic Frontier Analysis. Cambridge University Press.",
        "Kumbhakar & Lovell, 2000",
    ),
    "waldman": (
        "Waldman, D. M. (1982). A stationary point for the stochastic frontier likelihood. Journal of "
        "Econometrics, 18(2), 275-279.",
        "Waldman, 1982",
    ),
    "bates_watts": (
        "Bates, D. M., & Watts, D. G. (1988). Nonlinear Regression Analysis and Its Applications. Wiley.",
        "Bates & Watts, 1988",
    ),
}

_ISSUES = {
    "ts_stability": ("Stability of the time series model", "Stabilitas model deret waktu"),
    "ts_rank": (
        "Number of long-run links (cointegration rank)",
        "Jumlah hubungan jangka panjang (rank kointegrasi)",
    ),
    "ts_residuals": ("Leftover patterns in the time series errors", "Pola tersisa pada galat deret waktu"),
    "volatility": ("Changing volatility (ARCH and GARCH)", "Volatilitas yang berubah (ARCH dan GARCH)"),
    "long_run": ("Long-run link in the ARDL model", "Hubungan jangka panjang dalam model ARDL"),
    "regimes": ("How clearly the regimes separate", "Seberapa jelas rezim terpisah"),
    "system_link": ("Links between the equations of a system", "Hubungan antar persamaan dalam sistem"),
    "fd_panel": (
        "Serial correlation in a first-difference panel",
        "Korelasi serial pada panel first-difference",
    ),
    "dynamic_panel": ("Dynamic panel GMM (instruments)", "GMM panel dinamis (instrumen)"),
    "frontier": (
        "Is there a frontier gap? (stochastic frontier)",
        "Adakah celah frontier? (stochastic frontier)",
    ),
    "nls_fit": (
        "Shape of the fitted curve (nonlinear least squares)",
        "Bentuk kurva (nonlinear least squares)",
    ),
}

KEY_FAMILY = {
    "ts_stability": "ts_stability",
    "coint_rank": "ts_rank",
    "portmanteau": "ts_residuals",
    "var_normality": "ts_residuals",
    "arch_lm": "volatility",
    "mcleod_li": "volatility",
    "sign_bias": "volatility",
    "garch_persistence": "volatility",
    "bounds_test": "long_run",
    "regime_clarity": "regimes",
    "equation_independence": "system_link",
    "fd_serial": "fd_panel",
    "ab_ar": "dynamic_panel",
    "gmm_overid": "dynamic_panel",
    "instrument_count": "dynamic_panel",
    "sfa_skewness": "frontier",
    "sfa_inefficiency": "frontier",
    "runs_test": "nls_fit",
}

ORDER = list(_ISSUES)


def _opt(letter, label, when, gains, costs, code="", writeup=None) -> Option:
    return Option(
        letter=letter,
        label_msg=M(*label),
        when_msg=M(*when),
        gains_msg=M(*gains),
        costs_msg=M(*costs),
        code=code,
        writeup_msg=M(*writeup) if writeup else None,
    )


def _get(results: list[Result], key: str) -> list[Result]:
    return [r for r in results if r.key == key]


def _flagged(results: list[Result], key: str) -> bool:
    return any(r.problem is True for r in _get(results, key))


def _status(results: list[Result]) -> str:
    flagged = any(r.problem is True for r in results)
    fine = any(r.problem is False for r in results)
    if flagged and fine:
        return "mixed"
    return "problem" if flagged else "unclear"


def _decision(issue, results, options, rec, situation, why, nxt, sources) -> Decision:
    return Decision(
        issue=issue,
        status=_status(results),
        results=results,
        options=options,
        recommended=rec,
        situation_msg=situation if isinstance(situation, Msg) else join(situation),
        why_msg=why,
        next_msg=nxt,
        sources=sources,
    )


# ---------------------------------------------------------------------------------------------------


def _ts_stability(results: list[Result], ctx) -> Decision | None:
    bad = [r for r in _get(results, "ts_stability") if r.problem is not False]
    if not bad:
        return None
    var_like = any(r.details.get("model") in ("var", "vecm") for r in bad)
    options = [
        _opt(
            "A",
            ("Change how often you difference", "Ubah berapa kali Anda melakukan differencing"),
            (
                "a root sits on or near 1: an AR root near 1 asks for one more difference, an MA root near 1 for "
                "one less.",
                "ada akar di atau dekat 1: akar AR dekat 1 meminta satu differencing lagi, akar MA dekat 1 meminta "
                "satu differencing lebih sedikit.",
            ),
            (
                "Forecasts and shock responses settle down instead of drifting away.",
                "Prediksi dan respons guncangan menjadi stabil, tidak menjauh terus.",
            ),
            (
                "Effects are then about changes, not levels, which changes how you read them.",
                "Efek kemudian berbicara tentang perubahan, bukan level, sehingga cara membacanya berubah.",
            ),
            code="pm.stationarity(series)",
        ),
        _opt(
            "B",
            ("Use a long-run (VECM) model", "Gunakan model jangka panjang (VECM)"),
            (
                "this is a VAR of series that wander but may move together.",
                "ini VAR dari deret yang mengembara tetapi mungkin bergerak bersama.",
            ),
            (
                "Keeps the long-run link that differencing every series would throw away.",
                "Menjaga hubungan jangka panjang yang akan hilang bila semua deret di-differencing.",
            ),
            (
                "You must choose the number of long-run links (pm.coint_rank()).",
                "Anda harus memilih jumlah hubungan jangka panjang (pm.coint_rank()).",
            ),
            code="from statsmodels.tsa.vector_ar.vecm import VECM\nVECM(data, k_ar_diff=1, coint_rank=1).fit()",
        ),
        _opt(
            "C",
            (
                "Use fewer lags or a simpler model",
                "Gunakan lebih sedikit lag atau model yang lebih sederhana",
            ),
            (
                "the roots are close to 1 only because the model has many terms.",
                "akar dekat 1 hanya karena model punya banyak suku.",
            ),
            (
                "A smaller model is easier to trust and explain.",
                "Model kecil lebih mudah dipercaya dan dijelaskan.",
            ),
            (
                "It may leave patterns in the errors; check them again.",
                "Bisa meninggalkan pola di galat; periksa lagi.",
            ),
        ),
    ]
    return _decision(
        "ts_stability",
        results,
        options,
        "B" if var_like else "A",
        M(
            "The model is not stable: a root is on or close to 1, so shocks may never fade.",
            "Model tidak stabil: ada akar di atau dekat 1, sehingga guncangan mungkin tidak pernah memudar.",
        ),
        M(
            "A root near 1 usually means the data wander (a unit root), which is fixed by differencing the right "
            "number of times (Box et al., 2015) or, for several series that move together, by a VECM (Lütkepohl, "
            "2005).",
            "Akar dekat 1 biasanya berarti data mengembara (unit root), yang diatasi dengan differencing sebanyak "
            "yang tepat (Box dkk., 2015) atau, untuk beberapa deret yang bergerak bersama, dengan VECM (Lütkepohl, "
            "2005).",
        ),
        M(
            "Refit and run pm.explain() again; the stability check should then pass.",
            "Estimasi ulang dan jalankan pm.explain() lagi; pemeriksaan stabilitas seharusnya lolos.",
        ),
        ["box_jenkins", "lutkepohl"],
    )


def _ts_rank(results: list[Result], ctx) -> Decision | None:
    r = next((x for x in _get(results, "coint_rank") if x.problem), None)
    if r is None:
        return None
    found, used = r.details.get("rank_found"), r.details.get("rank_used")
    options = [
        _opt(
            "A",
            ("Use the number of links the test found", "Gunakan jumlah hubungan yang ditemukan uji"),
            (
                "you have no strong theory about the number of links.",
                "Anda tidak punya teori kuat soal jumlahnya.",
            ),
            (
                "The model matches what the data support, so the long-run effects can be trusted.",
                "Model sesuai dengan dukungan data, sehingga efek jangka panjang bisa dipercaya.",
            ),
            ("The model may differ from the one you planned.", "Model mungkin berbeda dari rencana Anda."),
            code=f"VECM(data, k_ar_diff=1, coint_rank={found}).fit()",
        ),
        _opt(
            "B",
            ("Keep your number and explain why", "Pertahankan jumlah Anda dan jelaskan alasannya"),
            (
                "economic theory clearly says how many links there must be.",
                "teori ekonomi jelas menyebut berapa banyak hubungan yang harus ada.",
            ),
            ("Your model stays tied to theory.", "Model Anda tetap terikat pada teori."),
            (
                "Readers will see that the data do not back it; report the trace test next to it.",
                "Pembaca akan melihat bahwa data tidak mendukungnya; laporkan uji trace di sampingnya.",
            ),
        ),
    ]
    return _decision(
        "ts_rank",
        results,
        options,
        "A",
        M(
            "The model uses {u} long-run link(s), but the trace test finds {f}.",
            "Model memakai {u} hubungan jangka panjang, tetapi uji trace menemukan {f}.",
            u=used,
            f=found,
        ),
        M(
            "With too many links the model invents relations that are not there; with too few it drops real ones "
            "(Johansen, 1995).",
            "Dengan terlalu banyak hubungan, model menciptakan relasi yang tidak ada; dengan terlalu sedikit, model "
            "membuang yang nyata (Johansen, 1995).",
        ),
        M(
            "Refit with the chosen rank and run pm.explain() again.",
            "Estimasi ulang dengan rank pilihan lalu jalankan pm.explain() lagi.",
        ),
        ["johansen_1995", "lutkepohl"],
    )


def _ts_residuals(results: list[Result], ctx) -> Decision | None:
    serial = _flagged(results, "portmanteau")
    normal = _flagged(results, "var_normality")
    if not serial and not normal:
        return None
    parts = []
    if serial:
        parts.append(
            M(
                "The errors still follow a pattern over time, so the model misses some of the dynamics.",
                "Galat masih mengikuti pola dari waktu ke waktu, sehingga model melewatkan sebagian dinamikanya.",
            )
        )
    if normal:
        parts.append(
            M(
                "The errors are not bell-shaped, often because of a few big shocks.",
                "Galat tidak berbentuk lonceng, sering karena beberapa guncangan besar.",
            )
        )
    options = [
        _opt(
            "A",
            ("Add lags", "Tambahkan lag"),
            (
                "the errors still follow a pattern over time.",
                "galat masih mengikuti pola dari waktu ke waktu.",
            ),
            ("The model captures the dynamics it missed.", "Model menangkap dinamika yang terlewat."),
            (
                "More coefficients to estimate, which needs more data.",
                "Lebih banyak koefisien yang diestimasi, sehingga butuh lebih banyak data.",
            ),
            code="model.model.select_order(maxlags=8).summary()  # VAR; for ARIMA compare AIC of nearby orders",
        ),
        _opt(
            "B",
            ("Add dummies for big events or seasons", "Tambahkan dummy untuk peristiwa besar atau musim"),
            (
                "a few dates (a crisis, a policy change) or a season drive the problem.",
                "beberapa tanggal (krisis, perubahan kebijakan) atau musim menjadi penyebab masalah.",
            ),
            (
                "Both patterns and non-normal errors often disappear.",
                "Pola dan galat yang tidak normal sering hilang.",
            ),
            ("You must justify each dummy.", "Anda harus membenarkan setiap dummy."),
        ),
        _opt(
            "C",
            ("Keep the model and use bootstrap intervals", "Pertahankan model dan pakai interval bootstrap"),
            (
                "only normality fails and the sample is large (over about 100 periods).",
                "hanya normalitas yang gagal dan sampel besar (lebih dari sekitar 100 periode).",
            ),
            (
                "Coefficients stay valid; bootstrap intervals for responses do not need bell-shaped errors.",
                "Koefisien tetap sahih; interval bootstrap untuk respons tidak memerlukan galat berbentuk lonceng.",
            ),
            ("Does not fix leftover patterns over time.", "Tidak memperbaiki pola waktu yang tersisa."),
            code="model.irf(10).plot(orth=True)  # with irf_errband_mc for simulated bands",
        ),
    ]
    return _decision(
        "ts_residuals",
        results,
        options,
        "A" if serial else "C",
        parts,
        M(
            "Leftover patterns bias the coefficients and forecasts, so they come first; non-normal errors alone "
            "mainly affect intervals and are handled by the bootstrap (Lütkepohl, 2005).",
            "Pola yang tersisa membuat koefisien dan prediksi bias, jadi diatasi lebih dulu; galat tidak normal saja "
            "terutama memengaruhi interval dan bisa diatasi dengan bootstrap (Lütkepohl, 2005).",
        ),
        M("Refit and run pm.explain() again.", "Estimasi ulang dan jalankan pm.explain() lagi."),
        ["lutkepohl", "box_jenkins"],
    )


def _volatility(results: list[Result], ctx) -> Decision | None:
    arch = _flagged(results, "arch_lm") or _flagged(results, "mcleod_li")
    asym = _flagged(results, "sign_bias")
    pers = [r for r in _get(results, "garch_persistence") if r.problem is not False]
    if not arch and not asym and not pers:
        return None
    parts = []
    if arch:
        parts.append(
            M(
                "Calm and wild periods cluster together: the size of the errors depends on recent errors.",
                "Periode tenang dan bergejolak mengelompok: besar galat bergantung pada galat terakhir.",
            )
        )
    if asym:
        parts.append(
            M(
                "Bad news moves volatility differently from good news of the same size.",
                "Berita buruk menggerakkan volatilitas secara berbeda dari berita baik yang sama besar.",
            )
        )
    if pers:
        parts.append(
            M(
                "Volatility fades very slowly or not at all (persistence near or above 1).",
                "Volatilitas memudar sangat lambat atau tidak sama sekali (persistensi dekat atau di atas 1).",
            )
        )
    options = [
        _opt(
            "A",
            ("Model the volatility with GARCH(1,1)", "Modelkan volatilitas dengan GARCH(1,1)"),
            (
                "the mean model shows volatility clustering.",
                "model rata-rata menunjukkan pengelompokan volatilitas.",
            ),
            (
                "Correct standard errors and a forecast of risk, not just of the mean.",
                "Standard error yang benar dan prediksi risiko, bukan hanya rata-rata.",
            ),
            ("Needs a long series (several hundred points).", "Butuh deret panjang (beberapa ratus titik)."),
            code="from arch import arch_model\narch_model(y, vol='GARCH', p=1, q=1, dist='t').fit(disp='off')",
        ),
        _opt(
            "B",
            ("Use an asymmetric GARCH (GJR)", "Gunakan GARCH asimetris (GJR)"),
            (
                "bad news raises volatility more than good news.",
                "berita buruk menaikkan volatilitas lebih dari berita baik.",
            ),
            (
                "Captures the leverage effect common in stock returns.",
                "Menangkap efek leverage yang umum pada return saham.",
            ),
            (
                "One more parameter to estimate and explain.",
                "Satu parameter lagi untuk diestimasi dan dijelaskan.",
            ),
            code="arch_model(y, vol='GARCH', p=1, o=1, q=1, dist='t').fit(disp='off')",
        ),
        _opt(
            "C",
            ("Check for a break and split the sample", "Periksa patahan dan bagi sampel"),
            (
                "persistence is near or above 1, which often means the level of volatility shifted once.",
                "persistensi dekat atau di atas 1, yang sering berarti tingkat volatilitas bergeser sekali.",
            ),
            (
                "Each part gets a model that fits it; persistence usually drops.",
                "Tiap bagian mendapat model yang cocok; persistensi biasanya turun.",
            ),
            (
                "Fewer points per part, and you must date the break.",
                "Lebih sedikit titik per bagian, dan Anda harus menentukan tanggal patahan.",
            ),
        ),
        _opt(
            "D",
            (
                "Keep the mean model with robust standard errors",
                "Pertahankan model rata-rata dengan standard error robust",
            ),
            (
                "you only care about the mean effects, not about risk.",
                "Anda hanya peduli pada efek rata-rata, bukan risiko.",
            ),
            ("Simple; the coefficients stay as they are.", "Sederhana; koefisien tetap."),
            ("Throws away the information in the volatility.", "Membuang informasi dalam volatilitas."),
            code="model = smf.ols('...', data).fit(cov_type='HAC', cov_kwds={'maxlags': 4})",
        ),
    ]
    rec = "C" if pers else ("B" if asym else "A")
    return _decision(
        "volatility",
        results,
        options,
        rec,
        parts,
        M(
            "Volatility clustering is what GARCH was built for (Engle, 1982; Bollerslev, 1986); asymmetry calls for "
            "GJR (Glosten et al., 1993; Engle & Ng, 1993); persistence near 1 is often a sign of a break.",
            "Pengelompokan volatilitas adalah alasan GARCH dibuat (Engle, 1982; Bollerslev, 1986); asimetri "
            "memerlukan GJR (Glosten dkk., 1993; Engle & Ng, 1993); persistensi dekat 1 sering menandakan patahan.",
        ),
        M(
            "Refit and run pm.explain() on the new model; the McLeod-Li and sign bias checks should then pass.",
            "Estimasi ulang dan jalankan pm.explain() pada model baru; pemeriksaan McLeod-Li dan sign bias "
            "seharusnya lolos.",
        ),
        ["engle_1982", "bollerslev_1986", "gjr", "engle_ng"],
    )


def _long_run(results: list[Result], ctx) -> Decision | None:
    r = next((x for x in _get(results, "bounds_test") if x.problem is not False), None)
    if r is None:
        return None
    inconclusive = r.problem is None
    options = [
        _opt(
            "A",
            ("Model short-run changes only", "Modelkan perubahan jangka pendek saja"),
            (
                "the bounds test says there is no long-run link.",
                "uji bounds menyatakan tidak ada hubungan jangka panjang.",
            ),
            ("An honest model of how changes relate.", "Model yang jujur tentang hubungan antar perubahan."),
            ("No long-run effects to report.", "Tidak ada efek jangka panjang untuk dilaporkan."),
            code="from statsmodels.tsa.ardl import ardl_select_order  # fit on the differenced series",
        ),
        _opt(
            "B",
            ("Settle each variable's order of integration", "Tentukan orde integrasi tiap variabel"),
            ("F falls between the two bounds.", "F berada di antara dua batas."),
            (
                "If all are steady (I(0)) use the lower bound, if all wander (I(1)) the upper bound, and the result "
                "becomes clear.",
                "Bila semua stabil (I(0)) pakai batas bawah, bila semua mengembara (I(1)) batas atas, dan hasilnya "
                "menjadi jelas.",
            ),
            (
                "Unit root tests have low power, so the answer is not always clean.",
                "Uji unit root punya daya rendah, jadi jawabannya tidak selalu bersih.",
            ),
            code="pm.stationarity(data['x'])",
        ),
        _opt(
            "C",
            ("Try a Johansen VECM", "Coba VECM Johansen"),
            (
                "you suspect more than one long-run link among the variables.",
                "Anda menduga ada lebih dari satu hubungan jangka panjang di antara variabel.",
            ),
            (
                "Finds and estimates several links at once.",
                "Menemukan dan mengestimasi beberapa hubungan sekaligus.",
            ),
            ("All series must wander (I(1)).", "Semua deret harus mengembara (I(1))."),
            code="pm.johansen(data)",
        ),
    ]
    return _decision(
        "long_run",
        results,
        options,
        "B" if inconclusive else "A",
        M(
            "The bounds test cannot decide: F lies between the lower and upper bounds."
            if inconclusive
            else "The bounds test finds no long-run link.",
            "Uji bounds tidak bisa memutuskan: F berada di antara batas bawah dan atas."
            if inconclusive
            else "Uji bounds tidak menemukan hubungan jangka panjang.",
        ),
        M(
            "Between the bounds the answer depends on whether the predictors are I(0) or I(1) (Pesaran et al., "
            "2001), so checking them settles it. Without a link, long-run effects have no meaning.",
            "Di antara batas, jawabannya bergantung pada apakah prediktor I(0) atau I(1) (Pesaran dkk., 2001), "
            "jadi memeriksanya akan memutuskan. Tanpa hubungan, efek jangka panjang tidak bermakna.",
        ),
        M(
            "Apply your choice and run the bounds test again.",
            "Terapkan pilihan Anda dan jalankan uji bounds lagi.",
        ),
        ["pss"],
    )


def _regimes(results: list[Result], ctx) -> Decision | None:
    r = next((x for x in _get(results, "regime_clarity") if x.problem is not False), None)
    if r is None:
        return None
    options = [
        _opt(
            "A",
            ("Switch only the intercept", "Hanya intercept yang berganti"),
            (
                "the regimes blur because too much is allowed to change.",
                "rezim kabur karena terlalu banyak yang boleh berubah.",
            ),
            ("Fewer parameters, clearer regimes.", "Lebih sedikit parameter, rezim lebih jelas."),
            ("Slopes are forced to be the same in each regime.", "Kemiringan dipaksa sama di tiap rezim."),
            code="sm.tsa.MarkovRegression(y, k_regimes=2, switching_variance=True).fit()",
        ),
        _opt(
            "B",
            ("Use fewer regimes", "Gunakan lebih sedikit rezim"),
            ("you fitted three or more regimes.", "Anda memakai tiga rezim atau lebih."),
            ("Each regime has more data behind it.", "Tiap rezim didukung lebih banyak data."),
            ("May merge two real states.", "Bisa menggabungkan dua keadaan yang nyata."),
        ),
        _opt(
            "C",
            ("Use a linear model", "Gunakan model linear"),
            ("theory does not demand regimes.", "teori tidak menuntut adanya rezim."),
            ("Simplest to estimate and explain.", "Paling mudah diestimasi dan dijelaskan."),
            ("Misses real shifts if they exist.", "Melewatkan pergeseran yang nyata bila ada."),
        ),
    ]
    return _decision(
        "regimes",
        results,
        options,
        "A",
        M(
            "The model cannot tell its regimes apart clearly (regime classification measure {v}, 50 or more is "
            "weak).",
            "Model tidak bisa membedakan rezimnya dengan jelas (ukuran klasifikasi rezim {v}, 50 atau lebih "
            "berarti lemah).",
            v=f"{r.statistic:.1f}" if r.statistic is not None else "?",
        ),
        M(
            "Regimes are only useful if each period clearly belongs to one (Ang & Bekaert, 2002); a simpler switching "
            "part usually sharpens them (Hamilton, 1989).",
            "Rezim hanya berguna bila tiap periode jelas termasuk satu rezim (Ang & Bekaert, 2002); bagian yang "
            "berganti yang lebih sederhana biasanya mempertajamnya (Hamilton, 1989).",
        ),
        M(
            "Refit, plot the smoothed regime probabilities and run pm.explain() again.",
            "Estimasi ulang, plot probabilitas rezim, lalu jalankan pm.explain() lagi.",
        ),
        ["hamilton_1989", "ang_bekaert"],
    )


def _system_link(results: list[Result], ctx) -> Decision | None:
    if not _flagged(results, "equation_independence"):
        return None
    options = [
        _opt(
            "A",
            ("Estimate each equation on its own", "Estimasi tiap persamaan sendiri-sendiri"),
            (
                "the equations have the same predictors or the link is weak.",
                "persamaan punya prediktor sama atau hubungannya lemah.",
            ),
            (
                "Simpler, and just as good when the errors are unrelated.",
                "Lebih sederhana, dan sama baiknya bila galat tidak berhubungan.",
            ),
            ("No joint tests across equations.", "Tidak ada uji gabungan antar persamaan."),
            code="smf.ols('y1 ~ x1 + x2', data).fit()",
        ),
        _opt(
            "B",
            (
                "Keep the system estimator and report both",
                "Pertahankan estimator sistem dan laporkan keduanya",
            ),
            (
                "your field expects SUR or 3SLS, or you test across equations.",
                "bidang Anda biasa memakai SUR atau 3SLS, atau Anda menguji antar persamaan.",
            ),
            ("Cross-equation tests stay available.", "Uji antar persamaan tetap tersedia."),
            ("No gain in precision here.", "Tidak ada tambahan presisi di sini."),
        ),
    ]
    return _decision(
        "system_link",
        results,
        options,
        "A",
        M(
            "The errors of the equations are not related, so estimating them together adds nothing.",
            "Galat antar persamaan tidak berhubungan, sehingga mengestimasi bersama tidak menambah apa-apa.",
        ),
        M(
            "SUR only beats separate OLS when the errors are related (Zellner, 1962), which the Breusch-Pagan LM test "
            "rejects here (Breusch & Pagan, 1980).",
            "SUR hanya lebih baik dari OLS terpisah bila galatnya berhubungan (Zellner, 1962), dan uji LM "
            "Breusch-Pagan menolak itu di sini (Breusch & Pagan, 1980).",
        ),
        M("Either choice keeps the coefficients valid.", "Kedua pilihan menjaga koefisien tetap sahih."),
        ["zellner", "breusch_pagan_1980"],
    )


def _fd_panel(results: list[Result], ctx) -> Decision | None:
    r = next((x for x in _get(results, "fd_serial") if x.problem), None)
    if r is None:
        return None
    p_fe = r.details.get("p_value_fe")
    both = p_fe is not None and p_fe < ctx.alpha
    options = [
        _opt(
            "A",
            ("Use fixed effects instead", "Gunakan fixed effects"),
            (
                "the test says the original errors do not wander.",
                "uji menunjukkan galat asli tidak mengembara.",
            ),
            (
                "More precise than first differences in this case.",
                "Lebih presisi daripada first difference dalam kasus ini.",
            ),
            (
                "Fixed effects need all periods to be comparable.",
                "Fixed effects butuh semua periode sebanding.",
            ),
            code="PanelOLS.from_formula('y ~ x + EntityEffects', data).fit(cov_type='clustered', cluster_entity=True)",
        ),
        _opt(
            "B",
            (
                "Keep first differences with clustered standard errors",
                "Pertahankan first difference dengan standard error terkluster",
            ),
            (
                "both fixed effects and first differences show correlated errors.",
                "fixed effects dan first difference sama-sama menunjukkan galat berkorelasi.",
            ),
            ("Standard errors are honest whatever the pattern.", "Standard error jujur apa pun polanya."),
            ("The estimate is less precise than it could be.", "Estimasi kurang presisi dari yang mungkin."),
            code="FirstDifferenceOLS.from_formula('y ~ x', data).fit(cov_type='clustered', cluster_entity=True)",
        ),
    ]
    return _decision(
        "fd_panel",
        results,
        options,
        "B" if both else "A",
        M(
            "The first-differenced errors are correlated, so differencing removed more than it should.",
            "Galat hasil first difference berkorelasi, sehingga differencing menghapus lebih dari seharusnya.",
        ),
        M(
            "First differences are best when the original errors wander; when they do not, fixed effects are more "
            "precise, and when neither fits, clustered errors keep inference valid (Wooldridge, 2010, Ch. 10).",
            "First difference paling baik bila galat asli mengembara; bila tidak, fixed effects lebih presisi, dan "
            "bila keduanya tidak cocok, galat terkluster menjaga inferensi tetap sahih (Wooldridge, 2010, Bab 10).",
        ),
        M("Refit and compare the coefficients.", "Estimasi ulang dan bandingkan koefisiennya."),
        ["wooldridge_2010"],
    )


def _dynamic_panel(results: list[Result], ctx) -> Decision | None:
    ar2 = any(r.problem is True and r.details.get("order") == 2 for r in _get(results, "ab_ar"))
    over = _flagged(results, "gmm_overid")
    too_good = any(r.problem is None for r in _get(results, "gmm_overid"))
    many = _flagged(results, "instrument_count")
    if not (ar2 or over or too_good or many):
        return None
    parts = []
    if ar2:
        parts.append(
            M(
                "The errors are correlated at order 2, so the level two periods back is not a valid instrument.",
                "Galat berkorelasi pada orde 2, sehingga level dua periode sebelumnya bukan instrumen yang sahih.",
            )
        )
    if over:
        parts.append(
            M(
                "The overidentification test rejects the instruments.",
                "Uji overidentifikasi menolak instrumen.",
            )
        )
    if many or too_good:
        parts.append(
            M(
                "There are too many instruments, which weakens the overidentification test (a p-value near 1 is a "
                "warning, not good news).",
                "Instrumen terlalu banyak, yang melemahkan uji overidentifikasi (p-value dekat 1 adalah peringatan, "
                "bukan kabar baik).",
            )
        )
    options = [
        _opt(
            "A",
            (
                "Start the instruments one lag later or add a lag of y",
                "Mulai instrumen satu lag lebih jauh atau tambah lag y",
            ),
            (
                "the order-2 test or the overidentification test fails.",
                "uji orde 2 atau uji overidentifikasi gagal.",
            ),
            ("Instruments become valid again.", "Instrumen kembali sahih."),
            (
                "Weaker instruments and fewer usable periods.",
                "Instrumen lebih lemah dan periode yang bisa dipakai lebih sedikit.",
            ),
            code="pm.arellano_bond(data, 'y', exog, entity='id', time='year', gmm_lags=(3, None))",
        ),
        _opt(
            "B",
            ("Limit the instruments", "Batasi instrumen"),
            ("the instruments outnumber the units.", "jumlah instrumen melebihi jumlah unit."),
            (
                "Tests regain their power and two-step errors are less biased.",
                "Uji kembali bertenaga dan galat dua langkah kurang bias.",
            ),
            (
                "Less information used, so slightly wider intervals.",
                "Lebih sedikit informasi dipakai, jadi interval sedikit lebih lebar.",
            ),
            code="pm.arellano_bond(data, 'y', exog, entity='id', time='year', gmm_lags=(2, 4))",
        ),
        _opt(
            "C",
            ("Report one-step results with robust errors", "Laporkan hasil satu langkah dengan galat robust"),
            ("the two-step results look too precise.", "hasil dua langkah tampak terlalu presisi."),
            ("Safer standard errors in small samples.", "Standard error lebih aman pada sampel kecil."),
            ("Less efficient than two-step.", "Kurang efisien dibanding dua langkah."),
            code="pm.arellano_bond(data, 'y', exog, entity='id', time='year', two_step=False)",
        ),
    ]
    return _decision(
        "dynamic_panel",
        results,
        options,
        "A" if (ar2 or over) else "B",
        parts,
        M(
            "Valid instruments come first: order-2 correlation or a failed overidentification test mean the lags in "
            "use are not clean (Arellano & Bond, 1991). Too many instruments make those tests look better than they "
            "are, so keep them below the number of units (Roodman, 2009).",
            "Instrumen yang sahih nomor satu: korelasi orde 2 atau uji overidentifikasi yang gagal berarti lag yang "
            "dipakai tidak bersih (Arellano & Bond, 1991). Instrumen terlalu banyak membuat uji itu tampak lebih "
            "baik dari kenyataan, jadi jaga di bawah jumlah unit (Roodman, 2009).",
        ),
        M("Refit and run pm.explain() again.", "Estimasi ulang dan jalankan pm.explain() lagi."),
        ["arellano_bond", "roodman"],
    )


def _frontier(results: list[Result], ctx) -> Decision | None:
    skew = _flagged(results, "sfa_skewness")
    none = _flagged(results, "sfa_inefficiency")
    if not skew and not none:
        return None
    options = [
        _opt(
            "A",
            ("Use ordinary least squares", "Gunakan ordinary least squares"),
            ("the data show no gap below the frontier.", "data tidak menunjukkan celah di bawah frontier."),
            (
                "Simple and honest: all units are treated as efficient.",
                "Sederhana dan jujur: semua unit dianggap efisien.",
            ),
            ("No efficiency scores to report.", "Tidak ada skor efisiensi untuk dilaporkan."),
            code="sm.OLS(np.log(data['y']), sm.add_constant(np.log(data[['x1', 'x2']]))).fit()",
        ),
        _opt(
            "B",
            ("Check the model's form and sign", "Periksa bentuk dan tanda model"),
            (
                "you expected inefficiency: a cost frontier needs cost=True, and a translog form may fit better.",
                "Anda mengharapkan inefisiensi: frontier biaya perlu cost=True, dan bentuk translog mungkin lebih cocok.",
            ),
            ("The gap may appear once the shape is right.", "Celah bisa muncul setelah bentuknya tepat."),
            ("More terms to estimate.", "Lebih banyak suku yang diestimasi."),
            code="pm.sfa(np.log(data['cost']), np.log(data[['q', 'w']]), cost=True)",
        ),
        _opt(
            "C",
            ("Use DEA instead", "Gunakan DEA"),
            (
                "you want efficiency scores without assuming a shape for the errors.",
                "Anda ingin skor efisiensi tanpa asumsi bentuk galat.",
            ),
            ("No distribution to choose.", "Tidak ada distribusi yang harus dipilih."),
            ("All noise counts as inefficiency.", "Semua noise dihitung sebagai inefisiensi."),
            code="pm.dea(inputs, outputs)",
        ),
    ]
    return _decision(
        "frontier",
        results,
        options,
        "B" if skew and not none else "A",
        M(
            "The errors lean the wrong way, so the model finds no units below the frontier."
            if skew
            else "The likelihood ratio test finds no gap below the frontier.",
            "Galat condong ke arah yang salah, sehingga model tidak menemukan unit di bawah frontier."
            if skew
            else "Uji likelihood ratio tidak menemukan celah di bawah frontier.",
        ),
        M(
            "With the wrong skew the frontier estimate collapses to OLS (Waldman, 1982); a wrong sign or form is the "
            "usual cause when you expect a gap (Kumbhakar & Lovell, 2000).",
            "Dengan kemiringan yang salah, estimasi frontier menjadi sama dengan OLS (Waldman, 1982); tanda atau "
            "bentuk yang salah adalah penyebab biasa bila Anda mengharapkan celah (Kumbhakar & Lovell, 2000).",
        ),
        M(
            "Apply your choice and run pm.explain() again.",
            "Terapkan pilihan Anda dan jalankan pm.explain() lagi.",
        ),
        ["waldman", "kumbhakar_lovell"],
    )


def _nls_fit(results: list[Result], ctx) -> Decision | None:
    if not _flagged(results, "runs_test"):
        return None
    options = [
        _opt(
            "A",
            ("Try another curve shape", "Coba bentuk kurva lain"),
            (
                "the points sit above the curve in some places and below it in others.",
                "titik berada di atas kurva di beberapa tempat dan di bawahnya di tempat lain.",
            ),
            ("A curve that follows the data.", "Kurva yang mengikuti data."),
            ("You must justify the new shape.", "Anda harus membenarkan bentuk baru."),
            code="pm.nls(new_func, x, y, start=[...])",
        ),
        _opt(
            "B",
            ("Add a term or a group effect", "Tambah suku atau efek kelompok"),
            (
                "the data hold groups (treated vs untreated, for example).",
                "data berisi kelompok (misalnya diberi perlakuan vs tidak).",
            ),
            ("Each group gets its own curve.", "Tiap kelompok mendapat kurvanya sendiri."),
            ("More parameters to estimate.", "Lebih banyak parameter untuk diestimasi."),
        ),
    ]
    return _decision(
        "nls_fit",
        results,
        options,
        "A",
        M(
            "The errors come in runs: the curve misses the data in a regular way.",
            "Galat datang berderet: kurva meleset dari data secara teratur.",
        ),
        M(
            "Runs of same-sign errors mean the curve's shape is wrong, which biases the parameters (Bates & Watts, "
            "1988).",
            "Deretan galat bertanda sama berarti bentuk kurva salah, yang membuat parameter bias (Bates & Watts, "
            "1988).",
        ),
        M(
            "Plot the curve over the data, refit and run pm.explain() again.",
            "Plot kurva di atas data, estimasi ulang, lalu jalankan pm.explain() lagi.",
        ),
        ["bates_watts"],
    )


HANDLERS = {
    "ts_stability": _ts_stability,
    "ts_rank": _ts_rank,
    "ts_residuals": _ts_residuals,
    "volatility": _volatility,
    "long_run": _long_run,
    "regimes": _regimes,
    "system_link": _system_link,
    "fd_panel": _fd_panel,
    "dynamic_panel": _dynamic_panel,
    "frontier": _frontier,
    "nls_fit": _nls_fit,
}


def register(key_family: dict, order: list, handlers: dict) -> None:
    """Add these families to the advisor's tables (idempotent)."""
    for k, v in _SOURCES.items():
        SOURCES.setdefault(k, v[0])
        CITE.setdefault(k, v[1])
    for issue, titles in _ISSUES.items():
        ISSUES.setdefault(issue, titles)
    for key, fam in KEY_FAMILY.items():
        key_family.setdefault(key, fam)
    for fam in ORDER:
        if fam not in order:
            order.append(fam)
    for fam, handler in HANDLERS.items():
        handlers.setdefault(fam, handler)
