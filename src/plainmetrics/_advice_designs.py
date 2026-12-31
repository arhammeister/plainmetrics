"""Decision advice for the families added in 0.4.0: survival models, research
designs (difference-in-differences, matching), spatial dependence and PPML.

Each handler weighs the checks of one family and returns a :class:`Decision`
with options A, B, C..., a pick and its sources, or ``None`` when nothing
needs a decision. :func:`register` adds them to :mod:`plainmetrics.advisor`.
"""

from __future__ import annotations

from ._advice_core import CITE, ISSUES, SOURCES, Decision, Msg, Option, join
from ._result import Result

M = Msg

_SOURCES = {
    "grambsch_therneau": (
        "Grambsch, P. M., & Therneau, T. M. (1994). Proportional hazards tests and diagnostics based on weighted "
        "residuals. Biometrika, 81(3), 515-526.",
        "Grambsch & Therneau, 1994",
    ),
    "therneau_grambsch": (
        "Therneau, T. M., & Grambsch, P. M. (2000). Modeling Survival Data: Extending the Cox Model. Springer.",
        "Therneau & Grambsch, 2000",
    ),
    "peduzzi": (
        "Peduzzi, P., Concato, J., Feinstein, A. R., & Holford, T. R. (1995). Importance of events per independent "
        "variable in proportional hazards regression analysis II. Journal of Clinical Epidemiology, 48(12), "
        "1503-1510.",
        "Peduzzi et al., 1995",
    ),
    "burnham_anderson": (
        "Burnham, K. P., & Anderson, D. R. (2002). Model Selection and Multimodel Inference (2nd ed.). Springer.",
        "Burnham & Anderson, 2002",
    ),
    "angrist_pischke": (
        "Angrist, J. D., & Pischke, J.-S. (2009). Mostly Harmless Econometrics. Princeton University Press.",
        "Angrist & Pischke, 2009",
    ),
    "roth": (
        "Roth, J., Sant'Anna, P. H. C., Bilinski, A., & Poe, J. (2023). What's trending in difference-in-"
        "differences? Journal of Econometrics, 235(2), 2218-2244.",
        "Roth et al., 2023",
    ),
    "goodman_bacon": (
        "Goodman-Bacon, A. (2021). Difference-in-differences with variation in treatment timing. Journal of "
        "Econometrics, 225(2), 254-277.",
        "Goodman-Bacon, 2021",
    ),
    "callaway_santanna": (
        "Callaway, B., & Sant'Anna, P. H. C. (2021). Difference-in-differences with multiple time periods. "
        "Journal of Econometrics, 225(2), 200-230.",
        "Callaway & Sant'Anna, 2021",
    ),
    "austin": (
        "Austin, P. C. (2011). An introduction to propensity score methods for reducing the effects of "
        "confounding in observational studies. Multivariate Behavioral Research, 46(3), 399-424.",
        "Austin, 2011",
    ),
    "stuart": (
        "Stuart, E. A. (2010). Matching methods for causal inference: A review and a look forward. Statistical "
        "Science, 25(1), 1-21.",
        "Stuart, 2010",
    ),
    "crump": (
        "Crump, R. K., Hotz, V. J., Imbens, G. W., & Mitnik, O. A. (2009). Dealing with limited overlap in "
        "estimation of average treatment effects. Biometrika, 96(1), 187-199.",
        "Crump et al., 2009",
    ),
    "anselin": ("Anselin, L. (1988). Spatial Econometrics: Methods and Models. Kluwer.", "Anselin, 1988"),
    "anselin_1996": (
        "Anselin, L., Bera, A. K., Florax, R., & Yoon, M. J. (1996). Simple diagnostic tests for spatial "
        "dependence. Regional Science and Urban Economics, 26(1), 77-104.",
        "Anselin et al., 1996",
    ),
    "lesage_pace": (
        "LeSage, J., & Pace, R. K. (2009). Introduction to Spatial Econometrics. CRC Press.",
        "LeSage & Pace, 2009",
    ),
    "santos_silva": (
        "Santos Silva, J. M. C., & Tenreyro, S. (2006). The log of gravity. Review of Economics and Statistics, "
        "88(4), 641-658.",
        "Santos Silva & Tenreyro, 2006",
    ),
    "yotov": (
        "Yotov, Y. V., Piermartini, R., Monteiro, J.-A., & Larch, M. (2016). An Advanced Guide to Trade Policy "
        "Analysis: The Structural Gravity Model. WTO and UNCTAD.",
        "Yotov et al., 2016",
    ),
}

_ISSUES = {
    "survival": ("Cox model assumptions (proportional hazards)", "Asumsi model Cox (proportional hazards)"),
    "survival_shape": ("Shape of the parametric survival model", "Bentuk model survival parametrik"),
    "did": ("Difference-in-differences design", "Desain difference-in-differences"),
    "matching": ("Balance after matching or weighting", "Keseimbangan setelah pencocokan atau pembobotan"),
    "spatial": ("Spatial dependence", "Ketergantungan spasial"),
    "gravity": ("Shape of the PPML model", "Bentuk model PPML"),
}

KEY_FAMILY = {
    "proportional_hazards": "survival",
    "events_per_variable": "survival",
    "censoring": "survival",
    "survival_distribution": "survival_shape",
    "weibull_shape": "survival_shape",
    "parallel_trends": "did",
    "staggered": "did",
    "clusters": "did",
    "balance": "matching",
    "overlap": "matching",
    "unmatched": "matching",
    "morans_i_resid": "spatial",
    "lm_lmerr": "spatial",
    "lm_lmlag": "spatial",
    "lm_rlmerr": "spatial",
    "lm_rlmlag": "spatial",
    "lm_sarma": "spatial",
    "lm_resid_lag": "spatial",
    "ppml_reset": "gravity",
}

ORDER = ["survival", "survival_shape", "did", "matching", "spatial", "gravity"]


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


def _status(results: list[Result]) -> str | None:
    flagged = [r for r in results if r.problem is True]
    fine = [r for r in results if r.problem is False]
    if flagged and fine:
        return "mixed"
    if flagged:
        return "problem"
    if any(r.problem is None for r in results):
        return "unclear"
    return None


def _by(results):
    return {r.key: [x for x in results if x.key == r.key] for r in results}


# ---------------------------------------------------------------------------------------------------


def _survival(results: list[Result], ctx) -> Decision | None:
    ph = [r for r in results if r.key == "proportional_hazards"]
    terms = [r for r in ph if r.details.get("term") != "GLOBAL" and r.problem]
    glob = next((r for r in ph if r.details.get("term") == "GLOBAL"), None)
    epv = next((r for r in results if r.key == "events_per_variable"), None)
    few = epv is not None and epv.problem
    if not terms and not (glob and glob.problem) and not few:
        return None
    parts = []
    names = [str(r.details.get("term")) for r in terms]
    if terms:
        parts.append(
            M(
                "The effect of {names} drifts over time, so a single hazard ratio averages a changing effect.",
                "Pengaruh {names} bergeser dari waktu ke waktu, sehingga satu hazard ratio merata-ratakan pengaruh "
                "yang berubah.",
                names=", ".join(names),
            )
        )
    elif glob is not None and glob.problem:
        parts.append(
            M(
                "The model as a whole fails the proportional hazards check, though no single term does clearly.",
                "Model secara keseluruhan gagal dalam pemeriksaan proportional hazards, meski tidak ada satu istilah "
                "yang jelas gagal.",
            )
        )
    if few:
        parts.append(
            M(
                "There are also few events per coefficient, which makes every check here less steady (Peduzzi et "
                "al., 1995).",
                "Jumlah kejadian per koefisien juga sedikit, sehingga setiap pemeriksaan di sini kurang stabil "
                "(Peduzzi dkk., 1995).",
            )
        )
    first = names[0] if names else "x"
    options = [
        _opt(
            "A",
            ("Stratify on the drifting variable", "Stratifikasi variabel yang bergeser"),
            (
                "it is a control variable whose own effect you do not need.",
                "variabel itu hanya pengendali dan pengaruhnya sendiri tidak Anda butuhkan.",
            ),
            (
                "Each level gets its own baseline hazard, so its drift no longer matters; other hazard ratios stay valid.",
                "Tiap level mendapat baseline hazard sendiri, sehingga pergeserannya tidak lagi berpengaruh; hazard ratio lain tetap sahih.",
            ),
            (
                "You lose the hazard ratio of that variable, and it must be a category (or cut into groups).",
                "Anda kehilangan hazard ratio variabel itu, dan variabel itu harus berupa kategori (atau dibagi ke kelompok).",
            ),
            code=f"pm.cox('...', data, time='time', event='event', strata='{first}')",
            writeup=(
                "Because its effect was not constant over time, the model was stratified on this variable.",
                "Karena pengaruhnya tidak konstan dari waktu ke waktu, model distratifikasi menurut variabel ini.",
            ),
        ),
        _opt(
            "B",
            ("Split follow-up into periods", "Bagi masa pengamatan menjadi periode"),
            (
                "you need the effect of that variable and want to show how it changes.",
                "Anda membutuhkan pengaruh variabel itu dan ingin menunjukkan perubahannya.",
            ),
            (
                "A separate hazard ratio for early and late follow-up, which is often a finding in itself.",
                "Hazard ratio terpisah untuk masa awal dan akhir, yang sering menjadi temuan tersendiri.",
            ),
            (
                "You choose the cut points, and the model gets more complex.",
                "Anda harus memilih titik potong, dan model menjadi lebih rumit.",
            ),
            writeup=(
                "The effect was allowed to differ between early and late follow-up.",
                "Pengaruh dibiarkan berbeda antara masa pengamatan awal dan akhir.",
            ),
        ),
        _opt(
            "C",
            ("Use a parametric model instead", "Gunakan model parametrik"),
            (
                "you think in terms of time to the event rather than risk at each moment.",
                "Anda berpikir tentang waktu sampai kejadian, bukan risiko pada setiap saat.",
            ),
            (
                "Time ratios need no proportional hazards assumption (log-normal, log-logistic).",
                "Rasio waktu tidak memerlukan asumsi proportional hazards (log-normal, log-logistik).",
            ),
            (
                "You must pick a shape for the risk over time and check it.",
                "Anda harus memilih bentuk risiko dari waktu ke waktu dan memeriksanya.",
            ),
            code="pm.survival_regression('...', data, time='time', event='event', dist='lognormal')",
        ),
    ]
    rec: str | None = "A" if terms else "B"
    why = M(
        "Stratifying is the simplest fix that keeps the other hazard ratios valid (Therneau & Grambsch, 2000, Ch. 6). "
        "If you need the drifting effect itself, split follow-up (B).",
        "Stratifikasi adalah perbaikan paling sederhana yang menjaga hazard ratio lain tetap sahih (Therneau & "
        "Grambsch, 2000, Bab 6). Jika Anda membutuhkan pengaruh yang bergeser itu sendiri, bagi masa pengamatan (B).",
    )
    if few and not terms and not (glob and glob.problem):
        rec = None
        why = M(
            "The only issue is the number of events, so use fewer predictors or follow the cases for longer.",
            "Satu-satunya masalah adalah jumlah kejadian, jadi gunakan lebih sedikit prediktor atau amati kasus lebih lama.",
        )
    return Decision(
        issue="survival",
        status=_status(results) or "problem",
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Look at report.plot() for the residuals over time, apply your choice and run the check again.",
            "Lihat report.plot() untuk residual dari waktu ke waktu, terapkan pilihan Anda dan jalankan pemeriksaan lagi.",
        ),
        sources=["grambsch_therneau", "therneau_grambsch", "peduzzi"],
    )


def _survival_shape(results: list[Result], ctx) -> Decision | None:
    dist = next((r for r in results if r.key == "survival_distribution"), None)
    if dist is None or not dist.problem:
        return None
    best = dist.details.get("best", "weibull")
    return Decision(
        issue="survival_shape",
        status="problem",
        results=results,
        options=[
            _opt(
                "A",
                ("Switch to the best-fitting shape", "Beralih ke bentuk yang paling cocok"),
                ("the gap in AIC is clear (more than 2).", "selisih AIC jelas (lebih dari 2)."),
                (
                    "Time ratios and predictions rest on a shape that fits the data.",
                    "Rasio waktu dan prediksi bertumpu pada bentuk yang cocok dengan data.",
                ),
                (
                    "The hazard-ratio reading is lost if the best shape is log-normal or log-logistic.",
                    "Tafsiran hazard ratio hilang bila bentuk terbaik adalah log-normal atau log-logistik.",
                ),
                code=f"pm.survival_regression('...', data, time='time', event='event', dist='{best}')",
            ),
            _opt(
                "B",
                ("Use a Cox model", "Gunakan model Cox"),
                (
                    "you only need hazard ratios, not predicted times.",
                    "Anda hanya butuh hazard ratio, bukan prediksi waktu.",
                ),
                (
                    "No shape to choose for the risk over time.",
                    "Tidak perlu memilih bentuk risiko dari waktu ke waktu.",
                ),
                (
                    "No predicted times, and the proportional hazards assumption must hold.",
                    "Tidak ada prediksi waktu, dan asumsi proportional hazards harus terpenuhi.",
                ),
                code="pm.cox('...', data, time='time', event='event')",
            ),
        ],
        recommended="A",
        situation_msg=M(
            "Another shape for the risk over time fits clearly better than the one chosen.",
            "Bentuk risiko lain jelas lebih cocok daripada yang dipilih.",
        ),
        why_msg=M(
            "AIC compares the shapes on the same data; a gap above 2 is clear support (Burnham & Anderson, 2002).",
            "AIC membandingkan bentuk-bentuk pada data yang sama; selisih di atas 2 adalah dukungan yang jelas "
            "(Burnham & Anderson, 2002).",
        ),
        next_msg=M(
            "Refit with the best shape and see whether the time ratios change.",
            "Estimasi ulang dengan bentuk terbaik dan lihat apakah rasio waktunya berubah.",
        ),
        sources=["burnham_anderson"],
    )


def _did(results: list[Result], ctx) -> Decision | None:
    pre = [r for r in results if r.key == "parallel_trends"]
    stag = next((r for r in results if r.key == "staggered"), None)
    cl = next((r for r in results if r.key == "clusters"), None)
    apart = any(r.problem for r in pre)
    staggered = stag is not None and stag.problem
    few = cl is not None and cl.problem is True
    if not (apart or staggered or few):
        return None
    parts = []
    if apart:
        parts.append(
            M(
                "The groups were already moving apart before treatment, which breaks the parallel trends assumption.",
                "Kelompok-kelompok sudah bergerak menjauh sebelum perlakuan, yang melanggar asumsi tren sejajar.",
            )
        )
    if staggered:
        parts.append(
            M(
                "Treatment starts at different times, so two-way fixed effects can compare treated units with "
                "already-treated ones (Goodman-Bacon, 2021).",
                "Perlakuan dimulai pada waktu berbeda, sehingga two-way fixed effects bisa membandingkan unit "
                "perlakuan dengan unit yang sudah lebih dulu diberi perlakuan (Goodman-Bacon, 2021).",
            )
        )
    if few:
        parts.append(
            M(
                "There are few clusters, so the clustered standard errors are too small (Cameron & Miller, 2015).",
                "Jumlah klaster sedikit, sehingga standard error klaster terlalu kecil (Cameron & Miller, 2015).",
            )
        )
    options = [
        _opt(
            "A",
            ("Use a heterogeneity-robust estimator", "Gunakan estimator yang tahan heterogenitas"),
            ("treatment starts at different times.", "perlakuan dimulai pada waktu berbeda."),
            (
                "Each group is compared only with not-yet or never-treated units, so the estimate cannot flip sign.",
                "Tiap kelompok hanya dibandingkan dengan unit yang belum atau tidak pernah diberi perlakuan, sehingga tanda estimasi tidak bisa terbalik.",
            ),
            (
                "Needs a dedicated package (for example the R package 'did') and more explanation.",
                "Membutuhkan paket khusus (misalnya paket R 'did') dan penjelasan lebih panjang.",
            ),
            writeup=(
                "Because treatment timing was staggered, the Callaway and Sant'Anna (2021) estimator was used.",
                "Karena waktu perlakuan bertahap, digunakan estimator Callaway dan Sant'Anna (2021).",
            ),
        ),
        _opt(
            "B",
            (
                "Improve the comparison group or add trends",
                "Perbaiki kelompok pembanding atau tambahkan tren",
            ),
            ("the groups drift apart before treatment.", "kelompok bergerak menjauh sebelum perlakuan."),
            (
                "Controls that move like the treated units make the parallel trends assumption believable.",
                "Kontrol yang bergerak seperti unit perlakuan membuat asumsi tren sejajar lebih meyakinkan.",
            ),
            (
                "Unit-specific trends can soak up part of a real effect, and matching can drop units.",
                "Tren khusus tiap unit bisa menyerap sebagian efek nyata, dan pencocokan bisa membuang unit.",
            ),
            code="pm.match(data, 'treated', ['size', 'region'])  # then rerun pm.did on the matched units",
        ),
        _opt(
            "C",
            ("Use a wild cluster bootstrap", "Gunakan wild cluster bootstrap"),
            ("there are fewer than about 30 clusters.", "jumlah klaster kurang dari sekitar 30."),
            (
                "p-values that stay accurate with few clusters.",
                "p-value yang tetap akurat dengan sedikit klaster.",
            ),
            (
                "Takes more computing and is not built into plainmetrics yet.",
                "Butuh komputasi lebih dan belum tersedia di plainmetrics.",
            ),
        ),
    ]
    rec = "A" if staggered else ("B" if apart else "C")
    why = {
        "A": M(
            "With staggered timing the two-way fixed effects estimate can be biased even when trends are parallel "
            "(Goodman-Bacon, 2021; Callaway & Sant'Anna, 2021).",
            "Dengan waktu bertahap, estimasi two-way fixed effects bisa bias meski trennya sejajar (Goodman-Bacon, "
            "2021; Callaway & Sant'Anna, 2021).",
        ),
        "B": M(
            "The estimate is only causal if the groups would have moved in parallel; a better-matched comparison "
            "group is the most direct fix (Roth et al., 2023).",
            "Estimasi hanya bersifat sebab-akibat jika kelompok akan bergerak sejajar; kelompok pembanding yang "
            "lebih sepadan adalah perbaikan paling langsung (Roth dkk., 2023).",
        ),
        "C": M(
            "With few clusters, ordinary clustered errors understate uncertainty; the wild bootstrap fixes this "
            "(Cameron & Miller, 2015).",
            "Dengan sedikit klaster, standard error klaster biasa meremehkan ketidakpastian; wild bootstrap "
            "memperbaikinya (Cameron & Miller, 2015).",
        ),
    }[rec]
    return Decision(
        issue="did",
        status=_status(results) or "problem",
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Plot the event study (pm.event_study(...).plot()) and report what you chose and why.",
            "Gambar event study (pm.event_study(...).plot()) dan laporkan pilihan Anda beserta alasannya.",
        ),
        sources=["angrist_pischke", "roth", "goodman_bacon", "callaway_santanna", "cameron_miller"],
    )


def _matching(results: list[Result], ctx) -> Decision | None:
    bal = next((r for r in results if r.key == "balance"), None)
    ov = next((r for r in results if r.key == "overlap"), None)
    unbal = bal is not None and bal.problem
    poor = ov is not None and ov.problem
    if not (unbal or poor):
        return None
    parts = []
    if unbal:
        parts.append(
            M(
                "Some covariates are still unbalanced: {names}.",
                "Beberapa kovariat masih belum seimbang: {names}.",
                names=", ".join(map(str, (bal.details if bal else {}).get("unbalanced", [])[:6])),
            )
        )
    if poor:
        parts.append(
            M(
                "Overlap is limited: some cases have no comparable case in the other group, or a few weights dominate.",
                "Tumpang tindih terbatas: sebagian kasus tidak punya pembanding di kelompok lain, atau beberapa bobot "
                "mendominasi.",
            )
        )
    options = [
        _opt(
            "A",
            ("Tighten the match with a caliper", "Perketat pencocokan dengan caliper"),
            (
                "a few treated cases have poor matches.",
                "beberapa kasus perlakuan mendapat pasangan yang buruk.",
            ),
            (
                "Bad pairs are dropped, so balance improves.",
                "Pasangan yang buruk dibuang, sehingga keseimbangan membaik.",
            ),
            (
                "Some treated cases are dropped, so the effect describes a smaller group.",
                "Sebagian kasus perlakuan dibuang, sehingga efeknya menggambarkan kelompok yang lebih kecil.",
            ),
            code="pm.match(data, 'treat', covariates, outcome='y', caliper=0.2)",
        ),
        _opt(
            "B",
            ("Change the propensity model", "Ubah model propensitas"),
            (
                "the unbalanced covariates may enter in a curved way.",
                "kovariat yang belum seimbang mungkin masuk secara melengkung.",
            ),
            (
                "Adding squares or interactions often fixes the remaining gaps.",
                "Menambah kuadrat atau interaksi sering menutup selisih yang tersisa.",
            ),
            (
                "More trial and error; check balance again each time.",
                "Lebih banyak coba-coba; periksa keseimbangan lagi setiap kali.",
            ),
        ),
        _opt(
            "C",
            (
                "Adjust for the leftover gaps in the outcome model",
                "Kendalikan selisih yang tersisa dalam model hasil",
            ),
            ("the gaps are small.", "selisihnya kecil."),
            (
                "Regression on the matched data removes small leftover differences (doubly robust).",
                "Regresi pada data hasil pencocokan menghapus selisih kecil yang tersisa (doubly robust).",
            ),
            (
                "Relies on the regression being right for the gaps that remain.",
                "Bergantung pada ketepatan regresi untuk selisih yang tersisa.",
            ),
        ),
        _opt(
            "D",
            ("Trim cases with extreme scores", "Pangkas kasus dengan skor ekstrem"),
            ("weights are extreme or overlap is poor.", "bobot ekstrem atau tumpang tindih buruk."),
            (
                "A steadier estimate for the cases where both groups exist.",
                "Estimasi yang lebih stabil untuk kasus yang ada di kedua kelompok.",
            ),
            (
                "The effect then describes only the cases in the overlap.",
                "Efek kemudian hanya menggambarkan kasus di daerah tumpang tindih.",
            ),
        ),
    ]
    rec = "D" if (poor and ov is not None and ov.outcome == "extreme") else ("A" if poor else "B")
    return Decision(
        issue="matching",
        status=_status(results) or "problem",
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=M(
            "Balance is the test of a good match: keep adjusting until every SMD is under 0.1, then estimate the "
            "effect once (Stuart, 2010; Austin, 2011).",
            "Keseimbangan adalah ujian pencocokan yang baik: terus sesuaikan sampai setiap SMD di bawah 0,1, lalu "
            "estimasi efeknya sekali saja (Stuart, 2010; Austin, 2011).",
        ),
        next_msg=M(
            "Apply your choice, check the balance table again, and only then read the effect.",
            "Terapkan pilihan Anda, periksa tabel keseimbangan lagi, baru kemudian baca efeknya.",
        ),
        sources=["stuart", "austin", "crump"],
    )


def _spatial(results: list[Result], ctx) -> Decision | None:
    by = {r.key: r for r in results}
    if not any(r.problem for r in results):
        return None
    lag = by.get("lm_rlmlag")
    err = by.get("lm_rlmerr")
    lag_sig = lag is not None and lag.problem
    err_sig = err is not None and err.problem
    if lag_sig and not err_sig:
        rec = "A"
    elif err_sig and not lag_sig:
        rec = "B"
    elif lag_sig and err_sig:
        rec = "C"
    else:
        plain_lag = by.get("lm_lmlag")
        plain_err = by.get("lm_lmerr")
        if plain_lag is not None and plain_err is not None and (plain_lag.problem or plain_err.problem):
            rec = "A" if (plain_lag.p_value or 1) <= (plain_err.p_value or 1) else "B"
        else:
            rec = None
    return Decision(
        issue="spatial",
        status=_status(results) or "problem",
        results=results,
        options=[
            _opt(
                "A",
                ("Spatial lag model", "Model spatial lag"),
                (
                    "the outcome spills over between neighbours (robust LM-lag is significant).",
                    "hasil melimpah antartetangga (LM-lag robust signifikan).",
                ),
                (
                    "Measures the spillover and gives direct and indirect effects.",
                    "Mengukur limpahan dan memberi efek langsung dan tidak langsung.",
                ),
                (
                    "Coefficients are no longer the whole effect; read the impacts.",
                    "Koefisien bukan lagi seluruh efek; bacalah impacts-nya.",
                ),
                code="pm.spatial_regression('y ~ x', data, w, model='lag')",
            ),
            _opt(
                "B",
                ("Spatial error model", "Model spatial error"),
                (
                    "unmeasured causes cluster on the map (robust LM-error is significant).",
                    "sebab tak terukur mengelompok di peta (LM-error robust signifikan).",
                ),
                (
                    "Coefficients read as usual with corrected standard errors.",
                    "Koefisien dibaca seperti biasa dengan standard error yang dikoreksi.",
                ),
                (
                    "Treats the pattern as a nuisance rather than something to explain.",
                    "Menganggap pola itu sebagai gangguan, bukan sesuatu yang dijelaskan.",
                ),
                code="pm.spatial_regression('y ~ x', data, w, model='error')",
            ),
            _opt(
                "C",
                (
                    "Model with both (SARAR) or a spatial Durbin model",
                    "Model dengan keduanya (SARAR) atau model spatial Durbin",
                ),
                ("both robust tests are significant.", "kedua uji robust signifikan."),
                ("Covers both kinds of dependence.", "Mencakup kedua jenis ketergantungan."),
                (
                    "More complex and not built into plainmetrics yet (R: spatialreg::sacsarlm).",
                    "Lebih rumit dan belum tersedia di plainmetrics (R: spatialreg::sacsarlm).",
                ),
            ),
        ],
        recommended=rec,
        situation_msg=M(
            "The regression errors show a spatial pattern; the robust LM tests point to which model fits.",
            "Galat regresi menunjukkan pola spasial; uji LM robust menunjukkan model mana yang cocok.",
        ),
        why_msg=M(
            "Follow the robust LM tests: the one that stays significant names the model (Anselin et al., 1996).",
            "Ikuti uji LM robust: yang tetap signifikan menunjukkan modelnya (Anselin dkk., 1996).",
        ),
        next_msg=M(
            "Fit the chosen model and check its own residual test; for a lag model report the impacts.",
            "Estimasi model pilihan dan periksa uji residualnya; untuk model lag laporkan impacts-nya.",
        ),
        sources=["anselin", "anselin_1996", "lesage_pace"],
    )


def _gravity(results: list[Result], ctx) -> Decision | None:
    r = next((x for x in results if x.key == "ppml_reset"), None)
    if r is None or not r.problem:
        return None
    return Decision(
        issue="gravity",
        status="problem",
        results=results,
        options=[
            _opt(
                "A",
                ("Change how predictors enter", "Ubah cara prediktor masuk"),
                (
                    "a distance-like predictor is entered raw, or effects bend.",
                    "prediktor seperti jarak dimasukkan mentah, atau efeknya melengkung.",
                ),
                (
                    "A log, square or interaction often fixes the shape.",
                    "Log, kuadrat atau interaksi sering memperbaiki bentuknya.",
                ),
                ("More terms to explain.", "Lebih banyak istilah yang harus dijelaskan."),
            ),
            _opt(
                "B",
                ("Add the standard gravity fixed effects", "Tambahkan fixed effects gravitasi yang baku"),
                (
                    "exporter-time, importer-time or pair fixed effects are missing.",
                    "fixed effects eksportir-waktu, importir-waktu atau pasangan belum ada.",
                ),
                (
                    "Controls for multilateral resistance, as theory asks (Yotov et al., 2016).",
                    "Mengendalikan multilateral resistance, sesuai teori (Yotov dkk., 2016).",
                ),
                (
                    "Predictors that do not vary within those groups can no longer be estimated.",
                    "Prediktor yang tidak bervariasi di dalam kelompok itu tidak bisa diestimasi lagi.",
                ),
                code="pm.ppml('trade ~ np.log(distance) + rta', data, fixed_effects=['exp_year', 'imp_year'])",
            ),
        ],
        recommended="B",
        situation_msg=M(
            "The RESET test says the model's shape is off.",
            "Uji RESET menunjukkan bentuk model meleset.",
        ),
        why_msg=M(
            "In gravity models a missing multilateral resistance term is the most common cause (Yotov et al., 2016).",
            "Dalam model gravitasi, istilah multilateral resistance yang hilang adalah penyebab paling umum (Yotov "
            "dkk., 2016).",
        ),
        next_msg=M("Refit and run the RESET test again.", "Estimasi ulang dan jalankan uji RESET lagi."),
        sources=["santos_silva", "yotov"],
    )


HANDLERS = {
    "survival": _survival,
    "survival_shape": _survival_shape,
    "did": _did,
    "matching": _matching,
    "spatial": _spatial,
    "gravity": _gravity,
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
