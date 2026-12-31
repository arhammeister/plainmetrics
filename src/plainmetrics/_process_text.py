"""Plain-language findings for :mod:`plainmetrics.process`, in English and Bahasa Indonesia."""

from __future__ import annotations

from typing import Any

from ._advice_core import Msg, and_list
from ._msgresult import M, MsgResult, make_result
from ._result import format_number, format_p

MARK = "[->]"

LIMITS_MEDIATION = (
    "These numbers show a pattern that fits mediation. They cannot prove that {m} is the mechanism: "
    "another variable could drive both {m} and {y}, or {m} could be a result of {y}. The causal claim rests "
    "on your theory and design, for example whether {x} was randomly assigned and {m} measured before {y} "
    "(Bullock, Green & Ha, 2010; Hayes, 2022).",
    "Angka-angka ini menunjukkan pola yang sesuai dengan mediasi. Angka tidak bisa membuktikan bahwa {m} "
    "adalah mekanismenya: variabel lain bisa memengaruhi {m} sekaligus {y}, atau {m} justru akibat dari {y}. "
    "Klaim sebab-akibat bergantung pada teori dan desain penelitian Anda, misalnya apakah {x} diacak dan {m} "
    "diukur sebelum {y} (Bullock, Green & Ha, 2010; Hayes, 2022).",
)
LIMITS_MODERATION = (
    "An interaction shows that the effect of {x} differs across values of {w} in these data. It does not show "
    "that {w} causes the difference; {w} may stand in for something linked to it. Explain from theory why {w} "
    "should matter (Hayes, 2022).",
    "Interaksi menunjukkan bahwa pengaruh {x} berbeda pada nilai {w} yang berbeda dalam data ini. Interaksi "
    "tidak menunjukkan bahwa {w} penyebab perbedaan itu; {w} bisa mewakili hal lain yang terkait dengannya. "
    "Jelaskan dari teori mengapa {w} seharusnya berperan (Hayes, 2022).",
)


def _ci_text(e) -> str:
    return f"[{format_number(e.ci[0])}, {format_number(e.ci[1])}]"


def _level(rep) -> int:
    return int(round(rep.settings.get("ci", 0.95) * 100))


def _finding(key, name, checks, verdict, meaning, next_step, statistic, details, problem=None) -> MsgResult:
    return make_result(
        key=key,
        name=name,
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        statistic=statistic,
        problem=problem,
        statistic_name="estimate",
        details=details,
        mark_text=MARK,
    )


# ---------------------------------------------------------------------------------------------------
# Mediation
# ---------------------------------------------------------------------------------------------------


def _mediation_type(ind_sig: bool, dir_sig: bool, ind: float, direct: float) -> tuple[str, Msg]:
    """Zhao, Lynch & Chen (2010) types of mediation."""
    if ind_sig and dir_sig:
        if ind * direct > 0:
            return "complementary", M(
                "Both the indirect and the direct effect are present and point the same way: complementary "
                "mediation (Zhao et al., 2010). Part of the effect runs through the mediator and part does not, "
                "so there may be other mediators you have not measured.",
                "Pengaruh tidak langsung dan langsung sama-sama ada dan searah: mediasi komplementer (Zhao dkk., "
                "2010). Sebagian pengaruh lewat mediator dan sebagian tidak, jadi mungkin ada mediator lain yang "
                "belum diukur.",
            )
        return "competitive", M(
            "The indirect and direct effects point in opposite directions: competitive mediation (Zhao et al., "
            "2010). They partly cancel out, which is why the total effect can look small.",
            "Pengaruh tidak langsung dan langsung berlawanan arah: mediasi kompetitif (Zhao dkk., 2010). "
            "Keduanya saling meniadakan sebagian, sehingga pengaruh totalnya bisa tampak kecil.",
        )
    if ind_sig:
        return "indirect_only", M(
            "Only the indirect effect is present: indirect-only mediation (Zhao et al., 2010). The effect runs "
            "through the mediator. A significant total effect is not needed for mediation.",
            "Hanya pengaruh tidak langsung yang ada: mediasi tidak langsung saja (Zhao dkk., 2010). Pengaruhnya "
            "berjalan lewat mediator. Pengaruh total yang signifikan tidak diperlukan untuk mediasi.",
        )
    if dir_sig:
        return "direct_only", M(
            "Only the direct effect is present: direct-only, no mediation through this variable (Zhao et al., "
            "2010). Another mediator may be at work.",
            "Hanya pengaruh langsung yang ada: langsung saja, tanpa mediasi lewat variabel ini (Zhao dkk., "
            "2010). Mungkin ada mediator lain yang bekerja.",
        )
    return "no_effect", M(
        "Neither an indirect nor a direct effect is found: no-effect non-mediation (Zhao et al., 2010).",
        "Tidak ditemukan pengaruh tidak langsung maupun langsung: tidak ada mediasi (Zhao dkk., 2010).",
    )


def _indirect_finding(rep, e, direct, standardized, n_chains: int, context) -> MsgResult:
    lvl = _level(rep)
    x, y = rep.roles["x"], rep.roles["y"]
    via = and_list(list(e.path))
    sobel_p = e.extra.get("sobel_p")
    sobel_sig = sobel_p is not None and sobel_p == sobel_p and sobel_p < 1 - rep.settings.get("ci", 0.95)
    if e.significant:
        verdict = M(
            "Indirect effect = {est}, {lvl}% bootstrap CI {ci}: the interval leaves out zero, so the data support an "
            "effect of {x} on {y} through {via}.",
            "Pengaruh tidak langsung = {est}, CI bootstrap {lvl}% {ci}: interval tidak memuat nol, jadi data "
            "mendukung pengaruh {x} terhadap {y} melalui {via}.",
            est=format_number(e.estimate),
            lvl=lvl,
            ci=_ci_text(e),
            x=x,
            y=y,
            via=via,
        )
    else:
        verdict = M(
            "Indirect effect = {est}, {lvl}% bootstrap CI {ci}: the interval includes zero, so the data do not show an "
            "effect of {x} on {y} through {via}.",
            "Pengaruh tidak langsung = {est}, CI bootstrap {lvl}% {ci}: interval memuat nol, jadi data tidak "
            "menunjukkan pengaruh {x} terhadap {y} melalui {via}.",
            est=format_number(e.estimate),
            lvl=lvl,
            ci=_ci_text(e),
            x=x,
            y=y,
            via=via,
        )
    parts = []
    if n_chains == 1 and direct is not None:
        kind, msg = _mediation_type(e.significant, direct.significant, e.estimate, direct.estimate)
        parts.append(msg)
    else:
        kind = "specific"
        parts.append(
            M(
                "This is the specific indirect effect through {via}, holding the other mediators constant.",
                "Ini pengaruh tidak langsung spesifik melalui {via}, dengan mediator lain dianggap tetap.",
                via=via,
            )
        )
    if standardized is not None:
        parts.append(
            M(
                "In standard units: 1 SD more {x} goes with {s} SD more {y} through this path (completely "
                "standardized indirect effect, Preacher & Kelley, 2011). There is no agreed small/medium/large "
                "cut-off for indirect effects, so compare it with similar studies.",
                "Dalam satuan baku: 1 SD {x} lebih tinggi sejalan dengan {s} SD {y} lebih tinggi lewat jalur ini "
                "(pengaruh tidak langsung terstandar penuh, Preacher & Kelley, 2011). Belum ada batas kecil/sedang/"
                "besar yang disepakati untuk pengaruh tidak langsung, jadi bandingkan dengan penelitian sejenis.",
                x=x,
                y=y,
                s=format_number(standardized.estimate),
            )
        )
    if sobel_p is not None and sobel_p == sobel_p:
        agree = sobel_sig == e.significant
        parts.append(
            M(
                "The Sobel test {agree} (z = {z}, {p}); trust the bootstrap interval, because the Sobel test assumes "
                "the indirect effect is normally distributed, which it rarely is (Hayes & Scharkow, 2013).",
                "Uji Sobel {agree_id} (z = {z}, {p}); percayai interval bootstrap, karena uji Sobel menganggap "
                "pengaruh tidak langsung berdistribusi normal, padahal jarang begitu (Hayes & Scharkow, 2013).",
                agree="agrees" if agree else "disagrees",
                agree_id="sepakat" if agree else "tidak sepakat",
                z=format_number(e.extra.get("sobel_z")),
                p=("p " + format_p(sobel_p))
                if format_p(sobel_p).startswith("<")
                else ("p = " + format_p(sobel_p)),
            )
        )
    meaning = parts[0]
    for p in parts[1:]:
        meaning = meaning + p
    if e.significant:
        nxt = M(
            "Report a, b, the indirect effect with its interval, and the direct effect. Use report.write_up() for "
            "wording, and state the theory and design behind the causal order {x} -> {m} -> {y}.",
            "Laporkan a, b, pengaruh tidak langsung beserta intervalnya, dan pengaruh langsung. Gunakan "
            "report.write_up() untuk kalimatnya, dan jelaskan teori dan desain di balik urutan {x} -> {m} -> {y}.",
            x=x,
            y=y,
            m=via,
        )
        writeup = M(
            "The indirect effect of {x} on {y} through {via} was {est}, {lvl}% bootstrap CI {ci}, which excludes zero.",
            "Pengaruh tidak langsung {x} terhadap {y} melalui {via} sebesar {est}, CI bootstrap {lvl}% {ci}, yang "
            "tidak memuat nol.",
            x=x,
            y=y,
            via=via,
            est=format_number(e.estimate),
            lvl=lvl,
            ci=_ci_text(e),
        )
    else:
        nxt = M(
            "Report that the indirect effect was not supported. Look at paths a and b to see which link is weak, "
            "and consider whether your sample is large enough to detect a small indirect effect.",
            "Laporkan bahwa pengaruh tidak langsung tidak didukung. Lihat jalur a dan b untuk mengetahui mata "
            "rantai yang lemah, dan pertimbangkan apakah sampel cukup besar untuk mendeteksi pengaruh kecil.",
        )
        writeup = M(
            "The indirect effect of {x} on {y} through {via} was {est}, {lvl}% bootstrap CI {ci}, which includes zero.",
            "Pengaruh tidak langsung {x} terhadap {y} melalui {via} sebesar {est}, CI bootstrap {lvl}% {ci}, yang "
            "memuat nol.",
            x=x,
            y=y,
            via=via,
            est=format_number(e.estimate),
            lvl=lvl,
            ci=_ci_text(e),
        )
    return _finding(
        "indirect_effect",
        M("Indirect effect {path}", "Pengaruh tidak langsung {path}", path=e.label),
        M(
            "Whether {x} changes {y} by first changing {via}: the product of the paths along the way, tested with a "
            "bootstrap confidence interval (Preacher & Hayes, 2008).",
            "Apakah {x} mengubah {y} dengan terlebih dahulu mengubah {via}: hasil kali jalur-jalur di sepanjang "
            "jalan, diuji dengan interval kepercayaan bootstrap (Preacher & Hayes, 2008).",
            x=x,
            y=y,
            via=via,
        ),
        verdict,
        meaning,
        nxt,
        e.estimate,
        {
            "ci": e.ci,
            "significant": e.significant,
            "mediation_type": kind,
            "sobel_p": sobel_p,
            "sobel_agrees": None if sobel_p is None else (sobel_sig == e.significant),
            "path": list(e.path),
            "writeup": writeup,
        },
    )


def _direct_finding(rep, d) -> MsgResult:
    x, y = rep.roles["x"], rep.roles["y"]
    if d.significant:
        verdict = M(
            "Direct effect = {est}, {p}: {x} also affects {y} in ways that do not run through the mediators.",
            "Pengaruh langsung = {est}, {p}: {x} juga memengaruhi {y} lewat jalan yang tidak melalui mediator.",
            est=format_number(d.estimate),
            p=_p(d.p_value),
            x=x,
            y=y,
        )
    else:
        verdict = M(
            "Direct effect = {est}, {p}: once the mediators are in the model, {x} has no clear effect on {y} of its own.",
            "Pengaruh langsung = {est}, {p}: setelah mediator masuk model, {x} tidak punya pengaruh jelas sendiri "
            "terhadap {y}.",
            est=format_number(d.estimate),
            p=_p(d.p_value),
            x=x,
            y=y,
        )
    return _finding(
        "direct_effect",
        M("Direct effect {x} -> {y}", "Pengaruh langsung {x} -> {y}", x=x, y=y),
        M(
            "The effect of {x} on {y} that does not pass through the mediators (path c').",
            "Pengaruh {x} terhadap {y} yang tidak melewati mediator (jalur c').",
            x=x,
            y=y,
        ),
        verdict,
        M(
            "The total effect equals the direct effect plus the indirect effects.",
            "Pengaruh total sama dengan pengaruh langsung ditambah pengaruh tidak langsung.",
        ),
        M("Report it next to the indirect effect.", "Laporkan bersama pengaruh tidak langsung."),
        d.estimate,
        {
            "ci": d.ci,
            "p_value": d.p_value,
            "significant": d.significant,
            "writeup": M(
                "The direct effect of {x} on {y} was {est} ({p}).",
                "Pengaruh langsung {x} terhadap {y} sebesar {est} ({p}).",
                x=x,
                y=y,
                est=format_number(d.estimate),
                p=_p(d.p_value),
            ),
        },
    )


def _p(p) -> str:
    if p is None:
        return "p = n/a"
    t = format_p(p)
    return f"p {t}" if t.startswith("<") else f"p = {t}"


# ---------------------------------------------------------------------------------------------------
# Moderated mediation
# ---------------------------------------------------------------------------------------------------


def _cond_list(effects) -> str:
    return "; ".join(
        ", ".join(f"{k} = {format_number(v)}" for k, v in e.at.items())
        + f": {format_number(e.estimate)} {_ci_text(e)}"
        for e in effects
    )


def _modmed_findings(rep, spec) -> list[MsgResult]:
    out: list[MsgResult] = []
    x, y = rep.roles["x"], rep.roles["y"]
    lvl = _level(rep)
    chains = []
    for e in rep.effects:
        if e.kind == "conditional_indirect" and e.path not in chains:
            chains.append(e.path)
    for chain in chains:
        conds = [e for e in rep.effects if e.kind == "conditional_indirect" and e.path == chain]
        indices = [e for e in rep.effects if e.kind == "index" and e.path == chain]
        contrasts = [e for e in rep.effects if e.kind == "contrast" and e.path == chain]
        via = and_list(list(chain))
        sig_conds = [c for c in conds if c.significant]
        if indices:
            key_effects = indices
            any_sig = any(i.significant for i in indices)
            idx_text = "; ".join(f"{i.label}: {format_number(i.estimate)} {_ci_text(i)}" for i in indices)
            verdict = (
                M(
                    "The index of moderated mediation leaves out zero ({idx}), so the indirect effect through {via} "
                    "depends on {w}.",
                    "Indeks mediasi termoderasi tidak memuat nol ({idx}), jadi pengaruh tidak langsung melalui {via} "
                    "bergantung pada {w}.",
                    idx=idx_text,
                    via=via,
                    w=and_list(sorted({i.extra["moderator"] for i in indices})),
                )
                if any_sig
                else M(
                    "The index of moderated mediation includes zero ({idx}), so the data do not show that the indirect "
                    "effect through {via} depends on {w}.",
                    "Indeks mediasi termoderasi memuat nol ({idx}), jadi data tidak menunjukkan bahwa pengaruh tidak "
                    "langsung melalui {via} bergantung pada {w}.",
                    idx=idx_text,
                    via=via,
                    w=and_list(sorted({i.extra["moderator"] for i in indices})),
                )
            )
            checks = M(
                "Whether the indirect effect of {x} on {y} through {via} changes with the moderator. The index of "
                "moderated mediation is how much the indirect effect changes for each one-unit rise in the moderator "
                "(Hayes, 2015); its bootstrap interval is the formal test.",
                "Apakah pengaruh tidak langsung {x} terhadap {y} melalui {via} berubah mengikuti moderator. Indeks "
                "mediasi termoderasi adalah besarnya perubahan pengaruh tidak langsung untuk setiap kenaikan satu "
                "satuan moderator (Hayes, 2015); interval bootstrap-nya adalah uji formalnya.",
                x=x,
                y=y,
                via=via,
            )
            stat = indices[0].estimate
        else:
            key_effects = contrasts
            any_sig = any(c.significant for c in contrasts)
            c_text = "; ".join(f"{c.label}: {format_number(c.estimate)} {_ci_text(c)}" for c in contrasts)
            verdict = (
                M(
                    "The indirect effect through {via} differs between high and low values of the moderator ({c}).",
                    "Pengaruh tidak langsung melalui {via} berbeda antara nilai moderator tinggi dan rendah ({c}).",
                    via=via,
                    c=c_text,
                )
                if any_sig
                else M(
                    "The data do not show a difference in the indirect effect through {via} between high and low values "
                    "of the moderator ({c}).",
                    "Data tidak menunjukkan perbedaan pengaruh tidak langsung melalui {via} antara nilai moderator "
                    "tinggi dan rendah ({c}).",
                    via=via,
                    c=c_text,
                )
            )
            checks = M(
                "Whether the indirect effect of {x} on {y} through {via} changes with the moderator. When the moderator "
                "changes both stages, the indirect effect is curved in the moderator, so there is no single index; "
                "the difference between high and low values, with a bootstrap interval, is the test (Hayes, 2022).",
                "Apakah pengaruh tidak langsung {x} terhadap {y} melalui {via} berubah mengikuti moderator. Bila "
                "moderator mengubah kedua tahap, pengaruh tidak langsung melengkung terhadap moderator, jadi tidak ada "
                "satu indeks; selisih antara nilai tinggi dan rendah, dengan interval bootstrap, adalah ujinya "
                "(Hayes, 2022).",
                x=x,
                y=y,
                via=via,
            )
            stat = contrasts[0].estimate if contrasts else None
        meaning = M(
            "Conditional indirect effects ({lvl}% bootstrap CI): {list}. {sig}",
            "Pengaruh tidak langsung bersyarat (CI bootstrap {lvl}%): {list}. {sig_id}",
            lvl=lvl,
            list=_cond_list(conds),
            sig=(
                f"The indirect effect is clearly present at {len(sig_conds)} of {len(conds)} of these values."
                if sig_conds
                else "None of these leaves out zero."
            ),
            sig_id=(
                f"Pengaruh tidak langsung jelas ada pada {len(sig_conds)} dari {len(conds)} nilai ini."
                if sig_conds
                else "Tidak ada yang tanpa nol."
            ),
        )
        nxt = (
            M(
                "Report the index (or the high-low difference) with its interval and the conditional indirect effects. "
                "Describe for whom (at which moderator values) the mechanism works.",
                "Laporkan indeks (atau selisih tinggi-rendah) beserta intervalnya dan pengaruh tidak langsung bersyarat. "
                "Jelaskan untuk siapa (pada nilai moderator berapa) mekanisme itu bekerja.",
            )
            if any_sig
            else M(
                "Report that moderation of the indirect effect was not supported. Even if some conditional indirect "
                "effects leave out zero, without a significant index you cannot say they differ (Hayes, 2015).",
                "Laporkan bahwa moderasi pengaruh tidak langsung tidak didukung. Meski ada pengaruh tidak langsung "
                "bersyarat yang tanpa nol, tanpa indeks yang signifikan Anda tidak bisa menyatakan keduanya berbeda "
                "(Hayes, 2015).",
            )
        )
        writeup = M(
            "{what} The conditional indirect effects of {x} on {y} through {via} were: {list}.",
            "{what_id} Pengaruh tidak langsung bersyarat {x} terhadap {y} melalui {via} adalah: {list}.",
            what=verdict.render("en"),
            what_id=verdict.render("id"),
            x=x,
            y=y,
            via=via,
            list=_cond_list(conds),
        )
        out.append(
            _finding(
                "moderated_mediation",
                M("Moderated mediation through {via}", "Mediasi termoderasi melalui {via}", via=via),
                checks,
                verdict,
                meaning,
                nxt,
                stat,
                {
                    "significant": any_sig,
                    "index": [i.estimate for i in indices],
                    "conditional_significant": [c.significant for c in conds],
                    "path": list(chain),
                    "writeup": writeup,
                    "effects": [k.label for k in key_effects],
                },
            )
        )
    return out


# ---------------------------------------------------------------------------------------------------
# Moderation
# ---------------------------------------------------------------------------------------------------


def _interaction_benchmark(f2: float, context) -> Msg:
    small, medium, large = 0.005, 0.01, 0.025
    if context is not None and hasattr(context, "benchmark"):
        b = context.benchmark("interaction_f2")
        small, medium, large = b["small"], b["medium"], b["large"]
    if f2 != f2:
        return M("", "")
    size = "large" if f2 >= large else "medium" if f2 >= medium else "small" if f2 >= small else "very small"
    size_id = {"large": "besar", "medium": "sedang", "small": "kecil", "very small": "sangat kecil"}[size]
    return M(
        "Effect size f2 = {f2}: {size} for an interaction (Kenny, 2018, suggests 0.005, 0.01 and 0.025 as small, "
        "medium and large, because interactions are usually small; the median in 30 years of research was 0.002, "
        "Aguinis et al., 2005).",
        "Ukuran pengaruh f2 = {f2}: {size_id} untuk interaksi (Kenny, 2018, menyarankan 0,005, 0,01 dan 0,025 sebagai "
        "kecil, sedang dan besar, karena interaksi biasanya kecil; mediannya dalam 30 tahun penelitian 0,002, "
        "Aguinis dkk., 2005).",
        f2=format_number(f2),
        size=size,
        size_id=size_id,
    )


def _moderation_findings(rep, spec, context) -> list[MsgResult]:
    out: list[MsgResult] = []
    x, y = rep.roles["x"], rep.roles["y"]
    w, z = spec.mod["c"], spec.mod.get("c2")
    for inter in [e for e in rep.effects if e.kind == "interaction"]:
        sig = inter.p_value is not None and inter.p_value < 1 - rep.settings.get("ci", 0.95)
        r2 = inter.extra.get("r2_change", float("nan"))
        f2 = inter.extra.get("f2", float("nan"))
        if sig:
            verdict = M(
                "The interaction {t} = {est} ({p}) adds {r2} to R2: the effect of {x} on {y} depends on the moderator.",
                "Interaksi {t} = {est} ({p}) menambah R2 sebesar {r2}: pengaruh {x} terhadap {y} bergantung pada "
                "moderator.",
                t=inter.label,
                est=format_number(inter.estimate),
                p=_p(inter.p_value),
                r2=format_number(r2),
                x=x,
                y=y,
            )
            nxt = M(
                "Probe it: look at the simple slopes and the Johnson-Neyman region below, and plot it with "
                "report.plot().",
                "Uraikan: lihat simple slope dan wilayah Johnson-Neyman di bawah, dan gambarkan dengan report.plot().",
            )
        else:
            verdict = M(
                "The interaction {t} = {est} ({p}) adds only {r2} to R2: the data do not show that the effect of {x} on "
                "{y} depends on the moderator.",
                "Interaksi {t} = {est} ({p}) hanya menambah R2 sebesar {r2}: data tidak menunjukkan bahwa pengaruh {x} "
                "terhadap {y} bergantung pada moderator.",
                t=inter.label,
                est=format_number(inter.estimate),
                p=_p(inter.p_value),
                r2=format_number(r2),
                x=x,
                y=y,
            )
            nxt = M(
                "Report that moderation was not supported, and avoid reading the simple slopes as differences. "
                "Interactions need large samples to detect (Aguinis et al., 2005).",
                "Laporkan bahwa moderasi tidak didukung, dan jangan membaca simple slope sebagai perbedaan. Interaksi "
                "membutuhkan sampel besar untuk terdeteksi (Aguinis dkk., 2005).",
            )
        meaning = _interaction_benchmark(f2, context)
        if rep.settings.get("centered"):
            meaning = meaning + M(
                "Variables in the product were mean-centered, so the coefficient of {x} is its effect at the average "
                "moderator. Centering does not change the interaction itself (Aiken & West, 1991).",
                "Variabel dalam perkalian di-center pada rata-ratanya, jadi koefisien {x} adalah pengaruhnya pada "
                "moderator rata-rata. Centering tidak mengubah interaksinya (Aiken & West, 1991).",
                x=x,
            )
        out.append(
            _finding(
                "interaction",
                M("Interaction {t}", "Interaksi {t}", t=inter.label),
                M(
                    "Whether the effect of {x} on {y} changes with the moderator: the coefficient of the product term "
                    "and how much it adds to R2.",
                    "Apakah pengaruh {x} terhadap {y} berubah mengikuti moderator: koefisien suku perkalian dan "
                    "tambahan R2-nya.",
                    x=x,
                    y=y,
                ),
                verdict,
                meaning,
                nxt,
                inter.estimate,
                {
                    "p_value": inter.p_value,
                    "significant": sig,
                    "r2_change": r2,
                    "f2": f2,
                    "writeup": M(
                        "The interaction {t} was {est} ({p}, delta R2 = {r2}).",
                        "Interaksi {t} sebesar {est} ({p}, delta R2 = {r2}).",
                        t=inter.label,
                        est=format_number(inter.estimate),
                        p=_p(inter.p_value),
                        r2=format_number(r2),
                    ),
                },
            )
        )
    slopes = [e for e in rep.effects if e.kind == "conditional_effect"]
    if slopes:
        listing = "; ".join(
            ", ".join(f"{k} = {format_number(v)}" for k, v in e.at.items())
            + f": {format_number(e.estimate)} ({_p(e.p_value)})"
            for e in slopes
        )
        sig_n = sum(1 for e in slopes if e.significant)
        jn_msgs = [j["msg"] for j in rep.johnson_neyman if j["kind"] == "effect"]
        meaning = M(
            "Simple slopes show the effect of {x} at chosen moderator values (the pick-a-point approach). The "
            "Johnson-Neyman technique instead finds where along the moderator the effect switches between significant "
            "and not (Bauer & Curran, 2005).",
            "Simple slope menunjukkan pengaruh {x} pada nilai moderator tertentu (pendekatan pick-a-point). Teknik "
            "Johnson-Neyman mencari titik di sepanjang moderator tempat pengaruh berubah antara signifikan dan tidak "
            "(Bauer & Curran, 2005).",
            x=x,
        )
        for jm in jn_msgs:
            meaning = meaning + jm
        out.append(
            _finding(
                "simple_slopes",
                M("Simple slopes of {x}", "Simple slope {x}", x=x),
                M(
                    "The effect of {x} on {y} at low, middle and high values of the moderator.",
                    "Pengaruh {x} terhadap {y} pada nilai moderator rendah, tengah dan tinggi.",
                    x=x,
                    y=y,
                ),
                M(
                    "Effect of {x}: {list}. It is significant at {k} of {n} values.",
                    "Pengaruh {x}: {list}. Signifikan pada {k} dari {n} nilai.",
                    x=x,
                    list=listing,
                    k=sig_n,
                    n=len(slopes),
                ),
                meaning,
                M(
                    "Report the simple slopes (or the Johnson-Neyman region for a continuous moderator) and show the "
                    "plot.",
                    "Laporkan simple slope (atau wilayah Johnson-Neyman untuk moderator kontinu) dan tampilkan plotnya.",
                ),
                None,
                {
                    "significant_count": sig_n,
                    "writeup": M(
                        "Simple slopes analysis showed the effect of {x} on {y} was: {list}.",
                        "Analisis simple slope menunjukkan pengaruh {x} terhadap {y}: {list}.",
                        x=x,
                        y=y,
                        list=listing,
                    ),
                },
            )
        )
    cond_int = [e for e in rep.effects if e.kind == "conditional_interaction"]
    if cond_int:
        listing = "; ".join(f"{e.label}: {format_number(e.estimate)} ({_p(e.p_value)})" for e in cond_int)
        out.append(
            _finding(
                "conditional_interaction",
                M(
                    "How {z} changes the {x} x {w} interaction",
                    "Bagaimana {z} mengubah interaksi {x} x {w}",
                    x=x,
                    w=w,
                    z=z,
                ),
                M(
                    "The {x} x {w} interaction at low, middle and high values of {z}. The three-way term above tests "
                    "whether these differ (moderated moderation).",
                    "Interaksi {x} x {w} pada nilai {z} rendah, tengah dan tinggi. Suku tiga arah di atas menguji "
                    "apakah nilainya berbeda (moderasi yang dimoderasi).",
                    x=x,
                    w=w,
                    z=z,
                ),
                M("{list}.", "{list}.", list=listing),
                M(
                    "Where this interaction is significant, {w} changes the effect of {x} at that value of {z}.",
                    "Bila interaksi ini signifikan, {w} mengubah pengaruh {x} pada nilai {z} tersebut.",
                    w=w,
                    x=x,
                    z=z,
                ),
                M("Report these with the three-way term.", "Laporkan bersama suku tiga arah."),
                None,
                {"writeup": M("", "")},
            )
        )
    return out


# ---------------------------------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------------------------------


def findings_for(rep, spec, context: Any = None) -> None:
    """Fill ``rep.findings``, ``rep.limits_msg`` and ``rep.sources``."""
    x, y = spec.x, spec.y
    findings: list[MsgResult] = []
    if spec.m:
        moderated = bool(spec.mod["a"] or spec.mod["b"])
        if not moderated:
            indirect = [e for e in rep.effects if e.kind == "indirect"]
            direct = next((e for e in rep.effects if e.kind == "direct"), None)
            for e in indirect:
                std = next(
                    (s for s in rep.effects if s.kind == "standardized_indirect" and s.path == e.path), None
                )
                findings.append(_indirect_finding(rep, e, direct, std, len(indirect), context))
            tot = next((e for e in rep.effects if e.kind == "total_indirect"), None)
            if tot is not None:
                findings.append(
                    _finding(
                        "total_indirect",
                        M("Total indirect effect", "Pengaruh tidak langsung total"),
                        M(
                            "The sum of all indirect effects of {x} on {y}.",
                            "Jumlah semua pengaruh tidak langsung {x} terhadap {y}.",
                            x=x,
                            y=y,
                        ),
                        M(
                            "Total indirect effect = {e}, CI {ci}.",
                            "Pengaruh tidak langsung total = {e}, CI {ci}.",
                            e=format_number(tot.estimate),
                            ci=_ci_text(tot),
                        ),
                        M(
                            "Look at the specific indirect effects to see which mediator carries it, and at the contrasts "
                            "to see whether they differ.",
                            "Lihat pengaruh tidak langsung spesifik untuk mengetahui mediator mana yang membawanya, dan "
                            "kontras untuk melihat apakah berbeda.",
                        ),
                        M("Report it with the specific effects.", "Laporkan bersama pengaruh spesifik."),
                        tot.estimate,
                        {"ci": tot.ci, "significant": tot.significant, "writeup": M("", "")},
                    )
                )
        else:
            findings += _modmed_findings(rep, spec)
            direct = next((e for e in rep.effects if e.kind == "direct"), None)
        if direct is not None:
            findings.append(_direct_finding(rep, direct))
        conds = [e for e in rep.effects if e.kind == "conditional_direct"]
        if conds:
            findings.append(
                _finding(
                    "conditional_direct",
                    M(
                        "Direct effect of {x} at moderator values",
                        "Pengaruh langsung {x} pada nilai moderator",
                        x=x,
                    ),
                    M(
                        "The effect of {x} on {y} that does not pass through the mediators, at low, middle and high "
                        "values of the moderator.",
                        "Pengaruh {x} terhadap {y} yang tidak melewati mediator, pada nilai moderator rendah, tengah "
                        "dan tinggi.",
                        x=x,
                        y=y,
                    ),
                    M(
                        "{list}.",
                        "{list}.",
                        list="; ".join(
                            f"{e.label}: {format_number(e.estimate)} ({_p(e.p_value)})" for e in conds
                        ),
                    ),
                    M(
                        "The direct path is moderated too, so report it at these values.",
                        "Jalur langsung juga dimoderasi, jadi laporkan pada nilai-nilai ini.",
                    ),
                    M("Report it with the indirect effects.", "Laporkan bersama pengaruh tidak langsung."),
                    None,
                    {"writeup": M("", "")},
                )
            )
        rep.limits_msg = M(*LIMITS_MEDIATION, x=x, y=y, m=and_list(spec.m))
        rep.sources = [
            "hayes",
            "preacher_hayes",
            "sobel",
            "zhao",
            "preacher_kelley",
            "bullock",
            "hayes_scharkow",
        ]
        if moderated or spec.mod["c"]:
            rep.sources += ["hayes_2015", "preacher_rucker_hayes", "edwards_lambert"]
            rep.limits_msg = rep.limits_msg + M(
                *LIMITS_MODERATION, x=x, w=and_list([v for v in (spec.w, spec.z) if v])
            )
    else:
        findings += _moderation_findings(rep, spec, context)
        rep.limits_msg = M(*LIMITS_MODERATION, x=x, w=and_list([v for v in (spec.w, spec.z) if v]), y=y)
        rep.sources = ["hayes", "aiken_west", "bauer_curran", "johnson_neyman", "kenny", "aguinis"]
    rep.findings = findings


def mediated_moderation_findings(rep, spec) -> None:
    """Add the mediated-moderation reading (Muller, Judd & Yzerbyt, 2005; Hayes, 2015)."""
    total = rep.effect("total_interaction")
    direct = rep.effect("direct_interaction")
    indices = [e for e in rep.effects if e.kind == "index"]
    x, y, w = spec.x, spec.y, rep.roles["w"]
    idx_text = "; ".join(f"{e.label}: {format_number(e.estimate)} {_ci_text(e)}" for e in indices)
    any_sig = any(e.significant for e in indices)
    verdict = (
        M(
            "The {x} x {w} interaction on {y} is {t} in total ({tp}). Of this, the part through the mediators is "
            "{idx}, which leaves out zero, and {d} remains direct ({dp}). The interaction works at least partly "
            "through the mediators.",
            "Interaksi {x} x {w} terhadap {y} secara total sebesar {t} ({tp}). Bagian yang melalui mediator: {idx}, "
            "tidak memuat nol, dan sisanya {d} tetap langsung ({dp}). Interaksi bekerja setidaknya sebagian melalui "
            "mediator.",
            x=x,
            w=w,
            y=y,
            t=format_number(total.estimate),
            tp=_p(total.p_value),
            idx=idx_text,
            d=format_number(direct.estimate),
            dp=_p(direct.p_value),
        )
        if any_sig
        else M(
            "The {x} x {w} interaction on {y} is {t} in total ({tp}); the part through the mediators ({idx}) includes "
            "zero, so the data do not show that the interaction is mediated.",
            "Interaksi {x} x {w} terhadap {y} secara total sebesar {t} ({tp}); bagian yang melalui mediator ({idx}) "
            "memuat nol, jadi data tidak menunjukkan bahwa interaksi itu dimediasi.",
            x=x,
            w=w,
            y=y,
            t=format_number(total.estimate),
            tp=_p(total.p_value),
            idx=idx_text,
        )
    )
    finding = _finding(
        "mediated_moderation",
        M("Mediated moderation", "Moderasi yang dimediasi"),
        M(
            "Whether the way {w} changes the effect of {x} on {y} runs through the mediators. The total interaction "
            "splits exactly into an indirect part (the index of moderated mediation, a3 x b) and a direct part "
            "(Muller, Judd & Yzerbyt, 2005; Hayes, 2015).",
            "Apakah cara {w} mengubah pengaruh {x} terhadap {y} berjalan melalui mediator. Interaksi total terbagi "
            "tepat menjadi bagian tidak langsung (indeks mediasi termoderasi, a3 x b) dan bagian langsung (Muller, "
            "Judd & Yzerbyt, 2005; Hayes, 2015).",
            x=x,
            y=y,
            w=w,
        ),
        verdict,
        M(
            "Mediated moderation and moderated mediation are two readings of the same model (Hayes, 2015): here the "
            "question is why the interaction happens.",
            "Moderasi yang dimediasi dan mediasi termoderasi adalah dua cara membaca model yang sama (Hayes, 2015): "
            "di sini pertanyaannya mengapa interaksi itu terjadi.",
        ),
        M(
            "Report the total, indirect and direct interaction, and the conditional indirect effects.",
            "Laporkan interaksi total, tidak langsung dan langsung, serta pengaruh tidak langsung bersyarat.",
        ),
        total.estimate,
        {
            "total": total.estimate,
            "direct": direct.estimate,
            "indirect": [e.estimate for e in indices],
            "significant": any_sig,
            "writeup": verdict,
        },
    )
    rep.findings.insert(0, finding)
    rep.sources = list(dict.fromkeys(["muller", *rep.sources]))
