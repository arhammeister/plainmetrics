"""Signals: spectra, filters, autocorrelation, signal-to-noise, event triggers and wavelets (added in 0.5.0).

Built once for electrical, mechanical (vibration), aerospace, biomedical, seismic and
geophysical work:

- :func:`spectrum`: which frequencies carry the power (periodogram or Welch);
- :func:`filter_signal`: zero-phase Butterworth low-, high-, band-pass or band-stop;
- :func:`signal_autocorrelation`: how long a signal remembers itself;
- :func:`snr`: signal-to-noise ratio in decibels;
- :func:`sta_lta`: short-term / long-term average trigger for events such as earthquakes;
- :func:`wavelet_energy`: how the energy splits across scales (Haar wavelet).

Spectra are one-sided power spectral densities with SciPy's scaling (power per Hz,
so the area under the curve is the variance); a pure sine of amplitude A shows a
total power of A^2 / 2. Numbers are checked against R's ``stats::spec.pgram`` and
``stats::acf``, ``waveslim::dwt`` and ObsPy's ``classic_sta_lta``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sps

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
    trapezoid,
)

__all__ = ["signal_autocorrelation", "filter_signal", "snr", "spectrum", "sta_lta", "wavelet_energy"]


def _peaks(freq: np.ndarray, psd: np.ndarray, k: int = 3) -> pd.DataFrame:
    idx, _ = sps.find_peaks(psd)
    if idx.size == 0:
        idx = np.array([int(np.argmax(psd))])
    top = idx[np.argsort(psd[idx])[::-1][:k]]
    total = trapezoid(psd, freq)
    return pd.DataFrame(
        {
            "frequency": freq[top],
            "period": np.where(freq[top] > 0, 1 / np.where(freq[top] > 0, freq[top], 1), np.inf),
            "psd": psd[top],
            "share_of_power": psd[top] * (freq[1] - freq[0]) / total if total > 0 else np.nan,
        }
    )


def spectrum(
    x: Any,
    fs: float = 1.0,
    method: str = "welch",
    segment: int | None = None,
    window: str = "hann",
    detrend: str = "constant",
    unit: str = "Hz",
) -> FieldReport:
    """Power spectrum: how the signal's power is spread over frequencies.

    Parameters
    ----------
    x : array-like
        Equally spaced samples, for example vibration, voltage or ground motion.
    fs : float, default 1.0
        Samples per second (or per day, per metre...). Frequencies come out in
        cycles per that unit.
    method : {"welch", "periodogram"}, default "welch"
        "welch" averages overlapping segments: smoother, the usual choice for
        noisy signals. "periodogram" uses the whole record at once: sharper but
        noisier.
    segment : int, optional
        Welch segment length; default 256 samples (or the whole signal if shorter).
    window : str, default "hann"
        Taper for each segment ("hann", "hamming", "boxcar" = none...).
    detrend : {"constant", "linear", "none"}, default "constant"
        Remove the mean (or a straight line) first.
    unit : str, default "Hz"
        Name of the frequency unit for the sentences.

    Returns
    -------
    FieldReport
        ``.tables["spectrum"]`` (frequency, psd), ``.tables["peaks"]`` (the
        three strongest peaks) and ``.values["dominant_frequency"]``.
    """
    v = numbers(x, "signal", min_n=8, drop_missing=False)
    fs = positive_number(fs, "fs")
    method = choice(method, ("welch", "periodogram"), "method")
    detrend = choice(detrend, ("constant", "linear", "none"), "detrend")
    dt: Any = False if detrend == "none" else detrend
    try:
        if method == "welch":
            nper = min(v.size, 256 if segment is None else int(segment))
            if nper < 8:
                raise problem("segment must be at least 8 samples.", "segment harus paling sedikit 8 sampel.")
            freq, psd = sps.welch(v, fs=fs, window=window, nperseg=nper, detrend=dt)
        else:
            freq, psd = sps.periodogram(v, fs=fs, window=window, detrend=dt)
    except ValueError as exc:
        if "window" in str(exc).lower() or "unknown" in str(exc).lower():
            raise problem(
                f"Unknown window {window!r}. Try 'hann', 'hamming', 'blackman' or 'boxcar'.",
                f"Jendela {window!r} tidak dikenal. Coba 'hann', 'hamming', 'blackman', atau 'boxcar'.",
            ) from exc
        raise  # pragma: no cover - other SciPy errors are bugs worth seeing
    peaks = _peaks(freq, psd)
    dom = float(peaks["frequency"].iloc[0])
    nyq = fs / 2
    table = pd.DataFrame({"frequency": freq, "psd": psd})

    def draw(ax: Any, **_: Any) -> None:
        ax.semilogy(freq[1:], psd[1:])
        ax.axvline(dom, ls="--", color="grey")
        ax.set_xlabel(f"Frequency ({unit})")
        ax.set_ylabel("Power spectral density")

    lines = [
        line(
            "The strongest frequency is {f} {u} (one cycle every {p}).",
            "Frekuensi terkuat adalah {f} {u} (satu siklus setiap {p}).",
            f=fmt(dom),
            u=unit,
            p=fmt(1 / dom) if dom > 0 else "n/a",
        ),
        line(
            "Frequencies above {nyq} {u} (half the sampling rate) cannot be seen; sample faster if you expect them.",
            "Frekuensi di atas {nyq} {u} (setengah laju sampling) tidak terlihat; sampling lebih cepat jika Anda mengharapkannya.",
            nyq=fmt(nyq),
            u=unit,
        ),
    ]
    return make_report(
        (
            "Power spectrum" + (" (Welch)" if method == "welch" else " (periodogram)"),
            "Spektrum daya" + (" (Welch)" if method == "welch" else " (periodogram)"),
        ),
        (
            "Splits the signal into waves of different frequencies and shows how strong each one is.",
            "Memecah sinyal menjadi gelombang berbagai frekuensi dan menunjukkan kekuatan masing-masing.",
        ),
        [
            Section(("Strongest frequencies", "Frekuensi terkuat"), lines, peaks),
            Section(
                ("What to do next", "Langkah berikutnya"),
                [
                    line(
                        "Look at .plot(). To keep or remove a band of frequencies, use pm.filter_signal.",
                        "Lihat .plot(). Untuk mempertahankan atau membuang pita frekuensi, pakai pm.filter_signal.",
                    )
                ],
            ),
        ],
        values={
            "dominant_frequency": dom,
            "dominant_period": 1 / dom if dom > 0 else float("inf"),
            "nyquist": nyq,
            "variance": float(np.var(v)),
        },
        tables={"spectrum": table, "peaks": peaks},
        plotter=draw,
    )


def filter_signal(
    x: Any,
    fs: float,
    kind: str,
    cutoff: float | tuple[float, float],
    order: int = 4,
) -> FieldReport:
    """Zero-phase Butterworth filter: keep or remove a band of frequencies without shifting the signal in time.

    Parameters
    ----------
    x : array-like
    fs : float
        Samples per second.
    kind : {"lowpass", "highpass", "bandpass", "bandstop"}
        "lowpass" keeps slow changes (removes noise), "highpass" removes drift,
        "bandpass" keeps one band, "bandstop" removes one band (for example
        50 or 60 Hz mains hum).
    cutoff : float or (low, high)
        Cut-off frequency (or band edges), below ``fs / 2``.
    order : int, default 4
        Steepness. The filter runs forwards and backwards (``filtfilt``), so the
        effective order doubles and the gain at the cut-off is 0.5 (-6 dB).

    Returns
    -------
    FieldReport
        ``.tables["signal"]`` with the original and filtered values;
        ``.values["removed_share"]``: share of the variance taken out.
    """
    v = numbers(x, "signal", min_n=16, drop_missing=False)
    fs = positive_number(fs, "fs")
    kind = choice(kind, ("lowpass", "highpass", "bandpass", "bandstop"), "kind")
    order = int(order)
    if not 1 <= order <= 10:
        raise problem("order must be between 1 and 10.", "order harus antara 1 dan 10.")
    band = kind in ("bandpass", "bandstop")
    cuts = np.atleast_1d(np.asarray(cutoff, dtype=float))
    if (band and cuts.size != 2) or (not band and cuts.size != 1):
        raise problem(
            "A band filter needs cutoff=(low, high); a low- or high-pass filter needs one number.",
            "Filter pita memerlukan cutoff=(rendah, tinggi); filter lolos-rendah atau lolos-tinggi memerlukan satu angka.",
        )
    if np.any(cuts <= 0) or np.any(cuts >= fs / 2) or (band and cuts[0] >= cuts[1]):
        raise problem(
            f"Cut-off frequencies must be above 0 and below half the sampling rate ({fmt(fs / 2)}), with low < high.",
            f"Frekuensi potong harus di atas 0 dan di bawah setengah laju sampling ({fmt(fs / 2)}), dengan rendah < tinggi.",
        )
    sos = sps.butter(order, cuts if band else float(cuts[0]), btype=kind, fs=fs, output="sos")
    padlen = min(v.size - 1, 3 * (2 * len(sos) + 1))
    y = sps.sosfiltfilt(sos, v, padlen=padlen)
    removed = float(1 - np.var(y) / np.var(v)) if np.var(v) > 0 else 0.0
    table = pd.DataFrame({"original": v, "filtered": y})
    t = np.arange(v.size) / fs

    def draw(ax: Any, **_: Any) -> None:
        ax.plot(t, v, lw=0.6, alpha=0.6, label="original")
        ax.plot(t, y, lw=1.2, label="filtered")
        ax.set_xlabel("Time")
        ax.legend()

    names = {
        "lowpass": ("Low-pass filter", "Filter lolos-rendah"),
        "highpass": ("High-pass filter", "Filter lolos-tinggi"),
        "bandpass": ("Band-pass filter", "Filter lolos-pita"),
        "bandstop": ("Band-stop filter", "Filter henti-pita"),
    }
    return make_report(
        names[kind],
        (
            "Removes unwanted frequencies with a Butterworth filter run forwards and backwards, so peaks stay at the same time.",
            "Membuang frekuensi yang tidak diinginkan dengan filter Butterworth yang dijalankan maju dan mundur, sehingga puncak tetap pada waktu yang sama.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "The filter removed {pct}% of the signal's variance.",
                        "Filter membuang {pct}% varians sinyal.",
                        pct=fmt(100 * removed, 1),
                    ),
                    line(
                        "Compare the two lines with .plot(). Check the spectrum of the filtered signal with pm.spectrum.",
                        "Bandingkan kedua garis dengan .plot(). Periksa spektrum sinyal hasil filter dengan pm.spectrum.",
                    ),
                ],
            )
        ],
        values={"removed_share": removed, "filtered": y},
        tables={"signal": table},
        plotter=draw,
    )


def signal_autocorrelation(x: Any, max_lag: int | None = None, fs: float = 1.0) -> FieldReport:
    """Autocorrelation: how much the signal looks like itself shifted by each lag.

    Returns ``.tables["acf"]`` (lag, time, acf) as R's ``acf`` and
    ``.values["decorrelation_lag"]``: the first lag where the correlation drops
    below 1/e (about 0.37), a simple "memory length".
    """
    v = numbers(x, "signal", min_n=4, drop_missing=False)
    fs = positive_number(fs, "fs")
    n = v.size
    max_lag = int(min(n - 1, 10 * np.log10(n))) if max_lag is None else int(max_lag)
    if not 1 <= max_lag < n:
        raise problem(f"max_lag must be between 1 and {n - 1}.", f"max_lag harus antara 1 dan {n - 1}.")
    d = v - v.mean()
    denom = float(np.sum(d * d))
    if denom == 0:
        raise problem(
            "The signal is constant, so it has no autocorrelation.",
            "Sinyal konstan, sehingga tidak memiliki autokorelasi.",
        )
    acf = np.array([np.sum(d[: n - k] * d[k:]) / denom for k in range(max_lag + 1)])
    below = np.nonzero(acf < np.exp(-1))[0]
    lag_e = int(below[0]) if below.size else None
    band = 1.96 / np.sqrt(n)
    table = pd.DataFrame({"lag": np.arange(max_lag + 1), "time": np.arange(max_lag + 1) / fs, "acf": acf})

    def draw(ax: Any, **_: Any) -> None:
        ax.vlines(table["lag"], 0, table["acf"])
        ax.axhline(band, ls="--", color="grey")
        ax.axhline(-band, ls="--", color="grey")
        ax.set_xlabel("Lag")
        ax.set_ylabel("Autocorrelation")

    lines = [
        line(
            "Lag 1 autocorrelation = {r1}.",
            "Autokorelasi lag 1 = {r1}.",
            r1=fmt(float(acf[1])),
        ),
        line(
            "The signal 'forgets' itself after about {k} lags ({t} time units)."
            if lag_e is not None
            else "The correlation stays above 0.37 for all {k} lags shown: the signal has a long memory or a trend.",
            "Sinyal 'melupakan' dirinya setelah sekitar {k} lag ({t} satuan waktu)."
            if lag_e is not None
            else "Korelasi tetap di atas 0,37 untuk semua {k} lag: sinyal memiliki memori panjang atau tren.",
            k=lag_e if lag_e is not None else max_lag,
            t=fmt(lag_e / fs) if lag_e is not None else "",
        ),
        line(
            "Bars outside the dashed lines (+/- {b}) are larger than chance alone would give.",
            "Batang di luar garis putus-putus (+/- {b}) lebih besar dari yang diberikan kebetulan.",
            b=fmt(band),
        ),
    ]
    return make_report(
        ("Autocorrelation", "Autokorelasi"),
        (
            "Compares the signal with a shifted copy of itself to see how long patterns last.",
            "Membandingkan sinyal dengan salinannya yang digeser untuk melihat berapa lama pola bertahan.",
        ),
        [Section(("Memory of the signal", "Memori sinyal"), lines, table.head(15))],
        values={"lag1": float(acf[1]), "decorrelation_lag": lag_e, "band": band},
        tables={"acf": table},
        plotter=draw,
    )


def snr(signal: Any, noise: Any = None, *, reference: Any = None) -> FieldReport:
    """Signal-to-noise ratio in decibels: 10 log10(power of signal / power of noise).

    Give either ``noise`` (a recording of the noise alone) or ``reference`` (the
    clean signal; the noise is then ``signal - reference``). Power is the mean
    square after removing the mean.
    """
    s = numbers(signal, "signal", min_n=2, drop_missing=False)
    if (noise is None) == (reference is None):
        raise problem(
            "Give either noise= (the noise alone) or reference= (the clean signal), not both and not neither.",
            "Berikan noise= (derau saja) atau reference= (sinyal bersih), bukan keduanya dan bukan tidak sama sekali.",
        )
    if reference is not None:
        r = numbers(reference, "reference", drop_missing=False)
        same_length(signal=s, reference=r)
        nz = s - r
        ps = float(np.mean((r - r.mean()) ** 2))
    else:
        nz = numbers(noise, "noise", min_n=2, drop_missing=False)
        ps = float(np.mean((s - s.mean()) ** 2))
    pn = float(np.mean((nz - nz.mean()) ** 2))
    if pn == 0:
        raise problem(
            "The noise has no power, so the ratio is infinite.",
            "Derau tidak memiliki daya, sehingga rasionya tak hingga.",
        )
    db = 10 * np.log10(ps / pn) if ps > 0 else float("-inf")
    quality = (
        ("excellent (above 30 dB)", "sangat baik (di atas 30 dB)")
        if db > 30
        else (
            ("good (20-30 dB)", "baik (20-30 dB)")
            if db > 20
            else (
                ("fair (10-20 dB)", "cukup (10-20 dB)")
                if db > 10
                else ("poor (below 10 dB)", "buruk (di bawah 10 dB)")
            )
        )
    )
    return make_report(
        ("Signal-to-noise ratio", "Rasio sinyal terhadap derau"),
        (
            "Compares the power of the signal with the power of the noise.",
            "Membandingkan daya sinyal dengan daya derau.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "SNR = {db} dB: the signal is {ratio} times stronger than the noise in power. That is {q_en}.",
                        "SNR = {db} dB: daya sinyal {ratio} kali lebih kuat dari derau. Itu {q_id}.",
                        db=fmt(db, 1),
                        ratio=fmt(ps / pn),
                        q_en=quality[0],
                        q_id=quality[1],
                    ),
                    line(
                        "Each 10 dB is a tenfold change in power. To raise the SNR, average repeated recordings or filter with pm.filter_signal.",
                        "Setiap 10 dB adalah perubahan daya sepuluh kali. Untuk menaikkan SNR, rata-ratakan rekaman berulang atau filter dengan pm.filter_signal.",
                    ),
                ],
            )
        ],
        values={"snr_db": float(db), "signal_power": ps, "noise_power": pn},
    )


def sta_lta(
    x: Any,
    fs: float,
    sta: float = 1.0,
    lta: float = 10.0,
    on: float = 3.5,
    off: float = 1.0,
) -> FieldReport:
    """STA/LTA trigger: flag moments where the short-term energy jumps above the long-term level.

    Used to pick earthquakes in seismograms, faults in machine vibration or
    spikes in any sensor record.

    Parameters
    ----------
    x : array-like
    fs : float
        Samples per second.
    sta, lta : float, default 1 and 10
        Short and long window lengths in seconds (lta must be longer).
    on, off : float, default 3.5 and 1.0
        The ratio that starts an event, and the ratio that ends it.

    Returns
    -------
    FieldReport
        ``.tables["events"]`` (start and end time of each event, peak ratio)
        and ``.values["ratio"]`` (the ratio at every sample; 0 for the first
        ``lta`` seconds). The ratio matches ObsPy's ``classic_sta_lta``.
    """
    v = numbers(x, "signal", min_n=16, drop_missing=False)
    fs = positive_number(fs, "fs")
    nsta = int(round(positive_number(sta, "sta") * fs))
    nlta = int(round(positive_number(lta, "lta") * fs))
    if nsta < 1 or nlta <= nsta or nlta >= v.size:
        raise problem(
            "Need 1 sample <= sta window < lta window < signal length (windows are in seconds).",
            "Perlu 1 sampel <= jendela sta < jendela lta < panjang sinyal (jendela dalam detik).",
        )
    if positive_number(on, "on") <= positive_number(off, "off"):
        raise problem("on must be larger than off.", "on harus lebih besar dari off.")
    sq = v.astype(float) ** 2
    c = np.concatenate([[0.0], np.cumsum(sq)])
    idx = np.arange(v.size)
    sta_mean = np.where(idx >= nsta - 1, (c[idx + 1] - c[np.maximum(idx + 1 - nsta, 0)]) / nsta, 0.0)
    lta_mean = np.where(idx >= nlta - 1, (c[idx + 1] - c[np.maximum(idx + 1 - nlta, 0)]) / nlta, 0.0)
    ratio = np.divide(sta_mean, lta_mean, out=np.zeros_like(sta_mean), where=lta_mean > 0)
    ratio[: nlta - 1] = 0.0
    events = []
    active = False
    start = 0
    for i, r in enumerate(ratio):
        if not active and r > on:
            active, start = True, i
        elif active and r < off:
            events.append({"start": start / fs, "end": i / fs, "peak_ratio": float(ratio[start:i].max())})
            active = False
    if active:
        events.append(
            {"start": start / fs, "end": (v.size - 1) / fs, "peak_ratio": float(ratio[start:].max())}
        )
    tab = pd.DataFrame(events, columns=["start", "end", "peak_ratio"])
    t = np.arange(v.size) / fs

    def draw(ax: Any, **_: Any) -> None:
        ax.plot(t, ratio, lw=0.8)
        ax.axhline(on, ls="--", color="red")
        ax.axhline(off, ls=":", color="grey")
        for _, e in tab.iterrows():
            ax.axvspan(e["start"], e["end"], color="orange", alpha=0.3)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("STA/LTA")

    lines = [
        line(
            "{k} event(s) found with on = {on} and off = {off}.",
            "{k} kejadian ditemukan dengan on = {on} dan off = {off}.",
            k=len(tab),
            on=fmt(on, 1),
            off=fmt(off, 1),
        ),
        line(
            "Too many events: raise on or lengthen lta. None found: lower on. Always check each event by eye with .plot().",
            "Terlalu banyak kejadian: naikkan on atau perpanjang lta. Tidak ada: turunkan on. Selalu periksa setiap kejadian dengan .plot().",
        ),
    ]
    return make_report(
        ("STA/LTA event trigger", "Pemicu kejadian STA/LTA"),
        (
            "Compares the recent energy (short window) with the background energy (long window) to catch sudden events.",
            "Membandingkan energi terbaru (jendela pendek) dengan energi latar (jendela panjang) untuk menangkap kejadian mendadak.",
        ),
        [Section(("Events", "Kejadian"), lines, tab)],
        values={"n_events": len(tab), "ratio": ratio, "max_ratio": float(ratio.max())},
        tables={"events": tab},
        plotter=draw,
    )


def _haar_step(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    even, odd = a[0::2], a[1::2]
    return (even + odd) / np.sqrt(2), (odd - even) / np.sqrt(2)


def wavelet_energy(x: Any, levels: int | None = None, fs: float = 1.0) -> FieldReport:
    """Split a signal into scales with the Haar wavelet and show how its energy is shared.

    Parameters
    ----------
    x : array-like
        Length must be a multiple of 2**levels (extra values at the end are dropped).
    levels : int, optional
        Number of scales; default as many as fit, up to 8.
    fs : float, default 1.0
        Samples per unit time, to label each scale with its frequency band.

    Returns
    -------
    FieldReport
        ``.tables["levels"]``: for each level, the band of periods it covers and
        its share of the energy. The detail coefficients match R's
        ``waveslim::dwt(x, "haar")``.
    """
    v = numbers(x, "signal", min_n=4, drop_missing=False)
    fs = positive_number(fs, "fs")
    max_levels = int(np.floor(np.log2(v.size)))
    levels = min(8, max_levels) if levels is None else int(levels)
    if not 1 <= levels <= max_levels:
        raise problem(
            f"levels must be between 1 and {max_levels}.", f"levels harus antara 1 dan {max_levels}."
        )
    n = (v.size // 2**levels) * 2**levels
    a = v[:n] - v[:n].mean()
    total = float(np.sum(a**2))
    details: dict[str, np.ndarray] = {}
    rows = []
    for j in range(1, levels + 1):
        a, d = _haar_step(a)
        details[f"d{j}"] = d
        rows.append(
            {
                "level": f"d{j}",
                "period_from": 2**j / fs,
                "period_to": 2 ** (j + 1) / fs,
                "energy": float(np.sum(d**2)),
            }
        )
    rows.append(
        {
            "level": f"s{levels}",
            "period_from": 2 ** (levels + 1) / fs,
            "period_to": np.inf,
            "energy": float(np.sum(a**2)),
        }
    )
    tab = pd.DataFrame(rows)
    tab["share"] = tab["energy"] / total if total > 0 else np.nan
    top = tab.iloc[int(tab["energy"].idxmax())]

    def draw(ax: Any, **_: Any) -> None:
        ax.bar(tab["level"], tab["share"])
        ax.set_ylabel("Share of energy")

    return make_report(
        ("Wavelet energy (Haar)", "Energi wavelet (Haar)"),
        (
            "Breaks the signal into fine, medium and coarse scales, so you can see which time scales hold the action.",
            "Memecah sinyal menjadi skala halus, sedang, dan kasar, sehingga terlihat skala waktu mana yang paling berperan.",
        ),
        [
            Section(
                ("Energy by scale", "Energi per skala"),
                [
                    line(
                        "Most energy ({pct}%) is at level {lev}, periods from {a} to {b} time units.",
                        "Energi terbanyak ({pct}%) ada di level {lev}, periode dari {a} sampai {b} satuan waktu.",
                        pct=fmt(100 * float(top["share"]), 1),
                        lev=top["level"],
                        a=fmt(float(top["period_from"])),
                        b=fmt(float(top["period_to"])),
                    ),
                    line(
                        "Unlike a spectrum, wavelets also show when each scale is active: plot the coefficients in .values['details'].",
                        "Berbeda dengan spektrum, wavelet juga menunjukkan kapan setiap skala aktif: gambarkan koefisien di .values['details'].",
                    ),
                ],
                tab,
            )
        ],
        values={"details": details, "smooth": a, "levels": levels},
        tables={"levels": tab},
        plotter=draw,
    )
