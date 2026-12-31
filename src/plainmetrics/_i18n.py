"""Explanations in other languages.

English text is written inline in each test module. This file holds the
translations, keyed by ``Result.key`` and ``Result.outcome``. A result whose
key has no translation falls back to English, so a translation can grow one
test at a time. Contributions of new languages are welcome; see
CONTRIBUTING.md.
"""

from __future__ import annotations

from typing import Any

LANGUAGES = ("en", "id")

LABELS = {
    "id": {
        "Checks": "Yang diperiksa",
        "Numbers": "Angka",
        "Verdict": "Kesimpulan",
        "How to read it": "Cara membacanya",
        "What it means": "Artinya",
        "Next step": "Langkah berikutnya",
        "Longer guide": "Panduan lengkap (bahasa Inggris)",
        "statistic": "statistik",
        "none": "Pemeriksaan ini tidak menemukan masalah.",
        "one": "1 pemeriksaan menunjukkan masalah. Rincian di bawah.",
        "many": "{n} pemeriksaan menunjukkan masalah. Rincian di bawah.",
        "Note": "Catatan",
        "no checks": "Tidak ada pemeriksaan yang dijalankan. Lihat catatan di bawah.",
        # Added in 0.3.0
        "highest VIF": "VIF tertinggi",
        "largest Cook's distance": "jarak Cook terbesar",
        "highest R-hat": "R-hat tertinggi",
        "lowest ESS": "ESS terendah",
        "lowest E-BFMI": "E-BFMI terendah",
        "lowest first-stage F": "F tahap pertama terendah",
        "most extreme predictive p": "p prediktif paling ekstrem",
        "share at maximum": "porsi pada batas maksimum",
        "trace statistic (r = 0)": "statistik trace (r = 0)",
        "divergences": "divergensi",
        "chi-squared": "chi-kuadrat",
    }
}

TEST_NAMES = {
    "id": {
        "Breusch-Pagan test (heteroskedasticity)": "Uji Breusch-Pagan (heteroskedastisitas)",
        "White test (heteroskedasticity)": "Uji White (heteroskedastisitas)",
        "Goldfeld-Quandt test (heteroskedasticity)": "Uji Goldfeld-Quandt (heteroskedastisitas)",
        "Jarque-Bera test (normality)": "Uji Jarque-Bera (normalitas)",
        "Shapiro-Wilk test (normality)": "Uji Shapiro-Wilk (normalitas)",
        "Ramsey RESET test (functional form)": "Uji Ramsey RESET (bentuk fungsi)",
        "Durbin-Watson statistic (autocorrelation)": "Statistik Durbin-Watson (autokorelasi)",
        "Breusch-Godfrey test (autocorrelation)": "Uji Breusch-Godfrey (autokorelasi)",
        "Ljung-Box test (autocorrelation)": "Uji Ljung-Box (autokorelasi)",
        "Augmented Dickey-Fuller test (unit root)": "Uji Augmented Dickey-Fuller (unit root)",
        "KPSS test (stationarity)": "Uji KPSS (stasioneritas)",
        "Engle-Granger test (cointegration)": "Uji Engle-Granger (kointegrasi)",
        "Hausman test (fixed vs random effects)": "Uji Hausman (fixed vs random effects)",
        "Variance inflation factors (multicollinearity)": "Variance inflation factor (multikolinearitas)",
        # Added in 0.2.0
        "Hosmer-Lemeshow test (calibration)": "Uji Hosmer-Lemeshow (kalibrasi)",
        "Link test (model form)": "Uji link (bentuk model)",
        "Classification and AUC (discrimination)": "Klasifikasi dan AUC (daya pembeda)",
        "Separation check (perfect prediction)": "Pemeriksaan separasi (prediksi sempurna)",
        "Cameron-Trivedi test (overdispersion)": "Uji Cameron-Trivedi (overdispersi)",
        "Excess zeros test (zero inflation)": "Uji kelebihan nol (zero inflation)",
        "Cook's distance (influential observations)": "Jarak Cook (observasi berpengaruh)",
        "F test for fixed effects (poolability)": "Uji F untuk fixed effects (poolability)",
        "Anderson-Darling test (normality)": "Uji Anderson-Darling (normalitas)",
        "Lilliefors (Kolmogorov-Smirnov) test (normality)": "Uji Lilliefors (Kolmogorov-Smirnov) (normalitas)",
        "D'Agostino-Pearson test (normality)": "Uji D'Agostino-Pearson (normalitas)",
        "Shapiro-Francia test (normality)": "Uji Shapiro-Francia (normalitas)",
        "R-hat (chain convergence)": "R-hat (konvergensi rantai)",
        "Effective sample size (ESS)": "Ukuran sampel efektif (ESS)",
        "Divergent transitions (sampler problems)": "Transisi divergen (masalah sampler)",
        "E-BFMI (sampler energy)": "E-BFMI (energi sampler)",
        "Tree depth (sampler efficiency)": "Kedalaman pohon (efisiensi sampler)",
        "Posterior predictive check (model fit)": "Pemeriksaan prediktif posterior (kecocokan model)",
        "PSIS-LOO cross-validation (predictive fit)": "Validasi silang PSIS-LOO (kecocokan prediksi)",
    }
}

_HET_PROBLEM = {
    "verdict": "Sebaran galat tidak konstan ({p}, di bawah {alpha}). Inilah heteroskedastisitas.",
    "meaning": (
        "Koefisien Anda tetap tidak bias, tetapi standard error biasa keliru, sehingga p-value dan "
        "selang kepercayaan di tabel regresi belum bisa dipercaya apa adanya."
    ),
    "next_step": (
        "Estimasi ulang dengan standard error robust, misalnya .fit(cov_type='HC3'), lalu baca "
        "p-value dari tabel itu. Jika sebaran membesar seiring nilai y, log dari y juga bisa membantu."
    ),
}
_HET_OK = {
    "verdict": "Tidak ada tanda jelas bahwa sebaran galat berubah ({p}, tidak di bawah {alpha}).",
    "meaning": (
        "Data tidak menunjukkan bukti jelas adanya sebaran yang tidak merata, jadi standard error biasa "
        "cukup layak. Ini tidak membuktikan sebarannya konstan; sampel kecil bisa melewatkan masalah yang nyata."
    ),
    "next_step": "Tidak perlu perubahan untuk masalah ini. Tetap gunakan standard error biasa.",
}
_AC_CHECKS = (
    "Apakah setiap galat (residual) terkait dengan galat sebelumnya. Ini penting bila baris data "
    "Anda berurutan waktu, seperti bulan atau tahun."
)
_AC_MEANING = (
    "Koefisien Anda bisa tetap tidak bias, tetapi standard error biasa umumnya terlalu kecil, sehingga "
    "efek tampak lebih signifikan daripada seharusnya. Ini juga bisa berarti model melewatkan sesuatu "
    "yang terbawa dari satu periode ke periode berikutnya."
)
_AC_NEXT = (
    "Estimasi ulang dengan standard error Newey-West (HAC), misalnya "
    ".fit(cov_type='HAC', cov_kwds={{'maxlags': 4}}). Pertimbangkan juga menambah lag dari y atau "
    "prediktor penting, atau suku tren dan musim."
)
_NO_CHANGE = "Tidak perlu perubahan untuk masalah ini."
_WANDERS_MEANING = (
    "Deret yang mengembara tidak punya rata-rata tetap, sehingga meregresikan satu deret yang mengembara "
    "pada deret lain bisa menunjukkan hubungan kuat yang sebenarnya tidak nyata (regresi palsu atau spurious)."
)
_WANDERS_NEXT = (
    "Gunakan perubahan deret, misalnya series.diff().dropna(), lalu uji lagi. Jika Anda punya dua atau "
    "lebih deret mengembara yang mungkin bergerak bersama, uji kointegrasi sebelum melakukan differencing."
)
_STEADY_MEANING = "Deret tampaknya terus kembali ke tingkatnya, jadi wajar memakainya dalam regresi apa adanya, tanpa differencing."

CATALOG = {
    "id": {
        "heteroskedasticity": {
            "checks": (
                "Apakah sebaran galat (residual) merata, atau melebar ketika nilainya makin besar. "
                "Sebaran yang merata disebut homoskedastisitas."
            ),
            "problem": _HET_PROBLEM,
            "ok": _HET_OK,
        },
        "goldfeld_quandt": {
            "checks": "Apakah galat menyebar lebih lebar pada nilai {sorted_by} yang tinggi dibanding yang rendah.",
            "problem": _HET_PROBLEM,
            "ok": _HET_OK,
        },
        "jarque_bera": {
            "checks": (
                "Apakah galat (atau sebuah variabel) berbentuk lonceng. Uji ini melihat skewness "
                "(kemencengan, 0 untuk lonceng) dan kurtosis (ekor tebal, 3 untuk lonceng)."
            ),
            "problem": {
                "verdict": "{What} tidak berbentuk lonceng (skewness {skew}, kurtosis {kurt}; {p}, di bawah {alpha}).",
                "meaning": "{jb_meaning}",
                "next_step": "{normal_next}",
            },
            "ok": {
                "verdict": (
                    "Tidak ada tanda jelas bahwa {what} menyimpang dari bentuk lonceng "
                    "(skewness {skew}, kurtosis {kurt}; {p})."
                ),
                "meaning": (
                    "Metode yang mengasumsikan bentuk lonceng aman dari sisi ini. Sampel kecil tetap bisa "
                    "menyembunyikan penyimpangan nyata, jadi plot singkat tetap berguna."
                ),
                "next_step": _NO_CHANGE,
            },
        },
        "shapiro_wilk": {
            "checks": "Apakah galat (atau sebuah variabel) berbentuk lonceng.",
            "problem": {
                "verdict": "{What} tidak berbentuk lonceng ({p}, di bawah {alpha}).",
                "meaning": (
                    "Metode yang mengasumsikan bentuk lonceng bisa memberi p-value yang meleset, terutama "
                    "pada sampel kecil.{sw_extra}"
                ),
                "next_step": (
                    "Lihat histogram atau Q-Q plot dan periksa pencilan (outlier). Log bisa membantu variabel "
                    "positif yang menceng; metode bootstrap atau berbasis peringkat tidak memerlukan bentuk lonceng."
                ),
            },
            "ok": {
                "verdict": "Tidak ada tanda jelas bahwa {what} menyimpang dari bentuk lonceng ({p}, tidak di bawah {alpha}).",
                "meaning": "Metode yang mengasumsikan bentuk lonceng aman dari sisi ini.",
                "next_step": _NO_CHANGE,
            },
        },
        "reset": {
            "checks": (
                "Apakah model garis lurus melewatkan lengkungan atau interaksi, dengan menguji apakah pangkat "
                "dari nilai prediksi menambah sesuatu."
            ),
            "problem": {
                "verdict": "Bentuk model mungkin keliru ({p}, di bawah {alpha}).",
                "meaning": (
                    "Kemungkinan ada prediktor yang memengaruhi y secara melengkung, atau dua prediktor bekerja "
                    "bersama. Model garis lurus lalu memberi efek yang menyesatkan."
                ),
                "next_step": (
                    "Coba suku kuadrat (I(x**2)), log (np.log(x) atau np.log(y)), atau interaksi (x1:x2), "
                    "dipandu teori dan plot residual. RESET menunjukkan ada yang kurang, bukan apa yang kurang."
                ),
            },
            "ok": {
                "verdict": "Tidak ada tanda jelas bahwa bentuk model keliru ({p}, tidak di bawah {alpha}).",
                "meaning": "Pangkat dari nilai prediksi tidak menambah apa-apa, jadi bentuk garis lurus tampak memadai.",
                "next_step": _NO_CHANGE,
            },
        },
        "durbin_watson": {
            "checks": _AC_CHECKS,
            "positive": {
                "verdict": (
                    "Durbin-Watson bernilai {dw}, jauh di bawah 2. Galat cenderung mengikuti galat "
                    "sebelumnya (autokorelasi positif)."
                ),
                "meaning": _AC_MEANING,
                "next_step": "Konfirmasi dengan breusch_godfrey(model), yang memberi p-value. " + _AC_NEXT,
            },
            "negative": {
                "verdict": (
                    "Durbin-Watson bernilai {dw}, jauh di atas 2. Galat cenderung berganti tanda dari satu "
                    "periode ke periode berikutnya (autokorelasi negatif)."
                ),
                "meaning": _AC_MEANING,
                "next_step": "Konfirmasi dengan breusch_godfrey(model), yang memberi p-value. " + _AC_NEXT,
            },
            "ok": {
                "verdict": "Durbin-Watson bernilai {dw}, dekat dengan 2. Tidak ada tanda jelas autokorelasi orde pertama.",
                "meaning": (
                    "Menurut aturan praktis yang umum, setiap galat tampaknya tidak terkait dengan galat "
                    "sebelumnya. Durbin-Watson hanya melihat satu langkah ke belakang, jadi bisa melewatkan "
                    "pola yang lebih panjang."
                ),
                "next_step": "Untuk p-value formal dan lag yang lebih panjang, jalankan breusch_godfrey(model).",
            },
        },
        "breusch_godfrey": {
            "checks": _AC_CHECKS,
            "problem": {
                "verdict": (
                    "Galat terkait dengan galat sebelumnya dalam {lags} periode ({p}, di bawah {alpha}). "
                    "Inilah autokorelasi."
                ),
                "meaning": _AC_MEANING,
                "next_step": _AC_NEXT,
            },
            "ok": {
                "verdict": (
                    "Tidak ada tanda jelas bahwa galat terkait dengan galat sebelumnya dalam {lags} periode "
                    "({p}, tidak di bawah {alpha})."
                ),
                "meaning": (
                    "Standard error biasa cukup layak untuk masalah ini. Pola yang lebih panjang dari {lags} "
                    "periode tidak diperiksa."
                ),
                "next_step": _NO_CHANGE,
            },
        },
        "ljung_box": {
            "checks": "Apakah nilai dalam sebuah deret, atau galat model, terkait dengan nilai-nilai sebelumnya.",
            "problem": {
                "verdict": "Nilai dalam {lb_what} terkait dengan nilai sebelumnya dalam {lags} periode ({p}, di bawah {alpha}).",
                "meaning": (
                    "Ada pola waktu yang belum ditangkap model, sehingga prakiraan dan standard error yang "
                    "mengasumsikan galat independen bisa meleset."
                ),
                "next_step": (
                    "Tambahkan lag ke model (misalnya suku AR), atau modelkan deret dengan ARIMA. Untuk "
                    "regresi, standard error Newey-West (HAC) membantu."
                ),
            },
            "ok": {
                "verdict": (
                    "Tidak ada tanda jelas bahwa {lb_what} terkait dengan nilai sebelumnya dalam {lags} periode "
                    "({p}, tidak di bawah {alpha})."
                ),
                "meaning": "Nilai-nilainya tampak seperti derau (noise) independen pada rentang lag ini.",
                "next_step": _NO_CHANGE,
            },
        },
        "adf": {
            "checks": (
                "Apakah deret mengembara tanpa tingkat tetap untuk kembali (unit root), atau terus kembali "
                "ke tingkat yang stabil (stasioner)."
            ),
            "ok": {
                "verdict": "Deret tampak stasioner di sekitar {trend_id} ({p}, di bawah {alpha}).",
                "meaning": _STEADY_MEANING,
                "next_step": (
                    "Anda bisa memakai deret dalam level. Untuk memastikan, jalankan juga kpss(); kedua uji "
                    "bersama memberi jawaban yang lebih kuat."
                ),
            },
            "problem": {
                "verdict": "Deret tampak mengembara (unit root tidak dapat ditolak, {p}, tidak di bawah {alpha}).",
                "meaning": _WANDERS_MEANING,
                "next_step": _WANDERS_NEXT,
            },
        },
        "kpss": {
            "checks": (
                "Pertanyaan yang sama dengan ADF, dari arah sebaliknya: uji ini berangkat dari anggapan bahwa "
                "deret stabil lalu mencari bukti bahwa deret mengembara."
            ),
            "problem": {
                "verdict": "Deret tidak tampak stasioner di sekitar {trend_id} ({p}, di bawah {alpha}).",
                "meaning": _WANDERS_MEANING,
                "next_step": _WANDERS_NEXT,
            },
            "ok": {
                "verdict": (
                    "Tidak ada bukti jelas yang menentang stasioneritas di sekitar {trend_id} "
                    "({p}, tidak di bawah {alpha})."
                ),
                "meaning": _STEADY_MEANING,
                "next_step": "Jalankan juga adf() pada deret ini; kedua uji bersama memberi jawaban yang lebih kuat.",
            },
        },
        "engle_granger": {
            "checks": (
                "Apakah deret-deret yang masing-masing mengembara tetap memiliki hubungan jangka panjang yang "
                "stabil, sehingga tidak pernah terpisah jauh (seperti orang yang mengajak anjing berjalan dengan tali)."
            ),
            "ok": {
                "verdict": (
                    "Deret-deret ini terkointegrasi: mereka memiliki hubungan jangka panjang yang stabil "
                    "({p}, di bawah {alpha})."
                ),
                "meaning": (
                    "Meskipun tiap deret mengembara, selisih di antara mereka terus menyempit kembali. Regresi "
                    "dalam level menggambarkan hubungan jangka panjang yang nyata, bukan regresi palsu."
                ),
                "next_step": (
                    "Modelkan perubahan jangka pendek dan tarikan kembali ke hubungan jangka panjang dengan "
                    "model koreksi kesalahan (ECM atau VECM). Lihat johansen() untuk lebih dari dua deret."
                ),
            },
            "problem": {
                "verdict": "Tidak ada hubungan jangka panjang yang jelas di antara deret-deret ini ({p}, tidak di bawah {alpha}).",
                "meaning": "Regresi deret-deret ini dalam level bisa menunjukkan hubungan yang tidak nyata (regresi palsu).",
                "next_step": (
                    "Gunakan perubahan (differencing) deret-deret tersebut. Jika Anda memperkirakan ada hubungan, "
                    "periksa pengaturan tren dan coba johansen(), yang tidak bergantung pada deret mana yang menjadi y."
                ),
            },
        },
        "hausman": {
            "checks": (
                "Apakah estimasi random effects berbeda secara sistematis dari estimasi fixed effects. Jika ya, "
                "model random effects kemungkinan bias karena efek tingkat unit terkait dengan prediktor Anda."
            ),
            "problem": {
                "verdict": "Gunakan fixed effects. Estimasi random effects berbeda secara sistematis ({p}, di bawah {alpha}).",
                "meaning": (
                    "Ada sesuatu pada tiap unit (orang, perusahaan, negara) yang tidak Anda ukur dan terkait "
                    "dengan prediktor Anda. Random effects akan mencampurkannya ke dalam koefisien; fixed effects "
                    "menghilangkannya.{pd_extra}"
                ),
                "next_step": (
                    "Laporkan model fixed effects. Pertimbangkan standard error yang dikelompokkan (clustered) per "
                    "unit, misalnya .fit(cov_type='clustered', cluster_entity=True) di linearmodels."
                ),
            },
            "ok": {
                "verdict": (
                    "Random effects dapat diterima. Tidak ada perbedaan sistematis dengan fixed effects "
                    "({p}, tidak di bawah {alpha})."
                ),
                "meaning": (
                    "Data tidak menunjukkan bahwa efek tingkat unit terkait dengan prediktor Anda, jadi random "
                    "effects memberi jawaban serupa dengan presisi lebih tinggi, dan tetap mempertahankan variabel "
                    "yang tidak berubah sepanjang waktu.{pd_extra}"
                ),
                "next_step": (
                    "Anda bisa melaporkan random effects. Tampilkan hasil fixed effects di sampingnya sebagai uji "
                    "ketahanan (robustness check)."
                ),
            },
        },
        "vif": {
            "checks": (
                "Apakah beberapa prediktor tumpang tindih begitu besar sehingga model tidak bisa memisahkan "
                "efeknya. VIF 1 berarti tidak ada tumpang tindih; di atas 5 perlu diperhatikan; di atas 10 serius."
            ),
            "problem": {
                "verdict": "Tumpang tindih kuat antar prediktor: {list}.{inf_extra}",
                "meaning": (
                    "Model kesulitan memisahkan efek prediktor-prediktor ini, sehingga standard error-nya "
                    "membengkak dan tanda serta besarnya bisa berubah karena perubahan kecil pada data. "
                    "Prediksi tidak terganggu."
                ),
                "next_step": (
                    "Buang salah satu prediktor yang tumpang tindih, gabungkan menjadi satu ukuran, atau pusatkan "
                    "(centering) variabel sebelum membuat kuadrat atau interaksi. Jika Anda hanya peduli pada "
                    "prediksi, biarkan saja."
                ),
            },
            "watch": {
                "verdict": "Ada tumpang tindih yang perlu diperhatikan: {list}. Tidak ada yang di atas {serious_at}.",
                "meaning": (
                    "Prediktor-prediktor ini berbagi sebagian informasinya, sehingga estimasinya kurang presisi, "
                    "tetapi tidak sampai serius."
                ),
                "next_step": "Biasanya aman dipertahankan. Sebutkan jika koefisien yang terdampak tidak signifikan.",
            },
            "ok": {
                "verdict": "Tidak ada tumpang tindih yang mengkhawatirkan antar prediktor. VIF tertinggi adalah {worst_value} ({worst}).",
                "meaning": "Setiap prediktor membawa cukup informasi sendiri agar model bisa mengestimasinya.",
                "next_step": _NO_CHANGE,
            },
        },
        # Added in 0.2.0
        **{
            key: {
                "checks": checks,
                "problem": {
                    "verdict": "{What} tidak berbentuk lonceng ({p}, di bawah {alpha}).",
                    "meaning": (
                        "Metode yang mengasumsikan bentuk lonceng bisa memberi p-value yang meleset, terutama "
                        "pada sampel kecil.{sw_extra}"
                    ),
                    "next_step": (
                        "Lihat histogram atau Q-Q plot dan periksa pencilan (outlier). Log bisa membantu variabel "
                        "positif yang menceng; metode bootstrap atau berbasis peringkat tidak memerlukan bentuk lonceng."
                    ),
                },
                "ok": {
                    "verdict": (
                        "Tidak ada tanda jelas bahwa {what} menyimpang dari bentuk lonceng ({p}, tidak di bawah {alpha})."
                    ),
                    "meaning": "Metode yang mengasumsikan bentuk lonceng aman dari sisi ini.",
                    "next_step": _NO_CHANGE,
                },
            }
            for key, checks in (
                (
                    "anderson_darling",
                    "Apakah nilai-nilainya berbentuk lonceng, dengan perhatian khusus pada ekor, tempat pencilan berada.",
                ),
                (
                    "lilliefors",
                    "Apakah nilai-nilainya berbentuk lonceng, dengan mencari selisih terbesar antara sebaran kumulatif "
                    "data dan kurva lonceng.",
                ),
                (
                    "dagostino",
                    "Apakah nilai-nilainya berbentuk lonceng, dengan menggabungkan uji kemencengan (skewness) dan uji "
                    "ekor tebal (kurtosis).",
                ),
                (
                    "shapiro_francia",
                    "Apakah nilai-nilainya berbentuk lonceng, dengan memeriksa seberapa dekat nilai yang diurutkan "
                    "dengan nilai dari kurva lonceng.",
                ),
            )
        },
        "hosmer_lemeshow": {
            "checks": (
                "Apakah peluang yang diprediksi model sesuai dengan kejadian sebenarnya. Kasus dibagi ke dalam "
                "kelompok menurut peluang prediksinya, lalu jumlah hasil 'ya' yang diharapkan dibandingkan dengan "
                "jumlah sebenarnya."
            ),
            "problem": {
                "verdict": "Peluang yang diprediksi tidak cocok dengan hasil yang terjadi ({p}, di bawah {alpha}).",
                "meaning": (
                    "Pada sebagian kelompok kasus, model mengharapkan jauh lebih banyak, atau lebih sedikit, hasil "
                    "'ya' daripada yang terjadi. Arah koefisien mungkin tetap benar, tetapi peluang yang diberikan "
                    "model meleset."
                ),
                "next_step": (
                    "Cari prediktor yang terlewat, bentuk lengkung (tambahkan suku kuadrat) atau interaksi. Jalankan "
                    "pm.link_test(model) untuk memeriksa bentuk model."
                ),
            },
            "ok": {
                "verdict": "Tidak ada selisih jelas antara peluang prediksi dan hasil ({p}, tidak di bawah {alpha}).",
                "meaning": (
                    "Di setiap kelompok, jumlah hasil 'ya' yang diharapkan model dekat dengan jumlah yang terjadi. "
                    "Ini disebut kalibrasi yang baik."
                ),
                "next_step": _NO_CHANGE,
            },
        },
        "link_test": {
            "checks": (
                "Apakah bentuk model sudah benar. Model diestimasi ulang dengan prediksinya sendiri dan kuadrat "
                "prediksi itu. Jika kuadratnya membantu, ada yang terlewat dalam model."
            ),
            "problem": {
                "verdict": (
                    "Bentuk model tampaknya keliru: kuadrat prediksi masih menambah informasi ({p}, di bawah {alpha})."
                ),
                "meaning": (
                    "Ada sesuatu yang penting bagi hasil yang belum masuk model, misalnya prediktor yang terlewat, "
                    "efek yang melengkung, atau interaksi antar prediktor."
                ),
                "next_step": (
                    "Coba tambahkan suku kuadrat untuk prediktor kontinu, misalnya I(usia**2), atau interaksi yang "
                    "masuk akal, lalu uji lagi."
                ),
            },
            "ok": {
                "verdict": "Tidak ada tanda jelas bahwa bentuk model keliru ({p}, tidak di bawah {alpha}).",
                "meaning": "Kuadrat prediksi tidak menambah apa-apa yang jelas, jadi prediktor masuk dengan cara yang wajar.",
                "next_step": _NO_CHANGE,
            },
        },
        "overdispersion": {
            "checks": (
                "Apakah data cacah (count) menyebar lebih lebar daripada yang diasumsikan model Poisson. Poisson "
                "mengharapkan varians sama dengan rata-rata."
            ),
            "over": {
                "verdict": (
                    "Data cacah bervariasi lebih besar daripada yang diizinkan Poisson ({p}, di bawah {alpha}). "
                    "Inilah overdispersi; variansnya sekitar {ratio} kali yang diharapkan Poisson."
                ),
                "meaning": (
                    "Koefisien Poisson masih cukup layak, tetapi standard error-nya terlalu kecil, sehingga p-value "
                    "tampak lebih kuat daripada seharusnya."
                ),
                "next_step": (
                    "Gunakan model binomial negatif, misalnya smf.negativebinomial('y ~ x', data=df).fit(), atau "
                    "tetap Poisson dengan standard error robust .fit(cov_type='HC0')."
                ),
            },
            "ok": {
                "verdict": "Tidak ada tanda jelas bahwa varians berbeda dari rata-rata ({p}, tidak di bawah {alpha}).",
                "meaning": "Asumsi Poisson bahwa varians sama dengan rata-rata cukup wajar untuk data ini.",
                "next_step": _NO_CHANGE,
            },
        },
        "influence": {
            "checks": (
                "Apakah beberapa baris punya tarikan yang terlalu besar terhadap hasil. Jarak Cook mengukur "
                "seberapa banyak nilai prediksi berubah bila satu baris dikeluarkan."
            ),
            "problem": {
                "verdict": "{n_bad} observasi berpengaruh besar terhadap hasil (jarak Cook di atas {cutoff}): {bad_rows_id}.",
                "meaning": (
                    "Mengeluarkan salah satu baris ini akan banyak mengubah garis regresi. Koefisien mungkin lebih "
                    "banyak bercerita tentang beberapa kasus ini daripada tentang data secara keseluruhan."
                ),
                "next_step": (
                    "Periksa baris ini dulu: salah ketik atau kasus dari kelompok lain harus diperbaiki atau "
                    "dikeluarkan, dengan catatan di tulisan Anda. Jika asli, laporkan hasil dengan dan tanpa baris "
                    "itu, atau gunakan regresi robust seperti smf.rlm('y ~ x', data=df).fit()."
                ),
            },
            "ok": {
                "verdict": (
                    "Tidak ada satu observasi pun yang mendominasi hasil. Jarak Cook terbesar adalah {worst}, di "
                    "bawah aturan praktis {cutoff}.{watch_id}"
                ),
                "meaning": (
                    "Mengeluarkan satu baris mana pun tidak akan banyak mengubah garis regresi, jadi hasil tidak "
                    "bergantung pada beberapa kasus."
                ),
                "next_step": _NO_CHANGE,
            },
        },
        "poolability": {
            "checks": (
                "Apakah fixed effects menambah sesuatu: apakah unit (orang, perusahaan, negara) berbeda dengan cara "
                "yang tidak tertangkap prediktor? Jika tidak, satu regresi gabungan (pooled) sudah cukup."
            ),
            "problem": {
                "verdict": "Fixed effects penting: unit-unit berbeda dengan cara yang tidak tertangkap prediktor ({p}, di bawah {alpha}).",
                "meaning": (
                    "Regresi gabungan (pooled OLS) akan mengabaikan perbedaan ini dan bisa mencampurkannya ke dalam "
                    "koefisien. Model fixed effects lebih tepat daripada pooled OLS."
                ),
                "next_step": "Pertahankan fixed effects. Untuk memilih fixed atau random effects, jalankan pm.hausman(fixed, random).",
            },
            "ok": {
                "verdict": "Tidak ada tanda jelas bahwa fixed effects penting ({p}, tidak di bawah {alpha}).",
                "meaning": "Unit-unit tidak banyak berbeda setelah prediktor masuk model, jadi pooled OLS memberi jawaban serupa.",
                "next_step": "Anda bisa memakai pooled OLS. Tampilkan hasil fixed effects sebagai uji ketahanan.",
            },
        },
    }
}

STARTING_ASSUMPTION = {
    "id": {
        "heteroskedasticity": "sebaran galat sama di semua tempat",
        "goldfeld_quandt": "sebaran galat sama pada kelompok rendah dan tinggi",
        "jarque_bera": "nilai-nilainya berbentuk lonceng",
        "shapiro_wilk": "nilai-nilainya berbentuk lonceng",
        "reset": "bentuk garis lurus dari model sudah benar",
        "breusch_godfrey": "setiap galat tidak terkait dengan galat sebelumnya",
        "ljung_box": "setiap nilai tidak terkait dengan nilai sebelumnya",
        "adf": "deret mengembara (memiliki unit root)",
        "kpss": "deret stabil (stasioner)",
        "engle_granger": "deret-deret tidak memiliki hubungan jangka panjang",
        "hausman": "random effects sudah tepat (memberi jawaban yang sama dengan fixed effects)",
        "anderson_darling": "nilai-nilainya berbentuk lonceng",
        "lilliefors": "nilai-nilainya berbentuk lonceng",
        "dagostino": "nilai-nilainya berbentuk lonceng",
        "shapiro_francia": "nilai-nilainya berbentuk lonceng",
        "hosmer_lemeshow": "peluang yang diprediksi sesuai dengan kejadian sebenarnya",
        "link_test": "bentuk model sudah benar",
        "overdispersion": "varians data cacah sama dengan rata-ratanya",
        "poolability": "semua fixed effects nol, sehingga pooled OLS sudah cukup",
    }
}

RULE_OF_THUMB = {
    "id": {
        "durbin_watson": "nilai antara 1,5 dan 2,5 biasanya dianggap baik; 2 adalah ideal",
        "vif": "VIF di atas 5 perlu diperhatikan dan di atas 10 serius",
    }
}


class _Safe(dict):
    def __missing__(self, key):
        return "{" + key + "}"


def _derived(result, language: str) -> dict:
    """Language-specific pieces that depend on the result's parameters."""
    p = dict(result.params)
    if language == "id":
        if "p" in p and isinstance(p["p"], str):
            p["p"] = p["p"].replace("p at most", "p paling besar").replace("p at least", "p paling kecil")
        model = p.get("model")
        p["what"] = "galat (residual)" if model else "data"
        p["What"] = "Galat (residual)" if model else "Data"
        p["lb_what"] = "galat (residual)" if model else "deret ini"
        p["trend_id"] = {
            "c": "rata-rata yang konstan",
            "ct": "rata-rata konstan ditambah tren garis lurus",
        }.get(p.get("trend", "c"), "rata-rata yang konstan")
        p["sw_extra"] = " Koefisien tetap tidak bias." if model else ""
        p["bad_rows_id"] = ", ".join(f"baris {r} ({v})" for r, v in p.get("bad_rows", []))
        watch_rows = ", ".join(f"baris {r} ({v})" for r, v in p.get("watch_rows", []))
        p["watch_id"] = (
            f" {p['n_watch']} baris berada di atas 4/n dan layak dilihat sekilas: {watch_rows}."
            if p.get("n_watch")
            else ""
        )
        p["inf_extra"] = (
            " VIF tak hingga berarti satu prediktor merupakan kombinasi persis dari prediktor lain."
            if p.get("infinite")
            else ""
        )
        p["pd_extra"] = (
            " Selisih kedua matriks kovarians tidak definit positif, sehingga dipakai invers umum. Uji bisa "
            "kurang andal di sini; versi robust (Mundlak) lebih aman."
            if p.get("pd_warning")
            else ""
        )
        if not model:
            p["jb_meaning"] = (
                "Metode yang mengasumsikan bentuk lonceng, seperti uji t pada sampel kecil, bisa memberi p-value "
                "yang meleset untuk variabel ini. Dalam regresi, yang penting adalah bentuk galatnya, bukan "
                "bentuk tiap variabel."
            )
            p["normal_next"] = (
                "Lihat histogram atau Q-Q plot dan periksa pencilan (outlier). Untuk variabel positif yang "
                "menceng, log bisa membantu. Uji berbasis peringkat (seperti Mann-Whitney) tidak memerlukan "
                "bentuk lonceng."
            )
        else:
            p["jb_meaning"] = (
                f"Dengan {p.get('n')} observasi, hal ini tidak seberat kedengarannya: koefisien OLS tetap tidak "
                "bias, dan uji t serta uji F mendekati benar pada sampel besar. Penyebabnya mungkin lebih penting, "
                "misalnya beberapa nilai ekstrem atau variabel terikat yang menceng."
                if p.get("large")
                else f"Dengan hanya {p.get('n')} observasi, p-value dan selang kepercayaan yang mengasumsikan "
                "bentuk lonceng bisa meleset. Koefisien tetap tidak bias."
            )
            p["normal_next"] = (
                "Lihat histogram atau Q-Q plot residual dan periksa pencilan (outlier). Untuk variabel terikat "
                "positif yang menceng, coba log(y). Selang kepercayaan bootstrap tidak memerlukan bentuk lonceng."
            )
    return p


def translate(result, field: str, language: str) -> str | None:
    """Return ``field`` of ``result`` in ``language``, or None if not translated."""
    entry: Any = CATALOG.get(language, {}).get(result.key)
    if not entry:
        return None
    template = entry.get("checks") if field == "checks" else entry.get(result.outcome, {}).get(field)
    if template is None:
        return None
    return template.format_map(_Safe(_derived(result, language)))


def label(text: str, language: str) -> str:
    return LABELS.get(language, {}).get(text, text)


def test_name(name: str, language: str) -> str:
    return TEST_NAMES.get(language, {}).get(name, name)


def how_to_read(result, language: str) -> str | None:
    rule = RULE_OF_THUMB.get(language, {}).get(result.key)
    if rule:
        return f"Ini aturan praktis, bukan uji formal: {rule}."
    start = STARTING_ASSUMPTION.get(language, {}).get(result.key)
    if start and result.p_value is not None and result.alpha is not None:
        return (
            f"Uji ini berangkat dari anggapan bahwa {start}. p-value di bawah {result.alpha:g} berarti data "
            "seperti milik Anda jarang muncul jika anggapan itu benar, sehingga anggapan itu ditolak. p-value "
            "yang lebih besar berarti data tidak memberi cukup bukti untuk menolaknya, dan itu tidak sama "
            "dengan membuktikannya."
        )
    return None


_REPORT_TEXT = {
    "id": [
        (
            r"^Regression check \(n = (\d+), (\d+) predictors?\)$",
            r"Pemeriksaan regresi (n = \1, \2 prediktor)",
        ),
        (
            r"^Stationarity check \(ADF and KPSS together\)$",
            "Pemeriksaan stasioneritas (ADF dan KPSS bersama)",
        ),
        (r"^Instrumental variable check$", "Pemeriksaan variabel instrumen"),
        (
            r"^VIF was skipped because the model has only one predictor\.$",
            "VIF dilewati karena model hanya punya satu prediktor.",
        ),
        (
            r"^Autocorrelation checks were skipped because the rows are not marked as time ordered\. "
            r"Use diagnose\(model, time_series=True\) if they are\.$",
            "Pemeriksaan autokorelasi dilewati karena baris data tidak ditandai berurutan waktu. "
            "Gunakan diagnose(model, time_series=True) jika memang berurutan waktu.",
        ),
        (
            r"^Both tests agree: the series is stationary\. Use it in levels\.$",
            "Kedua uji sepakat: deret ini stasioner. Gunakan dalam level.",
        ),
        (
            r"^Both tests agree: the series wanders \(has a unit root\)\. Use its changes \(differences\), "
            r"or test for cointegration with related series\.$",
            "Kedua uji sepakat: deret ini mengembara (memiliki unit root). Gunakan perubahannya (differencing), "
            "atau uji kointegrasi dengan deret terkait.",
        ),
        (
            r"^The tests disagree: ADF says steady, KPSS says it wanders\..*$",
            "Kedua uji tidak sepakat: ADF menyatakan stabil, KPSS menyatakan mengembara. Ini sering terjadi bila "
            "ada tren atau patahan pada deret. Coba trend='ct', buat plot deret, dan cari pergeseran mendadak.",
        ),
        (
            r"^The tests disagree: neither finds clear evidence either way\..*$",
            "Kedua uji tidak memberi bukti jelas ke arah mana pun. Deret mungkin terlalu pendek untuk "
            "disimpulkan. Perlakukan dengan hati-hati; differencing adalah pilihan yang lebih aman untuk regresi.",
        ),
        (r"^Normality checks \((\d+) residuals\)$", r"Pemeriksaan normalitas (\1 residual)"),
        (r"^Normality checks \((\d+) values\)$", r"Pemeriksaan normalitas (\1 nilai)"),
        (r"^Normality checks$", "Pemeriksaan normalitas"),
        (r"^Overall: .*", lambda m: _overall_id(m.group(0))),
        (r"^No checks were found to weigh\.$", "Tidak ada hasil pemeriksaan yang bisa ditimbang."),
        (
            r"^This model already uses robust standard errors(?: \((.*)\))?, so its p-values and confidence "
            r"intervals allow for uneven spread of the errors\.$",
            "Model ini sudah memakai standard error robust, sehingga p-value dan selang kepercayaannya sudah "
            "memperhitungkan sebaran galat yang tidak rata.",
        ),
        (
            r"^White was skipped: the White test needs more observations than its (\d+) terms \(have (\d+)\)\. "
            r"Use breusch_pagan\(\) instead\.$",
            r"White dilewati: uji White butuh observasi lebih banyak dari \1 sukunya (hanya ada \2). Gunakan "
            r"breusch_pagan().",
        ),
        (r"^(\S+) was skipped: (.*)$", r"\1 dilewati: \2"),
    ]
}


def _overall_id(text: str) -> str:
    """Translate the overall verdict that normality_tests() adds as its first note."""
    import re

    extra = ""
    m = re.search(
        r" With (\d+) observations, regression p-values are close to right even when the errors are not "
        r"bell-shaped\.$",
        text,
    )
    if m:
        extra = f" Dengan {m.group(1)} observasi, p-value regresi mendekati benar meski galat tidak berbentuk lonceng."
        text = text[: m.start()]
    what = "galat (residual)" if "errors (residuals)" in text else "data"
    patterns = [
        (
            r"^Overall: none of the (\d+) tests finds",
            "Secara keseluruhan: tidak satu pun dari {0} uji menemukan "
            "penyimpangan yang jelas dari bentuk lonceng.",
        ),
        (
            r"^Overall: all (\d+) tests agree",
            "Secara keseluruhan: ke-{0} uji sepakat bahwa " + what + " tidak berbentuk lonceng.",
        ),
        (
            r"^Overall: most tests \((\d+) of (\d+)\)",
            "Secara keseluruhan: sebagian besar uji ({0} dari {1}) "
            "menemukan bahwa " + what + " tidak berbentuk lonceng.",
        ),
        (
            r"^Overall: the tests disagree \((\d+) of (\d+)",
            "Secara keseluruhan: uji-uji tidak sepakat ({0} dari "
            "{1} menemukan penyimpangan). Penyimpangannya, jika ada, ringan; plot Q-Q akan menunjukkan letaknya.",
        ),
    ]
    for pattern, out in patterns:
        m2 = re.match(pattern, text)
        if m2:
            return out.format(*m2.groups()) + extra
    return text + extra


def report_text(text: str, language: str) -> str:
    import re

    for pattern, repl in _REPORT_TEXT.get(language, []):
        if re.match(pattern, text):
            return re.sub(pattern, repl, text)  # type: ignore[call-overload]
    return text
