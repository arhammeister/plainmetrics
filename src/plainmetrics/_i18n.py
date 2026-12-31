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
    if language == "id":
        _derived_more(p, result)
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
        # Added in 0.4.0: the rest of the notes that plainmetrics.explain adds to a regression.
        (
            r"^The usual checks for uneven spread and bell shape assume ordinary least squares, so they are not "
            r"run on a (\w+) model, which already allows for uneven or related errors\.$",
            r"Pemeriksaan sebaran tidak rata dan bentuk lonceng mengasumsikan kuadrat terkecil biasa (OLS), jadi "
            r"tidak dijalankan pada model \1, yang sudah mengizinkan galat yang tidak rata atau saling berhubungan.",
        ),
        (
            r"^(\S+) was skipped: VIF needs at least two predictors besides the constant\.$",
            r"\1 dilewati: VIF memerlukan sedikitnya dua prediktor selain konstanta.",
        ),
        (
            r"^(.+) was skipped: This check works on statsmodels OLS, WLS and GLM results\.$",
            r"\1 dilewati: pemeriksaan ini hanya untuk hasil OLS, WLS dan GLM dari statsmodels.",
        ),
        (r"^(\S+) was skipped: (.*)$", r"\1 dilewati: \2"),
        (r"^(.+) could not run \((.*)\)\.$", r"\1 tidak bisa dijalankan (\2)."),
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


# ---------------------------------------------------------------------------
# Added in 0.4.0: more normality tests, multivariate normality and
# collinearity diagnostics.
# ---------------------------------------------------------------------------

_SHAPE_SIDES = {
    "skewness_test": (
        "condong ke kanan: ada ekor panjang berisi nilai tinggi",
        "condong ke kiri: ada ekor panjang berisi nilai rendah",
    ),
    "kurtosis_test": (
        "punya ekor lebih tebal daripada kurva lonceng: nilai ekstrem lebih sering muncul",
        "punya ekor lebih tipis daripada kurva lonceng: nilai lebih merata, dengan sedikit nilai ekstrem",
    ),
}
_SHAPE_SIDES["bonett_seier"] = _SHAPE_SIDES["kurtosis_test"]
_SHAPE_NEXT = {
    "skewness_test": (
        "Lihat histogram. Ekor kanan yang panjang pada variabel positif sering menyusut dengan log. Periksa "
        "nilai-nilai yang jauh, siapa tahu salah ketik.",
        "Lihat histogram dan periksa nilai-nilai rendah yang jauh, siapa tahu salah ketik. Ekor kiri yang panjang "
        "sering muncul karena batas atas, misalnya banyak nilai sempurna pada tes.",
    ),
    "kurtosis_test": (
        "Lihat box plot untuk mencari pencilan (outlier). Untuk ekor tebal, metode robust atau bootstrap lebih aman.",
        "Ekor tipis jarang mengganggu p-value regresi. Periksa apakah nilai-nilainya terkumpul dalam rentang tetap, "
        "seperti skala penilaian, atau berasal dari dua kelompok yang berbeda.",
    ),
}
_SHAPE_NEXT["bonett_seier"] = _SHAPE_NEXT["kurtosis_test"]


def _derived_more(p: dict, result) -> None:
    """Indonesian pieces for the tests added in 0.4.0."""
    sides = _SHAPE_SIDES.get(result.key)
    if sides:
        p["side"] = sides[0] if p.get("high") else sides[1]
        p["shape_next"] = _SHAPE_NEXT[result.key][0 if p.get("high") else 1]
    if result.key == "farrar_glauber":
        p["flagged_id"] = f" Prediktor lain menjelaskan {p['flagged']}." if p.get("flagged") else ""
        p["pairs_id"] = f" Pasangan terdekat: {p['pairs']}." if p.get("pairs") else ""


def _shape_entry(checks: str, label_id: str, ok_text: str, meaning: str) -> dict:
    return {
        "checks": checks,
        "problem": {
            "verdict": "{What} {side} (" + label_id + " {value}; {p}, di bawah {alpha}).",
            "meaning": meaning,
            "next_step": "{shape_next}",
        },
        "ok": {
            "verdict": "Tidak ada tanda jelas bahwa {what} "
            + ok_text
            + " ("
            + label_id
            + " {value}; {p}, tidak di bawah {alpha}).",
            "meaning": "Bagian bentuk lonceng ini tampak baik. Sampel kecil bisa menyembunyikan penyimpangan yang nyata.",
            "next_step": _NO_CHANGE,
        },
    }


_TAIL_MEANING = (
    "Ekor menentukan seberapa sering nilai ekstrem muncul, sehingga uji yang mengasumsikan bentuk lonceng bisa "
    "meleset pada sampel kecil."
)

_MV_PROBLEM = {
    "verdict": "Variabel-variabel ini tidak berbentuk lonceng secara bersama ({p}, di bawah {alpha}).",
    "meaning": (
        "Metode yang mengasumsikan bentuk lonceng bersama, seperti MANOVA, SEM dengan maximum likelihood atau "
        "analisis faktor, bisa memberi p-value dan angka kecocokan yang meleset."
    ),
    "next_step": (
        "Jalankan pm.normality_tests pada tiap variabel untuk mencari yang menyimpang, dan periksa pencilan. Lalu "
        "gunakan pilihan robust, seperti koreksi Satorra-Bentler pada SEM, Pillai's trace pada MANOVA, atau bootstrap."
    ),
}
_MV_OK = {
    "verdict": "Tidak ada tanda jelas bahwa variabel-variabel ini menyimpang dari bentuk lonceng bersama ({p}, tidak di bawah {alpha}).",
    "meaning": "Metode yang mengasumsikan bentuk lonceng bersama aman dari sisi ini. Sampel kecil bisa menyembunyikan penyimpangan yang nyata.",
    "next_step": _NO_CHANGE,
}
_GENERIC_NORMAL = CATALOG["id"]["anderson_darling"]

CATALOG["id"].update(
    {
        "kolmogorov_smirnov": {
            **_GENERIC_NORMAL,
            "checks": (
                "Apakah nilai-nilainya mengikuti kurva lonceng, dengan mencari selisih terbesar antara porsi kumulatif "
                "data dan kurva itu."
            ),
        },
        "cramer_von_mises": {
            **_GENERIC_NORMAL,
            "checks": (
                "Apakah nilai-nilainya mengikuti kurva lonceng, dengan menjumlahkan selisih antara porsi kumulatif "
                "data dan kurva itu."
            ),
        },
        "pearson_chi_square": {
            **_GENERIC_NORMAL,
            "checks": (
                "Apakah nilai-nilainya mengikuti kurva lonceng, dengan menghitung berapa nilai yang jatuh di tiap "
                "kelompok yang peluangnya sama."
            ),
        },
        "skewness_test": _shape_entry(
            "Apakah nilai-nilainya condong ke satu sisi (skewness). Kurva lonceng punya skewness 0.",
            "skewness",
            "condong ke satu sisi",
            "Bentuk yang condong menarik rata-rata menjauh dari tengah, dan uji yang mengasumsikan bentuk lonceng "
            "bisa meleset pada sampel kecil.",
        ),
        "kurtosis_test": _shape_entry(
            "Apakah ekornya lebih tebal atau lebih tipis daripada kurva lonceng (kurtosis). Kurva lonceng punya "
            "kurtosis 3.",
            "kurtosis",
            "punya ekor yang berbeda dari kurva lonceng",
            _TAIL_MEANING,
        ),
        "bonett_seier": _shape_entry(
            "Apakah ekornya lebih tebal atau lebih tipis daripada kurva lonceng, dengan ukuran yang tidak mudah "
            "tergoyang satu pencilan. Kurva lonceng bernilai 3.",
            "omega",
            "punya ekor yang berbeda dari kurva lonceng",
            _TAIL_MEANING,
        ),
        "ryan_joiner": {
            "checks": (
                "Apakah nilai-nilainya mengikuti kurva lonceng, dengan melihat seberapa dekat nilai yang diurutkan "
                "dengan nilai dari kurva lonceng. Korelasi yang mendekati 1 berarti baik."
            ),
            "problem": {
                "verdict": "{What} tidak berbentuk lonceng: korelasi {r} di bawah batas {cut} ({p_range}).",
                "meaning": (
                    "Titik-titik melengkung menjauhi garis lurus pada normal probability plot. Metode yang "
                    "mengasumsikan bentuk lonceng bisa memberi p-value yang meleset pada sampel kecil."
                ),
                "next_step": (
                    "Lihat normal probability plot untuk melihat di mana titik-titik melengkung. Log bisa membantu "
                    "variabel positif yang menceng; metode bootstrap atau berbasis peringkat tidak memerlukan bentuk lonceng."
                ),
            },
            "ok": {
                "verdict": (
                    "Tidak ada tanda jelas bahwa {what} menyimpang dari bentuk lonceng: korelasi {r} sama dengan atau di "
                    "atas batas {cut} ({p_range})."
                ),
                "meaning": "Titik-titik berada dekat garis lurus pada normal probability plot.",
                "next_step": _NO_CHANGE,
            },
        },
        "mardia_skewness": {
            "checks": "Apakah variabel-variabel ini bersama-sama condong ke satu sisi (skewness multivariat).",
            "problem": _MV_PROBLEM,
            "ok": _MV_OK,
        },
        "mardia_kurtosis": {
            "checks": "Apakah ekor bersama variabel-variabel ini lebih tebal atau lebih tipis daripada bentuk lonceng.",
            "problem": _MV_PROBLEM,
            "ok": _MV_OK,
        },
        "henze_zirkler": {
            "checks": (
                "Apakah beberapa variabel bersama-sama mengikuti bentuk lonceng, dengan membandingkan data dengan "
                "bentuk lonceng bersama memakai jarak yang halus."
            ),
            "problem": _MV_PROBLEM,
            "ok": _MV_OK,
        },
        "royston": {
            "checks": (
                "Apakah beberapa variabel bersama-sama mengikuti bentuk lonceng, dengan menggabungkan uji Shapiro-Wilk "
                "tiap variabel."
            ),
            "problem": _MV_PROBLEM,
            "ok": _MV_OK,
        },
        "tolerance": {
            "checks": (
                "Seberapa banyak bagian tiap prediktor yang tidak bisa dijelaskan prediktor lain. 1 paling baik; di "
                "bawah 0,2 perlu diperhatikan; di bawah 0,1 serius."
            ),
            "problem": {
                "verdict": "Beberapa prediktor hampir merupakan salinan prediktor lain: {list}.",
                "meaning": (
                    "Sebagian besar dari tiap prediktor ini bisa ditebak dari prediktor lain. Model tidak bisa "
                    "memisahkan efeknya, sehingga standard error-nya membengkak."
                ),
                "next_step": (
                    "Buang atau gabungkan prediktor yang tumpang tindih, atau pusatkan (centering) sebelum membuat "
                    "kuadrat atau interaksi."
                ),
            },
            "watch": {
                "verdict": "Ada tumpang tindih yang perlu diperhatikan: {list}. Tidak ada yang di bawah {serious_at}.",
                "meaning": "Prediktor-prediktor ini berbagi banyak informasi, sehingga estimasinya kurang presisi.",
                "next_step": "Biasanya aman dipertahankan. Sebutkan jika koefisien yang terdampak tidak signifikan.",
            },
            "ok": {
                "verdict": "Setiap prediktor punya cukup informasi sendiri. Tolerance terendah adalah {worst_value} ({worst}).",
                "meaning": "Model bisa membedakan prediktor-prediktor itu.",
                "next_step": _NO_CHANGE,
            },
        },
        "condition_index": {
            "checks": (
                "Apakah prediktor-prediktor, jika dilihat bersama, hampir saling mengulang ke suatu arah tersembunyi. "
                "Indeks kondisi di atas 30 yang merugikan dua koefisien atau lebih tergolong serius."
            ),
            "problem": {
                "verdict": "Tumpang tindih tersembunyi yang kuat: {groups}.",
                "meaning": (
                    "Koefisien-koefisien ini berbagi pengulangan yang hampir persis dalam data, sehingga standard "
                    "error-nya membengkak dan besarnya bisa berubah karena perubahan kecil."
                ),
                "next_step": (
                    "Buang atau gabungkan prediktor yang disebut bersama. Jika konstanta ikut disebut, pusatkan "
                    "(centering) prediktor lalu periksa lagi."
                ),
            },
            "watch": {
                "verdict": (
                    "Ada tumpang tindih tersembunyi: condition number {cn}, tetapi tidak ada hubungan kuat yang merugikan "
                    "dua koefisien atau lebih."
                ),
                "meaning": "Ada pengulangan lemah dalam data. Ini jarang mengubah kesimpulan.",
                "next_step": "Biasanya aman dipertahankan. Lihat proporsi varians jika ada koefisien yang tampak janggal.",
            },
            "ok": {
                "verdict": "Tidak ada tumpang tindih tersembunyi: condition number {cn}, di bawah {warn_at}.",
                "meaning": "Prediktor-prediktor mengarah ke arah yang jelas berbeda.",
                "next_step": _NO_CHANGE,
            },
        },
        "farrar_glauber": {
            "checks": (
                "Apakah prediktor-prediktor saling terkait, prediktor mana yang dijelaskan prediktor lain, dan pasangan "
                "mana yang tetap terkait ketika sisanya dibuat tetap."
            ),
            "problem": {
                "verdict": "Prediktor-prediktor saling terkait ({p}, di bawah {alpha}).{flagged_id}{pairs_id}",
                "meaning": (
                    "Prediktor yang saling terkait membuat estimasi satu sama lain kurang presisi. Pada sampel besar uji "
                    "ini menandai keterkaitan kecil sekalipun, jadi periksa besarnya dengan VIF sebelum bertindak."
                ),
                "next_step": (
                    "Lihat nilai VIF. Bertindaklah hanya jika ada yang di atas 5, misalnya dengan membuang atau "
                    "menggabungkan prediktor."
                ),
            },
            "ok": {
                "verdict": "Tidak ada tanda jelas bahwa prediktor-prediktor saling terkait ({p}, tidak di bawah {alpha}).",
                "meaning": "Prediktor membawa informasi yang terpisah, sehingga model bisa membedakan efeknya.",
                "next_step": _NO_CHANGE,
            },
        },
        "klein": {
            "checks": (
                "Apakah ada prediktor yang dijelaskan prediktor lain lebih baik daripada model menjelaskan variabel "
                "terikat."
            ),
            "problem": {
                "verdict": (
                    "Beberapa prediktor dijelaskan prediktor lain lebih baik daripada variabel terikat (R-kuadrat model "
                    "{r2}): {list}."
                ),
                "meaning": "Menurut aturan Klein, tumpang tindih prediktor ini cukup besar untuk mengaburkan efeknya.",
                "next_step": "Periksa VIF dan indeks kondisi. Pertimbangkan membuang atau menggabungkan prediktor yang disebut.",
            },
            "ok": {
                "verdict": (
                    "Tidak ada prediktor yang dijelaskan prediktor lain lebih baik daripada variabel terikat (R-kuadrat "
                    "model {r2})."
                ),
                "meaning": "Menurut aturan Klein, tumpang tindih antar prediktor tidak mengganggu.",
                "next_step": _NO_CHANGE,
            },
        },
        "gvif": {
            "checks": (
                "Apakah suku-suku model tumpang tindih, dengan memperlakukan semua kolom dummy dari satu faktor sebagai "
                "satu kesatuan. Baca nilai yang disesuaikan dan dikuadratkan seperti VIF: di atas 5 perlu diperhatikan; "
                "di atas 10 serius."
            ),
            "problem": {
                "verdict": "Tumpang tindih kuat antar suku: {list}.",
                "meaning": "Model kesulitan memisahkan efek suku-suku ini, sehingga standard error-nya membengkak.",
                "next_step": (
                    "Buang atau gabungkan suku yang tumpang tindih. Nilai tinggi pada suku interaksi memang wajar dan "
                    "biasanya tidak masalah."
                ),
            },
            "watch": {
                "verdict": "Ada tumpang tindih yang perlu diperhatikan: {list}.",
                "meaning": "Suku-suku ini berbagi sebagian informasinya, sehingga estimasinya kurang presisi.",
                "next_step": "Biasanya aman dipertahankan.",
            },
            "ok": {
                "verdict": (
                    "Tidak ada tumpang tindih yang mengkhawatirkan antar suku. GVIF tersesuaikan tertinggi adalah "
                    "{worst_value} ({worst})."
                ),
                "meaning": "Setiap suku, termasuk tiap faktor secara utuh, membawa cukup informasi sendiri.",
                "next_step": _NO_CHANGE,
            },
        },
    }
)

TEST_NAMES["id"].update(
    {
        "Kolmogorov-Smirnov test (normality)": "Uji Kolmogorov-Smirnov (normalitas)",
        "Cramer-von Mises test (normality)": "Uji Cramer-von Mises (normalitas)",
        "Pearson chi-square test (normality)": "Uji chi-kuadrat Pearson (normalitas)",
        "D'Agostino skewness test (normality)": "Uji skewness D'Agostino (normalitas)",
        "Anscombe-Glynn kurtosis test (normality)": "Uji kurtosis Anscombe-Glynn (normalitas)",
        "Bonett-Seier test (normality)": "Uji Bonett-Seier (normalitas)",
        "Ryan-Joiner test (normality)": "Uji Ryan-Joiner (normalitas)",
        "Mardia skewness test (multivariate normality)": "Uji skewness Mardia (normalitas multivariat)",
        "Mardia kurtosis test (multivariate normality)": "Uji kurtosis Mardia (normalitas multivariat)",
        "Henze-Zirkler test (multivariate normality)": "Uji Henze-Zirkler (normalitas multivariat)",
        "Royston test (multivariate normality)": "Uji Royston (normalitas multivariat)",
        "Tolerance (multicollinearity)": "Tolerance (multikolinearitas)",
        "Condition indices (multicollinearity)": "Indeks kondisi (multikolinearitas)",
        "Farrar-Glauber test (multicollinearity)": "Uji Farrar-Glauber (multikolinearitas)",
        "Klein's rule (multicollinearity)": "Aturan Klein (multikolinearitas)",
        "Generalized VIF (multicollinearity)": "Generalized VIF (multikolinearitas)",
    }
)

LABELS["id"].update(
    {
        "lowest tolerance": "tolerance terendah",
        "condition number": "condition number",
        "highest auxiliary R-squared": "R-kuadrat bantu tertinggi",
        "highest adjusted GVIF": "GVIF tersesuaikan tertinggi",
    }
)

_BELL = "nilai-nilainya berbentuk lonceng"
STARTING_ASSUMPTION["id"].update(
    {
        "kolmogorov_smirnov": _BELL,
        "cramer_von_mises": _BELL,
        "pearson_chi_square": _BELL,
        "skewness_test": "nilai-nilainya tidak condong ke satu sisi (skewness 0)",
        "kurtosis_test": "ekornya setebal ekor kurva lonceng (kurtosis 3)",
        "bonett_seier": "ekornya setebal ekor kurva lonceng",
        "mardia_skewness": "variabel-variabel ini berbentuk lonceng secara bersama",
        "mardia_kurtosis": "variabel-variabel ini berbentuk lonceng secara bersama",
        "henze_zirkler": "variabel-variabel ini berbentuk lonceng secara bersama",
        "royston": "variabel-variabel ini berbentuk lonceng secara bersama",
        "farrar_glauber": "prediktor-prediktor tidak saling terkait",
    }
)

RULE_OF_THUMB["id"].update(
    {
        "tolerance": "tolerance di bawah 0,2 perlu diperhatikan dan di bawah 0,1 serius",
        "condition_index": (
            "indeks kondisi di atas 10 berarti ada keterkaitan lemah, dan di atas 30 serius bila merugikan dua "
            "koefisien atau lebih"
        ),
        "klein": "tumpang tindih mengganggu bila R-kuadrat sebuah prediktor terhadap prediktor lain melebihi R-kuadrat model",
        "gvif": "GVIF tersesuaikan yang dikuadratkan di atas 5 perlu diperhatikan dan di atas 10 serius",
    }
)

_REPORT_TEXT["id"][0:0] = [
    (
        r"^Multivariate normality checks \((\d+) rows, (\d+) variables\)$",
        r"Pemeriksaan normalitas multivariat (\1 baris, \2 variabel)",
    ),
    (r"^Mardia's tests \((\d+) rows, (\d+) variables\)$", r"Uji Mardia (\1 baris, \2 variabel)"),
    (
        r"^Collinearity checks \((\d+) rows, (\d+) predictors\)$",
        r"Pemeriksaan kolinearitas (\1 baris, \2 prediktor)",
    ),
    (
        r"^Overall: none of the (\d+) tests finds a clear departure from a joint bell shape\.$",
        r"Secara keseluruhan: tidak satu pun dari \1 uji menemukan penyimpangan yang jelas dari bentuk lonceng bersama.",
    ),
    (
        r"^Overall: all (\d+) tests agree that the variables are not jointly bell-shaped\.$",
        r"Secara keseluruhan: ke-\1 uji sepakat bahwa variabel-variabel ini tidak berbentuk lonceng secara bersama.",
    ),
    (
        r"^Overall: (\d+) of (\d+) tests find a departure from a joint bell shape\..*$",
        r"Secara keseluruhan: \1 dari \2 uji menemukan penyimpangan dari bentuk lonceng bersama. Henze-Zirkler adalah "
        r"uji serba guna terbaik; kurtosis Mardia paling penting untuk SEM.",
    ),
    (
        r"^Overall: (\d+) of the size checks find serious overlap between predictors\..*$",
        r"Secara keseluruhan: \1 pemeriksaan ukuran menemukan tumpang tindih serius antar prediktor. Mulailah dari "
        r"prediktor yang disebutkan.",
    ),
    (
        r"^Overall: the predictors are linked, but not strongly enough to blur their effects\..*$",
        "Secara keseluruhan: prediktor-prediktor saling terkait, tetapi tidak cukup kuat untuk mengaburkan efeknya. "
        "Tidak perlu perubahan.",
    ),
    (
        r"^Overall: no check finds worrying overlap between predictors\.$",
        "Secara keseluruhan: tidak ada pemeriksaan yang menemukan tumpang tindih yang mengkhawatirkan antar prediktor.",
    ),
    (
        r"^Overall indicators: determinant of the correlation matrix (\S+) \(1 = unlinked, 0 = exact repeat\); "
        r"red indicator (\S+) \(0 = unlinked\); sum of 1/eigenvalue (\S+) \((\d+) when unlinked\)(.*)\.$",
        lambda m: (
            f"Indikator keseluruhan: determinan matriks korelasi {m.group(1)} (1 = tidak terkait, 0 = pengulangan "
            f"persis); indikator red {m.group(2)} (0 = tidak terkait); jumlah 1/eigenvalue {m.group(3)} "
            f"({m.group(4)} bila tidak terkait)"
            + m.group(5)
            .replace("; Theil's measure", "; ukuran Theil")
            .replace("(0 = no overlap)", "(0 = tanpa tumpang tindih)")
            + "."
        ),
    ),
]
