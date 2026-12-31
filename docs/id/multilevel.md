# Model multilevel (model campuran / mixed model)

Panduan ini menjelaskan cara memakai `pm.multilevel()` untuk data yang
berkelompok: siswa di dalam sekolah, pengukuran berulang pada orang yang sama,
karyawan di dalam perusahaan, desa di dalam kabupaten. Semua contoh memakai
dataset yang sudah ada di plainmetrics, jadi bisa langsung dijalankan.
Rincian setiap argumen ada di [referensi](../reference/multilevel.md) dan
alasan di balik setiap angka ada di [penjelasan](../explanation/multilevel.md)
(keduanya berbahasa Inggris).

## Mengapa perlu model multilevel?

Baris-baris dari kelompok yang sama cenderung mirip. Siswa satu sekolah punya
guru, fasilitas, dan lingkungan yang sama. Regresi biasa (OLS) menganggap
setiap baris sebagai informasi yang berdiri sendiri, sehingga untuk data
berkelompok standard error-nya terlalu kecil dan p-value tampak lebih kuat
daripada seharusnya.

Model multilevel memasukkan kelompok ke dalam model:

- **Efek tetap (fixed effects)** adalah hubungan rata-rata, sama seperti
  koefisien regresi biasa.
- **Efek acak (random effects)** menunjukkan seberapa besar kelompok berbeda
  di sekitar rata-rata itu. **Random intercept** memberi tiap kelompok titik
  awalnya sendiri; **random slope** memberi tiap kelompok kemiringan
  (pengaruh prediktor) sendiri.

## Langkah 1: periksa ICC

ICC (intraclass correlation, korelasi intrakelas) adalah bagian variasi yang
ada antar-kelompok, dihitung dari model kosong (tanpa prediktor).

```python
import plainmetrics as pm

hsb = pm.datasets.load("hsb")  # 7.185 siswa di 160 sekolah (High School and Beyond)
ic = pm.icc(hsb, outcome="mathach", groups="school")
print(ic.explain(language="id"))
ic.icc            # 0.180: 18% variasi nilai matematika ada antar-sekolah
ic.design_effect  # 8.92
```

Design effect = 1 + (rata-rata ukuran kelompok - 1) x ICC (Kish, 1965). Jika
di bawah 2, pengelompokan tidak banyak berpengaruh (Muthén & Satorra, 1995)
dan regresi biasa dengan standard error cluster-robust mungkin sudah cukup.
Di sini 8.92, jadi model multilevel memang diperlukan. Angka ini sama dengan
buku Raudenbush & Bryk (2002): varians antar-sekolah 8.61, varians di dalam
sekolah 39.15.

## Langkah 2: model random intercept

```python
pm.set_options(language="id")  # semua hasil dalam Bahasa Indonesia
fit = pm.multilevel("mathach ~ ses + catholic", hsb, groups="school")
print(fit)
```

`groups` adalah nama kolom yang menunjukkan kelompok tiap baris. Hasil
`print(fit)` berisi: data, efek tetap dengan df Satterthwaite (seperti
lmerTest di R), efek acak dengan interval kepercayaan, ICC, R-kuadrat
marginal dan kondisional (Nakagawa & Schielzeth, 2013), varians yang
dijelaskan per level, BLUP tiap kelompok, lalu semua pemeriksaan dengan
kesimpulan, artinya, dan langkah berikutnya.

Cara membaca angka-angka utamanya:

- **R-kuadrat marginal**: bagian variasi yang dijelaskan efek tetap saja.
- **R-kuadrat kondisional**: bagian variasi yang dijelaskan efek tetap dan
  efek acak bersama-sama.
- **df Satterthwaite**: derajat bebas yang memperhitungkan jumlah kelompok.
  Efek prediktor tingkat sekolah diestimasi dari 160 sekolah, bukan 7.185
  siswa, sehingga df-nya sekitar 150, bukan 7.000.

## Langkah 3: random slope

Random slope dipakai bila pengaruh sebuah prediktor bisa berbeda antar-kelompok.
Contoh klasik dari paket lme4 di R: waktu reaksi 18 orang selama 10 hari kurang
tidur.

```python
sleep = pm.datasets.load("sleepstudy")
fit = pm.multilevel("Reaction ~ Days", sleep, groups="Subject", re_formula="~ Days")
print(fit.summary(language="id"))
```

`re_formula="~ Days"` sama dengan `(Days | Subject)` di lme4: tiap orang punya
titik awal dan kemiringan sendiri, dan keduanya boleh berkorelasi. Hasilnya
sama dengan R: efek tetap 251.405 dan 10.467, df Satterthwaite 17.0.

Untuk random slope yang tidak berkorelasi dengan intercept (`(Days || Subject)`
di lme4):

```python
fit = pm.multilevel("Reaction ~ Days", sleep, groups="Subject",
                    re_formula="1", vc_formula={"Days": "0 + Days"})
```

## Perlukah random slope? Bandingkan model

```python
kecil = pm.multilevel("Reaction ~ Days", sleep, groups="Subject")
besar = pm.multilevel("Reaction ~ Days", sleep, groups="Subject", re_formula="~ Days")
banding = pm.compare_multilevel(kecil, besar)
print(banding.explain(language="id"))
banding.table  # AIC, BIC, log-likelihood, chi-kuadrat, df, p_value, p_boundary
```

Uji likelihood-ratio untuk menambah varians memakai koreksi batas
(`p_boundary`, campuran chi-kuadrat 50:50), karena varians tidak mungkin di
bawah 0 (Self & Liang, 1987; Stram & Lee, 1994). Model yang hanya berbeda di
bagian acak dibandingkan dengan REML; model yang efek tetapnya berbeda
diestimasi ulang dengan ML terlebih dahulu.

Setiap model juga otomatis menguji random slope untuk prediktor yang
bervariasi di dalam kelompok (lihat `fit.slope_tests`).

## Pemusatan (centring) prediktor

SES siswa juga berbeda antar-sekolah (ada sekolah yang rata-rata siswanya
lebih mampu). Jika SES dimasukkan apa adanya, kemiringannya mencampur efek di
dalam sekolah dan efek antar-sekolah. Pisahkan keduanya (Enders & Tofighi,
2007):

```python
hsb2 = pm.group_center(hsb, "ses", groups="school")  # menambah ses_mean dan ses_within
fit = pm.multilevel("mathach ~ ses_within + ses_mean + catholic", hsb2,
                    groups="school", re_formula="~ ses_within")
```

Hasilnya: efek SES di dalam sekolah sekitar 2.19, sedangkan efek rata-rata SES
sekolah sekitar 5.25. Keduanya jauh berbeda, jadi pemisahan ini penting.

## Kelompok bertingkat (kelas di dalam sekolah)

```python
pastes = pm.datasets.load("pastes")  # tong (cask) di dalam batch
fit = pm.multilevel("strength ~ 1", pastes, groups="batch",
                    vc_formula={"cask": "0 + C(cask)"})
print(fit.formula)  # strength ~ 1 + (1 | batch) + (1 | batch:cask)
```

## Menguji prediktor kategorik secara utuh

Prediktor dengan tiga kategori atau lebih punya beberapa koefisien dummy.
`fit.anova()` mengujinya sekaligus dengan uji F dan derajat bebas
Satterthwaite, sama seperti `anova()` di lmerTest R.

```python
fit.anova()  # num_df, den_df, F, p_value untuk tiap prediktor
```

## Interval profile likelihood (seperti confint di lme4)

```python
fit.profile_ci()  # SD, korelasi, sigma, dan efek tetap, 95%
```

Interval yang tercetak bersama model adalah interval Wald pada skala log, yang
cepat dihitung. Interval profile likelihood mengikuti bentuk likelihood itu
sendiri dan sama dengan hasil `confint(fit, method = "profile")` di R. Karena
butuh beberapa detik, interval ini hanya dihitung bila diminta. Bila varians
sangat dekat dengan 0, batas bawahnya 0.

## Saran saat hasil pemeriksaan membingungkan

```python
print(pm.advise(fit).explain(language="id"))
```

Penasihat keputusan membahas dilema yang umum: menambah atau mempertahankan
random slope, estimasi singular (sederhanakan bagian acak), kelompok yang
sedikit (efek tetap untuk kelompok atau model Bayesian), ICC kecil (multilevel
atau OLS dengan standard error cluster-robust), asumsi residual, dan
pemusatan prediktor.

## Grafik

```python
fit.plot("caterpillar")          # efek tiap kelompok (BLUP) dengan intervalnya
fit.plot("residuals")            # residual terhadap nilai prediksi
fit.plot("spaghetti", x="Days")  # satu garis per kelompok, rata-rata berwarna hitam
fit.plot("qq")                   # Q-Q plot residual
```

## Menulis laporan

```python
print(fit.write_up(language="id"))
```

Hasilnya adalah paragraf metode dan hasil yang bisa Anda sunting untuk skripsi.
Selalu baca ulang dan sesuaikan dengan konteks penelitian Anda.

## Ambang batas yang dipakai

- Jumlah kelompok: di bawah 5 terlalu sedikit; 5 sampai 29 bisa dipakai dengan
  hati-hati; 30 atau lebih baik; untuk varians tingkat kelompok yang presisi,
  sekitar 50 atau lebih (Maas & Hox, 2005; McNeish & Stapleton, 2016).
- Design effect di bawah 2: pengelompokan tidak banyak berpengaruh (Muthén &
  Satorra, 1995).
- Estimasi singular: varians sekitar 0 atau korelasi sekitar +1/-1 (aturan
  `isSingular` di lme4).
- Normalitas residual dan efek acak: uji Shapiro-Wilk; efek tetap cukup kebal
  terhadap ketidaknormalan (Maas & Hox, 2004).
