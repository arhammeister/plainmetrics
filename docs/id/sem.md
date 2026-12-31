# CFA dan SEM: panduan berbahasa Indonesia

Banyak hal yang diteliti dalam skripsi tidak dapat diukur langsung: kepuasan kerja,
kepercayaan, loyalitas merek. Masing-masing adalah **variabel laten** (konstruk), yang diukur
dengan beberapa **indikator** (butir kuesioner). `pm.cfa()` dan `pm.sem()` mengestimasi model
seperti ini dan menjelaskan setiap hasil dengan bahasa sederhana, lengkap dengan langkah
berikutnya. Hasilnya sama dengan lavaan 0.6 di R (`cfa()` dan `sem()` dengan pengaturan
bawaan), jadi setiap angka dapat Anda periksa ulang di R.

- **CFA (analisis faktor konfirmatori)** menguji model pengukuran (outer model): apakah
  butir-butir setiap konstruk benar-benar bergerak bersama, dan apakah konstruk-konstruk
  berbeda satu sama lain.
- **SEM (structural equation modeling)** menambahkan panah antarkonstruk (model struktural
  atau inner model), misalnya "kepuasan memengaruhi loyalitas", dengan memperhitungkan kesalahan
  pengukuran.

Penjelasan lengkap dalam bahasa Inggris ada di halaman [penjelasan](../explanation/sem.md),
[resep](../how-to/sem.md) dan [referensi](../reference/sem.md).

## Memulai: CFA pertama Anda

Tulis satu baris per konstruk: nama konstruk, `=~` ("diukur oleh"), lalu butir-butirnya.

```python
import plainmetrics as pm

pm.set_options(language="id")  # semua penjelasan dalam Bahasa Indonesia

df = pm.datasets.load("holzinger_swineford_1939")
hs_model = """
    visual  =~ x1 + x2 + x3   # kemampuan visual, diukur tiga tes
    textual =~ x4 + x5 + x6
    speed   =~ x7 + x8 + x9
"""
fit = pm.cfa(hs_model, df)
print(fit)
```

Keluarannya dimulai dengan penjelasan metode, lalu bagian-bagian berikut:

1. **Data dan model**: berapa baris yang dipakai, jumlah parameter dan derajat bebas (df).
2. **Kecocokan model (model fit)**: chi-square, CFI, TLI, RMSEA dengan selang 90%, SRMR, dan
   pedomannya (Hu & Bentler, 1999). Untuk data ini: chi-square = 85,31 (df = 24, p < 0,001),
   CFI = 0,931, TLI = 0,896, RMSEA = 0,092 (0,071 s.d. 0,114), SRMR = 0,065, sama dengan lavaan.
3. **Model pengukuran (outer model)**: loading setiap butir (yang terstandar, std.all, adalah
   korelasi butir dengan konstruknya) dan R-squared butir.
4. **Reliabilitas dan validitas konvergen**: omega (reliabilitas komposit, minimal 0,70) dan
   AVE (average variance extracted, minimal 0,50).
5. **Validitas diskriminan: HTMT** (di bawah 0,85 berarti konstruk berbeda).
6. **Korelasi antarvariabel laten**, **indeks modifikasi terbesar** dan **korelasi residual**.
7. Daftar **pemeriksaan**: setiap pemeriksaan menyebut temuannya, artinya, dan langkah
   berikutnya.

## Membaca tabel-tabel utama

```python
fit.fit_measures[["chisq", "df", "pvalue", "cfi", "tli", "rmsea", "srmr"]]
fit.loadings()  # loading tak terstandar dan terstandar, SE, z, p, selang kepercayaan
fit.reliability  # omega, AVE, akar AVE, korelasi terbesar (kriteria Fornell-Larcker)
fit.htmt  # HTMT; fit.htmt2 memakai rata-rata geometrik
fit.r2  # R-squared setiap butir dan konstruk yang diprediksi
fit.residual_correlations  # korelasi teramati dikurangi korelasi model
fit.residuals("standardized")  # residual sebagai statistik z (|z| > 2,58 perlu dilihat), seperti lavaan
fit.modification_indices.head(10)
```

## Resep: SEM dengan efek tidak langsung (mediasi)

Gunakan `~` untuk panah antarkonstruk, label seperti `a*` untuk menamai jalur, dan `:=` untuk
mendefinisikan efek dari label.

```python
data = pm.datasets.load("political_democracy")
model = """
  ind60 =~ x1 + x2 + x3
  dem60 =~ y1 + y2 + y3 + y4
  dem65 =~ y5 + y6 + y7 + y8
  dem60 ~ a*ind60
  dem65 ~ c*ind60 + b*dem60
  y1 ~~ y5            # kovarians residual: butir yang sama diukur tahun 1960 dan 1965
  y2 ~~ y4 + y6
  y3 ~~ y7
  y4 ~~ y8
  y6 ~~ y8
  tidak_langsung := a*b
  total := c + a*b
"""
fit = pm.sem(model, data)
print(fit)
fit.defined  # efek tidak langsung dan total: estimasi, SE metode delta, p, selang kepercayaan
```

Analisis jalur dengan variabel teramati saja (misalnya rata-rata skor tiap skala) juga bisa,
tanpa `=~`:

```python
jalur = pm.sem("x4 ~ a*x1 + x2\n x5 ~ b*x4 + x1\n tak_langsung := a*b", df)
jalur.regressions()
jalur.defined
```

Efek tidak langsung a*b sering tidak berdistribusi normal, jadi uji yang dianjurkan adalah
**bootstrap persentil** (Preacher & Hayes, 2008):

```python
boot = fit.bootstrap(n_boot=2000, seed=1)
boot.loc[["tidak_langsung", "total"]]  # est, boot.se, ci.lower, ci.upper
bc = fit.bootstrap(n_boot=2000, seed=1, ci="bc")  # selang terkoreksi bias ("bca.simple" di lavaan)
```

Efek didukung bila selangnya tidak mencakup 0.

## Resep: data Likert yang tidak normal (MLR)

Uji Mardia di bagian pemeriksaan memberi tahu apakah data normal multivariat. Jika tidak,
gunakan maximum likelihood robust:

```python
fit = pm.cfa(hs_model, df, estimator="MLR")
fit.fit_measures[["chisq.scaled", "cfi.robust", "tli.robust", "rmsea.robust", "srmr"]]
```

Estimasinya sama dengan ML, tetapi standard error-nya robust (Huber-White) dan chi-square-nya
diskalakan (Yuan-Bentler), sama seperti `estimator = "MLR"` di lavaan. Pemeriksaan kemudian
membaca chi-square terskala dan CFI, TLI, RMSEA versi robust.

Bila pembimbing atau jurnal meminta chi-square terskala **Satorra-Bentler**, gunakan
`estimator="MLM"` (sama seperti `estimator = "MLM"` di lavaan, hanya untuk data lengkap):

```python
fit = pm.cfa(hs_model, df, estimator="MLM")
fit.fit_measures[["chisq.scaled", "chisq.scaling.factor", "cfi.robust", "rmsea.robust"]]
```

Pengguna AMOS sering melaporkan nilai p **bootstrap Bollen-Stine** untuk chi-square (sama seperti
`test = "bollen.stine"` di lavaan); pemeriksaan chi-square kemudian menyebutkannya:

```python
fit.bollen_stine(n_boot=2000, seed=1)  # chisq, df, pvalue, boot.larger, n_ok, n_boot
```

## Resep: meminta saran saat ada masalah

```python
saran = pm.advise(fit)
print(saran)  # pilihan A/B/C: kapan cocok, untung-ruginya, kode, kalimat laporan
saran.decision("sem").recommended
```

Saran mencakup dilema yang nyata: kecocokan model yang kurang (mempertahankan model, menambah
parameter yang dapat dibenarkan teori, atau meninjau ulang model), butir yang lemah
(mempertahankan demi cakupan isi atau membuangnya), estimasi mustahil (kasus Heywood), data
tidak normal (ML, MLR atau bootstrap), konstruk yang terlalu mirip, dan model yang tidak dapat
diestimasi.

**Penting:** indeks modifikasi menunjukkan di mana model meleset, bukan apa yang benar. Jangan
menambah parameter hanya karena disarankan data (MacCallum dkk., 1992); tambahkan hanya yang
dapat Anda jelaskan dengan teori atau kalimat butir, satu per satu, dan laporkan setiap
perubahan.

## Resep: membandingkan dua model bersarang (nested)

Bila satu model adalah versi terbatas dari model lain (parameter ditetapkan 0, loading
disamakan, dua faktor digabung), uji apakah batasan itu memperburuk kecocokan, seperti
`anova(fit1, fit2)` di lavaan:

```python
oblique = pm.cfa(hs_model, df)
ortogonal = pm.cfa(hs_model, df, orthogonal=True)
hasil = oblique.compare(ortogonal)
print(hasil)  # kesimpulan, artinya, dan langkah berikutnya
hasil.details["table"]  # Df, AIC, BIC, Chisq, Chisq diff, RMSEA, Df diff, Pr(>Chisq)
```

Dengan `estimator="MLR"` atau `"MLM"` uji yang dipakai adalah selisih terskala Satorra-Bentler
(2001), seperti bawaan lavaan. Untuk model yang tidak bersarang, bandingkan AIC dan BIC (lebih kecil
lebih baik).

## Resep: model orde kedua (second-order)

```python
orde2 = pm.cfa(hs_model + "\n g =~ visual + textual + speed", df)
orde2.reliability  # omega dan AVE setiap faktor orde pertama
orde2.reliability_higher  # omega_L1 faktor g, seperti compRelSEM(fit, higher = "g") di semTools
```

Korelasi faktor orde pertama dengan `g` adalah loading orde kedua, sehingga pasangan itu tidak
dinilai dalam pemeriksaan validitas diskriminan.

## Resep: invariansi pengukuran antarkelompok

Sebelum membandingkan kelompok (misalnya laki-laki dan perempuan, atau dua sekolah) pada sebuah
konstruk, pastikan kuesioner mengukurnya dengan cara yang sama di setiap kelompok.
`pm.measurement_invariance()` memasang CFA yang sama di setiap kelompok dengan batasan kesamaan
yang makin ketat, seperti `cfa(..., group = , group.equal = )` di lavaan:

```python
inv = pm.measurement_invariance(hs_model, df, group="school")
print(
    inv.explain(language="id")
)  # kecocokan setiap tingkat, perbandingan, rata-rata laten, lalu setiap pemeriksaan
inv.fits  # konfigural, metrik, skalar, ketat: chisq, df, CFI, TLI, RMSEA, SRMR, AIC, BIC
inv.comparisons  # setiap tingkat dibanding tingkat sebelumnya: selisih chi-square, ΔCFI, ΔRMSEA, holds
inv.latent_means  # perbedaan rata-rata laten (pakai hanya bila invariansi skalar terpenuhi)
print(inv.write_up(language="id"))
```

Tingkatnya: konfigural (model sama), metrik (muatan sama), skalar (muatan dan intersep sama) dan
ketat (varians residual juga sama). Suatu tingkat dianggap tidak terpenuhi bila CFI turun lebih
dari 0,010 (Cheung & Rensvold, 2002) atau RMSEA naik lebih dari 0,015 (Chen, 2007); bila hanya uji
chi-square yang signifikan, plainmetrics menyebut kedua uji tidak sepakat. Bila satu tingkat
gagal, bebaskan butir yang berbeda (invariansi parsial), ditulis seperti `group.partial` di lavaan:

```python
inv = pm.measurement_invariance(hs_model, df, group="school", partial=["x3 ~ 1", "x7 ~ 1"])
print(pm.advise(inv).explain(language="id"))  # apa yang perlu dilakukan, lengkap dengan kode
```

`inv.partial_suggestions` menyebut, untuk setiap tingkat yang gagal, parameter yang bila
dibebaskan paling menurunkan chi-square (untuk data ini `x3 ~ 1` pada tingkat skalar). Bebaskan
hanya bila Anda dapat menjelaskan mengapa butir itu berbeda antarkelompok.

Baris yang memiliki nilai kosong dibuang (listwise). Prediktor teramati di kanan `~` dan parameter
turunan (`:=`) tidak dipakai di sini; uji model pengukurannya (baris `=~`).

## Resep lain

```python
pm.cfa(hs_model, df, std_lv=True)  # varians faktor = 1, semua loading bebas
pm.cfa(hs_model, df, orthogonal=True)  # faktor tidak berkorelasi
pm.cfa("visual =~ x1 + a*x2 + a*x3", df)  # loading sama (label sama)
pm.cfa(hs_model + "\n g =~ visual + textual + speed", df)  # faktor orde kedua
fit.plot("loadings")  # grafik loading terstandar (garis 0,50 dan 0,70)
fit.plot("residuals", language="id")  # peta panas korelasi residual
fit.factor_scores()  # skor faktor (metode regresi, seperti lavPredict)
fit.factor_scores(method="bartlett")  # skor Bartlett, seperti lavPredict(method = "Bartlett")
print(fit.write_up(language="id"))  # paragraf metode dan hasil untuk skripsi
```

## Resep: diagram jalur

```python
fig = pm.path_diagram(fit, language="id")  # atau fit.plot("diagram")
fig.savefig("model.png", dpi=300)  # untuk Word atau poster
fig.savefig("model.svg")  # tetap tajam di ukuran apa pun, untuk jurnal
```

Konstruk digambar sebagai oval dan indikator sebagai kotak. Panah reflektif mengarah dari konstruk ke
item; panah formatif mengarah dari item ke konstruk. Angka di panah adalah loading terstandar (std.all)
dan koefisien jalur, dengan tanda bintang signifikansi (`*` p < 0,05, `**` p < 0,01, `***` p < 0,001;
untuk PLS-SEM bintang muncul setelah bootstrap). Konstruk endogen menampilkan R² di dalam ovalnya.

## Pedoman yang dipakai

| Ukuran | Pedoman | Sumber |
|---|---|---|
| CFI, TLI | ≥ 0,95 baik; ≥ 0,90 aturan lama | Hu & Bentler (1999); Bentler & Bonett (1980) |
| RMSEA | ≤ 0,06 baik; ≤ 0,08 memadai; ≥ 0,10 buruk | Hu & Bentler (1999); Browne & Cudeck (1993) |
| SRMR | ≤ 0,08 | Hu & Bentler (1999) |
| Loading terstandar | ≥ 0,70 ideal; minimal 0,50 | Hair dkk. (2019) |
| Omega (reliabilitas komposit) | ≥ 0,70 | Hair dkk. (2019) |
| AVE | ≥ 0,50 | Fornell & Larcker (1981) |
| HTMT, korelasi antarfaktor | < 0,85 | Henseler dkk. (2015); Brown (2015) |
| Korelasi residual | di luar ±0,10 perlu dilihat | Kline (2016) |
| Ukuran sampel | sekitar 200; 10 kasus per parameter | Kline (2016) |

Angka-angka ini pedoman, bukan hukum (Marsh dkk., 2004): nilai model secara keseluruhan, jangan
dari satu indeks saja.

## Data kosong

Secara bawaan, baris yang memiliki nilai kosong pada salah satu variabel model dibuang (listwise
deletion, seperti bawaan lavaan); `fit.n_dropped` menyebut jumlahnya. Agar setiap jawaban yang
tersedia tetap terpakai, gunakan full-information maximum likelihood (FIML), sama seperti
`missing = "ml"` di lavaan:

```python
fit = pm.cfa(hs_model, df, missing="ml")  # "fiml" juga bisa
fit.means  # rata-rata butir yang diimplikasikan model
print(fit)  # menyebut berapa persen jawaban yang kosong
```

FIML adalah cara yang dianjurkan bila data kosong terjadi secara acak (missing at random);
listwise deletion membuang data dan dapat membuat hasil bias. FIML belum dapat digabung dengan
`estimator="MLR"` atau dengan prediktor teramati yang hanya muncul di kanan `~`.
