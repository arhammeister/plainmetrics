# PLS-SEM dengan plainmetrics

PLS-SEM (partial least squares structural equation modelling) adalah metode
yang paling sering dipakai dalam skripsi manajemen dan pemasaran untuk
menguji model dengan konstruk yang diukur lewat kuesioner, misalnya kepuasan,
kepercayaan atau loyalitas. `pm.pls_sem()` menjalankan seluruh langkah Hair
dkk. (2022) dalam satu perintah dan menjelaskan setiap angka dalam bahasa
yang mudah dipahami, lengkap dengan langkah berikutnya.

Halaman lain (bahasa Inggris): [resep](../how-to/pls_sem.md),
[referensi lengkap](../reference/pls_sem.md),
[penjelasan dan sumber ambang batas](../explanation/pls_sem.md).

## Istilah penting

- **Konstruk** (variabel laten): konsep yang tidak dapat diamati langsung,
  diukur dengan beberapa item kuesioner.
- **Model pengukuran** (outer model): item mana mengukur konstruk mana.
- **Model struktural** (inner model): konstruk mana memengaruhi konstruk mana.
- **Reflektif** (`=~`, mode A): item-item adalah cerminan konstruk dan dapat
  saling menggantikan; bila kepuasan naik, semua item kepuasan ikut naik.
- **Formatif** (`<~`, mode B): item-item adalah bagian berbeda yang
  bersama-sama membentuk konstruk, misalnya harga, layanan dan lokasi
  membentuk citra toko.
- **Item tunggal**: satu pertanyaan mengukur satu konstruk.

## Memulai

```python
import plainmetrics as pm

pm.set_options(language="id")  # semua penjelasan dalam Bahasa Indonesia

df = pm.datasets.load("corp_rep")  # data reputasi perusahaan dari buku Hair dkk. (2022)

fit = pm.pls_sem(
    df,
    """
    COMP =~ comp_1 + comp_2 + comp_3     # kompetensi (reflektif)
    LIKE =~ like_1 + like_2 + like_3     # likeability/kesukaan (reflektif)
    CUSA =~ cusa                         # kepuasan (item tunggal)
    CUSL =~ cusl_1 + cusl_2 + cusl_3     # loyalitas (reflektif)

    CUSA ~ COMP + LIKE
    CUSL ~ COMP + LIKE + CUSA
    """,
    seed=1,  # bootstrap 5.000 sampel ulang (bawaan), hasilnya sama setiap dijalankan
)
print(fit)  # pembacaan lengkap: model pengukuran, model struktural, lalu setiap pemeriksaan
```

Penulisan model mengikuti gaya lavaan: `=~` untuk reflektif, `<~` untuk
formatif, `~` untuk jalur (hasil di kiri, prediktor di kanan). Satu konstruk
per baris, atau pisahkan dengan `;`. Tanda `#` memulai komentar. Data yang
kosong diganti dengan rata-rata itemnya (sama seperti SmartPLS dan seminr).

## Membaca hasil

`print(fit)` membahas langkah-langkah berikut secara berurutan:

1. **Data dan model**: jumlah responden, konstruk, jalur, konvergensi
   algoritma, dan jawaban kosong yang diganti.
2. **Pengukuran reflektif**: *loading* (korelasi item dengan konstruknya;
   sebaiknya 0,708 atau lebih), *indicator reliability* (loading kuadrat),
   Cronbach's alpha, rho_A dan rho_C (*composite reliability*; sebaiknya
   0,70-0,95), serta AVE (*average variance extracted*, rata-rata loading
   kuadrat; sebaiknya 0,50 atau lebih).
3. **Validitas diskriminan**: HTMT (sebaiknya di bawah 0,85, atau 0,90 untuk
   konsep yang sangat mirip; dinilai dari batas atas interval bootstrap),
   kriteria Fornell-Larcker dan *cross-loading*.
4. **Pengukuran formatif** (bila ada): bobot (*weight*) beserta
   signifikansinya, loading, dan VIF antar-item (sebaiknya di bawah 3).
5. **Model struktural**: koefisien jalur dengan t, p dan interval
   kepercayaan bootstrap, R-squared, f-squared dan VIF antar-prediktor.
6. **Efek tidak langsung** (mediasi) beserta jenis mediasinya.
7. **Pemeriksaan**: setiap pemeriksaan menyebut temuannya, artinya, dan apa
   yang perlu dilakukan, dengan ambang batas dan sumbernya.

Semua angka tersedia sebagai tabel (DataFrame):

```python
fit.outer  # loading, bobot, reliabilitas indikator, VIF per item
fit.reliability  # alpha, rho_A, rho_C, AVE per konstruk
fit.htmt  # matriks HTMT
fit.htmt_ci  # HTMT dengan interval bootstrap dan batas atas satu sisi 95% (upper_95)
fit.fornell_larcker  # akar AVE di diagonal, korelasi di bawahnya
fit.paths  # koefisien, se, t, p, interval, signifikan, f2
fit.r2  # R-squared, adjusted R-squared, AIC, BIC
fit.indirect_effects  # efek tidak langsung spesifik dan jenis mediasinya
```

## Resep

### Diagram jalur

```python
fig = pm.path_diagram(fit, language="id")  # atau fit.plot("diagram")
fig.savefig("model.png", dpi=300)  # untuk Word atau poster
fig.savefig("model.svg")  # tetap tajam di ukuran apa pun, untuk jurnal
```

Konstruk digambar sebagai oval dan indikator sebagai kotak. Panah reflektif mengarah dari konstruk ke
item; panah formatif mengarah dari item ke konstruk. Angka di panah adalah loading (atau bobot formatif)
dan koefisien jalur, dengan tanda bintang signifikansi (`*` p < 0,05, `**` p < 0,01, `***` p < 0,001;
untuk PLS-SEM bintang muncul setelah bootstrap). Konstruk endogen menampilkan R² di dalam ovalnya.

### Konstruk formatif

```python
model = """
QUAL <~ qual_1 + qual_2 + qual_3 + qual_4 + qual_5 + qual_6 + qual_7 + qual_8
PERF <~ perf_1 + perf_2 + perf_3 + perf_4 + perf_5
CSOR <~ csor_1 + csor_2 + csor_3 + csor_4 + csor_5
ATTR <~ attr_1 + attr_2 + attr_3
COMP =~ comp_1 + comp_2 + comp_3
LIKE =~ like_1 + like_2 + like_3
CUSA =~ cusa
CUSL =~ cusl_1 + cusl_2 + cusl_3
COMP ~ QUAL + PERF + CSOR + ATTR
LIKE ~ QUAL + PERF + CSOR + ATTR
CUSA ~ COMP + LIKE
CUSL ~ COMP + LIKE + CUSA
"""
fit = pm.pls_sem(df, model, seed=1)
print(fit.summary())
```

Untuk item formatif berlaku aturan Hair dkk. (2022, bab 5): item dengan bobot
tidak signifikan tetap dipertahankan bila loading-nya 0,50 atau lebih.

### Mengatur bootstrap

```python
fit = pm.pls_sem(df, model, bootstrap=5000, seed=2027)  # untuk skripsi
fit = pm.pls_sem(df, model, bootstrap=1000, seed=1)  # lebih cepat saat mencoba-coba model
fit = pm.pls_sem(df, model, bootstrap=0)  # tanpa uji signifikansi
```

Signifikansi dibaca dari interval persentil (tidak boleh memuat nol). Nilai
t adalah koefisien dibagi standard error bootstrap, dan nilai p dihitung dari
t dengan kurva normal (dasar aturan 1,96).

### Mediasi

```python
print(fit.indirect_effects[["effect", "estimate", "ci_low", "ci_high", "mediation"]])
```

Jenis mediasi mengikuti Zhao, Lynch dan Chen (2010): *complementary* dan
*competitive* (mediasi parsial), *indirect-only* (mediasi penuh),
*direct-only* (tidak ada mediasi), atau tidak ada efek.

### Daya prediksi (PLSpredict)

```python
pred = fit.plspredict(folds=10, repeats=10, seed=1)
print(pred.metrics)  # Q2_predict, RMSE dan MAE PLS dibandingkan regresi linear (LM)
print(pred.power)  # tinggi, sedang, rendah, atau tidak ada daya prediksi
```

Q2_predict harus di atas 0. Lalu, bila RMSE PLS lebih kecil daripada LM pada
semua item, daya prediksinya tinggi; pada sebagian besar item, sedang; pada
sebagian kecil, rendah (Shmueli dkk., 2019).

### Moderasi (interaction term)

Tulis interaksi dua konstruk sebagai `A:B` (atau `A*B`) di antara prediktor.
Kedua konstruk juga harus ada di model secara sendiri-sendiri, biasanya
sebagai prediktor untuk hasil yang sama:

```python
fit = pm.pls_sem(
    df,
    """
    COMP =~ comp_1 + comp_2 + comp_3
    LIKE =~ like_1 + like_2 + like_3
    CUSA =~ cusa
    SC =~ switch_1 + switch_2 + switch_3 + switch_4   # biaya beralih (switching cost), moderator
    CUSL =~ cusl_1 + cusl_2 + cusl_3
    CUSA ~ COMP + LIKE
    CUSL ~ COMP + LIKE + CUSA + SC + CUSA:SC
    """,
    seed=1,
)
print(fit.simple_slopes)  # pengaruh CUSA pada SC = -1, 0, +1 SD
fit.plot("slopes")
```

Ini pendekatan dua tahap (Hair dkk., 2022, bab 7): skor CUSA dan SC dari model
pertama dikalikan, lalu hasil kalinya menjadi item tunggal `CUSA*SC`. Efek
interaksi biasanya kecil, sehingga f-squared 0,005, 0,01 dan 0,025 sudah
dianggap kecil, sedang dan besar.

### Konstruk tingkat tinggi (higher-order)

```python
mobi = pm.datasets.load("mobi")
fit = pm.pls_sem(
    mobi,
    """
    Image =~ IMAG1 + IMAG2 + IMAG3 + IMAG4 + IMAG5
    Expectation =~ CUEX1 + CUEX2 + CUEX3
    Quality =~ PERQ1 + PERQ2 + PERQ3 + PERQ4 + PERQ5 + PERQ6 + PERQ7
    Value =~ PERV1 + PERV2
    Perception =~ Quality + Value          # konstruk tingkat tinggi
    Satisfaction =~ CUSA1 + CUSA2 + CUSA3
    Loyalty =~ CUSL1 + CUSL2 + CUSL3
    Perception ~ Image + Expectation
    Satisfaction ~ Perception
    Loyalty ~ Satisfaction
    """,
    seed=1,
)
print(fit.first_stage)  # tahap pertama: pengukuran konstruk tingkat rendah
```

Ini pendekatan dua tahap terpisah (*disjoint two-stage*; Sarstedt dkk.,
2019): skor Quality dan Value dari tahap pertama menjadi item Perception pada
tahap kedua.

### Analisis redundansi untuk konstruk formatif

```python
red = pm.pls_sem(
    df,
    "QUAL <~ qual_1 + qual_2 + qual_3 + qual_4 + qual_5 + qual_6 + qual_7 + qual_8; "
    "QUAL_G =~ qual_global; QUAL_G ~ QUAL",
    bootstrap=0,
)
print(red.paths["estimate"])  # 0,708 atau lebih mendukung validitas konvergen
```

### Grafik

```python
fit.plot("paths")  # koefisien jalur dengan intervalnya
fit.plot("loadings")  # loading dengan garis 0,708 dan 0,40
fit.plot("weights")  # bobot item formatif
fit.plot("htmt")  # peta panas HTMT
```

### Saat ada masalah: minta saran

```python
print(pm.advise(fit))
```

Penasihat menimbang semua pemeriksaan dan menjelaskan pilihan Anda. Contoh:
item dengan loading lemah, dipertahankan demi validitas isi atau dibuang
supaya AVE naik; dua konstruk yang tidak cukup berbeda (HTMT tinggi); item
formatif yang tumpang tindih; atau R-squared yang lemah.

### Menulis hasil untuk skripsi

```python
print(fit.write_up(language="id"))  # paragraf metode dan hasil yang bisa Anda sesuaikan
```

## Catatan

- Angka-angka plainmetrics sama dengan R seminr 2.6.0 (selisih sekitar
  1e-12) pada data buku Hair dkk. (2022) dan data ECSI Tenenhaus dkk. (2005).
- Hasil bootstrap sedikit berbeda dari program lain karena bilangan acaknya
  berbeda; gunakan `seed` agar hasil Anda sendiri selalu sama.
- Ukuran sampel: "aturan 10 kali" sudah dianggap terlalu lemah. plainmetrics
  memakai metode *inverse square root* (Kock & Hadaya, 2018): dengan n
  responden, jalur sebesar 2,486 / akar(n) atau lebih dapat terdeteksi.

## Kecocokan model, Q-squared blindfolding dan interval BCa (versi 0.5.0)

```python
print(fit.fit_indices())    # SRMR dan d_ULS; di bawah 0,08 baik
print(fit.blindfolding())   # Q-squared Stone-Geisser, jarak penghilangan 7
print(fit.bca())            # interval BCa untuk jalur, efek total dan efek tidak langsung
```

Angkanya sama dengan R cSEM (SRMR), semPLS (Q-squared) dan boot (BCa).
