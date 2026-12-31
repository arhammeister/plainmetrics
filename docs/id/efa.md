# Analisis faktor eksploratori (EFA) dengan plainmetrics

Analisis faktor eksploratori (EFA) mencari beberapa **faktor** tersembunyi
yang menjelaskan mengapa sebagian item kuesioner bergerak bersama. Contohnya,
responden yang setuju dengan "saya mudah marah" biasanya juga setuju dengan
"saya mudah kesal": keduanya bisa dijelaskan oleh satu faktor, misalnya
neurotisisme. `pm.efa()` menjalankan EFA dan menjelaskan setiap angka dengan
bahasa sederhana. Hasilnya sama dengan paket R `psych` versi 2.4.1 (`fa()`,
`KMO()`, `cortest.bartlett()`, `fa.parallel()`, `VSS()$map`,
`factor.scores()`).

Rujukan lengkap: [reference](../reference/efa.md) (bahasa Inggris), resep:
[how-to](../how-to/efa.md), latar belakang dan sumber ambang batas:
[explanation](../explanation/efa.md).

## Memulai

```python
import plainmetrics as pm

pm.set_options(language="id")  # semua penjelasan dalam Bahasa Indonesia

bfi = pm.datasets.load("bfi")  # 25 item kepribadian, 2.800 responden
items = [c for c in bfi.columns if c[0] in "ACENO" and c[1:].isdigit()]

fit = pm.efa(bfi, columns=items)
print(fit)
```

Tanpa `n_factors`, jumlah faktor dipilih dengan **analisis paralel**: faktor
dipertahankan bila eigenvalue-nya (seberapa banyak variasi item yang
dijelaskan) lebih besar daripada faktor dari data acak berukuran sama.
Keluaran juga menampilkan saran aturan Kaiser (eigenvalue di atas 1) dan uji
MAP Velicer, sehingga Anda bisa melihat apakah aturan-aturan itu sepakat.

## Cara membaca hasilnya

- **KMO** (Kaiser-Meyer-Olkin): seberapa banyak item berbagi informasi.
  Menurut Kaiser (1974): .90 ke atas luar biasa, .80-an sangat baik, .70-an
  cukup baik, .60-an sedang, .50-an buruk, di bawah .50 tidak dapat diterima.
  **MSA** adalah KMO untuk satu item; item dengan MSA di bawah .50 sebaiknya
  dibuang.
- **Uji Bartlett**: apakah item-item berkorelasi. Harus signifikan, tetapi
  pada sampel besar hampir selalu signifikan.
- **Loading**: seberapa kuat sebuah faktor memengaruhi item (seperti korelasi,
  -1 sampai 1). Tabel menyembunyikan loading di bawah 0.3. Loading negatif
  biasanya menandakan item dengan kalimat terbalik.
- **h2 (komunalitas)**: bagian variasi item yang dijelaskan faktor;
  **u2 = 1 - h2** adalah bagian unik item; **com (kompleksitas)** kira-kira
  berapa faktor yang dimuati item (idealnya 1).
- **Korelasi antarfaktor**: pada rotasi oblik (bawaan: oblimin) faktor boleh
  berkorelasi. Bila korelasinya .32 atau lebih, rotasi oblik memang tepat
  (Tabachnick & Fidell, 2019).
- **Kecocokan**: RMSR (selisih khas antara korelasi amatan dan hasil model)
  sebaiknya .08 atau kurang; RMSEA .06 atau kurang dan TLI .95 atau lebih
  (Hu & Bentler, 1999). Pada EFA, angka ini hanya panduan.
- **Cronbach's alpha** per faktor: .70 atau lebih (Nunnally, 1978); .60 masih
  diterima untuk penelitian eksploratori (Hair et al., 2019).

Nama faktor mengikuti psych: `MR` untuk minres, `ML` untuk maximum
likelihood, `PA` untuk principal axis. Angkanya adalah urutan sebelum rotasi,
jadi `MR2` bisa muncul paling depan, persis seperti di R.

## Resep

### Menentukan jumlah faktor sendiri

```python
fit = pm.efa(bfi, n_factors=5, columns=items)

for k in (4, 5, 6):  # bandingkan solusi di sekitarnya
    print(pm.efa(bfi, n_factors=k, columns=items).summary())
```

### Memilih metode ekstraksi dan rotasi

```python
pm.efa(bfi, 5, columns=items, method="ml", rotation="varimax")  # maximum likelihood, ortogonal
pm.efa(bfi, 5, columns=items, method="pa", rotation="promax")   # principal axis, oblik
```

`method`: `"minres"` (bawaan), `"uls"`, `"ml"`, `"pa"`. `rotation`: oblik
`"oblimin"`, `"promax"`, `"geomin"`; ortogonal `"varimax"`, `"quartimax"`,
`"geominT"`; atau `"none"`.

### Memeriksa kelayakan data dulu

```python
print(pm.kmo(bfi[items]))
pm.kmo(bfi[items]).details["msa_table"]  # MSA setiap item
print(pm.bartlett_sphericity(bfi[items]))
```

### Analisis paralel, uji MAP dan scree plot

```python
pa = pm.parallel_analysis(bfi[items], n_iter=100, seed=1)
print(pa)
pa.plot()  # scree plot dengan garis data acak
print(pm.map_test(bfi[items]))
```

### Tabel loading, reliabilitas dan skor faktor

```python
fit.loadings_table()  # diurutkan per faktor, loading < 0.3 disembunyikan
fit.items_of("MR2")  # item milik faktor MR2
fit.reliability  # Cronbach's alpha per faktor
fit.scores  # skor faktor tiap responden (metode regresi)
pm.efa(bfi, 5, columns=items, scores="bartlett").scores
```

### Memakai matriks korelasi dari buku atau artikel

Berikan jumlah responden dengan `n_obs`:

```python
harman = pm.datasets.load("harman74")  # 24 tes, 145 siswa
fit = pm.efa(harman, n_factors=4, n_obs=145)
```

### Data kosong dan korelasi Spearman

```python
pm.efa(bfi, 5, columns=items, missing="listwise")  # hanya responden yang menjawab semua item
pm.efa(bfi, 5, columns=items, correlation="spearman")  # korelasi peringkat
```

### Laporan skripsi dan saran langkah berikutnya

```python
print(fit.write_up(language="id"))  # paragraf metode dan hasil
print(pm.advise(fit))  # pilihan A, B, C untuk masalah yang ditemukan
print(fit.explain(level="student"))  # penjelasan paling rinci
```

## Yang belum tersedia

Korelasi polikorik belum tersedia. Untuk item Likert gunakan
`correlation="spearman"`, atau hitung matriks polikorik di R
(`psych::polychoric`) lalu berikan matriksnya dengan `n_obs`.
