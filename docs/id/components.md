# PCA, regresi komponen utama (PCR) dan regresi PLS

Halaman ini adalah tutorial berbahasa Indonesia untuk tiga analisis: analisis komponen utama (PCA), regresi
komponen utama (PCR) dan regresi kuadrat terkecil parsial (regresi PLS). Setiap hasil dijelaskan dengan
bahasa sederhana, lengkap dengan pemeriksaan dan langkah berikutnya. Rincian semua argumen ada di
[referensi](../reference/components.md) (bahasa Inggris), dan dasar teorinya di
[penjelasan](../explanation/components.md).

Catatan: regresi PLS di sini berbeda dengan PLS-SEM. Regresi PLS memprediksi satu atau beberapa outcome dari
banyak prediktor; PLS-SEM memodelkan hubungan antarkonstruk laten (outer model dan inner model).

## Memulai

```python
import plainmetrics as pm

pm.set_options(language="id")  # semua penjelasan dalam Bahasa Indonesia

data = pm.datasets.load("usarrests")  # tingkat penangkapan di 50 negara bagian AS, 1973
fit = pm.pca(data)
print(fit)
```

`print(fit)` menampilkan:

1. **Apa itu PCA**: PCA mengubah banyak variabel yang saling berkaitan menjadi beberapa variabel baru yang
   disebut komponen. Komponen pertama membawa variasi bersama sebanyak mungkin, komponen kedua sebanyak
   mungkin dari sisanya, dan seterusnya.
2. **Data**: jumlah baris dan variabel, apakah variabel diskalakan, kolom teks yang tidak diikutkan.
3. **Berapa banyak komponen?**: tabel eigenvalue, % varians, % kumulatif dan % broken-stick, serta jumlah
   komponen menurut aturan Kaiser, aturan broken-stick dan target varians 70%/80%.
4. **Isi setiap komponen**: korelasi tiap variabel dengan komponen. Misalnya "PC1 terutama terdiri dari
   Assault (0.92), Rape (0.86), Murder (0.84)".
5. **Baris yang menonjol**: baris dengan Hotelling T2 tertinggi.
6. **Pemeriksaan**: setiap pemeriksaan menyebutkan apa yang ditemukan, artinya, dan langkah berikutnya.

## Resep PCA

### Menentukan jumlah komponen

```python
fit.explained  # eigenvalue, % varians, % kumulatif, % broken-stick, lolos Kaiser
pm.pca(data, n_components=2)  # pilihan Anda sendiri
pm.pca(data, n_components=0.8)  # komponen paling sedikit yang mencapai 80% varians
fit.plot("scree")  # scree plot dengan garis Kaiser dan garis broken-stick
print(pm.advise(fit))  # bila aturan-aturan tidak sepakat: pilihan A/B/C dan sarannya
```

Eigenvalue adalah varians yang dibawa sebuah komponen. Pada data yang diskalakan, setiap variabel membawa 1,
jadi aturan Kaiser (Kaiser, 1960) mempertahankan komponen dengan eigenvalue di atas 1. Aturan broken-stick
(Jackson, 1993) lebih ketat. Jolliffe (2002) menyarankan komponen terpilih membawa 70% sampai 90% varians.
Pilih komponen yang bisa Anda beri nama, lalu sebutkan aturan yang dipakai.

### Memberi nama komponen: loading, communality dan rotasi

```python
fit = pm.pca(data, n_components=2)
fit.correlations  # korelasi variabel dengan komponen ("component matrix" di SPSS)
fit.communalities  # bagian varians tiap variabel yang dibawa komponen terpilih
rot = pm.pca(data, n_components=2, rotation="varimax")  # atau "promax" bila komponen boleh berkorelasi
rot.rotated_loadings  # loading setelah rotasi (RC1, RC2), sama dengan psych::principal di R
rot.rotated_variance  # jumlah kuadrat loading, % varians dan % kumulatif
```

Communality di bawah 0,5 berarti variabel itu kurang tergambarkan oleh komponen terpilih (Hair dkk., 2019).
Rotasi varimax membuat setiap variabel bermuatan terutama pada satu komponen, sehingga komponen lebih mudah
dinamai; komponen tetap tidak berkorelasi. Promax membolehkan komponen berkorelasi dan menampilkan korelasi
antarkomponen (`rot.component_correlations`).

### Memakai skor komponen

```python
fit.scores  # skor setiap baris (PC1, PC2, ...), bisa dipakai di analisis lain
fit.transform(data_baru)  # skor untuk baris baru dengan rata-rata, skala dan loading yang sama
fit.bootstrap(n_boot=1000, seed=1)  # selang kepercayaan bootstrap untuk eigenvalue dan % varians
```

### Mencari baris yang tidak biasa

```python
fit.outliers()  # Hotelling T2 dan residual Q setiap baris, beserta tanda batas 99%
fit.plot("outliers")
```

T2 tinggi berarti baris itu ekstrem pada pola utama; Q tinggi berarti baris itu punya pola sendiri. Karena
sekitar 1 dari 100 baris melewati batas 99% secara kebetulan, pemeriksaan baru menyebutnya masalah bila
jumlahnya melebihi peluang kebetulan atau ada baris yang tetap ekstrem setelah jumlah baris diperhitungkan.

## Regresi PLS dan PCR

Bila prediktor sangat tumpang tindih (multikolinearitas), koefisien regresi biasa menjadi tidak stabil.
Bila jumlah prediktor melebihi jumlah baris, regresi biasa tidak bisa diestimasi sama sekali. PCR dan
regresi PLS menggantikan prediktor dengan beberapa komponen. Bedanya: komponen PCR dibentuk hanya dari
prediktor (tanpa melihat outcome), sedangkan komponen PLS dibentuk agar sekuat mungkin berhubungan dengan
outcome.

```python
mobil = pm.datasets.load("mtcars")
fit = pm.pls_regression("mpg ~ cyl + disp + hp + drat + wt + qsec", data=mobil, cv=10, seed=1)
print(fit)

fit2 = pm.pcr("mpg ~ cyl + disp + hp + drat + wt + qsec", data=mobil, cv="loo")
```

Jumlah komponen dipilih dengan **validasi silang** (cross-validation): data dibagi menjadi beberapa bagian,
setiap bagian diprediksi oleh model yang diestimasi dari bagian lain. Secara bawaan dipakai 10 bagian acak
dan **aturan one-sigma**: jumlah komponen paling sedikit yang kesalahan prediksinya masih dalam satu
standard error dari yang terendah (Hastie dkk., 2009). Berikan `seed=...` agar hasilnya sama setiap kali
dijalankan, atau pakai `cv="loo"` (leave-one-out) yang sama sekali tidak acak.

### Cara lain memberikan data

```python
pm.pls_regression("mpg ~ . - model", data=mobil)  # semua kolom angka lainnya
pm.pls_regression("mpg", data=mobil, X=["cyl", "disp", "hp"])  # nama kolom
pm.pls_regression(mobil["mpg"], X=mobil[["cyl", "disp", "hp"]])  # nilai langsung
```

### Beberapa outcome sekaligus (PLS2)

```python
minyak = pm.datasets.load("oliveoil")
fit = pm.pls_regression(
    "yellow + green + brown ~ Acidity + Peroxide + K232 + K270 + DK", data=minyak, cv="loo"
)
fit.q2()  # Q2 untuk setiap outcome
```

### Membaca hasil

```python
fit.validation  # RMSEP (fit, CV, adjCV), standard error, R2 dan Q2 untuk 0, 1, 2, ... komponen
fit.explained  # % varians X dan outcome yang dijelaskan tiap komponen
fit.coefficients()  # intersep dan koefisien dalam satuan asli (untuk prediksi)
fit.coefficients(scale="beta")  # koefisien terstandar, bisa dibandingkan antarprediktor
fit.vip  # VIP (variable importance in projection), hanya untuk PLS
fit.jackknife()  # perkiraan standard error, t, p-value dan selang 95% (jackknife)
```

- **RMSEP** adalah ukuran khas kesalahan prediksi, dalam satuan outcome; makin kecil makin baik.
- **Q2** adalah R2 dari prediksi validasi silang: 1 sempurna, 0 tidak lebih baik dari rata-rata. Eriksson
  dkk. (2006) menyebut Q2 di atas 0,5 baik.
- **Overfitting**: bila R2 fit jauh lebih tinggi dari Q2 (selisih lebih dari 0,2 sampai 0,3), sebagian
  kecocokan model hanyalah noise.
- **VIP** di atas 1 berarti prediktor lebih penting dari rata-rata. VIP rendah tidak membuktikan prediktor
  itu tidak berpengaruh.
- **Jackknife**: PCR dan PLS tidak memberi standard error yang eksak. Sebaran koefisien antarbagian validasi
  silang memberi perkiraannya (Martens & Martens, 2000). Anggap p-value ini sebagai panduan kasar.

### Memprediksi data baru

```python
benang = pm.datasets.load("yarn")
latih, uji = benang[benang["train"]], benang[~benang["train"]]
spektrum = [c for c in benang.columns if c.startswith("NIR")]
fit = pm.pls_regression(latih["density"], X=latih[spektrum], cv="loo", scale=False)
fit.predict(uji[spektrum])  # prediksi densitas 7 benang uji
```

Data `yarn` punya 268 prediktor tetapi hanya 21 baris latih: regresi biasa tidak mungkin, regresi PLS bisa.

### Pilihan lain

```python
pm.pls_regression(..., select="min")  # kesalahan CV terendah, bukan aturan one-sigma
pm.pls_regression(..., select="randomization", seed=1)  # uji randomisasi van der Voet (1994)
pm.pls_regression(..., n_components=3)  # jumlah komponen pilihan Anda
pm.pls_regression(..., cv=5, segments="consecutive")  # pembagian persis seperti paket pls di R
pm.pls_regression(..., algorithm="nipals")  # algoritma NIPALS; koefisiennya sama dengan "kernel"
pm.pls_regression(
    ..., algorithm="simpls"
)  # SIMPLS; sedikit berbeda dari kernel hanya bila outcome lebih dari satu
```

### Grafik

```python
fit.plot("cv")  # kesalahan CV per jumlah komponen
fit.plot("predicted")  # nilai observasi vs prediksi
fit.plot("vip")
fit.plot("coefficients")
fit.plot("scores")
fit.plot("outliers")
```

### Saran dan paragraf metode

```python
print(pm.advise(fit))  # misalnya: PCR, PLS atau ridge; minimum CV atau aturan one-sigma; buang VIP rendah?
print(fit.write_up("id"))  # paragraf metode dan hasil untuk skripsi
```

Contoh paragraf yang dihasilkan (data mtcars, leave-one-out):

> Regresi kuadrat terkecil parsial (regresi PLS) digunakan untuk memprediksi mpg dari 6 prediktor (n = 32)
> setelah setiap prediktor diskalakan ke varians satu. Jumlah komponen dipilih dengan aturan one-sigma
> melalui validasi silang leave-one-out: ...

Bacalah paragraf itu dan sesuaikan dengan penelitian Anda; jangan menambahkan klaim yang tidak ditunjukkan
oleh data.
