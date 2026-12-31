# Analisis klaster: k-means, klaster hierarki, dan PAM

Analisis klaster mengelompokkan kasus (responden, perusahaan, daerah) ke dalam kelompok yang anggotanya mirip
pada variabel yang Anda pilih. Berbeda dengan regresi, tidak ada variabel terikat: kelompok ditemukan dari data.
Contoh untuk skripsi pemasaran: mengelompokkan pelanggan berdasarkan frekuensi belanja, nilai belanja, dan
kepekaan terhadap harga, lalu menggambarkan setiap segmen.

plainmetrics menjalankan tiga metode, memeriksa hasilnya, dan menjelaskan semuanya dalam bahasa yang mudah
dipahami, dalam bahasa Inggris dan Bahasa Indonesia. Angka-angkanya dicek dengan R (`kmeans`, `hclust`,
paket `cluster` dan `factoextra`). Rincian setiap argumen ada di [referensi](../reference/cluster.md) (bahasa
Inggris), dan latar belakang setiap angka di [penjelasan](../explanation/cluster.md).

## Mulai dalam lima menit

```python
import plainmetrics as pm

pm.set_options(language="id")  # semua penjelasan dalam Bahasa Indonesia

df = pm.datasets.load("usarrests").set_index("State")  # 50 negara bagian AS, data penangkapan tahun 1973
fit = pm.kmeans(df, k=4, seed=2027)
print(fit)
```

`print(fit)` menampilkan:

1. **Apa yang dilakukan**: metode, jumlah baris dan variabel, apakah variabel distandardisasi.
2. **Seberapa besar setiap klaster**: ukuran, porsi, dan rata-rata lebar silhouette per klaster.
3. **Profil**: rata-rata setiap variabel per klaster, dengan kalimat seperti "Klaster 1 tinggi pada Murder
   (z = +1.4) serta rendah pada UrbanPop (z = -0.8)". "Tinggi" dan "rendah" berarti paling sedikit setengah
   simpangan baku di atas atau di bawah rata-rata keseluruhan.
4. **Seberapa jelas klaster terpisah**: rata-rata lebar silhouette, porsi jumlah kuadrat antarklaster, indeks
   Calinski-Harabasz dan Davies-Bouldin.
5. **Pemeriksaan**: standardisasi, kekuatan struktur, klaster yang terlalu kecil, kestabilan, outlier, variabel
   yang berkorelasi kuat, kolom kategori, baris yang hilang, dan pengingat cara memvalidasi klaster. Setiap
   pemeriksaan menyebutkan temuannya, artinya, dan langkah berikutnya.

Simpan label klaster ke data Anda:

```python
df["segmen"] = fit.labels  # 1..k untuk setiap baris; baris dengan nilai hilang bernilai <NA>
```

Secara bawaan semua kolom numerik dipakai dan diubah menjadi z-score (seperti `scale()` di R), sehingga variabel
dengan satuan besar tidak mendominasi. Pilihan lain: `standardize="range"` (skala 0-1 dengan rentang; Milligan &
Cooper, 1988) atau `standardize=False` (satuan asli, misalnya bila semua item memakai skala Likert 1-5 yang sama).
Pilih variabel dengan `columns=["Murder", "Assault"]`. Kolom teks tidak pernah diubah menjadi angka; kolom itu
ditinggalkan dan disebutkan dalam pemeriksaan.

## Resep

### Berapa jumlah klasternya?

```python
pilihan = pm.choose_k(df, range(2, 11), method="kmeans", seed=2027)
print(pilihan)
pilihan.recommended  # k yang didukung kriteria terbanyak
pilihan.plot("criteria")  # semua kurva berdampingan
```

Lima kriteria dibandingkan: siku (elbow) dari jumlah kuadrat dalam klaster, rata-rata lebar silhouette
tertinggi, statistik gap (Tibshirani dkk., 2001; seperti `cluster::clusGap` di R), indeks Calinski-Harabasz
tertinggi, dan indeks Davies-Bouldin terendah. Kriteria ini sering tidak sepakat, dan itu wajar. Pilih k yang
klasternya bisa Anda beri nama dan gunakan, lalu sebutkan kriteria mana yang mendukungnya.

Anda juga bisa membiarkan plainmetrics memilih k: `pm.kmeans(df, seed=2027)` (tanpa `k`).

### Klaster hierarki (metode Ward) dan dendrogram

```python
pohon = pm.hierarchical(df, k=4, method="ward.D2")
pohon.plot("dendrogram")
pohon.details["cophenetic_correlation"]  # makin dekat ke 1, makin baik pohon menjaga jarak asli
pohon.details["agglomerative_coefficient"]  # mendekati 1 = struktur kelompok yang jelas
```

Pilihan linkage lain: `"complete"`, `"average"`, `"single"`, `"mcquitty"`, `"median"`, `"centroid"`, `"ward.D"`
(nama yang sama dengan R).

### Variabel yang berkorelasi kuat

Bila dua variabel mengukur hal yang hampir sama, pertahankan satu, rata-ratakan keduanya, atau gunakan jarak
Mahalanobis yang menghilangkan bagian yang sama-sama mereka ukur:

```python
pm.pam(df, k=4, metric="mahalanobis")
```

### PAM (k-medoids) bila ada outlier

```python
med = pm.pam(df, k=4)
print(med.medoids)  # baris nyata yang mewakili setiap klaster
```

PAM memakai baris nyata (medoid) sebagai pusat dan jarak yang tidak dikuadratkan, sehingga beberapa baris ekstrem
jauh kurang berpengaruh dibanding pada k-means.

### Data campuran: angka dan kategori (jarak Gower)

```python
segmen = pm.pam(pelanggan, k=3, metric="gower")
```

Kolom numerik dihitung dari selisihnya dibagi rentang, kolom kategori bernilai 0 bila sama dan 1 bila berbeda,
dan kategori berurutan (`pd.Categorical(..., ordered=True)`) dihitung dari peringkatnya, sama seperti
`cluster::daisy(x, metric = "gower")` di R. Jangan mengubah kategori menjadi angka 1, 2, 3 lalu memakai k-means.

### Memvalidasi klaster: profil, bukan p-value

Jangan menjalankan ANOVA pada variabel yang dipakai membentuk klaster untuk "membuktikan" klaster berbeda.
Klaster memang dibentuk agar berbeda pada variabel itu, sehingga p-value akan sangat kecil bahkan untuk data
acak. Bandingkan klaster pada variabel **lain**:

```python
data = pm.datasets.load("iris")
fit = pm.kmeans(data, k=3, seed=1)  # klaster dari empat ukuran bunga
print(fit.compare(data, ["Species"]))  # uji chi-square dan Cramer's V
```

Untuk variabel numerik, `compare()` memberi ANOVA dengan eta squared, Welch's ANOVA, dan Kruskal-Wallis.

### Saran saat pemeriksaan tidak sepakat

```python
print(pm.advise(fit))
```

Penasihat keputusan menjelaskan pilihan yang Anda hadapi (k berapa, k-means atau PAM, distandardisasi atau tidak,
apa yang dilakukan bila pemisahan lemah) dengan pilihan A, B, C beserta sumbernya.

### Plot

```python
fit.plot("clusters")  # sebaran baris pada dua komponen utama pertama, diwarnai per klaster
fit.plot("silhouette")  # plot silhouette
fit.plot("profiles")  # rata-rata setiap klaster dalam satuan simpangan baku ("snake plot")
```

### Menulis laporan

```python
print(fit.write_up(language="id"))
```

Hasilnya satu paragraf metode dan hasil yang bisa Anda sesuaikan untuk skripsi.

## Cara membaca angka utama

| Angka | Arti | Patokan |
|---|---|---|
| Rata-rata lebar silhouette | Seberapa cocok baris dengan klasternya dibanding klaster terdekat lain (-1 sampai 1) | di atas 0.70 kuat; 0.51-0.70 wajar; 0.26-0.50 lemah; 0.25 atau kurang tidak ada struktur (Kaufman & Rousseeuw, 1990) |
| Porsi jumlah kuadrat antarklaster | Bagian variasi data yang berada di antara klaster, mirip R-squared | selalu naik bila k ditambah; bandingkan hanya pada k yang sama |
| Adjusted Rand index (ARI) | Kesamaan dua pengelompokan (1 = sama persis, sekitar 0 = kebetulan) | 0.90 sangat baik, 0.80 baik, 0.65 sedang, di bawah 0.65 buruk (Steinley, 2004) |
| Korelasi kofenetik | Seberapa baik dendrogram menjaga jarak asli | makin dekat ke 1 makin baik (Sokal & Rohlf, 1962) |

Data survei sering berada pada pita "lemah". Itu tidak melarang analisis klaster, tetapi gambarkan klaster
sebagai kecenderungan, bukan tipe yang tegas.
