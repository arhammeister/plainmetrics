# Analisis konjoin: apa yang sebenarnya dihargai konsumen

Kalau ditanya langsung "apakah harga penting?", hampir semua orang menjawab ya. Analisis konjoin mencari
jawabannya dengan cara lain: responden menilai, mengurutkan, atau memilih **profil** produk utuh. Setiap profil
tersusun dari beberapa **atribut** (harga, rasa, ukuran) dengan **level** tertentu (Rp15 ribu, Rp20 ribu,
Rp25 ribu). Dari jawaban itu, analisis menghitung **part-worth** (utilitas parsial) setiap level: seberapa besar
level tersebut menambah atau mengurangi daya tarik produk (Green & Srinivasan, 1978).

plainmetrics menyediakan dua jenis konjoin dan satu alat desain:

- `pm.conjoint()`: konjoin berbasis **rating** atau **peringkat** (profil penuh, cara tradisional).
- `pm.choice_conjoint()`: konjoin berbasis **pilihan** (CBC, *choice-based conjoint*) dengan conditional logit.
- `pm.conjoint_design()`: menyusun profil untuk kuesioner Anda.

Rincian setiap argumen ada di [halaman referensi](../reference/conjoint.md) (bahasa Inggris), dan alasan di
balik setiap angka di [halaman penjelasan](../explanation/conjoint.md).

## Memulai: konjoin berbasis rating

Data harus berbentuk panjang (*long form*): satu baris untuk setiap pasangan responden dan profil, satu kolom
untuk setiap atribut, dan satu kolom nilai.

```python
import plainmetrics as pm

teh = pm.datasets.load("tea_conjoint")  # 100 orang menilai 13 profil teh, skala 0-10
fit = pm.conjoint(
    teh,
    "rating",
    ["price", "variety", "kind", "aroma"],
    respondent="respondent",
    levels={"price": ["low", "medium", "high"]},  # urutan level (opsional)
)
print(fit.explain(language="id"))  # penjelasan lengkap dalam Bahasa Indonesia
```

Agar semua keluaran otomatis berbahasa Indonesia, jalankan sekali `pm.set_options(language="id")`.

Yang Anda dapatkan:

- **Part-worth** setiap level (`fit.partworths`). Dengan *effects coding* (bawaan), part-worth setiap atribut
  berjumlah nol: nilai positif berarti level itu lebih disukai daripada rata-rata level atribut tersebut.
- **Kepentingan atribut** (`fit.importance`): rentang part-worth suatu atribut (terbaik dikurangi terburuk)
  sebagai persentase dari jumlah semua rentang. Kolom `average` dihitung per orang lalu dirata-ratakan (seperti
  paket R conjoint, dan inilah yang biasa dilaporkan); kolom `aggregate` dihitung dari part-worth seluruh sampel.
  Untuk data teh, hasilnya variety 32,22%, kind 27,15%, price 24,76%, dan aroma 15,88%, sama persis dengan
  paket R conjoint.
- **Part-worth per orang** (`fit.individual_partworths`), siap dipakai untuk segmentasi.
- **Kecocokan model**: R2 model gabungan, rata-rata R2 model per orang, serta korelasi Pearson dan Kendall tau
  antara rata-rata nilai tiap profil dan utilitas prediksinya.
- **Profil ideal** (`fit.ideal_profile`) dan utilitas total profil apa pun (`fit.utility(...)`).
- **Pemeriksaan** dengan kesimpulan, artinya, dan langkah berikutnya.

## Resep

### Data berupa peringkat

Bila 1 berarti paling disukai, tulis `response_type="rank"`. Peringkat diubah menjadi skor
(skor = jumlah profil + 1 - peringkat), seperti fungsi `caRankToScore` di R.

```python
fit = pm.conjoint(data, "peringkat", ["harga", "merek"], respondent="id", response_type="rank")
```

### Dummy coding

```python
fit = pm.conjoint(teh, "rating", ["price", "variety", "kind", "aroma"], respondent="respondent", coding="dummy")
```

Level pertama setiap atribut menjadi pembanding (nilainya 0). Kepentingan dan prediksi tidak berubah.

### Memeriksa harga yang "terbalik"

Biasanya harga yang lebih mahal kurang disukai. Beri tahu plainmetrics arah yang Anda harapkan:

```python
fit = pm.conjoint(teh, "rating", ["price", "variety", "kind", "aroma"], respondent="respondent",
                  levels={"price": ["low", "medium", "high"]}, ordered={"price": "decreasing"})
```

Pada data teh, part-worth harga *medium* lebih rendah daripada *high*, jadi plainmetrics menandainya. Itu temuan
yang perlu dijelaskan, bukan disembunyikan.

### Profil holdout

Tandai penilaian yang tidak dipakai untuk estimasi dengan kolom True/False. Penilaian itu dipakai untuk menguji
prediksi model (validitas prediktif).

```python
teh["holdout"] = teh["profile"].isin([11, 12, 13])
fit = pm.conjoint(teh, "rating", ["price", "variety", "kind", "aroma"], respondent="respondent", holdout="holdout")
fit.holdout_stats
```

### Simulasi pasar

```python
produk = {
    "Premium daun": {"price": "high", "variety": "black", "kind": "leafy", "aroma": "yes"},
    "Hemat celup": {"price": "low", "variety": "black", "kind": "bags", "aroma": "no"},
}
sim = fit.simulate(produk)
print(sim.explain(language="id"))
```

Ada tiga aturan: *first choice* (setiap orang "membeli" produk dengan utilitas tertinggi), *share of preference*
(BTL: utilitas dibagi jumlah utilitas) dan *logit*. Pangsa ini menunjukkan daya tarik relatif, bukan ramalan
penjualan.

### Responden yang menjawab asal-asalan

```python
fit.poor_fit                   # responden dengan R2 disesuaikan 0 atau kurang, atau nilai sama untuk semua profil
fit2 = fit.without_poor_fit()  # analisis ulang tanpa mereka
fit.importance, fit2.importance
```

Laporkan keduanya sebagai uji sensitivitas. Jangan membuang responden hanya demi angka yang lebih bagus.

### Mencari segmen

Bila uji "Apakah selera orang berbeda-beda?" signifikan, satu set part-worth menyembunyikan kelompok yang nyata.
Kelompokkan part-worth per orang, misalnya dengan k-means:

```python
bagian = fit.individual_partworths.drop(columns="constant")
# pm.kmeans(bagian, k=3), lalu jelaskan dan beri nama setiap kelompok
```

### Konjoin berbasis pilihan (CBC)

Setiap baris adalah satu alternatif yang ditampilkan, dengan kolom 1/0 untuk alternatif yang dipilih dan kolom
nomor set pilihan.

```python
kereta = pm.datasets.load("train_choice")  # 235 orang, 2.929 pilihan antara dua perjalanan kereta
cbc = pm.choice_conjoint(
    kereta,
    "chosen",
    ["time", "change", "comfort"],
    choice_set="choice_set",
    respondent="respondent",     # galat baku dikelompokkan per responden
    price="price",               # harga berupa angka -> kesediaan membayar (WTP)
    linear=["time", "change"],   # dimasukkan sebagai angka
    levels={"comfort": ["low", "medium", "high"]},
)
print(cbc.explain(language="id"))
cbc.wtp  # kesediaan membayar beserta selang kepercayaan metode delta
```

**Kesediaan membayar** (WTP, *willingness to pay*) = -(perubahan utilitas) / (koefisien harga). Pada data kereta,
naik dari kenyamanan *low* ke *high* bernilai sekitar 6,70 euro. WTP hanya bermakna bila koefisien harga jelas
negatif; plainmetrics memeriksanya.

**Pseudo R2 McFadden** jauh lebih kecil daripada R2 regresi biasa. Nilai 0,2 sampai 0,4 sudah tergolong sangat
baik (McFadden, 1979).

### Rating atau pilihan?

- Konjoin **rating** memberi part-worth untuk setiap orang dan cocok untuk sedikit atribut (sekitar 6 atau
  kurang; Green & Srinivasan, 1990), tetapi setiap orang harus menilai cukup banyak profil: sedikitnya 1,5 kali jumlah nilai yang
  diestimasi (Orme, 2010).
- Konjoin **pilihan** lebih mirip keputusan membeli yang sebenarnya dan cocok untuk simulasi pangsa serta WTP,
  tetapi satu pilihan memberi informasi lebih sedikit, sehingga perlu lebih banyak responden (aturan Johnson &
  Orme, 1996: responden x tugas x alternatif / jumlah level terbanyak sebaiknya 500 atau lebih).

### Menyusun desain kuesioner

```python
desain = pm.conjoint_design(
    {"harga": ["15rb", "20rb", "25rb"], "ukuran": ["S", "M", "L"], "gula": ["kurang", "normal", "ekstra"],
     "es": ["sedikit", "normal", "banyak"]},
    n_profiles=9,
)
print(desain.explain(language="id"))
desain.profiles  # 9 profil yang ditampilkan kepada responden
```

Untuk empat atribut dengan tiga level, 9 profil sudah cukup untuk desain ortogonal dengan D-efficiency 100%
(setara *orthogonal array* L9). Namun ingat: 9 profil untuk 9 nilai belum menyisakan derajat bebas per orang.
Untuk konjoin rating, minta sedikitnya 14 profil. Tanpa `n_profiles`, Anda mendapat desain faktorial penuh.

### Grafik

```python
fit.plot("partworths")   # diagram batang part-worth per atribut
fit.plot("importance")   # kepentingan atribut
fit.plot("fit")          # sebaran R2 per orang
cbc.plot("wtp")          # kesediaan membayar
sim.plot()               # pangsa hasil simulasi
```

### Menimbang hasil pemeriksaan

```python
print(pm.advise(fit).explain(language="id"))
```

Penasihat memberi pilihan A/B/C dengan kelebihan, kekurangan, kode, dan kalimat laporan. Contohnya: memakai hasil
agregat atau mencari segmen, mempertahankan atau mengeluarkan responden yang kurang cocok, serta apa yang
dilakukan bila part-worth harga terbalik.

### Menulis laporan

```python
print(fit.write_up("id"))
print(cbc.write_up("id"))
```

## Catatan

- Semua angka telah dicocokkan dengan R: paket conjoint (data teh), `lm()`, dan `survival::clogit` (data
  kereta).
- Galat baku cluster-robust (per responden) selalu tersedia di `fit.coefficients["se_robust"]`; gunakan
  `robust=True` agar selang kepercayaan memakainya.
- CBC mendukung pilihan "tidak satu pun" (*none*): tandai baris itu dengan kolom True/False lalu isi
  `none="nama_kolom"`; `cbc.simulate(produk, include_none=True)` memasukkan orang yang tidak membeli apa pun.
- Belum tersedia: hierarchical Bayes dan latent class untuk CBC, serta penyusunan desain set pilihan untuk CBC.
