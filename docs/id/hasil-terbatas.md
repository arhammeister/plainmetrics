# Model untuk hasil kategori dan hasil terbatas

Regresi biasa (OLS) menganggap hasil bisa bernilai berapa saja. Banyak hasil
dalam penelitian tidak begitu: skala 1 sampai 5, pilihan moda transportasi,
jam kerja yang banyak bernilai 0, upah yang hanya terlihat bagi orang yang
bekerja, proporsi, data cacah dengan banyak nol, atau pengukuran berulang pada
orang yang sama. Halaman ini menunjukkan model yang cocok untuk tiap jenis
hasil dan cara membaca pemeriksaannya. Semua laporan bisa dibaca dalam Bahasa
Indonesia.

```python
import plainmetrics as pm

pm.set_options(language="id")   # semua laporan dalam Bahasa Indonesia
```

## Pilih model dari bentuk hasilnya

| Hasil Anda | Contoh | Fungsi |
|---|---|---|
| Kategori berurutan | Kepuasan 1 sampai 5 | `pm.ordered()` (logit atau probit berurutan) |
| Pilihan tanpa urutan | Bus, mobil atau kereta | `pm.multinomial()` |
| Ya/tidak dalam kelompok berpasangan | Kasus dan kontrolnya | `pm.conditional_logit()` |
| Angka yang menumpuk di batas | Jam kerja, banyak yang 0 | `pm.tobit()` |
| Angka yang hanya tercatat di dalam batas | Survei khusus penghasilan di atas 20.000 | `pm.truncated()` |
| Angka yang hanya terlihat untuk kelompok terpilih | Upah, hanya bagi yang bekerja | `pm.heckman()` |
| Proporsi di antara 0 dan 1 | Porsi anggaran untuk makanan | `pm.beta_regression()` |
| Proporsi yang bisa tepat 0 atau 1 | Tingkat kelulusan sekolah | `pm.fractional()` |
| Data cacah dengan banyak nol | Jumlah kunjungan ke dokter | `pm.zero_inflated()` atau `pm.hurdle()` |
| Pengukuran berulang pada orang yang sama | Merokok di lima gelombang survei | `pm.gee()`, `pm.re_logit()`, `pm.re_probit()`, `pm.fe_logit()` |

## Contoh

```python
m = pm.ordered("kepuasan ~ harga + mutu", data=df)
laporan = pm.explain(m)
print(laporan.summary(language="id"))   # ringkas
print(laporan)                          # lengkap, dengan pemeriksaannya
print(pm.advise(m))                     # pilihan jika ada pemeriksaan yang gagal
```

## Pemeriksaan untuk tiap model

| Model | Pemeriksaan | Yang diperiksa |
|---|---|---|
| Logit berurutan | `pm.brant(m)` | Apakah pengaruh tiap prediktor sama di setiap titik potong (asumsi garis sejajar)? |
| Logit multinomial | `pm.iia(m)` | Apakah membuang satu pilihan mengubah peluang antarpilihan lainnya (IIA)? |
| Tobit | `pm.tobit_normality(m)`, `pm.tobit_heteroskedasticity(m)`, `pm.tobit_reset(m)` | Apakah hasil tersembunyi berbentuk lonceng, sebarannya sama, dan tidak ada lengkungan yang terlewat? |
| Heckman | `pm.selection_test(m)`, `pm.heckman_identification(m)` | Apakah ada bias seleksi (rho tidak nol)? Apakah ada variabel yang hanya memengaruhi seleksi? |
| Regresi beta | `pm.precision_test(m)` | Apakah sebaran proporsi berubah menurut prediktor? |
| Pecahan (fractional) | `pm.fractional_reset(m)` | Apakah rata-rata butuh lengkungan atau interaksi? |
| Zero-inflated, hurdle | `pm.vuong(m, m_biasa)`, `pm.zero_overdispersion(m)` | Apakah model nol lebih baik daripada Poisson biasa? Apakah perlu binomial negatif? |
| GEE | `pm.qic(m)`, `pm.working_correlation(m)`, `pm.gee_clusters(m)` | Korelasi kerja mana yang paling cocok? Cukupkah jumlah klaster (40 atau lebih)? |
| Efek acak | `pm.random_effect_test(m)` | Apakah orang benar-benar berbeda satu sama lain? Berapa korelasi intrakelas? |

`pm.explain(m)` menjalankan pemeriksaan ini sendiri, dan `pm.advise(m)`
menimbangnya serta menawarkan pilihan A, B, C dengan untung, rugi, dan
sumbernya.

## Cara membaca hasil yang penting

- **Rasio odds** (logit): di atas 1 berarti peluang naik, di bawah 1 berarti
  turun.
- **Rasio risiko relatif** (multinomial): seberapa besar peluang satu pilihan
  dibanding pilihan dasar berubah.
- **Efek marginal rata-rata**: perubahan peluang atau rata-rata dalam poin
  persentase, dirata-ratakan atas semua baris. Untuk variabel 0/1, ini adalah
  perubahan dari 0 ke 1.
- **Tobit**: koefisien adalah pengaruh pada hasil tersembunyi. Pengaruh pada
  hasil yang terlihat lebih kecil, karena sebagian baris tetap di batas.
  Keduanya ditampilkan.
- **Heckman**: rho menunjukkan seberapa kuat alasan tak teramati untuk terpilih
  terkait dengan alasan tak teramati untuk hasil.
- **GEE dan efek acak**: GEE memberi pengaruh rata-rata populasi, efek acak
  memberi pengaruh untuk orang tertentu. Koefisien efek acak biasanya lebih
  besar, dan itu wajar.

## Ketepatan angka

Setiap angka diuji terhadap paket R: `MASS::polr`, `brant`, `nnet::multinom`,
`mlogit`, `survival::clogit`, `AER::tobit`, `micsr::cmtest`, `truncreg`,
`sampleSelection`, `betareg`, `sandwich`, `lmtest`, `pscl`, `geepack` dan
`lme4::glmer`.

## Yang belum tersedia

Logit campuran (mixed logit), logit bersarang (nested logit), model partial
proportional odds, dan grafik untuk model-model ini direncanakan untuk versi
berikutnya.

Lihat juga (dalam bahasa Inggris): [tutorial](../limited-outcomes.md),
[resep](../how-to/limited-outcomes.md),
[referensi](../reference/limited-outcomes.md),
[penjelasan](../explanation/limited-outcomes.md).
