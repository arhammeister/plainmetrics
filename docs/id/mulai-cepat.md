# Mulai cepat: dari file Anda ke hasil yang dijelaskan dalam 5 menit

Untuk mahasiswa yang belum pernah coding. Setiap langkah cukup satu baris.

**Cara tercepat:** buka
[notebook mulai cepat](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/mulai_cepat_id.ipynb)
di Google Colab lalu tekan ▶ pada setiap sel dari atas ke bawah. Tidak perlu memasang apa pun.

## 1. Mulai

```python
import plainmetrics as pm

pm.language("id")  # semua penjelasan dalam Bahasa Indonesia
pm.start()  # menampilkan empat langkah di bawah
```

## 2. Baca data Anda

File Anda perlu satu baris per responden dan nama kolom di baris pertama.
CSV dan Excel sama-sama bisa.

```python
data = pm.load("data_saya.xlsx")
data = pm.load("data_saya.xlsx", sheet="Gelombang 2")  # sheet lain
```

Di Google Colab, `pm.load()` tanpa isi membuka tombol unggah. Untuk latihan:
`data = pm.load("sample")`.

`pm.load` menampilkan setiap kolom, jenis nilainya dan jumlah sel kosong. Nama
kolom dirapikan (`Kepuasan Pelanggan` menjadi `kepuasan_pelanggan`), baris dan
kolom kosong dibuang, dan angka dengan koma desimal (`3,5`) dibaca sebagai angka.

## 3. Analisis

```python
hasil = pm.analyze(data, y="loyalitas", x=["harga", "kepercayaan", "jenis_kelamin"])
print(hasil)
```

- `y` berupa angka: regresi linear (OLS). `y` dengan dua nilai (ya/tidak, 0/1): regresi logistik.
- `x` berupa teks (misalnya jenis kelamin) dipakai sebagai kelompok.
- Baris dengan sel kosong tidak dipakai, dan jumlahnya disebutkan.

Hasilnya dimulai dengan metode yang dijalankan dan alasannya, lalu setiap
koefisien dalam bahasa sehari-hari, uji asumsi klasik dengan kesimpulan dan
langkah berikutnya.

## 4. Grafik dan Excel

```python
pm.plot(hasil.model)
hasil.save("hasil.xlsx")
```

## Pertanyaan lain, perintahnya sama

```python
pm.analyze(data, y="nilai", group="kelas")  # bandingkan kelompok
pm.analyze(data, y="loyalitas", x="harga", mediator="kepercayaan")  # mediasi
pm.analyze(data, y="loyalitas", x="harga", moderator="usia")  # moderasi
pm.which_method(ask=True)  # belum yakin metodenya? dijawab satu per satu
```

## Pesan yang mungkin muncul

| Pesan | Yang perlu dilakukan |
|---|---|
| Tidak ada kolom bernama 'loyalitass'. Maksud Anda 'loyalitas'? | Pakai nama yang disarankan. |
| 'jenis_kelamin' (y) berisi teks ... padahal di sini perlu angka | Buat kolom 0/1: `data = pm.make_dummies(data, "jenis_kelamin")`. |
| 3 dari 80 baris punya sel kosong | Tidak perlu apa-apa, atau isi sel kosong di file Anda. |
| File 'survei.csv' tidak ditemukan ... Maksud Anda 'survey.csv'? | Perbaiki ejaan, atau unggah file di panel folder Colab. |
