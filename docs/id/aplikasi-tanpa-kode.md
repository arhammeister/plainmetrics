# Aplikasi tanpa kode di Google Colab

*Baru di 0.5.0.* Analisis data tanpa mengetik kode: cukup tekan tombol dan pilih dari menu.

## 1. Buka aplikasi

Klik tombol **Open in Colab** untuk modul Anda di
[daftar notebook](../how-to/no-code-app.md#one-notebook-per-module), lalu tekan ▶ pada sel pertama:

```python
%pip install -q "plainmetrics[gui]"
import plainmetrics as pm
pm.gui(modules=["management"], language="id")
```

## 2. Pilih bahasa dan modul

Pilih **Bahasa Indonesia**, **English** atau **Both / Keduanya**. Centang modul yang diperlukan.
Modul **Inti** selalu aktif: memuat dan memeriksa data, deskripsi, membandingkan kelompok, korelasi,
regresi, pemilih metode, laporan Word dan pembacaan log mesin.

## 3. Muat data

Tekan **Pakai data latihan**, atau **Upload / Unggah** untuk file CSV/Excel Anda sendiri (satu baris
per responden, nama kolom di baris pertama). Periksa tabel "Data Anda".

## 4. Pilih metode, isi kotak, tekan Jalankan

Menu menampilkan metode dari modul Anda, yang paling sering dipakai di atas. Mulailah dengan
**Inti: Analisis data saya (metode dipilihkan)**. Kotak hanya menawarkan kolom yang cocok.

## 5. Baca hasilnya

Hasil dijelaskan dengan bahasa sederhana: apa yang diuji, kesimpulan, artinya dan langkah berikutnya,
beserta grafik. Di bawahnya ada kodenya. Tekan **Buat laporan Word** lalu tautan unduhnya.

## Log mesin

Unggah log (CSV, TXT, LOG, JSON, Excel, tabel PDF atau ekspor chat WhatsApp), pilih **Log mesin atau
ekspor** bila perlu, periksa **Yang saya baca**, tekan **Sudah benar, pakai**, lalu **Jalankan**.
Lihat [log mesin](log-mesin.md).

## Masukan

Tombol **Kirim masukan / Send feedback** dan **Apa yang Anda sukai?** membuka Google Form; tidak perlu
akun GitHub.

## Coba sendiri

Dengan data latihan, pilih **Inti: Bandingkan kelompok**, isi `card_spending` sebagai hasil dan
`owns_home` sebagai kelompok, lalu tekan **Jalankan**.
