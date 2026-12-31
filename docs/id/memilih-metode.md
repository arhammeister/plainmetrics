# Memilih metode dari pertanyaan penelitian

Banyak mahasiswa tahu pertanyaan penelitiannya sebelum tahu nama metodenya.
`pm.which_method()` mengubah pertanyaan menjadi metode: opsi (A, B, C, ...),
opsi yang disarankan, alasannya, pemeriksaan yang perlu dijalankan, dan kode
yang siap dipakai.

```python
import plainmetrics as pm

pm.set_options(language="id")
```

## Menjawab pertanyaan satu per satu (Colab atau Jupyter)

```python
pm.which_method(ask=True)
```

Ketik nomor jawaban lalu tekan Enter. Tekan Enter pada pertanyaan nama kolom
untuk melewatinya.

## Menjelaskan pertanyaan dalam satu panggilan

```python
# Apakah harga memengaruhi loyalitas melalui kepercayaan? (survei, diukur sekali)
print(pm.which_method("angka", x="harga", y="loyalitas", mediator="kepercayaan"))

# Apakah nilai ujian tiga kelas berbeda?
print(pm.which_method("angka", groups=3))

# Apakah program pelatihan menaikkan penjualan? Cabang diamati sebelum dan sesudah, dengan kelompok kontrol.
print(pm.which_method("angka", design="before_after", y="penjualan"))
```

Jenis variabel hasil boleh ditulis dalam bahasa Indonesia: `"angka"`,
`"peringkat"`, `"ya_tidak"`, `"kategori"`, `"cacah"`, `"proporsi"`,
`"waktu_kejadian"`.

## Empat hal yang menentukan metode

1. **Seperti apa variabel hasil (Y)?** Angka, satu rating berurutan,
   ya/tidak, kategori tanpa urutan, cacah, proporsi 0 sampai 1, atau waktu
   sampai kejadian. Rata-rata beberapa butir kuesioner termasuk angka.
2. **Bagaimana data dikumpulkan?** Diukur sekali, unit yang sama pada
   beberapa periode (panel), satu deret sepanjang waktu, atau tempat yang
   bertetangga.
3. **Apa pertanyaannya?** Pengaruh X terhadap Y, melalui mediator atau
   bergantung pada moderator, perbedaan antarkelompok, efek suatu perlakuan
   atau kebijakan, peramalan, efisiensi, reliabilitas, atau ukuran sampel.
4. **Apakah variabelnya konstruk kuesioner?** Konstruk harus terbukti
   reliabel dan valid lebih dulu dengan `pm.reliability()`.

## Metode yang masih direncanakan

PLS-SEM (`pm.pls_sem`), CB-SEM dan CFA (`pm.sem`, `pm.cfa`), serta model
multilevel (`pm.multilevel`) sudah tersedia, dan `pm.which_method()` memberi
kodenya. Regresi diskontinuitas dengan bandwidth otomatis, kontrol sintetis,
DiD bertahap Callaway-Sant'Anna, serta model SARAR dan Durbin spasial
direncanakan untuk versi 0.5.0 atau sesudahnya. `pm.which_method()`
menyebutkannya sebagai rencana dan tidak menampilkan kode untuk metode yang
belum ada.

Rincian setiap parameter ada di [referensi](../reference/which-method.md)
(bahasa Inggris).
