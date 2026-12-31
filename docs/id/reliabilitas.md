# Reliabilitas skala: alpha Cronbach, omega, rho_A, rho_C, AVE dan HTMT

Bayangkan lima pertanyaan kuesioner yang semuanya mengukur kepuasan kerja. Jika responden yang
sangat setuju dengan satu pertanyaan juga cenderung setuju dengan pertanyaan lain, item-item itu
"kompak", dan rata-ratanya bisa dipakai sebagai skor. Reliabilitas memberi angka untuk kekompakan
itu: 0 berarti skor hanya berisi gangguan (noise), 1 berarti tanpa gangguan.

## Cara memakai

```python
import plainmetrics as pm

pm.set_options(language="id")
df = pm.datasets.holzinger()  # data asli: 301 siswa, 9 tes untuk 3 kemampuan
skala = {
    "visual": ["x1", "x2", "x3"],
    "tekstual": ["x4", "x5", "x6"],
    "kecepatan": ["x7", "x8", "x9"],
}
laporan = pm.reliability(df, skala)
print(laporan)          # semua ukuran dijelaskan, dengan tabel ringkas di atas
laporan.table()         # alpha, alpha terstandar, omega, rho_A, rho_C dan AVE per skala
laporan.items()         # loading, korelasi item-total dan alpha jika item dihapus
laporan.htmt()          # HTMT antar-skala
print(pm.advise(laporan))  # apa yang sebaiknya dilakukan, dengan pilihan A, B, C
```

Item dengan kalimat negatif dibalik dulu dengan `reverse=["q3"], scale_range=(1, 5)`.

## Arti tiap angka

- **Alpha Cronbach**: paling lama dan paling ketat; menganggap setiap item mengukur konsep sama
  baiknya. Bila loading berbeda-beda, alpha cenderung terlalu rendah.
- **Omega McDonald**: reliabilitas skor jumlah atau rata-rata, dengan loading tiap item sendiri.
- **rho_C (reliabilitas komposit)**: yang dilaporkan SmartPLS dan banyak artikel manajemen dan
  pemasaran. Standar 0,70 sampai 0,95.
- **rho_A**: biasanya di antara alpha dan rho_C (Dijkstra & Henseler, 2015).
- **AVE**: rata-rata kuadrat loading; 0,50 atau lebih menunjukkan validitas konvergen.
- **HTMT**: di bawah 0,85 (0,90 untuk konsep yang berdekatan) berarti skala-skala berbeda
  (validitas diskriminan).

## Langkah berikutnya bila nilainya rendah

1. Periksa dulu item yang perlu dibalik kodenya (plainmetrics menyebutkan namanya).
2. Lihat "alpha jika item dihapus" dan loading di bawah 0,708.
3. Jika alpha rendah tetapi omega atau rho_C di atas 0,70, laporkan omega atau rho_C sebagai
   reliabilitas utama (McNeish, 2018; Hayes & Coutts, 2020).

Angka-angka ini sudah dicocokkan dengan R (psych, lavaan dan semTools) di dalam pengujian.
