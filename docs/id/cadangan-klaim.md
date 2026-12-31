# Cara menghitung cadangan klaim

Perusahaan asuransi tidak membayar semua klaim pada tahun kejadiannya. Ada klaim yang baru
dilaporkan belakangan, dan banyak yang dibayar sedikit demi sedikit selama beberapa tahun.
**Cadangan** adalah uang yang disisihkan untuk klaim yang masih harus dibayar. Resep di bawah
memakai `plainmetrics.reserving`; setiap tugas cukup satu perintah.

Istilah yang akan muncul:

- **tahun kejadian** (origin year): tahun terjadinya klaim.
- **periode perkembangan** (development period): berapa periode setelah tahun kejadian jumlah
  klaim itu dicatat.
- **IBNR**: klaim yang sudah terjadi tetapi belum dilaporkan atau belum dibayar penuh, yaitu uang
  tambahan yang masih dibutuhkan di atas yang sudah diketahui.
- **faktor perkembangan** (development factor): seberapa besar klaim satu tahun kejadian tumbuh dari
  satu periode ke periode berikutnya.
- **klaim akhir** (ultimate): jumlah final setelah semua klaim selesai (klaim terkini + IBNR).

## Membuat segitiga dari data Anda

Data pembayaran sering berupa daftar panjang: satu baris per tahun kejadian dan periode
perkembangan. Jika angkanya adalah pembayaran per periode saja (inkremental), tulis
`cumulative=False`; plainmetrics akan menjumlahkannya.

```python
import pandas as pd
from plainmetrics.reserving import as_triangle

pembayaran = pd.DataFrame({
    "tahun_kejadian": [2020] * 5 + [2021] * 4 + [2022] * 3 + [2023] * 2 + [2024],
    "perkembangan": [1, 2, 3, 4, 5, 1, 2, 3, 4, 1, 2, 3, 1, 2, 1],
    "klaim": [820, 610, 240, 90, 30,
              900, 700, 260, 130,
              950, 760, 220,
              1010, 870,
              1100],
})
segitiga = as_triangle(pembayaran, cumulative=False)
print(segitiga)
```

```text
dev          1       2       3       4       5
origin
2020     820.0  1430.0  1670.0  1760.0  1790.0
2021     900.0  1600.0  1860.0  1990.0     NaN
2022     950.0  1710.0  1930.0     NaN     NaN
2023    1010.0  1880.0     NaN     NaN     NaN
2024    1100.0     NaN     NaN     NaN     NaN
```

Tabel lebar (satu baris per tahun kejadian, sel di bawah diagonal kosong) juga bisa langsung
dipakai, misalnya dari `pm.load("klaim.xlsx")`. Jika tabelnya bukan segitiga (ada sel kosong di
tengah baris, kurang dari 3 tahun kejadian, atau ada teks di sel), muncul pesan yang menjelaskan apa
yang harus diperbaiki. Jumlah kumulatif yang turun hanya memunculkan peringatan: hal itu bisa benar
(salvage, pemulihan), tetapi periksalah.

## Chain ladder dengan galat baku Mack

```python
from plainmetrics.reserving import chain_ladder

cl = chain_ladder(segitiga)
print(cl.summary(language="id"))
print(round(cl.values["ibnr"]), round(cl.values["mack_se"]))
```

```text
[=] Cadangan klaim chain ladder (Mack): Klaim diperkirakan tumbuh dari 8,690 hari ini menjadi 10,702 pada akhirnya, jadi cadangan IBNR (klaim yang sudah terjadi tetapi belum dilaporkan atau belum dibayar penuh) adalah 2,012, kurang lebih 137 (galat baku Mack), yaitu 6.8% dari IBNR.
2012 137
```

`print(cl.explain(language="id"))` menampilkan penjelasan lengkap, cadangan per tahun kejadian dan
faktor perkembangannya. Pakai `method="simple"` untuk rata-rata biasa dari rasio perkembangan, dan
`tail=1.02` jika klaim masih tumbuh 2% setelah kolom terakhir.

## Bornhuetter-Ferguson untuk tahun-tahun muda

Tahun termuda baru punya sedikit data, jadi perkiraan chain ladder-nya mudah melenceng. BF
memadukan klaim sejauh ini dengan klaim yang diharapkan dari premi (premi x rasio klaim harapan).

```python
from plainmetrics.reserving import bornhuetter_ferguson

premi = {2020: 2600, 2021: 2800, 2022: 3000, 2023: 3200, 2024: 3400}
bf = bornhuetter_ferguson(segitiga, premium=premi, loss_ratio=0.65)
print(round(bf.values["ibnr"]))
```

```text
1807
```

## Cape Cod: rasio klaim dari data Anda sendiri

```python
from plainmetrics.reserving import cape_cod

cc = cape_cod(segitiga, premium=premi)
print(round(cc.values["loss_ratio"], 3), round(cc.values["ibnr"]))
```

```text
0.711 1977
```

Isi `trend=0.03` jika biaya klaim naik 3% per tahun, dan `decay=0.75` (antara 0 dan 1) agar
tahun-tahun yang berdekatan lebih berpengaruh.

## Seluruh rentang kemungkinan: bootstrap

```python
from plainmetrics.reserving import bootstrap_reserve

boot = bootstrap_reserve(segitiga, n=5000, seed=1)
print(round(boot.values["mean_ibnr"]), round(boot.values["prediction_error"]))
print({k: round(v) for k, v in boot.values["quantiles"].items()})
```

```text
2012 138
{'75%': 2105, '90%': 2187, '95%': 2235, '99.5%': 2357}
```

**Galat prediksi** (prediction error) adalah seberapa jauh IBNR yang sebenarnya kemungkinan meleset
dari rata-ratanya, mirip simpangan baku. Di sini hasil bootstrap sejalan dengan chain ladder (2.012
dan 137), sebagaimana mestinya.

## Grafik

```python
import matplotlib
matplotlib.use("Agg")

cl.plot()                  # perkembangan per tahun kejadian + klaim akhir dengan batang galat
bf.plot()                  # BF di samping chain ladder
boot.plot()                # histogram total IBNR hasil simulasi
```

## Langkah berikutnya

- Bandingkan chain ladder dengan BF atau Cape Cod untuk tahun-tahun muda; selisih besar perlu
  dicari sebabnya.
- Periksa apakah ada perubahan cara klaim ditangani atau dicadangkan (misalnya bandingkan segitiga
  klaim dibayar dengan klaim terjadi). Perubahan seperti itu merusak semua metode di sini.
- Laporkan cadangan beserta ketidakpastiannya (galat baku Mack atau persentil bootstrap).
