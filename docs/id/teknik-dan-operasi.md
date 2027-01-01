# Teknik, mutu, logistik dan operasi

Panduan singkat untuk alat yang ditambahkan di 0.5.0. Setiap hasil bisa dibaca dalam Bahasa Indonesia
dengan `.explain(language="id")`, atau atur sekali untuk semuanya dengan `pm.language("id")`.

## Mulai cepat

```python
import numpy as np
import pandas as pd
import plainmetrics as pm

pm.language("id")
rng = np.random.default_rng(1)
berat = rng.normal(500, 2, (25, 5))  # 25 jam, 5 botol per jam

peta = pm.control_chart(berat)  # peta kendali X-bar dan R
print(peta)
kap = pm.capability(berat, lsl=494, usl=506)  # Cp, Cpk, PPM, tingkat sigma
print(kap)
pm.language("en")
```

## Resep

```python
pm.weibull([410, 520, 610, 700, 760, 830], [1, 1, 1, 1, 0, 0]).explain(language="id")  # umur pakai
pm.forecast([120, 132, 128, 140, 151, 149, 160]).explain(language="id")  # peramalan
pm.eoq(demand=120_000, order_cost=250_000, holding_cost=40).explain(language="id")  # EOQ
pm.queue(arrival_rate=2, service_rate=3, servers=2).explain(language="id")  # antrian
pm.ahp([[1, 3], [1 / 3, 1]], names=["harga", "mutu"]).explain(language="id")  # AHP
pm.linear_program({"meja": 7, "kursi": 5}, [([4, 3], "<=", 240), ([2, 1], "<=", 100)]).explain(language="id")
```

## Arti singkat

- **Peta kendali**: apakah proses stabil (hanya variasi biasa) atau ada penyebab khusus yang perlu dicari.
- **Kapabilitas (Cpk)**: apakah proses yang stabil muat di dalam batas spesifikasi; target umum 1,33 atau lebih.
- **Gage R&R**: seberapa besar kesalahan alat ukur dan orang yang mengukur; di atas 30% tidak dapat diterima.
- **Weibull beta**: di bawah 1 kegagalan dini, sekitar 1 acak, di atas 1 aus.
- **Tracking signal**: bila keluar dari +/-4, ramalan terus meleset ke satu arah.
- **AHP**: rasio konsistensi di bawah 0,10 berarti penilaian berpasangan cukup selaras.

Daftar lengkap fungsi ada di [referensi](../reference/engineering-operations.md) (bahasa Inggris).
