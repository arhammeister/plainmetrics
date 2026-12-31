# Deret waktu, panel dinamis, sistem persamaan, filter dan efisiensi

Semua model di halaman ini dijelaskan dalam Bahasa Indonesia bila Anda memilih
`pm.set_options(language="id")` atau memanggil `report.summary(language="id")`.

```python
import numpy as np
import pandas as pd
import plainmetrics as pm

pm.set_options(language="id")
```

Model diestimasi dengan paketnya sendiri (statsmodels, linearmodels, arch),
lalu `pm.explain(model)` membacakannya: apa modelnya, arti setiap angka,
seberapa cocok, pemeriksaan yang sesuai, dan langkah berikutnya.

## Satu deret: ARIMA dan SARIMA

```python
from statsmodels.tsa.arima.model import ARIMA

model = ARIMA(np.log(penumpang), order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit()
print(pm.explain(model))
```

Pemeriksaannya: Ljung-Box (derajat bebas dikurangi jumlah suku ARMA),
normalitas, ARCH, dan **stabilitas** (akar model). Residual awal yang muncul
dari differencing tidak ikut diperiksa.

## Beberapa deret: VAR dan VECM

```python
from statsmodels.tsa.api import VAR

var = VAR(data).fit(2)
print(pm.explain(var))  # koefisien, kausalitas Granger, respons impuls, FEVD
```

- **Kausalitas Granger**: apakah masa lalu satu deret membantu memprediksi
  deret lain.
- **Respons impuls**: apa yang terjadi pada tiap deret setelah guncangan.
- **Kointegrasi**: dua deret yang masing-masing mengembara tetapi tetap
  berdekatan dalam jangka panjang. Gunakan VECM; `pm.coint_rank(vecm)` memeriksa
  jumlah hubungan jangka panjang (uji trace Johansen).

## Efek jangka panjang: ARDL dan uji bounds

```python
from statsmodels.tsa.ardl import ARDL

ardl = ARDL(data["y"], 2, data[["x"]], 2).fit()
print(pm.explain(ardl))  # efek jangka pendek, jangka panjang, kecepatan penyesuaian
pm.bounds_test(ardl)     # Pesaran-Shin-Smith
```

Uji bounds berlaku baik prediktornya stabil (I(0)) maupun mengembara (I(1)).
Bila F berada di antara batas bawah dan atas, hasilnya belum jelas: periksa
orde integrasi tiap variabel dengan `pm.stationarity()`.

## Volatilitas: GARCH

```python
from arch import arch_model

garch = arch_model(return_harian, vol="GARCH", p=1, q=1).fit(disp="off")
print(pm.explain(garch))
```

- **Persistensi** (alpha + beta) mendekati 1 berarti lonjakan risiko memudar
  perlahan. Dalam jarak 0,001 dari 1 dibaca sebagai GARCH terintegrasi.
- **Waktu paruh** = berapa periode sampai separuh guncangan hilang.
- Uji **McLeod-Li** dan **ARCH** pada galat terstandar: masih ada
  pengelompokan volatilitas? Uji **sign bias** Engle-Ng: apakah berita buruk
  menaikkan risiko lebih dari berita baik? Bila ya, coba GJR (`o=1`).

## Rezim: Markov switching

```python
import statsmodels.api as sm

markov = sm.tsa.MarkovRegression(suku_bunga, k_regimes=2, switching_variance=True).fit()
print(pm.explain(markov))  # rata-rata tiap rezim, lama bertahan, ukuran kejelasan rezim
```

Ukuran klasifikasi rezim (RCM) 0 berarti rezim sangat jelas, 100 berarti
model tidak bisa membedakannya; 50 atau lebih tergolong lemah.

## Sistem persamaan: SUR, 3SLS, LIML

```python
from linearmodels.system import SUR

sur = SUR.from_formula({"permintaan": "q ~ 1 + harga + pendapatan",
                        "penawaran": "q ~ 1 + harga + harga_petani"}, data).fit()
print(pm.explain(sur))
pm.equation_independence(sur)  # uji LM Breusch-Pagan
```

Bila galat antar persamaan tidak berhubungan, OLS per persamaan sama baiknya.
Model `IVLIML` dari linearmodels juga dibaca, dengan nilai kappa-nya.

## Panel dinamis: GMM Arellano-Bond

```python
ab = pm.arellano_bond(df, "ln_tenaga_kerja", {"ln_upah": [0, 1], "ln_modal": [0]},
                      entity="perusahaan", time="tahun", y_lags=2)
print(pm.explain(ab))
```

- Uji **AR(2)** harus tidak signifikan (AR(1) memang biasanya signifikan).
- Uji **Sargan/Hansen** memeriksa keabsahan instrumen. p-value di atas 0,99
  adalah peringatan: instrumen mungkin terlalu banyak.
- Jumlah instrumen sebaiknya di bawah jumlah unit (`gmm_lags=(2, 4)` untuk
  membatasinya).

Panel first-difference (`FirstDifferenceOLS`) dibaca juga, dengan uji
Wooldridge: `pm.fd_serial_correlation(model)`.

## Filter: tren, siklus dan musim

```python
pm.hp_filter(pdb, freq="quarterly")        # Hodrick-Prescott, lambda 1600
pm.hamilton_filter(pdb, freq="quarterly")  # filter regresi Hamilton (2018)
pm.bk_filter(pdb)                          # Baxter-King
pm.cf_filter(pdb)                          # Christiano-Fitzgerald
pm.butterworth(pdb)                        # Butterworth
pm.beveridge_nelson(pdb)                   # Beveridge-Nelson
pm.stl(penjualan, period=12)               # musim, tren, sisa
pm.classical_decompose(penjualan, period=12)
pm.moving_average(penjualan, window=12)
pm.exp_smoothing(penjualan, trend="add", seasonal="add", period=12)  # Holt-Winters
pm.ets(penjualan, error="add", trend="add")
pm.kalman(debit_sungai)                    # model level lokal (Kalman)
```

Setiap filter mengatakan apa yang dipertahankan, apa yang dibuang, kapan
dipakai, dan apa yang perlu diwaspadai. `.plot()` menggambar hasilnya.

## Efisiensi: DEA dan SFA

```python
pm.dea(input, output, rts="vrs")   # skor efisiensi, unit pembanding, target
f = pm.sfa(np.log(y), np.log(X))   # frontier stokastik (half-normal atau exponential)
print(pm.explain(f))
```

Untuk frontier produksi, galat OLS seharusnya condong ke kiri (skewness
negatif). Bila condong ke kanan, model tidak menemukan inefisiensi dan
hasilnya sama dengan OLS.

## Kurva nonlinear

```python
m = pm.nls(lambda conc, Vm, K: Vm * conc / (K + conc), df["conc"], df["laju"], {"Vm": 200, "K": 0.05})
print(pm.explain(m))  # parameter dengan interval, uji runs, normalitas
```

Fungsi harus berupa fungsi Python; plainmetrics tidak pernah mengeksekusi
rumus berbentuk teks, demi keamanan.

## Apa langkah selanjutnya?

```python
print(pm.advise(model).summary("id"))
```

Penasihat menimbang semua pemeriksaan dan menjelaskan pilihan A, B, C, kapan
tiap pilihan cocok, untung ruginya, saran untuk data Anda, dan sumbernya.
