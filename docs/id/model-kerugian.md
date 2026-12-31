# Model kerugian, cakupan polis dan risiko

Perusahaan asuransi ingin tahu tiga hal tentang klaimnya: **seberapa besar** satu klaim bisa terjadi,
**berapa yang dibayar polis**, dan **seberapa besar total** klaim dalam setahun. Resep di halaman ini
memakai `plainmetrics.loss_models` dan `plainmetrics.risk_theory`; setiap tugas cukup satu perintah.

Istilah yang akan Anda temui:

- **severitas**: besar satu kerugian. **Frekuensi**: banyaknya kerugian.
- **deductible**: bagian setiap kerugian yang ditanggung sendiri oleh tertanggung. **Batas (limit)**:
  kerugian terbesar yang ditanggung polis.
- **truncation**: kerugian di bawah deductible tidak pernah dilaporkan, jadi tidak ada di data.
- **censoring**: kerugian yang tercatat sebesar batas hanya diketahui "minimal sebesar batas".
- **VaR** (value at risk): batas yang tidak dilewati kerugian pada kebanyakan kejadian, misalnya 99
  dari 100 kali. **TVaR** (tail value at risk): rata-rata kejadian yang melewati batas itu.

Semua hasil bisa dibaca dalam bahasa Indonesia dengan `hasil.explain(language="id")` atau
`hasil.summary(language="id")`.

## Mencocokkan distribusi dengan data kerugian

```python
from plainmetrics.loss_models import fit_losses

klaim = [141, 16, 46, 40, 351, 259, 317, 1511, 107, 567]
fit = fit_losses(klaim)
print(fit.summary(language="id"))
```

```text
[=] Mencocokkan distribusi kerugian: Distribusi eksponensial paling cocok (scale = 335.5; AIC = 138.31). Tetapi lognormal, pareto, loglogistic, weibull, gamma hampir sama baiknya (selisih AIC kurang dari 2), jadi data belum bisa benar-benar memilih di antara semuanya.
```

Sepuluh kerugian terlalu sedikit untuk membedakan kurva-kurva itu, dan plainmetrics mengatakannya
dengan jujur. AIC yang lebih kecil lebih baik; `fit.plot()` menggambar data dan tiga kurva terbaik.

## Data dengan deductible dan batas polis

Misalkan setiap polis punya deductible 500 dan batas 5.000. Kerugian 500 atau kurang tidak pernah
dilaporkan, dan angka 5000 berarti "5000 atau lebih". Masukkan kerugian utuh (sebelum dikurangi
deductible):

```python
kerugian = [620, 750, 980, 1200, 1500, 1850, 2300, 2900, 3600, 4400, 5000, 5000]
fit2 = fit_losses(kerugian, ("gamma", "lognormal", "weibull"), truncation=500, censoring=5000)
print(fit2.summary(language="id"))
```

```text
[=] Mencocokkan distribusi kerugian: Distribusi Weibull paling cocok (shape = 0.8437, scale = 2,099; AIC = 179.65). Tetapi gamma, lognormal hampir sama baiknya (selisih AIC kurang dari 2), jadi data belum bisa benar-benar memilih di antara semuanya.
```

## Data berkelompok (banyaknya kerugian per rentang)

Jika yang diketahui hanya banyaknya kerugian di setiap rentang, berikan batas-batas rentang dan
jumlahnya. Kelompok terakhir boleh terbuka (`math.inf`):

```python
import math

kelompok = fit_losses([0, 25, 50, 100, 150, 250, 500, 1000, 1500, 2500, math.inf],
                      counts=[30, 31, 57, 42, 65, 84, 45, 10, 11, 3])
print(kelompok.values["best"], round(kelompok.tables["fits"]["p_value"].iloc[0], 3))
```

```text
pareto 0.624
```

Nilai p uji chi-square di bawah 0,05 berarti kurva tidak cocok dengan jumlah per kelompok.

## Berapa yang dibayar polis?

```python
from plainmetrics.loss_models import coverage

bayar = coverage(fit, deductible=100, limit=1000, coinsurance=0.8, inflation=0.05)
print(bayar.summary(language="id"))
```

```text
[=] Cakupan polis: deductible, batas dan koasuransi: Rata-rata polis membayar 196 per kerugian. Hanya 75.3% kerugian yang menghasilkan pembayaran, dan rata-rata pembayaran itu 260.
```

"Per kerugian" menghitung kerugian yang tidak dibayar sebagai nol; "per pembayaran" hanya kerugian
yang dibayar. Untuk deductible franchise (begitu kerugian melewati deductible, seluruhnya dibayar),
tambahkan `franchise=True`.

## Seberapa besar total klaim setahun?

Misalkan rata-rata ada 10 klaim setahun (Poisson), dan setiap klaim berdistribusi gamma dengan
rata-rata 2.000:

```python
from plainmetrics.loss_models import aggregate_loss

setahun = aggregate_loss("poisson", {"lambda": 10}, "gamma", {"shape": 2, "scale": 1000})
print(setahun.summary(language="id"))
```

```text
[=] Kerugian agregat (total klaim): Rata-rata total 20,000 (simpangan baku 7,746). Dalam 1 dari 200 tahun total melewati 43,520 (VaR pada 99.5%), dan pada tahun-tahun buruk itu rata-ratanya 47,138 (TVaR).
```

Untuk banyak klaim binomial negatif gunakan `"negbin"` dengan `{"size": 4, "mean": 10}`; untuk
simulasi tambahkan `method="simulation"`.

## VaR dan TVaR

```python
from plainmetrics.risk_theory import risk_measures

r = risk_measures("lognormal", {"meanlog": 7, "sdlog": 0.9}, levels=(0.95, 0.99))
print(r.summary(language="id"))
```

```text
[=] Value at risk dan tail value at risk: VaR pada 99.0% adalah 8,899: kerugian melewatinya hanya 1 dari 100 kali. Saat itu terjadi, rata-ratanya 12,641 (TVaR).
```

Fungsi ini juga menerima data kerugian langsung, hasil `fit_losses`, atau hasil `aggregate_loss`.

## Dua risiko yang bergerak bersama (kopula)

Klaim kendaraan dan klaim rumah akibat badai yang sama cenderung naik dan turun bersama:

```python
from plainmetrics.risk_theory import copula_sum

motor = [3260, 291, 472, 604, 364, 373, 1412, 767, 940, 3114, 1088, 3951, 3251, 1063, 2699, 1174, 392, 659]
rumah = [2913, 138, 232, 151, 187, 189, 1327, 530, 465, 2341, 424, 1839, 1785, 1283, 1764, 690, 100, 407]
dua = copula_sum(motor, rumah, family="gumbel",
                 marginals=(("gamma", {"shape": 2, "scale": 700}), ("lognormal", {"meanlog": 6.3, "sdlog": 0.9})))
print(dua.summary(language="id"))
```

```text
[!!] Jumlah dua risiko yang saling terkait (kopula): Pada 99.0%, VaR total adalah 9,126 dengan keterkaitan ini, dibandingkan 6,692 jika kedua risiko independen (+36.4%) dan 9,168 jika keduanya selalu bergerak bersama. TVaR: 11,732 dibandingkan 8,462.
```

Pilihan keluarga: `"gaussian"`, `"t"`, `"clayton"` (kerugian kecil datang bersamaan), `"gumbel"`
(kerugian besar datang bersamaan) dan `"frank"`.

## Peluang kebangkrutan

Klaim datang secara acak dan premi 20% di atas klaim harapan. Seberapa mungkin dana pernah habis jika
modal awalnya 0, 2.000 atau 10.000?

```python
from plainmetrics.risk_theory import ruin_probability

bangkrut = ruin_probability("exponential", {"scale": 1000}, loading=0.2, initial_surplus=[0, 2000, 10000])
print(bangkrut.summary(language="id"))
print(bangkrut.values["exact"].round(4))
```

```text
[!!] Peluang kebangkrutan (Cramer-Lundberg): Dengan modal awal 0, peluang pernah bangkrut adalah 83.33%.
[0.8333 0.5971 0.1574]
```

Isi `horizon=5` (dan `rate=`, banyaknya klaim per satuan waktu) untuk menyimulasikan peluang bangkrut
dalam 5 satuan waktu. Untuk klaim berekor berat (lognormal, Pareto) tidak ada rumus eksak maupun batas
Lundberg, jadi gunakan simulasi.
