# Cara memakai tabel mortalitas, asuransi jiwa dan pensiun

**Tabel mortalitas** menunjukkan bagaimana sebuah kelompok orang makin sedikit seiring bertambahnya
umur. Perusahaan asuransi dan dana pensiun memakainya untuk menghitung harga janji yang bergantung
pada apakah seseorang masih hidup. Resep di bawah memakai `plainmetrics.mortality` dan
`plainmetrics.life_insurance`; setiap tugas cukup satu perintah.

Istilah yang akan muncul:

- **qx**: peluang orang berumur x meninggal sebelum ulang tahun berikutnya.
- **lx**: berapa banyak dari kelompok awal yang masih hidup pada umur x.
- **ex**: harapan hidup, rata-rata sisa tahun hidup pada umur x.
- **eksposur** (exposure): jumlah tahun yang dijalani kelompok pada satu umur (dua orang yang
  diamati masing-masing setengah tahun memberi eksposur 1 tahun). Kematian dibagi eksposur adalah
  **laju kematian**.
- **suku bunga**: uang yang dibayar nanti bernilai lebih kecil hari ini. Dengan bunga 6% setahun,
  106 yang dibayar setahun lagi bernilai 100 hari ini.
- **nilai kini** (present value): nilai hari ini dari pembayaran di masa depan, setelah
  memperhitungkan bunga dan peluang masih hidup (atau meninggal) untuk menerimanya.

## Membuat tabel mortalitas dari peluang meninggal

Isi satu baris per umur dengan peluang meninggal pada tahun itu. qx terakhir di sini adalah 1:
semua sudah meninggal sebelum umur 96. Jika qx terakhir Anda di bawah 1, plainmetrics menutup
tabel dengan menambah satu umur tempat semua orang meninggal, dan menjelaskannya.

```python
from plainmetrics.mortality import life_table

tua = life_table({"umur": [90, 91, 92, 93, 94, 95], "qx": [0.17, 0.19, 0.21, 0.24, 0.27, 1.0]})
print(tua.summary(language="id"))
print(tua.tables["life_table"][["age", "lx", "qx", "ex"]].round(3))
```

```text
[=] Tabel mortalitas: Harapan hidup pada umur 90 adalah 3.23 tahun lagi. Separuh dari 100,000 orang yang mulai pada umur 90 masih hidup pada umur 93.2.
   age          lx    qx     ex
0   90  100000.000  0.17  3.232
1   91   83000.000  0.19  2.791
2   92   67230.000  0.21  2.329
3   93   53111.700  0.24  1.815
4   94   40364.892  0.27  1.230
5   95   29466.371  1.00  0.500
```

Tabel dengan jumlah yang hidup (kolom `lx`), laju kematian sentral (`mx`), atau `kematian` dan
`eksposur` bekerja dengan cara yang sama. `print(tua.explain(language="id"))` menampilkan
penjelasan lengkap dalam Bahasa Indonesia. Nama kolom di tabel hasil tetap dalam bahasa Inggris
supaya kode tidak berubah; tampilannya diterjemahkan.

## Tabel lengkap dari hukum mortalitas

Buku teks sering memakai **Illustrative Life Table**: hukum Makeham dengan A = 0,0007,
B = 0,00005 dan c = 10^0,04 (Bowers dkk., *Actuarial Mathematics*). Resep berikutnya memakainya.

```python
import numpy as np
import pandas as pd

umur = np.arange(13, 141)
a, b, c = 0.0007, 0.00005, 10**0.04
s = np.exp(-a * umur - b / np.log(c) * (c**umur - 1))  # peluang hidup dari lahir sampai tiap umur
ilt = life_table(pd.DataFrame({"umur": umur, "lx": 100000 * s / s[0]}))
print(round(ilt.tables["life_table"].set_index("age").loc[50, "ex"], 2))
```

```text
27.09
```

Orang berumur 50 rata-rata masih hidup sekitar 27 tahun lagi.

## Peluang hidup (atau meninggal) dalam sekian tahun

```python
from plainmetrics.mortality import survival_probability

sp = survival_probability(ilt, age=50, t=10)
print(round(sp.values["tpx"], 4), round(sp.values["tqx"], 4))
nanti = survival_probability(ilt, age=50, t=10, deferral=5)
print(round(nanti.values["deferred_tqx"], 4))
```

```text
0.9148 0.0852
0.1237
```

Orang berumur 50 punya peluang 91,5% mencapai umur 60. Angka kedua adalah peluang hidup 5 tahun
lalu meninggal dalam 10 tahun sesudahnya (antara umur 55 dan 65). Umur dan tahun pecahan seperti
`age=50.5, t=0.25` juga bisa.

## Menghaluskan laju kematian yang kasar (graduasi)

Laju kematian dari data nyata naik-turun karena kebetulan. **Graduasi** membuatnya halus, lalu
menguji apakah laju halus itu masih cocok dengan kematian yang teramati.

```python
from plainmetrics.mortality import graduate

data = pd.DataFrame(
    {
        "umur": range(60, 70),
        "eksposur": [1200, 1150, 1100, 1040, 980, 920, 860, 800, 730, 660],
        "kematian": [12, 15, 13, 18, 17, 22, 21, 27, 26, 31],
    }
)
wh = graduate(data, h=10)
print(wh.tables["graduation"][["age", "crude_rate", "graduated_rate"]].round(4).head(3))
print(round(wh.values["chi2"], 2), round(wh.values["p_value"], 3))
```

```text
   age  crude_rate  graduated_rate
0   60      0.0100          0.0101
1   61      0.0130          0.0118
2   62      0.0118          0.0137
1.15 0.992
```

Metode bawaannya adalah Whittaker-Henderson: `h` mengatur kehalusan (makin besar makin halus).
Nilai p uji chi-kuadrat 0,992, jauh di atas 0,05, jadi laju halus cocok dengan kematian yang
teramati. Untuk memakai hukum mortalitas, tulis `method="gompertz"` (mu = B c^x) atau
`method="makeham"` (mu = A + B c^x):

```python
gom = graduate(data, method="gompertz")
print(f"{gom.values['B']:.3g}", round(gom.values["c"], 4), round(gom.values["p_value"], 3))
halus = life_table(wh.tables["graduation"], qx="graduated_qx")
print(round(halus.values["life_expectancy"], 2))
```

```text
3.56e-07 1.184 0.996
9.59
```

Di sini laju kematian naik 18,4% setiap tambah satu tahun umur. Baris kedua membangun tabel
mortalitas dari laju halus (tabel ditutup pada umur 70, seperti dijelaskan hasilnya).

## Meramal laju kematian: Lee-Carter dan CBD

Laju kematian turun dari tahun ke tahun karena layanan kesehatan membaik. Berikan tabel laju
dengan umur sebagai baris dan tahun sebagai kolom (atau tabel panjang dengan kolom umur, tahun dan
laju).

```python
from plainmetrics.mortality import cbd_model, lee_carter

tahun = np.arange(2010, 2020)
umur6 = np.arange(60, 66)
tren = -0.015 * (tahun - 2010) + 0.03 * np.sin(1.7 * tahun)  # turun, dengan tahun baik dan buruk
riak = 0.01 * np.sin(umur6[:, None] + tahun[None, :])
logm = -4.6 + 0.09 * (umur6[:, None] - 60) + tren[None, :] + riak
laju = pd.DataFrame(np.exp(logm), index=umur6, columns=tahun)
lc = lee_carter(laju, horizon=10)
print(round(lc.values["drift"], 3), round(lc.values["explained"], 3))
print(lc.tables["forecast"].round(2).head(2))
```

```text
-0.052 0.976
   year     k  lower  upper
0  2020 -0.28  -0.70   0.14
1  2021 -0.33  -0.96   0.29
```

Indeks waktu k rata-rata turun sekitar 0,05 per tahun, jadi laju kematian terus turun; satu pola
menjelaskan 97,6% perubahan. `lower` dan `upper` memberi rentang 95% untuk k, yang makin lebar
setiap tahun ke depan. `lc.values["forecast_rates"]` berisi ramalan laju untuk tiap umur dan
tahun. Untuk umur tua, model CBD bekerja dengan peluang meninggal q:

```python
q = 1 - np.exp(-laju)
cbd = cbd_model(q, horizon=10)
print(np.round(cbd.values["drift"], 4))
```

```text
[-0.0087 -0.0003]
```

Angka pertama adalah perubahan tahunan k1, tingkat umum logit q: nilainya turun, jadi peluang
meninggal turun di semua umur. Angka kedua adalah perubahan k2, kemiringan antarumur.

## Beberapa sebab keluar dari kelompok (dekremen ganda)

Peserta dana pensiun bisa keluar karena meninggal, cacat atau mengundurkan diri. Isi peluang tiap
sebab (dengan semua sebab bekerja bersama). `q_single_<sebab>` adalah peluangnya bila sebab itu
bekerja sendirian.

```python
from plainmetrics.mortality import multiple_decrement

pegawai = pd.DataFrame(
    {
        "umur": [30, 31, 32],
        "meninggal": [0.001, 0.001, 0.0012],
        "cacat": [0.002, 0.002, 0.0025],
        "mundur": [0.08, 0.07, 0.06],
    }
)
md = multiple_decrement(pegawai, causes=["meninggal", "cacat", "mundur"], radix=1000)
print(md.tables["decrement_table"][["age", "lx", "q_mundur", "q_single_mundur"]].round(5))
```

```text
   age        lx  q_mundur  q_single_mundur
0   30  1000.000      0.08          0.08012
1   31   917.000      0.07          0.07011
2   32   850.059      0.06          0.06011
```

Jumlah orang yang keluar (bukan peluang) juga bisa: tambahkan `counts=True`.

## Memeriksa tabel dengan kematian Anda sendiri (A/E)

**A/E** adalah kematian aktual dibagi kematian yang diharapkan tabel. Nilai 1 berarti tabel cocok;
di atas 1 berarti kematian lebih banyak dari perkiraan.

```python
from plainmetrics.mortality import actual_vs_expected

ae = actual_vs_expected(37, 29.4)
print(round(ae.values["ae_ratio"], 3), round(ae.values["lower"], 3), round(ae.values["upper"], 3))
klaim = pd.DataFrame({"jenis_kelamin": ["P", "L"], "kematian": [18, 41], "harapan": [22.5, 33.0]})
per_jk = actual_vs_expected(klaim, expected="harapan", by="jenis_kelamin")
print(per_jk.tables["actual_vs_expected"][["group", "ae_ratio", "lower", "upper", "p_value"]].round(3))
```

```text
1.259 0.886 1.735
   group  ae_ratio  lower  upper  p_value
0      P     0.800  0.474  1.264    0.399
1      L     1.242  0.892  1.685    0.163
2  total     1.063  0.809  1.371    0.638
```

37 kematian padahal yang diharapkan 29,4 memberi A/E = 1,26, tetapi rentang 95% (0,89 sampai 1,73)
memuat 1, jadi selisihnya bisa saja kebetulan.

## Menilai anuitas hidup (pensiun yang dibayar selama hidup)

```python
from plainmetrics.life_insurance import annuity

anuitas = annuity(ilt, age=65, rate=0.05, payment=12_000, frequency=12)
print(round(anuitas.values["apv"]), round(anuitas.values["factor"], 4))
```

```text
121601 10.1334
```

Membayar 12.000 per tahun (1.000 di awal tiap bulan) seumur hidup kepada orang berumur 65 bernilai
121.601 hari ini dengan bunga 5%. Tambahkan `term=20` agar berhenti setelah 20 tahun,
`deferral=5` agar mulai 5 tahun lagi, atau `timing="immediate"` agar dibayar di akhir tiap
periode.

## Menilai asuransi jiwa dan mencari premi tahunan

```python
from plainmetrics.life_insurance import life_insurance, net_premium

seumur_hidup = life_insurance(ilt, age=50, rate=0.06, benefit=1000)
print(round(seumur_hidup.values["apv"], 2))
dwiguna = life_insurance(ilt, age=40, rate=0.06, kind="endowment", term=20, benefit=100_000)
print(round(dwiguna.values["apv"]))
berjangka = net_premium(ilt, age=40, rate=0.06, kind="term", term=20, benefit=100_000)
print(round(berjangka.values["premium"], 2))
```

```text
249.05
33427
511.27
```

Pembayaran 1.000 saat orang berumur 50 meninggal bernilai 249,05 hari ini: nilai buku teks
1000 A_50. `kind` bisa `"whole"` (seumur hidup), `"term"` (berjangka: hanya dibayar jika meninggal
dalam jangka waktu), `"pure_endowment"` (dwiguna murni: hanya jika masih hidup di akhir) atau
`"endowment"` (dwiguna: dibayar dalam kedua keadaan). Polis berjangka 20 tahun senilai 100.000
untuk orang berumur 40 berharga 511,27 per tahun, dibayar di awal tiap tahun selama hidup.

## Berapa dana yang harus disimpan perusahaan (cadangan)

```python
from plainmetrics.life_insurance import policy_reserve

cadangan = policy_reserve(ilt, age=40, rate=0.06, kind="endowment", term=20, benefit=100_000)
print(cadangan.tables["reserves"].iloc[[0, 5, 10, 20]].round(0))
```

```text
    policy_year  age   reserve  retrospective
0             0   40       0.0            0.0
5             5   45   15342.0        15342.0
10           10   50   35605.0        35605.0
20           20   60  100000.0       100000.0
```

Cadangan tumbuh sampai sama dengan 100.000 yang dibayar di akhir. Kolom retrospektif menghitungnya
dari masa lalu (premi masuk, manfaat keluar) dan memberi angka yang sama. `cadangan.plot()`
menggambarnya.

## Merencanakan pensiun

```python
from plainmetrics.life_insurance import pension_value

pensiun = pension_value(ilt, age=40, retirement_age=60, rate=0.05, annual_pension=24_000)
print(round(pensiun.values["lump_sum_at_retirement"]), round(pensiun.values["yearly_contribution"]))
```

```text
278258 7296
```

Agar menerima 24.000 per tahun (dibayar bulanan) sejak umur 60, orang berumur 40 butuh 278.258
pada umur 60, dan menabung 7.296 di awal tiap tahun sampai saat itu cukup untuk membiayainya. Model
ini tanpa kenaikan gaji, inflasi atau biaya, jadi rencana nyata butuh lebih banyak.
