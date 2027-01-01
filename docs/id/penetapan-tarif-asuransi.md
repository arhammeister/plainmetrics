# Penetapan tarif asuransi: faktor tarif, perubahan tarif, dan kredibilitas

Halaman ini berisi resep untuk `pricing_glm()`, `rate_indication()`, dan `credibility()`. Masing-masing cukup
satu perintah. Rincian setiap argumen ada di [referensi](../reference/insurance-pricing.md) dan latar
belakangnya di [penjelasan](../explanation/insurance-pricing.md) (keduanya berbahasa Inggris). Semua angka sudah
dicek dengan R (`glm`, paket `statmod` dan `actuar`).

```python
import pandas as pd
from plainmetrics.insurance_pricing import credibility, pricing_glm, rate_indication
```

## Data contoh: portofolio asuransi kendaraan

Satu baris per kelompok polis: faktor tarif, eksposur (lama pertanggungan dalam tahun polis; mobil yang
diasuransikan setengah tahun dihitung 0,5), jumlah klaim, dan total biaya klaim. Data satu baris per polis juga
bisa dipakai dengan cara yang sama.

```python
cells = pd.DataFrame(
    {
        "kelompok_umur": ["di_bawah_25", "di_bawah_25", "25_59", "25_59", "60_ke_atas", "60_ke_atas"],
        "wilayah": ["kota", "desa", "kota", "desa", "kota", "desa"],
        "eksposur": [310.0, 190.0, 1450.0, 1120.0, 420.0, 380.0],
        "klaim": [62, 29, 160, 98, 41, 30],
        "kerugian": [181000.0, 80500.0, 392000.0, 228000.0, 107000.0, 69500.0],
    }
)
```

Kolom `eksposur`, `klaim`, dan `kerugian` dikenali otomatis.

## Seberapa sering orang mengajukan klaim? (frekuensi)

```python
frek = pricing_glm(cells, ["kelompok_umur", "wilayah"], kind="frequency")
print(frek.explain(language="id"))
print(frek.values["readings"]["id"][1])
```

```text
Polis dengan kelompok_umur = di_bawah_25: frekuensi klaimnya 1.79 kali kelompok dasar (kelompok_umur = 25_59), yaitu 79% lebih tinggi.
```

**Relativitas** adalah pengali. Kelompok dasar (eksposur terbanyak: umur 25-59 di kota) bernilai 1 dan
mengajukan 0,1105 klaim per tahun polis. Pengemudi muda di desa: 0,1105 x 1,790 x 0,790 = 0,156 klaim per tahun.
Eksposur masuk sebagai *offset*: polis setahun penuh diharapkan punya klaim dua kali polis setengah tahun.

Untuk memilih kelompok dasar sendiri: `pricing_glm(cells, ["kelompok_umur", "wilayah"], base={"wilayah": "desa"})`.

## Berapa biaya satu klaim? (severitas)

```python
sev = pricing_glm(cells, ["kelompok_umur", "wilayah"], kind="severity")
print(sev.summary(language="id"))
```

Model Gamma ini hanya memakai baris yang punya klaim; biaya rata-rata dasar 2.461, dan pengemudi muda klaimnya
1,19 kali lebih mahal.

## Biaya per tahun polis dalam satu model (premi murni, Tweedie)

```python
pm_murni = pricing_glm(cells, ["kelompok_umur", "wilayah"], kind="pure_premium", var_power=1.5)
print(pm_murni.summary(language="id"))
```

Premi murni kelompok dasar 272 per tahun polis; pengemudi muda 2,13 kali lipatnya. `frek.plot()` menggambar
semua relativitas beserta intervalnya.

## Tarif keseluruhan harus naik atau turun?

```python
r = rate_indication(
    earned_premium=[1_150_000, 1_230_000, 1_310_000],  # premi pada tarif saat ini
    losses=[690_000, 760_000, 700_000],
    development_factors=[1.00, 1.03, 1.12],  # dari pm.chain_ladder
    loss_trend=[1.08, 1.05, 1.03],
    fixed_expense_ratio=0.06,
    variable_expense_ratio=0.22,
    profit=0.05,
    credibility=0.8,
    complement=0.03,
    years=[2023, 2024, 2025],
)
print(r.summary(language="id"))
```

```text
[=] Indikasi tarif (metode rasio kerugian): Turunkan tarif sebesar 2.3%. Pengalaman sendiri menunjukkan -3.6%; dengan kredibilitas 0.8 angka itu dicampur dengan pelengkap 3.0%: 0.8 x -3.6% + 0.2 x 3.0%.
```

Rumusnya (Werner & Modlin, *Basic Ratemaking*, bab 8): perubahan = (rasio kerugian proyeksi + biaya tetap) /
(1 - biaya variabel - laba) - 1. Contoh buku teks: rasio kerugian 65%, biaya tetap 6,5%, biaya variabel 25%,
laba 5% memberi kenaikan 2,1%:

```python
print(
    rate_indication(1000, 650, fixed_expense_ratio=0.065, variable_expense_ratio=0.25, profit=0.05).summary(
        language="id"
    )
)
```

## Seberapa besar data kelompok sendiri bisa dipercaya? (Buhlmann-Straub)

Satu baris per kelompok per tahun: rasio kerugian (`value`) dan bobotnya (misalnya eksposur).

```python
data = pd.DataFrame(
    {
        "group": ["A"] * 4 + ["B"] * 4 + ["C"] * 4,
        "value": [0.62, 0.70, 0.66, 0.74, 0.55, 0.52, 0.60, 0.57, 0.81, 0.95, 0.70, 0.88],
        "weight": [120, 130, 125, 140, 900, 950, 980, 1000, 40, 35, 45, 50],
    }
)
c = credibility(data, method="buhlmann_straub")
print(c.explain(language="id"))
```

Rata-rata kolektif 0,681. Kelompok B (bobot terbesar) mendapat Z = 0,988, kelompok C (bobot terkecil) Z = 0,782.
Premi kredibilitas: A 0,682, B 0,562, C 0,798. Tanpa bobot, `credibility(data.drop(columns="weight"))` adalah
model Buhlmann biasa.

## Berapa klaim untuk kredibilitas penuh? (fluktuasi terbatas)

```python
print(credibility(1082, method="limited_fluctuation").values["full_standard_rounded"])  # 1082
campur = credibility(
    {"motor": 1500, "rumah": 400, "perjalanan": 90},
    method="limited_fluctuation",
    observed=[0.64, 0.71, 0.48],
    complement=0.60,
)
print(campur.explain(language="id"))
```

Agar 90% yakin taksiran berada dalam 5% dari nilai sebenarnya, dibutuhkan 1.082 klaim. Kelompok dengan klaim
lebih sedikit mendapat Z = akar(klaim / 1.082): rumah 0,608, perjalanan 0,288. Taksiran campurannya
Z x angka sendiri + (1 - Z) x pelengkap.

**Langkah berikutnya:** pakai relativitas dari `pricing_glm` untuk membagi perubahan tarif keseluruhan dari
`rate_indication` ke setiap kelompok, dan masukkan Z dari `credibility` ke `rate_indication(credibility=Z)`.
