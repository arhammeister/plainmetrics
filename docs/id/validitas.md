# Validitas kuesioner

Reliabilitas (`pm.reliability`) menjawab apakah item-item satu skala saling sepakat. Validitas menjawab apakah
item itu mengukur konsep yang benar. Versi 0.5.0 menambahkan pemeriksaan validitas yang paling sering dilaporkan
di skripsi.

## Validitas isi: minta penilaian ahli sebelum mengumpulkan data

Minta 3 sampai 10 ahli menilai setiap item. Susun tabel: satu baris per ahli, satu kolom per item.

```python
import pandas as pd
import plainmetrics as pm

pm.language("id")
penilaian = pd.DataFrame(
    {  # 1 = tidak relevan ... 4 = sangat relevan
        "trust_1": [4, 4, 3, 4, 4, 3],
        "trust_2": [4, 3, 4, 4, 2, 4],
        "trust_3": [1, 2, 2, 3, 1, 2],
    }
)
print(pm.content_validity(penilaian))  # I-CVI, S-CVI/Ave, S-CVI/UA dan kappa termodifikasi
esensial = pd.DataFrame({"trust_1": [3, 3, 3, 3, 3, 3, 3, 2], "trust_2": [3, 2, 3, 1, 3, 2, 3, 2]})
print(pm.lawshe_cvr(esensial))  # skala 1-3: 3 = esensial
skor = pd.DataFrame({"trust_1": [5, 5, 4, 5, 4, 5, 5], "trust_2": [2, 3, 1, 4, 2, 3, 2]})
print(pm.aikens_v(skor, low=1, high=5))
```

Batas yang dipakai: I-CVI 1,00 untuk 3-5 ahli dan 0,78 untuk 6 ahli atau lebih; S-CVI/Ave 0,90; CVR kritis
eksak dari Ayre dan Scally (2014); batas bawah interval V Aiken di atas 0,50.

## Validitas kriteria

```python
df = pm.datasets.load("corp_rep")
print(pm.criterion_validity(df, ["like_1", "like_2", "like_3"], "cusl_1", controls=["comp_1"]))
```

## Validitas nomologis

```python
print(
    pm.nomological_validity(
        df,
        constructs={"like": ["like_1", "like_2", "like_3"], "cusa": "cusa"},
        expected={("like", "cusa"): "+"},
    )
)
```

Semua angka diperiksa terhadap tabel Polit dkk. (2007), Ayre dan Scally (2014), statsmodels dan R.
