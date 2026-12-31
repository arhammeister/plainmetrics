# Penasihat keputusan: saat hasil pemeriksaan tidak sepakat

Hasil pemeriksaan sering tidak sepakat. Dua uji normalitas menyatakan aman dan
satu menyatakan tidak. Hanya dua dari enam prediktor yang VIF-nya tinggi. ADF
menyatakan deret stabil, KPSS menyatakan mengembara. `pm.advise()` menimbang
semua hasil itu bersama-sama dan menjelaskan pilihan Anda (A, B, C...), kapan
tiap pilihan cocok, apa yang Anda dapat dan korbankan, pilihan mana yang cocok
untuk data Anda dan mengapa, beserta sumber buku teksnya.

## Cara memakai

```python
import statsmodels.api as sm
import statsmodels.formula.api as smf
import plainmetrics as pm

pm.set_options(language="id")

longley = sm.datasets.longley.load_pandas().data
model = smf.ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", data=longley).fit()

saran = pm.advise(model, time_series=True)
print(saran.summary())  # satu baris per keputusan, dengan saran pilihannya
print(saran)  # setiap keputusan secara lengkap
```

## Membaca hasilnya

Setiap keputusan berisi:

- **Apa kata pemeriksaan:** hasil tiap uji dalam satu baris.
- **Menimbang semuanya:** mengapa uji-uji tidak sepakat dan mana yang lebih
  pantas diikuti.
- **Pilihan Anda:** A, B, C (kadang D), masing-masing dengan *Cocok bila*,
  *Yang Anda dapat* dan *Yang Anda korbankan*, plus kode untuk mencobanya.
  Tanda `*` menandai pilihan yang disarankan.
- **Saran untuk data Anda** dan **Alasannya**, dengan sumber.
- **Langkah berikutnya.**

Tanda status: `[~~]` hasil campuran, `[!!]` ada masalah, `[..]` perlu dilihat,
`[??]` hasil belum jelas, `[>>]` ada pilihan yang perlu diambil.

## Untuk skripsi

```python
print(saran.write_up(language="id"))
```

Paragraf pertama (bahasa Inggris) menjelaskan hasil pemeriksaan. Paragraf
kedua memberi satu kalimat untuk tiap pilihan yang disarankan, ditulis seolah
sudah Anda terapkan. Sesuaikan dengan apa yang benar-benar Anda lakukan.

Lihat [resep](../how-to/advise.md), [referensi](../reference/advise.md) dan
[penjelasan aturannya](../explanation/advisor.md) (bahasa Inggris).
