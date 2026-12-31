# Uji normalitas dan kolinearitas lengkap (0.4.0)

Semua hasil bisa dibaca dalam bahasa Indonesia:

```python
import plainmetrics as pm

pm.set_options(language="id")
print(pm.normality_tests(model, include="all"))  # 12 uji normalitas sekaligus
print(pm.multivariate_normality(df[["x1", "x2", "x3"]]))  # normalitas multivariat
print(pm.collinearity(model))  # semua pemeriksaan kolinearitas
```

## Uji normalitas baru

| Fungsi | Yang diperiksa |
|---|---|
| `kolmogorov_smirnov` | selisih terbesar antara data dan kurva lonceng |
| `cramer_von_mises` | jumlah semua selisih antara data dan kurva lonceng |
| `pearson_chi_square` | jumlah nilai di tiap kelompok yang peluangnya sama |
| `skewness_test` | kemencengan saja, dan ke arah mana |
| `kurtosis_test` | ekor tebal atau tipis saja |
| `bonett_seier` | ekor, dengan ukuran yang tidak mudah tergoyang pencilan |
| `ryan_joiner` | seberapa lurus normal probability plot (uji bawaan Minitab) |

## Normalitas multivariat

MANOVA, SEM dengan maximum likelihood dan analisis faktor mengasumsikan
beberapa variabel berbentuk lonceng **secara bersama**. Gunakan `mardia`,
`henze_zirkler` dan `royston`, atau `multivariate_normality` untuk
ketiganya. Kurtosis Mardia paling penting untuk SEM.

## Kolinearitas

| Fungsi | Yang diberikan |
|---|---|
| `tolerance` | 1/VIF: bagian prediktor yang tidak dijelaskan prediktor lain |
| `condition_index` | indeks kondisi dan proporsi dekomposisi varians (Belsley) |
| `farrar_glauber` | uji chi-kuadrat, uji F per prediktor, uji t korelasi parsial |
| `klein` | R-kuadrat bantu tiap prediktor dibandingkan R-kuadrat model |
| `gvif` | VIF umum untuk faktor dengan beberapa kolom dummy |
| `collinearity_indicators` | determinan, indikator red, ukuran Leamer dan Theil |

Semua angka sama dengan R (nortest, fBasics, psych, car, dan contoh
terbitan paket MVN). Yang menentukan perlu tidaknya bertindak adalah ukuran
tumpang tindih (VIF, tolerance, indeks kondisi), bukan uji Farrar-Glauber
saja, karena uji itu menandai keterkaitan kecil sekalipun pada sampel besar.
