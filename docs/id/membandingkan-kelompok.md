# Membandingkan kelompok

Halaman ini merangkum cara membandingkan kelompok dengan plainmetrics dalam
bahasa Indonesia. Semua hasil bisa ditampilkan dalam bahasa Indonesia:

```python
import plainmetrics as pm

pm.set_options(language="id")
print(pm.ttest(a, b))
```

## Memilih uji

```python
print(pm.which_test(df, y="nilai", group="kelas"))   # pilihan A, B, C, D dan sarannya
print(pm.which_posthoc("anova", equal_spread=False))
```

## Satu panggilan untuk semuanya

```python
laporan = pm.compare(df, "nilai", "kelas")
print(laporan.explain(language="id"))
```

`compare()` memeriksa asumsi (bentuk lonceng dan kesamaan sebaran), memilih
uji (misalnya ANOVA Welch atau Kruskal-Wallis), menjalankannya, lalu
menjalankan uji post-hoc yang sesuai bila ada perbedaan yang jelas.

## Uji yang tersedia

- **Uji t:** `ttest`, `one_sample_ttest`, `independent_ttest` (Welch secara bawaan), `paired_ttest`.
- **ANOVA:** `anova_oneway` (klasik, Welch, Brown-Forsythe), `anova` (faktorial, Type I/II/III), `ancova`, `rm_anova` (pengukuran berulang dan campuran, dengan Mauchly, Greenhouse-Geisser, Huynh-Feldt), `manova`.
- **Data kategorik:** `chi_square`, `chi_square_gof`, `fisher_exact`, `mcnemar`, `bowker`, `stuart_maxwell`, `cochran_q`, `cochran_armitage`, `linear_by_linear`, `cochran_mantel_haenszel`, `binomial_test`.
- **Nonparametrik:** `sign_test`, `wilcoxon_signed_rank`, `mann_whitney`, `brunner_munzel`, `kruskal_wallis`, `van_der_waerden`, `savage_test`, `moods_median`, `jonckheere_terpstra`, `friedman`, `quade`, `page_trend`, `kendalls_w`, uji sebaran (`fligner_killeen`, `ansari_bradley`, `mood_scale`, `siegel_tukey`, `klotz_test`, `conover_squared_ranks`), uji distribusi (`ks_test`, `cramer_von_mises`, `anderson_ksamp`), uji keacakan dan tren (`runs_test`, `wald_wolfowitz`, `mann_kendall`, `cox_stuart`), korelasi peringkat (`spearman`, `kendall`, `goodman_kruskal_gamma`, `somers_d`), uji resampling (`permutation_test`, `bootstrap_test`, `bootstrap_ci`) dan `theil_sen`.
- **Post-hoc:** `posthoc` (27 metode, termasuk Tukey, Scheffe, Duncan, SNK, REGWQ, GT2, Gabriel, Dunnett, Games-Howell, Tamhane, T3 Dunnett, Dunn, Conover, Nemenyi, DSCF), `posthoc_blocks`, `posthoc_cochran`, `posthoc_proportions`, dan `p_adjust`.

## Membaca hasil

- `[sig]` berarti ada perbedaan atau hubungan yang jelas; `[ns]` berarti tidak ada.
- **Angka** memuat statistik uji, p-value dan ukuran efek beserta selang kepercayaannya (SK).
- **Langkah berikutnya** menyebut apa yang perlu dilakukan, misalnya uji post-hoc mana yang dijalankan.
- `level="student"` menambahkan penjelasan cara membaca p-value.

Rincian setiap fungsi ada di [referensi](../reference/group-tests.md) (bahasa Inggris).
