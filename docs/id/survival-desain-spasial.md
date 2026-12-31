# Survival, desain kausal, spasial dan gravitasi

Semua fungsi di halaman ini menjelaskan hasilnya dalam Bahasa Indonesia bila
Anda memilih `pm.set_options(language="id")` atau memanggil
`report.summary(language="id")`.

```python
import plainmetrics as pm
pm.set_options(language="id")
```

## Analisis survival (waktu sampai kejadian)

```python
kurva = pm.kaplan_meier(df, time="bulan", event="meninggal", group="perlakuan")
print(kurva)       # median survival per kelompok dan uji log-rank
kurva.plot()

cox = pm.cox("usia + jenis_kelamin + perlakuan", df, time="bulan", event="meninggal")
print(cox)         # hazard ratio, konkordansi, uji proportional hazards
print(pm.advise(cox))
```

- **Tersensor** berarti kasus keluar dari penelitian sebelum kejadian terlihat.
- **Hazard ratio** 1,5 berarti risiko pada setiap saat 50% lebih tinggi.
- Jika pengaruh suatu variabel berubah dari waktu ke waktu, uji
  proportional hazards menandainya. Pilihannya: stratifikasi (`strata=`),
  bagi masa pengamatan, atau model parametrik (`pm.survival_regression`).

## Difference-in-differences dan event study

```python
pm.did(df, "penjualan", treated="diberi", post="sesudah", unit="toko", time="bulan")
pm.event_study(df, "penjualan", unit="toko", time="bulan", treat_time="mulai").plot()
```

Desain ini mengasumsikan kedua kelompok akan bergerak **sejajar** tanpa
perlakuan. Periode sebelum perlakuan seharusnya tidak menunjukkan efek. Jika
perlakuan dimulai pada waktu yang berbeda-beda, laporan memberi peringatan
dan menyarankan metode Callaway dan Sant'Anna (2021).

## Pencocokan (matching) dan pembobotan

```python
r = pm.match(df, "program", ["usia", "pendapatan", "wilayah"], outcome="gaji")
r.table("balance")   # SMD di bawah 0,1 berarti seimbang
```

## Ketergantungan spasial

```python
pm.morans_i(df["pengangguran"], w)
pm.spatial_diagnostics(model_ols, w)     # pilih model lag atau error
pm.spatial_regression("pengangguran ~ pendapatan", df, w, model="lag")
```

Pada model lag, bacalah efek langsung, tidak langsung (limpahan) dan total di
`report.table("impacts")`.

## Model gravitasi (PPML)

```python
pm.ppml("ekspor ~ np.log(jarak) + rta", df,
        fixed_effects=["eksportir_tahun", "importir_tahun"], cluster="pasangan")
```

PPML tetap memakai nilai nol dan tetap tepat ketika sebaran hasil membesar
seiring ukurannya.

## Belum tersedia

Regression discontinuity, synthetic control dan GAM direncanakan untuk versi
harian berikutnya.
