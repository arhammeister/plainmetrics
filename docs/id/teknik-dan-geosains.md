# Bidang teknik, geologi, dan geofisika

Halaman ini merangkum alat plainmetrics 0.5.0 untuk bidang teknik (sipil, lingkungan, mesin, elektro,
perminyakan, pertambangan, antariksa), geologi, dan geofisika. Setiap fungsi cukup satu panggilan, dan hasilnya
menjelaskan angka dalam bahasa sederhana serta langkah berikutnya.

```python
import plainmetrics as pm

pm.language("id")        # penjelasan dalam Bahasa Indonesia; "both" untuk dua bahasa
```

Semua data contoh di sini **buatan** (simulasi), jadi bebas dipakai. `pm.datasets.describe(nama)` menjelaskan
cara membuatnya.

## Contoh cepat

```python
hujan = pm.datasets.load("annual_max_rain")           # hujan harian terbesar tiap tahun
print(pm.flood_frequency(hujan["rain_mm"], unit="mm"))   # nilai rencana 2 sampai 100 tahun

bijih = pm.datasets.load("ore_grades")                # kadar emas di 150 lubang bor
model = pm.fit_variogram(pm.variogram(bijih, "grade"))
print(pm.krige(bijih, "grade", model=model))          # peta taksiran beserta variansnya

log = pm.datasets.load("well_log")
print(pm.well_log(log))                               # ketebalan lapisan produktif (net pay)

kekar = pm.datasets.load("joint_orientations")
print(pm.orientation_stats(kekar["strike"], kekar["dip"]))   # arah rata-rata dan kerucut 95%

gempa = pm.datasets.load("earthquake_catalogue")
print(pm.b_value(gempa["magnitude"], years=10))       # nilai b Gutenberg-Richter
```

## Arti istilah penting

- **Periode ulang 100 tahun**: peluang 1% setiap tahun untuk kejadian sebesar itu atau lebih. Bukan berarti
  tepat sekali setiap 100 tahun.
- **Variogram**: seberapa cepat kemiripan nilai hilang ketika jarak bertambah. **Range** adalah jarak saat
  kemiripan itu habis; **nugget** adalah lompatan pada jarak nol.
- **Kriging**: taksiran berbobot dari titik terukur, lengkap dengan besarnya kesalahan taksiran.
- **Spektrum daya**: menunjukkan irama (frekuensi) yang ada di dalam sinyal.
- **Indeks keandalan (beta)**: jarak desain rata-rata ke kondisi gagal, dalam satuan simpangan baku. Beta 3 kira-kira
  sama dengan peluang gagal 1 banding 700.
- **Strike dan dip**: arah jurus dan kemiringan bidang. plainmetrics memakai **aturan tangan kanan**: menghadap
  ke arah strike, bidang miring ke kanan.
- **alpha95**: kerucut di sekitar arah rata-rata yang memuat arah sebenarnya dengan keyakinan 95%.
- **Log-rasio**: cara mengubah persentase yang jumlahnya selalu 100% agar statistik biasa bisa dipakai lagi.
- **Inversi**: mencari penyebab (kecepatan, densitas, resistivitas) dari hasil ukur (waktu tempuh, gravitasi,
  beda potensial).

## Daftar alat per bidang

| Bidang | Fungsi |
|---|---|
| Sipil, air, lingkungan | `fit_gev`, `fit_gumbel`, `fit_gpd`, `flood_frequency`, `idf_curves`, `pumping_test`, `water_chemistry`, `seasonal_kendall`, `censored_stats`, `slope_stability` |
| Pertambangan, geostatistik | `variogram`, `fit_variogram`, `krige`, `idw`, `cross_validate`, `compare_interpolators`, `grade_tonnage` |
| Perminyakan | `well_log`, `archie`, `shale_volume`, `porosity_density`, `porosity_sonic`, `decline_curve`, `permeability_stats` |
| Mesin, material, dirgantara | `sn_curve`, `rainflow`, `miner`, `stress_strength`, `form`, `propagate`, `sobol_indices`, `fault_tree` |
| Elektro, sinyal, komputasi | `spectrum`, `filter_signal`, `signal_autocorrelation`, `snr`, `sta_lta`, `wavelet_energy`, `roc_curve`, `diagnostic_test`, `agreement`, `benchmark` |
| Survei, navigasi, antariksa | `least_squares`, `kalman_filter`, `fit_trajectory`, serta `form`, `fault_tree`, `fit_gpd` |
| Geologi | `orientation_stats`, `circular_stats`, `kuiper_test`, `watson_williams`, `compositional_summary`, `clr`, `ilr`, `ternary`, `folk_sandstone`, `grain_size`, `markov_facies`, `diversity`, `anomaly_threshold`, `pollution_indices`, `point_count`, `weighted_mean`, `york_fit` |
| Geofisika dan bahaya | `linear_inversion`, `regional_residual`, `upward_continuation`, `spectral_depth`, `euler_deconvolution`, `apparent_resistivity`, `resistivity_sounding`, `refraction`, `locate_event`, `b_value`, `omori`, `recurrence`, `psha` |

Untuk pengendalian mutu, Weibull, simulasi Monte Carlo, peramalan, logistik, dan manajemen proyek, lihat halaman
teknik dan operasi.

## Yang perlu diingat

- Kurva hanya tahu tahun-tahun yang Anda berikan. Perubahan iklim atau bendungan baru dapat mengubah masa depan.
- Angka keandalan membandingkan desain; angka itu tidak menjamin keselamatan.
- Data contoh di sini adalah simulasi. Gunakan data ukur Anda sendiri untuk keputusan nyata.

Rujukan lengkap (bahasa Inggris): [tutorial](../tutorials/fields-geoscience.md),
[resep](../how-to/fields-geoscience.md), [referensi](../reference/fields-geoscience.md),
[penjelasan](../explanation/fields-geoscience.md).
