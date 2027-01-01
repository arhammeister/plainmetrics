# Cara merencanakan dan mengendalikan proyek

Proyek adalah sekumpulan **aktivitas** (pekerjaan) yang punya urutan: ada aktivitas yang baru bisa
dimulai setelah aktivitas lain selesai. Resep di bawah memakai `plainmetrics.projects` (jadwal) dan
`plainmetrics.project_control` (risiko, uang dan pengendalian). Setiap tugas cukup satu perintah.

Istilah yang akan muncul:

- **pendahulu** (predecessor): aktivitas yang harus selesai sebelum aktivitas lain boleh dimulai.
- **jalur kritis** (critical path): rangkaian aktivitas yang menentukan tanggal selesai. Jika salah
  satunya terlambat, seluruh proyek ikut terlambat.
- **kelonggaran** (float atau slack): berapa lama sebuah aktivitas boleh mundur tanpa membuat proyek
  terlambat.
- **optimis, paling mungkin, pesimis**: tiga perkiraan lama sebuah aktivitas (paling cepat, biasanya,
  paling lama).

## Contoh: ruang belajar baru di kampus

Semua resep memakai tabel kecil yang sama. Nama kolom boleh dalam bahasa Indonesia seperti di bawah;
plainmetrics menemukannya sendiri. Tabel dari Excel dibaca dengan `pm.load("rencana.xlsx")`.

```python
import pandas as pd
import plainmetrics as pm

pm.language("id")  # semua hasil ditampilkan dalam bahasa Indonesia

rencana = pd.DataFrame(
    {
        "aktivitas": ["Pilih ruang", "Beli mebel", "Cat dinding", "Pasang lampu", "Tata ruang", "Pembukaan"],
        "pendahulu": [
            "",
            "Pilih ruang",
            "Pilih ruang",
            "Cat dinding",
            "Beli mebel, Pasang lampu",
            "Tata ruang",
        ],
        "durasi": [2, 5, 3, 4, 2, 1],  # hari
        "optimis": [1, 3, 2, 2, 1, 1],
        "paling_mungkin": [2, 5, 3, 4, 2, 1],
        "pesimis": [4, 9, 5, 8, 3, 2],
        "durasi_crash": [1, 3, 2, 2, 1, 1],  # waktu tercepat tiap aktivitas
        "biaya": [200, 3000, 800, 1500, 300, 100],
        "biaya_crash": [500, 3800, 1100, 2300, 600, 100],
        "pekerja": [1, 2, 3, 2, 4, 2],
    }
)
```

## Mencari jalur kritis (CPM)

```python
from plainmetrics.projects import cpm

hasil = cpm(rencana, unit="hari")
print(hasil)
```

```text
[=] Metode jalur kritis (CPM)
Menghitung: Waktu tersingkat seluruh proyek, dan aktivitas mana yang tidak
            punya ruang untuk terlambat.
Angka utama: lama proyek = 12 hari; aktivitas kritis = 5
Jawaban: Proyek butuh 12 hari. Jalur kritis: Pilih ruang -> Cat dinding ->
         Pasang lampu -> Tata ruang -> Pembukaan.
Artinya: 5 aktivitas kritis menentukan tanggal selesai: jika salah satunya
         terlambat satu hari, seluruh proyek ikut terlambat satu hari. Satu
         aktivitas lainnya, Beli mebel, boleh terlambat hingga 2 hari tanpa
         memundurkan akhir proyek.
Langkah berikutnya: Awasi aktivitas kritis paling ketat. Jika perkiraan
                    waktunya tidak pasti, gunakan pm.pert atau
                    pm.schedule_risk; untuk selesai lebih cepat dengan biaya
                    tambahan, gunakan pm.crash. result.plot() menggambar
                    diagram Gantt.

Jadwal setiap aktivitas:
     aktivitas                pendahulu durasi mulai_paling_awal selesai_paling_awal mulai_paling_lambat selesai_paling_lambat kelonggaran_total kelonggaran_bebas kritis
   Pilih ruang                        -      2                 0                   2                   0                     2                 0                 0     ya
    Beli mebel              Pilih ruang      5                 2                   7                   4                     9                 2                 2  tidak
   Cat dinding              Pilih ruang      3                 2                   5                   2                     5                 0                 0     ya
  Pasang lampu              Cat dinding      4                 5                   9                   5                     9                 0                 0     ya
    Tata ruang Beli mebel, Pasang lampu      2                 9                  11                   9                    11                 0                 0     ya
     Pembukaan               Tata ruang      1                11                  12                  11                    12                 0                 0     ya
```

`hasil.plot()` menggambar diagram Gantt: batang merah adalah aktivitas kritis, batang abu-abu
kelonggarannya.

## Peluang memenuhi tenggat (PERT)

```python
from plainmetrics.projects import pert

hasil = pert(rencana, deadline=13, unit="hari")
print(hasil.summary())
```

```text
[ok] Jadwal PERT: Proyek diperkirakan butuh 12.833 hari (kurang lebih 1.28); peluang selesai pada 13 adalah 55.2% (z = 0.13).
```

## Simulasi jadwal (Monte Carlo)

PERT hanya melihat satu jalur. `schedule_risk` menjalankan proyek 10.000 kali dengan waktu acak dan
menghitung semua jalur.

```python
from plainmetrics.project_control import schedule_risk

hasil = schedule_risk(rencana, deadline=13, unit="hari")
print(hasil.summary())
print(hasil.table_named("activities")[["activity", "criticality_index"]])
```

```text
[!!] Risiko jadwal Monte Carlo: Separuh simulasi selesai dalam 12.847 hari (P50) dan 80% dalam 14.076 hari (P80). Peluang selesai pada 13 adalah 54.4%.
       activity  criticality_index
0   Pilih ruang             1.0000
4    Tata ruang             1.0000
5     Pembukaan             1.0000
2   Cat dinding             0.9021
3  Pasang lampu             0.9021
1    Beli mebel             0.0979
```

Indeks kekritisan (criticality index) adalah bagian simulasi ketika aktivitas itu kritis. Hasilnya
selalu sama karena `seed` tetap; pakai `seed=None` untuk angka acak baru.

## Selesai lebih cepat dengan biaya terkecil (crashing)

```python
from plainmetrics.projects import crash

hasil = crash(rencana, target=10, unit="hari")
print(hasil.summary())
```

```text
[=] Percepatan proyek (crashing): Untuk selesai dalam 10 hari, bukan 12, kurangi Cat dinding sebanyak 1, Tata ruang sebanyak 1. Biaya tambahannya 600 (serendah mungkin).
```

Tanpa `target` Anda melihat setiap lama proyek dari normal sampai tercepat. Isi `indirect_cost=`
(biaya tidak langsung per hari) untuk mencari lama proyek dengan biaya total terendah.

## Menyesuaikan pekerjaan dengan jumlah orang (perataan sumber daya)

```python
from plainmetrics.project_control import resource_plan

hasil = resource_plan(rencana, "pekerja", limit=4, unit="hari")
print(hasil.summary())
```

```text
[!!] Pembebanan dan perataan sumber daya: Memulai semuanya sedini mungkin butuh hingga 5 pekerja sekaligus; setelah diratakan sesuai batas, puncaknya 4. Proyek butuh 13 hari (1 lebih lama daripada tanpa batas).
```

## Penyangga, bukan kelonggaran tersembunyi (rantai kritis)

```python
from plainmetrics.project_control import critical_chain

hasil = critical_chain(rencana, unit="hari")
print(hasil.summary())
```

```text
[=] Penyangga rantai kritis: Rantai kritisnya Pilih ruang -> Cat dinding -> Pasang lampu -> Tata ruang -> Pembukaan (6 hari dengan perkiraan yang dipangkas). Dengan penyangga proyek 3 hari, janji selesai adalah 9 hari, dibanding 12 hari dengan perkiraan aman biasa. 1 penyangga pengisi melindungi rantai.
```

## Apakah proyek tepat waktu dan sesuai anggaran? (nilai hasil)

Isi nilai rencana (PV) kumulatif setiap bulan sampai akhir, lalu nilai hasil (EV) dan biaya aktual
(AC) sampai sekarang.

```python
from plainmetrics.project_control import earned_value

pv = [1000, 3000, 5500, 7500, 8900]  # rencana bulan 1 sampai 5 (anggaran 8.900)
ev = [900, 2600, 4500]  # nilai pekerjaan yang sudah selesai
ac = [1000, 2900, 5000]  # biaya yang sudah keluar
hasil = earned_value(pv, ev, ac, unit="bulan")
print(hasil.summary())
```

```text
[!!] Manajemen nilai hasil (EVM): Proyek terlambat (SPI 0.818) dan melebihi anggaran (CPI 0.9). Dengan laju biaya ini proyek akan berakhir pada 9,889 dari anggaran 8,900 (VAC -989). Menurut jadwal hasil (earned schedule) proyek terlambat 0.4 bulan, menuju sekitar 5.769 bulan, bukan 5.
```

`hasil.plot()` menggambar kurva S.

## Mengurutkan risiko (daftar risiko)

```python
from plainmetrics.project_control import risk_register

risiko = pd.DataFrame(
    {
        "risiko": ["Mebel terlambat", "Kabel rusak", "Cat habis", "Ruang dipakai acara lain"],
        "probability": [3, 2, 1, 4],  # 1 (jarang) sampai 5 (hampir pasti), atau peluang seperti 0,3
        "impact": [4, 5, 2, 3],  # 1 (kecil) sampai 5 (sangat besar)
        "kerugian": [1500, 2500, 100, 800],
    }
)
hasil = risk_register(risiko, risk="risiko", cost="kerugian")
print(hasil.summary())
```

```text
[ok] Daftar risiko: 0 risiko tergolong tinggi, 3 sedang dan 1 rendah. Risiko teratas adalah Mebel terlambat (skor 12). Nilai uang harapan (EMV) semua risiko 2,070, titik awal yang wajar untuk cadangan kontinjensi.
```

`hasil.plot()` menggambar peta panas peluang-dampak.

## Memilih proyek (NPV, IRR, periode pengembalian)

```python
from plainmetrics.project_control import compare_projects

arus_kas = {"ruang belajar": [-5900, 2500, 2500, 2500], "pojok kopi": [-3000, 1000, 1500, 1500]}
hasil = compare_projects(arus_kas, rate=0.1)
print(hasil.summary())
```

```text
[ok] Pemilihan proyek: ruang belajar punya NPV tertinggi, 317 (IRR 13.0%, pengembalian 2.36 tahun). 2 dari 2 proyek ber-NPV positif.
```

## Memperkirakan biaya dari proyek terdahulu

```python
from plainmetrics.project_control import cost_estimate

lalu = pd.DataFrame(
    {"luas_m2": [40, 55, 60, 75, 90, 110, 130, 150], "biaya": [120, 150, 168, 190, 228, 262, 300, 335]}
)
hasil = cost_estimate(lalu, cost="biaya", size="luas_m2", new_size=100)
print(hasil.summary())
pm.language("en")  # kembali ke bahasa Inggris
```

```text
[=] Perkiraan biaya parametrik: Untuk ukuran 100, perkiraannya 244; rentang prediksi 80% adalah 237 sampai 251.
```

`pm.language("both")` menampilkan setiap hasil dalam dua bahasa sekaligus. Penjelasan lengkap tiap
metode ada di halaman *Understanding project scheduling and control*.
