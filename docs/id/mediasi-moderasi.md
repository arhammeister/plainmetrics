# Mediasi, moderasi, mediasi termoderasi dan moderasi yang dimediasi

**Mediasi** menjawab pertanyaan "bagaimana": apakah X memengaruhi Y *melalui* M? **Moderasi**
menjawab "kapan" atau "untuk siapa": apakah pengaruh X terhadap Y *bergantung pada* W? Semua model
memakai regresi biasa seperti PROCESS dari Hayes, jadi angkanya sama dengan PROCESS dan R.

## Cara memakai

```python
import pandas as pd
import plainmetrics as pm

pm.set_options(language="id")
pdem = pm.datasets.political_democracy()  # data asli 75 negara (Bollen, 1989)
z = (pdem - pdem.mean()) / pdem.std()
df = pd.DataFrame(
    {
        "industrialisasi": z[["x1", "x2", "x3"]].mean(axis=1),
        "demokrasi60": z[["y1", "y2", "y3", "y4"]].mean(axis=1),
        "demokrasi65": z[["y5", "y6", "y7", "y8"]].mean(axis=1),
    }
)

laporan = pm.mediation(df, x="industrialisasi", m="demokrasi60", y="demokrasi65")
print(laporan)
print(laporan.write_up())
```

Model lain:

```python
pm.mediation(data, x, ["m1", "m2"], y)  # mediasi paralel (model 4)
pm.mediation(data, x, ["m1", "m2"], y, serial=True)  # mediasi serial (model 6)
pm.moderation(data, x, w, y)  # moderasi (model 1)
pm.moderation(data, x, w, y, z="z", three_way=True)  # moderasi tiga arah (model 3)
pm.moderated_mediation(data, x, m, y, w, stage="a")  # mediasi termoderasi tahap pertama (model 7)
pm.moderated_mediation(data, x, m, y, w, stage="b")  # tahap kedua (model 14)
pm.moderated_mediation(data, x, m, y, w, stage="ab")  # dua tahap (model 58)
pm.mediated_moderation(data, x, w, m, y)  # moderasi yang dimediasi (model 8)
pm.process(data, x, y, m=m, w=w, model=59)  # model PROCESS dengan nomornya
```

## Membaca hasilnya

- **Pengaruh tidak langsung** (a x b) diuji dengan interval bootstrap 5000 sampel. Bila interval tidak
  memuat nol, data mendukung mediasi. Uji Sobel ditampilkan sebagai pemeriksaan kedua saja.
- Jenis mediasi disebutkan: komplementer, kompetitif, tidak langsung saja, langsung saja (Zhao dkk., 2010).
- Untuk moderasi: koefisien interaksi, tambahan R2, f2, simple slope pada persentil 16, 50 dan 84,
  dan wilayah Johnson-Neyman (`laporan.plot()`).
- **Indeks mediasi termoderasi** (Hayes, 2015): bila intervalnya tidak memuat nol, pengaruh tidak
  langsung bergantung pada moderator.
- Variabel dalam perkalian di-center pada rata-ratanya. Agar sama persis dengan tabel PROCESS di SPSS,
  pakai `center=False`.

## Batas yang perlu diingat

Angka hanya menunjukkan pola yang sesuai dengan mediasi atau moderasi. Angka tidak membuktikan bahwa M
adalah mekanismenya atau bahwa W penyebab perbedaan. Klaim sebab-akibat bergantung pada teori dan desain
penelitian Anda (Bullock, Green & Ha, 2010; Hayes, 2022). Setiap laporan plainmetrics menuliskan hal ini.
