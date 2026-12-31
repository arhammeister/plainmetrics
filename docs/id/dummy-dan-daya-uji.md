# Variabel dummy, uji Chow dan daya uji (ukuran sampel)

## Variabel dummy

```python
import plainmetrics as pm

pm.set_options(language="id")
df2 = pm.make_dummies(df, "wilayah", reference="Jawa")  # wilayah_Bali, wilayah_Sumatra, ...
print(pm.dummy_trap(model))  # memeriksa jebakan variabel dummy
musim = pm.seasonal_dummies(df.index)  # dummy kuartal Q2, Q3, Q4
print(pm.chow_test(df, "penjualan ~ harga + pendapatan", split=60))  # uji perubahan struktural
```

Kelompok yang tidak dimasukkan adalah **kelompok pembanding**. Koefisien tiap dummy adalah selisih
kelompok itu dengan pembanding. Memasukkan dummy untuk semua kelompok bersama konstanta adalah
**jebakan variabel dummy**; buang satu dummy untuk memperbaikinya.

## Berapa responden yang saya butuhkan?

```python
pm.power_regression(f2=0.15, power=0.80, predictors=5)  # regresi berganda, n total
pm.power_ttest(d=0.5, power=0.80)  # dua kelompok, n per kelompok
pm.power_anova(f=0.25, power=0.80, groups=3)
pm.power_correlation(r=0.3, power=0.80)
pm.power_chisq(w=0.3, power=0.80, df=1)
```

Berikan dua dari tiga hal (ukuran pengaruh, ukuran sampel, daya uji), dan plainmetrics menghitung yang
ketiga. Daya uji 80% adalah batas minimum yang umum (Cohen, 1988). Ambil ukuran pengaruh dari penelitian
sebelumnya, bukan dari hasil Anda sendiri. Angka-angka ini sudah dicocokkan dengan paket R pwr dan G*Power.
