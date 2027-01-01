# Kuesioner: dari metode ke kuesioner, dan dari jawaban ke metode

Ditambahkan di 0.5.0. Ceritanya lengkap, dari pertanyaan penelitian sampai
bab 4, ada di [Skripsi Sari](../guide/kisah-kedai-kopi.md).

```python
import plainmetrics as pm

pm.language("id")
```

## Merancang kuesioner untuk metode Anda

```python
rencana = pm.questionnaire(
    "pls_sem", "kualitas layanan, harga, kepuasan, loyalitas", target=("this coffee shop", "kedai kopi ini")
)
print(rencana)
```

Anda mendapat skala jawaban, empat contoh pernyataan per konstruk yang baru
ditulis (bukan salinan skala terbitan), sumber terbitan untuk disesuaikan dan
dikutip, ukuran sampel minimal beserta setiap aturannya, dan cara mengode
jawaban.

Nama metode boleh dalam Bahasa Indonesia: `"regresi berganda"`, `"uji t"`,
`"anova satu arah"`, `"uji validitas dan reliabilitas"`, `"regresi logistik"`.

## Menyimpan kuesioner

```python
rencana.save_word("kuesioner.docx", language="id")  # siap cetak
rencana.save_sheet("kuesioner.xlsx", language="id")  # baris untuk Google Forms, buku kode, ukuran sampel
print(rencana.apps_script(language="id"))  # skrip pembuat Google Form
```

Salin skripnya, buka https://script.google.com, buat proyek baru, tempel lalu
tekan Run. Formulir dibuat di Drive Anda sendiri dan tautannya muncul di log.

## Berlatih sebelum data asli datang

```python
latihan = rencana.practice_data()  # jawaban buatan sesuai bentuk kuesioner Anda
print(rencana.code)  # kode analisis untuk nanti
```

## Membaca hasil ekspor Google Forms

```python
bacaan = pm.read_questionnaire("jawaban.xlsx", plan=rencana)
print(bacaan)
data = bacaan.scores()  # menambah satu skor (rata-rata) per konstruk
```

Jawaban berupa kata ("Sangat setuju", "Setuju", "Netral", "4 - Setuju")
diubah menjadi angka. Kolom berisi nama, e-mail atau nomor telepon ditandai:
hapus sebelum data dibagikan.

## Membaca kuesioner Word sebelum ada jawaban

```python
bacaan = pm.read_questionnaire("kuesioner_saya.docx")
print(bacaan)
```

Beri nomor pada pertanyaan (`1.`, `2.`), tulis pilihan jawaban di bawahnya,
dan taruh pernyataan skala dalam tabel yang baris pertamanya berisi angka
jawaban (`1 2 3 4 5`) atau singkatan (`STS TS N S SS`).

## Menjalankan metode yang cocok

```python
print(bacaan.code)  # kode untuk setiap metode yang cocok
print(bacaan.which_method_code())  # pendapat kedua dari pm.which_method
```

## Ukuran sampel, dari mana angkanya

| Metode | Aturan |
|---|---|
| PLS-SEM | Metode akar kuadrat terbalik, n > (2,486 / jalur terkecil)^2 (Kock & Hadaya, 2018): 155 untuk jalur 0,2. |
| CB-SEM, CFA | Minimal 200 dan 10 responden per parameter bebas (Kline, 2016; Jackson, 2003). |
| Analisis faktor eksploratori | Minimal 100 dan 5 responden per pernyataan (Hair dkk., 2019). |
| Regresi, mediasi | Analisis daya uji seperti G*Power; aturan Green 50 + 8 x prediktor. |
| Uji t, ANOVA, korelasi | Analisis daya uji untuk efek sedang (Cohen, 1988). |
| Regresi logistik | 10 kejadian per prediktor (Peduzzi dkk., 1996). |

Undang sekitar 20% lebih banyak dari angka itu, karena sebagian tidak akan
selesai mengisi.
