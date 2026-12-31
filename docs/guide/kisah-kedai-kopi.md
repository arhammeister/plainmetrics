# Skripsi Sari: dari pertanyaan sampai bab 4 dengan plainmetrics

*Panduan bercerita untuk mahasiswa. Ditambahkan di 0.5.0. English:
[Sari's thesis](coffee-shop-story.md). Versi PDF dan Word:
[kisah-kedai-kopi.pdf](kisah-kedai-kopi.pdf),
[kisah-kedai-kopi.docx](kisah-kedai-kopi.docx).*

Sari adalah mahasiswi manajemen tingkat akhir. Setiap pagi ia membeli kopi
di Kopi Senja, kedai kopi kecil dekat kampus. Sebagian temannya datang setiap
hari; yang lain mencoba sekali lalu tidak kembali. Dosen pembimbingnya
berkata: "Itu skripsimu. Cari tahu apa yang membuat pelanggan loyal."

Panduan ini mengikuti Sari dari ide pertama sampai bab 4 skripsinya. Setiap
bab menunjukkan cara klik lebih dulu (menu di Colab, tanpa kode), lalu
langkah yang sama dalam kode, dan diakhiri dengan **Coba sendiri** memakai
data latihan yang sudah ada di plainmetrics.

> **Tentang data latihan.** Kopi Senja adalah kedai rekaan, begitu juga 210
> pelanggannya: `pm.datasets.load("coffee_shop")` berisi jawaban hasil
> simulasi. Pakai hanya untuk berlatih. Jangan pernah melaporkannya sebagai
> temuan nyata.

Untuk mengikuti, buka notebook baru di Google Colab lalu jalankan:

```python
# Jalankan sekali di Colab: %pip install plainmetrics
import plainmetrics as pm

pm.language("id")  # semua penjelasan dalam Bahasa Indonesia
```

---

## Bab 1. Pertanyaan dan metode

Sari menulis pertanyaannya dalam satu kalimat:

*Apakah kualitas layanan dan harga yang wajar membuat pelanggan puas, dan
apakah kepuasan membuat mereka loyal?*

Dari situ ada empat **konstruk**: gagasan yang tidak bisa diukur dengan satu
angka, sehingga setiap konstruk diukur dengan beberapa pernyataan kuesioner.

- **Kualitas layanan** dan **kewajaran harga** ada di depan (penyebab yang
  ia duga).
- **Kepuasan** ada di tengah (membawa pengaruh).
- **Loyalitas** adalah hasilnya.

Tiga hipotesisnya:

1. H1: Kualitas layanan yang lebih baik meningkatkan kepuasan.
2. H2: Harga yang lebih wajar meningkatkan kepuasan.
3. H3: Kepuasan yang lebih tinggi meningkatkan loyalitas.

Konstruk di tengah yang membawa pengaruh disebut **mediator**. Sari bertanya
kepada plainmetrics metode mana yang cocok.

**Dengan menu.** Jalankan sel di bawah. Di menu metode (langkah 3), pilih
**Bantu saya memilih metode**, isi kotaknya (hasilnya berupa penilaian,
variabelnya konstruk kuesioner, ada mediator) lalu tekan **Jalankan**.
Hasilnya menampilkan pilihan dan sarannya.

```python
# GUI
pm.gui()  # modul inti: menu metodenya berisi "Bantu saya memilih metode"
```

**Dalam kode.** Pertanyaan yang sama dalam satu baris perintah:

```python
choice = pm.which_method(
    "rating",
    latent=True,
    predictors=2,
    mediator="satisfaction",
    y="loyalty",
    x=["service_quality", "price_fairness"],
)
print(choice)
```

Jawabannya berisi pilihan A sampai D. Pilihan A (mediasi sederhana dengan
skor konstruk) disarankan untuk uji yang cepat dan jelas. Pilihan D,
**PLS-SEM**, mengukur setiap konstruk dengan pernyataannya sendiri dan
menguji semua jalur dalam satu model. Pembimbing Sari ingin model lengkap,
jadi Sari memilih PLS-SEM, dan ia juga akan mengecek mediasinya dengan
pilihan A.

> **Coba sendiri.** Jalankan `pm.which_method(ask=True)` dan jawab
> pertanyaannya untuk topik Anda. Catat pilihan yang disarankan dan
> alasannya.

---

## Bab 2. Kuesioner, ditulis dengan bantuan

Sari butuh pernyataan untuk setiap konstruk, skala jawaban, jumlah responden
dan kuesioner yang siap disebar. Ia memakai pembantu kuesioner.

**Dengan menu.** Di `pm.gui(modules=["management"])`, pilih **Rancang
kuesioner** di menu metode (tidak perlu file), pilih PLS-SEM, ketik empat
konstruk dan apa yang dinilai pelanggan ("kedai kopi ini"), lalu tekan
**Jalankan**. Rencananya muncul di bawah tombol, beserta kode untuk menyimpan
filenya.

**Dalam kode.**

```python
plan = pm.questionnaire(
    "pls_sem",
    ["service quality", "price fairness", "satisfaction", "loyalty"],
    paths={"satisfaction": ["service quality", "price fairness"], "loyalty": ["satisfaction"]},
    target=("this coffee shop", "kedai kopi ini"),
    topic=("coffee shop customers", "pelanggan kedai kopi"),
)
print(plan)
```

Rencana itu memberi tahu Sari empat hal.

1. **Skala.** Skala setuju-tidak setuju 5 poin: 1 = sangat tidak setuju
   sampai 5 = sangat setuju, sama untuk setiap pernyataan.
2. **Pernyataan.** Empat per konstruk, dalam Bahasa Indonesia dan Inggris.
   Ini contoh yang baru ditulis, bukan salinan skala yang sudah terbit. Di
   bawah setiap konstruk ada sumber terbitan untuk dibaca, disesuaikan dan
   dikutip di bab metode (untuk kualitas layanan, Parasuraman dkk., 1988).
3. **Ukuran sampel.** Minimal 155 jawaban lengkap, dari metode akar kuadrat
   terbalik (Kock & Hadaya, 2018) untuk jalur sebesar 0,2 atau lebih. Sari
   mengundang sekitar 20% lebih banyak, sekitar 190 orang, karena sebagian
   tidak akan selesai mengisi.
4. **Pengodean.** Setiap pernyataan menjadi kolom bernama kodenya (SQ1,
   SQ2, ...), berisi 1 sampai 5. Jawaban kosong dibiarkan kosong.

```python
print(plan.sample_size)
print(plan.codebook().head(6))
```

Sari menyimpan versi Word untuk dicetak dan lembar kerja untuk membuat
Google Form:

```python
plan.save_word("kuesioner.docx", language="id")
plan.save_sheet("kuesioner.xlsx", language="id")
script = plan.apps_script(language="id")
print(script[:300])
```

File Word berisi surat pengantar (anonim, sukarela), bagian tentang
responden, satu tabel per konstruk, dan halaman terakhir khusus untuk Sari
berisi buku kode dan sumber. Skrip itu membuat kuesioner yang sama sebagai
Google Form di akun Google milik Sari sendiri: ia menempelkannya di
script.google.com lalu menekan Run.

Sebelum menyebar kuesioner, Sari melakukan dua hal yang disarankan rencana:

- Ia meminta tiga dosen menilai seberapa cocok setiap pernyataan dengan
  konstruknya (validitas isi).
- Ia menguji coba kuesioner pada 30 teman sekelas dan memperbaiki satu
  pernyataan yang membingungkan.

> **Coba sendiri.** Buat rencana untuk topik Anda, misalnya
> `pm.questionnaire("regresi", "kepercayaan, harga, niat beli",
> target="toko online ini")`. Baca pernyataannya: mana yang akan Anda ubah
> agar sesuai dengan konteks Anda?

---

## Bab 3. Baca jawaban dan periksa

Dua minggu kemudian 210 pelanggan sudah mengisi Google Form. Sari mengunduh
jawabannya sebagai file Excel.

Untuk latihan, kita simpan data contoh seolah-olah itu hasil unduhan:

```python
answers = pm.datasets.load("coffee_shop")
answers.to_excel("jawaban.xlsx", index=False)
```

**Dengan menu.** Di langkah 2 (**Data Anda**), tekan **Upload / Unggah**,
pilih `jawaban.xlsx`, baca daftar kolomnya (setiap kolom, jenis jawabannya
dan sel yang kosong) lalu tekan **Sudah benar, pakai**. Setelah itu pilih
**Baca jawaban kuesioner** di menu metode dan tekan **Jalankan**.

**Dalam kode.** `pm.read_questionnaire` membaca file, mengenali jenis setiap
pertanyaan, mengelompokkan pernyataan menjadi konstruk dan menyebut metode
yang cocok. Dengan memberikan rencana, kolom dicocokkan dengan kodenya:

```python
reading = pm.read_questionnaire("jawaban.xlsx", plan=plan)
print(reading)
```

Hasilnya: 210 jawaban untuk 21 pertanyaan, yaitu 16 pernyataan skala dalam
empat konstruk, tiga pertanyaan kategori (kelompok usia, jenis kelamin,
seberapa sering), satu pertanyaan ya/tidak (kartu member) dan nomor
responden. PLS-SEM ditandai `[ok]` karena 210 lebih dari 155. CB-SEM belum,
karena untuk sebanyak ini pernyataan diperlukan sekitar 380 jawaban.

Jika file berisi kata seperti "Setuju" atau "Sangat setuju" dan bukan angka,
kata itu sudah diubah menjadi 1 sampai 5. Kolom berisi nama, alamat e-mail
atau nomor telepon akan ditandai: hapus kolom itu sebelum data dibagikan.

`reading.scores()` memberi jawaban dengan satu skor per konstruk, yaitu
rata-rata dari empat pernyataannya:

```python
data = reading.scores()
print(data[["service_quality", "price_fairness", "satisfaction", "loyalty"]].describe().round(2))
```

> **Coba sendiri.** Buka jawaban Google Forms Anda (atau file latihan)
> dengan `pm.read_questionnaire`. Metode mana yang ditandai `[ok]`, dan mana
> yang masih butuh jawaban lebih banyak?

---

## Bab 4. Jalankan analisis dan baca hasilnya

### Langkah 1: apakah skalanya reliabel?

Sebelum menguji jalur apa pun, Sari mengecek bahwa pernyataan setiap
konstruk konsisten dan bahwa konstruk-konstruk itu berbeda satu sama lain.

**Dengan menu.** Di modul manajemen, pilih **Reliabilitas dan validitas
kuesioner (alpha, CR, AVE, HTMT)**, tulis satu baris per konstruk di kotaknya
(`service_quality: SQ1, SQ2, SQ3, SQ4`, dan seterusnya) lalu tekan
**Jalankan**. Untuk model lengkap, pilih **PLS-SEM (seperti SmartPLS)**.

```python
# GUI
pm.gui(modules=["management"])
```

**Dalam kode.**

```python
check = pm.reliability(data, reading.constructs)
print(check)
```

Cara Sari membacanya:

- **Cronbach's alpha** dan **reliabilitas komposit** berada di antara 0,82
  dan 0,87 untuk setiap konstruk: di atas batas umum 0,70, jadi setiap
  kelompok pernyataan menghasilkan skor yang bisa dipakai.
- **AVE** (average variance extracted) di atas 0,50 untuk setiap konstruk:
  gagasan bersama menjelaskan setidaknya separuh dari yang diukur
  pernyataannya.
- **HTMT** di bawah 0,85 untuk setiap pasangan (tertinggi kepuasan dan
  loyalitas, 0,55): konstruk-konstruk itu mengukur gagasan yang berbeda.

### Langkah 2: model lengkap dengan PLS-SEM

```python
model = pm.pls_sem(
    data,
    measurement=reading.constructs,
    structural=plan.paths,
    bootstrap=1000,
    seed=1,
)
print(model)
```

Cara Sari membacanya:

- **Kualitas layanan -> kepuasan: 0,22**, dengan interval bootstrap 95% yang
  tidak memuat nol. H1 didukung.
- **Kewajaran harga -> kepuasan: 0,26**, juga jelas. H2 didukung.
- **Kepuasan -> loyalitas: 0,46**, jalur terkuat. H3 didukung.
- **R-kuadrat** menunjukkan seberapa besar setiap hasil dijelaskan model.
  Kualitas layanan dan harga hanya menjelaskan sebagian kecil kepuasan
  (sekitar 12%), jadi ada faktor lain: bahan untuk pembahasan.
- **Efek tidak langsung** (kualitas layanan -> kepuasan -> loyalitas, dan
  harga -> kepuasan -> loyalitas) keduanya jelas: kepuasan membawa pengaruh
  ke loyalitas.

`seed=1` membuat bootstrap memberi angka yang sama setiap kali, sehingga
pembimbing Sari bisa mengulanginya.

### Langkah 3: melihat mediasi sekali lagi

Sari mengecek satu mediasi dengan skor konstruk, seperti saran pemilih
metode:

```python
mediation = pm.analyze(data, y="loyalty", x="service_quality", mediator="satisfaction")
print(mediation)
```

Efek tidak langsung punya interval bootstrap di atas nol, dan efek langsung
kualitas layanan terhadap loyalitas tidak jelas setelah kepuasan masuk ke
model. Kedua metode bercerita sama.

> **Coba sendiri.** Ubah modelnya: tambahkan jalur langsung dari kualitas
> layanan ke loyalitas dengan
> `structural={"satisfaction": ["service_quality", "price_fairness"], "loyalty": ["satisfaction", "service_quality"]}`.
> Apakah jalur baru itu jelas? Apakah efek tidak langsungnya berubah?

---

## Bab 5. Menulis bab 4 dengan laporan Word

Bab 4 skripsi (*Hasil dan Pembahasan*) biasanya punya lima bagian.
plainmetrics memberi Sari awal untuk setiap bagian.

**1. Profil responden.** Tabel tentang siapa yang menjawab:

```python
for column in ["age_group", "gender", "frequency", "member"]:
    print(answers[column].value_counts(normalize=True).mul(100).round(1), "\n")
```

**2. Model pengukuran** (tabel reliabilitas dari bab 4, langkah 1) dan **3.
model struktural** (jalur, R-kuadrat dan efek tidak langsung dari langkah
2).

**4. Tabel hipotesis.** Satu baris per hipotesis: jalurnya, koefisiennya,
intervalnya dan "didukung" atau "tidak didukung".

**5. Pembahasan.** Arti angka-angka itu bagi Kopi Senja: kepuasan adalah
kunci loyalitas, dan layanan serta harga sama-sama meningkatkan kepuasan.

**Dengan menu.** Di bawah hasil apa pun, tekan **Buat laporan Word**.
Laporannya dalam bahasa yang dipilih di langkah 1.

**Dalam kode.** Setiap hasil bisa disimpan sebagai laporan Word: apa yang
dijalankan dan mengapa, tabel gaya APA, kalimat untuk disesuaikan,
pemeriksaan dan penjelasan dalam bahasa sehari-hari.

```python
mediation.save_word("bab4_mediasi.docx", language="id")
pm.word_report(model, "bab4_pls_sem.docx", language="id")
```

Sari menyesuaikan kalimatnya dengan kata-katanya sendiri, menambahkan
tabelnya, dan mengutip sumber yang diberikan rencana. Komentar terakhir
pembimbingnya: "Pertanyaannya jelas, metodenya jelas, ceritanya jelas. Bagus
sekali."

> **Coba sendiri.** Simpan laporan Word analisis Anda dalam Bahasa Indonesia
> (`language="id"`). Baca paragraf penulisan hasilnya: apa yang akan Anda ubah
> sebelum dimasukkan ke skripsi?

---

## Yang dipakai Sari, berurutan

| Langkah | Menu (GUI) | Kode |
|---|---|---|
| Memilih metode | Bantu saya memilih metode | `pm.which_method(...)` |
| Menulis kuesioner | Rancang kuesioner | `pm.questionnaire(...)`, `.save_word()`, `.save_sheet()`, `.apps_script()` |
| Membaca jawaban | Upload / Unggah, lalu Baca jawaban kuesioner | `pm.read_questionnaire(...)`, `.scores()` |
| Mengecek skala | Reliabilitas dan validitas kuesioner | `pm.reliability(...)` |
| Menguji model | PLS-SEM (seperti SmartPLS) | `pm.pls_sem(...)`, `pm.analyze(...)` |
| Menulis bab 4 | Buat laporan Word | `.save_word(...)`, `pm.word_report(...)` |

Berikutnya: [kuesioner dalam Bahasa Indonesia](../id/kuesioner.md).
