# Mengubah log mesin dan ekspor berantakan menjadi tabel rapi

*Baru di 0.5.0.* Semua contoh log yang disebut di sini **sintetis** (dibuat untuk latihan) dan ikut
terpasang di `plainmetrics/data/logs/`. Coba juga dengan log Anda sendiri.

```python
import plainmetrics as pm

log = pm.read_log("mesin3.csv")  # mencetak "Yang saya baca": kolom, rentang waktu, masalah
log.confirm()  # konfirmasi; analisis menunggu langkah ini
print(log.summary())  # waktu henti, kode kejadian, tren, langkah berikutnya
log.save_word("laporan_mesin3.docx", language="id")
log.save_recipe("resep_mesin3.json")  # simpan pengaturan baca untuk mesin ini
```

## Jika ada yang salah terbaca

```python
pm.read_log("m.csv", delimiter=";", skip_rows=3)
pm.read_log("m.csv", time=["tanggal", "jam"], day_first=True)
pm.read_log("m.csv", timezone="Asia/Jakarta")  # WIB; WITA: Asia/Makassar; WIT: Asia/Jayapura
pm.read_log("m.csv", status="kode_alarm", source="mesin")
pm.read_log("m.csv", limits={"suhu": [0, 150]})
pm.read_log("m.csv", recipe="resep_mesin3.json")
```

## Analisis khusus log

```python
print(log.downtime())  # jam jalan/berhenti, jumlah henti, ketersediaan, MTBF, MTTR
log.downtime(stop=["E01", "E02"])  # sebutkan kode henti
log.events()  # kode kejadian dari yang paling sering (Pareto)
log.trends()  # tren Mann-Kendall dan nilai janggal per pembacaan
log.durations(start="E01", end="RUN")  # menit dari tiap E01 ke RUN berikutnya
```

Ketersediaan = waktu jalan / (jalan + berhenti) = MTBF / (MTBF + MTTR).

## WhatsApp dan Google Forms

```python
chat = pm.read_whatsapp("Chat WhatsApp dengan Lini 3.zip")
bacaan = pm.whatsapp_readings(chat)  # "suhu: 75 C" menjadi pembacaan rapi
jawaban = pm.read_google_form("responses.csv")
```

Halaman hasil pindai dan tulisan tangan (gambar) belum bisa dibaca; direncanakan di 0.6.0.
