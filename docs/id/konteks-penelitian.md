# Konteks penelitian: bidang, tema dan peran variabel

Angka yang sama bisa berarti berbeda di bidang yang berbeda. Korelasi 0,20 sudah lazim dan cukup kuat
di manajemen dan psikologi, sedangkan kenaikan 0,10 simpangan baku sudah termasuk berhasil untuk program
pendidikan. Sebutkan bidang Anda dan peran tiap variabel, lalu plainmetrics menilai ukuran pengaruh
sesuai bidang Anda dan memberi saran analisis yang cocok.

```python
import plainmetrics as pm

pm.set_options(language="id")
ctx = pm.context(
    "manajemen",
    theme="pelatihan dan kinerja karyawan",
    outcome="kinerja",
    predictors=["pelatihan"],
    mediators=["keterampilan"],
    moderators=["pengalaman"],
    controls=["usia", "masa_kerja"],
)
print(ctx)
print(pm.explain(model, context=ctx))
print(pm.advise(model, context=ctx))
```

Bidang yang dikenal: manajemen, pemasaran, ekonomi, keuangan (termasuk akuntansi dan perbankan),
psikologi, pendidikan, kesehatan, atau umum.

Yang disesuaikan:

- **Ukuran pengaruh**: r parsial dan f2 tiap prediktor dinilai terhadap patokan bidang Anda.
- **Peran variabel**: peringatan bila mediator masuk regresi sebagai prediktor biasa, moderator tanpa
  suku interaksi, atau variabel terikat berbeda dari rencana. Koefisien variabel kontrol tidak untuk
  ditafsirkan, dan tumpang tindih antarkontrol tidak perlu diperbaiki.
- **Saran analisis berikutnya** beserta kodenya, misalnya `pm.mediation(...)`, `pm.moderation(...)`
  atau `pm.reliability(...)` untuk data survei.
