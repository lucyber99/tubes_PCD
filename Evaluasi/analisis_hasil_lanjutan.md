Analisis Hasil Pengujian & Alasan Berhasil/Gagal

1. Kenapa Metode Bisa Berhasil?
- Penyesuaian Kontras & Kecerahan per Kondisi: Metode `gamma` pada `NORMAL` (`0.460`), `stretch` pada `GELAP` (`0.590`), serta `clahe` pada `KONTRAS RENDAH` (`0.564`, seri dengan `unsharp`), `PERSPEKTIF MIRING` (`0.710`), dan `BURAM` (`0.816`) membantu memperjelas tampilan tulisan sehingga CER lebih rendah dibanding opsi lain pada tiap kondisi.
- Perbaikan pada Mayoritas Kondisi Dokumen Uji: Hasil preprocessing lanjutan pada dokumen uji lebih baik dibanding citra mentah pada 4 kondisi (`NORMAL`, `GELAP`, `BURAM`, dan `PERSPEKTIF MIRING`).
- Eksekusi & Ground Truth Lengkap: Seluruh 50 citra berjalan di GPU dengan 10 ground truth lengkap (`belum ada txt: []`) serta menghasilkan visualisasi grid `3x4` (`perbandingan_<nama>.png`).

2. Kenapa Metode Bisa Gagal atau Kurang Optimal?
- Nilai `NaN` pada Baseline (`CER_basic` & `WER_basic`):** Keluaran `hasil/basic` belum tersedia atau belum sesuai format pada dokumen uji sehingga perbandingan terhadap baseline basic belum terbaca.
- Deteksi Sudut Perspektif Sering `TIDAK`: Koreksi perspektif tidak terpicu pada sebagian besar citra (termasuk banyak sampel `PERSPEKTIF MIRING`), sehingga kemiringan belum diperbaiki sebelum OCR.
- Sedikit Kenaikan Error pada `KONTRAS RENDAH` Uji: Nilai `CER_lanjutan` (`0.512` vs `0.500`) dan `WER_lanjutan` (`0.965` vs `0.954`) yang sedikit lebih tinggi dibanding mentah menunjukkan peningkatan kontras dapat ikut memunculkan gangguan/noise.
- WER Masih Tinggi (`0.871` – `1.083`): Pengenalan tulisan tangan oleh EasyOCR pada tingkat kata penuh masih mengalami banyak kesalahan sehingga nilai WER tetap tinggi meskipun sebagian karakter mulai terbaca.
