Matriks Pengujian Validasi OCR & Citra

1. Data Uji & Variabel Gangguan (Noise)
Dalam pengujian ini, dataset terdiri dari 10 dokumen tulisan tangan ('HW001' - 'HW010') yang diuji pada 5 kondisi (total 50 citra):
1. NORMA: Kondisi standar/normal sebagai acuan dasar.
2. BURAM: Kondisi citra blur/kabur pada tulisan.
3. GELAP: Kondisi pencahayaan rendah (*low illumination*).
4. KONTRAS RENDAH: Perbedaan kontras antara tulisan dan latar belakang rendah.
5. PERSPEKTIF MIRING: Kondisi kemiringan perspektif, dengan status deteksi sudut (`sudut=YA` atau `sudut=TIDAK`) saat eksekusi.

2. Kondisi & Metode Citra yang Dibandingkan
Untuk melihat efektivitasnya, citra dievaluasi pada alur `eksperimen.py` (dengan keluaran grid perbandingan `3x4` serta perbandingan `Mentah` vs `basic` vs `lanjutan`):

-Mentah: Citra asli sebelum preprocessing lanjutan.
-Baseline (`basic`): Kolom metrik `CER_basic` dan `WER_basic` pada pengujian saat ini masih bernilai `NaN` (keluaran `hasil/basic` belum tersedia atau belum sesuai format).
-Preprocessing Lanjutan (`eksperimen.py`): Eksperimen berbagai metode peningkatan citra seperti `clahe`, `stretch`, `gamma`, dan `unsharp`.

3. Metrik Evaluasi yang Digunakan
Evaluasi menggunakan `easyocr` dan `jiwer` dengan metrik utama (semakin kecil semakin baik):

1. CER (Character Error Rate): Mengukur tingkat kesalahan pada level karakter.
2. WER (Word Error Rate): Mengukur tingkat kesalahan pada level kata.
3. Kelengkapan Ground Truth: 10 dokumen terverifikasi lengkap.
