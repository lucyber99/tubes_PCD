# TUGAS BESAR MATA KULIAH PENGOLAHAN CITRA DIGITAL

## Kelompok PCD-FGHIJKLMN
- Revolusi Al-Ghifari (123140199) — Project Lead & Computer Vision Engineer
- Afifa Aulia (123140073) — Data Engineer & Annotator
- Afrilia Dwi Amnesti (123140079) — Evaluation & QA Analyst
- Najlatika (123140078) — Application Engineer

Tugas besar mata kuliah Pengolahan Citra Digital (IF25-40410) Kelas RB, Teknik Informatika Institut Teknologi Sumatera.

Proyek ini tujuannya untuk merapikan foto catatan kuliah tulisan tangan (buram, gelap, kontras rendah, atau miring) agar lebih mudah dibaca OCR. Perbaikan dilakukan dengan metode pengolahan citra klasik (CLAHE), *contrast stretching*, *gamma correction*, *unsharp masking*, dan koreksi perspektif yang diuji menggunakan EasyOCR dan dievaluasi tingkat salah bacanya (CER dan WER) dengan JiWER, serta kami menyediakan demo sederhana berbasis Streamlit.

## Struktur Folder
- `Evaluasi/` — hasil pengujian dan analisis
- `Validasi/OCR/` — berkas validasi OCR
- `eksperimen_lanjutan/` — notebook/skrip eksperimen perbaikan citra
- `eksperimen_matlab/` — modul pendukung dan koreksi perspektif

## Cara Menjalankan
Proyek memakai Python (notebook eksperimen dijalankan di Google Colab GPU T4).

```bash
git clone [https://github.com/lucyber99/tubes_PCD.git](https://github.com/lucyber99/tubes_PCD.git)
cd tubes_PCD
pip install opencv-python easyocr jiwer streamlit
```

Buka notebook di `eksperimen_lanjutan/` untuk eksperimennya, atau jalankan aplikasi demo dengan:

```bash
streamlit run <nama_file_app>.py
```

## Tautan
- Dataset (50 foto, `HW001`–`HW010`): [Google Drive](https://drive.google.com/drive/folders/1yaxMYTwRf3_JQbWi8zCDFKOoQjd0vXKY)
- Video Demo: [YouTube](https://www.youtube.com/watch?v=AVwwKW2Fw2Q)

