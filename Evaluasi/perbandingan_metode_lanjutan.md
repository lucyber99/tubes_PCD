Perbandingan Metode Baseline vs Hasil Implementasi Repo

A. Ringkasan Performa per Kondisi (`eksperimen.py`)
- Kondisi NORMAL:
  i. Metode Terbaik (CER): `gamma` | CER Rata-rata: `0.460`
  ii. Rentang WER Eksperimen: `0.871` – `1.083`
  iii. Status Sudut: Mayoritas `sudut=TIDAK`
  - Catatan: `gamma` mencatat CER terendah (`0.460`), sementara WER masih berada pada rentang `0.871` – `1.083`.

- Kondisi KONTRAS RENDAH:
  i. Metode Terbaik (CER): `clahe` (seri dengan `unsharp`) | CER Rata-rata: `0.564`
  ii. Rentang WER Eksperimen: `0.871` – `1.083`
  iii. Status Sudut: `sudut=ya` pada `HW003_KONTRAS RENDAH`
  - Catatan: Pada dokumen uji, hasil lanjutan sedikit lebih tinggi dibanding mentah (`CER` `0.512` vs `0.500`, `WER` `0.965` vs `0.954`).

- Kondisi GELAP:
  i. Metode Terbaik (CER): `stretch` | CER Rata-rata: `0.590`
  ii. Rentang WER Eksperimen: `0.871` – `1.083`
  iii. Status Sudut: `sudut=ya` pada `HW003_GELAP`, `HW007_GELAP`, `HW009_GELAP`, `HW010_GELAP`
  - Catatan: `stretch` memberikan CER terbaik (`0.590`) dan dokumen uji membaik dibanding citra mentah.

- Kondisi PERSPEKTIF MIRING:
  i. Metode Terbaik (CER): `clahe` | CER Rata-rata: `0.710`
  ii. Rentang WER Eksperimen: `0.871` – `1.083`
  iii. Status Sudut: Mayoritas `sudut=TIDAK`
  - Catatan: `clahe` mencatat CER terendah (`0.710`) dan dokumen uji membaik dibanding mentah, meski deteksi sudut masih jarang muncul.

- Kondisi BURAM:
  i. Metode Terbaik (CER): `clahe` | CER Rata-rata: `0.816`
  ii. Rentang WER Eksperimen: `0.871` – `1.083`
  iii. Status Sudut: Mayoritas `sudut=TIDAK`
  - Catatan: `clahe` unggul dibanding metode lain pada kondisi buram (`0.816`), namun tingkat error tetap tinggi akibat blur.

B. Ringkasan Perbandingan Baseline vs Implementasi Repo
- Baseline (`hasil/basic`): `CER_basic` dan `WER_basic` masih `NaN` pada hasil dokumen uji saat ini sehingga belum dapat dibandingkan langsung dengan metrik `basic`.
- Implementasi Repo (`eksperimen.py`): Pada dokumen uji, `CER_lanjutan` dan `WER_lanjutan` membaik dibanding citra mentah pada `NORMAL`, `GELAP`, `BURAM`, dan `PERSPEKTIF MIRING`, tetapi sedikit naik pada `KONTRAS RENDAH` (`CER` `0.512` vs `0.500`, `WER` `0.965` vs `0.954`).
  
