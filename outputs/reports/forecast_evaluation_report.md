# Laporan Evaluasi Model Forecasting Pengeluaran 7-Hari — FinMind ML

- **Tanggal Eksekusi:** 2026-11-12 11:01:30
- **Dataset Input:** `data/processed/forecast_training.csv` (Hash: `cffca298c024...`)
- **Model Terpilih:** **Linear Regression**
- **Artefak Model:** `models/expense_forecaster.joblib`
- **Artefak Metrik:** `outputs/metrics/forecast_model_comparison.csv`
- **Artefak Grafik:** `outputs/figures/forecast_vs_actual.png`

---

## 1. Ringkasan Eksekutif

Modul forecasting FinMind bertugas memprediksi total pengeluaran mahasiswa selama 7 hari ke depan (`target_expense_next_7d`) berdasarkan fitur pengeluaran harian, lag, rolling window, dan kalender.

Pengujian dilakukan menggunakan metodologi **time-based split dengan purge 7 hari** (data uji: 25 Nov – 24 Dec 2024, N=150 baris) untuk merefleksikan performa nyata pada data masa depan yang belum pernah dilihat saat pelatihan.

Hasil pengujian menetapkan **Linear Regression** sebagai model terpilih melalui metrik primer `test_rmse` yang ditetapkan sebelum pelatihan:
- **Test MAE:** 136.62 nominal (vs Baseline Naif: 165.61)
- **Test RMSE:** 166.34 nominal (vs Baseline Naif: 203.76)
- **Test WAPE:** **29.09%** (vs Baseline Naif: 35.26%)
- **Perbaikan relatif vs Baseline Naif:** **17.51%**
- **Gap generalisasi (Test - Train):** **8.96 pp**
- **Baseline terbaik:** Baseline (Student Train Mean) dengan RMSE 165.67 dan WAPE 29.12%

**Status kelayakan artefak:** `LAYAK_PROTOTIPE_V1_NILAI_TAMBAH_ML_BELUM_TERBUKTI`

**Model terpilih TIDAK mengungguli baseline terbaik.** Kriteria teknis lain lolos, tetapi klaim bahwa model lebih baik daripada rata-rata historis sederhana **tidak dapat dipertahankan**. Laporan tidak boleh menyatakan model mengungguli seluruh baseline, dan pemilihan model ML harus disertai catatan bahwa selisihnya tidak bermakna secara praktis.

---

## 2. Metodologi Pembagian Data (Time-Based Train-Test Split)

Data tidak diacak (*no shuffle*) demi mencegah kebocoran informasi masa depan (*data leakage*):
- **Masa pemanasan dibuang:** 27 hari pertama (135 baris) karena fitur rolling 28 hari belum lengkap.
- **Data Latih (Train Set):** 28 Jul 2024 s.d. 17 Nov 2024 (113 hari × 5 mahasiswa = 565 baris).
- **Zona Purge (dibuang):** 18 Nov 2024 s.d. 24 Nov 2024 (7 hari × 5 mahasiswa = 35 baris) agar tidak ada target latih yang menumpuk ke periode uji.
- **Data Uji (Test Set):** 25 Nov 2024 s.d. 24 Dec 2024 (30 hari × 5 mahasiswa = 150 baris).
- **Jeda tanpa observasi:** 8 hari.

**Kontrak fitur:** 35 fitur (33 numerik + 2 kategorikal). Kolom `student` dan `day_index` **dikeluarkan** agar model dapat melayani pengguna baru tanpa bergantung identitas dan tanpa mengekstrapolasi tren waktu absolut.

---

## 3. Tabel Perbandingan Kinerja Model dan Baseline

| Model | Tipe | Train MAE | Train RMSE | Train WAPE (%) | Test MAE | Test RMSE | Test WAPE (%) | Perbaikan vs Naif (%) | Overfitting Gap (%) | Status Kelayakan |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| Baseline (Naive 7-Day Sum) | baseline | 147.58 | 183.71 | 28.99% | 165.61 | 203.76 | 35.26% | 0.0% | 6.27% | Baseline Pembanding |
| Baseline (Global Train Mean) | baseline | 114.63 | 144.16 | 22.52% | 138.64 | 165.71 | 29.52% | 16.28% | 7.0% | Baseline Pembanding |
| Baseline (Student Train Mean) | baseline | 113.11 | 141.24 | 22.22% | 136.76 | 165.67 | 29.12% | 17.42% | 6.9% | Baseline Pembanding |
| Linear Regression | ml_candidate | 102.46 | 123.89 | 20.13% | 136.62 | 166.34 | 29.09% | 17.51% | 8.96% | Lolos Kriteria Teknis |
| Ridge Regression (L2) | ml_candidate | 102.55 | 124.24 | 20.15% | 137.72 | 169.48 | 29.32% | 16.84% | 9.18% | Lolos Kriteria Teknis |
| Lasso Regression (L1) | ml_candidate | 102.5 | 124.61 | 20.13% | 139.77 | 171.75 | 29.76% | 15.6% | 9.62% | Lolos Kriteria Teknis |
| ElasticNet | ml_candidate | 103.23 | 126.29 | 20.28% | 136.64 | 166.26 | 29.09% | 17.5% | 8.81% | Lolos Kriteria Teknis |
| Huber Regressor (Robust) | ml_candidate | 103.03 | 126.84 | 20.24% | 137.19 | 166.27 | 29.21% | 17.16% | 8.97% | Lolos Kriteria Teknis |
| Random Forest Regressor | ml_candidate | 75.07 | 91.74 | 14.75% | 144.62 | 176.33 | 30.79% | 12.68% | 16.04% | Ditolak (Overfitting Parah) |
| Gradient Boosting Regressor | ml_candidate | 80.48 | 98.15 | 15.81% | 145.68 | 174.18 | 31.02% | 12.04% | 15.21% | Ditolak (Overfitting Parah) |

---

## 4. Analisis Kesalahan Prediksi (Error Analysis)

### Kinerja per Mahasiswa pada Data Uji
| Mahasiswa | Observasi | Rata-rata Aktual | Rata-rata Prediksi | MAE | RMSE | WAPE (%) | Bias Rata-rata |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Aarav | 30 | 546.87 | 484.23 | 116.66 | 130.56 | 21.33% | 62.64 |
| Priya | 30 | 564.57 | 525.13 | 134.61 | 152.7 | 23.84% | 39.43 |
| Rohan | 30 | 322.55 | 471.9 | 179.04 | 215.91 | 55.51% | -149.36 |
| Sneha | 30 | 439.62 | 505.05 | 128.89 | 162.1 | 29.32% | -65.43 |
| Vikram | 30 | 474.91 | 417.83 | 123.87 | 158.41 | 26.08% | 57.07 |

### Temuan Kasus Ekstrem
1. **Kasus Over-Prediksi Terbesar (Rohan):** rata-rata aktual 322.55 vs rata-rata prediksi 471.90 (bias -149.36, WAPE 55.51%). Model memerlukan waktu adaptasi terhadap perubahan rezim belanja mendadak menjelang libur semester.
2. **Kasus Under-Prediksi Terbesar:** 22 Dec 2024 — Vikram dengan aktual 738.96 vs prediksi 333.92 (residual +405.04). Lonjakan transaksi diskrit tidak dapat diprediksi penuh oleh model linier berbasis rata-rata bergerak.

---

## 5. Dokumentasi Keterbatasan Dataset

1. **Ukuran Sampel Subjek Kecil:** Hanya 5 mahasiswa unik.
2. **Horizon Waktu Terbatas:** Hanya 6 bulan observasi (tidak mencakup siklus tahunan penuh).
3. **Pengeluaran Diskrit Tak Rutin:** Kategori pakaian dan medis bersifat sporadis (*lumpy spending*).
4. **Ketiadaan Fitur Kontekstual:** Tidak adanya tanggal transfer uang saku, jadwal ujian, atau hari libur nasional.
5. **Satuan Nilai Generik:** Belum terstandarisasi ke mata uang spesifik (Rupiah riil).

---

## 6. Keputusan Objektif dan Rekomendasi Operasional

### Keputusan:
**LAYAK_PROTOTIPE_V1_NILAI_TAMBAH_ML_BELUM_TERBUKTI**
- Model terpilih: **Linear Regression** (`test_rmse` = 166.34).
- Perbandingan terhadap baseline terbaik (Baseline (Student Train Mean), RMSE 165.67): selisih **+0.67** (negatif = model lebih baik).
- Nilai tambah Machine Learning: **BELUM TERBUKTI**.
- Generalisasi: gap WAPE test-train 8.96 pp.
- Telah disimpan ke `models/expense_forecaster.joblib`.

### Rekomendasi untuk Tim FinMind (API & Flutter):
1. **Sajikan Prediksi Berbasis Interval:** Tampilkan prediksi sebagai `[Prediksi - 205, Prediksi + 205]` atau rentang aman anggaran.
2. **Sediakan Fitur Koreksi Mandiri Pengguna:** Berikan opsi bagi mahasiswa untuk mengesampingkan prediksi saat menghadapi minggu khusus (misal: minggu liburan atau mudik).
3. **Pengumpulan Data Lanjutan:** Tambahkan fitur saldo tabungan dan jadwal uang saku bulanan pada rilis mendatang.
