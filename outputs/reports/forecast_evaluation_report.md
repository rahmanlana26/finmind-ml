# Laporan Evaluasi Model Forecasting Pengeluaran 7-Hari - FinMind ML

- **Tanggal Eksekusi:** 2026-12-01 19:56:06
- **Dataset Input:** `data/raw/expenses_idr_synthetic.csv` (Hash: `50ec8d38e81e...`)
- **Model Terpilih:** **Random Forest Regressor**
- **Artefak Model:** `models/expense_forecaster.joblib`
- **Artefak Metrik:** `outputs/metrics/forecast_model_comparison.csv`
- **Artefak Grafik:** `outputs/figures/forecast_vs_actual.png`

---

## 1. Ringkasan Eksekutif

Modul forecasting FinMind bertugas memprediksi total pengeluaran mahasiswa selama 7 hari ke depan (`target_expense_next_7d`) berdasarkan fitur pengeluaran harian, lag, rolling window, dan kalender.

Pengujian dilakukan menggunakan metodologi **time-based split dengan purge 7 hari** (data uji: 05 Nov - 24 Dec 2025, N=1500 baris) untuk merefleksikan performa nyata pada data masa depan yang belum pernah dilihat saat pelatihan.

Hasil pengujian menetapkan **Random Forest Regressor** sebagai model terpilih melalui metrik primer `val_rmse` yang ditetapkan sebelum pelatihan:
- **Test MAE:** 84815.43 nominal (vs Baseline Naif: 166148.00)
- **Test RMSE:** 108462.29 nominal (vs Baseline Naif: 211733.30)
- **Test WAPE:** **18.62%** (vs Baseline Naif: 36.48%)
- **Perbaikan relatif vs Baseline Naif:** **48.95%**
- **Gap generalisasi (Test - Train):** **0.46 pp**
- **Baseline terbaik:** Baseline (Student Train Mean) dengan RMSE 132485.55 dan WAPE 23.22%

**Status kelayakan artefak:** `LAYAK_PROTOTIPE_V1`

**Model terpilih mengungguli baseline terbaik.** Nilai tambah Machine Learning terbukti pada periode uji.

---

## 2. Metodologi Pembagian Data (Time-Based Train / Validation / Test)

Data tidak diacak (*no shuffle*) demi mencegah kebocoran informasi masa depan (*data leakage*):
- **Masa pemanasan dibuang:** 27 hari pertama (810 baris) karena fitur rolling 28 hari belum lengkap.
- **Data Latih (Train):** 28 Jan 2025 s.d. 01 Sep 2025 (217 hari x 30 mahasiswa = 6510 baris) - melatih model.
- **Purge 1 (dibuang):** 02 Sep 2025 s.d. 08 Sep 2025 (7 hari x 30 mahasiswa = 210 baris) agar target latih tidak menembus periode validasi.
- **Data Validasi (Validation):** 09 Sep 2025 s.d. 28 Oct 2025 (50 hari x 30 mahasiswa = 1500 baris) - memilih konfigurasi model.
- **Purge 2 (dibuang):** 29 Oct 2025 s.d. 04 Nov 2025 (7 hari x 30 mahasiswa = 210 baris) agar target validasi tidak menembus periode uji.
- **Data Uji (Test):** 05 Nov 2025 s.d. 24 Dec 2025 (50 hari x 30 mahasiswa = 1500 baris) - dipakai sekali untuk laporan akhir.
- **Ringkasan split tersimpan:** `outputs/splits/idr_split_summary.json` (versi 1.0).

**Kontrak fitur:** 35 fitur (33 numerik + 2 kategorikal). Kolom `student` dan `day_index` **dikeluarkan** agar model dapat melayani pengguna baru tanpa bergantung identitas dan tanpa mengekstrapolasi tren waktu absolut.

---

## 3. Tabel Perbandingan Kinerja Model dan Baseline

| Model | Tipe | Train MAE | Train RMSE | Train WAPE (%) | Val MAE | Val RMSE | Val WAPE (%) | Test MAE | Test RMSE | Test WAPE (%) | Perbaikan vs Naif (%) | Overfitting Gap (%) | Status Kelayakan |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| Baseline (Naive 7-Day Sum) | baseline | 166338.86 | 212957.77 | 35.69% | 143942.67 | 184945.52 | 31.93% | 166148.0 | 211733.3 | 36.48% | 0.0% | 0.79% | Baseline Pembanding |
| Baseline (Global Train Mean) | baseline | 120368.69 | 149834.05 | 25.83% | 109271.89 | 136251.4 | 24.24% | 111339.49 | 139237.28 | 24.44% | 32.99% | -1.38% | Baseline Pembanding |
| Baseline (Student Train Mean) | baseline | 113597.23 | 141375.11 | 24.37% | 103984.32 | 130037.55 | 23.07% | 105789.02 | 132485.55 | 23.22% | 36.33% | -1.15% | Baseline Pembanding |
| Linear Regression | ml_candidate | 105379.68 | 133789.82 | 22.61% | 155924.38 | 181446.26 | 34.59% | 162213.45 | 185757.41 | 35.61% | 2.37% | 13.0% | Ditolak (Overfitting Parah) |
| Ridge Regression (L2) | ml_candidate | 105565.82 | 133929.92 | 22.65% | 139779.44 | 163899.51 | 31.01% | 133816.47 | 157464.72 | 29.38% | 19.46% | 6.73% | Lolos Kriteria Teknis |
| Lasso Regression (L1) | ml_candidate | 105380.36 | 133789.84 | 22.61% | 155798.7 | 181297.45 | 34.57% | 161893.79 | 185430.36 | 35.54% | 2.56% | 12.93% | Ditolak (Overfitting Parah) |
| ElasticNet | ml_candidate | 107753.19 | 135775.44 | 23.12% | 107161.29 | 131253.11 | 23.77% | 106418.92 | 133492.7 | 23.36% | 35.95% | 0.24% | Lolos Kriteria Teknis |
| Huber Regressor (Robust) | ml_candidate | 116572.31 | 149780.49 | 25.01% | 104960.14 | 134043.87 | 23.29% | 107014.25 | 137965.11 | 23.49% | 35.59% | -1.52% | Lolos Kriteria Teknis |
| Random Forest Regressor | ml_candidate | 84645.65 | 109550.02 | 18.16% | 89780.98 | 113795.36 | 19.92% | 84815.43 | 108462.29 | 18.62% | 48.95% | 0.46% | Lolos Kriteria Teknis |
| Gradient Boosting Regressor | ml_candidate | 88629.44 | 114405.81 | 19.02% | 91622.28 | 115444.78 | 20.33% | 88237.03 | 112741.65 | 19.37% | 46.89% | 0.36% | Lolos Kriteria Teknis |

---

## 4. Analisis Kesalahan Prediksi (Error Analysis)

### Kinerja per Mahasiswa pada Data Uji
| Mahasiswa | Observasi | Rata-rata Aktual | Rata-rata Prediksi | MAE | RMSE | WAPE (%) | Bias Rata-rata |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| SYNTH_001 | 50 | 416900.0 | 429618.82 | 99798.58 | 119338.38 | 23.94% | -12718.82 |
| SYNTH_002 | 50 | 411980.0 | 421346.94 | 57493.48 | 68731.71 | 13.96% | -9366.94 |
| SYNTH_003 | 50 | 482320.0 | 481410.87 | 62796.85 | 84420.94 | 13.02% | 909.13 |
| SYNTH_004 | 50 | 351480.0 | 401174.02 | 76371.68 | 89218.77 | 21.73% | -49694.02 |
| SYNTH_005 | 50 | 466780.0 | 478375.53 | 95704.06 | 113414.29 | 20.5% | -11595.53 |
| SYNTH_006 | 50 | 466360.0 | 469877.79 | 63370.76 | 74107.06 | 13.59% | -3517.79 |
| SYNTH_007 | 50 | 498860.0 | 445067.36 | 103127.84 | 133252.64 | 20.67% | 53792.64 |
| SYNTH_008 | 50 | 484320.0 | 433770.99 | 77293.18 | 97056.21 | 15.96% | 50549.01 |
| SYNTH_009 | 50 | 380420.0 | 428250.71 | 69935.32 | 92575.37 | 18.38% | -47830.71 |
| SYNTH_010 | 50 | 503340.0 | 428139.72 | 96208.61 | 130149.81 | 19.11% | 75200.28 |
| SYNTH_011 | 50 | 494480.0 | 452520.49 | 97081.48 | 124974.27 | 19.63% | 41959.51 |
| SYNTH_012 | 50 | 361380.0 | 418695.27 | 86056.51 | 96049.61 | 23.81% | -57315.27 |
| SYNTH_013 | 50 | 458780.0 | 469091.22 | 77011.87 | 97071.59 | 16.79% | -10311.22 |
| SYNTH_014 | 50 | 427640.0 | 455831.16 | 47831.66 | 64510.69 | 11.19% | -28191.16 |
| SYNTH_015 | 50 | 559060.0 | 493613.64 | 91286.87 | 116204.93 | 16.33% | 65446.36 |
| SYNTH_016 | 50 | 525440.0 | 492981.92 | 91916.53 | 130355.21 | 17.49% | 32458.08 |
| SYNTH_017 | 50 | 443680.0 | 428679.1 | 100405.42 | 113515.53 | 22.63% | 15000.9 |
| SYNTH_018 | 50 | 383720.0 | 444301.21 | 78370.05 | 100278.13 | 20.42% | -60581.21 |
| SYNTH_019 | 50 | 381360.0 | 435882.29 | 65810.61 | 89289.06 | 17.26% | -54522.29 |
| SYNTH_020 | 50 | 541260.0 | 492571.06 | 113846.0 | 149668.16 | 21.03% | 48688.94 |
| SYNTH_021 | 50 | 437600.0 | 433228.89 | 76512.65 | 97239.77 | 17.48% | 4371.11 |
| SYNTH_022 | 50 | 419600.0 | 422512.39 | 79806.73 | 99815.4 | 19.02% | -2912.39 |
| SYNTH_023 | 50 | 604520.0 | 494572.57 | 112356.1 | 138952.15 | 18.59% | 109947.43 |
| SYNTH_024 | 50 | 482520.0 | 492528.86 | 65047.29 | 82877.78 | 13.48% | -10008.86 |
| SYNTH_025 | 50 | 464660.0 | 435530.16 | 78574.3 | 107686.1 | 16.91% | 29129.84 |
| SYNTH_026 | 50 | 394140.0 | 417879.56 | 79964.15 | 95613.36 | 20.29% | -23739.56 |
| SYNTH_027 | 50 | 471400.0 | 434567.78 | 93678.52 | 120693.51 | 19.87% | 36832.22 |
| SYNTH_028 | 50 | 466720.0 | 499707.9 | 101141.58 | 120287.88 | 21.67% | -32987.9 |
| SYNTH_029 | 50 | 448140.0 | 465263.1 | 93035.68 | 113667.63 | 20.76% | -17123.1 |
| SYNTH_030 | 50 | 436200.0 | 443212.42 | 112628.46 | 131531.16 | 25.82% | -7012.42 |

### Temuan Kasus Ekstrem
1. **Kasus Over-Prediksi Terbesar (SYNTH_018):** rata-rata aktual 383720.00 vs rata-rata prediksi 444301.21 (bias -60581.21, WAPE 20.42%). Model memerlukan waktu adaptasi terhadap perubahan rezim belanja mendadak menjelang libur semester.
2. **Kasus Under-Prediksi Terbesar:** 04 Dec 2025 - SYNTH_007 dengan aktual 779000.00 vs prediksi 401699.37 (residual +377300.63). Lonjakan transaksi diskrit tidak dapat diprediksi penuh oleh model linier berbasis rata-rata bergerak.

---

## 5. Dokumentasi Keterbatasan Dataset

1. **Ukuran Sampel Subjek Kecil:** Hanya 30 mahasiswa unik.
2. **Horizon Waktu Terbatas:** Hanya 331 hari acuan setelah warmup (Jan 2025 s.d. Dec 2025), satu siklus tahunan; dinamika lintas tahun belum terwakili.
3. **Pengeluaran Diskrit Tak Rutin:** Kategori pakaian dan medis bersifat sporadis (*lumpy spending*).
4. **Ketiadaan Fitur Kontekstual:** Tidak adanya tanggal transfer uang saku, jadwal ujian, atau hari libur nasional.
5. **Satuan Nilai Generik:** Nilai dinyatakan dalam satuan nominal; dataset IDR memakai skala rupiah untuk latihan, tetapi bukan data transaksi nyata.

---

## 6. Keputusan Objektif dan Rekomendasi Operasional

### Keputusan:
**LAYAK_PROTOTIPE_V1**
- Model terpilih: **Random Forest Regressor** (`val_rmse` = 108462.29).
- Perbandingan terhadap baseline terbaik (Baseline (Student Train Mean), RMSE 132485.55): selisih **-24023.26** (negatif = model lebih baik).
- Nilai tambah Machine Learning: **TERBUKTI**.
- Generalisasi: gap WAPE test-train 0.46 pp.
- Telah disimpan ke `models/expense_forecaster.joblib`.

### Rekomendasi untuk Tim FinMind (API & Flutter):
1. **Sajikan Prediksi Berbasis Interval:** Tampilkan prediksi sebagai `[Prediksi - 127223, Prediksi + 127223]` atau rentang aman anggaran.
2. **Sediakan Fitur Koreksi Mandiri Pengguna:** Berikan opsi bagi mahasiswa untuk mengesampingkan prediksi saat menghadapi minggu khusus (misal: minggu liburan atau mudik).
3. **Pengumpulan Data Lanjutan:** Tambahkan fitur saldo tabungan dan jadwal uang saku bulanan pada rilis mendatang.
