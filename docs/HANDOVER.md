# Serah Terima — Modul Forecasting FinMind ML

Dokumen ini merangkum keadaan modul forecasting pada commit terakhir, cara
memverifikasinya, batasan yang diketahui, dan pekerjaan yang sengaja belum
dikerjakan. Pembaca sasaran: anggota tim berikutnya yang harus menjalankan,
merawat, atau melanjutkan modul ini tanpa bertanya ke penulisnya.

## 1. Ringkasan

Model forecasting sudah dapat dipakai **tanpa notebook**. Tiga jalur tersedia:

| Kebutuhan | Cara pakai |
| --- | --- |
| Prediksi cepat dari terminal | `python scripts/predict_forecast.py` |
| Prediksi dari kode Python | `from finmind_ml import preprocessing, forecasting` |
| Membangun ulang artefak | jalankan notebook 04 (lihat §3) |

Rantai pemakaiannya: `data/raw/expenses.csv` → `finmind_ml.preprocessing` →
`finmind_ml.forecasting` + `models/expense_forecaster.joblib` → CSV prediksi.

**Hasil ilmiah yang harus dibaca apa adanya.** Model terpilih Linear Regression
dengan Test RMSE **166.34**, MAE **136.62**, dan WAPE **29.09%**. Baseline
terbaik (Student Train Mean) mencapai RMSE **165.67**, sehingga
`ml_beats_baseline: false` dan status artefak
`LAYAK_PROTOTIPE_V1_NILAI_TAMBAH_ML_BELUM_TERBUKTI`. Artinya: pipeline benar dan
prediksi boleh dipakai sebagai estimasi anggaran berinterval ±205 nominal, tetapi
**tidak boleh dipromosikan** sebagai model yang mengungguli baseline.

## 2. Verifikasi dalam lima menit

Jalankan dari akar repo, di dalam `.venv/` yang aktif:

| Perintah | Hasil yang diharapkan |
| --- | --- |
| `python scripts/verify_pipeline_parity.py` | `29 lulus / 0 gagal`, selisih nilai `0.000e+00` |
| `python scripts/verify_determinism.py` | `9 lulus / 0 gagal` (beberapa detik) |
| `python scripts/verify_determinism.py --full` | `12 lulus / 0 gagal` (sekitar satu menit) |
| `python scripts/predict_forecast.py` | tabel 5 prediksi, status kelayakan tercetak, exit `0` |

Kode keluar kedua skrip verifikasi: `0` bila seluruh pemeriksaan lulus, `1` bila
ada yang gagal. Skrip prediksi memakai kode `0`–`3` (lihat §5.4).

## 3. Membangun ulang dari nol

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Langkah 1 - praproses: data/raw/expenses.csv -> data/processed/expenses_daily_*.csv
jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing/03_prepare_daily_features.ipynb

# Langkah 2 - dataset forecasting: expenses_daily_features.csv -> forecast_training.csv
jupyter nbconvert --to notebook --execute --inplace notebooks/04_forecasting/01_build_forecast_dataset.ipynb

# Langkah 3 - notebook pelatihan: dibangun ulang dari generator, lalu dieksekusi
python build_forecasting_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/04_forecasting/02_train_evaluate_forecaster.ipynb

# Langkah 4 - verifikasi
python scripts/verify_pipeline_parity.py
python scripts/verify_determinism.py --full
```

Urutan itu wajib: notebook 02 memakai `forecast_training.csv` yang dibuat
notebook 01, dan notebook 01 memakai `expenses_daily_features.csv` yang dibuat
notebook 03. Notebook `01_validate_expenses_dataset.ipynb` dan seluruh notebook
`03_clustering/` tidak diperlukan untuk rantai forecasting.

`notebooks/04_forecasting/02_train_evaluate_forecaster.ipynb` **dihasilkan** oleh
`build_forecasting_notebook.py`. Jangan menyunting berkas `.ipynb` itu langsung —
ubah generatornya lalu bangun ulang, agar isi notebook dan generator tidak
menyimpang. Notebook 01/02/03 tidak punya generator dan disunting sebagai
notebook biasa.

Waktu pelatihan dapat dipin lewat `FINMIND_TRAINED_AT` (ISO-8601) agar artefak
byte-identik antar eksekusi; lihat bagian "Reproduksibilitas dan Determinisme"
pada `README.md`.

## 4. Peta artefak

| Artefak | Dihasilkan oleh | Dipakai oleh | Dilacak git? |
| --- | --- | --- | --- |
| `data/raw/expenses.csv` | sumber manual (privat) | seluruh rantai | tidak (`.gitignore`) |
| `data/processed/expenses_daily_features.csv` | notebook `03_prepare_daily_features` | notebook `01_build_forecast_dataset` | tidak |
| `data/processed/forecast_training.csv` | notebook `01_build_forecast_dataset` | notebook `02_train_evaluate_forecaster` | tidak |
| `models/expense_forecaster.joblib` | notebook `02_train_evaluate_forecaster` | `finmind_ml.forecasting`, CLI | ya |
| `models/forecast_metadata.json` | notebook `02_train_evaluate_forecaster` | `finmind_ml.forecasting`, CLI | ya |
| `outputs/metrics/forecast_model_comparison.csv` | notebook `02_train_evaluate_forecaster` | laporan, dokumentasi | tidak |
| `outputs/figures/forecast_vs_actual.png` | notebook `02_train_evaluate_forecaster` | laporan | tidak |
| `outputs/reports/forecast_evaluation_report.md` | notebook `02_train_evaluate_forecaster` | laporan | ya |
| `outputs/metrics/forecast_inference_example.csv` | `scripts/predict_forecast.py` | contoh keluaran di dokumentasi | ya (sengaja dikecualikan dari `.gitignore`) |

Artefak yang dilacak git hanya berkas model, laporan evaluasi, dan satu contoh
keluaran inferensi. Sisanya selalu dapat dibangun ulang dari `data/raw/expenses.csv`.

**Jangan menyunting artefak secara manual.** `expense_forecaster.joblib`,
`forecast_metadata.json`, dan CSV/PNG hasil notebook adalah keluaran program.
`finmind_ml.forecasting.load_metadata` memeriksa ulang sidik jari kolom fitur,
versi praproses, dan batas histori, lalu menolak metadata yang disunting tangan.

## 5. Kontrak teknis

### 5.1 Data dan pemisahan

- Sumber: 1.816 transaksi, 5 mahasiswa, 1 Juli – 31 Desember 2024.
- Dataset fitur: 920 baris (184 hari × 5 mahasiswa), 38 kolom.
- Dataset latih model: 885 baris; 27 hari pertama dibuang sebagai *warmup*
  jendela 28 hari, menyisakan 750 baris analisis.
- Pemisahan berbasis waktu: **565 baris latih** (2024-07-28 s.d. 2024-11-17),
  **35 baris purge** (2024-11-18 s.d. 2024-11-24), **150 baris uji**
  (2024-11-25 s.d. 2024-12-24).
- Purge 7 hari mencegah kebocoran target 7 hari ke data latih.

### 5.2 Kontrak fitur

- 35 kolom fitur, tanpa `student`, `day_index`, `date`, dan
  `target_expense_next_7d` (identitas dan tren waktu absolut sengaja dikeluarkan
  agar model dapat melayani mahasiswa baru).
- Urutan kolom adalah bagian dari kontrak: metadata menyimpan
  `feature_columns_sha256`, dan `validate_feature_frame` menolak urutan yang
  berbeda.
- Riwayat minimum **28 hari** (`warmup_days` 27 + 1). Di bawah itu fitur jendela
  28 hari masih kosong, sehingga prediksi ditolak, bukan diisi nilai imputasi.

### 5.3 Metrik dan ambang

| Butir | Nilai |
| --- | --- |
| Metrik seleksi | Test RMSE (ditetapkan sebelum pelatihan) |
| Model terpilih | Linear Regression |
| Test RMSE / MAE / WAPE | 166.34 / 136.62 / 29.09% |
| Baseline terbaik | Baseline (Student Train Mean), RMSE 165.67 |
| `ml_beats_baseline` | `false` |
| Kriteria kelayakan lolos | 4 dari 5 |
| Status | `LAYAK_PROTOTIPE_V1_NILAI_TAMBAH_ML_BELUM_TERBUKTI` |
| Toleransi tampilan | 1,5 × MAE ≈ ±205 nominal (bukan interval kepercayaan) |
| Baseline rata-rata global | 509.07 nominal (dipakai `--method baseline_global_mean`) |

### 5.4 Kode keluar CLI

| Kode | Arti |
| --- | --- |
| `0` | seluruh prediksi berhasil |
| `1` | kesalahan lain (artefak/metadata hilang, error tak terduga) |
| `2` | input transaksi tidak valid (berkas hilang, kolom/nilai salah, `--as-of` tidak valid) |
| `3` | riwayat belum cukup (< 28 hari); baris ditulis dengan status `INSUFFICIENT_HISTORY` dan prediksi `NaN` |

## 6. Status pekerjaan

| # | Tahap | Status | Bukti |
| --- | --- | --- | --- |
| T0 | Protokol seleksi ditetapkan sebelum pelatihan | selesai | Bagian 0 notebook 02 (metrik primer, aturan tie-break, kedudukan baseline) |
| T1 | Pemisahan data berbasis waktu + purge 7 hari | selesai | 565 / 35 / 150 baris; `purge_df` tercetak di notebook |
| T2 | Baseline pembanding (naif, global mean, student mean) | selesai | `forecast_model_comparison.csv` |
| T3 | Verdict kelayakan objektif | selesai | 4 dari 5 kriteria; `ml_beats_baseline: false` |
| T4 | Validasi *walk-forward* / backtest bergulir | **belum** | sengaja ditunda, lihat §8 |
| T5 | Produktivisasi modul `src/finmind_ml/` | selesai | `verify_pipeline_parity.py` 29/29, selisih `0.000e+00` |
| T6 | CLI + metadata inferensi | selesai | `predict_forecast.py`, exit `0`–`3` teruji semua jalur |
| T7 | Determinisme dan reproduksibilitas | selesai | `verify_determinism.py` 9/9 (cepat) dan 12/12 (`--full`) |
| T8 | Serah terima dan dokumentasi | selesai | `README.md` + dokumen ini |
| T9 | Bukti kesesuaian + commit | selesai | commit `117c960` pada `main` |

Nomor tahap di atas adalah penomoran kerja internal, bukan kutipan dokumen
spesifikasi resmi. Isinya yang penting: T0–T3 (ilmiah), T5–T9 (produktivisasi)
selesai; **T4 satu-satunya tahap yang belum dikerjakan**.

## 7. Batasan yang diketahui

1. **Nilai tambah ML belum terbukti.** RMSE 166.34 vs baseline 165.67. Selisih
   +0.67 nominal tidak bermakna pada 150 baris uji. Jangan menuliskan klaim
   sebaliknya di laporan, slide, atau abstrak.
2. **Sampel sangat kecil.** 5 mahasiswa × 6 bulan. Satu mahasiswa setara 20%
   data uji, sehingga metrik agregat mudah bergeser bila komposisi berubah.
3. **Toleransi bukan interval kepercayaan.** `lower_bound`/`upper_bound` adalah
   `1,5 × MAE` data uji. Tidak ada asumsi distribusi di baliknya.
4. **Pengeluaran bersifat *lumpy*.** Lonjakan satu kali (mis. biaya medis) dapat
   membuat error satu periode jauh di atas MAE.
5. **Belum ada fitur kontekstual.** Tanggal uang saku, jadwal ujian, dan hari
   libur tidak tersedia, padahal ketiganya kemungkinan besar menjelaskan lonjakan.
6. **Kalender di luar rentang latih dinolkan.** `OneHotEncoder(handle_unknown="ignore")`
   membuat efek bulan yang belum pernah dilihat saat latihan menjadi nol. CLI
   mencetak `[CATATAN]` bila ini terjadi; jangan dianggap galat.
7. **Hanya satu jendela evaluasi.** Tanpa T4, performa hanya terukur pada
   November–Desember 2024. Klaim generalisasi lintas periode belum didukung.
8. **Determinisme bergantung pada bentuk input.** Perbedaan digit terakhir float
   (~`1e-11` nominal) muncul antara prediksi satu baris dan banyak baris karena
   jalur matriks BLAS. Tidak berpengaruh pada keluaran `0,01`.
9. **Artefak memuat waktu pelatihan.** Tanpa `FINMIND_TRAINED_AT`, dua eksekusi
   menghasilkan `joblib`, metadata, dan laporan yang berbeda pada baris waktu.
   Ini disengaja sebagai jejak asal-usul, bukan cacat reproduksibilitas.

## 8. Keputusan yang ditunda

### 8.1 T4 — validasi walk-forward (ditunda, bukan terlupa)

**Isi:** melatih ulang model secara bergulir (mis. 3–4 fold) untuk menguji apakah
verdict bertahan di luar satu jendela waktu.

**Alasan ditunda:**

- Data hanya mencakup 6 bulan (184 hari per mahasiswa). Fold walk-forward yang
  jujur hanya menghasilkan 2–3 jendela uji kecil, sehingga kesimpulannya sendiri
  akan lemah secara statistik.
- Hasilnya bisa **melemahkan** verdict yang sekarang sudah jujur. Menjalankan T4
  tanpa kesiapan menerima kemungkinan itu adalah keputusan yang buruk, bukan
  pekerjaan teknis biasa.
- Tidak ada kebutuhan produk yang menuntut angka tersebut saat ini; yang
  dibutuhkan justru kejelasan batas pemakaian, dan itu sudah ada.

**Bila nanti dijalankan:** siapkan dulu kriteria keputusan sebelum melihat hasil
(berapa fold, metrik apa, ambang apa yang membatalkan verdict), lalu tambahkan
sebagai notebook baru — jangan menimpa notebook 02 — agar verdict lama tetap
terekam.

### 8.2 Fitur rekomendasi — berbasis cluster atau berbasis prediksi

Dua pilihan yang belum diputuskan:

| Opsi | Konsekuensi |
| --- | --- |
| Berbasis cluster (K-Means) | Butuh produktivisasi clustering lebih dulu: belum ada artefak `.joblib`/scaler, dan `expenses_monthly_features.csv` tidak dilacak git |
| Berbasis prediksi + aturan anggaran | Bisa dimulai dari artefak forecasting yang sudah ada; aturan ditulis eksplisit, lebih mudah diuji |

Ini pekerjaan di luar lingkup forecasting dan sengaja tidak dimulai di sini.

### 8.3 Lapisan API dan antarmuka

FastAPI (`/predict`, `/recommend`) dan klien Flutter belum dibuat. Keputusan
bentuk kontrak API sebaiknya diambil setelah 8.2 diputuskan, karena endpoint
rekomendasi bergantung pada pilihan sumber fiturnya.

## 9. Urutan pekerjaan lanjut

1. **Kumpulkan bukti ke Notion** (jika belum): keluaran `verify_pipeline_parity.py`,
   keluaran `verify_determinism.py --full`, transkrip `predict_forecast.py`, isi
   `forecast_inference_example.csv`, pohon berkas `src/`, `scripts/`, `models/`,
   dan baris `is_selected=True` pada `forecast_model_comparison.csv`.
2. **Putuskan T4 secara sadar** (§8.1). Rekomendasi: tunda sampai data lebih panjang.
3. **Putuskan basis fitur rekomendasi** (§8.2). Rekomendasi: mulai dari
   prediksi + aturan anggaran karena tidak memerlukan produktivisasi clustering.
4. **Workstream rekomendasi**, berurutan: produktivisasi clustering (bila opsi
   cluster dipilih) → `src/finmind_ml/recommendation.py` → `scripts/recommend.py`
   → skrip parity untuk rekomendasi → FastAPI → Flutter.
5. **Tambahkan `fastapi` dan `uvicorn` ke `requirements.txt`** hanya pada langkah
   API, bukan sebelumnya, agar dependensi forecasting tetap ringan.

## 10. Aturan kerja yang harus dipegang

- **Jangan menyunting artefak biner/keluaran secara manual**: `.ipynb` notebook 02,
  `.joblib`, `.json`, `.csv`, dan `.png` dihasilkan program.
- **Notebook 02 diubah lewat `build_forecasting_notebook.py`**, lalu bangun ulang
  dan eksekusi ulang.
- **Setiap perubahan pada `src/finmind_ml/` wajib diikuti** `verify_pipeline_parity.py`
  dan `verify_determinism.py --full` sebelum commit.
- **Jangan commit `data/raw/`** dan jangan menambahkan data pribadi ke repo.
- **Jangan menulis klaim "mengungguli baseline"** dalam bentuk apa pun selama
  `ml_beats_baseline` masih `false`.
- **Jangan menjalankan T4 tanpa menerima risiko** bahwa verdict dapat berubah.
- **Setiap angka di laporan harus berasal dari berkas keluaran**, bukan diketik
  ulang dari ingatan.

## 11. Berkas yang paling sering dibutuhkan

| Berkas | Untuk apa |
| --- | --- |
| `src/finmind_ml/preprocessing.py` | membangun fitur dari transaksi mentah |
| `src/finmind_ml/forecasting.py` | memuat artefak dan menghasilkan prediksi |
| `scripts/predict_forecast.py` | jalur terminal |
| `scripts/verify_pipeline_parity.py` | bukti fitur modul = fitur training |
| `scripts/verify_determinism.py` | bukti hasil dapat direproduksi |
| `build_forecasting_notebook.py` | sumber kebenaran notebook 02 |
| `outputs/reports/forecast_evaluation_report.md` | narasi hasil, keterbatasan, panduan integrasi |

