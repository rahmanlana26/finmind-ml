# FinMind ML

Repositori ini berisi komponen Machine Learning (ML) untuk **FinMind**, aplikasi
pengelolaan keuangan mahasiswa. Bagian ML bertanggung jawab mengolah data
transaksi mahasiswa, melakukan analisis pola pengeluaran, membangun model
clustering dengan K-Means, mengembangkan model prediksi kecukupan uang selama
15 hari, serta mengevaluasi hasil model sebelum diintegrasikan dengan aplikasi
Flutter melalui API.

Dokumen ini menjelaskan struktur proyek dan cara menyiapkan lingkungan
pengembangan Python. Pada tahap ini belum ada proses preprocessing, training,
maupun model yang dilatih; fokusnya adalah memastikan lingkungan siap digunakan.

## Tujuan

- Menyediakan lingkungan Python yang terisolasi dan konsisten untuk proyek FinMind.
- Mendokumentasikan dependensi agar lingkungan dapat dibuat ulang di komputer lain.
- Menjelaskan fungsi setiap folder dan alur kerja proyek ML.
- Menjadi acuan sebelum tahap pengolahan data dan pemodelan dilakukan.

## Struktur Proyek

```text
findmind-ml/
├── .venv/                                 # Virtual environment (lokal, tidak di-commit)
├── data/
│   ├── raw/
│   │   └── expenses.csv                   # Dataset transaksi (satu-satunya sumber data)
│   └── processed/                         # Hasil olahan notebook preprocessing
├── notebooks/
│   ├── 01_exploration/
│   │   └── 01_expenses_eda.ipynb
│   ├── 02_preprocessing/
│   │   ├── 01_validate_expenses_dataset.ipynb
│   │   ├── 02_prepare_expenses_clustering_data.ipynb
│   │   └── 03_prepare_daily_features.ipynb
│   ├── 03_clustering/
│   │   └── 02_expenses_kmeans_experiments.ipynb
│   └── 04_forecasting/
│       ├── 01_build_forecast_dataset.ipynb
│       └── 02_train_evaluate_forecaster.ipynb
├── models/
│   ├── expense_forecaster.joblib          # Artefak model terpilih (dibuat notebook 04)
│   └── forecast_metadata.json             # Metadata fitur & konfigurasi inferensi
├── src/
│   └── finmind_ml/
│       ├── preprocessing.py               # Transaksi -> agregasi harian -> fitur model
│       └── forecasting.py                 # Muat artefak + hasilkan prediksi 7 hari
├── scripts/
│   ├── predict_forecast.py                # Prediksi dari terminal tanpa notebook
│   ├── verify_pipeline_parity.py          # Bukti fitur modul = fitur training
│   └── verify_determinism.py              # Bukti hasil pipeline dapat direproduksi
├── docs/
│   └── HANDOVER.md                        # Serah terima: status, batasan, langkah lanjut
├── outputs/
│   ├── figures/                           # Visualisasi
│   ├── metrics/                           # Metrik evaluasi
│   └── reports/                           # Laporan
├── .gitignore                             # Daftar file/folder yang tidak di-commit
├── build_forecasting_notebook.py           # Generator notebook 04_forecasting/02
├── requirements.txt                       # Daftar dependensi Python
└── README.md
```

Proyek ini bekerja pada satu jalur data saja: `data/raw/expenses.csv`. Isi
`data/processed/` dan `outputs/` dibentuk ulang oleh notebook, bukan disimpan
sebagai sumber, sehingga dapat dihapus kapan pun tanpa kehilangan data. Urutan
notebook mengikuti tahap: eksplorasi, validasi, pembentukan fitur, lalu
eksperimen clustering.

Notebook preprocessing menghasilkan dua butir agregasi dari sumber yang sama:
fitur **bulanan** (30 baris) untuk eksperimen clustering, dan pengeluaran
**harian** (920 baris) untuk pemodelan pengeluaran harian.

## Alur Kerja

1. Dataset mentah `expenses.csv` ditempatkan di `data/raw/`.
2. `notebooks/01_exploration/01_expenses_eda.ipynb` memetakan pola data tanpa
   menulis file apa pun.
3. `notebooks/02_preprocessing/01_validate_expenses_dataset.ipynb` memeriksa
   kualitas dan kelayakan data.
4. `notebooks/02_preprocessing/02_prepare_expenses_clustering_data.ipynb`
   membentuk matriks fitur bulanan ke `data/processed/`.
5. `notebooks/02_preprocessing/03_prepare_daily_features.ipynb` mengagregasi
   transaksi menjadi pengeluaran harian per mahasiswa ke `data/processed/`.
6. `notebooks/03_clustering/02_expenses_kmeans_experiments.ipynb` menjalankan
   dan mengevaluasi K-Means, dengan hasil di `outputs/`.

## Prasyarat

- Python 3.14 (lingkungan pengembangan saat ini menggunakan Python 3.14.6).
- pip sebagai pengelola paket Python.
- Visual Studio Code dengan ekstensi Python dan Jupyter.
- Windows PowerShell (perintah di bawah menggunakan PowerShell).

## Menyiapkan Lingkungan

Jalankan seluruh perintah dari direktori utama `findmind-ml/`.

### 1. Periksa Python

```powershell
py --version
```

Jika launcher `py` tidak tersedia, gunakan:

```powershell
python --version
```

Pastikan versi yang muncul sesuai dengan kebutuhan proyek. Jika perintah tidak
dikenali, instal Python terlebih dahulu dan pastikan Python dapat diakses dari
terminal.

### 2. Buat virtual environment

```powershell
python -m venv .venv
```

Perintah ini membuat folder `.venv/` berisi interpreter Python dan library
khusus proyek FinMind. Gunakan `py -m venv .venv` apabila launcher `py`
tersedia.

### 3. Aktifkan virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

Jika berhasil, terminal menampilkan awalan `(.venv)`. Apabila PowerShell
menolak eksekusi skrip aktivasi, jalankan sekali perintah berikut pada sesi
tersebut:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 4. Verifikasi interpreter

```powershell
python -c "import sys; print(sys.executable)"
```

Hasilnya harus mengarah ke `.venv\Scripts\python.exe` di dalam folder proyek.
Apabila belum, aktifkan kembali virtual environment atau pilih interpreter yang
benar di VS Code.

### 5. Pasang dependensi

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Library yang dipasang pada tahap ini:

| Library | Fungsi |
| --- | --- |
| NumPy | Perhitungan numerik |
| Pandas | Pengolahan data tabular |
| Scikit-learn | Algoritma Machine Learning dan evaluasi |
| Joblib | Menyimpan dan memuat model |
| Matplotlib | Visualisasi dasar |
| Seaborn | Visualisasi statistik |
| Jupyter | Lingkungan notebook |
| IPykernel | Kernel Python untuk Jupyter dan VS Code |
| PyYAML | Membaca konfigurasi YAML |

FastAPI dan Uvicorn belum termasuk karena pengembangan API belum dimulai.
Keduanya dapat ditambahkan ke `requirements.txt` ketika tahap API dikerjakan.

### 6. Verifikasi instalasi

```powershell
python -c "import numpy, pandas, sklearn, matplotlib, seaborn, joblib, yaml; print('OK')"
```

Jika keluaran `OK` muncul tanpa error, kebutuhan dasar pengembangan ML sudah
tersedia. Untuk memeriksa konflik dependensi:

```powershell
python -m pip check
```

## Menghubungkan VS Code dan Jupyter

1. Buka Command Palette dengan `Ctrl + Shift + P`.
2. Pilih **Python: Select Interpreter**.
3. Pilih interpreter `.venv\Scripts\python.exe` milik proyek FinMind.
4. Untuk notebook, pilih kernel **FinMind ML (.venv)** atau kernel yang
   menunjuk ke `.venv`.

Kernel `finmind-ml` dapat didaftarkan ulang jika diperlukan:

```powershell
python -m ipykernel install --user --name finmind-ml --display-name "FinMind ML (.venv)"
```

Terminal dan notebook harus menggunakan interpreter yang sama agar library yang
telah dipasang dapat ditemukan.

## Menjalankan Notebook

Seluruh pengolahan dijalankan melalui notebook, berurutan dari eksplorasi sampai
clustering:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploration/01_expenses_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing/01_validate_expenses_dataset.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing/02_prepare_expenses_clustering_data.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing/03_prepare_daily_features.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_clustering/02_expenses_kmeans_experiments.ipynb
```

Notebook clustering bergantung pada `data/processed/expenses_monthly_features.csv`
sehingga notebook `02_prepare_expenses_clustering_data.ipynb` harus dijalankan
lebih dulu. Notebook `03_prepare_daily_features.ipynb` berdiri sendiri: hanya
membaca `data/raw/expenses.csv` dan menghasilkan
`data/processed/expenses_daily_aggregated.csv`. Seluruh notebook memakai
`find_project_root()` untuk menemukan folder proyek, jadi dapat dijalankan dari
direktori mana pun selama `data/raw/expenses.csv` tersedia.

## Menjalankan Prediksi dari Terminal (Tanpa Notebook)

Model yang sudah dilatih dapat dipakai langsung dari terminal melalui modul
`src/finmind_ml/` dan skrip `scripts/predict_forecast.py`. Jalankan dari
direktori utama `findmind-ml/`:

```powershell
# Seluruh mahasiswa, model ML terpilih, tanggal terakhir pada data
python scripts/predict_forecast.py

# Satu mahasiswa pada tanggal tertentu
python scripts/predict_forecast.py --student Aarav --as-of 2024-12-01

# Pembanding baseline rata-rata global
python scripts/predict_forecast.py --method baseline_global_mean
```

Hasil ditulis ke `outputs/metrics/forecast_inference_example.csv` dengan kolom
`prediction_date`, `window_start`, `window_end`, `student`, `method`,
`predicted_total_expense_7d`, `lower_bound`, `upper_bound`, `history_days`, dan
`status`.

Kode keluar skrip: `0` berhasil, `1` kesalahan lain (artefak/metadata hilang),
`2` input transaksi tidak valid, `3` riwayat belum cukup (kurang dari 28 hari).

| Modul | Tanggung jawab |
| --- | --- |
| `finmind_ml.preprocessing` | Validasi transaksi, agregasi harian, fitur histori, dataset training, fitur inferensi |
| `finmind_ml.forecasting` | Memuat artefak dan metadata, memeriksa kontrak 35 fitur, menghasilkan prediksi beserta rentang toleransi |

Batas riwayat minimum 28 hari diturunkan dari jendela bergulir terpanjang
(`expense_sum_28d`). Prediksi ditolak bila riwayat lebih pendek karena fitur
histori masih kosong. Rentang `lower_bound`/`upper_bound` adalah toleransi
operasional `1,5 x MAE` data uji, bukan interval kepercayaan statistik.

Untuk membuktikan modul menghasilkan fitur yang identik dengan training:

```powershell
python scripts/verify_pipeline_parity.py
```

Skrip tersebut membangun ulang rantai praproses dari `data/raw/expenses.csv`
lalu membandingkannya sel per sel dengan `data/processed/*.csv` (selisih harus
`0.000e+00`), memeriksa urutan 35 kolom fitur terhadap artefak dan metadata,
serta memastikan prediksi modul sama dengan prediksi yang tercatat pada notebook.

## Reproduksibilitas dan Determinisme

Notebook pelatihan dapat dijalankan ulang dan menghasilkan artefak yang sama.
Satu-satunya nilai yang berubah antar eksekusi adalah waktu pelatihan, dan nilai
itu dapat dipin lewat variabel lingkungan `FINMIND_TRAINED_AT` (format ISO-8601):

```powershell
# Eksekusi biasa: waktu pelatihan = jam dinding
jupyter nbconvert --to notebook --execute --inplace notebooks/04_forecasting/02_train_evaluate_forecaster.ipynb

# Eksekusi dengan waktu pelatihan dipin agar artefak byte-identik
# (nilai contoh: pakai `trained_date` pada models/forecast_metadata.json)
$env:FINMIND_TRAINED_AT = "2026-11-12 11:28:38"
jupyter nbconvert --to notebook --execute --inplace notebooks/04_forecasting/02_train_evaluate_forecaster.ipynb
```

`FINMIND_TRAINED_AT` menjadi satu-satunya sumber waktu untuk `trained_date` pada
`expense_forecaster.joblib`, `forecast_metadata.json`, dan baris "Tanggal
Eksekusi" pada `forecast_evaluation_report.md`. Tanpa variabel tersebut notebook
memakai `datetime.now()` seperti biasa.

Untuk membuktikan determinisme (mode `--full` butuh sekitar satu menit karena
notebook dieksekusi dua kali):

```powershell
python scripts/verify_determinism.py           # lapis inferensi, beberapa detik
python scripts/verify_determinism.py --full    # inferensi + pelatihan
```

Skrip mengunci waktu pelatihan ke nilai yang sudah tercatat pada metadata,
sehingga eksekusi ulang tidak mengubah artefak yang ada. Hasil yang diharapkan:
**9/9** pemeriksaan pada mode cepat dan **12/12** pada mode `--full`.

Batas yang perlu diketahui:

- `forecast_model_comparison.csv`, `forecast_vs_actual.png`,
  `expense_forecaster.joblib`, `forecast_metadata.json`, dan
  `forecast_evaluation_report.md` byte-identik antar dua eksekusi dengan waktu
  pelatihan yang sama.
- Berkas `.ipynb` tetap berbeda pada metadata `iopub.*` (jam dinding per sel) dan
  PID kernel di dalam pesan peringatan. Keduanya jejak proses, bukan hasil
  pipeline; pembandingnya menormalkan kedua hal tersebut.
- Bentuk input memengaruhi digit terakhir float karena jalur matriks BLAS:
  prediksi satu baris dan banyak baris dapat berselisih sekitar `1e-11` nominal,
  jauh di bawah presisi tampilan `0,01`.

## Kebijakan .gitignore

- `.venv/` diabaikan karena dapat dibuat ulang dari `requirements.txt`.
- Cache Python dan checkpoint notebook diabaikan.
- `.env` diabaikan karena dapat memuat konfigurasi rahasia.
- Dataset mentah `data/raw/*.csv` diabaikan karena bersifat pribadi.
- Hasil olahan `data/processed/*.csv` diabaikan karena dibentuk ulang oleh
  notebook dari `data/raw/expenses.csv`.
- Gambar dan metrik di `outputs/` diabaikan karena dihasilkan otomatis oleh
  notebook; laporan di `outputs/reports/` tetap dapat di-commit bila perlu
  dibagikan.
- `outputs/metrics/**/*.csv` diabaikan, kecuali
  `outputs/metrics/forecast_inference_example.csv` yang sengaja dilacak sebagai
  contoh keluaran inferensi pada dokumentasi.

## Status Pengerjaan

- [x] Python dan virtual environment `.venv/` tersedia.
- [x] Seluruh library dasar berhasil dipasang dan diimpor.
- [x] VS Code dan Jupyter diarahkan ke interpreter proyek.
- [x] `requirements.txt`, `.gitignore`, dan `README.md` disiapkan.
- [x] Eksplorasi data `expenses.csv` (`01_expenses_eda.ipynb`).
- [x] Validasi dataset transaksi (`01_validate_expenses_dataset.ipynb`).
- [x] Pembentukan matriks fitur bulanan (`02_prepare_expenses_clustering_data.ipynb`).
- [x] Pembentukan pengeluaran harian per mahasiswa (`03_prepare_daily_features.ipynb`).
- [x] Eksperimen dan evaluasi K-Means (`02_expenses_kmeans_experiments.ipynb`).
- [x] Pembentukan target dan dataset training forecasting (`01_build_forecast_dataset.ipynb`).
- [x] Pelatihan, evaluasi, dan seleksi model forecasting 7-hari (`02_train_evaluate_forecaster.ipynb`).
- [x] Konfigurasi final model dan artefak forecaster (`models/expense_forecaster.joblib`).
- [x] Modul praproses dan inferensi yang dapat dipanggil tanpa notebook (`src/finmind_ml/`).
- [x] Metadata model untuk inferensi (`models/forecast_metadata.json`).
- [x] Prediksi dari terminal (`scripts/predict_forecast.py`).
- [x] Bukti kesesuaian fitur modul dengan training (`scripts/verify_pipeline_parity.py`).
- [x] Bukti determinisme dan reproduksibilitas artefak (`scripts/verify_determinism.py`).
- [x] Dokumen serah terima (`docs/HANDOVER.md`).

Rincian status per tahap, batasan yang diketahui, dan urutan pekerjaan lanjut ada
di [`docs/HANDOVER.md`](docs/HANDOVER.md).

