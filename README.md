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
├── .venv/                     # Virtual environment (lokal, tidak di-commit)
├── configs/                   # Konfigurasi dataset, algoritma, fitur, kategori
├── data/
│   ├── raw/                   # Dataset mentah
│   ├── interim/               # Data hasil pembersihan sementara
│   └── processed/             # Data siap training
├── models/
│   ├── clustering/            # Model K-Means dan scaler
│   ├── prediction/            # Model prediksi dan preprocessor
│   └── preprocessing/         # Objek preprocessing bersama
├── notebooks/                 # Eksperimen Jupyter Notebook per tahap
├── outputs/
│   ├── figures/               # Visualisasi
│   ├── metrics/               # Metrik evaluasi
│   ├── reports/               # Laporan
│   └── logs/                  # Log proses training
├── scripts/                   # Skrip otomatisasi tahapan ML
├── src/finmind_ml/            # Kode utama yang dapat digunakan kembali
│   ├── data/
│   ├── preprocessing/
│   ├── clustering/
│   ├── prediction/
│   ├── recommendation/
│   ├── evaluation/
│   └── pipeline/
├── tests/                     # Pengujian fungsi dan proses
├── api/                       # Backend API untuk aplikasi Flutter
│   └── routes/
├── .env.example               # Contoh konfigurasi environment
├── .gitignore                 # Daftar file/folder yang tidak di-commit
├── requirements.txt           # Daftar dependensi Python
└── README.md
```

Folder `data/`, `models/`, dan `outputs/` pada tahap ini masih berupa placeholder
kosong. Isinya akan dihasilkan pada tahap pengolahan data dan training model.

## Alur Kerja

1. Dataset mentah ditempatkan di `data/raw/`.
2. Kode di `src/finmind_ml/` dan skrip di `scripts/` membersihkan serta
   menyiapkan data ke `data/interim/` dan `data/processed/`.
3. Eksperimen dan visualisasi dilakukan melalui `notebooks/`.
4. Proses training menghasilkan artefak model di `models/` dan hasil evaluasi
   di `outputs/`.
5. Setelah model siap, `api/` menyediakan layanan yang dapat diakses aplikasi
   Flutter.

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

Terminal, notebook, dan skrip harus menggunakan interpreter yang sama agar
library yang telah dipasang dapat ditemukan.

## Menjalankan Program

Pada tahap persiapan ini, file di `scripts/`, `src/`, dan `api/` masih berupa
placeholder kosong. Perintah berikut digunakan setelah implementasi tersedia:

```powershell
python scripts/prepare_data.py
python scripts/train_clustering.py
python scripts/train_prediction.py
python scripts/evaluate_models.py
python scripts/run_pipeline.py
```

## Konfigurasi Environment

Salin `.env.example` menjadi `.env` dan sesuaikan nilainya bila diperlukan:

```powershell
Copy-Item .env.example .env
```

File `.env` tidak boleh di-commit karena dapat memuat konfigurasi rahasia.

## Kebijakan .gitignore

- `.venv/` diabaikan karena dapat dibuat ulang dari `requirements.txt`.
- Cache Python dan checkpoint notebook diabaikan.
- `.env` diabaikan, sedangkan `.env.example` tetap disimpan sebagai contoh.
- Dataset mentah dan sementara di `data/raw/` serta `data/interim/` diabaikan
  karena bersifat pribadi dan/atau dapat dibuat ulang.
- Artefak model `*.joblib` diabaikan karena berukuran besar dan dihasilkan
  ulang oleh proses training.
- Gambar, metrik, dan log di `outputs/` diabaikan karena dihasilkan otomatis;
  laporan di `outputs/reports/` tetap dapat di-commit bila perlu dibagikan.

## Status Tahap 1

- [x] Python dan virtual environment `.venv/` tersedia.
- [x] Seluruh library dasar berhasil dipasang dan diimpor.
- [x] VS Code dan Jupyter diarahkan ke interpreter proyek.
- [x] `requirements.txt`, `.gitignore`, dan `README.md` disiapkan.
- [ ] Preprocessing dataset.
- [ ] Konfigurasi final model.
- [ ] Training K-Means dan model prediksi.

