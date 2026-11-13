# FinMind ML

Repositori ini berisi komponen Machine Learning (ML) untuk **FinMind**, aplikasi
pengelolaan keuangan mahasiswa. Bagian ML bertanggung jawab mengolah data
transaksi mahasiswa, melakukan analisis pola pengeluaran, membangun model
prediksi total pengeluaran **7 hari ke depan**, menyusun rekomendasi anggaran dari
prediksi tersebut, serta mengevaluasi hasil model sebelum diintegrasikan dengan
aplikasi Flutter melalui API.

Dokumen ini menjelaskan struktur proyek, cara menyiapkan lingkungan pengembangan
Python, dan cara menjalankan pipeline yang sudah ada tanpa membuka notebook.
Eksperimen clustering K-Means tetap tersedia sebagai catatan, tetapi tidak
diproduktisasi (lihat keputusan **D2** pada [`docs/DECISIONS.md`](docs/DECISIONS.md)).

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
│       ├── __init__.py                      # Ekspor modul paket
│       ├── preprocessing.py                 # Transaksi -> agregasi harian -> fitur model
│       ├── forecasting.py                   # Muat artefak + hasilkan prediksi 7 hari
│       └── recommendation.py                # Prediksi -> rekomendasi anggaran (proyeksi + laju 28 hari)
├── scripts/
│   ├── predict_forecast.py                  # Prediksi dari terminal tanpa notebook
│   ├── recommend.py                         # Rekomendasi anggaran 7 hari (keluaran JSON)
│   ├── verify_pipeline_parity.py            # Bukti fitur modul = fitur training
│   ├── verify_recommendation_parity.py      # Bukti rekomendasi = prediksi (tanpa angka baru)
│   └── verify_determinism.py                # Bukti hasil pipeline dapat direproduksi
├── api/
│   ├── __init__.py                          # Menyiapkan jalur src/ saat paket diimpor
│   ├── schemas.py                           # Model Pydantic: salinan kontrak JSON golden file
│   ├── main.py                              # FastAPI: POST /predict, POST /recommend, GET /health
│   └── test_api.py                          # Bukti API = modul = CLI (gaya kode keluar)
├── docs/
│   ├── DECISIONS.md                         # Keputusan D0-D5 yang sudah diambil + yang masih terbuka
│   └── HANDOVER.md                          # Serah terima: status, batasan, langkah lanjut
├── outputs/
│   ├── figures/                             # Visualisasi
│   ├── metrics/                             # Metrik evaluasi + contoh keluaran inferensi/rekomendasi
│   └── reports/                             # Laporan
├── .gitignore                               # Daftar file/folder yang tidak di-commit
├── build_forecasting_notebook.py            # Generator notebook 04_forecasting/02
├── requirements.txt                         # Daftar dependensi Python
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
| `finmind_ml.recommendation` | Menyusun rekomendasi dari prediksi: laju 28 hari, deviasi, dan klasifikasi di atas/sejalan/di bawah |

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

## Menjalankan Rekomendasi dari Terminal (Tanpa Notebook)

`scripts/recommend.py` memakai prediksi yang sama, lalu menambahkan satu lapisan
penalaran yang dapat ditelusuri:

1. **Proyeksi** total pengeluaran 7 hari beserta toleransi `1,5 x MAE`.
2. **Pembanding historis** — laju 28 hari terakhir (`expense_sum_28d / 4`).
3. **Deviasi** terhadap laju tersebut, dalam nominal dan persen.
4. **Klasifikasi** `DI_ATAS_RATA_RATA_28D`, `SEJALAN_DENGAN_RATA_RATA_28D`, atau
   `DI_BAWAH_RATA_RATA_28D`. Ambangnya adalah toleransi artefak: selisih di dalam
   toleransi tidak dapat dibedakan dari galat model, sehingga dilaporkan sejalan.

```powershell
# Seluruh mahasiswa, model ML terpilih, tanggal terakhir pada data
python scripts/recommend.py

# Satu mahasiswa pada tanggal tertentu
python scripts/recommend.py --student Aarav --as-of 2024-12-01

# Pembanding baseline rata-rata global
python scripts/recommend.py --method baseline_global_mean
```

Hasil ditulis ke `outputs/metrics/recommendation_example.json` dengan empat blok:
`schema_version`, `model` (nama, status kelayakan, toleransi, peringatan
penyajian), `input`, `rules` (aturan klasifikasi yang dipakai), dan
`recommendations` (satu objek per mahasiswa). Kode keluar sama dengan skrip
prediksi: `0` berhasil, `1` kesalahan lain, `2` input tidak valid, `3` riwayat
kurang dari 28 hari.

**Batas yang disengaja.** Keluaran ini **tidak** memuat saran tindakan seperti
"kurangi jajan 15%". Data hanya memuat 5 mahasiswa selama 6 bulan, sehingga tidak
ada dasar normatif untuk menyatakan berapa yang *seharusnya* dikeluarkan. Alasan
lengkapnya ada pada keputusan **D3** di [`docs/DECISIONS.md`](docs/DECISIONS.md).
Opsi berbasis clustering juga ditolak (keputusan **D2**) karena eksperimen
K-Means tidak menghasilkan segmentasi yang layak dipakai.

Untuk membuktikan rekomendasi tidak menambah angka baru:

```powershell
python scripts/verify_recommendation_parity.py
```

Skrip tersebut memeriksa bahwa proyeksi, batas, laju, deviasi, dan level berasal
dari `forecasting` dan kolom `expense_sum_28d` (selisih `0.000e+00`), bahwa
`recommend()` setara `recommend_batch()`, bahwa keluaran CLI sama dengan keluaran
modul, bahwa `usage_warning` serta status kelayakan selalu ikut terbawa, dan bahwa
tidak ada kata yang menandakan saran tindakan. Hasil yang diharapkan: **29/29**.

## Menjalankan API (Jembatan ke Flutter)

`api/` membungkus modul yang sama tanpa menambah perhitungan. Semua angka berasal
dari `forecasting` dan `recommendation`; bentuk JSON-nya disusun oleh
`recommendation.build_payload()`, fungsi yang juga dipakai `scripts/recommend.py`,
sehingga respons API tidak dapat menyimpang dari keluaran CLI.

```powershell
# dari akar repo
uvicorn api.main:app --reload --port 8000
```

Dokumentasi interaktif (Swagger UI): `http://127.0.0.1:8000/docs`.

| Endpoint | Isi |
| --- | --- |
| `GET /health` | Artefak termuat atau tidak; dipakai klien untuk cek koneksi. |
| `POST /predict` | Proyeksi total 7 hari + batas toleransi. Tanpa klasifikasi. |
| `POST /recommend` | Proyeksi + laju 28 hari + klasifikasi (keputusan D3). |

Contoh pemakaian:

```powershell
# rekomendasi satu mahasiswa memakai data expenses.csv
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/recommend' -Method Post `
  -ContentType 'application/json' -Body '{"student":"Priya"}' |
  ConvertTo-Json -Depth 5

# prediksi pada tanggal dasar tertentu dengan metode baseline
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/predict' -Method Post `
  -ContentType 'application/json' `
  -Body '{"student":"Aarav","as_of":"2024-12-10","method":"baseline_global_mean"}' |
  ConvertTo-Json -Depth 5
```

**Kontrak masukan.** `student` wajib; `as_of`, `method`, dan `transactions`
opsional. Bila `transactions` kosong, riwayat dibaca dari `data/raw/expenses.csv`.
Bila diisi, riwayat diambil dari kiriman klien dan divalidasi oleh aturan yang
sama dengan jalur CSV (nominal negatif, kategori di luar tujuh kategori resmi,
format tanggal). Pilihan ini diambil agar penolakan masukan dapat diuji lewat
HTTP, bukan hanya lewat modul.

**Kode status.** `200` berhasil — termasuk `status: "INSUFFICIENT_HISTORY"` saat
riwayat kurang dari 28 hari, yang merupakan keadaan normal dan ditandai
`predicted_total_expense_7d: null`, bukan galat. `422` permintaan tidak memenuhi
kontrak atau transaksi kiriman klien tidak valid. `503` artefak model atau berkas
transaksi bawaan tidak dapat dibaca.

**Batas yang disengaja.** API hanya membaca: tidak ada pelatihan, tidak ada
penulisan ke `expenses.csv`, dan tidak ada ambang karangan. Setiap entri tetap
membawa `model_status` dan `usage_warning` artefak. Untuk emulator Android,
alamat backend adalah `http://10.0.2.2:8000` (bukan `127.0.0.1`).

Untuk membuktikan API setara modul dan CLI:

```powershell
python api/test_api.py
```

Skrip ini membandingkan `POST /recommend` dengan
`outputs/metrics/recommendation_example.json` untuk kelima mahasiswa, dengan
`scripts/recommend.py` yang dijalankan sebagai subprocess (tanggal dasar tertentu
dan metode baseline), serta menguji jalur `transactions`, penolakan 422, dan
keadaan `INSUFFICIENT_HISTORY`. Hasil yang diharapkan: **35/35**.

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
**11/11** pemeriksaan pada mode cepat dan **14/14** pada mode `--full`.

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
- Keluaran `scripts/recommend.py` ikut byte-identik antar dua eksekusi, karena
  seluruh angkanya berasal dari artefak dan kolom fitur yang sama.

## Kebijakan .gitignore

- `.venv/` diabaikan karena dapat dibuat ulang dari `requirements.txt`.
- Cache Python dan checkpoint notebook diabaikan.
- `.env` diabaikan karena dapat memuat konfigurasi rahasia.
- `outputs/metrics/**/*.csv` diabaikan, kecuali
  `outputs/metrics/forecast_inference_example.csv` yang sengaja dilacak sebagai
  contoh keluaran inferensi pada dokumentasi.
- `outputs/metrics/recommendation_example.json` juga dilacak karena menjadi contoh
  keluaran rekomendasi sekaligus calon kontrak API.

**Yang perlu diketahui.** Pola untuk `data/raw/*.csv` dan `data/processed/*.csv`
ada di `.gitignore` tetapi **dikomentari**, sehingga tidak pernah berlaku. Selain
itu `.gitignore` tidak mengeluarkan berkas yang sudah pernah di-commit. Akibatnya
`data/raw/expenses.csv`, `data/processed/*.csv`,
`outputs/metrics/forecast_model_comparison.csv`, dan
`outputs/figures/forecast_vs_actual.png` saat ini **terlacak git** meskipun
polanya tertulis. Bila dataset mentah bersifat pribadi, berkas harus dikeluarkan
dengan `git rm --cached`; keputusan itu milik pemilik repo (butir **O1** pada
[`docs/DECISIONS.md`](docs/DECISIONS.md)). Rinciannya ada pada
[`docs/HANDOVER.md`](docs/HANDOVER.md) §4.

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
- [x] Keputusan formal D0–D4 beserta alasannya (`docs/DECISIONS.md`).
- [x] Modul rekomendasi anggaran (`src/finmind_ml/recommendation.py`).
- [x] Rekomendasi dari terminal dengan keluaran JSON (`scripts/recommend.py`).
- [x] Bukti rekomendasi tidak menambah angka baru (`scripts/verify_recommendation_parity.py`).
- [x] Dokumen serah terima (`docs/HANDOVER.md`).
- [x] API FastAPI `POST /predict` dan `POST /recommend` (`api/`).
- [x] Bukti API setara modul dan CLI (`api/test_api.py`, 35/35).
- [ ] Klien Flutter — menyusul setelah kontrak API dibekukan (keputusan D5).
- [ ] Validasi walk-forward T4 — ditunda dengan kriteria tertulis (keputusan D1).

Rincian status per tahap, batasan yang diketahui, dan urutan pekerjaan lanjut ada
di [`docs/HANDOVER.md`](docs/HANDOVER.md).

