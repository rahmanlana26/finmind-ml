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
│   │   ├── expenses.csv                   # Dataset lama (INR) - referensi & pembanding
│   │   ├── expenses_idr_synthetic.csv     # Dataset utama (IDR), dari scripts/generate_finmind_idr_dataset.py
│   │   └── README_expenses_idr_synthetic.md  # Cara dataset IDR dibentuk + asumsinya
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
│   ├── expense_forecaster.joblib          # Artefak PRODUKSI (dibaca API/CLI)
│   ├── forecast_metadata.json             # Metadata fitur & konfigurasi inferensi
│   ├── expense_forecaster_candidate.joblib # Artefak KANDIDAT (Linear Regression, belum dipromosikan)
│   └── forecast_metadata_candidate.json   # Metadata pendamping artefak kandidat
├── src/
│   └── finmind_ml/
│       ├── __init__.py                      # Ekspor modul paket
│       ├── preprocessing.py                 # Transaksi -> agregasi harian -> fitur model
│       ├── forecasting.py                   # Muat artefak + hasilkan prediksi 7 hari
│       └── recommendation.py                # Prediksi -> rekomendasi anggaran (proyeksi + laju 28 hari)
├── scripts/
│   ├── generate_finmind_idr_dataset.py      # Generator dataset IDR sintetis (deterministik)
│   ├── validate_idr_dataset.py              # Gerbang kualitas dataset IDR sebelum praproses
│   ├── verify_dataset_feature_contract.py   # Bukti dataset IDR menghasilkan 35 fitur yang sama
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
│   ├── DECISIONS.md                         # Keputusan D0-D9 yang sudah diambil + yang masih terbuka
│   └── HANDOVER.md                          # Serah terima: status, batasan, langkah lanjut
├── outputs/
│   ├── figures/                             # Visualisasi
│   ├── metrics/                             # Metrik evaluasi + contoh keluaran inferensi/rekomendasi
│   ├── reports/                             # Laporan
│   └── validation/                          # Ringkasan validasi dataset (JSON)
├── .gitignore                               # Daftar file/folder yang tidak di-commit
├── build_forecasting_notebook.py            # Generator notebook 04_forecasting/02
├── requirements.txt                         # Daftar dependensi Python
└── README.md
```

Proyek ini bekerja pada dua dataset mentah yang hidup berdampingan:
`data/raw/expenses_idr_synthetic.csv` (dataset utama, nominal Rupiah) dan
`data/raw/expenses.csv` (dataset lama, nominal INR, dipakai sebagai referensi
dan pembanding). Isi `data/processed/` dan `outputs/` dibentuk ulang oleh
notebook, bukan disimpan sebagai sumber, sehingga dapat dihapus kapan pun tanpa
kehilangan data. Urutan notebook mengikuti tahap: eksplorasi, validasi,
pembentukan fitur, lalu eksperimen clustering.

Notebook preprocessing menghasilkan dua butir agregasi dari sumber yang sama:
fitur **bulanan** (30 baris) untuk eksperimen clustering, dan pengeluaran
**harian** (10.950 baris pada dataset IDR, 920 baris pada dataset lama) untuk
pemodelan pengeluaran harian.

## Alur Kerja

1. Dataset mentah ditempatkan di `data/raw/`. Dataset utama adalah
   `expenses_idr_synthetic.csv` (nominal IDR); `expenses.csv` (INR) tetap ada
   sebagai pembanding. Cara dataset IDR dibentuk beserta asumsinya ada di
   `data/raw/README_expenses_idr_synthetic.md`, dan dapat dihasilkan ulang
   dengan `scripts/generate_finmind_idr_dataset.py`.
2. `scripts/validate_idr_dataset.py` memeriksa kelayakan dataset sebelum masuk
   praproses (lihat [Memeriksa Kualitas Dataset](#memeriksa-kualitas-dataset-nominal-idr)).
3. `notebooks/01_exploration/01_expenses_eda.ipynb` memetakan pola data tanpa
   menulis file apa pun.
4. `notebooks/02_preprocessing/01_validate_expenses_dataset.ipynb` memeriksa
   kualitas dan kelayakan data.
5. `notebooks/02_preprocessing/02_prepare_expenses_clustering_data.ipynb`
   membentuk matriks fitur bulanan ke `data/processed/`.
6. `notebooks/02_preprocessing/03_prepare_daily_features.ipynb` mengagregasi
   transaksi menjadi pengeluaran harian per mahasiswa ke `data/processed/`.
7. `notebooks/03_clustering/02_expenses_kmeans_experiments.ipynb` menjalankan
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

# Satu mahasiswa pada tanggal tertentu (dataset IDR, padanan artefak produksi)
python scripts/predict_forecast.py --student SYNTH_001 --as-of 2025-12-31 --transactions data/raw/expenses_idr_synthetic.csv

# Pembanding baseline rata-rata global
python scripts/predict_forecast.py --method baseline_global_mean --transactions data/raw/expenses_idr_synthetic.csv
```

`--transactions` perlu disebut karena kedua skrip CLI masih memakai bawaan
`data/raw/expenses.csv` (dataset lama, nama seperti `Aarav`). Tanpa flag itu
perintahnya tetap berjalan, tetapi membaca data INR dan menghasilkan
`history_days` yang tidak ada pada dataset IDR.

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
$env:FINMIND_DATASET = "idr"   # wajib: sama dengan dataset artefak di models/
python scripts/verify_pipeline_parity.py
```

Skrip tersebut membangun ulang rantai praproses dari CSV mentah dataset terpilih
(`data/raw/expenses_idr_synthetic.csv` untuk `idr`), membandingkannya sel per sel
dengan tabel hasil notebook (selisih harus `0.000e+00`), memeriksa urutan 35 kolom
fitur terhadap artefak dan metadata, serta memastikan prediksi modul sama dengan
prediksi yang tercatat pada notebook.

`FINMIND_DATASET` **wajib** disebut karena artefak di `models/` dilatih pada
dataset IDR. Bila variabel itu tidak diisi, skrip memakai `legacy` dan akan
berhenti dengan pesan:

```text
Dataset terpilih tidak cocok dengan artefak di models/.
  FINMIND_DATASET=legacy -> expenses.csv
  Metadata artefak           -> expenses_idr_synthetic.csv
```

Pemeriksaan itu sengaja ada supaya salah dataset tidak tampil sebagai kegagalan
parity yang membingungkan.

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
python scripts/recommend.py --transactions data/raw/expenses_idr_synthetic.csv

# Satu mahasiswa pada tanggal tertentu (dataset IDR)
python scripts/recommend.py --student SYNTH_001 --as-of 2025-12-31 --transactions data/raw/expenses_idr_synthetic.csv

# Pembanding baseline rata-rata global
python scripts/recommend.py --method baseline_global_mean --transactions data/raw/expenses_idr_synthetic.csv
```

Hasil ditulis ke `outputs/metrics/recommendation_example.json` dengan empat blok:
`schema_version`, `model` (nama, status kelayakan, toleransi, peringatan
penyajian), `input`, `rules` (aturan klasifikasi yang dipakai), dan
`recommendations` (satu objek per mahasiswa). Kode keluar sama dengan skrip
prediksi: `0` berhasil, `1` kesalahan lain, `2` input tidak valid, `3` riwayat
kurang dari 28 hari.

**Batas yang disengaja.** Keluaran ini **tidak** memuat saran tindakan seperti
"kurangi jajan 15%". Data hanya memuat 30 mahasiswa sintetis selama ~11 bulan,
sehingga tidak ada dasar normatif untuk menyatakan berapa yang *seharusnya*
dikeluarkan. Alasan lengkapnya ada pada keputusan **D3** di
[`docs/DECISIONS.md`](docs/DECISIONS.md).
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
# rekomendasi satu mahasiswa (server membaca data/raw/expenses.csv)
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/recommend' -Method Post `
  -ContentType 'application/json' -Body '{"student":"Aarav"}' |
  ConvertTo-Json -Depth 5

# prediksi pada tanggal dasar tertentu dengan metode baseline
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/predict' -Method Post `
  -ContentType 'application/json' `
  -Body '{"student":"Priya","as_of":"2024-12-10","method":"baseline_global_mean"}' |
  ConvertTo-Json -Depth 5
```

Server membaca `data/raw/expenses.csv` (dataset lama, nama seperti `Aarav`) bila
`transactions` tidak dikirim, sama seperti CLI. Karena itu `{"student":"SYNTH_001"}`
tanpa `transactions` akan dijawab `200` dengan `status: "INSUFFICIENT_HISTORY"` —
nama itu tidak ada pada dataset lama. Untuk memakai data IDR, kirim riwayat
transaksi lewat `transactions` pada badan permintaan.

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
$env:FINMIND_DATASET = "idr"
$env:FINMIND_TRAINED_AT = "2026-12-01 19:56:06"
jupyter nbconvert --to notebook --execute --inplace notebooks/04_forecasting/02_train_evaluate_forecaster.ipynb
```

`FINMIND_TRAINED_AT` menjadi satu-satunya sumber waktu untuk `trained_date` pada
`expense_forecaster.joblib`, `forecast_metadata.json`, dan baris "Tanggal
Eksekusi" pada `forecast_evaluation_report.md`. Tanpa variabel tersebut notebook
memakai `datetime.now()` seperti biasa.

Untuk membuktikan determinisme (mode `--full` butuh sekitar satu menit karena
notebook dieksekusi dua kali):

```powershell
$env:FINMIND_DATASET = "idr"                   # wajib: sama dengan dataset artefak
python scripts/verify_determinism.py           # lapis inferensi, beberapa detik
python scripts/verify_determinism.py --full    # inferensi + pelatihan
```

Skrip mengunci waktu pelatihan ke nilai yang sudah tercatat pada metadata,
sehingga eksekusi ulang tidak mengubah artefak yang ada. Hasil yang diharapkan:
**11/11** pemeriksaan pada mode cepat dan **14/14** pada mode `--full`.

Batas yang perlu diketahui:

- `forecast_model_comparison.csv`, `idr_evaluation_metrics.json`,
  `idr_baseline_metrics.json`, `forecast_vs_actual.png`,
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

## Memeriksa Kualitas Dataset (Nominal IDR)

`scripts/validate_idr_dataset.py` adalah gerbang antara dataset mentah dan
praproses. Dataset yang akan dipakai harus lolos pemeriksaan di sini lebih dulu,
sehingga kesalahan data tertangkap sebelum menjadi fitur model.

```bash
# dataset bawaan (data/raw/expenses_idr_synthetic.csv) + laporan JSON & Markdown
python scripts/validate_idr_dataset.py

# dataset lain, mis. dataset lama sebagai pembanding
python scripts/validate_idr_dataset.py --data data/raw/expenses.csv

# tanpa menulis laporan
python scripts/validate_idr_dataset.py --no-report --no-json
```

Kode keluar `0` bila seluruh pemeriksaan lulus, `1` bila ada yang gagal — jadi
skrip ini dapat dipakai langsung di alur otomatis.

Satu kali jalan menghasilkan **dua berkas**, keduanya otomatis dan tidak boleh
disunting manual:

| Berkas | Isi | Untuk siapa |
| --- | --- | --- |
| `outputs/validation/idr_dataset_validation.json` | ringkasan terstruktur: jumlah transaksi, mahasiswa, periode, distribusi kategori, statistik nominal, status tiap pemeriksaan | dibaca program / diolah lagi |
| `outputs/reports/dataset_idr_validation_report.md` | versi naratif dari data yang sama, plus tabel per kategori | dibaca manusia |

Berkas JSON **tetap ditulis ketika validasi gagal**, dengan `"status": "gagal"`,
supaya kegagalan terekam dan bisa dilacak. Pada keadaan itu `ringkasan`,
`statistik_nominal`, dan `distribusi_kategori` bernilai `null` — statistik atas
data yang belum layak hanya menyesatkan. Untuk kasus berkas tidak ditemukan,
yang dicatat hanya satu pemeriksaan `Berkas dapat dibaca` yang gagal.

### Enam belas pemeriksaan

| No | Pemeriksaan | Sifat |
| ---: | --- | --- |
| 1-3 | Kolom wajib ada, tidak ada kolom tak dikenal, urutan kolom sesuai kontrak | wajib lulus |
| 4-6 | Tidak ada nilai kosong, nama mahasiswa terisi, kategori terisi | wajib lulus |
| 7-8 | Tanggal berformat `YYYY-MM-DD` **dan** ada pada kalender | wajib lulus |
| 9-12 | Nominal terbaca angka, tidak negatif, tidak nol, maksimal dua desimal | wajib lulus |
| 13-15 | Tidak ada kategori tak dikenal, ketujuh kategori terwakili, penulisan konsisten | wajib lulus |
| 16 | `preprocessing.validate_transactions` menerima seluruh baris | wajib lulus |

Pemeriksaan nomor 16 menjalankan **praproses sungguhan** atas tabel mentah, jadi
dataset dinyatakan layak hanya bila benar-benar diterima pipeline — bukan
sekadar lolos pemeriksaan skrip ini.

### Isi berkas JSON

Kunci tingkat atasnya sengaja stabil agar dapat dibaca skrip lain:

| Kunci | Isi |
| --- | --- |
| `status` | `"lulus"` atau `"gagal"` |
| `dataset` | `path`, `nama_berkas`, `ukuran_byte` |
| `validasi` | `jumlah_pemeriksaan`, `lulus`, `gagal` |
| `kategori_resmi` | tujuh kategori kontrak, urut sesuai praproses |
| `format_tanggal` | `%Y-%m-%d` |
| `ringkasan` | jumlah transaksi & mahasiswa, `periode` (mulai, selesai, jumlah hari & bulan), `sel_mahasiswa_hari`, `cakupan_pct`, `hari_aktif_per_mahasiswa`, `duplikat_persis`, `total_nominal`, `transaksi_per_bulan` |
| `statistik_nominal` | `total`, `rata_rata`, `std`, `min`, `q1`, `median`, `q3`, `max` |
| `distribusi_kategori` | satu entri per kategori: jumlah transaksi, porsi transaksi & nominal, total, rata-rata, median, std, min/q1/q3/max, `outlier_iqr` |
| `jumlah_transaksi_per_kategori` | hasil `value_counts()`, ketujuh kategori selalu muncul |
| `describe_nominal_per_kategori` | hasil `groupby("category")["amount"].describe()`, angka identik dengan pandas |
| `pemeriksaan` | 16 butir: `nama`, `lulus`, `keterangan` |
| `catatan` | tiga batas yang disengaja (lihat di bawah) |

Angka statistik dihitung dari kolom `amount` setelah dikonversi ke numerik, dan
`sample_values`/`describe` sengaja dibaca dari tabel yang sudah diperiksa agar
tidak ada artefak `<NA>` yang masuk ke laporan.

**Lolos pemeriksaan teknis tidak membuktikan bahwa distribusi sintetis ini
mewakili perilaku nyata mahasiswa Indonesia.** Seluruh distribusi nominal dan
kategori adalah asumsi generator `scripts/generate_finmind_idr_dataset.py`;
yang dibuktikan validasi hanyalah bahwa data itu **konsisten secara teknis** dan
dapat diterima pipeline.

### Duplikat dan outlier: dilaporkan, tidak digagalkan

- **Duplikat persis** (495 baris pada dataset IDR) tidak menggagalkan validasi
  dan tidak dihapus. Dua transaksi Food pada hari yang sama dengan kategori dan
  nominal sama adalah kejadian wajar, dan praproses menjumlahkannya saat
  agregasi harian.
- **Outlier nominal per kategori** diukur dengan pagar IQR (1,5 x IQR) dan hanya
  dilaporkan. Pengeluaran *lumpy* seperti biaya medis dan tagihan utilitas
  bulanan memang wajar menjadi outlier.

### Dataset ini sintetis

Angka yang dilaporkan adalah **asumsi generator**
(`scripts/generate_finmind_idr_dataset.py`), bukan deskripsi pengeluaran
mahasiswa Indonesia. Rinciannya ada di
[`data/raw/README_expenses_idr_synthetic.md`](data/raw/README_expenses_idr_synthetic.md).

Model **belum tervalidasi pada transaksi nyata**. Seluruh metrik diukur pada
*test set* yang dibangkitkan generator yang sama, sehingga yang terbukti adalah
kemampuan model mempelajari pola dataset sintetis — bukan kemampuannya
memprediksi pengeluaran mahasiswa Indonesia sungguhan. Model berstatus prototipe
(`LAYAK_PROTOTIPE_V1`), bukan model siap produksi.

### Kompatibilitas dengan praproses: kontrak 35 fitur tidak berubah

Lolos validasi berarti dataset **konsisten secara teknis**. Pertanyaan berikutnya
adalah apakah ia **masih dapat diproses tanpa mengubah kontrak model**. Jawabannya
ya, dan itu diuji, bukan diasumsikan:

```bash
python scripts/verify_dataset_feature_contract.py
```

Skrip itu memakai jalur bawaan `data/raw/expenses_idr_synthetic.csv` (IDR) dan
`data/raw/expenses.csv` (pembanding lama); keduanya dapat diganti lewat
`--idr` dan `--legacy`.

Skrip itu menjalankan seluruh rantai praproses pada dataset IDR **dan** dataset
lama, lalu memeriksa 28 hal. Yang terpenting:

| Aspek | Hasil pada dataset IDR |
| --- | --- |
| `preprocessing.load_transactions` | diterima — 29.888 transaksi, 30 mahasiswa, 2025-01-01 s.d. 2025-12-31 |
| `amount_cents` | representasi sen, `int64` — 72.538.800.000 sen = 725.388.000 nominal |
| Agregasi per mahasiswa | tidak tercampur — total per mahasiswa dari transaksi = total dari tabel harian |
| Tujuh kategori | semuanya terbentuk, dan `total_expense` = jumlah ketujuhnya |
| `FEATURE_COLUMNS` | **35 kolom, nama dan urutan identik** dengan dataset lama |
| Artefak model | 35 fitur modul = `feature_columns` pada `models/expense_forecaster.joblib` |
| `NaN` pada fitur | hanya di 27 baris pertama tiap mahasiswa (warmup jendela 28 hari) |

Karena kontraknya sama, `src/finmind_ml/preprocessing.py` **tidak diubah** dan
`PREPROCESSING_VERSION` tetap `1.0.0`. Yang berbeda antar dataset hanya
**nilainya**, dan itu memang diharapkan: nominal IDR bukan nominal INR.

```text
dataset lama :  1.816 transaksi →   920 baris harian →    885 baris training →   750 siap latih
dataset IDR  : 29.888 transaksi → 10.950 baris harian → 10.740 baris training → 9.930 siap latih
```

Artefak di `models/` kini **dilatih ulang pada dataset IDR** (`FINMIND_DATASET=idr`
pada notebook 02). Pemisahan **kronologis 70/15/15** dihitung dari data, bukan
tanggal tetap, dengan **purge 7 hari di setiap batas**:

| Kelompok | Rentang tanggal acuan | Hari | Baris |
| --- | --- | ---: | ---: |
| Latih | 2025-01-28 s.d. 2025-09-01 | 217 | 6.510 |
| Purge 1 (dibuang) | 2025-09-02 s.d. 2025-09-08 | 7 | 210 |
| Validasi | 2025-09-09 s.d. 2025-10-28 | 50 | 1.500 |
| Purge 2 (dibuang) | 2025-10-29 s.d. 2025-11-04 | 7 | 210 |
| Uji | 2025-11-05 s.d. 2025-12-24 | 50 | 1.500 |

Konfigurasi model dipilih memakai **validation RMSE**; data uji dipakai sekali
untuk pelaporan. Ringkasannya dibekukan ke
`outputs/splits/idr_split_summary.json`. Model terpilih **Random Forest
Regressor** dengan test RMSE 108462.29, MAE 84815.43, dan WAPE 18.62% —
mengungguli baseline terbaik (Student Train Mean, RMSE 132485.55). Alasannya
dicatat pada **D6**, **D7**, dan **D8** di
[`docs/DECISIONS.md`](docs/DECISIONS.md).

Angka di atas tidak diketik manual: keduanya dibekukan ke berkas metrik khusus
dataset IDR, terpisah dari metrik dataset lama.

| Berkas | Isi |
| --- | --- |
| `outputs/metrics/idr_evaluation_metrics.json` | RMSE/MAE/WAPE model terpilih, jumlah sampel & mahasiswa, periode uji (2025-11-05 s.d. 2025-12-24), path + SHA-256 dataset, metode split, `purge_days`, dan toleransi operasional |
| `outputs/metrics/idr_baseline_metrics.json` | Tiga baseline (naif, global mean, student mean) diukur pada test set dan target yang **sama**, baseline terbaik, serta `ml_beats_baseline` sebagai hasil perbandingan |

`ml_beats_baseline` dihitung dari `test_rmse` model terpilih terhadap baseline
terbaik (`108462.29 < 132485.55`), bukan ditetapkan manual. Baseline memakai
`test_df` dan kolom `target_expense_next_7d` yang sama dengan model, sehingga
perbandingannya setara.

### Integritas dan cadangan artefak

`models/forecast_metadata.json` mencatat `artifact.sha256`, yaitu SHA-256 isi
`models/expense_forecaster.joblib` yang benar-benar ditulis. Ukuran berkas saja
tidak cukup: dua artefak berbeda dapat berukuran sama. Dengan hash ini, klaim
"berkas yang dimuat API = berkas yang dievaluasi" dapat dibuktikan, dan
`scripts/verify_determinism.py` memeriksanya pada setiap eksekusi.

Sebelum artefak produksi ditimpa, notebook menyalin artefak sebelumnya ke
`models/backup/` dengan nama memuat `trained_date` artefak lama:

```
models/backup/expense_forecaster__2026-12-01_19-56-06__Random_Forest_Regressor.joblib
models/backup/forecast_metadata__2026-12-01_19-56-06.json
```

Direktori itu di-`.gitignore` karena berfungsi sebagai jalur kembali lokal, bukan
artefak sumber. Rollback dilakukan manual dengan menyalin berkas cadangan kembali
ke `models/`.

Arsitektur model utama FinMind-ML adalah **Linear Regression**. Model itu dilatih
ulang pada dataset IDR dan disimpan sebagai artefak **kandidat**
(`models/expense_forecaster_candidate.joblib`), terpisah dari artefak produksi.
Hasilnya: test RMSE 185757.41, MAE 162213.45, WAPE 35.61% — **belum** mengungguli
baseline, sehingga tidak dipromosikan (D9, O4). Perbandingan angkanya dibekukan di
`outputs/metrics/candidate_vs_production.json`; artefak produksi tidak berubah.

### Daftar kategori terkunci

Skrip membandingkan daftar kategorinya dengan
`preprocessing.RAW_CATEGORIES` saat diimpor dan berhenti dengan `RuntimeError`
bila keduanya berbeda. Dengan begitu penambahan kategori di praproses tidak
pernah membuat dataset dilaporkan "lulus" memakai daftar kategori yang basi.

## Kebijakan .gitignore

- `.venv/` diabaikan karena dapat dibuat ulang dari `requirements.txt`.
- Cache Python dan checkpoint notebook diabaikan.
- `.env` diabaikan karena dapat memuat konfigurasi rahasia.
- `outputs/metrics/**/*.csv` diabaikan, kecuali
  `outputs/metrics/forecast_inference_example.csv` yang sengaja dilacak sebagai
  contoh keluaran inferensi pada dokumentasi.
- `outputs/metrics/recommendation_example.json` juga dilacak karena menjadi contoh
  keluaran rekomendasi sekaligus calon kontrak API.
- `outputs/reports/*.md` **sengaja dilacak**, termasuk
  `dataset_idr_validation_report.md`, sama seperti
  `forecast_evaluation_report.md`. Berkas ini adalah hasil yang dibangkitkan
  ulang, jadi jangan disunting manual.
- `outputs/validation/*.json` juga **sengaja dilacak** (mis.
  `idr_dataset_validation.json`). Berkas ini bukti keadaan dataset pada saat
  diperiksa, sehingga berguna dibandingkan antar perubahan dataset.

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
- [x] Dataset IDR sintetis tersedia beserta dokumentasi dan generatornya (`data/raw/expenses_idr_synthetic.csv`).
- [x] Gerbang validasi dataset IDR sebelum praproses (`scripts/validate_idr_dataset.py`).
- [x] Bukti dataset IDR menghasilkan kontrak 35 fitur yang sama (`scripts/verify_dataset_feature_contract.py`).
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
- [x] Pelatihan ulang artefak kandidat Linear Regression, fit Training-only, tanpa menimpa produksi (`models/expense_forecaster_candidate.joblib`, §10b notebook 02; D9).
- [x] Prediksi dari terminal (`scripts/predict_forecast.py`).
- [x] Bukti kesesuaian fitur modul dengan training (`scripts/verify_pipeline_parity.py`).
- [x] Bukti determinisme dan reproduksibilitas artefak (`scripts/verify_determinism.py`).
- [x] Keputusan formal D0–D9 beserta alasannya (`docs/DECISIONS.md`).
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

