# Serah Terima — Modul Forecasting FinMind ML

Dokumen ini merangkum keadaan modul forecasting pada commit terakhir, cara
memverifikasinya, batasan yang diketahui, dan pekerjaan yang sengaja belum
dikerjakan. Pembaca sasaran: anggota tim berikutnya yang harus menjalankan,
merawat, atau melanjutkan modul ini tanpa bertanya ke penulisnya.

## 1. Ringkasan

Model forecasting sudah dapat dipakai **tanpa notebook**. Empat jalur tersedia:

| Kebutuhan | Cara pakai |
| --- | --- |
| Prediksi cepat dari terminal | `python scripts/predict_forecast.py` |
| Rekomendasi anggaran dari terminal | `python scripts/recommend.py` |
| Prediksi/rekomendasi dari kode Python | `from finmind_ml import preprocessing, forecasting, recommendation` |
| Membangun ulang artefak | jalankan notebook 04 (lihat §3) |

Rantai pemakaiannya: `data/raw/expenses.csv` → `finmind_ml.preprocessing` →
`finmind_ml.forecasting` + `models/expense_forecaster.joblib` → CSV prediksi →
`finmind_ml.recommendation` → JSON rekomendasi.

**Hasil ilmiah yang harus dibaca apa adanya.** Model terpilih Linear Regression
dengan Test RMSE **166.34**, MAE **136.62**, dan WAPE **29.09%**. Baseline
terbaik (Student Train Mean) mencapai RMSE **165.67**, sehingga
`ml_beats_baseline: false` dan status artefak
`LAYAK_PROTOTIPE_V1_NILAI_TAMBAH_ML_BELUM_TERBUKTI`. Artinya: pipeline benar dan
prediksi boleh dipakai sebagai estimasi anggaran berinterval ±205 nominal, tetapi
**tidak boleh dipromosikan** sebagai model yang mengungguli baseline.

Rekomendasi yang dibangun di atas prediksi **tidak** menambah angka baru: ia hanya
membandingkan proyeksi dengan laju 28 hari terakhir dan **tidak** memberi saran
tindakan. Dasar pembatasannya ada pada keputusan **D2** dan **D3** di
[`DECISIONS.md`](DECISIONS.md).

## 2. Verifikasi dalam lima menit

Jalankan dari akar repo, di dalam `.venv/` yang aktif:

| Perintah | Hasil yang diharapkan |
| --- | --- |
| `python scripts/verify_pipeline_parity.py` | `29 lulus / 0 gagal`, selisih nilai `0.000e+00` |
| `python scripts/verify_recommendation_parity.py` | `29 lulus / 0 gagal`, selisih nilai `0.000e+00` |
| `python scripts/verify_determinism.py` | `11 lulus / 0 gagal` (beberapa detik) |
| `python scripts/verify_determinism.py --full` | `14 lulus / 0 gagal` (sekitar satu menit) |
| `python scripts/predict_forecast.py` | tabel 5 prediksi, status kelayakan tercetak, exit `0` |
| `python scripts/recommend.py` | tabel 5 rekomendasi, `recommendation_example.json` ditulis, exit `0` |

Kode keluar ketiga skrip verifikasi: `0` bila seluruh pemeriksaan lulus, `1` bila
ada yang gagal. Kedua skrip CLI memakai kode `0`–`3` (lihat §5.4).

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
python scripts/verify_recommendation_parity.py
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
| `data/raw/expenses.csv` | sumber manual (privat) | seluruh rantai | **ya** — lihat catatan di bawah |
| `data/processed/expenses_daily_aggregated.csv` | notebook `03_prepare_daily_features` | notebook `01_build_forecast_dataset` | **ya** |
| `data/processed/expenses_daily_features.csv` | notebook `03_prepare_daily_features` | notebook `01_build_forecast_dataset` | **ya** |
| `data/processed/forecast_training.csv` | notebook `01_build_forecast_dataset` | notebook `02_train_evaluate_forecaster` | **ya** |
| `models/expense_forecaster.joblib` | notebook `02_train_evaluate_forecaster` | `finmind_ml.forecasting`, CLI | ya |
| `models/forecast_metadata.json` | notebook `02_train_evaluate_forecaster` | `finmind_ml.forecasting`, CLI | ya |
| `outputs/metrics/forecast_model_comparison.csv` | notebook `02_train_evaluate_forecaster` | laporan, dokumentasi | **ya** |
| `outputs/figures/forecast_vs_actual.png` | notebook `02_train_evaluate_forecaster` | laporan | **ya** |
| `outputs/reports/forecast_evaluation_report.md` | notebook `02_train_evaluate_forecaster` | laporan | ya |
| `outputs/metrics/forecast_inference_example.csv` | `scripts/predict_forecast.py` | contoh keluaran di dokumentasi | ya (sengaja) |
| `outputs/metrics/recommendation_example.json` | `scripts/recommend.py` | contoh keluaran, calon kontrak API | ya (sengaja) |

**Koreksi terhadap versi sebelumnya dokumen ini.** Tabel ini dulu menyatakan bahwa
`data/raw/expenses.csv`, `data/processed/*.csv`,
`outputs/metrics/forecast_model_comparison.csv`, dan
`outputs/figures/forecast_vs_actual.png` **tidak** dilacak. Itu keliru. `git
ls-files` menunjukkan semuanya dilacak, karena dua sebab:

1. Pola `data/raw/*.csv` dan `data/processed/*.csv` di `.gitignore` **dikomentari**,
   jadi tidak pernah berlaku.
2. `.gitignore` tidak mengeluarkan berkas yang sudah pernah di-commit.
   `forecast_vs_actual.png` tetap terlacak meskipun polanya tertulis.

Konsekuensinya penting: **`.gitignore` bukan pengaman untuk data mentah.** Bila
dataset itu bersifat pribadi, berkas harus dikeluarkan dengan `git rm --cached`
disertai persetujuan pemilik repo. Itu keputusan yang tercatat sebagai butir
**O1** pada [`DECISIONS.md`](DECISIONS.md) dan sengaja belum diambil di sini.
Selama belum diputuskan, dokumen ini menuliskan keadaan yang sebenarnya.

**Jangan menyunting artefak secara manual.** `expense_forecaster.joblib`,
`forecast_metadata.json`, dan CSV/PNG/JSON hasil program adalah keluaran program.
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
| `0` | seluruh prediksi/rekomendasi berhasil |
| `1` | kesalahan lain (artefak/metadata hilang, error tak terduga) |
| `2` | input transaksi tidak valid (berkas hilang, kolom/nilai salah, `--as-of` tidak valid) |
| `3` | riwayat belum cukup (< 28 hari); baris tetap ditulis dengan status `INSUFFICIENT_HISTORY` dan nilai prediksi kosong (`NaN` pada CSV, `null` pada JSON) |

### 5.5 Kontrak rekomendasi

Modul `finmind_ml.recommendation` **tidak** memprediksi sendiri. Ia memanggil
`forecasting.predict_batch`, lalu menambah empat hal yang semuanya dapat
diturunkan dari artefak atau kolom fitur:

| Butir | Rumus | Sumber |
| --- | --- | --- |
| Laju 28 hari (`recent_weekly_pace`) | `expense_sum_28d / 4` | kolom fitur 28 hari |
| Deviasi nominal | `predicted_total - recent_weekly_pace` | prediksi + laju |
| Deviasi persen | `deviasi / laju × 100`, `null` bila laju `0` | prediksi + laju |
| Klasifikasi (`level`) | `\|deviasi\| ≤ toleransi` → sejalan; selain itu mengikuti tanda | `1,5 × MAE` artefak |

Nilai `level`: `DI_ATAS_RATA_RATA_28D`, `SEJALAN_DENGAN_RATA_RATA_28D`,
`DI_BAWAH_RATA_RATA_28D`. Pembagi `4` berasal dari `28 hari ÷ 7 hari`, bukan angka
bebas; keduanya diturunkan dari `preprocessing.ROLLING_WINDOWS` dan
`preprocessing.HORIZON_DAYS`.

**Yang sengaja tidak ada.** Tidak ada saran tindakan ("kurangi jajan 15%"),
tidak ada alokasi per kategori, dan tidak ada ambang naik/turun yang dikarang
sendiri. Alasannya ada pada keputusan **D3** di [`DECISIONS.md`](DECISIONS.md).
`verify_recommendation_parity.py` memindai keluaran terhadap daftar kata yang
menandakan saran tindakan, sehingga batas ini ikut terjaga oleh pengujian.

Keluaran `scripts/recommend.py` berbentuk JSON dengan lima kunci puncak:
`schema_version`, `model`, `input`, `rules`, dan `recommendations`. Setiap entri
memuat `usage_warning` dan `model_status`, sehingga peringatan penyajian tidak
dapat hilang saat dipindahkan ke lapisan API.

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
| T7 | Determinisme dan reproduksibilitas | selesai | `verify_determinism.py` 11/11 (cepat) dan 14/14 (`--full`) |
| T8 | Serah terima dan dokumentasi | selesai | `README.md` + dokumen ini |
| T9 | Bukti kesesuaian + commit | selesai | commit `21e7690` pada `main` (T7/T8) |
| T10 | Keputusan formal D0–D4 | selesai | `docs/DECISIONS.md`; D2 menolak opsi cluster, D3 membatasi bentuk keluaran |
| T11 | Modul + CLI rekomendasi | selesai | `src/finmind_ml/recommendation.py`, `scripts/recommend.py`, exit `0`–`3` teruji |
| T12 | Parity rekomendasi | selesai | `verify_recommendation_parity.py` 29/29, selisih `0.000e+00` |
| T13 | API FastAPI + klien Flutter | **belum** | ditunda dengan syarat tertulis, lihat §8.3 (keputusan D4) |

Nomor tahap di atas adalah penomoran kerja internal, bukan kutipan dokumen
spesifikasi resmi. Isinya yang penting: T0–T3 (ilmiah) dan T5–T12
(produktivisasi + rekomendasi) selesai; yang belum adalah **T4** (validasi
walk-forward) dan **T13** (API + antarmuka). Pekerjaan T10–T12 pada tabel ini
belum di-commit saat dokumen ditulis.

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
10. **Rekomendasi bukan nasihat keuangan.** Angka `DI_ATAS`/`DI_BAWAH` hanya
    membandingkan proyeksi dengan kebiasaan belanja mahasiswa itu sendiri selama
    28 hari terakhir. Tidak ada standar eksternal, tidak ada anggaran resmi, dan
    tidak ada dasar normatif untuk menyatakan berapa yang *seharusnya*
    dikeluarkan. Modul ini karena itu tidak mengeluarkan saran tindakan.
11. **Rekomendasi mewarisi seluruh batas forecasting.** Ia memakai prediksi yang
    sama, jadi ikut terkena sampel kecil, pengeluaran *lumpy*, dan
    `ml_beats_baseline: false`. Bila angka prediksi tidak layak dipromosikan,
    angka turunannya juga tidak.
12. **Klasifikasi `SEJALAN` bukan berarti "aman".** Toleransi `±205` nominal
    adalah `1,5 × MAE` data uji, sehingga `SEJALAN` hanya berarti selisihnya
    lebih kecil daripada galat model — bukan bahwa anggarannya cukup.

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

### 8.2 Fitur rekomendasi — **sudah diputuskan** (D2)

Keputusan: **berbasis prediksi + aturan anggaran**. Opsi cluster **ditolak**, dan
penolakannya bersandar pada hasil eksperimen sendiri, bukan pada preferensi:

- `notebooks/03_clustering/02_expenses_kmeans_experiments.ipynb` menyatakan
  eksplisit agar `kmeans.joblib`/`scaler.joblib` tidak disimpan, API tidak dibuat,
  dan K-Means tidak diintegrasikan ke Flutter berdasarkan hasil tersebut.
- Satu ambang `Food > 1.034,44` mereproduksi **100%** label nominal `k=2`. Yang
  terbentuk adalah pembanding satu fitur, bukan segmentasi tujuh kategori.
- Setelah `StandardScaler`, Silhouette turun ke **0,1584** (di bawah ambang 0,25)
  dan dominasi berpindah ke `Clothing`. Masalahnya bukan skala, melainkan tidak
  adanya struktur multi-kategori pada 30 baris data.
- Artefak pendukungnya memang tidak ada: `expenses_monthly_features.csv`,
  `kmeans.joblib`, `scaler.joblib`, dan `expenses_cluster_assignments.csv`
  seluruhnya absen dari repo.

Konsekuensinya workstream menyusut: tanpa produktivisasi clustering dan tanpa
artefak baru. Rekomendasi dibangun langsung di atas `expense_forecaster.joblib`
(lihat §5.5). Opsi cluster hanya boleh dibuka kembali bila ada data lebih banyak
**dan** representasi fitur alternatif lolos seluruh aturan notebook 03.

Rincian dan konsekuensi formalnya: keputusan **D2** pada
[`DECISIONS.md`](DECISIONS.md).

### 8.3 Lapisan API dan antarmuka — **ditunda dengan syarat** (D4)

FastAPI (`/predict`, `/recommend`) dan klien Flutter belum dibuat. Penghalang
sebelumnya (basis fitur rekomendasi) sudah hilang lewat 8.2; yang tersisa adalah
urutan kerja.

Syarat yang harus terpenuhi sebelum API dimulai:

1. `scripts/recommend.py` stabil dan bentuk JSON-nya tidak berubah lagi.
2. `verify_recommendation_parity.py` lulus penuh (29/29).
3. Keluaran JSON dianggap final sebagai calon kontrak endpoint.

Bila ketiganya terpenuhi, `api/main.py`, `api/schemas.py`, dan `api/test_api.py`
boleh dibuat, dan `fastapi` + `uvicorn` ditambahkan ke `requirements.txt` **pada
saat itu** — bukan sebelumnya, agar dependensi forecasting tetap ringan. Flutter
menyusul setelah kontrak API tidak berubah lagi.

Rincian: keputusan **D4** pada [`DECISIONS.md`](DECISIONS.md).

## 9. Urutan pekerjaan lanjut

Sudah selesai: keputusan D0–D4 (`DECISIONS.md`), modul rekomendasi, CLI
rekomendasi, dan skrip parity-nya. Yang tersisa, berurutan:

1. **Commit pekerjaan rekomendasi** bersama `docs/DECISIONS.md`, lalu kumpulkan
   bukti ke Notion: keluaran `verify_recommendation_parity.py`, transkrip
   `scripts/recommend.py`, dan isi `recommendation_example.json`.
2. **Putuskan O1** (§4): apakah `data/raw/expenses.csv` dan artefak hasil notebook
   tetap dilacak git. Bila data itu bersifat pribadi, keluarkan dengan
   `git rm --cached` — keputusan pemilik repo, bukan perubahan diam-diam.
3. **Bangun API** setelah syarat §8.3 terpenuhi: `api/main.py`, `api/schemas.py`,
   `api/test_api.py`, lalu tambahkan `fastapi` + `uvicorn` ke `requirements.txt`.
4. **Klien Flutter** setelah kontrak API tidak berubah lagi.
5. **T4** hanya bila data bertambah dan kriteria pada §8.1 sudah ditetapkan lebih
   dulu.

Jangan mengerjakan langkah 3 sebelum 1 dan 2 selesai: API yang dibangun di atas
kontrak yang masih bergerak akan ditulis ulang.

## 10. Aturan kerja yang harus dipegang

- **Jangan menyunting artefak biner/keluaran secara manual**: `.ipynb` notebook 02,
  `.joblib`, `.json`, `.csv`, dan `.png` dihasilkan program.
- **Notebook 02 diubah lewat `build_forecasting_notebook.py`**, lalu bangun ulang
  dan eksekusi ulang.
- **Setiap perubahan pada `src/finmind_ml/` wajib diikuti**
  `verify_pipeline_parity.py`, `verify_recommendation_parity.py`, dan
  `verify_determinism.py --full` sebelum commit.
- **Jangan menambahkan saran tindakan** ke keluaran rekomendasi. Kalimat seperti
  "kurangi jajan" tidak dapat ditelusuri ke satu angka di artefak, dan
  `verify_recommendation_parity.py` akan gagal karena memindai daftar kata
  terlarang. Alasan lengkapnya: keputusan **D3**.
- **Jangan mengarang ambang naik/turun.** Klasifikasi rekomendasi memakai
  toleransi artefak (`1,5 × MAE`), bukan persentase pilihan sendiri.
- **Jangan membuka kembali clustering** tanpa data lebih banyak dan tanpa
  representasi fitur yang lolos seluruh aturan notebook 03 (keputusan **D2**).
- **Jangan commit `data/raw/`** dan jangan menambahkan data pribadi ke repo.
  Perhatikan bahwa berkas lama **sudah** terlacak (§4); memperbaikinya butuh
  `git rm --cached` dan persetujuan pemilik repo.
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
| `src/finmind_ml/recommendation.py` | menyusun rekomendasi dari prediksi (laju 28 hari, deviasi, level) |
| `scripts/predict_forecast.py` | jalur terminal prediksi |
| `scripts/recommend.py` | jalur terminal rekomendasi, keluaran JSON |
| `scripts/verify_pipeline_parity.py` | bukti fitur modul = fitur training |
| `scripts/verify_recommendation_parity.py` | bukti rekomendasi = prediksi, tanpa angka baru |
| `scripts/verify_determinism.py` | bukti hasil dapat direproduksi |
| `docs/DECISIONS.md` | keputusan D0–D4 beserta alasan dan konsekuensinya |
| `build_forecasting_notebook.py` | sumber kebenaran notebook 02 |
| `outputs/reports/forecast_evaluation_report.md` | narasi hasil, keterbatasan, panduan integrasi |
| `outputs/metrics/recommendation_example.json` | contoh keluaran rekomendasi, calon kontrak API |

