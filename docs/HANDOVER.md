# Serah Terima — Modul Forecasting FinMind ML

Dokumen ini merangkum keadaan modul forecasting pada commit terakhir, cara
memverifikasinya, batasan yang diketahui, dan pekerjaan yang sengaja belum
dikerjakan. Pembaca sasaran: anggota tim berikutnya yang harus menjalankan,
merawat, atau melanjutkan modul ini tanpa bertanya ke penulisnya.

## 1. Ringkasan

Model forecasting sudah dapat dipakai **tanpa notebook**. Lima jalur tersedia:

| Kebutuhan | Cara pakai |
| --- | --- |
| Memeriksa kelayakan dataset IDR | `python scripts/validate_idr_dataset.py` |
| Menghasilkan ulang dataset IDR | `python scripts/generate_finmind_idr_dataset.py --overwrite` |
| Prediksi cepat dari terminal | `python scripts/predict_forecast.py` |
| Rekomendasi anggaran dari terminal | `python scripts/recommend.py` |
| Prediksi/rekomendasi dari kode Python | `from finmind_ml import preprocessing, forecasting, recommendation` |
| Membangun ulang artefak | jalankan notebook 04 (lihat §3) |

Rantai pemakaiannya: `data/raw/expenses_idr_synthetic.csv` →
`finmind_ml.preprocessing` → `finmind_ml.forecasting` +
`models/expense_forecaster.joblib` → CSV prediksi →
`finmind_ml.recommendation` → JSON rekomendasi. Dataset lama
`data/raw/expenses.csv` (nominal INR) tetap ada sebagai referensi dan pembanding,
dan masih dapat dipakai pada seluruh rantai yang sama.

**Hasil ilmiah yang harus dibaca apa adanya.** Model terpilih **Random Forest
Regressor** dengan Test RMSE **108462.29**, MAE **84815.43**, dan WAPE **18.62%**.
Baseline terbaik (Student Train Mean) mencapai RMSE **132485.55** (WAPE 23.22%),
sehingga `ml_beats_baseline: true` dan status artefak `LAYAK_PROTOTIPE_V1`
(5 dari 5 kriteria lolos). Artinya: prediksi boleh dipakai sebagai estimasi
anggaran berinterval ±127223 nominal, dan model **terbukti mengungguli baseline**
pada dataset IDR ini — tetapi tetap merupakan prototipe, bukan model produksi.

> **Batas klaim.** Seluruh angka di atas diukur pada *test set* yang dibangkitkan
> `scripts/generate_finmind_idr_dataset.py`, yaitu **data sintetis**. Angka itu
> membuktikan model belajar pola dataset tersebut, **bukan** bahwa model sudah
> tervalidasi pada transaksi nyata mahasiswa Indonesia. Validasi semacam itu
> menuntut data transaksi sungguhan yang belum tersedia (D6, D8).

Arsitektur yang diminta sebagai model utama adalah **Linear Regression**, dan
model itu sudah dilatih ulang pada dataset IDR dengan cakupan fitting Training
saja (§10b notebook 02). Hasilnya disimpan sebagai artefak **kandidat** yang
terpisah dari artefak produksi: Test RMSE **185757.41**, MAE **162213.45**, WAPE
**35.61%**, `ml_beats_baseline: false`, status `KANDIDAT_BELUM_DIPROMOSIKAN`.
Artefak produksi (`Random Forest`) **tidak ditimpa** — dibuktikan dengan SHA-256
sebelum dan sesudah penulisan yang identik. Konsekuensi dan alasannya ada pada
**D9** dan butir terbuka **O4**.

Rekomendasi yang dibangun di atas prediksi **tidak** menambah angka baru: ia hanya
membandingkan proyeksi dengan laju 28 hari terakhir dan **tidak** memberi saran
tindakan. Dasar pembatasannya ada pada keputusan **D2** dan **D3** di
[`DECISIONS.md`](DECISIONS.md).

## 2. Verifikasi dalam lima menit

Jalankan dari akar repo, di dalam `.venv/` yang aktif:

| Perintah | Hasil yang diharapkan |
| --- | --- |
| `python scripts/validate_idr_dataset.py` | `16/16 pemeriksaan lulus`, exit `0`, JSON + laporan Markdown ditulis |
| `python scripts/verify_dataset_feature_contract.py` | `28 lulus / 0 gagal` — dataset IDR menghasilkan 35 fitur yang sama dengan dataset lama |
| `python scripts/verify_pipeline_parity.py` | `15 lulus / 0 gagal`, selisih nilai `0.000e+00` |
| `python scripts/verify_recommendation_parity.py` | `29 lulus / 0 gagal`, selisih nilai `0.000e+00` |
| `python scripts/verify_determinism.py` | `12 lulus / 0 gagal` (beberapa detik) |
| `python scripts/verify_determinism.py --full` | `15 lulus / 0 gagal` (sekitar satu menit) |
| `python api/test_api.py` | `35 lulus / 0 gagal` (API = modul = CLI = golden file) |
| `python scripts/predict_forecast.py` | tabel 5 prediksi, status kelayakan tercetak, exit `0` |
| `python scripts/recommend.py` | tabel 5 rekomendasi, `recommendation_example.json` ditulis, exit `0` |

Kode keluar keempat skrip verifikasi: `0` bila seluruh pemeriksaan lulus, `1` bila
ada yang gagal. Kedua skrip CLI memakai kode `0`–`3` (lihat §5.4). Untuk mencoba
lapisan HTTP secara manual: `uvicorn api.main:app --port 8000`, lalu buka
`http://127.0.0.1:8000/docs`.

`scripts/validate_idr_dataset.py` memakai kode `0`/`1` seperti skrip verifikasi:
`0` berarti seluruh 16 pemeriksaan lulus, `1` berarti ada yang gagal atau berkas
tidak dapat dibaca. Skrip ini **tidak** memakai kode `2`/`3`, karena ia tidak
menghasilkan prediksi.

Sekali jalan skrip itu menulis **dua** berkas: JSON terstruktur di
`outputs/validation/idr_dataset_validation.json` (dibaca program; tetap ditulis
walau gagal, dengan `"status": "gagal"`) dan laporan naratif di
`outputs/reports/dataset_idr_validation_report.md`. Keduanya hasil program —
jangan disunting tangan. Flag `--no-json`/`--no-report` mematikan masing-masing.

## 3. Membangun ulang dari nol

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Langkah 0 - pastikan dataset IDR layak sebelum praproses (exit 0 = lulus)
# menulis outputs/validation/idr_dataset_validation.json + laporan Markdown
python scripts/validate_idr_dataset.py
# pastikan kontrak 35 fitur tidak berubah karena pergantian dataset
python scripts/verify_dataset_feature_contract.py

# Langkah 1 - bangun ulang notebook dari generator, lalu eksekusi.
# Notebook 02 membaca CSV MENTAH dataset terpilih (D7), jadi rantai kandidat di
# bawah hanyalah prasyarat untuk dataset lama / berkas antara di data/processed/:
#   notebooks/02_preprocessing/03_prepare_daily_features.ipynb
#   notebooks/04_forecasting/01_build_forecast_dataset.ipynb
python build_forecasting_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/04_forecasting/02_train_evaluate_forecaster.ipynb

# Langkah 2 - verifikasi (FINMIND_DATASET wajib sama dengan dataset artefak)
$env:FINMIND_DATASET = "idr"
python scripts/verify_pipeline_parity.py
python scripts/verify_recommendation_parity.py
python scripts/verify_determinism.py --full
```

Notebook `02_train_evaluate_forecaster.ipynb` **tidak lagi memerlukan**
`forecast_training.csv`: sejak D7 ia memanggil `preprocessing` untuk membangun
tabel fitur langsung dari CSV mentah. Notebook `01_validate_expenses_dataset.ipynb`
dan seluruh notebook `03_clustering/` juga tidak diperlukan untuk rantai
forecasting. Rantai dua notebook di atas tetap berlaku bila Anda ingin
menghasilkan ulang berkas antara di `data/processed/` (dipakai pembanding dataset
lama).

Bila `FINMIND_DATASET` tidak diisi, `verify_pipeline_parity.py` dan
`verify_determinism.py` memakai `legacy` dan akan berhenti dengan pesan
"Dataset terpilih tidak cocok dengan artefak di models/", bukan kegagalan parity
yang membingungkan.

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
| `data/raw/expenses_idr_synthetic.csv` | `scripts/generate_finmind_idr_dataset.py` | validasi IDR, seluruh rantai | **belum** — lihat catatan di bawah |
| `data/raw/expenses.csv` | sumber manual (privat) | pembanding, rantai lama | **ya** — lihat catatan di bawah |
| `data/processed/expenses_daily_aggregated.csv` | notebook `03_prepare_daily_features` | notebook `01_build_forecast_dataset` | **ya** |
| `data/processed/expenses_daily_features.csv` | notebook `03_prepare_daily_features` | notebook `01_build_forecast_dataset` | **ya** |
| `data/processed/forecast_training.csv` | notebook `01_build_forecast_dataset` | pembanding dataset lama; **tidak** dibaca notebook 02 sejak D7 | **ya** |
| `models/expense_forecaster.joblib` | notebook `02_train_evaluate_forecaster` | `finmind_ml.forecasting`, CLI | ya |
| `models/forecast_metadata.json` | notebook `02_train_evaluate_forecaster` | `finmind_ml.forecasting`, CLI | ya |
| `models/backup/expense_forecaster__<trained_date>__<model>.joblib` | notebook `02_train_evaluate_forecaster` (TAHAP 8) | **tidak** — cadangan rollback lokal | **tidak** (di-`.gitignore`) |
| `models/expense_forecaster_candidate.joblib` | notebook `02_train_evaluate_forecaster` (§10b, TAHAP 6) | **belum dipakai kode mana pun** — kandidat Linear Regression, menunggu D9/O4 | ya (sengaja) |
| `models/forecast_metadata_candidate.json` | notebook `02_train_evaluate_forecaster` (§10b) | pemeriksaan manual | ya (sengaja) |
| `outputs/metrics/candidate_vs_production.json` | notebook `02_train_evaluate_forecaster` (§10b) | bukti D9/O4 | ya (sengaja) |
| `outputs/metrics/forecast_model_comparison.csv` | notebook `02_train_evaluate_forecaster` | laporan, dokumentasi | **ya** |
| `outputs/metrics/idr_evaluation_metrics.json` | notebook `02_train_evaluate_forecaster` | metrik model terpilih pada dataset IDR (RMSE/MAE/WAPE, sampel, periode uji, `purge_days`, toleransi) | ya (sengaja) |
| `outputs/metrics/idr_baseline_metrics.json` | notebook `02_train_evaluate_forecaster` | tiga baseline IDR pada test set yang sama + bukti `ml_beats_baseline` | ya (sengaja) |
| `outputs/figures/forecast_vs_actual.png` | notebook `02_train_evaluate_forecaster` | laporan | **ya** |
| `outputs/reports/forecast_evaluation_report.md` | notebook `02_train_evaluate_forecaster` | laporan | ya |
| `outputs/reports/dataset_idr_validation_report.md` | `scripts/validate_idr_dataset.py` | laporan validasi dataset (naratif) | ya (sengaja) |
| `outputs/validation/idr_dataset_validation.json` | `scripts/validate_idr_dataset.py` | ringkasan validasi terstruktur | ya (sengaja) |
| `outputs/metrics/forecast_inference_example.csv` | `scripts/predict_forecast.py` | contoh keluaran di dokumentasi | ya (sengaja) |
| `outputs/metrics/recommendation_example.json` | `scripts/recommend.py` | contoh keluaran + **golden file** kontrak API (D5) | ya (sengaja) |

Berkas sumber lapisan API bukan artefak, sehingga tidak masuk tabel di atas:
`api/schemas.py` (salinan kontrak JSON), `api/main.py` (FastAPI), dan
`api/test_api.py` (bukti API = modul = CLI). Ketiganya hanya membaca artefak dan
tidak pernah menulis apa pun.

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

**Dataset IDR sintetis masih belum terlacak.** Saat dokumen ini ditulis,
`data/raw/expenses_idr_synthetic.csv` belum pernah di-commit sehingga muncul
sebagai `??` pada `git status`, meskipun polanya tidak diabaikan `.gitignore`.
Berkas ini bukan data pribadi dan aman untuk di-commit; perintahnya
`git add data/raw/expenses_idr_synthetic.csv`. Keputusan memasukkan dataset
tersebut ke repo ada pada pemilik repo, bukan pada skrip mana pun.

**Jangan menyunting artefak secara manual.** `expense_forecaster.joblib`,
`forecast_metadata.json`, dan CSV/PNG/JSON hasil program adalah keluaran program.
`finmind_ml.forecasting.load_metadata` memeriksa ulang sidik jari kolom fitur,
versi praproses, dan batas histori, lalu menolak metadata yang disunting tangan.

## 5. Kontrak teknis

### 5.1 Data dan pemisahan

Dua dataset mentah hidup berdampingan di `data/raw/`:

| Keterangan | `expenses_idr_synthetic.csv` (utama) | `expenses.csv` (lama) |
| --- | --- | --- |
| Asal | `scripts/generate_finmind_idr_dataset.py` | Student Expense Tracker |
| Skala nominal | IDR | INR |
| Jumlah transaksi | 29.888 | 1.816 |
| Jumlah mahasiswa | 30 (`SYNTH_001`–`SYNTH_030`) | 5 |
| Periode | 2025-01-01 s.d. 2025-12-31 | 2024-07-01 s.d. 2024-12-31 |
| Total nominal | 725.388.000 IDR | 66.685,98 INR |
| Rentang nominal | 3.000 – 424.000 IDR | 10,0 – 175,7 INR |
| Kategori | 7 resmi | 7 resmi |
| Duplikat persis | 495 (dilaporkan, tidak dihapus) | — |
| Validasi | `16/16 lulus` | `16/16 lulus` |

Kedua dataset lolos gerbang `scripts/validate_idr_dataset.py`. Rantai forecasting
yang menghasilkan artefak di `models/` kini dilatih pada dataset IDR
`data/raw/expenses_idr_synthetic.csv`; seluruh angka pada §5.3 berasal dari dataset
tersebut (dibangkitkan ulang pada TAHAP 4):

- Sumber: 29.888 transaksi, 30 mahasiswa, 1 Januari – 31 Desember 2025.
- Dataset harian agregasi: 10.950 baris; tabel fitur 10.950 baris × 39 kolom
  (10.740 baris latih model setelah *warmup*).
- *Warmup* dibuang: 27 hari pertama × 30 mahasiswa = **810 baris**, menyisakan
  **9.930 baris analisis** (331 hari × 30 mahasiswa, 2025-01-28 s.d. 2025-12-24).
- Pemisahan kronologis 70/15/15 dengan **purge 7 hari di setiap batas**
  (batas dihitung dari jumlah tanggal unik, bukan nama bulan):

  | Kelompok | Rentang tanggal acuan | Hari | Baris |
  | --- | --- | ---: | ---: |
  | Latih | 2025-01-28 s.d. 2025-09-01 | 217 | 6.510 |
  | Purge 1 (dibuang) | 2025-09-02 s.d. 2025-09-08 | 7 | 210 |
  | Validasi | 2025-09-09 s.d. 2025-10-28 | 50 | 1.500 |
  | Purge 2 (dibuang) | 2025-10-29 s.d. 2025-11-04 | 7 | 210 |
  | Uji | 2025-11-05 s.d. 2025-12-24 | 50 | 1.500 |

- Ringkasan pembagian dibekukan ke `outputs/splits/idr_split_summary.json`
  (batas tanggal, jumlah sampel, identitas dataset + hash, aturan purge,
  `split_version`), sehingga pembagian dapat diperiksa tanpa menjalankan ulang
  notebook.
- Konfigurasi model dipilih pada **validasi**; data uji dipakai sekali untuk
  laporan. Purge di kedua batas mencegah target 7 hari menembus kelompok
  berikutnya; sel "3b" notebook memverifikasinya ulang (lihat D8).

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
| Metrik seleksi | **Validation RMSE** (ditetapkan sebelum pelatihan) |
| Metrik pelaporan | Test RMSE / MAE / WAPE, diukur sekali pada data uji |
| Model terpilih | Random Forest Regressor |
| Test RMSE / MAE / WAPE | 108462.29 / 84815.43 / 18.62% |
| Baseline terbaik | Baseline (Student Train Mean), RMSE 132485.55 (WAPE 23.22%) |
| `ml_beats_baseline` | `true` |
| Kriteria kelayakan lolos | 5 dari 5 |
| Status | `LAYAK_PROTOTIPE_V1` |
| Toleransi tampilan | 1,5 × MAE ≈ ±127223 nominal (bukan interval kepercayaan) |
| Baseline rata-rata global | 466075.27 nominal (dipakai `--method baseline_global_mean`) |
| Artefak kandidat (Linear Regression) | Test RMSE 185757.41, MAE 162213.45, WAPE 35.61%; status `KANDIDAT_BELUM_DIPROMOSIKAN`; **tidak** dipakai API (D9, O4) |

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

### 5.6 Kontrak API (dibekukan D5)

| Endpoint | Isi | Sumber angka |
| --- | --- | --- |
| `GET /health` | status artefak + blok `model` | `forecasting.describe_artifact` |
| `POST /predict` | empat blok: `schema_version`, `model`, `input`, `predictions` | `forecasting.predict` |
| `POST /recommend` | lima blok, bentuk sama dengan `recommendation_example.json` | `recommendation.recommend` |

Masukan: `student` wajib; `as_of`, `method`, dan `transactions` opsional. Tanpa
`transactions`, riwayat dibaca dari `data/raw/expenses.csv`; dengan `transactions`,
riwayat divalidasi `preprocessing.validate_transactions` (aturan sama dengan jalur
CSV, termasuk pesan penolakan yang sama).

> **Catatan dataset bawaan.** `data/raw/expenses.csv` adalah **dataset lama**
> (5 mahasiswa, nominal INR, 2024) yang dipertahankan sebagai pembanding dan
> sebagai jalur uji tanpa kiriman klien (D5). Artefak produksi dilatih pada
> `data/raw/expenses_idr_synthetic.csv` (30 mahasiswa, IDR, 2025), sehingga nama
> seperti `SYNTH_001` **hanya** dikenali bila riwayat dikirim lewat
> `transactions`. Tanpa itu permintaan dijawab `200` +
> `status: "INSUFFICIENT_HISTORY"`, bukan galat.

| Kode | Arti |
| --- | --- |
| `200` | berhasil; juga untuk `status: "INSUFFICIENT_HISTORY"` dengan `predicted_total_expense_7d: null` |
| `422` | permintaan tidak memenuhi kontrak, atau transaksi kiriman klien tidak valid |
| `503` | artefak model atau berkas transaksi bawaan tidak dapat dibaca |

Dokumen JSON disusun `recommendation.build_payload()` — fungsi yang juga dipakai
`scripts/recommend.py` — sehingga API tidak mungkin menyimpang dari CLI. Tidak ada
pelatihan, penulisan data, atau ambang baru di lapisan ini. Bila bentuk berubah,
`schema_version` wajib naik dan `api/test_api.py` harus diperbarui.

**Verifikasi terhadap artefak terbaru.** `python api/test_api.py` → `35/35 lulus`.
Nilai yang dikembalikan API berasal langsung dari artefak, bukan angka tertanam:

| Endpoint | Bukti | Nilai |
| --- | --- | --- |
| `GET /health` | `model.name` / `status` / `tolerance_nominal` | `Random Forest Regressor` / `LAYAK_PROTOTIPE_V1` / `127223.14` |
| `POST /predict` | `tolerance` = `1,5 × MAE` artefak; `model_status` ikut | `127223.14`, `LAYAK_PROTOTIPE_V1` |
| `POST /recommend` | `POST /predict` = nilai `/recommend` | `529011.24` vs `529011.24` (selisih `0`) |

Perbandingan dengan golden file tetap memakai dataset lama (`Priya`) karena
`outputs/metrics/recommendation_example.json` sengaja dibekukan sebagai kontrak
D5, bukan karena API masih terikat dataset lama.

## 6. Status pekerjaan

| # | Tahap | Status | Bukti |
| --- | --- | --- | --- |
| T0 | Protokol seleksi ditetapkan sebelum pelatihan | selesai | Bagian 0 notebook 02 (metrik primer, aturan tie-break, kedudukan baseline) |
| T1 | Pemisahan kronologis 70/15/15 + purge 7 hari di setiap batas | selesai | 6.510 / 210 / 1.500 / 210 / 1.500 baris; `outputs/splits/idr_split_summary.json` |
| T2 | Baseline pembanding (naif, global mean, student mean) | selesai | `forecast_model_comparison.csv` |
| T3 | Verdict kelayakan objektif | selesai | 5 dari 5 kriteria; `ml_beats_baseline: true` |
| T4 | Validasi *walk-forward* / backtest bergulir | **belum** | sengaja ditunda, lihat §8 |
| T5 | Produktivisasi modul `src/finmind_ml/` | selesai | `verify_pipeline_parity.py` 15/15 (IDR), selisih `0.000e+00` |
| T6 | CLI + metadata inferensi | selesai | `predict_forecast.py`, exit `0`–`3` teruji semua jalur |
| T7 | Determinisme dan reproduksibilitas | selesai | `verify_determinism.py` 11/11 (cepat) dan 14/14 (`--full`) |
| T8 | Serah terima dan dokumentasi | selesai | `README.md` + dokumen ini |
| T9 | Bukti kesesuaian + commit | selesai | commit `21e7690` pada `main` (T7/T8) |
| T10 | Keputusan formal D0–D9 | selesai | `docs/DECISIONS.md`; D2 menolak opsi cluster, D3 membatasi bentuk keluaran, D7 memilih baca CSV mentah, D8 menetapkan purge 7 hari, D9 memisahkan artefak kandidat dari produksi |
| T11 | Modul + CLI rekomendasi | selesai | `src/finmind_ml/recommendation.py`, `scripts/recommend.py`, exit `0`–`3` teruji |
| T12 | Parity rekomendasi | selesai | `verify_recommendation_parity.py` 29/29, selisih `0.000e+00` |
| T13 | API FastAPI + klien Flutter | **sebagian** — API selesai, Flutter belum | `api/main.py`, `api/schemas.py`, `api/test_api.py` 35/35; Flutter menunggu kontrak dibekukan (D5) |
| T14 | Dataset IDR sintetis + dokumentasinya | selesai | `data/raw/expenses_idr_synthetic.csv` (29.888 baris), `scripts/generate_finmind_idr_dataset.py`, `data/raw/README_expenses_idr_synthetic.md` |
| T15 | Gerbang validasi dataset IDR | selesai | `scripts/validate_idr_dataset.py` 16/16 lulus pada kedua dataset; laporan di `outputs/reports/` |
| T16 | Notebook pelatihan membaca dataset IDR + verifikasi anti-kebocoran | selesai | Sel "3b" (5 pemeriksaan) di notebook 02; artefak `models/` dilatih ulang pada IDR (D7, D8) |
| T17 | Pelatihan ulang artefak kandidat (Linear Regression, fit Training-only) | selesai | Sel §5 + §10b notebook 02: 6.510 baris × 35 fitur, 4 pemeriksaan cakupan fitting lulus; `models/expense_forecaster_candidate.joblib` + `forecast_metadata_candidate.json`; produksi tidak berubah (SHA-256 identik); D9, O4 |

Nomor tahap di atas adalah penomoran kerja internal, bukan kutipan dokumen
spesifikasi resmi. Isinya yang penting: T0–T3 (ilmiah) dan T5–T12
(produktivisasi + rekomendasi) selesai; T13 selesai pada sisi API dan belum pada
sisi Flutter; yang belum sama sekali adalah **T4** (validasi walk-forward).
Pekerjaan T10–T12 pada tabel ini sudah di-commit (`71b3aeb`), sedangkan lapisan
API belum.

## 7. Batasan yang diketahui

1. **Nilai tambah ML kini terbukti, tetapi hanya pada data sintetis.** RMSE
   108462.29 vs baseline 132485.55 (WAPE 18.62% vs 23.22%). Selisih ini bermakna
   secara nominal, **bukan** bukti kinerja pada pengguna nyata: polanya dipelajari
   dari generator, bukan dari perilaku belanja sesungguhnya (D6).
2. **Sampel masih terbatas.** 30 mahasiswa × 331 hari. Jumlah subjek sudah jauh
   lebih baik daripada versi lama (5 mahasiswa), tetapi tetap jauh dari cukup untuk
   mengklaim generalisasi ke populasi mahasiswa luas.
3. **Toleransi bukan interval kepercayaan.** `lower_bound`/`upper_bound` adalah
   `1,5 × MAE` data uji (`±127223` nominal). Tidak ada asumsi distribusi di
   baliknya.
4. **Pengeluaran bersifat *lumpy*.** Lonjakan satu kali (mis. biaya medis) dapat
   membuat error satu periode jauh di atas MAE.
5. **Belum ada fitur kontekstual.** Tanggal uang saku, jadwal ujian, dan hari
   libur tidak tersedia, padahal ketiganya kemungkinan besar menjelaskan lonjakan.
6. **Kalender di luar rentang latih dinolkan.** `OneHotEncoder(handle_unknown="ignore")`
   membuat efek bulan yang belum pernah dilihat saat latihan menjadi nol. CLI
   mencetak `[CATATAN]` bila ini terjadi; jangan dianggap galat.
7. **Hanya satu jendela evaluasi.** Tanpa T4, performa hanya terukur pada satu
   periode uji di akhir rentang data (2025-11-05 s.d. 2025-12-24, 50 hari × 30
   mahasiswa). Klaim generalisasi lintas periode belum didukung.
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
    sama, jadi ikut terkena sampel terbatas, pengeluaran *lumpy*, dan sifat sintetis
    dataset. Bila angka prediksi tidak layak dipromosikan, angka turunannya juga
    tidak.
12. **Klasifikasi `SEJALAN` bukan berarti "aman".** Toleransi `±127223` nominal
    adalah `1,5 × MAE` data uji, sehingga `SEJALAN` hanya berarti selisihnya
    lebih kecil daripada galat model — bukan bahwa anggarannya cukup.

## 8. Keputusan yang ditunda

### 8.1 T4 — validasi walk-forward (ditunda, bukan terlupa)

**Isi:** melatih ulang model secara bergulir (mis. 3–4 fold) untuk menguji apakah
verdict bertahan di luar satu jendela waktu.

**Alasan ditunda:**

- Data hanya mencakup ~11 bulan (331 hari per mahasiswa). Fold walk-forward yang
  jujur tetap menghasilkan jendela uji kecil, sehingga kesimpulannya sendiri akan
  lemah secara statistik.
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

### 8.3 Lapisan API dan antarmuka — **API selesai, Flutter belum** (D4 → D5)

**Status.** Ketiga syarat di bawah sudah terpenuhi dan API sudah dibangun:

1. `scripts/recommend.py` stabil dan bentuk JSON-nya tidak berubah lagi. ✅
2. `verify_recommendation_parity.py` lulus penuh (29/29). ✅
3. Keluaran JSON dianggap final sebagai kontrak endpoint. ✅ — kini menjadi
   golden file dan dibekukan lewat keputusan **D5**.

Hasilnya: `api/main.py` (`POST /predict`, `POST /recommend`, `GET /health`),
`api/schemas.py` (salinan lima blok / 22 kunci), `api/test_api.py` (35/35), dan
`fastapi==0.162.5` + `uvicorn==0.54.0` + `httpx==0.28.1` pada seksi `# API` di
`requirements.txt`. Jalankan dengan `uvicorn api.main:app --reload --port 8000`;
dokumentasi interaktif di `/docs`.

Yang **belum** adalah klien Flutter. Ia baru boleh dimulai sekarang, dengan
kontrak yang tidak bergerak, dan disarankan **baca-saja** pada v1: menulis
transaksi berarti menambah basis data baru dan bersinggungan dengan O1.

Rincian: keputusan **D4** dan **D5** pada [`DECISIONS.md`](DECISIONS.md).

## 9. Urutan pekerjaan lanjut

Sudah selesai: keputusan D0–D9 (`DECISIONS.md`), modul rekomendasi, CLI
rekomendasi, skrip parity-nya, lapisan API (`api/`), dan pelatihan ulang artefak
kandidat (§10b notebook 02). Yang tersisa, berurutan:

1. **Putuskan O1** (§4): apakah `data/raw/expenses.csv` dan artefak hasil notebook
   tetap dilacak git. Bila data itu bersifat pribadi, keluarkan dengan
   `git rm --cached` — keputusan pemilik repo, bukan perubahan diam-diam. Butir
   ini masih terbuka dan menahan pekerjaan yang menyentuh data.
2. **Putuskan O4** (D9): apakah kandidat `Linear Regression` dipromosikan menjadi
   `models/expense_forecaster.joblib`. Jawabannya **belum**, karena kandidat kalah
   dari baseline Student Train Mean (test RMSE 185757.41 vs 132485.55). Perbaikan
   fitur bagi model linier harus dicoba lebih dulu, atau penggantian arsitektur
   utama diputuskan secara sadar. Bukti: `outputs/metrics/candidate_vs_production.json`.
3. **Commit lapisan API** (`api/`, `requirements.txt`, `scripts/recommend.py`,
   `src/finmind_ml/recommendation.py`, dokumen), lalu kumpulkan bukti ke Notion:
   keluaran skrip verifikasi (kontrak fitur 28/28, parity pipeline 15/15, parity
   rekomendasi 29/29, API 35/35, determinisme 11/11 cepat + 14/14 lengkap), transkrip
   `scripts/recommend.py`, dan isi `recommendation_example.json`.
4. **Klien Flutter baca-saja** di atas kontrak yang sekarang dibekukan D5.
   Emulator Android memakai `http://10.0.2.2:8000`; tampilkan "nominal", bukan
   "Rp" (D0); selalu tampilkan `model_status` dan `usage_warning`; tangani
   `status: "INSUFFICIENT_HISTORY"` sebagai keadaan normal, bukan galat.
5. **Tambahkan data Jan–Jun 2025 lalu latih ulang.** Ini satu-satunya pekerjaan
   yang memperbaiki dua keterbatasan sekaligus: encoder kalender yang buta
   Desember–Januari dan jarak 44 hari antara data terakhir dan periode prediksi.
6. **CI**: jalankan ketiga parity dan determinisme cepat pada setiap push. Repo
   belum punya `.github/`, sehingga kelima verifikasi masih manual.
7. **T4** hanya bila data bertambah dan kriteria pada §8.1 sudah ditetapkan lebih
   dulu.

Langkah 4 tidak lagi menunggu kontrak bergerak, tetapi tetap menunggu langkah 1
bila Flutter kelak diberi kemampuan menulis transaksi.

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
| `scripts/validate_idr_dataset.py` | gerbang kualitas dataset sebelum praproses (16 pemeriksaan) |
| `scripts/generate_finmind_idr_dataset.py` | generator dataset IDR sintetis (deterministik) |
| `data/raw/README_expenses_idr_synthetic.md` | cara dataset IDR dibentuk + asumsi nominalnya |
| `outputs/validation/idr_dataset_validation.json` | angka validasi dataset terkini, siap dibaca program |
| `src/finmind_ml/forecasting.py` | memuat artefak dan menghasilkan prediksi |
| `src/finmind_ml/recommendation.py` | menyusun rekomendasi dari prediksi (laju 28 hari, deviasi, level) |
| `scripts/predict_forecast.py` | jalur terminal prediksi |
| `scripts/recommend.py` | jalur terminal rekomendasi, keluaran JSON |
| `scripts/verify_pipeline_parity.py` | bukti fitur modul = fitur training |
| `scripts/verify_dataset_feature_contract.py` | bukti dataset IDR menghasilkan 35 fitur yang sama dengan dataset lama |
| `scripts/verify_recommendation_parity.py` | bukti rekomendasi = prediksi, tanpa angka baru |
| `scripts/verify_determinism.py` | bukti hasil dapat direproduksi |
| `docs/DECISIONS.md` | keputusan D0–D9 beserta alasan dan konsekuensinya |
| `build_forecasting_notebook.py` | sumber kebenaran notebook 02 |
| `outputs/reports/forecast_evaluation_report.md` | narasi hasil, keterbatasan, panduan integrasi |
| `outputs/reports/dataset_idr_validation_report.md` | laporan validasi dataset IDR terakhir (dibuat ulang, jangan disunting) |
| `outputs/metrics/recommendation_example.json` | contoh keluaran rekomendasi, calon kontrak API |

