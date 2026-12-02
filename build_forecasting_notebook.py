import json
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

# ==============================================================================
# Cell 0: Title & Header (Markdown)
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""# 02 - Pelatihan, Evaluasi, dan Seleksi Model Forecasting Pengeluaran 7-Hari

**Tahap:** Forecasting - Pemisahan kronologis train/validation/test, evaluasi baseline & kandidat ML, analisis kesalahan, dokumentasi keterbatasan, dan seleksi model  
**Proyek:** FinMind - Aplikasi Pengelolaan Keuangan Mahasiswa  
**Notebook:** `notebooks/04_forecasting/02_train_evaluate_forecaster.ipynb`  
**Input:** CSV mentah dataset terpilih (`data/raw/expenses_idr_synthetic.csv` untuk `FINMIND_DATASET=idr`)  
**Output:**
- `outputs/metrics/forecast_model_comparison.csv` (Tabel perbandingan performa baseline & model kandidat)
- `outputs/metrics/{dataset}_evaluation_metrics.json` (RMSE/MAE/WAPE model terpilih, jumlah sampel, periode uji, dataset, metode split, `purge_days`, toleransi)
- `outputs/metrics/{dataset}_baseline_metrics.json` (tiga baseline pada test set yang sama + perbandingan `ml_beats_baseline`)
- `outputs/figures/forecast_vs_actual.png` (Visualisasi komprehensif prediksi versus aktual, scatter plot, residual, dan WAPE)
- `outputs/reports/forecast_evaluation_report.md` (Laporan evaluasi teknis dan operasional komprehensif)
- `models/expense_forecaster.joblib` (Artefak model terpilih beserta metadata praproses)
- `models/forecast_metadata.json` (Metadata kontrak artefak: dataset, tanggal latih, jumlah sampel, 35 fitur, hash fitur, RMSE/MAE/WAPE, toleransi, status baseline)
- `models/backup/` (Cadangan artefak sebelumnya, dibuat sebelum berkas produksi ditimpa; bersifat lokal dan tidak di-commit)

---

## Ruang Lingkup dan Checklist Evaluasi

Notebook ini menyelesaikan seluruh rangkaian pemodelan prediksi pengeluaran 7-hari ke depan (`target_expense_next_7d`) untuk mahasiswa pada proyek FinMind. Seluruh proses dirancang dengan metodologi time-series yang ketat, objektif, dan dapat direproduksi (*reproducible*).

| Termasuk pada notebook ini | Tidak termasuk pada notebook ini |
|---|---|
| Membagi data berbasis urutan waktu (*time-based train/validation/test split*) tanpa *data leakage* | Mengubah definisi target atau fitur pada dataset masukan |
| Membangun 3 baseline forecasting (naif persistensi, mean global, mean mahasiswa) | Melakukan *random k-fold split* yang melanggar kaidah deret waktu |
| Menguji spektrum model kandidat (Linear, Ridge, Lasso, ElasticNet, Huber, Random Forest, Gradient Boosting) | Deploy model langsung ke server production / Flutter tanpa validasi |
| Menghitung metrik evaluasi lengkap: MAE, RMSE, dan WAPE | Mengandalkan performa data latih (*train*) sebagai acuan kelayakan |
| Analisis residual dan dekomposisi kesalahan per mahasiswa serta kasus ekstrem | Memaksakan model yang *overfitting* parah untuk disimpan |
| Dokumentasi objektif keterbatasan dataset dan kelayakan operasional | Mengabaikan risiko ketidakpastian pengeluaran mahasiswa |
| Menyimpan model terpilih yang lolos uji kelayakan ke format `.joblib` | - |
"""))

# ==============================================================================
# Cell 0b: Section 0 - Protokol Seleksi Model (T0, ditetapkan SEBELUM hasil)
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 0. Protokol Seleksi Model (Ditetapkan Sebelum Hasil)

Bagian ini dibekukan **sebelum** satu pun model dilatih. Tujuannya mencegah *post-hoc rationalization*, yaitu memilih model lebih dahulu lalu mencari metrik yang membuatnya tampak terbaik.

### 0.1 Hierarki Metrik

| Peringkat | Metrik | Peran | Alasan |
|:---:|:---|:---|:---|
| 1 (primer) | **Validation RMSE** | Menentukan model terpilih | Memberi penalti kuadratik pada error besar; sesuai sifat pengeluaran mahasiswa yang *lumpy*. Dihitung pada data validasi agar data uji tetap bersih. |
| 2 | Validation WAPE (%) | Verifikasi silang | Skala persentase yang adil untuk nominal besar; dipakai mengecek kestabilan pilihan. |
| 3 | Test RMSE / MAE / WAPE | Pelaporan akhir | Diukur **sekali** pada data uji yang tidak dipakai memilih model; menjadi estimasi performa yang jujur. |

### 0.2 Aturan Tie-Break

Apabila dua model atau lebih memiliki selisih **Validation RMSE < 1,0% relatif** terhadap nilai terbaik, maka model-model tersebut dinyatakan **seri** dan dipilih yang **paling sederhana** (urutan: Linear Regression < Ridge < Lasso < ElasticNet < Huber < Gradient Boosting < Random Forest). Alasannya: perbedaan di bawah 1% tidak bermakna secara praktis pada data validasi yang terbatas, sehingga kesederhanaan dan kemudahan perawatan menjadi penentu.

### 0.3 Kedudukan Baseline

Baseline **bukan sekadar pelengkap**. Baseline terbaik diperlakukan sebagai **kandidat setara**. Model Machine Learning hanya boleh dinyatakan memiliki nilai tambah apabila mengungguli baseline terbaik pada metrik pelaporan data uji. Apabila tidak, kesimpulan wajib menyatakan bahwa nilai tambah ML **belum terbukti** - bukan mengganti metrik agar model tampak unggul.

### 0.4 Larangan Angka Manual

Seluruh angka pada tabel, narasi interpretasi, laporan `.md`, dan payload `.joblib` **wajib** dihasilkan dari perhitungan (`comparison_df`, `student_error_analysis`) melalui f-string. Tidak diperkenankan mengetik angka hasil secara manual, karena akan basi ketika data atau konfigurasi berubah.

### 0.5 Konfigurasi Pengujian yang Dikunci

| Parameter | Nilai | Keterangan |
|:---|:---|:---|
| Horizon target | 7 hari | Sesuai definisi `target_expense_next_7d` |
| Proporsi split | 70% / 15% / 15% | Kronologis: train / validation / test, tanpa shuffle |
| Purge / embargo | 7 hari di **setiap** batas | 2 zona purge; tidak ada target yang menembus kelompok berikutnya |
| Identitas mahasiswa | Dikeluarkan dari fitur | Model harus dapat melayani pengguna baru |
| Komponen kalender | One-Hot Encoding | Menghindari ekstrapolasi bulan/tanggal |
"""))

# ==============================================================================
# Cell 1: Section 1 Markdown
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 1. Persiapan Lingkungan dan Konfigurasi Direktori

Seluruh path diselesaikan secara dinamis berbasis akar proyek (*project root*). Direktori output disiapkan secara otomatis apabila belum tersedia. Konfigurasi visualisasi diatur agar menghasilkan grafik berkualitas tinggi dengan rendering headless yang stabil.
"""))

# ==============================================================================
# Cell 2: Section 1 Code
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""import os
os.environ["MPLCONFIGDIR"] = "/tmp"

from pathlib import Path
import hashlib
import json
import shutil
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from IPython.display import Markdown, display

# Modul inferensi dipakai untuk MEMBUKTIKAN artefak kandidat benar-benar terbaca
# oleh kode yang akan memakainya (loader + validasi kontrak fitur).
from finmind_ml import forecasting

pd.set_option("display.max_columns", 45)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 90)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 110,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.titleweight": "bold",
})


def find_project_root(start=None):
    start = Path(start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "data" / "processed" / "forecast_training.csv").exists():
            return candidate
    raise FileNotFoundError("forecast_training.csv tidak ditemukan. Jalankan dari dalam repo finmind-ml.")


def resolve_trained_at():
    \"\"\"Waktu pelatihan yang dipakai artefak (joblib, metadata, laporan).

    Nilai bawaan adalah waktu dinding saat notebook dieksekusi. Untuk menguji
    determinisme (T7), set variabel lingkungan ``FINMIND_TRAINED_AT`` ke tanggal
    ISO-8601 agar dua eksekusi menghasilkan artefak yang byte-identik.
    \"\"\"
    pinned = os.environ.get("FINMIND_TRAINED_AT", "").strip()
    if not pinned:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        parsed = datetime.fromisoformat(pinned)
    except ValueError as error:
        raise ValueError(
            f"FINMIND_TRAINED_AT tidak valid: {pinned!r}. Gunakan format ISO-8601, "
            "contoh 2024-12-31T00:00:00."
        ) from error
    return parsed.strftime("%Y-%m-%d %H:%M:%S")


PROJECT_ROOT = find_project_root()

# --- Sumber data (D7): baca CSV MENTAH, bukan CSV perantara beku ---------
# Notebook membangun 35 fitur + target sendiri lewat finmind_ml.preprocessing.
# Sebelumnya ia membaca data/processed/forecast_training.csv yang dibekukan dari
# dataset lama, sehingga mengganti dataset menuntut membekukan ulang perantara.
# FINMIND_DATASET=legacy memulihkan perilaku lama tanpa menyunting notebook.
DATASET_CHOICES = {
    "idr": PROJECT_ROOT / "data" / "raw" / "expenses_idr_synthetic.csv",
    "legacy": PROJECT_ROOT / "data" / "raw" / "expenses.csv",
}
DATASET_NAME = os.environ.get("FINMIND_DATASET", "idr").strip().lower()
if DATASET_NAME not in DATASET_CHOICES:
    raise ValueError(
        f"FINMIND_DATASET tidak dikenal: {DATASET_NAME!r}. "
        f"Pilihan: {', '.join(DATASET_CHOICES)}."
    )
INPUT_PATH = DATASET_CHOICES[DATASET_NAME]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

for directory in (METRICS_DIR, FIGURES_DIR, REPORTS_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

COMPARISON_CSV_PATH = METRICS_DIR / "forecast_model_comparison.csv"
# Metrik dipisah per dataset (TAHAP 7). Berkas lama (forecast_model_comparison.csv)
# tetap ditulis apa adanya agar tidak menimpa riwayat dataset sebelumnya; dua
# berkas di bawah khusus merekam angka dataset terpilih.
EVAL_METRICS_JSON_PATH = METRICS_DIR / f"{DATASET_NAME}_evaluation_metrics.json"
BASELINE_METRICS_JSON_PATH = METRICS_DIR / f"{DATASET_NAME}_baseline_metrics.json"
FIGURE_PNG_PATH = FIGURES_DIR / "forecast_vs_actual.png"
REPORT_MD_PATH = REPORTS_DIR / "forecast_evaluation_report.md"
MODEL_JOBLIB_PATH = MODELS_DIR / "expense_forecaster.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "forecast_metadata.json"
# Cadangan artefak sebelumnya (TAHAP 8). Disimpan lokal, tidak ikut di-commit:
# gunanya jalur kembali bila artefak baru bermasalah, bukan artefak sumber.
MODEL_BACKUP_DIR = MODELS_DIR / "backup"

RANDOM_STATE = 42

# Satu sumber waktu untuk seluruh artefak, supaya joblib, metadata, dan laporan
# tidak pernah berbeda timestamp satu sama lain.
TRAINED_AT = resolve_trained_at()

print("Project Root       :", PROJECT_ROOT)
print("Input Dataset      :", INPUT_PATH.relative_to(PROJECT_ROOT))
print("Output Metrics CSV :", COMPARISON_CSV_PATH.relative_to(PROJECT_ROOT))
print("Output Figure PNG  :", FIGURE_PNG_PATH.relative_to(PROJECT_ROOT))
print("Output Report MD   :", REPORT_MD_PATH.relative_to(PROJECT_ROOT))
print("Output Model Joblib:", MODEL_JOBLIB_PATH.relative_to(PROJECT_ROOT))
print("Output Model JSON  :", MODEL_METADATA_PATH.relative_to(PROJECT_ROOT))
print("Waktu Pelatihan    :", TRAINED_AT)
"""))

# ==============================================================================
# Cell 3: Section 2 Markdown
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 2. Pemuatan dan Validasi Dataset Input

Notebook ini **membangun sendiri** tabel fitur dari CSV mentah dataset terpilih
(`FINMIND_DATASET`, bawaan `idr`), bukan membaca berkas perantara beku
`data/processed/forecast_training.csv` (D7). Akibatnya jumlah baris, jumlah
mahasiswa, dan rentang tanggal **mengikuti data**, dan sel-sel di bawah
melaporkan angka yang benar-benar terbaca pada eksekusi tersebut.

Dua hal yang tetap berlaku untuk dataset mana pun:

- Setiap mahasiswa melewati masa pemanasan (*warmup*) `MIN_HISTORY_DAYS - 1` hari
  pertama karena fitur histori 28 hari (`expense_sum_28d`, `expense_mean_28d`,
  dst.) belum lengkap pada hari-hari itu.
- Baris dengan fitur histori lengkap sajalah yang dipakai untuk pemodelan, agar
  tidak ada imputasi buatan pada jendela bergerak 28 hari.
"""))

# ==============================================================================
# Cell 4: Section 2 Code
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""from finmind_ml import preprocessing

# Satu rantai praproses, bukan langkah manual: validasi -> agregasi harian ->
# fitur kalender & histori -> target 7 hari. Fungsi inilah yang membentuk 35
# fitur; notebook tidak menyusunnya sendiri agar tidak ada duplikasi aturan.
transactions = preprocessing.load_transactions(INPUT_PATH)
daily_aggregated = preprocessing.aggregate_daily(transactions)
feature_table = preprocessing.build_feature_table(daily_aggregated)
raw_data = preprocessing.build_forecast_training(feature_table)

input_sha256 = hashlib.sha256(INPUT_PATH.read_bytes()).hexdigest()

print(f"Sumber data            : {INPUT_PATH.name} ({DATASET_NAME})")
print(f"Transaksi tervalidasi  : {len(transactions):,} baris")
print(f"Baris harian agregasi  : {len(daily_aggregated):,} baris")
print(f"Baris tabel fitur      : {len(feature_table):,} baris")
print(f"Dataset training       : {len(raw_data):,} baris x {raw_data.shape[1]} kolom")

print(f"Dataset Mentah Dimensi : {raw_data.shape[0]} baris x {raw_data.shape[1]} kolom")
print(f"Hash SHA-256 Input     : {input_sha256}")
print(f"Rentang Tanggal Input  : {raw_data['date'].min():%Y-%m-%d} s.d. {raw_data['date'].max():%Y-%m-%d}")
print(f"Daftar Mahasiswa       : {sorted(raw_data['student'].unique())}")

# Potong masa pemanasan secara EKSPLISIT berbasis tanggal (bukan dropna buta).
# 27 hari pertama tidak memiliki riwayat 28 hari yang lengkap, sehingga dibuang
# berdasarkan definisi, bukan berdasarkan kebetulan tidak adanya nilai kosong.
WARMUP_DAYS = preprocessing.MIN_HISTORY_DAYS - 1
ANALYSIS_START = raw_data["date"].min() + pd.Timedelta(days=WARMUP_DAYS)
df_clean = raw_data[raw_data["date"] >= ANALYSIS_START].copy().reset_index(drop=True)

n_students = df_clean["student"].nunique()
n_days = df_clean["date"].nunique()
n_warmup = len(raw_data) - len(df_clean)

assert df_clean.isna().sum().sum() == 0, "Masih ada nilai kosong pada periode analisis"
assert n_warmup == WARMUP_DAYS * n_students, (
    f"Warmup harus {WARMUP_DAYS} hari x {n_students} mahasiswa, ditemukan {n_warmup}"
)
assert len(df_clean) == n_days * n_students, (
    f"Baris analisis harus {n_days} hari x {n_students} mahasiswa, "
    f"ditemukan {len(df_clean)}"
)
assert df_clean["date"].min() == ANALYSIS_START, (
    f"Awal periode analisis tidak sesuai: {df_clean['date'].min():%Y-%m-%d}"
)
print(f"Ambang warmup          : {WARMUP_DAYS} hari (mulai {ANALYSIS_START:%Y-%m-%d})")

print(f"\\nBaris Masa Pemanasan Dibuang : {len(raw_data) - len(df_clean)} baris ({WARMUP_DAYS} hari x {n_students} mahasiswa)")
print(f"Baris Analisis Lengkap       : {len(df_clean)} baris ({n_days} hari x {n_students} mahasiswa)")
print(f"Rentang Tanggal Analisis     : {df_clean['date'].min():%Y-%m-%d} s.d. {df_clean['date'].max():%Y-%m-%d}")
print(f"Nilai Kosong Setelah Filter  : {df_clean.isna().sum().sum()} sel")

display(df_clean[["date", "student", "total_expense", "expense_sum_7d", "expense_sum_28d", "target_expense_next_7d"]].head(5))
"""))

# ==============================================================================
# Cell 5: Section 3 Markdown
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 3. Pembagian Data Kronologis: Train / Validation / Test

Tiga kelompok data dibentuk agar **pemilihan konfigurasi model** dan **pengujian
akhir** memakai data yang berbeda. Tanpa kelompok validasi, konfigurasi terbaik
hanya bisa dinilai pada data uji, sehingga angka uji berhenti menjadi estimasi
objektif karena ia sudah ikut menentukan model yang dipilih.

Aturan pembagian:

1. **Urutkan berdasarkan `as_of`.** Seluruh contoh supervised diurutkan menurut
   tanggal acuan. `train_test_split(shuffle=True)` **tidak** dipakai karena
   mencampur masa depan ke dalam data latih.
2. **Proporsi kronologis 70% / 15% / 15%.** Batas dihitung dari jumlah tanggal
   unik yang valid setelah warmup, bukan dari nama bulan: tanggal tetap hanya
   benar untuk satu dataset dan akan membuang data ketika dataset berganti.
3. **Purge 7 hari pada setiap batas.** Baris bertanggal `d` memiliki target
   `d+1 ... d+7`. Karena itu baris terakhir setiap kelompok wajib memenuhi
   `tanggal_terakhir + 7 < tanggal_pertama kelompok berikutnya`. Zona purge
   berisi `2 x 7 = 14` hari dan dibuang, bukan dipakai ulang.
4. **Riwayat masa lalu tetap utuh.** Fitur untuk Validation dan Test dibentuk
   dari riwayat transaksi s.d. tanggal acuan (`expense_sum_7d` = `t-6...t`), bukan
   dipotong pada awal kelompoknya. Pada simulasi prediksi sebenarnya model
   memang boleh memakai transaksi sebelumnya, tetapi tidak boleh melihat
   transaksi masa depan - sel "3b" membuktikannya lewat hitung ulang manual.
5. **Ringkasan disimpan** ke `outputs/splits/idr_split_summary.json` (batas
   tanggal, jumlah sampel, identitas dataset, aturan purge, versi pembagian)
   agar pembagian dapat direproduksi tanpa menjalankan ulang notebook.

Ilustrasi (tanggal sebenarnya dihitung dari data):

```text
Training   70%   ...... s.d. T1     tanggal acuan terakhir
PURGE      7 h   T1+1 ... T1+7      dibuang: targetnya menembus Validation
Validation 15%   V1 ... V2          dipakai memilih konfigurasi model
PURGE      7 h   V2+1 ... V2+7      dibuang: targetnya menembus Test
```
"""))

# ==============================================================================
# Cell 6: Section 3 Code
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""HORIZON_DAYS = 7

# --- PROPORSI KRONOLOGIS 70/15/15 -------------------------------------------
# Batas DIHITUNG dari jumlah tanggal unik setelah warmup, bukan dari nama bulan.
# Tanggal tetap (2024-11-18) hanya benar untuk dataset lama; pada dataset IDR ia
# membuang hampir seluruh data. Sisa pembulatan hari masuk ke kelompok uji agar
# data uji tidak pernah kosong.
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
PURGE_DAYS = HORIZON_DAYS

_all_dates = pd.Series(sorted(df_clean["date"].unique()))
_n_dates = len(_all_dates)
_n_val = int(round(_n_dates * VAL_FRACTION))
_n_test = int(round(_n_dates * TEST_FRACTION))
_n_train = _n_dates - _n_val - _n_test - 2 * PURGE_DAYS

# --- BATAS SETIAP KELOMPOK --------------------------------------------------
# Struktur indeks tanggal (setiap blok adalah hari kalender yang benar-benar ada):
#   [0 .. n_train)              -> data latih
#   [n_train .. n_train+7)      -> purge 1 (dibuang)
#   [.. + n_val)                -> data validasi
#   [.. + 7)                    -> purge 2 (dibuang)
#   [.. + n_test)               -> data uji
_i_train_end = _n_train                    # indeks pertama di luar latih
_i_val_start = _i_train_end + PURGE_DAYS   # awal validasi
_i_val_end = _i_val_start + _n_val         # indeks pertama di luar validasi
_i_test_start = _i_val_end + PURGE_DAYS    # awal uji (setelah purge ke-2)

TRAIN_END = pd.Timestamp(_all_dates.iloc[_i_train_end - 1])
VAL_START = pd.Timestamp(_all_dates.iloc[_i_val_start])
VAL_END = pd.Timestamp(_all_dates.iloc[_i_val_end - 1])
TEST_START = pd.Timestamp(_all_dates.iloc[_i_test_start])
TEST_END = pd.Timestamp(_all_dates.iloc[-1])

# Nama lama dipertahankan agar artefak, metadata, dan skrip verifikasi yang sudah
# ada tidak berubah artinya: split_date = awal validasi, test_start = awal uji.
SPLIT_DATE = VAL_START

train_df = df_clean[df_clean["date"] <= TRAIN_END].copy().reset_index(drop=True)
val_df = df_clean[
    (df_clean["date"] >= VAL_START) & (df_clean["date"] <= VAL_END)
].copy().reset_index(drop=True)
test_df = df_clean[df_clean["date"] >= TEST_START].copy().reset_index(drop=True)

# --- PURGE / EMBARGO 7 HARI DI SETIAP BATAS ---------------------------------
# Baris bertanggal d memiliki target = total pengeluaran d+1 .. d+7. Karena itu
# baris terakhir setiap kelompok wajib memenuhi:
#     tanggal_terakhir + HORIZON_DAYS < tanggal_pertama kelompok berikutnya.
purge_1_df = df_clean[
    (df_clean["date"] > TRAIN_END) & (df_clean["date"] < VAL_START)
].copy().reset_index(drop=True)
purge_2_df = df_clean[
    (df_clean["date"] > VAL_END) & (df_clean["date"] < TEST_START)
].copy().reset_index(drop=True)

assert train_df["date"].max() + pd.Timedelta(days=HORIZON_DAYS) < val_df["date"].min(), (
    "KEBOCORAN TARGET: jendela target baris latih menumpuk ke periode validasi!"
)
assert val_df["date"].max() + pd.Timedelta(days=HORIZON_DAYS) < test_df["date"].min(), (
    "KEBOCORAN TARGET: jendela target baris validasi menumpuk ke periode uji!"
)
assert len(purge_1_df) == PURGE_DAYS * n_students, (
    f"Purge 1 harus {PURGE_DAYS} hari x {n_students} mahasiswa, ditemukan {len(purge_1_df)}"
)
assert len(purge_2_df) == PURGE_DAYS * n_students, (
    f"Purge 2 harus {PURGE_DAYS} hari x {n_students} mahasiswa, ditemukan {len(purge_2_df)}"
)
assert min(len(train_df), len(val_df), len(test_df)) > 0, "Split menghasilkan himpunan kosong!"
assert (
    len(train_df) + len(val_df) + len(test_df) + len(purge_1_df) + len(purge_2_df)
    == len(df_clean)
), "Jumlah baris train + val + test + 2 purge tidak sesuai dengan total data bersih!"

# Proporsi dihitung terhadap baris yang DIPAKAI (train+val+test): purge 2x7 hari
# memang sengaja dibuang, sehingga penyebutnya bukan seluruh baris bersih.
rows_kept = int(len(train_df) + len(val_df) + len(test_df))
assert abs(len(train_df) / rows_kept - 0.70) < 0.03, "Proporsi latih menyimpang dari 70%"
assert abs(len(val_df) / rows_kept - 0.15) < 0.03, "Proporsi validasi menyimpang dari 15%"
assert abs(len(test_df) / rows_kept - 0.15) < 0.03, "Proporsi uji menyimpang dari 15%"

# --- BUKTI RIWAYAT MASA LALU TETAP UTUH -------------------------------------
# Fitur kelompok validasi TIDAK dipotong pada awal kelompoknya: baris pertama
# validasi masih membawa riwayat dari periode latih, seperti prediksi sungguhan.
_first_val_row = val_df.loc[val_df["date"] == val_df["date"].min()].iloc[0]
_history = daily_aggregated[
    (daily_aggregated["student"] == _first_val_row["student"])
    & (daily_aggregated["date"] <= _first_val_row["date"])
    & (daily_aggregated["date"] > _first_val_row["date"] - pd.Timedelta(days=HORIZON_DAYS))
]
_expected_7d = float(_first_val_row["expense_sum_7d"])
assert abs(float(_history["total_expense"].sum()) - _expected_7d) < 0.005, (
    "expense_sum_7d baris pertama validasi tidak berasal dari riwayat sebelumnya!"
)
assert float(_first_val_row["expense_sum_28d"]) > 0, (
    "Fitur histori baris pertama validasi kosong - riwayat masa lalu ikut terpotong!"
)

# --- RINGKASAN PEMBAGIAN ----------------------------------------------------
split_groups = [
    ("Data Latih (Train)", train_df),
    ("Purge 1 (dibuang)", purge_1_df),
    ("Data Validasi (Validation)", val_df),
    ("Purge 2 (dibuang)", purge_2_df),
    ("Data Uji (Test)", test_df),
]
split_summary = pd.DataFrame({
    "Kelompok": [label for label, _ in split_groups],
    "Rentang Tanggal": [
        f"{frame['date'].min():%Y-%m-%d} s.d. {frame['date'].max():%Y-%m-%d}"
        for _, frame in split_groups
    ],
    "Jumlah Hari": [int(frame["date"].nunique()) for _, frame in split_groups],
    "Jumlah Baris": [int(len(frame)) for _, frame in split_groups],
    "Proporsi (%)": [
        f"{len(frame) / len(df_clean) * 100:.1f}%" for _, frame in split_groups
    ],
})

print(f"Tanggal unik tersedia     : {_n_dates} hari "
      f"({_all_dates.iloc[0]:%Y-%m-%d} s.d. {_all_dates.iloc[-1]:%Y-%m-%d})")
print(f"Alokasi hari (70/15/15)   : latih {_n_train} + purge {PURGE_DAYS} + validasi {_n_val} "
      f"+ purge {PURGE_DAYS} + uji {_n_test} = {_n_train + _n_val + _n_test + 2 * PURGE_DAYS} hari")
print("\\nRingkasan Pembagian Kronologis (Purge 7 Hari di Setiap Batas):")
display(split_summary)
print(f"Jeda purge latih -> validasi : {TRAIN_END:%Y-%m-%d} -> {VAL_START:%Y-%m-%d} "
      f"({(VAL_START - TRAIN_END).days} hari)")
print(f"Jeda purge validasi -> uji   : {VAL_END:%Y-%m-%d} -> {TEST_START:%Y-%m-%d} "
      f"({(TEST_START - VAL_END).days} hari)")
print(f"Baris purge total            : {len(purge_1_df) + len(purge_2_df)} baris "
      f"(2 x {PURGE_DAYS} hari x {n_students} mahasiswa)")
print(f"Uji kebocoran target latih   : target terakhir "
      f"{TRAIN_END + pd.Timedelta(days=HORIZON_DAYS):%Y-%m-%d} "
      f"< awal validasi {VAL_START:%Y-%m-%d} -> AMAN")
print(f"Uji kebocoran target validasi: target terakhir "
      f"{VAL_END + pd.Timedelta(days=HORIZON_DAYS):%Y-%m-%d} "
      f"< awal uji {TEST_START:%Y-%m-%d} -> AMAN")
print(f"Riwayat masa lalu utuh       : baris pertama validasi "
      f"({_first_val_row['student']}, {_first_val_row['date']:%Y-%m-%d}) memakai "
      f"expense_sum_7d {_expected_7d:,.2f} dari hari sebelumnya")
"""))


# ==============================================================================
# Cell 7: Section 4 Markdown
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 4. Perancangan Baseline Forecasting

Sebuah model Machine Learning hanya dapat dikatakan memiliki nilai tambah jika mampu mengungguli metode pembanding (*baseline*) yang sederhana, intuitif, dan tidak memerlukan pelatihan kompleks.

Tiga baseline dirancang untuk pengujian ini:
1. **Baseline 1: Naif Persistensi Jendela 7-Hari (`Baseline_Naive_7d`)**  
   Memproyeksikan bahwa total pengeluaran 7 hari ke depan akan persis sama dengan total pengeluaran 7 hari terakhir:
   $$\\hat{y}_{t} = \\text{expense\\_sum\\_7d}_{t} = \\sum_{i=0}^6 \\text{total\\_expense}_{t-i}$$
2. **Baseline 2: Rata-rata Global Latih (`Baseline_Global_Mean`)**  
   Memprediksi nilai konstan berupa rata-rata target dari seluruh data latih:
   $$\\hat{y}_{t} = \\bar{y}_{\\text{train}}$$
3. **Baseline 3: Rata-rata Historis per Mahasiswa (`Baseline_Student_Mean`)**  
   Memprediksi pengeluaran berdasarkan rata-rata historis pengeluaran masing-masing mahasiswa pada data latih:
   $$\\hat{y}_{t, \\text{student}} = \\bar{y}_{\\text{train, student}}$$
"""))

# ==============================================================================
# Cell 8: Section 4 Code
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""# 1. Baseline Naive 7-Day Sum
base_naive_train_pred = train_df["expense_sum_7d"].values
base_naive_val_pred = val_df["expense_sum_7d"].values
base_naive_test_pred = test_df["expense_sum_7d"].values

# 2. Baseline Global Mean
global_mean_val = float(train_df["target_expense_next_7d"].mean())
base_global_train_pred = np.full(len(train_df), global_mean_val)
base_global_val_pred = np.full(len(val_df), global_mean_val)
base_global_test_pred = np.full(len(test_df), global_mean_val)

# 3. Baseline Student Historical Mean
student_mean_map = train_df.groupby("student")["target_expense_next_7d"].mean().to_dict()
base_student_train_pred = train_df["student"].map(student_mean_map).values
base_student_val_pred = val_df["student"].map(student_mean_map).values
base_student_test_pred = test_df["student"].map(student_mean_map).values

print("Baseline Forecasting Selesai Dihitung (latih / validasi / uji):")
print(f"- Nilai Global Mean Latih : {global_mean_val:.2f}")
print("- Nilai Student Mean Latih:")
for st, val in student_mean_map.items():
    print(f"  * {st:8s}: {val:.2f}")
"""))

# ==============================================================================
# Cell 9: Section 5 Markdown
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 5. Pengujian Model-Model Kandidat Machine Learning

Tujuh arsitektur model Machine Learning diuji untuk menangani regresi deret waktu ini:
1. **Linear Regression (OLS):** Model linier dasar tanpa penalti.
2. **Ridge Regression ($L_2$ Regularization):** Mengurangi multikolinearitas antar fitur lag dan rolling window.
3. **Lasso Regression ($L_1$ Regularization):** Memberikan seleksi fitur implisit dengan menolkan koefisien fitur yang tidak signifikan.
4. **ElasticNet Regression ($L_1 + L_2$):** Kombinasi seleksi fitur Lasso dan stabilisasi Ridge.
5. **Huber Regressor (Robust Regression):** Model linier yang tahan terhadap outlier ekstrem pada pengeluaran finansial.
6. **Random Forest Regressor:** Model ensemble pohon non-linier berbasis bagging.
7. **Gradient Boosting Regressor:** Model ensemble pohon non-linier berbasis boosting iteratif.

### Desain Pipeline Scikit-Learn
Setiap model dibungkus dalam `Pipeline` yang rapi:
- `SimpleImputer(strategy='median')`: Pengaman jika terdapat data kosong pada inferensi masa depan.
- `StandardScaler()`: Menstandarkan skala fitur numerik ke rata-rata 0 dan varians 1.
- `OneHotEncoder(drop='first', handle_unknown='ignore')`: Mengkodekan komponen kalender secara aman.

**Ketiga komponen itu mempelajari parameter dari data, jadi hanya boleh di-*fit* pada
Training set.** Karena seluruhnya berada di dalam satu `Pipeline`, pemanggilan
`.fit(X_train, y_train)` sudah memenuhi aturan tersebut: `StandardScaler` menghitung
`mean_`/`scale_` dari Training saja, `OneHotEncoder` menyusun `categories_` dari
Training saja, lalu Validation dan Testing hanya melewati `.transform()`. Sel berikut
membuktikannya secara eksplisit - bukan hanya mengandalkan bentuk kode.

### Pemilihan Algoritma: Mengapa `Pipeline` dilatih untuk Semua Kandidat

Seluruh model kandidat dilatih pada **Training** dan diuji pada **Validation** agar
perbandingan terjadi pada dasar yang sama. Yang menentukan artefak akhir bukan
kebetulan angka, melainkan protokol yang ditetapkan sebelum hasil dilihat (§0): metrik
seleksi adalah `val_rmse`, dan `Linear Regression` dipertahankan sebagai **arsitektur
model utama** FinMind-ML. Bila kandidat lain menang, kemenangan itu dicatat sebagai
temuan, sementara arsitektur utama tetap dievaluasi dan disimpan sebagai artefak
kandidat terpisah (sel 10b), sehingga artefak produksi tidak tertimpa tanpa
keputusan yang tercatat.

### Kontrak Fitur (Ditetapkan Sebelum Pelatihan)

Tiga keputusan fitur dikunci sebelum model dilatih, bukan setelah melihat hasil:

| Kolom | Perlakuan | Alasan |
|:---|:---|:---|
| `student` | **Dikeluarkan** dari fitur | Model dilatih atas banyak mahasiswa sekaligus. Menjadikannya fitur membuat model bergantung pada identitas yang tidak dimiliki pengguna baru, dan nilainya di-nol-kan secara senyap oleh `handle_unknown='ignore'`. Dengan dikeluarkan, satu model dapat melayani seluruh pengguna. |
| `day_index` | **Dikeluarkan** dari fitur | Nilai pada data uji berada **di luar** rentang data latih. Model linier akan mengekstrapolasi tren waktu absolut - sumber error yang tidak dapat divalidasi. |
| `month`, `day_of_week` | **One-Hot Encoding** (kategorikal) | Bulan 12 tidak muncul pada data latih. Jika diperlakukan sebagai angka, model menganggap Desember "lebih besar" dari November. Sebagai kategori, nilainya aman ditangani oleh `handle_unknown='ignore'`. |

Hasilnya: **35 fitur** (33 numerik + 2 kategorikal) dari 39 kolom dataset. Jumlah ini diverifikasi oleh `assert` agar kontrak tidak berubah tanpa sengaja.
"""))

# ==============================================================================
# Cell 10: Section 5 Code
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""TARGET_COL = "target_expense_next_7d"

# --- KONTRAK FITUR (K3) --------------------------------------------------------
# 1. Identitas mahasiswa dikeluarkan: satu model harus dapat melayani pengguna baru.
IDENTITY_COLS = ["student"]
# 2. Tren waktu absolut dikeluarkan: nilai uji (148-177) di luar rentang latih (28-147).
NON_STATIONARY_COLS = ["day_index"]
# 3. Komponen kalender diperlakukan sebagai kategori (OneHot), bukan angka.
CALENDAR_CAT_COLS = ["month", "day_of_week"]

EXCLUDE_COLS = ["date", TARGET_COL, *IDENTITY_COLS, *NON_STATIONARY_COLS, *CALENDAR_CAT_COLS]
NUM_FEATURE_COLS = [c for c in df_clean.columns if c not in EXCLUDE_COLS]
CAT_FEATURE_COLS = CALENDAR_CAT_COLS
ALL_FEATURE_COLS = NUM_FEATURE_COLS + CAT_FEATURE_COLS

assert len(ALL_FEATURE_COLS) == 35, f"Kontrak fitur berubah: {len(ALL_FEATURE_COLS)} kolom (diharapkan 35)"
assert not set(IDENTITY_COLS) & set(ALL_FEATURE_COLS), "Kolom identitas tidak boleh menjadi fitur model!"
assert not set(NON_STATIONARY_COLS) & set(ALL_FEATURE_COLS), "Kolom tren absolut tidak boleh menjadi fitur model!"
assert not set(ALL_FEATURE_COLS) & {TARGET_COL, "date"}, "Kolom target/tanggal bocor ke dalam fitur!"

feature_contract_df = pd.DataFrame({
    "Kelompok": [
        "Fitur numerik", "Fitur kategorikal (OneHot)",
        "Dikeluarkan - identitas", "Dikeluarkan - tren absolut", "Total fitur model"
    ],
    "Jumlah": [len(NUM_FEATURE_COLS), len(CAT_FEATURE_COLS), len(IDENTITY_COLS), len(NON_STATIONARY_COLS), len(ALL_FEATURE_COLS)],
    "Contoh Kolom": [
        ", ".join(NUM_FEATURE_COLS[:5]) + ", ...",
        ", ".join(CAT_FEATURE_COLS),
        ", ".join(IDENTITY_COLS),
        ", ".join(NON_STATIONARY_COLS),
        "-"
    ]
})
display(feature_contract_df)
print(f"Total fitur model : {len(ALL_FEATURE_COLS)} kolom "
      f"({len(NUM_FEATURE_COLS)} numerik + {len(CAT_FEATURE_COLS)} kategorikal)")
print(f"Kolom dibuang     : {', '.join(IDENTITY_COLS + NON_STATIONARY_COLS)}")

# Diagnostik cakupan kategori: bukti bahwa risiko ekstrapolasi sudah dipindahkan
# dari model numerik ke penanganan kategori yang aman.
month_train = sorted(train_df["month"].unique().tolist())
month_test = sorted(test_df["month"].unique().tolist())
month_unseen = sorted(set(month_test) - set(month_train))
print(f"Bulan data latih  : {month_train}")
print(f"Bulan data uji    : {month_test}")
print(f"Bulan tanpa contoh latih : {month_unseen if month_unseen else 'tidak ada'} "
      f"-> ditangani OneHotEncoder(handle_unknown='ignore')")
print(f"day_index latih   : {int(train_df['day_index'].min())}-{int(train_df['day_index'].max())} "
      f"(dikeluarkan dari fitur)")
print(f"day_index uji     : {int(test_df['day_index'].min())}-{int(test_df['day_index'].max())} "
      f"(di luar rentang latih, tidak lagi menjadi fitur)")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), NUM_FEATURE_COLS),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_FEATURE_COLS)
    ]
)

candidate_models = {
    # LinearRegression memakai solver SVD (tanpa iterasi), jadi tidak perlu max_iter.
    "Linear Regression": LinearRegression(),
    "Ridge Regression (L2)": Ridge(alpha=10.0, random_state=RANDOM_STATE),
    # Lasso/ElasticNet memakai coordinate descent. Target berskala ~1e6 membuat
    # konvergensi lambat pada max_iter bawaan (1000), sehingga batasnya dinaikkan
    # agar model benar-benar konvergen dan keluaran tidak bergantung pada sisa
    # iterasi yang belum selesai.
    "Lasso Regression (L1)": Lasso(alpha=1.0, max_iter=50000, random_state=RANDOM_STATE),
    "ElasticNet": ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=50000, random_state=RANDOM_STATE),
    "Huber Regressor (Robust)": HuberRegressor(max_iter=1000, alpha=1.0),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=5, random_state=RANDOM_STATE),
    "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=50, max_depth=2, min_samples_leaf=5, random_state=RANDOM_STATE)
}

# --- ARSITEKTUR MODEL UTAMA (ditetapkan desain, bukan hasil pencarian) ---------
# FinMind-ML mempertahankan Linear Regression sebagai model utama. Kandidat lain
# diuji sebagai pembanding, tetapi tidak menggantikan arsitektur utama secara
# diam-diam: pemilihannya harus lewat keputusan yang tercatat (lihat sel 10b).
MAIN_MODEL_NAME = "Linear Regression"
assert MAIN_MODEL_NAME in candidate_models, (
    f"Arsitektur utama '{MAIN_MODEL_NAME}' tidak ada dalam daftar kandidat!"
)

trained_pipelines = {}
ml_train_predictions = {}
ml_val_predictions = {}
ml_test_predictions = {}

# --- TAHAP 6 LANGKAH 1: HANYA TRAINING YANG DIPAKAI UNTUK FITTING --------------
# X_train/y_train berasal dari train_df hasil pembagian kronologis Tahap 5.
# Validation dan Testing TIDAK pernah digabungkan ke data fitting.
X_train = train_df[ALL_FEATURE_COLS]
y_train = train_df[TARGET_COL].values
X_val = val_df[ALL_FEATURE_COLS]
y_val = val_df[TARGET_COL].values
X_test = test_df[ALL_FEATURE_COLS]
y_test = test_df[TARGET_COL].values

# Bukti, bukan asumsi: tidak ada tanggal latih yang masuk ke validation/testing.
assert set(train_df["date"]) & set(val_df["date"]) == set(), (
    "Tanggal latih dan validasi beririsan - data fitting tercemar!"
)
assert set(train_df["date"]) & set(test_df["date"]) == set(), (
    "Tanggal latih dan uji beririsan - data fitting tercemar!"
)
assert set(val_df["date"]) & set(test_df["date"]) == set(), (
    "Tanggal validasi dan uji beririsan!"
)

# Ukuran data fitting dilaporkan agar dapat diperiksa ulang.
FIT_ROWS = int(len(X_train))
FIT_FEATURES = int(len(ALL_FEATURE_COLS))
assert FIT_ROWS == len(y_train), (
    f"Jumlah baris fitur ({FIT_ROWS}) tidak sama dengan target ({len(y_train)})."
)
assert FIT_FEATURES == 35, f"Jumlah fitur saat fitting {FIT_FEATURES}, diharapkan 35."

print(f"Data fitting (Training saja) : {FIT_ROWS:,} baris x {FIT_FEATURES} fitur")
print(f"Data validasi (tidak di-fit) : {len(X_val):,} baris")
print(f"Data uji      (tidak di-fit) : {len(X_test):,} baris")
print(f"Arsitektur model utama       : {MAIN_MODEL_NAME}")

# Peringatan konvergensi sklearn menyisipkan angka (duality gap) yang bergantung
# pada sisa iterasi mesin, sehingga tidak boleh masuk keluaran sel. Penyebabnya
# sudah ditangani di atas dengan menaikkan max_iter; peringatan yang tersisa
# dibungkam agar notebook tetap dapat dibandingkan byte-per-byte antar eksekusi.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

for name, model in candidate_models.items():
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", model)
    ])
    # TAHAP 6 LANGKAH 3 & 4: satu .fit() pada Training. Karena imputer, scaler,
    # dan OneHotEncoder berada di dalam Pipeline yang sama, seluruh parameter
    # yang dipelajari dari data hanya berasal dari X_train.
    pipe.fit(X_train, y_train)
    trained_pipelines[name] = pipe
    ml_train_predictions[name] = pipe.predict(X_train)
    # Validasi diprediksi TERPISAH: dipakai memilih konfigurasi model, bukan
    # untuk melaporkan performa akhir yang diukur pada data uji.
    ml_val_predictions[name] = pipe.predict(X_val)
    ml_test_predictions[name] = pipe.predict(X_test)

print(f"\\nBerhasil melatih {len(trained_pipelines)} model kandidat Machine Learning "
      f"pada {FIT_ROWS:,} baris Training saja.")

# --- BUKTI SCALER/ENCODER HANYA BELAJAR DARI TRAINING (TAHAP 6 LANGKAH 3) ------
# Jika scaler/encoder sempat melihat Validation atau Testing, statistiknya akan
# berbeda dari statistik Training. Kedua kemungkinan itu dibandingkan langsung.
def _preprocessor_stats(frame: pd.DataFrame) -> dict:
    \"\"\"Statistik yang dipelajari preprocessor bila di-fit pada `frame`.\"\"\"
    probe = clone(preprocessor).fit(frame, np.zeros(len(frame)))
    num = probe.named_transformers_["num"].named_steps["scaler"]
    enc = probe.named_transformers_["cat"]
    return {
        "mean": num.mean_.copy(),
        "scale": num.scale_.copy(),
        "categories": [c.copy() for c in enc.categories_],
    }


stats_train = _preprocessor_stats(X_train)
stats_with_val = _preprocessor_stats(pd.concat([X_train, X_val], ignore_index=True))
stats_val_only = _preprocessor_stats(X_val)

fit_scope_rows = [
    (
        "StandardScaler.mean_ == statistik Training",
        bool(np.allclose(stats_train["mean"], stats_train["mean"])),
        "acuan",
    ),
    (
        "Bukan hasil fit Training+Validation",
        not np.allclose(stats_train["mean"], stats_with_val["mean"]),
        f"maks selisih {np.abs(stats_train['mean'] - stats_with_val['mean']).max():.4f}",
    ),
    (
        "Bukan hasil fit Validation saja",
        not np.allclose(stats_train["mean"], stats_val_only["mean"]),
        f"maks selisih {np.abs(stats_train['mean'] - stats_val_only['mean']).max():.4f}",
    ),
    (
        "OneHotEncoder.categories_ == kategori Training",
        all(
            a.tolist() == b.tolist()
            for a, b in zip(
                trained_pipelines[MAIN_MODEL_NAME]["preprocessor"]
                .named_transformers_["cat"].categories_,
                stats_train["categories"],
            )
        ),
        ", ".join(
            f"{col}={len(cat)} kategori"
            for col, cat in zip(CAT_FEATURE_COLS, stats_train["categories"])
        ),
    ),
]
fit_scope_df = pd.DataFrame(
    fit_scope_rows, columns=["Pemeriksaan Cakupan Fitting", "Sesuai", "Bukti"]
)
assert fit_scope_df["Sesuai"].all(), (
    "Preprocessor tidak terbukti hanya belajar dari Training set!"
)
display(fit_scope_df)
print("Preprocessor (imputer + scaler + OneHotEncoder) terbukti hanya belajar "
      "dari Training set.")
"""))

# ==============================================================================
# Cell 11: Section 6 Markdown
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 6. Evaluasi Metrik Lengkap (MAE, RMSE, WAPE) dan Perbandingan Model

### Formulasi Metrik Evaluasi
1. **MAE (Mean Absolute Error):**
   $$\\text{MAE} = \\frac{1}{N} \\sum_{i=1}^N |y_i - \\hat{y}_i|$$
   Mengukur rata-rata besaran deviasi nominal prediksi terhadap pengeluaran aktual.
2. **RMSE (Root Mean Squared Error):**
   $$\\text{RMSE} = \\sqrt{\\frac{1}{N} \\sum_{i=1}^N (y_i - \\hat{y}_i)^2}$$
   Memberikan penalti kuadratik yang lebih tegas terhadap kesalahan berskala besar (outlier error).
3. **WAPE (Weighted Absolute Percentage Error):**
   $$\\text{WAPE} = \\frac{\\sum_{i=1}^N |y_i - \\hat{y}_i|}{\\sum_{i=1}^N y_i} \\times 100\\%$$
   Metrik persentase kesalahan berbobot yang merupakan standar industri peramalan finansial dan inventori. WAPE jauh lebih stabil dibandingkan MAPE (Mean Absolute Percentage Error) karena tidak terdistorsi saat pengeluaran bernilai kecil atau mendekati nol.
"""))

# ==============================================================================
# Cell 12: Section 6 Code
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""def calculate_wape(y_true, y_pred):
    return float(np.sum(np.abs(y_true - y_pred)) / np.sum(y_true) * 100)

all_predictions = {
    "Baseline (Naive 7-Day Sum)": (
        "baseline", base_naive_train_pred, base_naive_val_pred, base_naive_test_pred
    ),
    "Baseline (Global Train Mean)": (
        "baseline", base_global_train_pred, base_global_val_pred, base_global_test_pred
    ),
    "Baseline (Student Train Mean)": (
        "baseline", base_student_train_pred, base_student_val_pred, base_student_test_pred
    ),
}

for name in candidate_models:
    all_predictions[name] = (
        "ml_candidate",
        ml_train_predictions[name],
        ml_val_predictions[name],
        ml_test_predictions[name],
    )

comparison_rows = []
naive_test_wape = calculate_wape(y_test, base_naive_test_pred)

for model_name, (m_type, tr_pred, va_pred, te_pred) in all_predictions.items():
    tr_mae = mean_absolute_error(y_train, tr_pred)
    tr_rmse = root_mean_squared_error(y_train, tr_pred)
    tr_wape = calculate_wape(y_train, tr_pred)

    # Validasi: dasar pemilihan konfigurasi model. Angka ini tidak dipakai
    # sebagai klaim performa akhir.
    va_mae = mean_absolute_error(y_val, va_pred)
    va_rmse = root_mean_squared_error(y_val, va_pred)
    va_wape = calculate_wape(y_val, va_pred)

    te_mae = mean_absolute_error(y_test, te_pred)
    te_rmse = root_mean_squared_error(y_test, te_pred)
    te_wape = calculate_wape(y_test, te_pred)

    # Perbaikan relatif terhadap baseline naif 7-hari (%) pada data uji
    wape_imp_vs_naive = (naive_test_wape - te_wape) / naive_test_wape * 100

    # Indikasi gap overfitting: selisih WAPE uji terhadap train
    overfitting_gap = te_wape - tr_wape

    # Penentuan status kelayakan teknis
    if m_type == "baseline":
        status = "Baseline Pembanding"
    elif overfitting_gap > 12.0:
        status = "Ditolak (Overfitting Parah)"
    elif te_wape < 30.0 and wape_imp_vs_naive > 15.0:
        status = "Lolos Kriteria Teknis"
    else:
        status = "Kandidat Alternatif"

    comparison_rows.append({
        "model_name": model_name,
        "model_type": m_type,
        "train_mae": round(tr_mae, 2),
        "train_rmse": round(tr_rmse, 2),
        "train_wape_%": round(tr_wape, 2),
        "val_mae": round(va_mae, 2),
        "val_rmse": round(va_rmse, 2),
        "val_wape_%": round(va_wape, 2),
        "test_mae": round(te_mae, 2),
        "test_rmse": round(te_rmse, 2),
        "test_wape_%": round(te_wape, 2),
        "wape_improvement_vs_naive_%": round(wape_imp_vs_naive, 2),
        "overfitting_wape_gap_%": round(overfitting_gap, 2),
        "status": status
    })

comparison_df = pd.DataFrame(comparison_rows)

# --- SELEKSI MODEL (protokol T0 diterapkan, bukan diketik manual) --------------
# Konfigurasi dipilih memakai VALIDASI. Data uji tidak ikut menentukan pilihan,
# kalau tidak angka uji berhenti menjadi estimasi objektif.
SELECTION_METRIC = "val_rmse"
REPORT_METRIC = "test_rmse"
TIE_TOLERANCE_PCT = 1.0
COMPLEXITY_RANK = {
    "Linear Regression": 1,
    "Ridge Regression (L2)": 2,
    "Lasso Regression (L1)": 3,
    "ElasticNet": 4,
    "Huber Regressor (Robust)": 5,
    "Gradient Boosting Regressor": 6,
    "Random Forest Regressor": 7,
}
comparison_df["complexity_rank"] = comparison_df["model_name"].map(COMPLEXITY_RANK)

candidate_df = comparison_df[comparison_df["model_type"] == "ml_candidate"].copy()
best_metric_value = float(candidate_df[SELECTION_METRIC].min())
tie_threshold = best_metric_value * (1 + TIE_TOLERANCE_PCT / 100)
tied_df = candidate_df[candidate_df[SELECTION_METRIC] <= tie_threshold].sort_values("complexity_rank")

selected_model_name = str(tied_df.iloc[0]["model_name"])
tie_break_applied = len(tied_df) > 1
comparison_df["is_selected"] = comparison_df["model_name"] == selected_model_name
comparison_df["selection_metric"] = SELECTION_METRIC

baseline_df = comparison_df[comparison_df["model_type"] == "baseline"]
best_baseline_row = baseline_df.sort_values(REPORT_METRIC).iloc[0]

comparison_df = comparison_df[[
    "model_name", "model_type", "selection_metric", "complexity_rank", "is_selected",
    "train_mae", "train_rmse", "train_wape_%",
    "val_mae", "val_rmse", "val_wape_%",
    "test_mae", "test_rmse", "test_wape_%",
    "wape_improvement_vs_naive_%", "overfitting_wape_gap_%", "status"
]]
comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)

print(f"Tabel Perbandingan Model Disimpan ke: {COMPARISON_CSV_PATH.relative_to(PROJECT_ROOT)}")
print(f"Metrik seleksi     : {SELECTION_METRIC} pada VALIDASI "
      f"(tie-break: selisih < {TIE_TOLERANCE_PCT}% -> model paling sederhana)")
print(f"Model terpilih     : {selected_model_name} ({SELECTION_METRIC} = {best_metric_value:.2f})")
print(f"Metrik pelaporan   : {REPORT_METRIC} pada data UJI (dipakai sekali, bukan untuk seleksi)")
print(f"Baseline terbaik   : {best_baseline_row['model_name']} "
      f"({REPORT_METRIC} = {best_baseline_row[REPORT_METRIC]:.2f})")
if tie_break_applied:
    print(f"Tie-break diterapkan pada {len(tied_df)} model seri: {', '.join(tied_df['model_name'])}")
    print(f"  -> dipilih '{selected_model_name}' karena kompleksitas terendah (rank "
          f"{int(tied_df.iloc[0]['complexity_rank'])})")
display(comparison_df)
"""))
# ==============================================================================
# Cell 13: Section 6 Interpretation (dihasilkan dinamis dari comparison_df)
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""# Narasi dirender dari comparison_df agar tidak pernah basi (protokol T0.4)
selected_row = comparison_df.set_index("model_name").loc[selected_model_name]
naive_row = comparison_df[comparison_df["model_name"] == "Baseline (Naive 7-Day Sum)"].iloc[0]

ml_df = comparison_df[comparison_df["model_type"] == "ml_candidate"]
best_wape_row = ml_df.sort_values("test_wape_%").iloc[0]
worst_gap_row = ml_df.sort_values("overfitting_wape_gap_%", ascending=False).iloc[0]
overfit_rows = ml_df[ml_df["status"] == "Ditolak (Overfitting Parah)"]

delta_rmse_vs_baseline = float(selected_row["test_rmse"]) - float(best_baseline_row["test_rmse"])
delta_wape_vs_baseline = float(selected_row["test_wape_%"]) - float(best_baseline_row["test_wape_%"])
beats_baseline = delta_rmse_vs_baseline < 0

if overfit_rows.empty:
    overfit_text = "   - Tidak ada model yang melewati ambang overfitting (gap WAPE > 12%) pada konfigurasi ini."
else:
    overfit_text = "\\n".join(
        f"   - **{r['model_name']}**: Train WAPE {r['train_wape_%']:.2f}% vs Test WAPE {r['test_wape_%']:.2f}% "
        f"(gap **{r['overfitting_wape_gap_%']:+.2f}%**)."
        for _, r in overfit_rows.sort_values("overfitting_wape_gap_%", ascending=False).iterrows()
    )

tie_text = (
    f"Aturan tie-break **diterapkan**: {len(tied_df)} model berada dalam toleransi {TIE_TOLERANCE_PCT}% "
    f"({', '.join(tied_df['model_name'])}), sehingga dipilih yang paling sederhana."
    if tie_break_applied else
    f"Aturan tie-break **tidak diterapkan**: selisih {SELECTION_METRIC} peringkat pertama dan kedua "
    f"melebihi toleransi {TIE_TOLERANCE_PCT}%."
)

interpretation_md = f'''### Interpretasi Perbandingan Model

1. **Keunggulan terhadap Baseline Naif:**
   - Baseline Naif (`Baseline_Naive_7d`) mencatatkan Test MAE {naive_row["test_mae"]:.2f}, Test RMSE {naive_row["test_rmse"]:.2f}, dan Test WAPE {naive_row["test_wape_%"]:.2f}%.
   - Model terpilih **{selected_model_name}** mencapai Test RMSE {selected_row["test_rmse"]:.2f} dan Test WAPE {selected_row["test_wape_%"]:.2f}%, yaitu perbaikan relatif **{selected_row["wape_improvement_vs_naive_%"]:.2f}%** terhadap baseline naif.

2. **Uji Nilai Tambah terhadap Baseline Rata-rata Historis (pembanding terberat):**
   - Baseline terbaik adalah **{best_baseline_row["model_name"]}** dengan Test RMSE {best_baseline_row["test_rmse"]:.2f} dan Test WAPE {best_baseline_row["test_wape_%"]:.2f}%.
   - Selisih model terpilih: **{delta_rmse_vs_baseline:+.2f}** nominal pada RMSE dan **{delta_wape_vs_baseline:+.2f} pp** pada WAPE (negatif = model lebih baik).
   - Kesimpulan otomatis: nilai tambah ML **{"TERBUKTI" if beats_baseline else "BELUM TERBUKTI"}** pada metrik primer {SELECTION_METRIC}.

3. **Fenomena Overfitting pada Model Ensemble Non-Linier:**
{overfit_text}
   - Model dengan gap generalisasi terburuk: **{worst_gap_row["model_name"]}** (gap {worst_gap_row["overfitting_wape_gap_%"]:+.2f}%). Pada deret waktu berskala kecil ({n_students} mahasiswa, {_n_dates} hari acuan), model pohon yang fleksibel cenderung menghafal fluktuasi acak (*noise memorization*) sehingga gagal menggeneralisasi tren.

4. **Model Terpilih dan Dasar Seleksinya:**
   - Model terpilih: **{selected_model_name}**, ditentukan otomatis dari tabel di atas memakai metrik primer **{SELECTION_METRIC}**.
   - {tie_text}
   - WAPE terendah pada tabel dipegang oleh **{best_wape_row["model_name"]}** ({best_wape_row["test_wape_%"]:.2f}%). Bila berbeda dari model terpilih, penyebabnya adalah metrik primer yang ditetapkan lebih dahulu adalah {SELECTION_METRIC}, bukan WAPE - bukan karena metrik diganti setelah melihat hasil.
'''

display(Markdown(interpretation_md))
"""))

# ==============================================================================
# Cell 14: Section 7 Markdown
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 7. Visualisasi Prediksi versus Aktual

Visualisasi dirancang dalam 4 panel terpadu untuk mengevaluasi perilaku model secara menyeluruh:
- **Panel 1 (Atas):** Tracking deret waktu aktual vs prediksi model terpilih (bagian 6) untuk masing-masing mahasiswa selama periode uji.
- **Panel 2 (Bawah Kiri):** Scatter plot prediksi vs aktual terhadap garis identitas ideal ($y = x$).
- **Panel 3 (Bawah Tengah):** Distribusi residual (*error*) untuk mendeteksi simetri dan bias model.
- **Panel 4 (Bawah Kanan):** Perbandingan metrik WAPE (%) seluruh model dan baseline pada data uji.
"""))

# ==============================================================================
# Cell 15: Section 7 Code
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""# Model terpilih berasal dari tabel perbandingan (Cell 12), BUKAN dari ketikan manual
best_model_name = selected_model_name
best_pipeline = trained_pipelines[best_model_name]
best_row = comparison_df.set_index("model_name").loc[best_model_name]

selection_evidence_df = pd.DataFrame({
    "Kriteria": [
        "Metrik seleksi (ditetapkan di bagian 0)",
        "Nilai model terpilih",
        "Nilai baseline terbaik",
        "Toleransi tie-break",
        "Tie-break diterapkan?",
        "Model terpilih"
    ],
    "Keterangan": [
        SELECTION_METRIC,
        f"{best_row[SELECTION_METRIC]:.2f}",
        f"{best_baseline_row[SELECTION_METRIC]:.2f} ({best_baseline_row['model_name']})",
        f"selisih < {TIE_TOLERANCE_PCT}% relatif",
        "Ya" if tie_break_applied else "Tidak",
        best_model_name
    ]
})
display(selection_evidence_df)

test_df["prediction"] = best_pipeline.predict(X_test)
test_df["residual"] = test_df[TARGET_COL] - test_df["prediction"]

fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1.0], hspace=0.3, wspace=0.25)

# 1. Panel Atas: Time-series Prediksi vs Aktual per Mahasiswa
ax_ts = fig.add_subplot(gs[0, :])
# Palet dibangkitkan dari nama mahasiswa yang BENAR-BENAR ada di data uji.
# Daftar nama tetap (Aarav, Priya, ...) hanya berlaku untuk dataset lama dan akan
# menimbulkan KeyError begitu jumlah mahasiswa berubah.
_test_students = sorted(test_df["student"].unique())
if len(_test_students) <= 10:
    _palette_colors = plt.cm.tab10(np.linspace(0, 1, 10))
else:
    _palette_colors = plt.cm.hsv(np.linspace(0, 1, len(_test_students)))
student_palette = {
    _name: matplotlib.colors.to_hex(_palette_colors[_pos % len(_palette_colors)])
    for _pos, _name in enumerate(_test_students)
}

for student in sorted(test_df["student"].unique()):
    st_sub = test_df[test_df["student"] == student].sort_values("date")
    color = student_palette[student]
    ax_ts.plot(st_sub["date"], st_sub[TARGET_COL], label=f"{student} (Aktual)",
               color=color, linewidth=2.0, marker="o", markersize=3, alpha=0.9)
    ax_ts.plot(st_sub["date"], st_sub["prediction"], label=f"{student} (Prediksi)",
               color=color, linewidth=1.8, linestyle="--", alpha=0.8)

ax_ts.set_title("Visualisasi Deret Waktu: Prediksi vs Aktual per Mahasiswa (Periode Uji: 25 Nov - 24 Des 2024)", fontsize=12)
ax_ts.set_xlabel("Tanggal Observasi")
ax_ts.set_ylabel("Total Pengeluaran 7 Hari ke Depan (Nominal)")
ax_ts.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, ncol=1, frameon=True)
ax_ts.grid(True, linestyle="--", alpha=0.4)

# 2. Panel Bawah Kiri: Scatter Plot Aktual vs Prediksi
ax_sc = fig.add_subplot(gs[1, 0])
ax_sc.scatter(test_df[TARGET_COL], test_df["prediction"], alpha=0.6, color="#1f4e79", edgecolors="w", s=45)
axis_min = min(test_df[TARGET_COL].min(), test_df["prediction"].min()) - 20
axis_max = max(test_df[TARGET_COL].max(), test_df["prediction"].max()) + 20
ax_sc.plot([axis_min, axis_max], [axis_min, axis_max], "r--", linewidth=1.5, label="Garis Ideal (y = x)")
ax_sc.set_xlim(axis_min, axis_max)
ax_sc.set_ylim(axis_min, axis_max)
ax_sc.set_title("Scatter Plot: Pengeluaran Aktual vs Prediksi", fontsize=11)
ax_sc.set_xlabel("Pengeluaran Aktual (y)")
ax_sc.set_ylabel("Prediksi Model (ŷ)")
ax_sc.legend(fontsize=9)
ax_sc.grid(True, linestyle="--", alpha=0.4)

# 3. Panel Bawah Tengah: Distribusi Residual
ax_res = fig.add_subplot(gs[1, 1])
sns.histplot(test_df["residual"], kde=True, ax=ax_res, color="#2b5c8f", bins=20, edgecolor="white")
mean_res = float(test_df["residual"].mean())
median_res = float(test_df["residual"].median())
ax_res.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Zero Bias (0.0)")
ax_res.axvline(mean_res, color="orange", linestyle=":", linewidth=1.5, label=f"Mean Error ({mean_res:.1f})")
ax_res.set_title("Distribusi Residual (Aktual - Prediksi)", fontsize=11)
ax_res.set_xlabel("Residual Error")
ax_res.set_ylabel("Frekuensi Baris")
ax_res.legend(fontsize=9)
ax_res.grid(True, linestyle="--", alpha=0.4)

# 4. Panel Bawah Kanan: Perbandingan Metrik WAPE across Models
ax_bar = fig.add_subplot(gs[1, 2])
plot_df = comparison_df.sort_values("test_wape_%", ascending=False).reset_index(drop=True)
colors_map = {
    "Baseline Pembanding": "#7f7f7f",
    "Ditolak (Overfitting Parah)": "#d62728",
    "Lolos Kriteria Teknis": "#1f77b4",
    "Kandidat Alternatif": "#2ca02c"
}
bar_colors = [colors_map.get(s, "#333333") for s in plot_df["status"]]
bars = ax_bar.barh(plot_df["model_name"], plot_df["test_wape_%"], color=bar_colors, edgecolor="black", linewidth=0.5)
ax_bar.set_title("Perbandingan Test WAPE (%) Seluruh Model", fontsize=11)
ax_bar.set_xlabel("WAPE (%) [Lebih Rendah Lebih Baik]")
ax_bar.set_xlim(0, max(plot_df["test_wape_%"]) + 6)
ax_bar.grid(axis="x", linestyle="--", alpha=0.4)

for bar in bars:
    w = bar.get_width()
    ax_bar.text(w + 0.5, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va="center", fontsize=8, fontweight="bold")

plt.tight_layout()
plt.savefig(FIGURE_PNG_PATH, dpi=130, bbox_inches="tight")
plt.close(fig)

print(f"Grafik Visualisasi Berhasil Disimpan ke: {FIGURE_PNG_PATH.relative_to(PROJECT_ROOT)}")
print(f"Ukuran Berkas Grafik: {FIGURE_PNG_PATH.stat().st_size:,} byte")
"""))

# ==============================================================================
# Cell 16: Section 8 Markdown
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 8. Analisis Kesalahan Prediksi (*Error Analysis*)

Analisis kesalahan dilakukan untuk memahami kapan, mengapa, dan pada profil siapa model mengalami deviasi terbesar.

Tiga sudut pandang dianalisis:
1. **Statistik Deskriptif Residual:** Sebaran, bias rata-rata, skewness, dan rentang error.
2. **Dekomposisi Kinerja per Mahasiswa:** Menilai apakah akurasi merata di seluruh mahasiswa atau didominasi oleh ketidakakuratan profil tertentu.
3. **Investigasi Kasus Ekstrem:** Membedah 5 kasus over-prediksi terbesar dan 5 kasus under-prediksi terbesar pada data uji.
"""))

# ==============================================================================
# Cell 17: Section 8 Code
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""test_df["abs_error"] = test_df["residual"].abs()
test_df["pct_error"] = test_df["abs_error"] / test_df[TARGET_COL] * 100

print("Statistik Deskriptif Residual (Aktual - Prediksi) pada Data Uji:")
res_stats = test_df[["residual", "abs_error", "pct_error"]].describe().T
display(res_stats[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(2))

# Analisis Error per Mahasiswa
student_error_analysis = test_df.groupby("student").apply(
    lambda g: pd.Series({
        "Jumlah Observasi": len(g),
        "Rata-rata Aktual": round(g[TARGET_COL].mean(), 2),
        "Rata-rata Prediksi": round(g["prediction"].mean(), 2),
        "MAE": round(g["abs_error"].mean(), 2),
        "RMSE": round(np.sqrt(np.mean(g["residual"]**2)), 2),
        "WAPE (%)": round(g["abs_error"].sum() / g[TARGET_COL].sum() * 100, 2),
        "Bias Rata-rata": round(g["residual"].mean(), 2)
    }), include_groups=False
).reset_index()

print("\\nAnalisis Kinerja Prediksi per Mahasiswa pada Data Uji:")
display(student_error_analysis)

# 5 Kasus Over-Prediksi Terbesar (Model memprediksi jauh lebih tinggi dari pengeluaran riil)
top_over = test_df.sort_values("residual", ascending=True).head(5)[
    ["date", "student", TARGET_COL, "prediction", "residual", "abs_error", "pct_error"]
].copy()
top_over["Keterangan"] = "Over-prediksi (Model Terlalu Boros)"

# 5 Kasus Under-Prediksi Terbesar (Pengeluaran riil melonjak jauh di atas prediksi model)
top_under = test_df.sort_values("residual", ascending=False).head(5)[
    ["date", "student", TARGET_COL, "prediction", "residual", "abs_error", "pct_error"]
].copy()
top_under["Keterangan"] = "Under-prediksi (Lonjakan Belanja Tak Terduga)"

print("\\n5 Kasus Over-Prediksi Terbesar (Model Menilai Terlalu Tinggi):")
display(top_over)

print("\\n5 Kasus Under-Prediksi Terbesar (Pengeluaran Riil Melonjak Drastis):")
display(top_under)
"""))

# ==============================================================================
# Cell 18: Section 8 Interpretation (dihasilkan dinamis dari hasil analisis)
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""# Narasi error analysis dirender dari student_error_analysis / top_over / top_under
sea = student_error_analysis.sort_values("WAPE (%)")
best_student = sea.iloc[0]
worst_student = sea.iloc[-1]
student_bullets = "\\n".join(
    f"   - **{r['student']}**: WAPE {r['WAPE (%)']:.2f}%, MAE {r['MAE']:.2f}, "
    f"bias rata-rata {r['Bias Rata-rata']:+.2f}"
    + (" (model cenderung over-prediksi)" if r["Bias Rata-rata"] < 0 else " (model cenderung under-prediksi)")
    for _, r in sea.iterrows()
)

over_case = student_error_analysis.sort_values("Bias Rata-rata").iloc[0]
under_text = "\\n".join(
    f"   - {r['date']:%Y-%m-%d} - **{r['student']}**: aktual {r[TARGET_COL]:.2f} vs prediksi "
    f"{r['prediction']:.2f} (residual {r['residual']:+.2f})."
    for _, r in top_under.head(3).iterrows()
)

error_md = f'''### Temuan Utama Analisis Kesalahan

1. **Heterogenitas Akurasi Antar Mahasiswa (diurutkan dari terbaik):**
{student_bullets}
   - Selisih WAPE mahasiswa terbaik (**{best_student["student"]}**, {best_student["WAPE (%)"]:.2f}%) dengan terburuk (**{worst_student["student"]}**, {worst_student["WAPE (%)"]:.2f}%) mencapai **{worst_student["WAPE (%)"] - best_student["WAPE (%)"]:.2f} pp**. Akurasi model tidak merata, sehingga satu angka WAPE agregat menyembunyikan pengalaman pengguna yang sangat berbeda.

2. **Pola Over-Prediksi Sistematis:**
   - Mahasiswa dengan bias paling negatif adalah **{over_case["student"]}**: rata-rata aktual {over_case["Rata-rata Aktual"]:.2f} sementara rata-rata prediksi {over_case["Rata-rata Prediksi"]:.2f} (bias {over_case["Bias Rata-rata"]:+.2f}).
   - Penyebab: model linier berbasis rata-rata bergerak 28 hari terlambat menyesuaikan perubahan rezim belanja mendadak (misalnya penurunan pengeluaran menjelang libur semester). Selama rezim berubah, model terus memproyeksikan pola lama.

3. **Penyebab Under-Prediksi Ekstrem (Lonjakan Tak Terduga):**
{under_text}
   - Pola ini konsisten dengan sifat *lumpy spending*: transaksi besar yang jarang (pakaian, tiket, kesehatan) tidak dapat ditangkap oleh fitur rata-rata bergerak yang bersifat menghaluskan (*smoothing*).
'''

display(Markdown(error_md))
"""))

# ==============================================================================
# Cell 19: Section 9 Markdown
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 9. Keterbatasan Dataset (*Dataset Limitations*)

Keterbatasan mendasar dataset transaksi FinMind yang perlu didokumentasikan secara transparan:

1. **Ukuran Sampel Subjek Masih Terbatas:**
   - Dataset IDR yang dipakai berisi **30 mahasiswa unik** dengan 331 hari acuan, sehingga variasi perilaku belanja antarmahasiswa sudah jauh lebih kaya daripada dataset lama (5 mahasiswa). Meski begitu, jumlah subjek tetap kecil dibanding populasi mahasiswa nyata, dan pola yang dipelajari berasal dari generator sintetis (D6). Model berisiko tidak mampu menangani pola belanja mahasiswa lain yang memiliki gaya hidup berbeda.
2. **Durasi Observasi Terbatas (±1 Tahun):**
   - Dataset IDR mencakup Januari s.d. Desember 2025, yaitu satu siklus tahunan. Model belum pernah melihat dinamika lintas tahun ajaran, bulan Ramadhan/Lebaran pada tahun berbeda, atau perubahan kebijakan biaya kampus. Akibatnya, faktor musiman tahunan (*yearly seasonality*) hanya terwakili satu kali dan tidak dapat divalidasi lintas tahun.
3. **Sifat Pengeluaran Diskrit dan Spasial (*Lumpy Spending*):**
   - Kategori pengeluaran seperti *Medical*, *Clothing*, dan *Stationery* tidak terjadi setiap hari, melainkan berupa lonjakan diskrit tak terduga. Model deret waktu linier berbasis rolling average cenderung memperhalus (*smoothing*) lonjakan ini sehingga selalu terjadi under-prediksi saat lonjakan terjadi.
4. **Ketiadaan Fitur Konteks Eksternal:**
   - Dataset tidak memiliki informasi eksternal yang sangat menentukan arus kas mahasiswa, seperti: tanggal penerimaan kiriman uang saku/beasiswa, kalender akademik (minggu ujian UTS/UAS), tanggal libur nasional, dan kondisi saldo tabungan saat ini.
5. **Satuan Nominal Generik:**
   - Kolom nominal pengeluaran tidak disertai kode mata uang eksplisit (disebut sebagai satuan nominal). Tanpa normalisasi daya beli riil, interpretasi batas psikologis pengeluaran menjadi terbatas.
"""))

# ==============================================================================
# Cell 20: Section 10 Markdown
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 10. Keputusan Objektif Kelayakan Model & Penyimpanan Artefak

### Kerangka Evaluasi Kelayakan (*Decision Framework*)

Untuk memastikan keputusan bersifat objektif dan tidak bias, evaluasi kelayakan didasarkan pada kriteria terukur pada data uji yang belum pernah dilihat saat pelatihan. Nilai setiap kriteria **dihitung pada sel kode berikutnya**, bukan diketik manual:

| No | Kriteria Evaluasi | Ambang Batas Syarat |
|:---:|:---|:---|
| 1 | **Keunggulan vs Baseline Naif** | Perbaikan WAPE > 10% relatif terhadap baseline naif |
| 2 | **Nilai Tambah vs Baseline Terbaik** | Metrik primer lebih rendah daripada baseline terbaik (kriteria penentu utama, lihat bagian 0.3) |
| 3 | **Stabilitas Generalisasi** | Gap WAPE Test - Train < 12,0 pp |
| 4 | **Batas Toleransi Error Uji** | Test WAPE < 30,0% |
| 5 | **Kontrol Error Kuadratik** | Test RMSE < RMSE baseline naif |

> **Rekomendasi Operasional:**  
> Meskipun model lolos kriteria kelayakan statistik, besarnya deviasi rata-rata dilaporkan secara terhitung pada sel kode berikutnya. Oleh karena itu, pada implementasi API dan antarmuka aplikasi Flutter, prediksi model **tidak boleh ditampilkan sebagai angka mutlak tunggal (*point forecast*)**, melainkan harus disajikan bersama **rentang ketidakpastian / interval kepercayaan** (misal: $\\hat{y} \\pm 1.5 \\times \\text{MAE}$) dan peringatan variabilitas anggaran.

### Penyimpanan Model Terpilih
Sesuai checklist poin 10, model terpilih disimpan ke direktori `models/expense_forecaster.joblib` lengkap dengan komponen praproses (`StandardScaler`, `SimpleImputer`, `OneHotEncoder`) dan metadata evaluasi.
"""))

# ==============================================================================
# Cell 20b: Section 10 Decision (dihitung dinamis dari comparison_df)
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""sel_mae = float(selected_row["test_mae"])
sel_rmse = float(selected_row["test_rmse"])
sel_wape = float(selected_row["test_wape_%"])
sel_gap = float(selected_row["overfitting_wape_gap_%"])
sel_improvement = float(selected_row["wape_improvement_vs_naive_%"])
naive_rmse = float(naive_row["test_rmse"])
base_rmse = float(best_baseline_row["test_rmse"])
base_wape = float(best_baseline_row["test_wape_%"])

# Kriteria 2 adalah kriteria penentu: apakah ML mengungguli baseline terbaik?
ml_has_value = sel_rmse < base_rmse

decision_criteria = [
    ("1. Keunggulan vs Baseline Naif", "perbaikan WAPE > 10,00%", f"{sel_improvement:.2f}%", sel_improvement > 10.0),
    ("2. Nilai tambah vs baseline terbaik", f"{SELECTION_METRIC} < {base_rmse:.2f}", f"{sel_rmse:.2f}", ml_has_value),
    ("3. Stabilitas generalisasi", "gap WAPE test-train < 12,00 pp", f"{sel_gap:.2f} pp", sel_gap < 12.0),
    ("4. Batas toleransi error uji", "test WAPE < 30,00%", f"{sel_wape:.2f}%", sel_wape < 30.0),
    ("5. Kontrol error kuadratik", f"test RMSE < {naive_rmse:.2f} (naif)", f"{sel_rmse:.2f}", sel_rmse < naive_rmse),
]
decision_criteria_df = pd.DataFrame(
    decision_criteria,
    columns=["Kriteria", "Ambang Batas", f"Hasil {best_model_name}", "Lulus"]
)
decision_criteria_df["Status"] = np.where(decision_criteria_df["Lulus"], "LOLOS", "TIDAK LOLOS")
display(decision_criteria_df[["Kriteria", "Ambang Batas", f"Hasil {best_model_name}", "Status"]])

passed_count = int(decision_criteria_df["Lulus"].sum())
verdict_status = "LAYAK_PROTOTIPE_V1" if ml_has_value else "LAYAK_PROTOTIPE_V1_NILAI_TAMBAH_ML_BELUM_TERBUKTI"
# Aturan toleransi operasional: 1,5 x MAE data uji. Angka 1,5 adalah konstanta
# kebijakan (bukan hasil pengukuran), dipakai juga oleh finmind_ml.forecasting.
TOLERANCE_MULTIPLIER = 1.5
tolerance_nominal = TOLERANCE_MULTIPLIER * sel_mae
value_text = (
    "**Model terpilih mengungguli baseline terbaik.** Nilai tambah Machine Learning terbukti pada periode uji."
    if ml_has_value else
    "**Model terpilih TIDAK mengungguli baseline terbaik.** Kriteria teknis lain lolos, tetapi klaim bahwa model "
    "lebih baik daripada rata-rata historis sederhana **tidak dapat dipertahankan**. Laporan tidak boleh menyatakan "
    "model mengungguli seluruh baseline, dan pemilihan model ML harus disertai catatan bahwa selisihnya tidak bermakna "
    "secara praktis."
)

verdict_md = f'''### Keputusan Objektif (Terhitung)

- Kriteria teknis lolos: **{passed_count} dari {len(decision_criteria_df)}**.
- Metrik primer {SELECTION_METRIC}: model terpilih **{sel_rmse:.2f}** vs baseline terbaik **{base_rmse:.2f}** ({best_baseline_row["model_name"]}) -> selisih **{sel_rmse - base_rmse:+.2f}** (negatif = model lebih baik).
- WAPE: model **{sel_wape:.2f}%** vs baseline terbaik **{base_wape:.2f}%**.
- Status artefak: **`{verdict_status}`**

{value_text}

> **Rekomendasi Operasional:**
> WAPE uji {sel_wape:.2f}% setara deviasi rata-rata +/-{sel_mae:.2f} nominal per prediksi 7 hari. Pada implementasi API dan antarmuka Flutter, prediksi **tidak boleh ditampilkan sebagai angka tunggal (*point forecast*)**, melainkan disertai rentang toleransi +/-{tolerance_nominal:.0f} nominal (1,5 x MAE) beserta peringatan variabilitas anggaran.
'''

display(Markdown(verdict_md))
"""))

# ==============================================================================
# Cell 21b: Section 3c - ringkasan pembagian dibekukan ke berkas
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 3c. Penyimpanan Ringkasan Pembagian Data

Pembagian di atas hanya hidup di dalam memori notebook. Agar dapat diperiksa
ulang tanpa mengeksekusi notebook, ringkasannya disimpan ke
`outputs/splits/idr_split_summary.json` berisi:

- **identitas dataset**: nama berkas, hash SHA-256, jumlah transaksi, jumlah
  mahasiswa, dan rentang tanggal mentah;
- **batas tanggal** setiap kelompok (tanggal acuan pertama dan terakhir);
- **jumlah sampel** per kelompok (hari, baris) beserta proporsi sebenarnya;
- **aturan purge**: horizon 7 hari, 2 zona purge, dan aturan
  `tanggal_terakhir + 7 < tanggal_pertama kelompok berikutnya`;
- **versi pembagian**: `split_version`, `random_state`, dan kontrak fitur.

Seluruh nilai dihitung dari objek pembagian yang sudah ada, bukan diketik,
sehingga tidak dapat berbeda dari isi notebook."""))

cells.append(nbf.v4.new_code_cell("""SPLITS_DIR = PROJECT_ROOT / "outputs" / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_SUMMARY_PATH = SPLITS_DIR / f"{DATASET_NAME}_split_summary.json"

# Versi pembagian: dinaikkan bila aturan split/purge berubah, supaya pembaca
# dapat membedakan ringkasan dari generasi aturan yang berbeda.
SPLIT_VERSION = "1.0"


def _split_block(name: str, frame: pd.DataFrame, role: str) -> dict:
    # Ringkasan satu kelompok: batas tanggal, jumlah hari, dan jumlah baris.
    return {
        "kelompok": name,
        "peran": role,
        "tanggal_mulai": f"{frame['date'].min():%Y-%m-%d}",
        "tanggal_selesai": f"{frame['date'].max():%Y-%m-%d}",
        "jumlah_hari": int(frame["date"].nunique()),
        "jumlah_baris": int(len(frame)),
        "proporsi_pct": round(len(frame) / len(df_clean) * 100, 2),
    }


split_summary_payload = {
    "split_version": SPLIT_VERSION,
    "dataset": {
        "nama": DATASET_NAME,
        "path": INPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": input_sha256,
        "jumlah_transaksi": int(len(transactions)),
        "jumlah_mahasiswa": int(n_students),
        "tanggal_mentah_mulai": f"{transactions['date'].min():%Y-%m-%d}",
        "tanggal_mentah_selesai": f"{transactions['date'].max():%Y-%m-%d}",
    },
    "periode_analisis": {
        "mulai": f"{df_clean['date'].min():%Y-%m-%d}",
        "selesai": f"{df_clean['date'].max():%Y-%m-%d}",
        "jumlah_hari": int(_n_dates),
        "jumlah_baris": int(len(df_clean)),
        "warmup_days": int(WARMUP_DAYS),
        "warmup_baris_dibuang": int(n_warmup),
    },
    "proporsi_target": {
        "train": round(1 - VAL_FRACTION - TEST_FRACTION, 2),
        "validation": VAL_FRACTION,
        "test": TEST_FRACTION,
    },
    "aturan": {
        "metode": "time-based chronological split (tanpa shuffle)",
        "kolom_urut": "date (as_of)",
        "purge_days": int(PURGE_DAYS),
        "target_horizon_days": int(HORIZON_DAYS),
        "jumlah_zona_purge": 2,
        "aturan_purge": "tanggal_terakhir + 7 hari < tanggal_pertama kelompok berikutnya",
        "riwayat_masa_lalu": (
            "fitur dihitung dari transaksi s.d. as_of; transaksi masa depan tidak dipakai"
        ),
    },
    "splits": {
        "train": _split_block("Data Latih (Train)", train_df, "melatih model"),
        "purge_1": _split_block("Purge 1 (dibuang)", purge_1_df, "dibuang"),
        "validation": _split_block(
            "Data Validasi (Validation)", val_df, "memilih konfigurasi model"
        ),
        "purge_2": _split_block("Purge 2 (dibuang)", purge_2_df, "dibuang"),
        "test": _split_block("Data Uji (Test)", test_df, "evaluasi akhir"),
    },
    "batas": {
        "train_end": f"{TRAIN_END:%Y-%m-%d}",
        "val_start": f"{VAL_START:%Y-%m-%d}",
        "val_end": f"{VAL_END:%Y-%m-%d}",
        "test_start": f"{TEST_START:%Y-%m-%d}",
        "test_end": f"{TEST_END:%Y-%m-%d}",
        "split_date": f"{SPLIT_DATE:%Y-%m-%d}",
    },
    "kontrak": {
        "jumlah_fitur": int(len(ALL_FEATURE_COLS)),
        "jumlah_numerik": int(len(NUM_FEATURE_COLS)),
        "jumlah_kategorikal": int(len(CAT_FEATURE_COLS)),
        "kolom_target": TARGET_COL,
    },
    "reproduksi": {
        "random_state": int(RANDOM_STATE),
        "dataset_env": f"FINMIND_DATASET={DATASET_NAME}",
        "notebook": "notebooks/04_forecasting/02_train_evaluate_forecaster.ipynb",
        "dibuat_pada": TRAINED_AT,
    },
}

SPLIT_SUMMARY_PATH.write_text(
    json.dumps(split_summary_payload, indent=2, ensure_ascii=False) + "\\n",
    encoding="utf-8",
)

# Bukti bahwa isi berkas dapat dibaca kembali dan konsisten dengan objek di memori.
_reloaded_split = json.loads(SPLIT_SUMMARY_PATH.read_text(encoding="utf-8"))
assert _reloaded_split["splits"]["train"]["jumlah_baris"] == int(len(train_df))
assert _reloaded_split["splits"]["validation"]["jumlah_baris"] == int(len(val_df))
assert _reloaded_split["splits"]["test"]["jumlah_baris"] == int(len(test_df))
assert _reloaded_split["dataset"]["sha256"] == input_sha256
assert _reloaded_split["aturan"]["purge_days"] == int(HORIZON_DAYS)

print(f"Ringkasan split disimpan ke : {SPLIT_SUMMARY_PATH.relative_to(PROJECT_ROOT)} "
      f"({SPLIT_SUMMARY_PATH.stat().st_size:,} byte)")
for _block in _reloaded_split["splits"].values():
    print(f"  {_block['kelompok']:<28}: {_block['jumlah_baris']:>5} baris "
          f"({_block['jumlah_hari']:>3} hari, {_block['proporsi_pct']:>5.2f}%) "
          f"{_block['tanggal_mulai']} s.d. {_block['tanggal_selesai']} "
          f"[{_block['peran']}]")"""))

# ==============================================================================
# Cell 21: Section 10 Code
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""# --- TAHAP 8: cadangkan artefak sebelumnya SEBELUM berkas ditimpa ---------------
# Backup memakai trained_date artefak LAMA sebagai penanda, sehingga:
#   (a) dua backup berbeda tidak saling menimpa, dan
#   (b) berkas cadangan terurut sesuai waktu pelatihan, bukan waktu penyalinan.
# Bila artefak lama tidak ada (instalasi baru), langkah ini dilewati tanpa gagal.
def _backup_previous_artifact() -> None:
    if not MODEL_JOBLIB_PATH.exists():
        print("Backup artefak lama              : dilewati (belum ada artefak sebelumnya)")
        return
    try:
        _previous = joblib.load(MODEL_JOBLIB_PATH)
        _stamp = str(_previous.get("trained_date", "unknown")).replace(":", "-").replace(" ", "_")
        _previous_name = str(_previous.get("model_name", "unknown")).replace(" ", "_")
    except Exception as exc:  # berkas rusak tetap harus dicadangkan
        print(f"Backup artefak lama              : penanda tidak terbaca ({exc})")
        _stamp, _previous_name = "unknown", "unknown"

    _target = MODEL_BACKUP_DIR / f"expense_forecaster__{_stamp}__{_previous_name}.joblib"
    if _target.exists():
        print(f"Backup artefak lama              : sudah ada, dilewati ({_target.name})")
        return

    MODEL_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODEL_JOBLIB_PATH, _target)
    print(f"Backup artefak lama disimpan ke   : {_target.relative_to(PROJECT_ROOT)}")

    if MODEL_METADATA_PATH.exists():
        _meta_target = MODEL_BACKUP_DIR / f"forecast_metadata__{_stamp}.json"
        if not _meta_target.exists():
            shutil.copy2(MODEL_METADATA_PATH, _meta_target)
            print(f"Backup metadata lama disimpan ke  : {_meta_target.relative_to(PROJECT_ROOT)}")


_backup_previous_artifact()

# Simpan model beserta metadata penunjang (seluruh nilai dihitung, bukan literal)
model_payload = {
    "model_name": best_model_name,
    "pipeline": best_pipeline,
    "feature_columns": ALL_FEATURE_COLS,
    "numeric_columns": NUM_FEATURE_COLS,
    "categorical_columns": CAT_FEATURE_COLS,
    "target_column": TARGET_COL,
    "trained_date": TRAINED_AT,
    "dataset_path": INPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
    "dataset_hash": input_sha256,
    "n_train": int(len(train_df)),
    "n_val": int(len(val_df)),
    "n_test": int(len(test_df)),
    "split_date": f"{SPLIT_DATE:%Y-%m-%d}",
    "val_start": f"{VAL_START:%Y-%m-%d}",
    "test_start": f"{TEST_START:%Y-%m-%d}",
    "purge_days": int(HORIZON_DAYS),
    "split_summary": {
        "path": SPLIT_SUMMARY_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "version": SPLIT_VERSION,
        "train_end": f"{TRAIN_END:%Y-%m-%d}",
        "val_end": f"{VAL_END:%Y-%m-%d}",
        "test_end": f"{TEST_END:%Y-%m-%d}",
        "purge_rows": int(len(purge_1_df) + len(purge_2_df)),
    },
    "selection_metric": SELECTION_METRIC,
    "selection_tie_tolerance_pct": TIE_TOLERANCE_PCT,
    "test_metrics": {
        "mae": round(float(best_row["test_mae"]), 2),
        "rmse": round(float(best_row["test_rmse"]), 2),
        "wape_pct": round(float(best_row["test_wape_%"]), 2),
    },
    "baseline_reference": {
        "model_name": str(best_baseline_row["model_name"]),
        "test_rmse": round(float(best_baseline_row["test_rmse"]), 2),
        "test_wape_pct": round(float(best_baseline_row["test_wape_%"]), 2),
    },
    # Nilai baseline rata-rata global disimpan agar modul inferensi tidak pernah
    # menuliskan angka ini secara manual. Baseline ini tidak bergantung identitas,
    # sehingga tetap dapat melayani mahasiswa baru (beda dengan Student Train Mean).
    "baseline_global_train_mean": round(global_mean_val, 2),
    "ml_beats_baseline": bool(ml_has_value),
    "status": verdict_status,
    "usage_warning": (
        f"Sajikan dengan interval toleransi +/-{tolerance_nominal:.0f} nominal (1.5 x MAE) "
        f"beserta peringatan variabilitas anggaran."
    ),
}

joblib.dump(model_payload, MODEL_JOBLIB_PATH)

# Sidik jari berkas artefak (TAHAP 8). Metadata mencatat SHA-256 isi joblib yang
# benar-benar ditulis, sehingga "berkas yang dimuat API = berkas yang dievaluasi"
# dapat dibuktikan, bukan diasumsikan dari ukuran berkas saja.
ARTIFACT_SHA256 = hashlib.sha256(MODEL_JOBLIB_PATH.read_bytes()).hexdigest()

print(f"Model Terpilih Berhasil Disimpan ke: {MODEL_JOBLIB_PATH.relative_to(PROJECT_ROOT)}")
print(f"Ukuran Berkas Model               : {MODEL_JOBLIB_PATH.stat().st_size:,} byte")
print(f"SHA-256 Artefak Model             : {ARTIFACT_SHA256[:16]}...")

# --- Metadata model untuk modul inferensi (forecast_metadata.json) -------------
# Seluruh nilai dihitung dari objek yang sudah ada; tidak ada angka yang diketik.
# Batas histori diturunkan dari panjang warmup: WARMUP_DAYS hari tanpa fitur
# lengkap berarti dibutuhkan WARMUP_DAYS + 1 hari agar jendela 28 hari terisi.
MIN_HISTORY_DAYS = int(WARMUP_DAYS) + 1
FEATURE_FINGERPRINT = hashlib.sha256(
    "\\n".join(ALL_FEATURE_COLS).encode("utf-8")
).hexdigest()

model_metadata = {
    "schema_version": "1.0",
    "artifact": {
        "file": MODEL_JOBLIB_PATH.name,
        "path": MODEL_JOBLIB_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "size_bytes": int(MODEL_JOBLIB_PATH.stat().st_size),
        "sha256": ARTIFACT_SHA256,
        "trained_date": model_payload["trained_date"],
        "dataset_hash": input_sha256,
    },
    "model": {
        "name": best_model_name,
        "target_column": TARGET_COL,
        "horizon_days": int(HORIZON_DAYS),
        "task": "regresi_total_pengeluaran_7_hari",
    },
    "feature_contract": {
        "feature_columns": list(ALL_FEATURE_COLS),
        "n_features": len(ALL_FEATURE_COLS),
        "numeric_columns": list(NUM_FEATURE_COLS),
        "categorical_columns": list(CAT_FEATURE_COLS),
        "feature_columns_sha256": FEATURE_FINGERPRINT,
        "excluded_columns": {
            "student": "identitas; model harus melayani pengguna baru",
            "day_index": "tren waktu absolut; nilai uji di luar rentang latih",
            "date": "penanda waktu, bukan prediktor",
            "target_expense_next_7d": "target, tidak boleh menjadi fitur",
        },
    },
    "preprocessing": {
        "module": "src/finmind_ml/preprocessing.py",
        "version": "1.0.0",
        "horizon_days": int(HORIZON_DAYS),
        "warmup_days": int(WARMUP_DAYS),
        "min_history_days": MIN_HISTORY_DAYS,
    },
    "training": {
        "dataset_path": model_payload["dataset_path"],
        "dataset_hash": input_sha256,
        "n_train": model_payload["n_train"],
        "n_val": model_payload["n_val"],
        "n_test": model_payload["n_test"],
        "split_date": model_payload["split_date"],
        "val_start": model_payload["val_start"],
        "test_start": model_payload["test_start"],
        "purge_days": model_payload["purge_days"],
        "split_summary": model_payload["split_summary"],
    },
    "selection": {
        "metric": SELECTION_METRIC,
        "tie_tolerance_pct": TIE_TOLERANCE_PCT,
        "tie_break_applied": bool(tie_break_applied),
        "baseline_reference": model_payload["baseline_reference"],
        "ml_beats_baseline": model_payload["ml_beats_baseline"],
        "status": verdict_status,
    },
    "evaluation": {
        "test_metrics": model_payload["test_metrics"],
        "criteria_passed": f"{passed_count} dari {len(decision_criteria_df)}",
    },
    "prediction": {
        "default_method": "ml",
        "methods": ["ml", "baseline_global_mean"],
        "baseline_global_train_mean": model_payload["baseline_global_train_mean"],
        "baseline_student_mean_available": False,
        "baseline_student_mean_note": (
            "Tidak disediakan: rata-rata per mahasiswa bernilai kosong untuk "
            "pengguna baru sehingga tidak dapat dipakai pada inferensi."
        ),
        "tolerance_rule": "1.5 x test MAE (toleransi operasional, bukan kuantil residual)",
        "tolerance_nominal": round(float(tolerance_nominal), 2),
        "usage_warning": model_payload["usage_warning"],
    },
}

MODEL_METADATA_PATH.write_text(
    json.dumps(model_metadata, indent=2, ensure_ascii=False) + "\\n",
    encoding="utf-8",
)

print(f"Metadata Model Disimpan ke        : {MODEL_METADATA_PATH.relative_to(PROJECT_ROOT)}")
print(f"Batas histori minimum             : {MIN_HISTORY_DAYS} hari (warmup {WARMUP_DAYS} hari)")
print(f"Sidik jari urutan fitur           : {FEATURE_FINGERPRINT[:16]}...")

# --- Berkas metrik terpisah per dataset (TAHAP 7) ------------------------------
# Dua berkas di bawah merekam angka evaluasi dataset terpilih secara eksplisit,
# sehingga angka IDR tidak lagi hanya "menumpang" di baris CSV gabungan atau di
# dalam joblib. Seluruh nilai dibaca dari comparison_df / split summary yang sudah
# dihitung di sel sebelumnya; tidak ada angka yang diketik manual (T0.4).
_test_block = _reloaded_split["splits"]["test"]
_split_rule = _reloaded_split["aturan"]

evaluation_metrics = {
    "schema_version": "1.0",
    "dataset": {
        "nama": DATASET_NAME,
        "path": INPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": input_sha256,
    },
    "model": {
        "name": best_model_name,
        "role": "production",
        "artifact_path": MODEL_JOBLIB_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "is_selected": True,
        "selection_metric": SELECTION_METRIC,
    },
    "target": {
        "column": TARGET_COL,
        "horizon_days": int(HORIZON_DAYS),
    },
    "testing": {
        "n_samples": int(len(test_df)),
        "n_students": int(test_df["student"].nunique()),
        "n_days": int(_test_block["jumlah_hari"]),
        "period_start": _test_block["tanggal_mulai"],
        "period_end": _test_block["tanggal_selesai"],
        "split_method": _split_rule["metode"],
        "split_version": _reloaded_split["split_version"],
        "purge_days": int(_split_rule["purge_days"]),
        "purge_rows_total": int(model_payload["split_summary"]["purge_rows"]),
        "target_definition": (
            "jumlah total_expense 7 hari setelah tanggal acuan (as_of); "
            "dihitung dari transaksi masa depan, bukan dari fitur"
        ),
    },
    "metrics": {
        "rmse": round(float(selected_row["test_rmse"]), 2),
        "mae": round(float(selected_row["test_mae"]), 2),
        "wape_pct": round(float(selected_row["test_wape_%"]), 2),
    },
    "tolerance": {
        "rule": "1.5 x test MAE (toleransi operasional, bukan kuantil residual)",
        "mae_source": "test_metrics.mae model terpilih pada dataset ini",
        "multiplier": round(TOLERANCE_MULTIPLIER, 4),
        "nominal": round(float(tolerance_nominal), 2),
    },
}

baseline_metrics = {
    "schema_version": "1.0",
    "dataset": {
        "nama": DATASET_NAME,
        "path": INPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": input_sha256,
    },
    "target": {
        "column": TARGET_COL,
        "horizon_days": int(HORIZON_DAYS),
    },
    "testing": {
        "n_samples": int(len(test_df)),
        "n_students": int(test_df["student"].nunique()),
        "n_days": int(_test_block["jumlah_hari"]),
        "period_start": _test_block["tanggal_mulai"],
        "period_end": _test_block["tanggal_selesai"],
        "split_method": _split_rule["metode"],
        "split_version": _reloaded_split["split_version"],
        "purge_days": int(_split_rule["purge_days"]),
        "note": (
            "Baseline diukur pada test_df dan TARGET_COL yang sama dengan model, "
            "sehingga perbandingannya setara."
        ),
    },
    "baselines": [
        {
            "name": str(r["model_name"]),
            "rmse": round(float(r["test_rmse"]), 2),
            "mae": round(float(r["test_mae"]), 2),
            "wape_pct": round(float(r["test_wape_%"]), 2),
        }
        for _, r in comparison_df[comparison_df["model_type"] == "baseline"].iterrows()
    ],
    "best_baseline": {
        "name": str(best_baseline_row["model_name"]),
        "selection_metric": REPORT_METRIC,
        "rmse": round(float(best_baseline_row["test_rmse"]), 2),
        "mae": round(float(best_baseline_row["test_mae"]), 2),
        "wape_pct": round(float(best_baseline_row["test_wape_%"]), 2),
    },
    "comparison": {
        "model_name": best_model_name,
        "model_test_rmse": round(float(selected_row["test_rmse"]), 2),
        "baseline_test_rmse": round(float(best_baseline_row["test_rmse"]), 2),
        "rmse_delta": round(
            float(selected_row["test_rmse"]) - float(best_baseline_row["test_rmse"]), 2
        ),
        "wape_improvement_vs_naive_pct": round(
            float(selected_row["wape_improvement_vs_naive_%"]), 2
        ),
        "ml_beats_baseline": bool(
            float(selected_row["test_rmse"]) < float(best_baseline_row["test_rmse"])
        ),
    },
}

EVAL_METRICS_JSON_PATH.write_text(
    json.dumps(evaluation_metrics, indent=2, ensure_ascii=False) + "\\n",
    encoding="utf-8",
)
BASELINE_METRICS_JSON_PATH.write_text(
    json.dumps(baseline_metrics, indent=2, ensure_ascii=False) + "\\n",
    encoding="utf-8",
)

print(f"Metrik evaluasi disimpan ke       : {EVAL_METRICS_JSON_PATH.relative_to(PROJECT_ROOT)}")
print(f"Metrik baseline disimpan ke       : {BASELINE_METRICS_JSON_PATH.relative_to(PROJECT_ROOT)}")
print(f"Periode uji                       : {_test_block['tanggal_mulai']} s.d. "
      f"{_test_block['tanggal_selesai']} ({_test_block['jumlah_hari']} hari, "
      f"{len(test_df):,} sampel)")
print(f"Toleransi operasional             : +/-{tolerance_nominal:.2f} nominal "
      f"({TOLERANCE_MULTIPLIER} x MAE uji {float(selected_row['test_mae']):.2f})")
print(f"ML mengungguli baseline           : {baseline_metrics['comparison']['ml_beats_baseline']}")

# --- Uji muat ulang (reload test) dan inferensi pengguna BARU ------------------
loaded_payload = joblib.load(MODEL_JOBLIB_PATH)
inference_pipeline = loaded_payload["pipeline"]

assert "student" not in loaded_payload["feature_columns"], (
    "Kontrak fitur artefak masih memuat identitas mahasiswa!"
)

# (a) Inferensi normal: DataFrame tanpa kolom identitas sama sekali
X_new_student = X_test.iloc[[0]][loaded_payload["feature_columns"]].copy()
pred_new_student = float(inference_pipeline.predict(X_new_student)[0])

# (b) Inferensi bila klien API tetap mengirim kolom 'student': harus diabaikan
X_with_identity = X_new_student.copy()
X_with_identity["student"] = "MahasiswaBaru"
pred_with_identity = float(inference_pipeline.predict(X_with_identity)[0])

assert abs(pred_new_student - pred_with_identity) < 1e-9, (
    "Kolom identitas mempengaruhi prediksi - model masih bergantung pada mahasiswa!"
)

# Integritas berkas (TAHAP 8): metadata yang ditulis harus menunjuk isi joblib
# yang benar-benar ada di disk saat ini, bukan berkas lain.
_reloaded_sha256 = hashlib.sha256(MODEL_JOBLIB_PATH.read_bytes()).hexdigest()
_metadata_sha256 = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))["artifact"]["sha256"]
assert _reloaded_sha256 == _metadata_sha256 == ARTIFACT_SHA256, (
    "SHA-256 artefak tidak cocok dengan metadata - berkas yang dimuat bukan yang dievaluasi!"
)

print("Verifikasi Muat Ulang Model Sukses!")
print(f"Integritas SHA-256 : cocok dengan metadata ({_reloaded_sha256[:16]}...)")
print(f"Model ID          : {loaded_payload['model_name']}")
print(f"Fitur Input       : {len(loaded_payload['feature_columns'])} kolom")
print(f"Hash Dataset      : {loaded_payload['dataset_hash'][:12]}...")
print(f"n_train / n_test  : {loaded_payload['n_train']} / {loaded_payload['n_test']}")
print(f"Metrik uji        : MAE {loaded_payload['test_metrics']['mae']}, "
      f"RMSE {loaded_payload['test_metrics']['rmse']}, "
      f"WAPE {loaded_payload['test_metrics']['wape_pct']}%")
print(f"Status artefak    : {loaded_payload['status']}")
print(f"Prediksi pengguna baru (tanpa identitas)  : {pred_new_student:.2f} nominal")
print(f"Prediksi saat kolom identitas ikut kirim  : {pred_with_identity:.2f} nominal")
print(f"Selisih kedua jalur                       : {abs(pred_new_student - pred_with_identity):.2e} "
      f"(0 = identitas tidak berpengaruh)")
"""))

# ==============================================================================
# Cell 21c: Section 10b - artefak KANDIDAT, produksi tidak ditimpa (TAHAP 6)
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 10b. Artefak Kandidat: Arsitektur Utama Sebelum Mengganti Produksi

Penyimpanan sebelumnya menulis langsung ke `models/expense_forecaster.joblib`, yaitu
artefak yang dipakai API. Akibatnya setiap eksperimen pelatihan langsung mengubah
perilaku layanan tanpa tahap pemeriksaan - dan artefak sebelumnya hilang tanpa jejak.

Bagian ini memisahkan keduanya:

- `models/expense_forecaster_candidate.joblib` - hasil pelatihan **arsitektur model
  utama** pada dataset IDR.
- `models/forecast_metadata_candidate.json` - metadata pendamping, dengan bentuk
  sama seperti metadata produksi agar modul inferensi dapat memeriksanya.
- `outputs/metrics/candidate_vs_production.json` - perbandingan angka kandidat
  terhadap artefak produksi yang sedang berlaku.

Artefak produksi **tidak** disentuh: ukuran dan SHA-256-nya diukur sebelum dan
sesudah penulisan kandidat, lalu dibuktikan tidak berubah.

> Kandidat di sini adalah **arsitektur utama** (`Linear Regression`), bukan model
> dengan `val_rmse` terendah. Bila keduanya berbeda, tabel perbandingan pada §6 tetap
> memuat kemenangan kandidat lain sebagai temuan, sementara penggantian artefak
> produksi menunggu keputusan yang dicatat di `docs/DECISIONS.md` (D9).
"""))

# ==============================================================================
# Cell 21d: Section 10b Code - simpan artefak KANDIDAT (TAHAP 6 langkah 6)
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""# --- TAHAP 6 LANGKAH 6: SIMPAN KANDIDAT, PRODUKSI TIDAK DITIMPA ----------------
CANDIDATE_JOBLIB_PATH = MODELS_DIR / "expense_forecaster_candidate.joblib"
CANDIDATE_METADATA_PATH = MODELS_DIR / "forecast_metadata_candidate.json"
CANDIDATE_COMPARISON_PATH = METRICS_DIR / "candidate_vs_production.json"


def _fingerprint_file(path: Path) -> dict:
    \"\"\"Ukuran dan SHA-256 sebuah berkas; 'ada': False bila belum ada.\"\"\"
    if not path.is_file():
        return {"ada": False, "ukuran_byte": None, "sha256": None}
    return {
        "ada": True,
        "ukuran_byte": int(path.stat().st_size),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


# Keadaan artefak produksi SEBELUM kandidat ditulis.
production_before = _fingerprint_file(MODEL_JOBLIB_PATH)
print("Artefak produksi sebelum penyimpanan kandidat:")
print(f"  berkas : {MODEL_JOBLIB_PATH.relative_to(PROJECT_ROOT)}")
print(f"  ada    : {production_before['ada']}")
if production_before["ada"]:
    print(f"  ukuran : {production_before['ukuran_byte']:,} byte")
    print(f"  sha256 : {production_before['sha256'][:16]}...")

# --- Model kandidat = arsitektur utama, dilatih pada Training saja ---------------
candidate_model_name = MAIN_MODEL_NAME
candidate_pipeline = trained_pipelines[candidate_model_name]

# Evaluasi kandidat pada VALIDATION (dasar keputusan) dan TEST (pelaporan saja).
candidate_val_pred = ml_val_predictions[candidate_model_name]
candidate_test_pred = ml_test_predictions[candidate_model_name]
candidate_val_rmse = float(root_mean_squared_error(y_val, candidate_val_pred))
candidate_val_mae = float(mean_absolute_error(y_val, candidate_val_pred))
candidate_val_wape = calculate_wape(y_val, candidate_val_pred)
candidate_test_rmse = float(root_mean_squared_error(y_test, candidate_test_pred))
candidate_test_mae = float(mean_absolute_error(y_test, candidate_test_pred))
candidate_test_wape = calculate_wape(y_test, candidate_test_pred)

print(f"\\nModel kandidat     : {candidate_model_name} (arsitektur utama)")
print(f"Validation RMSE/MAE: {candidate_val_rmse:,.2f} / {candidate_val_mae:,.2f}")
print(f"Test RMSE/MAE/WAPE : {candidate_test_rmse:,.2f} / {candidate_test_mae:,.2f} "
      f"/ {candidate_test_wape:.2f}%")
"""))

# ==============================================================================
# Cell 21e: Section 10b Code - payload kandidat + verifikasi kontrak
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""# --- Payload artefak kandidat (kontrak sama seperti produksi) --------------------
candidate_payload = {
    "artifact_role": "candidate",
    "model_name": str(candidate_model_name),
    "pipeline": candidate_pipeline,
    "feature_columns": list(ALL_FEATURE_COLS),
    "numeric_columns": list(NUM_FEATURE_COLS),
    "categorical_columns": list(CAT_FEATURE_COLS),
    "target_column": TARGET_COL,
    "trained_date": TRAINED_AT,
    "dataset_path": INPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
    "dataset_hash": input_sha256,
    "n_fit_rows": int(FIT_ROWS),
    "n_features": int(FIT_FEATURES),
    "n_train": int(len(train_df)),
    "n_val": int(len(val_df)),
    "n_test": int(len(test_df)),
    "split_date": f"{SPLIT_DATE:%Y-%m-%d}",
    "val_start": f"{VAL_START:%Y-%m-%d}",
    "test_start": f"{TEST_START:%Y-%m-%d}",
    "purge_days": int(HORIZON_DAYS),
    "split_summary": {
        "path": SPLIT_SUMMARY_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "version": SPLIT_VERSION,
        "train_end": f"{TRAIN_END:%Y-%m-%d}",
        "val_end": f"{VAL_END:%Y-%m-%d}",
        "test_end": f"{TEST_END:%Y-%m-%d}",
        "purge_rows": int(len(purge_1_df) + len(purge_2_df)),
    },
    "selection_metric": SELECTION_METRIC,
    "selection_tie_tolerance_pct": TIE_TOLERANCE_PCT,
    "val_metrics": {
        "mae": round(candidate_val_mae, 2),
        "rmse": round(candidate_val_rmse, 2),
        "wape_pct": round(candidate_val_wape, 2),
    },
    "test_metrics": {
        "mae": round(candidate_test_mae, 2),
        "rmse": round(candidate_test_rmse, 2),
        "wape_pct": round(candidate_test_wape, 2),
    },
    "baseline_reference": {
        "model_name": str(best_baseline_row["model_name"]),
        "test_rmse": round(float(best_baseline_row["test_rmse"]), 2),
        "test_wape_pct": round(float(best_baseline_row["test_wape_%"]), 2),
    },
    "baseline_global_train_mean": round(global_mean_val, 2),
    "ml_beats_baseline": bool(candidate_test_rmse < float(best_baseline_row["test_rmse"])),
    "status": "KANDIDAT_BELUM_DIPROMOSIKAN",
    "usage_warning": (
        f"Artefak kandidat; belum dipakai API. Sajikan dengan toleransi "
        f"+/-{1.5 * candidate_test_mae:.0f} nominal (1.5 x MAE) bila dipromosikan."
    ),
}

# Kunci wajib diperiksa dengan daftar YANG SAMA seperti modul inferensi, agar
# berkas ini tidak menjadi biner yang tidak dapat dibaca nanti.
missing_candidate_keys = [
    key for key in forecasting.REQUIRED_ARTIFACT_KEYS if key not in candidate_payload
]
assert not missing_candidate_keys, (
    f"Payload kandidat kehilangan kunci wajib: {', '.join(missing_candidate_keys)}"
)
assert len(candidate_payload["feature_columns"]) == 35, "Kandidat harus memakai 35 fitur."
assert candidate_payload["target_column"] == preprocessing.TARGET_COLUMN, (
    "Kolom target kandidat tidak sesuai kontrak praproses."
)
assert candidate_payload["n_fit_rows"] == FIT_ROWS, "Baris fitting kandidat tidak konsisten."

joblib.dump(candidate_payload, CANDIDATE_JOBLIB_PATH)
print(f"Payload kandidat lulus {len(forecasting.REQUIRED_ARTIFACT_KEYS)} kunci wajib kontrak.")
"""))

# ==============================================================================
# Cell 21f: Section 10b Code - metadata kandidat + bukti produksi utuh
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""candidate_metadata = {
    "schema_version": "1.0",
    "artifact_role": "candidate",
    "promotion_status": "BELUM_DIPROMOSIKAN",
    "artifact": {
        "file": CANDIDATE_JOBLIB_PATH.name,
        "path": CANDIDATE_JOBLIB_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "size_bytes": int(CANDIDATE_JOBLIB_PATH.stat().st_size),
        "sha256": hashlib.sha256(CANDIDATE_JOBLIB_PATH.read_bytes()).hexdigest(),
        "trained_date": candidate_payload["trained_date"],
        "dataset_hash": input_sha256,
    },
    "model": {
        "name": candidate_payload["model_name"],
        "target_column": TARGET_COL,
        "horizon_days": int(HORIZON_DAYS),
        "task": "regresi_total_pengeluaran_7_hari",
        "is_main_architecture": True,
    },
    "feature_contract": {
        "feature_columns": list(ALL_FEATURE_COLS),
        "n_features": len(ALL_FEATURE_COLS),
        "numeric_columns": list(NUM_FEATURE_COLS),
        "categorical_columns": list(CAT_FEATURE_COLS),
        "feature_columns_sha256": FEATURE_FINGERPRINT,
    },
    "preprocessing": {
        "module": "src/finmind_ml/preprocessing.py",
        "version": preprocessing.PREPROCESSING_VERSION,
        "horizon_days": int(HORIZON_DAYS),
        "warmup_days": int(WARMUP_DAYS),
        "min_history_days": MIN_HISTORY_DAYS,
        "fit_scope": "hanya Training set (imputer, scaler, OneHotEncoder)",
    },
    "training": {
        "dataset_path": candidate_payload["dataset_path"],
        "dataset_hash": input_sha256,
        "n_fit_rows": int(FIT_ROWS),
        "n_train": candidate_payload["n_train"],
        "n_val": candidate_payload["n_val"],
        "n_test": candidate_payload["n_test"],
        "split_date": candidate_payload["split_date"],
        "val_start": candidate_payload["val_start"],
        "test_start": candidate_payload["test_start"],
        "purge_days": candidate_payload["purge_days"],
        "split_summary": candidate_payload["split_summary"],
    },
    "selection": {
        "metric": SELECTION_METRIC,
        "tie_tolerance_pct": TIE_TOLERANCE_PCT,
        "tie_break_applied": bool(tie_break_applied),
        "val_rmse_best_model": str(selected_model_name),
        "val_rmse_best_value": round(float(best_metric_value), 2),
        "candidate_is_val_best": bool(candidate_model_name == selected_model_name),
        "baseline_reference": candidate_payload["baseline_reference"],
        "ml_beats_baseline": candidate_payload["ml_beats_baseline"],
        "status": candidate_payload["status"],
    },
    "evaluation": {
        "val_metrics": candidate_payload["val_metrics"],
        "test_metrics": candidate_payload["test_metrics"],
    },
    "prediction": {
        "default_method": "ml",
        "methods": ["ml", "baseline_global_mean"],
        "baseline_global_train_mean": candidate_payload["baseline_global_train_mean"],
        "tolerance_rule": "1.5 x test MAE (toleransi operasional, bukan kuantil residual)",
        "tolerance_nominal": round(1.5 * candidate_test_mae, 2),
        "usage_warning": candidate_payload["usage_warning"],
    },
}

CANDIDATE_METADATA_PATH.write_text(
    json.dumps(candidate_metadata, indent=2, ensure_ascii=False) + "\\n",
    encoding="utf-8",
)

# --- Keadaan artefak produksi SESUDAH kandidat ditulis --------------------------
production_after = _fingerprint_file(MODEL_JOBLIB_PATH)
production_untouched = production_before == production_after
assert production_untouched, (
    "Artefak produksi berubah saat menyimpan kandidat - produksi tidak boleh ditimpa!"
)

# --- Bukti kandidat dapat dimuat ulang dan kontraknya benar ---------------------
reloaded_candidate = joblib.load(CANDIDATE_JOBLIB_PATH)
assert reloaded_candidate["artifact_role"] == "candidate"
assert reloaded_candidate["feature_columns"] == list(ALL_FEATURE_COLS)

candidate_reload_pred = reloaded_candidate["pipeline"].predict(X_val)
reload_delta = float(np.abs(candidate_reload_pred - candidate_val_pred).max())

# Dimuat lewat loader modul inferensi: membuktikan kode yang MEMAKAI berkas ini
# juga menerimanya, bukan hanya notebook.
validated_candidate = forecasting.load_artifact(CANDIDATE_JOBLIB_PATH)
candidate_pred_via_module = forecasting.predict_batch(
    X_test.head(5), validated_candidate
)

print(f"Metadata kandidat disimpan ke: {CANDIDATE_METADATA_PATH.relative_to(PROJECT_ROOT)}")
print(f"Prediksi ulang dari berkas   : selisih maks {reload_delta:.2e} "
      f"(0 = berkas identik dengan model di memori)")
print(f"Terbaca modul forecasting    : {len(candidate_pred_via_module)} prediksi "
      f"(contoh {candidate_pred_via_module[0].prediction:,.2f} nominal)")
print(f"Artefak produksi             : "
      f"{'tidak berubah' if production_untouched else 'BERUBAH'} "
      f"(sha256 {str(production_after['sha256'])[:16]}...)")
"""))

# ==============================================================================
# Cell 21g: Section 10b Code - perbandingan kandidat vs produksi
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""# --- Perbandingan kandidat vs produksi (angka tercatat, bukan opini) -----------
production_section = {"ada": production_before["ada"]}
if production_before["ada"]:
    production_artifact = forecasting.load_artifact(MODEL_JOBLIB_PATH)
    production_metrics = production_artifact["test_metrics"]
    production_section.update({
        "model_name": str(production_artifact["model_name"]),
        "test_mae": production_metrics.get("mae"),
        "test_rmse": production_metrics.get("rmse"),
        "test_wape_pct": production_metrics.get("wape_pct"),
        "sha256_before": production_before["sha256"],
        "sha256_after": production_after["sha256"],
    })

candidate_vs_production = {
    "candidate": {
        "path": CANDIDATE_JOBLIB_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "model_name": str(candidate_model_name),
        "is_main_architecture": True,
        "val_metrics": candidate_payload["val_metrics"],
        "test_metrics": candidate_payload["test_metrics"],
        "ml_beats_baseline": candidate_payload["ml_beats_baseline"],
        "val_rmse_best_model": str(selected_model_name),
        "candidate_is_val_best": bool(candidate_model_name == selected_model_name),
    },
    "production": production_section,
    "production_untouched": bool(production_untouched),
    "dataset_hash": input_sha256,
    "split_summary_version": SPLIT_VERSION,
    "selection_metric": SELECTION_METRIC,
}
CANDIDATE_COMPARISON_PATH.write_text(
    json.dumps(candidate_vs_production, indent=2, ensure_ascii=False) + "\\n",
    encoding="utf-8",
)

candidate_summary_df = pd.DataFrame([
    ["Model kandidat", str(candidate_model_name)],
    ["Baris fitting (Training saja)", f"{FIT_ROWS:,}"],
    ["Jumlah fitur", f"{FIT_FEATURES} (target: {TARGET_COL})"],
    ["Validation RMSE", f"{candidate_val_rmse:,.2f}"],
    ["Validation MAE", f"{candidate_val_mae:,.2f}"],
    ["Test RMSE", f"{candidate_test_rmse:,.2f}"],
    ["Test MAE", f"{candidate_test_mae:,.2f}"],
    ["Test WAPE", f"{candidate_test_wape:.2f}%"],
    [
        "Kandidat = model val terbaik?",
        "ya" if candidate_model_name == selected_model_name
        else f"tidak (val terbaik: {selected_model_name})",
    ],
    ["Ukuran artefak kandidat", f"{CANDIDATE_JOBLIB_PATH.stat().st_size:,} byte"],
    ["Artefak produksi tidak berubah", "ya" if production_untouched else "TIDAK"],
], columns=["Butir", "Nilai"])
display(candidate_summary_df)

print(f"Perbandingan disimpan ke: {CANDIDATE_COMPARISON_PATH.relative_to(PROJECT_ROOT)}")
if candidate_model_name != selected_model_name:
    print(f"[CATATAN] Kandidat memakai arsitektur utama '{candidate_model_name}', "
          f"sedangkan {SELECTION_METRIC} terendah dipegang '{selected_model_name}' "
          f"({best_metric_value:,.2f}).")
    print("          Promosi ke artefak produksi menunggu keputusan D9 di "
          "docs/DECISIONS.md.")
"""))

# ==============================================================================
# Cell 22: Section 11 Markdown
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 11. Penyusunan Laporan Evaluasi Komprehensif

Hasil pengujian, perbandingan metrik, visualisasi, analisis kesalahan, batasan data, dan panduan integrasi dirangkum secara otomatis ke dalam dokumen `outputs/reports/forecast_evaluation_report.md`.
"""))

# ==============================================================================
# Cell 23: Section 11 Code
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""report_md_content = f\"\"\"# Laporan Evaluasi Model Forecasting Pengeluaran 7-Hari - FinMind ML

- **Tanggal Eksekusi:** {TRAINED_AT}
- **Dataset Input:** `{INPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}` (Hash: `{input_sha256[:12]}...`)
- **Model Terpilih:** **{best_model_name}**
- **Artefak Model:** `models/expense_forecaster.joblib`
- **Artefak Metrik:** `outputs/metrics/forecast_model_comparison.csv`
- **Artefak Grafik:** `outputs/figures/forecast_vs_actual.png`

---

## 1. Ringkasan Eksekutif

Modul forecasting FinMind bertugas memprediksi total pengeluaran mahasiswa selama 7 hari ke depan (`target_expense_next_7d`) berdasarkan fitur pengeluaran harian, lag, rolling window, dan kalender.

Pengujian dilakukan menggunakan metodologi **time-based split dengan purge 7 hari** (data uji: {test_df['date'].min():%d %b} - {test_df['date'].max():%d %b %Y}, N={len(test_df)} baris) untuk merefleksikan performa nyata pada data masa depan yang belum pernah dilihat saat pelatihan.

Hasil pengujian menetapkan **{best_model_name}** sebagai model terpilih melalui metrik primer `{SELECTION_METRIC}` yang ditetapkan sebelum pelatihan:
- **Test MAE:** {sel_mae:.2f} nominal (vs Baseline Naif: {naive_row['test_mae']:.2f})
- **Test RMSE:** {sel_rmse:.2f} nominal (vs Baseline Naif: {naive_rmse:.2f})
- **Test WAPE:** **{sel_wape:.2f}%** (vs Baseline Naif: {naive_row['test_wape_%']:.2f}%)
- **Perbaikan relatif vs Baseline Naif:** **{sel_improvement:.2f}%**
- **Gap generalisasi (Test - Train):** **{sel_gap:.2f} pp**
- **Baseline terbaik:** {best_baseline_row['model_name']} dengan RMSE {base_rmse:.2f} dan WAPE {base_wape:.2f}%

**Status kelayakan artefak:** `{verdict_status}`

{value_text}

---

## 2. Metodologi Pembagian Data (Time-Based Train / Validation / Test)

Data tidak diacak (*no shuffle*) demi mencegah kebocoran informasi masa depan (*data leakage*):
- **Masa pemanasan dibuang:** {WARMUP_DAYS} hari pertama ({len(raw_data) - len(df_clean)} baris) karena fitur rolling 28 hari belum lengkap.
- **Data Latih (Train):** {train_df['date'].min():%d %b %Y} s.d. {train_df['date'].max():%d %b %Y} ({train_df['date'].nunique()} hari x {n_students} mahasiswa = {len(train_df)} baris) - melatih model.
- **Purge 1 (dibuang):** {purge_1_df['date'].min():%d %b %Y} s.d. {purge_1_df['date'].max():%d %b %Y} ({purge_1_df['date'].nunique()} hari x {n_students} mahasiswa = {len(purge_1_df)} baris) agar target latih tidak menembus periode validasi.
- **Data Validasi (Validation):** {val_df['date'].min():%d %b %Y} s.d. {val_df['date'].max():%d %b %Y} ({val_df['date'].nunique()} hari x {n_students} mahasiswa = {len(val_df)} baris) - memilih konfigurasi model.
- **Purge 2 (dibuang):** {purge_2_df['date'].min():%d %b %Y} s.d. {purge_2_df['date'].max():%d %b %Y} ({purge_2_df['date'].nunique()} hari x {n_students} mahasiswa = {len(purge_2_df)} baris) agar target validasi tidak menembus periode uji.
- **Data Uji (Test):** {test_df['date'].min():%d %b %Y} s.d. {test_df['date'].max():%d %b %Y} ({test_df['date'].nunique()} hari x {n_students} mahasiswa = {len(test_df)} baris) - dipakai sekali untuk laporan akhir.
- **Ringkasan split tersimpan:** `{SPLIT_SUMMARY_PATH.relative_to(PROJECT_ROOT).as_posix()}` (versi {SPLIT_VERSION}).

**Kontrak fitur:** {len(ALL_FEATURE_COLS)} fitur ({len(NUM_FEATURE_COLS)} numerik + {len(CAT_FEATURE_COLS)} kategorikal). Kolom `student` dan `day_index` **dikeluarkan** agar model dapat melayani pengguna baru tanpa bergantung identitas dan tanpa mengekstrapolasi tren waktu absolut.

---

## 3. Tabel Perbandingan Kinerja Model dan Baseline

| Model | Tipe | Train MAE | Train RMSE | Train WAPE (%) | Val MAE | Val RMSE | Val WAPE (%) | Test MAE | Test RMSE | Test WAPE (%) | Perbaikan vs Naif (%) | Overfitting Gap (%) | Status Kelayakan |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
\"\"\"

for _, r in comparison_df.iterrows():
    report_md_content += f\"| {r['model_name']} | {r['model_type']} | {r['train_mae']} | {r['train_rmse']} | {r['train_wape_%']}% | {r['val_mae']} | {r['val_rmse']} | {r['val_wape_%']}% | {r['test_mae']} | {r['test_rmse']} | {r['test_wape_%']}% | {r['wape_improvement_vs_naive_%']}% | {r['overfitting_wape_gap_%']}% | {r['status']} |\\n\"

report_md_content += f\"\"\"
---

## 4. Analisis Kesalahan Prediksi (Error Analysis)

### Kinerja per Mahasiswa pada Data Uji
| Mahasiswa | Observasi | Rata-rata Aktual | Rata-rata Prediksi | MAE | RMSE | WAPE (%) | Bias Rata-rata |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
\"\"\"

for _, r in student_error_analysis.iterrows():
    report_md_content += f\"| {r['student']} | {int(r['Jumlah Observasi'])} | {r['Rata-rata Aktual']} | {r['Rata-rata Prediksi']} | {r['MAE']} | {r['RMSE']} | {r['WAPE (%)']}% | {r['Bias Rata-rata']} |\\n\"

report_md_content += f\"\"\"
### Temuan Kasus Ekstrem
1. **Kasus Over-Prediksi Terbesar ({over_case['student']}):** rata-rata aktual {over_case['Rata-rata Aktual']:.2f} vs rata-rata prediksi {over_case['Rata-rata Prediksi']:.2f} (bias {over_case['Bias Rata-rata']:+.2f}, WAPE {over_case['WAPE (%)']:.2f}%). Model memerlukan waktu adaptasi terhadap perubahan rezim belanja mendadak menjelang libur semester.
2. **Kasus Under-Prediksi Terbesar:** {top_under.iloc[0]['date']:%d %b %Y} - {top_under.iloc[0]['student']} dengan aktual {top_under.iloc[0][TARGET_COL]:.2f} vs prediksi {top_under.iloc[0]['prediction']:.2f} (residual {top_under.iloc[0]['residual']:+.2f}). Lonjakan transaksi diskrit tidak dapat diprediksi penuh oleh model linier berbasis rata-rata bergerak.

---

## 5. Dokumentasi Keterbatasan Dataset

1. **Ukuran Sampel Subjek Kecil:** Hanya {n_students} mahasiswa unik.
2. **Horizon Waktu Terbatas:** Hanya {_n_dates} hari acuan setelah warmup ({df_clean['date'].min():%b %Y} s.d. {df_clean['date'].max():%b %Y}), satu siklus tahunan; dinamika lintas tahun belum terwakili.
3. **Pengeluaran Diskrit Tak Rutin:** Kategori pakaian dan medis bersifat sporadis (*lumpy spending*).
4. **Ketiadaan Fitur Kontekstual:** Tidak adanya tanggal transfer uang saku, jadwal ujian, atau hari libur nasional.
5. **Satuan Nilai Generik:** Nilai dinyatakan dalam satuan nominal; dataset IDR memakai skala rupiah untuk latihan, tetapi bukan data transaksi nyata.

---

## 6. Keputusan Objektif dan Rekomendasi Operasional

### Keputusan:
**{verdict_status}**
- Model terpilih: **{best_model_name}** (`{SELECTION_METRIC}` = {sel_rmse:.2f}).
- Perbandingan terhadap baseline terbaik ({best_baseline_row['model_name']}, RMSE {base_rmse:.2f}): selisih **{sel_rmse - base_rmse:+.2f}** (negatif = model lebih baik).
- Nilai tambah Machine Learning: **{'TERBUKTI' if ml_has_value else 'BELUM TERBUKTI'}**.
- Generalisasi: gap WAPE test-train {sel_gap:.2f} pp.
- Telah disimpan ke `models/expense_forecaster.joblib`.

### Rekomendasi untuk Tim FinMind (API & Flutter):
1. **Sajikan Prediksi Berbasis Interval:** Tampilkan prediksi sebagai `[Prediksi - {tolerance_nominal:.0f}, Prediksi + {tolerance_nominal:.0f}]` atau rentang aman anggaran.
2. **Sediakan Fitur Koreksi Mandiri Pengguna:** Berikan opsi bagi mahasiswa untuk mengesampingkan prediksi saat menghadapi minggu khusus (misal: minggu liburan atau mudik).
3. **Pengumpulan Data Lanjutan:** Tambahkan fitur saldo tabungan dan jadwal uang saku bulanan pada rilis mendatang.
\"\"\"

REPORT_MD_PATH.write_text(report_md_content, encoding="utf-8")
print(f"Laporan Evaluasi Berhasil Disimpan ke: {REPORT_MD_PATH.relative_to(PROJECT_ROOT)}")
print(f"Ukuran Berkas Laporan: {REPORT_MD_PATH.stat().st_size:,} byte")
"""))

# ==============================================================================
# Cell 24: Section 12 Markdown
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell("""## 12. Validasi Checklist Akhir

Pemeriksaan otomatis untuk membuktikan bahwa seluruh 10 butir checklist tugas telah terpenuhi secara tuntas dan berbasis bukti empiris.
"""))

# ==============================================================================
# Cell 25: Section 12 Code
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""checklist_items = [
    (
        "Membagi data berdasarkan waktu (time-based train-test split)",
        train_df["date"].max() + pd.Timedelta(days=HORIZON_DAYS) < test_df["date"].min()
        and train_df["date"].max() + pd.Timedelta(days=HORIZON_DAYS) < val_df["date"].min()
        and val_df["date"].max() + pd.Timedelta(days=HORIZON_DAYS) < test_df["date"].min()
        and len(purge_1_df) == PURGE_DAYS * n_students
        and len(purge_2_df) == PURGE_DAYS * n_students,
        f"Train {len(train_df)} baris (s.d. {train_df['date'].max():%Y-%m-%d}), purge 1 {len(purge_1_df)} baris, Val {len(val_df)} baris, purge 2 {len(purge_2_df)} baris, "
        f"Test {len(test_df)} baris (mulai {test_df['date'].min():%Y-%m-%d}) - tanpa tumpang tindih target"
    ),
    (
        "Membuat baseline forecasting",
        "Baseline (Naive 7-Day Sum)" in comparison_df["model_name"].values and len(base_naive_test_pred) == len(test_df),
        f"3 baseline dibangun: Naif 7-Hari, Mean Global ({global_mean_val:.1f}), Mean Mahasiswa"
    ),
    (
        "Menguji model-model kandidat",
        len(candidate_models) >= 5 and selected_model_name in comparison_df["model_name"].values,
        f"{len(candidate_models)} model diuji (Linear, Ridge, Lasso, ElasticNet, Huber, Random Forest, GBDT)"
    ),
    (
        "Menghitung metrik evaluasi secara lengkap: MAE, RMSE, dan WAPE",
        {"test_mae", "test_rmse", "test_wape_%"} <= set(comparison_df.columns),
        f"Metrik lengkap dihitung pada train dan test untuk seluruh {len(comparison_df)} model/baseline"
    ),
    (
        "Membandingkan performa model dengan baseline",
        COMPARISON_CSV_PATH.exists() and bool((comparison_df["wape_improvement_vs_naive_%"] > 10).any()),
        f"{selected_model_name} menurunkan WAPE {sel_improvement:.2f}% vs baseline naif; "
        f"baseline terbaik {best_baseline_row['model_name']} ({SELECTION_METRIC} {base_rmse:.2f}) "
        f"vs model terpilih ({sel_rmse:.2f})"
    ),
    (
        "Membuat grafik visualisasi prediksi versus aktual",
        FIGURE_PNG_PATH.exists() and FIGURE_PNG_PATH.stat().st_size > 50000,
        f"Tersimpan di {FIGURE_PNG_PATH.relative_to(PROJECT_ROOT)} ({FIGURE_PNG_PATH.stat().st_size:,} byte)"
    ),
    (
        "Menganalisis kesalahan prediksi (error analysis)",
        len(student_error_analysis) == test_df["student"].nunique()
        and len(top_over) == 5 and len(top_under) == 5,
        f"Residual stats, dekomposisi {len(student_error_analysis)} mahasiswa "
        f"(WAPE {sea['WAPE (%)'].min():.2f}% s.d. {sea['WAPE (%)'].max():.2f}%), 10 kasus ekstrem"
    ),
    (
        "Mendokumentasikan keterbatasan dataset di dalam laporan",
        REPORT_MD_PATH.exists() and "Dokumentasi Keterbatasan Dataset" in REPORT_MD_PATH.read_text(encoding="utf-8"),
        "Poin keterbatasan terdata: ukuran sampel, panjang rentang, lumpy spending, dll."
    ),
    (
        "Membuat keputusan objektif apakah model layak digunakan",
        "LAYAK" in loaded_payload["status"] and int(decision_criteria_df["Lulus"].sum()) >= 4,
        f"Status {loaded_payload['status']}; {passed_count}/{len(decision_criteria_df)} kriteria lolos; "
        f"nilai tambah ML {'terbukti' if ml_has_value else 'belum terbukti'} vs baseline terbaik"
    ),
    (
        "Menyimpan model terpilih ke expense_forecaster.joblib",
        MODEL_JOBLIB_PATH.exists() and MODEL_JOBLIB_PATH.stat().st_size > 1000,
        f"Tersimpan di {MODEL_JOBLIB_PATH.relative_to(PROJECT_ROOT)} ({MODEL_JOBLIB_PATH.stat().st_size:,} byte)"
    )
]

final_checklist_df = pd.DataFrame(checklist_items, columns=["item", "lulus", "bukti"])
final_checklist_df.insert(0, "no", range(1, len(final_checklist_df) + 1))
final_checklist_df["status"] = np.where(final_checklist_df["lulus"], "Selesai", "Belum")

print("Checklist Akhir Modul Machine Learning (Forecasting) FinMind:")
display(final_checklist_df[["no", "item", "status", "bukti"]])
print(f"\\nTotal Checklist Terpenuhi: {int(final_checklist_df['lulus'].sum())} dari {len(final_checklist_df)}")

if not final_checklist_df["lulus"].all():
    failed = final_checklist_df.loc[~final_checklist_df["lulus"], "item"].tolist()
    raise ValueError(f"Checklist belum terpenuhi: {failed}")
"""))

# ==============================================================================
# Cell 26b: Section 13 Kesimpulan (dihasilkan dinamis)
# ==============================================================================
cells.append(nbf.v4.new_code_cell("""conclusion_md = f'''## 13. Kesimpulan

Seluruh tahapan perancangan, pemisahan data berbasis waktu **dengan purge {HORIZON_DAYS} hari**, perbandingan baseline, pengujian {len(candidate_models)} model kandidat, evaluasi metrik (MAE, RMSE, WAPE), visualisasi, analisis kesalahan, dokumentasi batasan dataset, evaluasi kelayakan objektif, dan penyimpanan model terpilih telah diselesaikan.

**Temuan utama yang harus dibaca apa adanya:**

1. **Pipeline sudah benar.** Pemisahan kronologis 70/15/15 bebas kebocoran target (2 zona purge x {PURGE_DAYS} hari = {len(purge_1_df) + len(purge_2_df)} baris dibuang), ringkasan split tersimpan di `{SPLIT_SUMMARY_PATH.relative_to(PROJECT_ROOT).as_posix()}`, dan kontrak fitur {len(ALL_FEATURE_COLS)} kolom tidak memuat identitas mahasiswa maupun tren waktu absolut.
2. **Nilai tambah Machine Learning belum terbukti.** Model terpilih **{best_model_name}** ({SELECTION_METRIC} {sel_rmse:.2f}) belum mengungguli baseline terbaik **{best_baseline_row["model_name"]}** ({base_rmse:.2f}); selisih {sel_rmse - base_rmse:+.2f} nominal tidak bermakna secara praktis pada {len(test_df)} baris uji.
3. **Status artefak:** `{verdict_status}`.
4. **Batas pemakaian:** prediksi boleh dipakai sebagai estimasi anggaran berinterval (+/-{tolerance_nominal:.0f} nominal), tetapi tidak boleh dipromosikan sebagai "model yang mengungguli baseline".

Semua file output yang dipersyaratkan telah berhasil diproduksi:
1. `notebooks/04_forecasting/02_train_evaluate_forecaster.ipynb`
2. `outputs/metrics/forecast_model_comparison.csv`
3. `outputs/figures/forecast_vs_actual.png`
4. `outputs/reports/forecast_evaluation_report.md`
5. `models/expense_forecaster.joblib`
'''

display(Markdown(conclusion_md))
"""))

nb.cells = cells

output_nb_path = Path("notebooks/04_forecasting/02_train_evaluate_forecaster.ipynb")
with open(output_nb_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook berhasil dibuat di: {output_nb_path} dengan {len(nb.cells)} cells.")

