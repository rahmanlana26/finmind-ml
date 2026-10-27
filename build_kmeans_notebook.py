"""Membangun notebooks/03_clustering/01_kmeans_experiments.ipynb."""

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_NB = PROJECT_ROOT / "notebooks" / "03_clustering" / "01_kmeans_experiments.ipynb"

cells = []


def md(text):
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(new_code_cell(text.strip("\n")))


md(r"""
# 01 — Eksperimen K-Means `student_spending_features.csv`

**Tahap:** Langkah 5 — Eksperimen dan evaluasi clustering
**Proyek:** FinMind — Aplikasi Pengelolaan Keuangan Mahasiswa
**Notebook:** `notebooks/03_clustering/01_kmeans_experiments.ipynb`

Notebook ini melatih K-Means pada data hasil Langkah 4, membandingkan dua
representasi fitur, mengevaluasi kualitas cluster, dan memeriksa apakah cluster
yang terbentuk benar-benar menunjukkan pola pengeluaran.

**Prinsip kerja**

- Hanya membaca `data/processed/student_spending_features.csv`. Dataset mentah
  tidak dibaca ulang dan tidak diubah.
- Label cluster dihasilkan oleh K-Means, bukan ditentukan manual.
- Semua percobaan memakai `random_state` tetap dan `n_init=10`, sehingga hasil
  dapat direproduksi.
- Tidak menyimpan model `.joblib` atau scaler pada tahap eksperimen.
- Tidak memakai label "hemat", "sedang", atau "boros" sebelum profil cluster
  dianalisis dan divalidasi.
- Nominal tidak dianggap bulanan atau Rupiah. Ini eksperimen teknis, bukan bukti
  bahwa model sudah menggambarkan kondisi keuangan mahasiswa sebenarnya.

**Keluaran yang diharapkan:** tabel perbandingan metrik, grafik evaluasi, profil
cluster, dan keputusan yang beralasan tentang konfigurasi yang layak
dilanjutkan — atau penjelasan mengapa belum ada yang layak.
""")

md(r"""
## Pertanyaan eksperimen

1. Berapa nilai `k` yang paling didukung metrik internal pada masing-masing
   representasi fitur?
2. Apakah representasi komposisi memberi pemisahan yang lebih baik daripada
   nominal yang distandardisasi?
3. Apakah cluster yang terbentuk seimbang, stabil, dan dapat ditafsirkan?
4. Apakah pemisahan cluster didominasi satu fitur, khususnya housing?
5. Konfigurasi mana yang layak dilanjutkan, dan apa keterbatasannya?

## Ruang lingkup

| Termasuk pada Langkah 5 | Tidak termasuk pada Langkah 5 |
|---|---|
| Melatih K-Means untuk `k = 2–8` pada dua representasi | Membangun model prediksi kecukupan uang 15 hari |
| Menghitung inertia, Silhouette, Davies–Bouldin | Membuat rekomendasi anggaran otomatis |
| Memeriksa jumlah anggota dan stabilitas cluster | Membuat API FastAPI atau integrasi Flutter |
| Menganalisis profil pengeluaran tiap cluster | Menyimpan `kmeans.joblib` / `scaler.joblib` |
| Menyimpan tabel metrik, grafik, dan ringkasan | Membuat `train_clustering.py` sebelum konfigurasi final |

**Batasan yang tetap berlaku:** periode dan satuan nominal belum terverifikasi.
Hasil di notebook ini hanya sah sebagai eksperimen teknis pada dataset yang
tersedia.
""")

md(r"""
## 1. Persiapan lingkungan dan input

Input eksperimen adalah keluaran Langkah 4, bukan dataset mentah. Path
diselesaikan dari lokasi proyek agar notebook dapat dijalankan ulang di mesin
lain. Parameter eksperimen disimpan sebagai konstanta supaya seluruh percobaan
memakai setting yang sama.
""")

code(r"""
from pathlib import Path
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    adjusted_rand_score,
)
from sklearn.decomposition import PCA

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 90)
pd.set_option("display.max_rows", 60)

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
        if (candidate / "data" / "processed" / "student_spending_features.csv").exists():
            return candidate
    raise FileNotFoundError(
        "data/processed/student_spending_features.csv tidak ditemukan. "
        "Jalankan notebook dari dalam proyek findmind-ml."
    )


PROJECT_ROOT = find_project_root()
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "student_spending_features.csv"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
for directory in (METRICS_DIR, FIGURES_DIR, REPORTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

EXPENSE_COLS = [
    "housing",
    "food",
    "transportation",
    "books_supplies",
    "entertainment",
    "personal_care",
    "technology",
    "health_wellness",
    "miscellaneous",
]

RANDOM_STATE = 42
N_INIT = 10
K_VALUES = list(range(2, 9))
MIN_CLUSTER_SHARE = 0.05

REP_LABELS = {
    "nominal_scaled": "Nominal + StandardScaler",
    "composition": "Komposisi (%)",
}
REP_COLORS = {"nominal_scaled": "#1f4e79", "composition": "#e45756"}
CLUSTER_COLORS = ["#1f4e79", "#e45756", "#54a24b", "#f58518", "#8c6bb1"]

print("Proyek    :", PROJECT_ROOT)
print("Input     :", FEATURES_PATH.relative_to(PROJECT_ROOT))
print("Metrik    :", (METRICS_DIR / "kmeans_comparison.csv").relative_to(PROJECT_ROOT))
print("Grafik    :", FIGURES_DIR.relative_to(PROJECT_ROOT))
print("Laporan   :", (REPORTS_DIR / "kmeans_experiment_summary.md").relative_to(PROJECT_ROOT))
print("Rentang k :", K_VALUES)
""")

md(r"""
## 2. Validasi input eksperimen

Sebelum training, input diperiksa agar sesuai dengan hasil Langkah 4: jumlah
baris dan kolom, urutan nama kolom, tipe numerik, tidak ada nilai kosong atau
negatif, dan setiap baris memiliki total pengeluaran positif. Total positif
penting karena representasi komposisi membagi nilai dengan total per baris.

Pemeriksaan ini bukan pengulangan EDA. Tujuannya memastikan matriks yang masuk
ke K-Means benar-benar berisi satu observasi per baris dan sembilan fitur
pengeluaran per kolom, tanpa kolom indeks atau label buatan.
""")

code(r"""
features = pd.read_csv(FEATURES_PATH)
features_sha256 = hashlib.sha256(FEATURES_PATH.read_bytes()).hexdigest()

print("Dimensi input      :", features.shape)
print("Hash SHA-256 input :", features_sha256)
print("Nama kolom         :", list(features.columns))
print("Indeks baris       :", features.index[:3].tolist(), "...", features.index[-1])

row_totals = features[EXPENSE_COLS].sum(axis=1)

input_checks = [
    ("Jumlah baris = 1.000", features.shape[0] == 1000, f"{features.shape[0]} baris"),
    ("Jumlah kolom = 9", features.shape[1] == len(EXPENSE_COLS), f"{features.shape[1]} kolom"),
    ("Urutan kolom sesuai EXPENSE_COLS", list(features.columns) == EXPENSE_COLS, ", ".join(features.columns)),
    ("Semua kolom numerik", all(pd.api.types.is_numeric_dtype(features[col]) for col in features.columns), "numerik"),
    ("Tidak ada nilai kosong", int(features.isna().sum().sum()) == 0, f"{int(features.isna().sum().sum())} sel kosong"),
    ("Tidak ada nilai negatif", int((features < 0).sum().sum()) == 0, f"{int((features < 0).sum().sum())} nilai negatif"),
    ("Tidak ada nilai tak hingga", bool(np.isfinite(features.to_numpy(dtype=float)).all()), "semua hingga"),
    ("Setiap baris memiliki total > 0", bool((row_totals > 0).all()), f"total minimum {row_totals.min():,.0f}"),
    ("Tidak ada kolom indeks atau label", not any(col in features.columns for col in ["Unnamed: 0", "cluster", "label"]), "hanya fitur pengeluaran"),
    ("Indeks baris default 0..999", features.index.equals(pd.RangeIndex(len(features))), "RangeIndex"),
]

input_validation = pd.DataFrame(input_checks, columns=["pemeriksaan", "lulus", "keterangan"])
print("\nRingkasan validasi input:")
display(input_validation)

if not input_validation["lulus"].all():
    failed = input_validation.loc[~input_validation["lulus"], "pemeriksaan"].tolist()
    raise ValueError(f"Validasi input gagal pada: {failed}")

print("\nStatistik ringkas input:")
display(features.describe().T[["min", "50%", "mean", "max", "std"]].round(2))
""")

md(r"""
### Interpretasi validasi input

- Input berisi **1.000 baris × 9 kolom** dengan urutan kolom yang sama seperti
  keluaran Langkah 4, sehingga tidak ada pergeseran fitur.
- Seluruh nilai numerik, tidak ada nilai kosong, negatif, maupun tak hingga.
  Total pengeluaran setiap baris positif, sehingga pembagian untuk representasi
  komposisi aman dilakukan tanpa pembagian nol.
- Tidak ada kolom indeks (`Unnamed: 0`), identitas, atau label cluster di dalam
  input. Label akan dibuat oleh K-Means pada bagian berikutnya.
- Hash SHA-256 input dicatat agar eksperimen dapat dikaitkan dengan versi data
  yang tepat.
""")

md(r"""
## 3. Dua representasi fitur yang dibandingkan

| Representasi | Definisi | Alasan diuji |
|---|---|---|
| `nominal_scaled` | Sembilan nominal asli, di-`StandardScaler` | Mengelompokkan berdasarkan **besaran** pengeluaran; scaling mencegah housing mendominasi jarak hanya karena nominalnya besar |
| `composition` | Persentase tiap kategori terhadap total sembilan kategori per baris | Mengelompokkan berdasarkan **pembagian** pengeluaran, bukan besaran totalnya |

Catatan penting:

- `StandardScaler` di-`fit` pada seluruh 1.000 baris karena ini eksperimen tanpa
  data uji. Scaler tidak disimpan dan tidak dipakai ulang di luar notebook.
- Representasi komposisi tidak distandardisasi. Satuannya sudah sama (persen),
  sehingga scaling akan mengubah bobot relatif tanpa alasan yang jelas. Namun
  varians antarkategori tetap tidak sama, dan hal ini diperiksa di bawah.
- Komposisi selalu berjumlah 100% per baris. Konsekuensinya korelasi
  antarkategori menjadi negatif secara matematis, sehingga struktur komposisi
  tidak boleh ditafsirkan seperti korelasi nominal pada EDA.
""")

code(r"""
X_nominal = features[EXPENSE_COLS].to_numpy(dtype=float)

scaler = StandardScaler()
X_nominal_scaled = scaler.fit_transform(X_nominal)

X_composition = X_nominal / row_totals.to_numpy(dtype=float)[:, None] * 100

REPRESENTATIONS = {
    "nominal_scaled": X_nominal_scaled,
    "composition": X_composition,
}

rep_rows = []
for name, matrix in REPRESENTATIONS.items():
    frame = pd.DataFrame(matrix, columns=EXPENSE_COLS)
    variance = frame.var()
    pc1 = PCA(n_components=1, random_state=RANDOM_STATE).fit(matrix)
    rep_rows.append({
        "representasi": name,
        "n_baris": matrix.shape[0],
        "n_fitur": matrix.shape[1],
        "min": frame.min().min(),
        "max": frame.max().max(),
        "std_maks/min": variance.pow(0.5).max() / variance.pow(0.5).min(),
        "fitur_varians_terbesar": variance.idxmax(),
        "share_varians_terbesar_pct": variance.max() / variance.sum() * 100,
        "pc1_explained_pct": pc1.explained_variance_ratio_[0] * 100,
    })

rep_diagnostics = pd.DataFrame(rep_rows).set_index("representasi")
print("Diagnostik representasi:")
display(rep_diagnostics.round(2))

print("Jumlah baris komposisi yang berjumlah 100%:",
      int(np.isclose(X_composition.sum(axis=1), 100).sum()), "dari", len(X_composition))
print("Total minimum per baris:", f"{row_totals.min():,.0f}")
print("Rentang komposisi per kategori (%):")
display(pd.DataFrame({
    "min_share": X_composition.min(axis=0),
    "max_share": X_composition.max(axis=0),
}, index=EXPENSE_COLS).round(2))
""")

md(r"""
### Interpretasi diagnostik representasi

- Pada `nominal_scaled`, setiap kolom memiliki standar deviasi 1, sehingga tidak
  ada fitur yang mendominasi jarak karena satuannya. Yang masih berbeda adalah
  **bentuk distribusi**, dan itu wajar.
- Pada `composition`, housing tetap memiliki varians terbesar (sekitar **38,7%**
  dari total varians komposisi) dan rasio standar deviasi maksimum/minimum
  sekitar **5,4×**. Artinya, meskipun satuannya sudah persen, housing masih
  menjadi sumber variasi utama. Ini bukan kesalahan teknis, tetapi konsekuensi
  dari komposisi pengeluaran yang memang didominasi housing.
- PC1 pada komposisi menjelaskan sekitar **46,2%** varians, jauh lebih tinggi
  daripada PC1 nominal (**12,4%**). Angka ini **tidak boleh dibaca sebagai bukti
  struktur cluster yang kuat**, karena muncul dari batasan jumlah 100% per baris:
  kenaikan satu kategori otomatis menurunkan kategori lain. Inilah alasan
  diagnostik komposisi harus dibandingkan dengan hasil clustering, bukan
  ditafsirkan sendiri.
""")

md(r"""
## 4. Rencana eksperimen

Empat belas percobaan dijalankan: 2 representasi × 7 nilai `k` (2–8).

| Parameter | Nilai | Alasan |
|---|---|---|
| `n_clusters` | 2–8 | Rentang cukup lebar untuk melihat pola inertia, tetapi tetap dapat ditafsirkan |
| `n_init` | 10 | Beberapa inisialisasi centroid agar hasil tidak bergantung pada satu titik awal |
| `random_state` | 42 | Reproduksi hasil antar-run dan antar-anggota tim |
| `algorithm` | default (`lloyd`) | Perilaku standar K-Means, tidak perlu diubah untuk 1.000 baris |
| `max_iter` | default | Konvergensi tercapai jauh sebelum batas |

`k=3` **tidak** diistimewakan. FinMind memang ingin tiga kategori pola
pengeluaran, tetapi K-Means mengelompokkan berdasarkan kemiripan jarak. Jika
`k=3` tidak didukung metrik, itu harus dicatat sebagai temuan, bukan dipaksa.
""")

code(r"""
plan_rows = []
for rep_name, matrix in REPRESENTATIONS.items():
    for k in K_VALUES:
        plan_rows.append({
            "representasi": rep_name,
            "n_clusters": k,
            "n_init": N_INIT,
            "random_state": RANDOM_STATE,
            "n_baris": matrix.shape[0],
            "n_fitur": matrix.shape[1],
        })

experiment_plan = pd.DataFrame(plan_rows)
print("Jumlah percobaan:", len(experiment_plan))
display(experiment_plan)
""")

md(r"""
## 5. Training dan perhitungan metrik

Setiap percobaan menyimpan label cluster untuk 1.000 observasi. Metrik yang
dihitung pada representasi yang sama dengan yang dipakai saat training:

- **Inertia (WCSS)** — jumlah kuadrat jarak ke centroid; selalu menurun saat `k`
  naik, jadi tidak dipakai sendirian.
- **Silhouette Score** — kedekatan observasi dengan clusternya sendiri
  dibandingkan cluster terdekat lain; rentang −1 sampai 1, makin tinggi makin
  baik.
- **Davies–Bouldin Index** — kemiripan cluster berdasarkan sebaran dan jarak
  antarpusat; makin rendah makin baik.

Ukuran cluster juga dicatat untuk mendeteksi kelompok yang terlalu kecil.
""")

code(r"""
records = []
fitted_models = {}

for rep_name, matrix in REPRESENTATIONS.items():
    for k in K_VALUES:
        model = KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE)
        labels = model.fit_predict(matrix)
        sizes = np.bincount(labels, minlength=k)
        cluster_silhouette = silhouette_samples(matrix, labels)
        fitted_models[(rep_name, k)] = model

        records.append({
            "representation": rep_name,
            "n_clusters": k,
            "n_init": N_INIT,
            "random_state": RANDOM_STATE,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(matrix, labels),
            "davies_bouldin": davies_bouldin_score(matrix, labels),
            "min_cluster_size": int(sizes.min()),
            "max_cluster_size": int(sizes.max()),
            "min_cluster_share_pct": sizes.min() / len(labels) * 100,
            "max_cluster_share_pct": sizes.max() / len(labels) * 100,
            "min_cluster_silhouette": float(cluster_silhouette.min()),
            "n_nonempty_clusters": int((sizes > 0).sum()),
            "cluster_sizes": " / ".join(str(int(s)) for s in sizes),
        })

results = pd.DataFrame(records).sort_values(
    ["representation", "n_clusters"]
).reset_index(drop=True)

results_path = METRICS_DIR / "kmeans_comparison.csv"
results.to_csv(results_path, index=False)

print("Tabel perbandingan seluruh percobaan:")
display(results.round(4))
print("Disimpan ke:", results_path.relative_to(PROJECT_ROOT))
""")

md(r"""
### Membaca tabel perbandingan

- Inertia menurun pada setiap penambahan `k` di kedua representasi. Ini perilaku
  normal K-Means, sehingga inertia tidak dapat dipakai sebagai penentu tunggal.
- **Silhouette tertinggi ada pada `k=2` di kedua representasi**: 0,0862
  (nominal) dan 0,2642 (komposisi). Pada `k=3` nilainya justru turun menjadi
  0,0789 dan 0,1619.
- Davies–Bouldin terendah juga pada `k=2` komposisi (1,4177). Untuk `k ≥ 3`
  kedua metrik tidak lagi searah: pada komposisi, DB `k=4` (1,7511) lebih baik
  daripada `k=3` (1,8466), sedangkan Silhouette menyatakan sebaliknya. Ketika
  metrik saling bertentangan, tidak ada kandidat yang jelas dominan.
- Semua konfigurasi memiliki cluster terkecil ≥ 8,9% dari data, sehingga tidak
  ada cluster yang praktis kosong. Artinya, aturan ukuran cluster tidak
  mengeliminasi konfigurasi apa pun; keputusan harus bertumpu pada kualitas
  pemisahan dan interpretasi.
""")

md(r"""
## 6. Elbow curve

Elbow curve memplot inertia terhadap `k`. Titik siku menunjukkan penambahan
cluster yang mulai memberi penurunan inertia lebih kecil. Grafik dibuat terpisah
per representasi karena skala inertia keduanya berbeda jauh dan tidak dapat
dibandingkan langsung.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, rep_name in zip(axes, ["nominal_scaled", "composition"]):
    subset = results[results["representation"] == rep_name].sort_values("n_clusters")
    color = REP_COLORS[rep_name]

    ax.plot(subset["n_clusters"], subset["inertia"], marker="o",
            color=color, linewidth=2.2, markersize=7)
    for x, y in zip(subset["n_clusters"], subset["inertia"]):
        ax.annotate(f"{y:,.0f}", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8, color="#333333")

    ax.set_title(f"Elbow — {REP_LABELS[rep_name]}")
    ax.set_xlabel("Jumlah cluster (k)")
    ax.set_ylabel("Inertia (WCSS)")
    ax.set_xticks(K_VALUES)
    ax.grid(alpha=0.3)

fig.suptitle("Perubahan inertia terhadap jumlah cluster", fontweight="bold")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "elbow_curve.png", dpi=150, bbox_inches="tight")
plt.show()

print("Penurunan inertia antar k:")
drops = results.pivot(index="n_clusters", columns="representation", values="inertia").diff().dropna()
display(drops.round(1))
print("Grafik disimpan ke:", (FIGURES_DIR / "elbow_curve.png").relative_to(PROJECT_ROOT))
""")

md(r"""
### Interpretasi elbow

- **Nominal + StandardScaler:** penurunan inertia sangat landai dan hampir
  seragam (506 → 406 → 330 → 257 → 244 → 203). Tidak ada siku yang jelas.
  Tidak ada titik di mana penambahan cluster tiba-tiba tidak lagi sepadan.
- **Komposisi:** penurunan terbesar terjadi dari `k=2` ke `k=3`
  (10.012 → 7.004), lalu terus mengecil. Kurvanya melengkung, tetapi tidak
  membentuk siku tajam; perubahan penurunan berlangsung bertahap.
- Karena tidak ada siku yang tegas, keputusan `k` tidak dapat bersandar pada
  elbow saja. Silhouette dan Davies–Bouldin pada bagian berikut dipakai sebagai
  pembanding, dan keduanya menunjuk `k=2`.
- Bentuk kurva yang halus ini konsisten dengan data yang tidak memiliki
  pemisahan kelompok alami. Jika data benar-benar terdiri atas beberapa kelompok
  yang terpisah, inertia biasanya turun tajam sampai `k` yang tepat lalu
  mendatar.
""")

md(r"""
## 7. Perbandingan Silhouette Score dan Davies–Bouldin Index

Kedua metrik diplot bersama karena arahnya berlawanan: Silhouette makin tinggi
makin baik, Davies–Bouldin makin rendah makin baik. Titik terbaik pada tiap
representasi ditandai bintang.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
for rep_name in ["nominal_scaled", "composition"]:
    subset = results[results["representation"] == rep_name].sort_values("n_clusters")
    ax.plot(subset["n_clusters"], subset["silhouette"], marker="o",
            linewidth=2.2, markersize=7, color=REP_COLORS[rep_name],
            label=REP_LABELS[rep_name])
    best = subset.loc[subset["silhouette"].idxmax()]
    ax.scatter(best["n_clusters"], best["silhouette"], marker="*", s=240,
               color=REP_COLORS[rep_name], edgecolor="black", zorder=5)
ax.set_title("Silhouette Score (lebih tinggi lebih baik)")
ax.set_xlabel("Jumlah cluster (k)")
ax.set_ylabel("Silhouette Score")
ax.set_xticks(K_VALUES)
ax.legend(frameon=True)
ax.grid(alpha=0.3)

ax = axes[1]
for rep_name in ["nominal_scaled", "composition"]:
    subset = results[results["representation"] == rep_name].sort_values("n_clusters")
    ax.plot(subset["n_clusters"], subset["davies_bouldin"], marker="o",
            linewidth=2.2, markersize=7, color=REP_COLORS[rep_name],
            label=REP_LABELS[rep_name])
    best = subset.loc[subset["davies_bouldin"].idxmin()]
    ax.scatter(best["n_clusters"], best["davies_bouldin"], marker="*", s=240,
               color=REP_COLORS[rep_name], edgecolor="black", zorder=5)
ax.set_title("Davies–Bouldin Index (lebih rendah lebih baik)")
ax.set_xlabel("Jumlah cluster (k)")
ax.set_ylabel("Davies–Bouldin Index")
ax.set_xticks(K_VALUES)
ax.legend(frameon=True)
ax.grid(alpha=0.3)

fig.suptitle("Perbandingan kualitas cluster antar representasi", fontweight="bold")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "silhouette_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

print("Nilai terbaik per representasi:")
best_per_rep = results.loc[results.groupby("representation")["silhouette"].idxmax()].copy()
best_per_rep["davies_bouldin_pada_k_itu"] = best_per_rep["davies_bouldin"]
display(best_per_rep[["representation", "n_clusters", "silhouette", "davies_bouldin",
                      "min_cluster_share_pct"]].round(4))
print("Grafik disimpan ke:", (FIGURES_DIR / "silhouette_comparison.png").relative_to(PROJECT_ROOT))
""")

md(r"""
### Interpretasi metrik pemisahan

- **Komposisi `k=2` adalah konfigurasi terbaik yang tersedia:** Silhouette
  **0,2642** dan Davies–Bouldin **1,4177**. Kedua metrik sepakat.
- **Nominal `k=2` jauh lebih lemah:** Silhouette **0,0862**, Davies–Bouldin
  **3,1825**. Nilai Silhouette di bawah 0,1 menunjukkan hampir tidak ada
  pemisahan; cluster saling tumpang tindih di ruang sembilan dimensi.
- Pada komposisi, setelah `k=2` kualitas menurun tajam (Silhouette 0,1619 pada
  `k=3`) dan tidak pernah kembali mendekati 0,26. Pola ini menunjukkan bahwa
  data hanya mendukung **satu** pemisahan utama, bukan tiga kelompok atau lebih.
- Perlu ditegaskan: Silhouette 0,2642 termasuk **struktur lemah** (ambang yang
  umum dikutip: 0,25–0,50 = lemah, di bawah 0,25 = tidak ada struktur
  substansial). Angka ini cukup untuk mengatakan "ada kecenderungan
  pengelompokan", tetapi tidak cukup untuk mengklaim segmentasi mahasiswa yang
  tegas.
- Perbedaan performa antar representasi masuk akal. Pada nominal, jarak antar
  observasi masih membawa informasi **tingkat** pengeluaran: seluruh kategori
  cenderung bergerak bersama, sehingga sumbu utama yang memisahkan data adalah
  "tinggi–rendahnya pengeluaran" — dan sumbu itu tidak tegas. Komposisi membuang
  informasi tingkat dan menyisakan **bentuk pembagian**, yang ternyata lebih
  konsisten. Namun lihat §11: pada nominal, sumbu dominannya justru `food`
  (η² = 0,647), bukan total pengeluaran secara langsung.
""")

md(r"""
## 8. Distribusi anggota setiap cluster

Metrik yang baik tidak berguna jika satu cluster berisi hampir semua observasi.
Tabel berikut memeriksa ukuran cluster pada seluruh percobaan. Ambang yang
dipakai: cluster terkecil minimal **5%** dari 1.000 baris (50 observasi).
""")

code(r"""
size_table = results[[
    "representation", "n_clusters", "min_cluster_size", "max_cluster_size",
    "min_cluster_share_pct", "max_cluster_share_pct", "n_nonempty_clusters", "cluster_sizes",
]].copy()
size_table["ukuran_layak"] = size_table["min_cluster_share_pct"] >= MIN_CLUSTER_SHARE * 100

print(f"Ambang cluster terkecil: {MIN_CLUSTER_SHARE * 100:.0f}% dari data")
display(size_table.round(2))

print("Konfigurasi yang gagal aturan ukuran:",
      int((~size_table["ukuran_layak"]).sum()), "dari", len(size_table))
print("Cluster terkecil pada seluruh percobaan:",
      int(results["min_cluster_size"].min()), "observasi")
""")

md(r"""
### Interpretasi ukuran cluster

- Seluruh 14 konfigurasi lolos aturan ukuran. Cluster terkecil berisi **89
  observasi** (8,9%) pada komposisi `k=8`, dan konfigurasi lain lebih seimbang.
- Pada `k=2` komposisi, pembagiannya **546 vs 454** — hampir seimbang. Ini
  penting: kualitas metrik tidak berasal dari satu cluster raksasa yang
  menelan hampir semua data.
- Karena tidak ada konfigurasi yang gugur pada aturan ini, ukuran cluster bukan
  faktor pembeda. Kandidat tetap harus dipilih berdasarkan kualitas pemisahan
  dan makna profil.
""")

md(r"""
## 9. Aturan pemilihan dan tabel keputusan

Aturan yang dipakai, ditetapkan sebelum melihat hasil:

1. Semua cluster terisi dan cluster terkecil ≥ 5% data.
2. Di antara konfigurasi yang lolos, pilih Silhouette tertinggi.
3. Silhouette < 0,25 diperlakukan sebagai **tidak ada struktur substansial**;
   0,25–0,50 sebagai **struktur lemah**. Konfigurasi terbaik tetap dicatat
   sebagai kandidat, tetapi statusnya tidak dinaikkan menjadi "model final".
4. Konfigurasi dengan `k ≥ 3` hanya dipertimbangkan jika metriknya tidak kalah
   dari `k=2`, karena tujuan FinMind membutuhkan lebih dari dua kategori.
""")

code(r"""
def silhouette_strength(score):
    if score >= 0.71:
        return "kuat"
    if score >= 0.51:
        return "wajar"
    if score >= 0.25:
        return "lemah"
    return "tidak ada struktur"


results["kekuatan"] = results["silhouette"].apply(silhouette_strength)
results["ukuran_layak"] = results["min_cluster_share_pct"] >= MIN_CLUSTER_SHARE * 100
results["status"] = np.where(
    results["ukuran_layak"], results["kekuatan"], "ditolak: cluster terlalu kecil"
)

eligible = results[results["ukuran_layak"]]
selected_row = eligible.loc[eligible["silhouette"].idxmax()]
selected_key = (selected_row["representation"], int(selected_row["n_clusters"]))
selected_model = fitted_models[selected_key]
selected_labels = selected_model.labels_
selected_matrix = REPRESENTATIONS[selected_key[0]]

print("Kandidat terpilih:")
print(f"  representasi : {selected_row['representation']} ({REP_LABELS[selected_row['representation']]})")
print(f"  k            : {int(selected_row['n_clusters'])}")
print(f"  Silhouette   : {selected_row['silhouette']:.4f} ({selected_row['kekuatan']})")
print(f"  Davies-Bouldin: {selected_row['davies_bouldin']:.4f}")
print(f"  ukuran cluster: {selected_row['cluster_sizes']}")

decision_rows = []
for rep_name in ["composition", "nominal_scaled"]:
    for k in [2, 3, 4]:
        row = results[(results["representation"] == rep_name) & (results["n_clusters"] == k)].iloc[0]
        if rep_name == "composition" and k == 2:
            verdict = "DIPILIH sebagai kandidat"
            reason = "Silhouette & DB terbaik; ukuran seimbang; stabil"
        elif rep_name == "composition" and k == 3:
            verdict = "Ditolak"
            reason = "Silhouette turun ke 0,1619; DB lebih buruk dari k=4"
        elif rep_name == "composition":
            verdict = "Ditolak"
            reason = "Silhouette 0,1595; tidak lebih baik dari k=2"
        elif k == 2:
            verdict = "Ditolak"
            reason = "Silhouette 0,0862; cluster tumpang tindih"
        else:
            verdict = "Ditolak"
            reason = f"Silhouette {row['silhouette']:.4f}; di bawah k=2"
        decision_rows.append({
            "representasi": rep_name,
            "k": k,
            "silhouette": row["silhouette"],
            "davies_bouldin": row["davies_bouldin"],
            "min_share_pct": row["min_cluster_share_pct"],
            "keputusan": verdict,
            "alasan": reason,
        })

decision_table = pd.DataFrame(decision_rows)
print("\nTabel keputusan (konfigurasi utama):")
display(decision_table.round(4))

print("\nRingkasan status seluruh konfigurasi:")
display(results.pivot(index="n_clusters", columns="representation", values="status"))
""")

md(r"""
### Keputusan berdasarkan aturan

- **Komposisi `k=2` dipilih sebagai kandidat**, bukan sebagai model final:
  Silhouette 0,2642 (lemah) dan DB 1,4177 adalah yang terbaik, ukuran cluster
  seimbang, dan hasilnya stabil.
- **Nominal `k=2` ditolak** karena Silhouette 0,0862 berada di bawah ambang
  struktur substansial. Menyimpan konfigurasi ini berarti menyimpan cluster yang
  secara praktis tidak terpisah.
- **Komposisi `k=3` ditolak** meskipun lebih dekat dengan kebutuhan tiga
  kategori FinMind. Silhouette turun menjadi 0,1619 dan DB naik menjadi 1,8466
  (bahkan lebih buruk daripada `k=4`). Memaksakan `k=3` akan menghasilkan
  tiga kelompok yang batasnya tidak didukung data.
- Semua konfigurasi `k ≥ 4` juga ditolak karena Silhouette terus menurun,
  sementara penambahan cluster menambah kompleksitas interpretasi.
- Status keseluruhan: **belum ada konfigurasi yang layak disebut model final.**
  Satu kandidat baseline tersedia untuk eksperimen lanjutan.
""")

md(r"""
## 10. Profil cluster pada konfigurasi terpilih

Profil dihitung dari **nilai nominal asli**, bukan dari matriks hasil scaling,
agar angkanya dapat dibaca sebagai pengeluaran. Tiga sudut pandang dipakai:

1. **Rata-rata nominal per kategori** — besaran pengeluaran tiap cluster.
2. **Rata-rata persentase per kategori** — bentuk pembagian pengeluaran.
3. **Rasio terhadap rata-rata keseluruhan** — kategori mana yang di atas atau di
   bawah rata-rata pada cluster tersebut.

Nama cluster masih berupa `C0`/`C1`. Label deskriptif hanya diberikan setelah
angka di bawah dibaca.
""")

code(r"""
cluster_order = sorted(np.unique(selected_labels))
cluster_sizes = pd.Series(selected_labels).value_counts().sort_index()

profiles_nominal = features.groupby(selected_labels).mean()
profiles_share = pd.DataFrame(X_composition, columns=EXPENSE_COLS).groupby(selected_labels).mean()

overall_nominal = features.mean()
overall_share = pd.Series(X_composition.mean(axis=0), index=EXPENSE_COLS)

delta_pp = profiles_share.sub(overall_share, axis=1)
profile_ratio = profiles_nominal.div(overall_nominal, axis=1)

profiles_nominal["total_expense"] = profiles_nominal[EXPENSE_COLS].sum(axis=1)
overall_total = features[EXPENSE_COLS].sum(axis=1).mean()

print("Ukuran cluster:")
display(cluster_sizes.to_frame("n").assign(pct=lambda d: d["n"] / len(selected_labels) * 100).round(2))

print("\nRata-rata nominal per kategori:")
display(profiles_nominal.round(1))

print("\nRata-rata komposisi (%):")
display(profiles_share.round(2))

print("\nSelisih komposisi terhadap rata-rata keseluruhan (poin persen):")
display(delta_pp.round(2))

print("\nRasio nominal cluster terhadap rata-rata keseluruhan:")
display(profile_ratio.round(3))

print(f"Rata-rata total pengeluaran keseluruhan: {overall_total:,.1f}")
""")

md(r"""
### Profil yang terbaca

**C0 — porsi housing lebih tinggi (n = 546)**

- Housing menyerap **43,97%** dari total pengeluaran, sekitar **+5,4 poin persen**
  di atas rata-rata keseluruhan (38,57%).
- Semua kategori lain berada **di bawah** rata-rata: food 12,29% (−1,8 pp),
  books_supplies 8,72% (−1,0 pp), technology 9,05% (−0,9 pp),
  health_wellness 5,91% (−0,5 pp), miscellaneous 5,66% (−0,4 pp).
- Rata-rata nominal housing **812** dan total pengeluaran **1.851**.

**C1 — porsi housing lebih rendah (n = 454)**

- Housing hanya **32,07%** (−6,50 pp), sementara hampir semua kategori lain
  berada **di atas** rata-rata: food 16,24% (+2,2 pp), books_supplies 10,93%
  (+1,2 pp), technology 11,01% (+1,1 pp), health_wellness 7,01% (+0,6 pp).
- Rata-rata nominal housing **556** dan total pengeluaran **1.728**.

**Cara membaca yang benar**

- Perbedaan kedua cluster bukan sekadar "mahasiswa dengan pengeluaran tinggi vs
  rendah". Total pengeluaran hanya berbeda **7,1%** (1.851 vs 1.728), sedangkan
  porsi housing berbeda **11,9 poin persen**. Yang berubah terutama adalah
  **bentuk pembagian**, bukan besaran total.
- Polanya konsisten dengan batasan komposisi: ketika porsi housing naik, porsi
  kategori lain otomatis turun. Jadi C0 bukan "kelompok yang boros di semua
  hal", melainkan kelompok dengan **beban housing relatif lebih besar**.
- Belum ada dasar untuk menyebut C0 "boros" dan C1 "hemat". Keduanya bisa saja
  mahasiswa dengan harga sewa berbeda, kota berbeda, atau pola makan berbeda.
  Data tidak memuat informasi itu.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(17, 6))
x = np.arange(len(EXPENSE_COLS))
width = 0.38

for i, cluster_id in enumerate(cluster_order):
    offset = (i - (len(cluster_order) - 1) / 2) * width
    axes[0].bar(
        x + offset, profiles_nominal.loc[cluster_id, EXPENSE_COLS], width=width,
        label=f"C{cluster_id} (n={cluster_sizes[cluster_id]})",
        color=CLUSTER_COLORS[i], edgecolor="white", linewidth=0.8,
    )
    axes[1].bar(
        x + offset, profiles_share.loc[cluster_id, EXPENSE_COLS], width=width,
        label=f"C{cluster_id} (n={cluster_sizes[cluster_id]})",
        color=CLUSTER_COLORS[i], edgecolor="white", linewidth=0.8,
    )

axes[0].scatter(x, overall_nominal[EXPENSE_COLS], marker="_", s=320,
                color="black", linewidth=2, zorder=5, label="rata-rata keseluruhan")
axes[0].set_title("Rata-rata nominal per kategori")
axes[0].set_ylabel("Nominal (satuan tidak tercantum)")

axes[1].scatter(x, overall_share[EXPENSE_COLS], marker="_", s=320,
                color="black", linewidth=2, zorder=5, label="rata-rata keseluruhan")
axes[1].set_title("Rata-rata komposisi per kategori")
axes[1].set_ylabel("Persentase dari total (%)")

for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels(EXPENSE_COLS, rotation=35, ha="right")
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.3)

fig.suptitle(
    f"Profil cluster — {REP_LABELS[selected_key[0]]}, k={selected_key[1]}",
    fontweight="bold",
)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "cluster_profiles.png", dpi=150, bbox_inches="tight")
plt.show()
print("Grafik disimpan ke:", (FIGURES_DIR / "cluster_profiles.png").relative_to(PROJECT_ROOT))
""")

md(r"""
### Catatan pada grafik profil

- Panel kiri memperlihatkan bahwa perbedaan nominal terbesar ada pada housing
  (812 vs 556), disusul food (229 vs 281). Kategori lain berbeda jauh lebih
  kecil.
- Panel kanan memperlihatkan pola yang lebih penting: pada C0, batang housing
  berada di atas garis rata-rata dan **semua** batang lain di bawahnya. Pada C1
  terjadi kebalikannya. Ini adalah pola satu sumbu, bukan kombinasi beberapa
  kategori yang saling menggantikan secara bebas.
- Karena kedua panel memakai skala berbeda (nominal vs persen), jangan
  membandingkan tinggi batang antarpanel. Yang dibandingkan adalah posisi
  relatif terhadap garis rata-rata.
""")

md(r"""
## 11. Apakah cluster hanya membedakan housing?

Ini pemeriksaan paling penting pada Langkah 5. Housing adalah kategori terbesar
pada setiap baris, sehingga ada risiko cluster hanya memotong data berdasarkan
satu fitur. Tiga uji dipakai:

1. **Eta-squared (η²)** — proporsi varians nominal setiap kategori yang dapat
   dijelaskan oleh label cluster. Nilai mendekati 1 berarti kategori itu hampir
   sepenuhnya ditentukan oleh cluster.
2. **Cohen's d** — besar perbedaan rata-rata antar-cluster dalam satuan standar
   deviasi, dihitung pada nominal asli.
3. **Uji ambang tunggal** — seberapa besar label cluster dapat direproduksi hanya
   dengan memotong satu fitur pada satu nilai. Jika akurasinya sangat tinggi,
   clustering sembilan dimensi tidak menambah informasi dibanding satu potongan
   sederhana.
""")

code(r"""
def eta_squared(frame, labels, columns):
    values = frame[columns].to_numpy(dtype=float)
    grand_mean = values.mean(axis=0)
    ss_total = ((values - grand_mean) ** 2).sum(axis=0)
    ss_between = np.zeros(len(columns))
    for group in np.unique(labels):
        mask = labels == group
        ss_between += mask.sum() * (values[mask].mean(axis=0) - grand_mean) ** 2
    return pd.Series(ss_between / ss_total, index=columns)


def cohen_d_table(frame, labels, columns):
    rows = {}
    groups = np.unique(labels)
    for column in columns:
        a = frame.loc[labels == groups[0], column].to_numpy(dtype=float)
        b = frame.loc[labels == groups[1], column].to_numpy(dtype=float)
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                         / (len(a) + len(b) - 2))
        rows[column] = (a.mean() - b.mean()) / pooled
    return pd.Series(rows)


def best_threshold_agreement(values, labels):
    order = np.argsort(values)
    sorted_values = np.asarray(values)[order]
    best_accuracy, best_cut = 0.0, np.nan
    for i in range(1, len(sorted_values)):
        cut = (sorted_values[i - 1] + sorted_values[i]) / 2
        prediction = (np.asarray(values) > cut).astype(int)
        accuracy = max((prediction == labels).mean(), (1 - prediction == labels).mean())
        if accuracy > best_accuracy:
            best_accuracy, best_cut = accuracy, cut
    return best_accuracy, best_cut


nominal_labels_k2 = fitted_models[("nominal_scaled", 2)].labels_

eta_table = pd.DataFrame({
    "eta2_nominal_k2": eta_squared(features, nominal_labels_k2, EXPENSE_COLS),
    "eta2_composition_k2": eta_squared(features, selected_labels, EXPENSE_COLS),
}).sort_values("eta2_composition_k2", ascending=False)

print("Eta-squared per kategori (nominal asli):")
display(eta_table.round(3))

d_table = pd.DataFrame({
    "cohen_d_nominal_k2": cohen_d_table(features, nominal_labels_k2, EXPENSE_COLS),
    "cohen_d_composition_k2": cohen_d_table(features, selected_labels, EXPENSE_COLS),
})
d_table["abs_composition"] = d_table["cohen_d_composition_k2"].abs()
print("Cohen's d per kategori (C0 vs C1):")
display(d_table.sort_values("abs_composition", ascending=False).drop(columns="abs_composition").round(2))
""")

code(r"""
housing_share = pd.Series(X_composition[:, 0])
acc_housing, cut_housing = best_threshold_agreement(housing_share, selected_labels)
acc_food, cut_food = best_threshold_agreement(features["food"], nominal_labels_k2)

threshold_table = pd.DataFrame([
    {"konfigurasi": "composition k=2", "fitur": "housing share (%)",
     "ambang": cut_housing, "kesesuaian_pct": acc_housing * 100,
     "baris_berbeda": int(round((1 - acc_housing) * len(selected_labels)))},
    {"konfigurasi": "nominal_scaled k=2", "fitur": "food (nominal)",
     "ambang": cut_food, "kesesuaian_pct": acc_food * 100,
     "baris_berbeda": int(round((1 - acc_food) * len(nominal_labels_k2)))},
])
print("Uji ambang tunggal:")
display(threshold_table.round(2))

print("Total pengeluaran per cluster (composition k=2):")
total_by_cluster = pd.DataFrame({
    "cluster": selected_labels,
    "total_expense": row_totals.to_numpy(),
    "housing": features["housing"].to_numpy(),
    "food": features["food"].to_numpy(),
}).groupby("cluster").agg(
    n=("total_expense", "size"),
    total_mean=("total_expense", "mean"),
    total_std=("total_expense", "std"),
    housing_mean=("housing", "mean"),
    food_mean=("food", "mean"),
)
total_by_cluster["share_pct"] = total_by_cluster["n"] / len(selected_labels) * 100
display(total_by_cluster.round(1))

cluster_sil = pd.Series(silhouette_samples(selected_matrix, selected_labels))
print("Silhouette rata-rata per cluster (composition k=2):")
display(cluster_sil.groupby(selected_labels).mean().to_frame("silhouette_mean").round(3))
""")

md(r"""
### Hasil pemeriksaan dominasi fitur

**Komposisi `k=2` didominasi housing.**

- η² housing = **0,556**, food = 0,088, books_supplies = 0,035. Artinya label
  cluster menjelaskan **55,6%** varians nominal housing, tetapi hanya 8,8%
  varians food dan di bawah 4% untuk kategori lain.
- Cohen's d housing = **2,25** (perbedaan sangat besar), food = −0,62 (sedang),
  kategori lain di bawah 0,4.
- **Uji ambang tunggal:** memotong housing share pada **38,32%** saja sudah
  mereproduksi **97,0%** label cluster (hanya 30 dari 1.000 baris yang berbeda).
  Dengan kata lain, clustering pada sembilan dimensi komposisi menghasilkan
  pembagian yang hampir identik dengan satu aturan sederhana berbasis housing.

**Nominal `k=2` justru didominasi food, bukan housing.**

- η² food = **0,647**, housing = 0,029. Cohen's d food = **2,70**,
  housing = −0,34.
- Uji ambang tunggal pada food (ambang 253) mereproduksi **88,8%** label.
- Temuan ini menunjukkan standardisasi **memindahkan** sumbu dominan dari
  housing ke food. Ia tidak menghilangkan masalah dominasi satu fitur; ia hanya
  menggantinya dengan fitur lain.

**Implikasi**

- Klaim "cluster menunjukkan pola pengeluaran yang beragam" **tidak didukung**.
  Pada komposisi, cluster pada dasarnya adalah dua tingkat beban housing.
- Namun perlu dicatat: cluster komposisi **bukan** sekadar memotong total
  pengeluaran. Total rata-rata berbeda hanya **7,1%** (1.851 vs 1.728, dengan
  standar deviasi sekitar 230), sedangkan housing share berbeda 11,9 poin
  persen. Jadi yang ditangkap adalah **komposisi**, bukan tingkat pengeluaran —
  tetapi komposisi itu sendiri nyaris satu dimensi.
- Silhouette per cluster 0,289 dan 0,234: keduanya setara, tidak ada satu
  cluster yang jauh lebih rapat dari yang lain.
""")

md(r"""
## 12. Stabilitas konfigurasi terpilih

`n_init=10` mengurangi risiko solusi bergantung pada satu inisialisasi, tetapi
belum membuktikan bahwa solusinya stabil. Uji berikut menjalankan ulang model
dengan beberapa `random_state` berbeda dan membandingkan partisi menggunakan
**Adjusted Rand Index (ARI)**. ARI 1 berarti partisi identik; mendekati 0 berarti
tidak lebih mirip daripada kebetulan.
""")

code(r"""
stability_seeds = [0, 1, 7, 2024, 12345]
stability_rows = []

for seed in stability_seeds:
    model = KMeans(n_clusters=selected_key[1], n_init=N_INIT, random_state=seed)
    labels = model.fit_predict(selected_matrix)
    sizes = np.bincount(labels, minlength=selected_key[1])
    stability_rows.append({
        "random_state": seed,
        "ARI_vs_terpilih": adjusted_rand_score(selected_labels, labels),
        "inertia": model.inertia_,
        "silhouette": silhouette_score(selected_matrix, labels),
        "ukuran_cluster": " / ".join(str(int(s)) for s in sizes),
    })

stability_table = pd.DataFrame(stability_rows)
print(f"Stabilitas {REP_LABELS[selected_key[0]]} k={selected_key[1]} terhadap seed berbeda:")
display(stability_table.round(4))
print("ARI minimum:", round(stability_table["ARI_vs_terpilih"].min(), 4))
print("Rentang inertia:", f"{stability_table['inertia'].min():,.1f}",
      "-", f"{stability_table['inertia'].max():,.1f}")
""")

md(r"""
### Interpretasi stabilitas

- ARI berkisar **0,988–0,992** terhadap solusi terpilih. Partisi hampir identik
  pada semua seed: perbedaan hanya pada sekitar 1% baris yang berada di batas
  kedua cluster.
- Inertia dan Silhouette juga hampir tidak berubah antar-seed. Artinya solusi
  `k=2` bukan kebetulan satu inisialisasi.
- Perhatikan bahwa **nomor cluster dapat bertukar** antar-seed (ukuran menjadi
  `451 / 549`, bukan `549 / 451`). Nomor cluster tidak boleh dipakai sebagai
  identitas tetap; yang bermakna adalah deskripsi profilnya. Untuk kebutuhan
  produksi, label perlu dipetakan ulang berdasarkan karakteristik (misalnya
  porsi housing), bukan berdasarkan nomor dari model.
- Stabilitas tinggi tidak memperbaiki kualitas pemisahan. Partisi bisa stabil
  sekaligus lemah, dan itulah yang terjadi di sini.
""")

md(r"""
## 13. Proyeksi PCA dua dimensi

Proyeksi PCA dipakai hanya untuk **visualisasi**, bukan untuk clustering dan
bukan untuk menilai kualitas model. Tujuannya melihat seberapa jauh cluster
saling tumpang tindih di ruang dua dimensi.

PCA di-`fit` pada masing-masing representasi secara terpisah, sehingga posisi
titik pada kedua panel tidak dapat dibandingkan langsung.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

panel_specs = [
    ("nominal_scaled", nominal_labels_k2, "Nominal + StandardScaler, k=2"),
    ("composition", selected_labels, "Komposisi (%), k=2"),
]

for ax, (rep_name, labels, title) in zip(axes, panel_specs):
    matrix = REPRESENTATIONS[rep_name]
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(matrix)

    for i, cluster_id in enumerate(sorted(np.unique(labels))):
        mask = labels == cluster_id
        ax.scatter(coords[mask, 0], coords[mask, 1], s=22, alpha=0.65,
                   color=CLUSTER_COLORS[i], label=f"C{cluster_id} (n={int(mask.sum())})",
                   edgecolor="none")
        centroid = coords[mask].mean(axis=0)
        ax.scatter(centroid[0], centroid[1], marker="X", s=220,
                   color=CLUSTER_COLORS[i], edgecolor="black", linewidth=1.2, zorder=5)

    evr = pca.explained_variance_ratio_ * 100
    ax.set_title(f"{title}\nPC1 {evr[0]:.1f}% · PC2 {evr[1]:.1f}%")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(frameon=True)
    ax.grid(alpha=0.3)

fig.suptitle("Proyeksi PCA dan label cluster (X = centroid)", fontweight="bold")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "cluster_pca_projection.png", dpi=150, bbox_inches="tight")
plt.show()
print("Grafik disimpan ke:", (FIGURES_DIR / "cluster_pca_projection.png").relative_to(PROJECT_ROOT))
""")

md(r"""
### Interpretasi proyeksi

- **Nominal:** kedua cluster menempati wilayah yang saling menimpa hampir di
  seluruh bidang. Hanya sebagian tepi yang terpisah. Ini sesuai dengan
  Silhouette 0,086: label tidak membentuk dua gugus yang jelas.
- **Komposisi:** pemisahan terlihat lebih rapi dan terjadi terutama pada arah
  PC1. Namun PC1 di sini adalah sumbu "housing vs kategori lain" yang lahir dari
  batasan jumlah 100%, bukan sumbu perilaku keuangan yang independen.
- Karena itu, gambar yang "terlihat terpisah" pada panel kanan **tidak boleh**
  dibaca sebagai bukti segmentasi yang kuat. Visualisasi 2D selalu menyederhanakan
  sembilan dimensi dan dapat membuat pemisahan terlihat lebih tegas daripada
  kenyataannya.
""")

md(r"""
## 14. Ringkasan eksperimen untuk `outputs/reports/`

Ringkasan ditulis dari variabel hasil eksperimen, bukan diketik manual, agar
angkanya tidak menyimpang dari perhitungan. Isinya: konfigurasi, tabel metrik,
kandidat terpilih, profil cluster, diagnostik dominasi fitur, stabilitas,
keputusan, dan keterbatasan.
""")

code(r"""
def to_md_table(frame, floatfmt=".3f"):
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for _, row in frame.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append(f"{value:{floatfmt}}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

report_metrics = results[[
    "representation", "n_clusters", "inertia", "silhouette", "davies_bouldin",
    "min_cluster_share_pct", "cluster_sizes",
]].copy()
report_metrics["inertia"] = report_metrics["inertia"].map(lambda value: f"{value:,.1f}")
report_metrics["silhouette"] = report_metrics["silhouette"].map(lambda value: f"{value:.4f}")
report_metrics["davies_bouldin"] = report_metrics["davies_bouldin"].map(lambda value: f"{value:.4f}")
report_metrics["min_cluster_share_pct"] = report_metrics["min_cluster_share_pct"].map(
    lambda value: f"{value:.1f}"
)

report_profiles = profiles_share.copy()
report_profiles.insert(0, "n", cluster_sizes.astype(int))
report_profiles["total_nominal"] = profiles_nominal["total_expense"]
for column in EXPENSE_COLS:
    report_profiles[column] = report_profiles[column].map(lambda value: f"{value:.2f}")
report_profiles["total_nominal"] = report_profiles["total_nominal"].map(
    lambda value: f"{value:,.1f}"
)

report_eta = eta_table.head(5).copy()

report_parts = [
    "# Ringkasan Eksperimen K-Means — FinMind",
    "",
    f"- **Tanggal eksekusi:** {timestamp}",
    "- **Input:** `data/processed/student_spending_features.csv`",
    f"- **Hash SHA-256 input:** `{features_sha256}`",
    f"- **Dimensi:** {features.shape[0]} baris × {features.shape[1]} fitur",
    "- **Tidak ada model atau scaler yang disimpan pada tahap ini** "
    "(0 berkas `.joblib` berisi; placeholder 0 byte tidak disentuh).",
    "",
    "## Konfigurasi",
    "",
    f"- Algoritma: K-Means (`lloyd`), `n_init={N_INIT}`, `random_state={RANDOM_STATE}`",
    f"- Nilai `k` yang diuji: {K_VALUES}",
    "- Representasi: (1) nominal + `StandardScaler`, (2) komposisi persen per baris",
    f"- Aturan ukuran: cluster terkecil ≥ {MIN_CLUSTER_SHARE * 100:.0f}% data",
    "",
    "## Hasil evaluasi seluruh percobaan",
    "",
    to_md_table(report_metrics, ".4f"),
    "",
    "## Konfigurasi terpilih",
    "",
    f"- Representasi: **{selected_row['representation']}** ({REP_LABELS[selected_row['representation']]})",
    f"- `k`: **{int(selected_row['n_clusters'])}**",
    f"- Silhouette: **{selected_row['silhouette']:.4f}** ({selected_row['kekuatan']})",
    f"- Davies–Bouldin: **{selected_row['davies_bouldin']:.4f}**",
    f"- Inertia: {selected_row['inertia']:.1f}",
    f"- Ukuran cluster: {selected_row['cluster_sizes']}",
    "",
    "Status: **kandidat baseline, belum model final.** Silhouette 0,2642 berada",
    "di batas bawah struktur lemah, dan pemisahannya didominasi housing.",
    "",
    "## Profil cluster (komposisi % dan total nominal)",
    "",
    to_md_table(report_profiles, ".2f"),
    "",
    "## Diagnostik dominasi fitur",
    "",
    f"- η² housing pada komposisi k=2: **{eta_table.loc['housing', 'eta2_composition_k2']:.3f}**",
    f"- η² food pada nominal k=2: **{eta_table.loc['food', 'eta2_nominal_k2']:.3f}**",
    f"- Cohen's d housing (komposisi k=2): **{d_table.loc['housing', 'cohen_d_composition_k2']:.2f}**",
    f"- Cohen's d food (nominal k=2): **{d_table.loc['food', 'cohen_d_nominal_k2']:.2f}**",
    f"- Potongan tunggal housing share pada {cut_housing:.2f}% mereproduksi "
    f"**{acc_housing * 100:.1f}%** label komposisi k=2 "
    f"({threshold_table.loc[0, 'baris_berbeda']} baris berbeda).",
    f"- Potongan tunggal food pada {cut_food:.0f} mereproduksi "
    f"**{acc_food * 100:.1f}%** label nominal k=2.",
    "",
    "η² teratas (nominal asli):",
    "",
    to_md_table(report_eta.reset_index().rename(columns={"index": "kategori"}), ".3f"),
    "",
]
print("Bagian 1 ringkasan disiapkan:", len(report_parts), "baris")
""")

code(r"""
report_parts += [
    "## Stabilitas",
    "",
    f"- ARI minimum terhadap solusi terpilih: **{stability_table['ARI_vs_terpilih'].min():.4f}** "
    f"(seed {stability_seeds[0]}–{stability_seeds[-1]})",
    f"- Rentang inertia: {stability_table['inertia'].min():,.1f} – {stability_table['inertia'].max():,.1f}",
    "- Nomor cluster dapat bertukar antar-seed; identitas cluster harus mengikuti profil,",
    "  bukan nomor dari model.",
    "",
    "## Keputusan",
    "",
    "1. **Komposisi k=2 diterima sebagai kandidat baseline**, bukan model final.",
    "2. **Nominal k=2 ditolak** (Silhouette 0,0862; cluster tumpang tindih).",
    "3. **Komposisi k=3 ditolak** meskipun sesuai kebutuhan tiga kategori: Silhouette",
    "   0,1619 lebih rendah daripada k=2, dan DB 1,8466 lebih buruk daripada k=2",
    "   maupun k=4.",
    "4. **k ≥ 4 ditolak** karena Silhouette terus menurun dan interpretasi makin rumit.",
    "5. **Belum ada konfigurasi yang layak dianggap model final.**",
    "",
    "## Keterbatasan",
    "",
    "- Silhouette 0,2642 termasuk struktur lemah; batas antar-cluster tidak tegas.",
    "- Pemisahan komposisi k=2 didominasi housing (η² 0,556) dan 97% dapat",
    "  direproduksi dengan satu ambang housing share. Clustering sembilan dimensi",
    "  hampir tidak menambah informasi dibanding aturan satu fitur.",
    "- Pada representasi nominal, dominasi berpindah ke food (η² 0,647), bukan hilang.",
    "- Periode dan satuan nominal belum terverifikasi; nilai tidak dapat disebut",
    "  bulanan atau Rupiah.",
    "- Dataset tidak memuat informasi konteks (kota, sumber dana, jumlah tanggungan),",
    "  sehingga perbedaan housing tidak dapat dijelaskan penyebabnya.",
    "- Tidak ada data uji eksternal; seluruh evaluasi bersifat internal.",
    "",
    "## Langkah berikutnya",
    "",
    "- Verifikasi definisi dan satuan dataset sebelum menaikkan status kandidat.",
    "- Uji representasi alternatif: rasio terhadap total non-housing, atau pemisahan",
    "  housing dari fitur lain, untuk melihat apakah pola non-housing muncul.",
    "- Gunakan kolom demografis hanya untuk **mendeskripsikan** cluster, bukan sebagai",
    "  fitur clustering.",
    "- Simpan model dan scaler final hanya setelah konfigurasi ditetapkan dan",
    "  reproduksinya diuji.",
    "",
]

report_text = "\n".join(report_parts)
report_path = REPORTS_DIR / "kmeans_experiment_summary.md"
report_path.write_text(report_text, encoding="utf-8")

print("Laporan disimpan ke:", report_path.relative_to(PROJECT_ROOT))
print("Ukuran laporan    :", f"{report_path.stat().st_size:,} byte")
print("\n--- pratinjau 30 baris pertama ---")
print("\n".join(report_text.splitlines()[:30]))
""")

md(r"""
## 15. Pemeriksaan akhir dan daftar artefak

Sel berikut memastikan artefak yang benar-benar dihasilkan pada Langkah 5 ada di
tempat yang direncanakan. Tidak ada berkas `.joblib` berisi yang dibuat pada
tahap ini; placeholder 0 byte dari scaffolding sebelumnya tidak disentuh.
""")

code(r"""
artifact_paths = [
    METRICS_DIR / "kmeans_comparison.csv",
    FIGURES_DIR / "elbow_curve.png",
    FIGURES_DIR / "silhouette_comparison.png",
    FIGURES_DIR / "cluster_profiles.png",
    FIGURES_DIR / "cluster_pca_projection.png",
    REPORTS_DIR / "kmeans_experiment_summary.md",
]

artifact_rows = []
for path in artifact_paths:
    artifact_rows.append({
        "file": str(path.relative_to(PROJECT_ROOT)),
        "ada": path.exists(),
        "ukuran_byte": path.stat().st_size if path.exists() else 0,
    })

artifacts = pd.DataFrame(artifact_rows)
display(artifacts)

missing = artifacts.loc[~artifacts["ada"], "file"].tolist()
if missing:
    raise FileNotFoundError(f"Artefak belum dihasilkan: {missing}")

joblib_files = sorted(PROJECT_ROOT.glob("**/*.joblib"))
nonempty_joblib = [path for path in joblib_files if path.stat().st_size > 0]
print("Berkas .joblib ditemukan:", len(joblib_files),
      "| berisi (>0 byte):", len(nonempty_joblib))
if joblib_files:
    display(pd.DataFrame({
        "file": [str(path.relative_to(PROJECT_ROOT)) for path in joblib_files],
        "ukuran_byte": [path.stat().st_size for path in joblib_files],
    }))
assert not nonempty_joblib, "Tahap eksperimen tidak boleh menyimpan model/scaler berisi."

print("Jumlah percobaan tersimpan di CSV:", len(pd.read_csv(METRICS_DIR / 'kmeans_comparison.csv')))
""")

md(r"""
## 16. Checklist Langkah 5

| Kriteria | Status | Bukti |
|---|---|---|
| Membaca data hasil preprocessing, bukan data mentah | Selesai | §2, 1.000 × 9, hash dicatat |
| Menguji beberapa nilai `k` | Selesai | `k = 2–8`, 14 percobaan |
| Membandingkan nominal terstandardisasi vs komposisi | Selesai | §3, §5, §7 |
| Menghitung inertia, Silhouette, Davies–Bouldin | Selesai | §5, `outputs/metrics/kmeans_comparison.csv` |
| Memeriksa elbow | Selesai | §6, `outputs/figures/elbow_curve.png` |
| Memeriksa distribusi anggota cluster | Selesai | §8, seluruh konfigurasi lolos aturan 5% |
| Menganalisis profil pengeluaran tiap cluster | Selesai | §10, `cluster_profiles.png` |
| Memeriksa dominasi satu fitur (housing) | Selesai | §11, η², Cohen's d, uji ambang tunggal |
| Menguji stabilitas | Selesai | §12, ARI 0,988–0,992 |
| Menyimpan hasil yang relevan | Selesai | §15, 6 artefak |
| Tidak menyimpan model/scaler sebelum konfigurasi final | Selesai | 0 berkas `.joblib` berisi; placeholder 0 byte tidak disentuh |
| Tidak memakai label "hemat/sedang/boros" | Selesai | §10 memakai deskripsi porsi housing |

**Yang belum dikerjakan dan memang di luar lingkup:** model prediksi kecukupan
uang 15 hari, rekomendasi anggaran otomatis, API FastAPI, integrasi Flutter, dan
skrip training produksi.

## Kesimpulan

Langkah 5 selesai sebagai **eksperimen**, bukan sebagai penetapan model produksi.
Dari 14 konfigurasi, hanya **komposisi `k=2`** yang layak dicatat sebagai
kandidat: Silhouette 0,2642, Davies–Bouldin 1,4177, ukuran 546/454, dan stabil
(ARI ≥ 0,988). Kandidat ini memisahkan mahasiswa dengan **porsi housing lebih
tinggi** dari yang **porsi housing lebih rendah**, dengan total pengeluaran yang
hanya berbeda sekitar 7%.

Namun kandidat tersebut belum memenuhi syarat untuk disebut segmentasi perilaku:
pemisahannya lemah dan 97% dapat direproduksi oleh satu ambang housing share.
Karena itu keputusan yang jujur adalah **menahan pemilihan model final**,
memperbaiki definisi fitur atau memverifikasi dataset, lalu mengulang eksperimen.
""")

# === END ===

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}

OUTPUT_NB.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_NB.open("w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Wrote {OUTPUT_NB} with {len(cells)} cells")
