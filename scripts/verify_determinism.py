"""Membuktikan bahwa pipeline forecasting FinMind bersifat deterministik (T7).

Determinisme diuji pada dua lapis:

1. **Lapis inferensi (mode cepat).** Modul ``finmind_ml`` dijalankan dua kali pada
   input yang sama; fitur, prediksi, rekomendasi, dan keluaran CLI harus identik
   bit-per-bit.
2. **Lapis pelatihan (mode ``--full``).** Notebook pelatihan dieksekusi dua kali
   dengan ``FINMIND_TRAINED_AT`` dipin ke nilai yang tercatat pada metadata,
   sehingga kelima artefak build harus byte-identik.

Nilai ``FINMIND_TRAINED_AT`` dibaca notebook sebagai satu-satunya sumber waktu
pelatihan (joblib, metadata, dan laporan). Tanpa variabel tersebut, notebook
memakai waktu dinding seperti biasa; mode ``--full`` memakai nilai yang sudah
tercatat sehingga eksekusi ulang tidak mengubah isi artefak yang ada.

Cara pakai (dari akar repo):

    python scripts/verify_determinism.py
    python scripts/verify_determinism.py --full

Catatan: bentuk input memengaruhi digit terakhir float karena jalur matriks BLAS
yang dipakai scikit-learn. Prediksi satu baris dan banyak baris bisa berselisih
sekitar 1e-12 nominal, jauh di bawah presisi tampilan 0,01. Yang diuji di sini
adalah janji yang operasional: **input sama, konfigurasi sama, hasil sama**.

Kode keluar 0 bila seluruh pemeriksaan lulus, 1 bila ada yang gagal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from finmind_ml import forecasting, preprocessing, recommendation

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "expenses.csv"
TRAINING_PATH = PROJECT_ROOT / "data" / "processed" / "forecast_training.csv"

# Sumber data mengikuti dataset yang dipakai notebook (FINMIND_DATASET), karena
# artefak model menyimpan hash dataset yang benar-benar dipakai untuk melatih.
# Notebook versi IDR menyimpan hash CSV MENTAH, sedangkan versi lama menyimpan
# hash forecast_training.csv; keduanya harus dibandingkan dengan berkas yang tepat.
_DATASET_CHOICES = {
    "idr": PROJECT_ROOT / "data" / "raw" / "expenses_idr_synthetic.csv",
    "legacy": PROJECT_ROOT / "data" / "raw" / "expenses.csv",
}
DATASET_NAME = os.environ.get("FINMIND_DATASET", "legacy").strip().lower()
if DATASET_NAME not in _DATASET_CHOICES:
    raise SystemExit(
        f"FINMIND_DATASET tidak dikenal: {DATASET_NAME!r}. "
        f"Pilihan: {', '.join(_DATASET_CHOICES)}."
    )
RAW_PATH = _DATASET_CHOICES[DATASET_NAME]
# Berkas yang hash-nya dicatat artefak sebagai "dataset_hash".
DATASET_HASH_PATH = RAW_PATH if DATASET_NAME == "idr" else TRAINING_PATH
MODEL_PATH = PROJECT_ROOT / "models" / "expense_forecaster.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "forecast_metadata.json"


def _guard_dataset_matches_artifact() -> None:
    """Hentikan lebih awal bila dataset terpilih bukan dataset artefak.

    Bawaan ``FINMIND_DATASET`` di skrip ini sengaja ``legacy`` agar perilaku lama
    tidak berubah tanpa diminta. Bila artefak di ``models/`` dilatih pada dataset
    IDR, menjalankan skrip tanpa variabel lingkungan akan melaporkan kegagalan
    hash/kontrak yang tampak seperti cacat pipeline padahal hanya salah dataset.
    """
    if not METADATA_PATH.exists():
        return
    try:
        recorded = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    expected = recorded.get("training", {}).get("dataset_path")
    if not expected:
        return
    expected_name = Path(expected).name
    if expected_name == RAW_PATH.name:
        return
    raise SystemExit(
        "Dataset terpilih tidak cocok dengan artefak di models/.\n"
        f"  FINMIND_DATASET={DATASET_NAME} -> {RAW_PATH.name}\n"
        f"  Metadata artefak           -> {expected_name}\n"
        "Jalankan ulang dengan dataset yang sama seperti artefak:\n"
        "  $env:FINMIND_DATASET = 'idr'"
    )


_guard_dataset_matches_artifact()
CLI_PATH = PROJECT_ROOT / "scripts" / "predict_forecast.py"
RECOMMEND_CLI_PATH = PROJECT_ROOT / "scripts" / "recommend.py"
NOTEBOOK_PATH = (
    PROJECT_ROOT / "notebooks" / "04_forecasting" / "02_train_evaluate_forecaster.ipynb"
)

# Artefak hasil notebook pelatihan yang wajib byte-identik antar eksekusi.
BUILD_ARTIFACTS = (
    PROJECT_ROOT / "outputs" / "metrics" / "forecast_model_comparison.csv",
    PROJECT_ROOT / "outputs" / "metrics" / "idr_evaluation_metrics.json",
    PROJECT_ROOT / "outputs" / "metrics" / "idr_baseline_metrics.json",
    PROJECT_ROOT / "outputs" / "figures" / "forecast_vs_actual.png",
    PROJECT_ROOT / "outputs" / "reports" / "forecast_evaluation_report.md",
    PROJECT_ROOT / "models" / "expense_forecaster.joblib",
    PROJECT_ROOT / "models" / "forecast_metadata.json",
)

TRAINED_AT_ENV = "FINMIND_TRAINED_AT"

# Jalur sementara kernel IPython memuat PID, mis. ``ipykernel_16780``. Nilainya
# berbeda setiap proses, jadi dinormalkan sebelum dua notebook dibandingkan.
IPYKERNEL_PID_PATTERN = re.compile(r"ipykernel_\d+")


def _sha256(path: Path) -> str:
    """Hash isi berkas, dipakai sebagai pembanding byte-per-byte."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifact_hashes() -> dict[str, str]:
    """Hash seluruh artefak build, dipetakan ke nama berkasnya."""
    return {path.name: _sha256(path) for path in BUILD_ARTIFACTS}


def _merge_adjacent_streams(outputs: list[dict]) -> list[dict]:
    """Normalkan keluaran sel agar dapat dibandingkan antar eksekusi.

    Dua hal berbeda dilakukan, keduanya karena perilaku Jupyter, bukan isi
    pipeline:

    1. Semua keluaran ``stream`` pada satu sel digabung menjadi satu keluaran
       per nama kanal (``stdout``/``stderr``), mempertahankan urutan kemunculan.
       Kernel menulis ke kanal secara asinkron, sehingga isi teks yang sama
       dapat terbagi menjadi jumlah potongan berbeda (mis. 6 vs 7) atau
       terselip di sisi ``display_data`` yang berbeda.
    2. Keluaran ``stream`` ditempatkan sebelum keluaran non-stream, karena
       urutan silang antara teks dan tabel bergantung pada pembilasan buffer
       kedua kanal dan tidak stabil.

    Isi pesan tetap diuji utuh; yang dilepas hanyalah pola pembungkusan dan
    urutan kanal yang tidak deterministik.
    """
    texts: dict[str, list[str]] = {}
    others: list[dict] = []
    for output in outputs:
        if output.get("output_type") == "stream":
            texts.setdefault(output.get("name", "stdout"), []).extend(
                output.get("text", [])
            )
        else:
            others.append(output)
    streams = [
        {"output_type": "stream", "name": name, "text": "".join(chunks)}
        for name, chunks in sorted(texts.items())
    ]
    return streams + others


def _notebook_cells(path: Path) -> list[str]:
    """Isi notebook per sel, tanpa jejak yang berubah antar proses.

    Tiga hal dinormalkan karena milik proses, bukan hasil pipeline: metadata
    waktu ``iopub.*`` yang ditulis nbconvert, PID kernel pada jalur sementara
    IPython di dalam pesan peringatan, dan pemecahan keluaran ``stream``
    bersebelahan yang bergantung pada pembilasan buffer kernel.
    """
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells: list[str] = []
    for cell in notebook.get("cells", []):
        cell.get("metadata", {}).pop("execution", None)
        for output in cell.get("outputs", []):
            output.get("metadata", {}).pop("execution", None)
        cell["outputs"] = _merge_adjacent_streams(cell.get("outputs", []))
        cells.append(
            IPYKERNEL_PID_PATTERN.sub(
                "ipykernel_<pid>",
                json.dumps(cell, sort_keys=True, ensure_ascii=False),
            )
        )
    return cells


def _first_difference(left: list[str], right: list[str]) -> str:
    """Keterangan ringkas sel pertama yang berbeda antara dua notebook."""
    for index, (first, second) in enumerate(zip(left, right)):
        if first != second:
            source = json.loads(first).get("source", [])
            first_line = "".join(source).splitlines()[0] if source else ""
            return f"sel ke-{index + 1} berbeda: {first_line[:60]}"
    if len(left) != len(right):
        return f"jumlah sel berbeda: {len(left)} vs {len(right)}"
    return "tidak ada sel berbeda"


def _run_notebook(pinned: str) -> None:
    """Mengeksekusi notebook pelatihan dengan waktu pelatihan dipin."""
    environment = os.environ.copy()
    environment[TRAINED_AT_ENV] = pinned
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.timeout=1800",
            str(NOTEBOOK_PATH),
        ],
        cwd=str(PROJECT_ROOT),
        env=environment,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        tail = (result.stderr or result.stdout).strip().splitlines()[-5:]
        raise RuntimeError(
            "Eksekusi notebook gagal: " + " | ".join(tail)
        )


def _run_cli(output_path: Path) -> bytes:
    """Menjalankan CLI prediksi sekali dan mengembalikan isi berkas keluarannya."""
    result = subprocess.run(
        [sys.executable, str(CLI_PATH), "--output", str(output_path)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"CLI keluar dengan kode {result.returncode}: {result.stdout.strip()[-300:]}"
        )
    return output_path.read_bytes()


def _prediction_signature(results) -> list[tuple]:
    """Tanda tangan prediksi pada presisi penuh (``repr`` float)."""
    return [
        (
            repr(result.prediction),
            repr(result.lower_bound),
            repr(result.upper_bound),
            result.method,
            bool(result.clipped),
        )
        for result in results
    ]


def _recommendation_signature(results) -> list[tuple]:
    """Tanda tangan rekomendasi pada presisi penuh (``repr`` float)."""
    return [
        (
            repr(item.predicted_total),
            repr(item.recent_weekly_pace),
            repr(item.deviation_nominal),
            repr(item.deviation_pct),
            item.level,
            item.notes,
        )
        for item in results
    ]


def _run_recommend_cli(output_path: Path) -> bytes:
    """Menjalankan CLI rekomendasi sekali dan mengembalikan isi berkas JSON-nya."""
    result = subprocess.run(
        [sys.executable, str(RECOMMEND_CLI_PATH), "--output", str(output_path)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"CLI rekomendasi keluar dengan kode {result.returncode}: "
            f"{result.stdout.strip()[-300:]}"
        )
    return output_path.read_bytes()


def _inference_checks(artifact: dict, metadata: dict, transactions) -> list[tuple]:
    """Pemeriksaan lapis inferensi: artefak, fitur, prediksi, dan CLI."""
    checks: list[tuple] = []

    checks.append(
        (
            "Artefak model dan metadata tersedia",
            MODEL_PATH.is_file() and METADATA_PATH.is_file(),
            f"{MODEL_PATH.name} {MODEL_PATH.stat().st_size:,} byte, "
            f"{METADATA_PATH.name} {METADATA_PATH.stat().st_size:,} byte",
        )
    )

    trained_artifact = str(artifact["trained_date"])
    trained_metadata = str(metadata["artifact"]["trained_date"])
    checks.append(
        (
            "Timestamp pelatihan konsisten (joblib = metadata)",
            trained_artifact == trained_metadata,
            f"trained_date {trained_artifact}",
        )
    )

    recorded_size = int(metadata["artifact"]["size_bytes"])
    checks.append(
        (
            "Ukuran artefak pada metadata sesuai berkas",
            recorded_size == MODEL_PATH.stat().st_size,
            f"{recorded_size:,} byte",
        )
    )

    # Integritas isi artefak (TAHAP 8): ukuran bisa sama walau isi berbeda, jadi
    # SHA-256 ikut diperiksa agar "berkas yang dimuat = berkas yang dievaluasi".
    recorded_artifact_sha = metadata["artifact"].get("sha256")
    actual_artifact_sha = _sha256(MODEL_PATH)
    checks.append(
        (
            "SHA-256 artefak pada metadata sesuai berkas",
            recorded_artifact_sha == actual_artifact_sha,
            f"sha256 {actual_artifact_sha[:16]}...",
        )
    )

    expected_fingerprint = str(metadata["feature_contract"]["feature_columns_sha256"])
    actual_fingerprint = forecasting.feature_columns_fingerprint(
        artifact["feature_columns"]
    )
    recorded_features = int(metadata["feature_contract"]["n_features"])
    checks.append(
        (
            "Sidik jari kolom fitur stabil",
            expected_fingerprint == actual_fingerprint
            and len(artifact["feature_columns"]) == recorded_features,
            f"{len(artifact['feature_columns'])} fitur, sha256 {actual_fingerprint[:12]}...",
        )
    )

    dataset_hash = _sha256(DATASET_HASH_PATH)
    checks.append(
        (
            "Hash dataset latih pada metadata sesuai berkas",
            str(metadata["artifact"]["dataset_hash"]) == dataset_hash,
            f"sha256 {dataset_hash[:12]}...",
        )
    )

    students = sorted(transactions["student"].unique())

    def build_windows():
        return [
            preprocessing.build_inference_features(transactions, name, None)
            for name in students
        ]

    first_windows = build_windows()
    second_windows = build_windows()
    features_identical = len(first_windows) == len(second_windows) and all(
        left.features.shape == right.features.shape
        and list(left.features.columns) == list(right.features.columns)
        and left.features.to_numpy(dtype="float64").tobytes()
        == right.features.to_numpy(dtype="float64").tobytes()
        for left, right in zip(first_windows, second_windows)
    )
    checks.append(
        (
            "Fitur inferensi identik antar dua pembentukan",
            features_identical,
            f"{len(first_windows)} mahasiswa, {first_windows[0].features.shape[1]} fitur, "
            f"as_of {first_windows[0].as_of:%Y-%m-%d}",
        )
    )

    feature_matrix = pd.concat(
        [window.features for window in first_windows], ignore_index=True
    )
    with warnings.catch_warnings():
        # Bulan kalender di luar rentang latih memang dinolkan oleh
        # OneHotEncoder(handle_unknown="ignore"); CLI sudah melaporkannya.
        warnings.simplefilter("ignore", UserWarning)
        batch_a = forecasting.predict_batch(feature_matrix, artifact)
        batch_b = forecasting.predict_batch(feature_matrix, artifact)
        single = [
            forecasting.predict(window.features, artifact) for window in first_windows
        ]
    checks.append(
        (
            "Prediksi batch identik antar dua pemanggilan",
            _prediction_signature(batch_a) == _prediction_signature(batch_b),
            f"{len(batch_a)} prediksi, mis. {batch_a[0].prediction:.4f}",
        )
    )

    # Satu baris vs banyak baris diprediksi lewat jalur matriks BLAS yang berbeda,
    # sehingga digit terakhir float bisa bergeser (~1e-12). Itu pembulatan numerik,
    # bukan perbedaan logika; yang dituntut di sini kesepakatan sampai 1e-6 nominal.
    deltas = [abs(left.prediction - right.prediction) for left, right in zip(single, batch_a)]
    max_delta = max(deltas) if deltas else 0.0
    checks.append(
        (
            "Jalur predict() setara predict_batch()",
            len(single) == len(batch_a) and max_delta <= 1e-6,
            f"selisih maksimum {max_delta:.2e} nominal (pembulatan BLAS)",
        )
    )

    with tempfile.TemporaryDirectory() as directory:
        first_bytes = _run_cli(Path(directory) / "run_a.csv")
        second_bytes = _run_cli(Path(directory) / "run_b.csv")
    checks.append(
        (
            "Keluaran CLI byte-identik antar dua eksekusi",
            first_bytes == second_bytes,
            f"{len(first_bytes)} byte, sha256 {hashlib.sha256(first_bytes).hexdigest()[:12]}...",
        )
    )

    # --- Lapis rekomendasi: hanya menambah penalaran, jadi harus sama-sama stabil
    student_names = [window.student for window in first_windows]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        recommend_a = recommendation.recommend_batch(
            feature_matrix, artifact, students=student_names
        )
        recommend_b = recommendation.recommend_batch(
            feature_matrix, artifact, students=student_names
        )
    checks.append(
        (
            "Rekomendasi identik antar dua pemanggilan",
            _recommendation_signature(recommend_a)
            == _recommendation_signature(recommend_b),
            f"{len(recommend_a)} rekomendasi, mis. "
            f"{recommend_a[0].predicted_total:.4f} nominal",
        )
    )

    with tempfile.TemporaryDirectory() as directory:
        recommend_first = _run_recommend_cli(Path(directory) / "recommend_a.json")
        recommend_second = _run_recommend_cli(Path(directory) / "recommend_b.json")
    checks.append(
        (
            "JSON rekomendasi CLI byte-identik antar dua eksekusi",
            recommend_first == recommend_second,
            f"{len(recommend_first)} byte, "
            f"sha256 {hashlib.sha256(recommend_first).hexdigest()[:12]}...",
        )
    )

    return checks


def _full_checks(pinned: str) -> list[tuple]:
    """Pemeriksaan lapis pelatihan: dua eksekusi notebook dengan waktu dipin."""
    before_hashes = _artifact_hashes()

    _run_notebook(pinned)
    first_hashes = _artifact_hashes()
    first_notebook = _notebook_cells(NOTEBOOK_PATH)
    _run_notebook(pinned)
    second_hashes = _artifact_hashes()
    second_notebook = _notebook_cells(NOTEBOOK_PATH)

    differing = [
        name for name, digest in first_hashes.items() if before_hashes.get(name) != digest
    ]
    checks = [
        (
            "Artefak dapat direproduksi dari timestamp tercatat",
            not differing,
            f"{len(BUILD_ARTIFACTS)} artefak byte-identik"
            if not differing
            else "berbeda: " + ", ".join(differing),
        )
    ]

    unstable = [
        name for name, digest in second_hashes.items() if first_hashes.get(name) != digest
    ]
    checks.append(
        (
            "Dua eksekusi berturut-turut byte-identik",
            not unstable,
            f"{len(BUILD_ARTIFACTS)} artefak sama"
            if not unstable
            else "berbeda: " + ", ".join(unstable),
        )
    )

    same_notebook = second_notebook == first_notebook
    checks.append(
        (
            "Notebook identik setelah jejak proses dinormalkan",
            same_notebook,
            "semua sel dan keluaran sama"
            if same_notebook
            else _first_difference(first_notebook, second_notebook),
        )
    )

    return checks


def main() -> int:
    """Menjalankan seluruh pemeriksaan determinisme."""
    parser = argparse.ArgumentParser(
        description=(
            "Memeriksa determinisme pipeline forecasting: lapis inferensi selalu, "
            "lapis pelatihan bila --full."
        )
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help=(
            "Eksekusi notebook pelatihan dua kali dengan FINMIND_TRAINED_AT dipin "
            "ke nilai pada metadata, lalu bandingkan artefak byte-per-byte."
        ),
    )
    args = parser.parse_args()

    artifact = forecasting.load_artifact(MODEL_PATH)
    metadata = forecasting.load_metadata(METADATA_PATH)
    transactions = preprocessing.load_transactions(RAW_PATH)

    checks = _inference_checks(artifact, metadata, transactions)
    if args.full:
        pinned = str(metadata["artifact"]["trained_date"])
        print(
            f"Mode --full: mengeksekusi notebook 2x dengan "
            f"{TRAINED_AT_ENV}={pinned} ..."
        )
        checks.extend(_full_checks(pinned))

    print("=" * 90)
    print("VERIFIKASI DETERMINISME PIPELINE FORECASTING")
    print("=" * 90)
    width = max(len(name) for name, _, _ in checks)
    for name, passed, detail in checks:
        status = "LULUS" if passed else "GAGAL"
        print(f"[{status:5s}] {name:<{width}}  {detail}")

    failed = [name for name, passed, _ in checks if not passed]
    print("-" * 90)
    print(f"Total pemeriksaan : {len(checks)}")
    print(f"Lulus             : {len(checks) - len(failed)}")
    print(f"Gagal             : {len(failed)}")
    print(
        "Mode              : "
        + ("lengkap (inferensi + pelatihan)" if args.full else "cepat (inferensi saja)")
    )
    if failed:
        print("Gagal pada        : " + ", ".join(failed))
        return 1
    print(
        "Seluruh pemeriksaan lulus: pipeline deterministik pada input dan "
        "konfigurasi yang sama."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

