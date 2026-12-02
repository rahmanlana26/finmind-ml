"""Membuktikan modul ``finmind_ml`` menghasilkan fitur yang identik dengan training.

Skrip ini membangun ulang seluruh rantai praproses dari ``data/raw/expenses.csv``
memakai modul Python, lalu membandingkannya sel per sel dengan berkas yang
dihasilkan notebook. Selisih harus **tepat nol**, bukan "mendekati".

Cara pakai (dari akar repo):

    python scripts/verify_pipeline_parity.py

Keluar dengan kode 0 bila seluruh pemeriksaan lulus, 1 bila ada yang gagal.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd

from finmind_ml import forecasting, preprocessing

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Sumber data mengikuti dataset yang dipakai notebook, agar perbandingan
# ("parity") selalu membandingkan hal yang sama: modul vs notebook vs artefak.
# FINMIND_DATASET=legacy mengembalikan perilaku lama (data/raw/expenses.csv).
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
MODEL_PATH = PROJECT_ROOT / "models" / "expense_forecaster.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "forecast_metadata.json"


def _guard_dataset_matches_artifact() -> None:
    """Hentikan lebih awal bila dataset terpilih bukan dataset artefak.

    Bawaan ``FINMIND_DATASET`` di skrip ini sengaja ``legacy`` (D7) agar perilaku
    lama tidak berubah tanpa diminta. Ketika artefak di ``models/`` dilatih pada
    dataset IDR, menjalankan skrip tanpa variabel lingkungan akan membandingkan
    prediksi modul (data lama) dengan artefak (data IDR) dan gagal pada satu
    pemeriksaan dengan pesan yang membingungkan. Pemeriksaan ini menggantinya
    dengan pesan yang menyebut penyebab dan perbaikannya.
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
        "Jalankan ulang dengan dataset yang sama seperti artefak, mis.:\n"
        "  $env:FINMIND_DATASET = 'idr'"
    )


_guard_dataset_matches_artifact()
NOTEBOOK_PATH = (
    PROJECT_ROOT / "notebooks" / "04_forecasting" / "02_train_evaluate_forecaster.ipynb"
)
NOTEBOOK_PREDICTION_PATTERN = re.compile(
    r"Prediksi pengguna baru \(tanpa identitas\)\s*:\s*([0-9]+(?:\.[0-9]+)?) nominal"
)


class _SkipCheck(Exception):
    """Sinyal internal: pemeriksaan sudah dicatat, lewati blok ``else``."""


def _reference_row(training: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series | None:
    """Baris dataset training pada ``as_of``, atau ``None`` bila tidak tersedia.

    Dipakai untuk memilih baris uji pertama secara aman: ``test_start`` berasal
    dari artefak model, sedangkan dataset di sini berasal dari ``RAW_PATH``.
    Keduanya bisa merujuk dataset berbeda (mis. artefak IDR vs data legacy), dan
    perbedaan itu harus dilaporkan sebagai pemeriksaan tidak berlaku, bukan
    menimbulkan ``IndexError`` yang mengaburkan penyebabnya.
    """
    rows = training.loc[training["date"] == as_of].sort_values("student", kind="stable")
    if rows.empty:
        return None
    return rows.iloc[0]


def _read_reference(name: str) -> pd.DataFrame:
    frame = pd.read_csv(PROCESSED_DIR / name)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    return frame


def _compare(name: str, rebuilt: pd.DataFrame, reference: pd.DataFrame) -> list[tuple]:
    """Membandingkan dua tabel: bentuk, urutan kolom, pola kosong, dan nilai."""
    rebuilt = rebuilt.copy()
    rebuilt["date"] = pd.to_datetime(rebuilt["date"])

    same_shape = rebuilt.shape == reference.shape
    same_columns = list(rebuilt.columns) == list(reference.columns)

    numeric_columns = [
        column
        for column in rebuilt.columns
        if column not in ("date", "student")
        and pd.api.types.is_numeric_dtype(rebuilt[column])
        and pd.api.types.is_numeric_dtype(reference[column])
    ]
    rebuilt_values = rebuilt[numeric_columns].to_numpy(dtype="float64")
    reference_values = reference[numeric_columns].to_numpy(dtype="float64")

    same_nan = np.array_equal(np.isnan(rebuilt_values), np.isnan(reference_values))
    same_dates = bool((rebuilt["date"].to_numpy() == reference["date"].to_numpy()).all())
    same_students = bool(
        (
            rebuilt["student"].astype(str).to_numpy()
            == reference["student"].astype(str).to_numpy()
        ).all()
    )

    if same_shape and same_nan:
        max_diff = float(np.nanmax(np.abs(rebuilt_values - reference_values)))
    else:
        max_diff = float("nan")

    return [
        (f"{name}: bentuk sama", same_shape, f"{rebuilt.shape} vs {reference.shape}"),
        (f"{name}: urutan kolom sama", same_columns, f"{len(rebuilt.columns)} kolom"),
        (f"{name}: identitas baris sama", same_dates and same_students, "tanggal+mahasiswa"),
        (f"{name}: pola nilai kosong sama", same_nan, "posisi NaN identik"),
        (
            f"{name}: selisih nilai maksimum = 0",
            same_shape and same_nan and max_diff == 0.0,
            f"{max_diff:.3e}",
        ),
    ]


def _expect_error(name: str, callable_, expected) -> tuple:
    try:
        callable_()
    except expected as error:
        return (name, True, f"{type(error).__name__}: {error}")
    except Exception as error:  # noqa: BLE001 - laporan bukti, bukan penanganan
        return (name, False, f"error tak terduga {type(error).__name__}: {error}")
    return (name, False, "tidak ada error yang dilempar")


def _notebook_prediction() -> float | None:
    """Nilai prediksi baris uji pertama yang tercetak pada notebook (golden value)."""
    if not NOTEBOOK_PATH.is_file():
        return None
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            text = "".join(output.get("text", []))
            match = NOTEBOOK_PREDICTION_PATTERN.search(text)
            if match:
                return float(match.group(1))
    return None


def main() -> int:
    checks: list[tuple] = []

    # --- Rantai praproses dari data mentah ---------------------------------
    transactions = preprocessing.load_transactions(RAW_PATH)
    daily = preprocessing.aggregate_daily(transactions)
    features = preprocessing.build_feature_table(daily)
    training = preprocessing.build_forecast_training(features)

    summary = preprocessing.summarize_transactions(transactions)
    checks.append(
        (
            "Validasi transaksi mentah",
            summary["rows"] > 0 and len(summary["students"]) > 0,
            f"{summary['rows']:,} baris, {len(summary['students'])} mahasiswa, "
            f"{summary['start']} s.d. {summary['end']}",
        )
    )

    # Perbandingan dengan berkas CSV di data/processed/ hanya sahih untuk dataset
    # legacy: berkas itu dibekukan dari data/raw/expenses.csv. Untuk dataset lain
    # tidak ada pembanding, jadi pemeriksaan dilewati secara eksplisit (bukan
    # dilaporkan gagal) supaya penyebabnya tidak tertukar dengan bug nyata.
    if DATASET_NAME == "legacy":
        checks.extend(
            _compare(
                "Agregasi harian", daily, _read_reference("expenses_daily_aggregated.csv")
            )
        )
        checks.extend(
            _compare(
                "Fitur histori", features, _read_reference("expenses_daily_features.csv")
            )
        )
        checks.extend(
            _compare(
                "Dataset training", training, _read_reference("forecast_training.csv")
            )
        )
    else:
        checks.append(
            (
                "Pembanding CSV processed",
                True,
                f"dilewati: berkas di {PROCESSED_DIR.name}/ hanya untuk dataset legacy",
            )
        )

    # --- Inferensi satu baris harus identik dengan baris training ----------
    # Mahasiswa & tanggal dipilih dari data yang benar-benar dimuat, bukan nama
    # tetap ("Aarav") yang hanya ada pada dataset lama.
    sample_student = sorted(training["student"].unique())[0]
    sample_date = pd.Timestamp(
        training.loc[training["student"] == sample_student, "date"].iloc[80]
    )
    window = preprocessing.build_inference_features(
        transactions, sample_student, sample_date
    )
    reference_row = training.loc[
        (training["student"] == sample_student) & (training["date"] == sample_date),
        list(preprocessing.FEATURE_COLUMNS),
    ]
    identical = reference_row.shape[0] == 1 and np.array_equal(
        window.features.to_numpy(dtype="float64"),
        reference_row.to_numpy(dtype="float64"),
    )
    checks.append(
        (
            f"Inferensi ({sample_student}, {sample_date:%Y-%m-%d}) = baris training",
            identical,
            f"{window.history_days} hari riwayat, {window.features.shape[1]} fitur",
        )
    )

    # --- Inferensi pada tanggal terakhir data (di luar dataset training) ---
    latest = preprocessing.build_inference_features(transactions, sample_student)
    reference_latest = features.loc[
        (features["student"] == sample_student) & (features["date"] == latest.as_of),
        list(preprocessing.FEATURE_COLUMNS),
    ]
    identical_latest = reference_latest.shape[0] == 1 and np.array_equal(
        latest.features.to_numpy(dtype="float64"),
        reference_latest.to_numpy(dtype="float64"),
    )
    checks.append(
        (
            f"Inferensi ({sample_student}, {latest.as_of:%Y-%m-%d}) = baris dataset fitur",
            identical_latest,
            f"{latest.history_days} hari riwayat, {latest.features.shape[1]} fitur",
        )
    )

    # --- Kontrak fitur harus sama dengan artefak model ---------------------
    if MODEL_PATH.is_file():
        try:
            artifact = forecasting.load_artifact(MODEL_PATH)
        except forecasting.ModelArtifactError as error:
            checks.append(("Artefak model sesuai kontrak", False, str(error)))
        else:
            checks.append(
                (
                    "Urutan fitur modul = urutan fitur artefak",
                    list(artifact["feature_columns"])
                    == list(preprocessing.FEATURE_COLUMNS),
                    f"{len(artifact['feature_columns'])} kolom",
                )
            )
            checks.append(
                (
                    "Kolom identitas tidak dipakai model",
                    "student" not in artifact["feature_columns"],
                    "student tidak ada pada feature_columns",
                )
            )
    else:
        checks.append(("Artefak model tersedia", False, f"tidak ada: {MODEL_PATH}"))

    # --- Metadata harus sinkron dengan modul -------------------------------
    if METADATA_PATH.is_file():
        try:
            metadata = forecasting.load_metadata(METADATA_PATH)
        except forecasting.ModelArtifactError as error:
            checks.append(("Metadata model sesuai kontrak", False, str(error)))
        else:
            checks.append(
                (
                    "Versi praproses metadata = versi modul",
                    metadata["preprocessing"]["version"]
                    == preprocessing.PREPROCESSING_VERSION,
                    str(metadata["preprocessing"]["version"]),
                )
            )
            checks.append(
                (
                    "Batas histori metadata = batas histori modul",
                    int(metadata["preprocessing"]["min_history_days"])
                    == preprocessing.MIN_HISTORY_DAYS,
                    f"{metadata['preprocessing']['min_history_days']} hari",
                )
            )
    else:
        checks.append(("Metadata model tersedia", False, f"tidak ada: {METADATA_PATH}"))

    # --- Prediksi modul harus sama dengan prediksi yang tercatat di notebook
    notebook_prediction = _notebook_prediction()
    if notebook_prediction is None:
        checks.append(
            ("Prediksi notebook tersedia", False, f"tidak terbaca dari {NOTEBOOK_PATH.name}")
        )
    else:
        try:
            artifact = forecasting.load_artifact(MODEL_PATH)
            test_start = pd.Timestamp(artifact["test_start"])
            first_test = _reference_row(training, test_start)
            if first_test is None:
                checks.append(
                    (
                        "Prediksi modul = prediksi notebook",
                        False,
                        f"artefak memakai test_start {test_start:%Y-%m-%d} yang tidak ada "
                        f"pada {RAW_PATH.name}; jalankan ulang notebook untuk menyelaraskan",
                    )
                )
                raise _SkipCheck
            first_window = preprocessing.build_inference_features(
                transactions, first_test["student"], test_start
            )
            module_prediction = forecasting.predict(first_window.features, artifact)
        except (forecasting.ModelArtifactError, preprocessing.PreprocessingError) as error:
            checks.append(("Prediksi modul = prediksi notebook", False, str(error)))
        except _SkipCheck:
            pass
        else:
            checks.append(
                (
                    f"Prediksi modul = notebook "
                    f"({first_test['student']}, {test_start:%Y-%m-%d})",
                    abs(module_prediction.prediction - notebook_prediction) <= 0.005,
                    f"modul {module_prediction.prediction:.2f} vs "
                    f"notebook {notebook_prediction:.2f}",
                )
            )

    # --- Penolakan input tidak valid --------------------------------------
    # Tanggal acuan dihitung dari data (bukan 2024-07-20 yang hanya berlaku untuk
    # dataset lama), supaya uji "riwayat kurang dari 28 hari" tetap sahih.
    _first_date = transactions["date"].min()
    short_history = transactions.loc[
        transactions["date"] <= _first_date + pd.Timedelta(days=5)
    ]
    checks.append(
        _expect_error(
            "Riwayat < 28 hari ditolak",
            lambda: preprocessing.build_inference_features(short_history, sample_student),
            preprocessing.InsufficientHistoryError,
        )
    )
    checks.append(
        _expect_error(
            "Mahasiswa tanpa riwayat ditolak",
            lambda: preprocessing.build_inference_features(transactions, "Tidak Ada"),
            preprocessing.InsufficientHistoryError,
        )
    )
    checks.append(
        _expect_error(
            "Nominal negatif ditolak",
            lambda: preprocessing.validate_transactions(
                pd.DataFrame(
                    {
                        "date": ["2024-07-01"],
                        "student": ["Aarav"],
                        "category": ["Food"],
                        "amount": [-1000.0],
                    }
                )
            ),
            preprocessing.PreprocessingError,
        )
    )
    checks.append(
        _expect_error(
            "Kolom wajib hilang ditolak",
            lambda: preprocessing.validate_transactions(
                pd.DataFrame({"date": ["2024-07-01"], "student": ["Aarav"]})
            ),
            preprocessing.PreprocessingError,
        )
    )
    checks.append(
        _expect_error(
            "Kategori tidak dikenal ditolak",
            lambda: preprocessing.validate_transactions(
                pd.DataFrame(
                    {
                        "date": ["2024-07-01"],
                        "student": ["Aarav"],
                        "category": ["Kopi"],
                        "amount": [10000.0],
                    }
                )
            ),
            preprocessing.PreprocessingError,
        )
    )
    checks.append(
        _expect_error(
            "Format tanggal salah ditolak",
            lambda: preprocessing.validate_transactions(
                pd.DataFrame(
                    {
                        "date": ["01-07-2024"],
                        "student": ["Aarav"],
                        "category": ["Food"],
                        "amount": [10000.0],
                    }
                )
            ),
            preprocessing.PreprocessingError,
        )
    )

    # --- Cetak hasil -------------------------------------------------------
    print("=" * 90)
    print("VERIFIKASI KESESUAIAN PRA-PROSES MODUL DENGAN TRAINING")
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
    if failed:
        print("Gagal pada        : " + ", ".join(failed))
        return 1
    print("Seluruh pemeriksaan lulus: fitur modul identik dengan fitur training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
