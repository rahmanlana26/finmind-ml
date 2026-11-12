"""Memuat artefak model forecasting dan menghasilkan prediksi total 7 hari.

Modul ini **tidak** melakukan praproses. Fitur disiapkan oleh
:mod:`finmind_ml.preprocessing` agar urutan dan aturan fitur selalu sama dengan
saat training; modul ini hanya memastikan kesesuaian kontrak, menjalankan model,
dan memvalidasi keluarannya.

Dua metode prediksi yang didukung:

- ``ml`` — model Machine Learning terpilih (default), dibaca dari artefak.
- ``baseline_global_mean`` — rata-rata target data latih, dibaca dari artefak
  (bukan ditulis manual di kode). Baseline ini sengaja dipilih sebagai
  pembanding karena tidak bergantung identitas sehingga tetap dapat melayani
  pengguna baru. Baseline *student mean* tidak disediakan: nilainya ``NaN``
  untuk mahasiswa yang tidak ada pada data latih.

Interval yang dilaporkan bukan interval statistik, melainkan **toleransi
operasional** ``1,5 x MAE`` — aturan yang sama dengan laporan evaluasi, sehingga
angka pada API, laporan, dan skrip terminal tidak pernah berbeda.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import preprocessing

#: Versi modul inferensi.
FORECASTING_VERSION = "1.0.0"

METHOD_ML = "ml"
METHOD_BASELINE_GLOBAL_MEAN = "baseline_global_mean"
SUPPORTED_METHODS = (METHOD_ML, METHOD_BASELINE_GLOBAL_MEAN)

#: Label baseline global pada tabel perbandingan model.
BASELINE_GLOBAL_MEAN_LABEL = "Baseline (Global Train Mean)"

#: Toleransi operasional: 1,5 x MAE data uji (bukan kuantil sebaran residual).
TOLERANCE_MAE_MULTIPLIER = 1.5

REQUIRED_ARTIFACT_KEYS = (
    "model_name",
    "pipeline",
    "feature_columns",
    "numeric_columns",
    "categorical_columns",
    "target_column",
    "test_metrics",
    "baseline_reference",
    "baseline_global_train_mean",
    "status",
    "usage_warning",
)

REQUIRED_METADATA_SECTIONS = (
    "artifact",
    "feature_contract",
    "preprocessing",
    "training",
    "selection",
    "prediction",
)


class ModelArtifactError(RuntimeError):
    """Artefak model atau metadata tidak sesuai dengan kontrak fitur modul."""


class PredictionError(ValueError):
    """Fitur masukan atau keluaran model tidak valid."""


def feature_columns_fingerprint(columns) -> str:
    """Sidik jari urutan kolom fitur (SHA-256, dipisah baris baru).

    Dipakai untuk memastikan urutan fitur pada artefak/metadata tidak berubah
    tanpa terdeteksi. Ekspresi yang sama ditulis pada sel penyimpanan notebook.
    """
    return hashlib.sha256("\n".join(str(column) for column in columns).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ForecastResult:
    """Hasil satu prediksi total pengeluaran tujuh hari.

    Attributes:
        prediction: Perkiraan total pengeluaran ``horizon_days`` hari ke depan.
        method: ``ml`` atau ``baseline_global_mean``.
        model_name: Nama model/baseline yang menghasilkan angka ini.
        horizon_days: Panjang horizon prediksi (hari).
        target_column: Nama kolom target yang dipelajari model.
        lower_bound: ``max(0, prediction - tolerance)``.
        upper_bound: ``prediction + tolerance``.
        tolerance: Toleransi operasional (``1,5 x MAE`` data uji).
        model_status: Status kelayakan artefak hasil evaluasi notebook.
        usage_warning: Peringatan penyajian yang wajib ikut ditampilkan.
        clipped: ``True`` bila prediksi mentah negatif dan dipangkas ke nol.
    """

    prediction: float
    method: str
    model_name: str
    horizon_days: int
    target_column: str
    lower_bound: float
    upper_bound: float
    tolerance: float
    model_status: str
    usage_warning: str
    clipped: bool = False

    def as_dict(self) -> dict:
        """Bentuk siap-JSON/siap-CSV dengan urutan kunci tetap."""
        return {
            "predicted_total_expense_7d": round(self.prediction, 2),
            "method": self.method,
            "model_name": self.model_name,
            "horizon_days": self.horizon_days,
            "lower_bound": round(self.lower_bound, 2),
            "upper_bound": round(self.upper_bound, 2),
            "tolerance": round(self.tolerance, 2),
            "model_status": self.model_status,
            "clipped": self.clipped,
            "usage_warning": self.usage_warning,
        }


# =============================================================================
# Pemuatan artefak dan metadata
# =============================================================================
def _check_feature_contract(columns, source: str) -> list[str]:
    """Memastikan daftar kolom fitur sama nama **dan** sama urutannya dengan modul."""
    expected = list(preprocessing.FEATURE_COLUMNS)
    actual = [str(column) for column in columns]

    if actual == expected:
        return actual

    missing = [column for column in expected if column not in actual]
    extra = [column for column in actual if column not in expected]
    detail = []
    if missing:
        detail.append(f"hilang: {', '.join(missing)}")
    if extra:
        detail.append(f"tidak dikenal: {', '.join(extra)}")
    if not detail:
        detail.append(
            "nama kolom sama tetapi urutannya berbeda "
            f"(artefak: {actual[0]}..{actual[-1]}, "
            f"modul: {expected[0]}..{expected[-1]})"
        )
    raise ModelArtifactError(
        f"Kontrak fitur {source} tidak sesuai dengan "
        f"finmind_ml.preprocessing (versi {preprocessing.PREPROCESSING_VERSION}): "
        + "; ".join(detail)
        + ". Latih ulang model atau samakan versi praproses."
    )


def load_artifact(path: Path | str) -> dict:
    """Memuat ``expense_forecaster.joblib`` dan memeriksa kelengkapan kontraknya.

    Raises:
        ModelArtifactError: bila berkas tidak ada, bukan payload yang diharapkan,
            kolom wajib tidak lengkap, atau kontrak fitur berbeda dengan modul.
    """
    resolved = Path(path)
    if not resolved.is_file():
        raise ModelArtifactError(
            f"Artefak model tidak ditemukan: {resolved}. "
            "Jalankan notebook 02_train_evaluate_forecaster.ipynb terlebih dahulu."
        )

    try:
        artifact = joblib.load(resolved)
    except Exception as error:  # noqa: BLE001 - dibungkus agar pesannya jelas
        raise ModelArtifactError(
            f"Artefak model gagal dibaca ({resolved.name}): {error}"
        ) from error

    if not isinstance(artifact, dict):
        raise ModelArtifactError(
            f"Artefak model harus berupa dict, diterima {type(artifact).__name__}."
        )

    missing_keys = [key for key in REQUIRED_ARTIFACT_KEYS if key not in artifact]
    if missing_keys:
        raise ModelArtifactError(
            f"Artefak model kehilangan kunci: {', '.join(missing_keys)}. "
            "Latih ulang model dengan notebook terbaru."
        )

    feature_columns = _check_feature_contract(
        artifact["feature_columns"], f"artefak {resolved.name}"
    )

    declared = [str(column) for column in artifact["numeric_columns"]] + [
        str(column) for column in artifact["categorical_columns"]
    ]
    if declared != feature_columns:
        raise ModelArtifactError(
            "Daftar numeric_columns + categorical_columns pada artefak tidak sama "
            "dengan feature_columns."
        )

    if "student" in feature_columns:
        raise ModelArtifactError(
            "Artefak model masih memakai kolom identitas 'student'; "
            "model seperti ini tidak dapat melayani pengguna baru."
        )

    if artifact["target_column"] != preprocessing.TARGET_COLUMN:
        raise ModelArtifactError(
            f"Kolom target artefak '{artifact['target_column']}' tidak sesuai dengan "
            f"modul '{preprocessing.TARGET_COLUMN}'."
        )

    return artifact


def load_metadata(path: Path | str) -> dict:
    """Memuat ``forecast_metadata.json`` dan memeriksa kesesuaiannya dengan modul.

    Raises:
        ModelArtifactError: bila berkas tidak ada, bagian wajib tidak lengkap,
            sidik jari kolom fitur berbeda, atau versi praproses tidak sama.
    """
    resolved = Path(path)
    if not resolved.is_file():
        raise ModelArtifactError(f"Metadata model tidak ditemukan: {resolved}")

    try:
        metadata = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ModelArtifactError(
            f"Metadata model bukan JSON yang valid ({resolved.name}): {error}"
        ) from error

    if not isinstance(metadata, dict):
        raise ModelArtifactError("Metadata model harus berupa objek JSON.")

    missing_sections = [
        section for section in REQUIRED_METADATA_SECTIONS if section not in metadata
    ]
    if missing_sections:
        raise ModelArtifactError(
            f"Metadata model kehilangan bagian: {', '.join(missing_sections)}."
        )

    contract = metadata["feature_contract"]
    feature_columns = _check_feature_contract(
        contract.get("feature_columns", []), f"metadata {resolved.name}"
    )

    expected_fingerprint = feature_columns_fingerprint(feature_columns)
    if contract.get("feature_columns_sha256") != expected_fingerprint:
        raise ModelArtifactError(
            "Sidik jari feature_columns pada metadata tidak cocok dengan isinya. "
            "Metadata kemungkinan disunting manual."
        )

    metadata_version = str(metadata["preprocessing"].get("version", ""))
    if metadata_version != preprocessing.PREPROCESSING_VERSION:
        raise ModelArtifactError(
            f"Versi praproses metadata '{metadata_version}' berbeda dengan modul "
            f"'{preprocessing.PREPROCESSING_VERSION}'. Latih ulang artefak model "
            "agar fitur yang dipakai konsisten."
        )

    metadata_history = int(metadata["preprocessing"].get("min_history_days", -1))
    if metadata_history != preprocessing.MIN_HISTORY_DAYS:
        raise ModelArtifactError(
            f"Batas histori metadata {metadata_history} hari berbeda dengan modul "
            f"{preprocessing.MIN_HISTORY_DAYS} hari."
        )

    return metadata


# =============================================================================
# Inferensi
# =============================================================================
def validate_feature_frame(frame: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Menyusun ulang kolom sesuai urutan artefak dan memeriksa tipenya.

    Urutan fitur tidak bergantung pada disiplin pemanggil: frame apa pun diproyeksi
    ulang memakai ``artifact["feature_columns"]``. Kolom identitas seperti
    ``student`` otomatis terabaikan karena tidak ada pada kontrak fitur.

    Raises:
        PredictionError: bila input bukan DataFrame, tidak ada baris, kolom wajib
            hilang, atau ada nilai yang tidak dapat dibaca sebagai angka.
    """
    if not isinstance(frame, pd.DataFrame):
        raise PredictionError(
            f"Fitur harus berupa pandas.DataFrame, diterima {type(frame).__name__}."
        )

    expected = list(artifact["feature_columns"])
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise PredictionError(
            "Kolom fitur wajib tidak ditemukan: "
            f"{', '.join(missing)}. Gunakan "
            "finmind_ml.preprocessing.build_inference_features untuk menyiapkannya."
        )

    ordered = frame.loc[:, expected].copy()
    if ordered.empty:
        raise PredictionError("Tabel fitur tidak memiliki baris untuk diprediksi.")

    for column in artifact["numeric_columns"]:
        if not pd.api.types.is_numeric_dtype(ordered[column]):
            converted = pd.to_numeric(ordered[column], errors="coerce")
            if converted.isna().any():
                raise PredictionError(
                    f"Kolom numerik '{column}' memuat nilai yang bukan angka."
                )
            ordered[column] = converted.astype("float64")

    for column in artifact["categorical_columns"]:
        values = ordered[column]
        if not pd.api.types.is_integer_dtype(values):
            converted = pd.to_numeric(values, errors="coerce")
            if converted.isna().any():
                raise PredictionError(
                    f"Kolom kategorikal '{column}' memuat nilai yang bukan bilangan bulat."
                )
            ordered[column] = converted.round().astype("int64")

    return ordered


def _tolerance_nominal(artifact: dict) -> float:
    """Toleransi operasional dari MAE data uji yang tersimpan di artefak."""
    return TOLERANCE_MAE_MULTIPLIER * float(artifact["test_metrics"]["mae"])


def predict_batch(
    features: pd.DataFrame,
    artifact: dict,
    method: str = METHOD_ML,
) -> list[ForecastResult]:
    """Menghasilkan prediksi untuk setiap baris fitur yang diberikan.

    Args:
        features: Tabel fitur (satu baris per pengguna/tanggal).
        artifact: Payload hasil :func:`load_artifact`.
        method: ``ml`` (default) atau ``baseline_global_mean``.

    Returns:
        Daftar :class:`ForecastResult` dengan urutan sama seperti baris masukan.

    Raises:
        PredictionError: bila metode tidak dikenal, bentuk keluaran model tidak
            sesuai jumlah baris, atau terdapat nilai bukan bilangan hingga.
    """
    if method not in SUPPORTED_METHODS:
        raise PredictionError(
            f"Metode '{method}' tidak dikenal. Pilihan: {', '.join(SUPPORTED_METHODS)}."
        )

    ordered = validate_feature_frame(features, artifact)

    if method == METHOD_ML:
        raw = artifact["pipeline"].predict(ordered)
        model_name = str(artifact["model_name"])
    else:
        raw = np.full(len(ordered), float(artifact["baseline_global_train_mean"]))
        model_name = BASELINE_GLOBAL_MEAN_LABEL

    values = np.asarray(raw, dtype="float64").reshape(-1)
    if values.size != len(ordered):
        raise PredictionError(
            f"Model mengembalikan {values.size} prediksi untuk {len(ordered)} baris fitur."
        )
    if not np.isfinite(values).all():
        raise PredictionError(
            "Model menghasilkan nilai bukan bilangan hingga (NaN/inf); prediksi dibatalkan."
        )

    clipped_mask = values < 0
    values = np.clip(values, 0.0, None)

    tolerance = _tolerance_nominal(artifact)
    results = []
    for value, was_clipped in zip(values, clipped_mask):
        prediction = float(value)
        results.append(
            ForecastResult(
                prediction=prediction,
                method=method,
                model_name=model_name,
                horizon_days=preprocessing.HORIZON_DAYS,
                target_column=str(artifact["target_column"]),
                lower_bound=max(0.0, prediction - tolerance),
                upper_bound=prediction + tolerance,
                tolerance=tolerance,
                model_status=str(artifact["status"]),
                usage_warning=str(artifact["usage_warning"]),
                clipped=bool(was_clipped),
            )
        )
    return results


def predict(
    features: pd.DataFrame,
    artifact: dict,
    method: str = METHOD_ML,
) -> ForecastResult:
    """Prediksi satu baris fitur; melempar error bila jumlah baris bukan satu."""
    if len(features) != 1:
        raise PredictionError(
            f"predict() memerlukan tepat 1 baris fitur, diterima {len(features)}. "
            "Gunakan predict_batch() untuk banyak baris."
        )
    return predict_batch(features, artifact, method=method)[0]


def describe_artifact(artifact: dict) -> dict:
    """Ringkasan artefak untuk dicetak sebelum/sesudah prediksi."""
    baseline = artifact["baseline_reference"]
    metrics = artifact["test_metrics"]
    return {
        "model_name": str(artifact["model_name"]),
        "n_features": len(artifact["feature_columns"]),
        "target_column": str(artifact["target_column"]),
        "dataset_hash": str(artifact.get("dataset_hash", ""))[:12],
        "n_train": artifact.get("n_train"),
        "n_test": artifact.get("n_test"),
        "split_date": artifact.get("split_date"),
        "test_start": artifact.get("test_start"),
        "purge_days": artifact.get("purge_days"),
        "test_mae": metrics.get("mae"),
        "test_rmse": metrics.get("rmse"),
        "test_wape_pct": metrics.get("wape_pct"),
        "best_baseline": baseline.get("model_name"),
        "best_baseline_rmse": baseline.get("test_rmse"),
        "ml_beats_baseline": artifact.get("ml_beats_baseline"),
        "baseline_global_train_mean": artifact.get("baseline_global_train_mean"),
        "tolerance_nominal": round(_tolerance_nominal(artifact), 2),
        "status": str(artifact["status"]),
        "usage_warning": str(artifact["usage_warning"]),
    }
