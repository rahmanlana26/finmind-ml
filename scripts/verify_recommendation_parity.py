"""Membuktikan modul rekomendasi konsisten dengan modul forecasting dan CLI.

Skrip ini memeriksa tiga hal yang mudah rusak tanpa terlihat:

1. **Konsistensi internal** — proyeksi, batas, laju 28 hari, deviasi, dan
   klasifikasi pada :mod:`finmind_ml.recommendation` benar-benar berasal dari
   :mod:`finmind_ml.forecasting` dan dari kolom ``expense_sum_28d``, bukan dari
   angka yang ditulis ulang.
2. **Konsistensi modul = CLI** — ``scripts/recommend.py`` menulis JSON dengan angka
   yang sama seperti pemanggilan modul langsung.
3. **Batas keputusan D3** — keluaran tidak memuat saran tindakan, dan peringatan
   penyajian serta status kelayakan artefak selalu ikut terbawa.

Cara pakai (dari akar repo):

    python scripts/verify_recommendation_parity.py

Keluar dengan kode 0 bila seluruh pemeriksaan lulus, 1 bila ada yang gagal.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd

from finmind_ml import forecasting, preprocessing, recommendation

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "expenses.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "expense_forecaster.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "forecast_metadata.json"
CLI_PATH = PROJECT_ROOT / "scripts" / "recommend.py"

#: Toleransi pembanding float. Jalur batch vs satu baris dapat berselisih sekitar
#: 1e-12 nominal karena jalur matriks BLAS; jauh di bawah presisi tampilan 0,01.
FLOAT_TOLERANCE = 1e-9

#: Kata yang menandakan saran tindakan. Keputusan D3 melarangnya karena tidak ada
#: dasar normatif pada data 5 mahasiswa / 6 bulan.
FORBIDDEN_ACTION_WORDS = (
    "kurangi",
    "hemat",
    "batasi",
    "turunkan",
    "tingkatkan",
    "alokasikan",
    "pangkas",
    "disarankan",
    "seharusnya",
    "jangan",
)

REQUIRED_ENTRY_KEYS = (
    "student",
    "as_of",
    "window_start",
    "window_end",
    "horizon_days",
    "method",
    "model_name",
    "predicted_total_expense_7d",
    "lower_bound",
    "upper_bound",
    "tolerance",
    "recent_window_days",
    "recent_weekly_pace",
    "deviation_nominal",
    "deviation_pct",
    "level",
    "model_status",
    "usage_warning",
    "clipped",
    "notes",
)


def _expect_error(name: str, callable_, expected) -> tuple:
    """Memeriksa bahwa satu pemanggilan melempar tipe error yang diharapkan."""
    try:
        callable_()
    except expected as error:
        return (name, True, f"{type(error).__name__}: {error}")
    except Exception as error:  # noqa: BLE001 - error tak terduga juga kegagalan
        return (name, False, f"error tak terduga {type(error).__name__}: {error}")
    return (name, False, "tidak melempar error")


def _max_abs_diff(left, right) -> float:
    """Selisih absolut terbesar antara dua deret angka."""
    left_array = np.asarray(list(left), dtype="float64")
    right_array = np.asarray(list(right), dtype="float64")
    if left_array.size == 0 or right_array.size == 0:
        return float("nan")
    return float(np.max(np.abs(left_array - right_array)))


def _expected_level(deviation: float, tolerance: float) -> str:
    """Implementasi ulang aturan klasifikasi, ditulis terpisah dari modul.

    Sengaja tidak memanggil fungsi privat modul: bila aturannya berubah tanpa
    sengaja, pemeriksaan ini harus ikut gagal.
    """
    if abs(deviation) <= tolerance:
        return recommendation.LEVEL_IN_LINE
    return recommendation.LEVEL_ABOVE if deviation > 0 else recommendation.LEVEL_BELOW


def _run_cli(output_path: Path, *extra: str) -> subprocess.CompletedProcess:
    """Menjalankan CLI rekomendasi sekali."""
    return subprocess.run(
        [sys.executable, str(CLI_PATH), "--output", str(output_path), *extra],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )


def _internal_checks() -> list[tuple]:
    """Pemeriksaan lapis modul: asal angka dan batas keputusan D3."""
    checks: list[tuple] = []

    artifact = forecasting.load_artifact(MODEL_PATH)
    metadata = forecasting.load_metadata(METADATA_PATH)
    transactions = preprocessing.load_transactions(RAW_PATH)

    checks.append(
        (
            "Artefak, metadata, dan transaksi tersedia",
            MODEL_PATH.is_file() and METADATA_PATH.is_file() and len(transactions) > 0,
            f"{len(transactions):,} transaksi, model {artifact['model_name']}",
        )
    )
    checks.append(
        (
            "Kolom pembanding ada pada kontrak fitur",
            recommendation.RECENT_PACE_COLUMN in preprocessing.FEATURE_COLUMNS
            and recommendation.RECENT_PACE_COLUMN in artifact["feature_columns"],
            f"{recommendation.RECENT_PACE_COLUMN} "
            f"(jendela {recommendation.RECENT_WINDOW_DAYS} hari / "
            f"{recommendation.WEEKS_IN_RECENT_WINDOW})",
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

    students = sorted(transactions["student"].unique().tolist())
    windows = [
        preprocessing.build_inference_features(transactions, name) for name in students
    ]
    feature_matrix = pd.concat(
        [window.features for window in windows], ignore_index=True
    )

    with warnings.catch_warnings():
        # Bulan kalender di luar rentang latih dinolkan oleh
        # OneHotEncoder(handle_unknown="ignore"); CLI sudah melaporkannya.
        warnings.simplefilter("ignore", UserWarning)
        forecasts = forecasting.predict_batch(feature_matrix, artifact)
        results = recommendation.recommend_batch(
            feature_matrix, artifact, students=students
        )
        results_again = recommendation.recommend_batch(
            feature_matrix, artifact, students=students
        )
        singles = [
            recommendation.recommend(
                window.features, artifact, student=window.student, as_of=window.as_of
            )
            for window in windows
        ]

    checks.append(
        (
            "Jumlah rekomendasi = jumlah mahasiswa",
            len(results) == len(students) == len(forecasts),
            f"{len(results)} mahasiswa",
        )
    )

    prediction_diff = _max_abs_diff(
        [item.predicted_total for item in results],
        [item.prediction for item in forecasts],
    )
    checks.append(
        (
            "Proyeksi rekomendasi = proyeksi forecasting",
            prediction_diff <= FLOAT_TOLERANCE,
            f"selisih maksimum {prediction_diff:.3e}",
        )
    )

    bounds_diff = max(
        _max_abs_diff(
            [item.lower_bound for item in results],
            [item.lower_bound for item in forecasts],
        ),
        _max_abs_diff(
            [item.upper_bound for item in results],
            [item.upper_bound for item in forecasts],
        ),
    )
    checks.append(
        (
            "Batas bawah/atas = batas forecasting",
            bounds_diff <= FLOAT_TOLERANCE,
            f"selisih maksimum {bounds_diff:.3e}",
        )
    )

    raw_paces = [
        float(value) / recommendation.WEEKS_IN_RECENT_WINDOW
        for value in feature_matrix[recommendation.RECENT_PACE_COLUMN].to_numpy(
            dtype="float64"
        )
    ]
    pace_diff = _max_abs_diff(
        [item.recent_weekly_pace for item in results], raw_paces
    )
    checks.append(
        (
            f"Laju {recommendation.RECENT_WINDOW_DAYS} hari = "
            f"{recommendation.RECENT_PACE_COLUMN} / "
            f"{recommendation.WEEKS_IN_RECENT_WINDOW}",
            pace_diff == 0.0,
            f"selisih maksimum {pace_diff:.3e}",
        )
    )

    deviation_diff = _max_abs_diff(
        [item.deviation_nominal for item in results],
        [item.predicted_total - item.recent_weekly_pace for item in results],
    )
    checks.append(
        (
            "Deviasi nominal = proyeksi - laju",
            deviation_diff == 0.0,
            f"selisih maksimum {deviation_diff:.3e}",
        )
    )

    pct_ok = all(
        (item.deviation_pct is None and item.recent_weekly_pace == 0.0)
        or (
            item.deviation_pct is not None
            and item.recent_weekly_pace != 0.0
            and abs(
                item.deviation_pct
                - item.deviation_nominal / item.recent_weekly_pace * 100.0
            )
            <= FLOAT_TOLERANCE
        )
        for item in results
    )
    checks.append(
        (
            "Deviasi persen = deviasi nominal / laju x 100",
            pct_ok,
            "null hanya saat laju nol",
        )
    )

    mismatched_levels = [
        item.student
        for item in results
        if item.level != _expected_level(item.deviation_nominal, item.tolerance)
    ]
    checks.append(
        (
            "Klasifikasi level mengikuti toleransi artefak",
            not mismatched_levels,
            "level terpakai: " + ", ".join(sorted({item.level for item in results})),
        )
    )

    single_diff = max(
        _max_abs_diff(
            [item.predicted_total for item in results],
            [item.predicted_total for item in singles],
        ),
        _max_abs_diff(
            [item.deviation_nominal for item in results],
            [item.deviation_nominal for item in singles],
        ),
    )
    checks.append(
        (
            "recommend() = recommend_batch() per baris",
            single_diff <= FLOAT_TOLERANCE
            and [item.level for item in results] == [item.level for item in singles],
            f"selisih maksimum {single_diff:.3e}",
        )
    )

    tolerance = forecasting.TOLERANCE_MAE_MULTIPLIER * float(
        artifact["test_metrics"]["mae"]
    )
    checks.append(
        (
            "Toleransi rekomendasi = 1,5 x MAE artefak",
            all(
                abs(item.tolerance - tolerance) <= FLOAT_TOLERANCE
                for item in results
            ),
            f"{tolerance:.2f} nominal",
        )
    )

    checks.append(
        (
            "Peringatan penyajian ikut pada setiap rekomendasi",
            all(
                item.usage_warning == str(artifact["usage_warning"])
                for item in results
            ),
            f"{len(results)} rekomendasi membawa usage_warning",
        )
    )
    checks.append(
        (
            "Status kelayakan ikut pada setiap rekomendasi",
            all(item.model_status == str(artifact["status"]) for item in results),
            str(artifact["status"]),
        )
    )

    serialized = json.dumps(
        [item.as_dict() for item in results], ensure_ascii=False
    ).lower()
    found = [word for word in FORBIDDEN_ACTION_WORDS if word in serialized]
    checks.append(
        (
            "Tidak ada saran tindakan (D3)",
            not found,
            "bersih" if not found else "ditemukan: " + ", ".join(found),
        )
    )

    signature = lambda items: [  # noqa: E731 - pembanding satu baris lebih jelas
        (
            item.predicted_total,
            item.recent_weekly_pace,
            item.deviation_nominal,
            item.level,
            item.notes,
        )
        for item in items
    ]
    checks.append(
        (
            "Rekomendasi identik antar dua pemanggilan",
            signature(results) == signature(results_again),
            f"{len(results)} baris pada presisi penuh",
        )
    )

    checks.append(
        _expect_error(
            "Fitur tanpa kolom pembanding ditolak",
            lambda: recommendation.recommend_batch(
                feature_matrix.drop(columns=[recommendation.RECENT_PACE_COLUMN]),
                artifact,
            ),
            forecasting.PredictionError,
        )
    )
    checks.append(
        _expect_error(
            "Jumlah nama tidak sejajar ditolak",
            lambda: recommendation.recommend_batch(
                feature_matrix, artifact, students=students[:1]
            ),
            recommendation.RecommendationError,
        )
    )
    checks.append(
        _expect_error(
            "recommend() dengan lebih dari satu baris ditolak",
            lambda: recommendation.recommend(feature_matrix, artifact),
            recommendation.RecommendationError,
        )
    )
    checks.append(
        _expect_error(
            "Fitur bukan DataFrame ditolak",
            lambda: recommendation.recommend([1, 2, 3], artifact),
            forecasting.PredictionError,
        )
    )

    return checks


def _module_results(artifact: dict):
    """Rekomendasi modul untuk seluruh mahasiswa, dipakai sebagai pembanding CLI."""
    transactions = preprocessing.load_transactions(RAW_PATH)
    students = sorted(transactions["student"].unique().tolist())
    windows = [
        preprocessing.build_inference_features(transactions, name) for name in students
    ]
    feature_matrix = pd.concat(
        [window.features for window in windows], ignore_index=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return recommendation.recommend_batch(
            feature_matrix, artifact, students=students
        )


def _cli_checks(artifact: dict, results) -> list[tuple]:
    """Pemeriksaan lapis CLI: keluaran ``scripts/recommend.py`` sama dengan modul."""
    checks: list[tuple] = []

    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        output = directory / "recommendation.json"
        completed = _run_cli(output)

        wrote_file = output.is_file()
        checks.append(
            (
                "CLI rekomendasi keluar 0 dan menulis JSON",
                completed.returncode == 0 and wrote_file,
                f"kode {completed.returncode}, {output.stat().st_size:,} byte"
                if wrote_file
                else f"kode {completed.returncode}, berkas tidak terbentuk",
            )
        )
        if not wrote_file:
            return checks

        try:
            payload = json.loads(output.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            checks.append(("CLI menulis JSON valid", False, str(error)))
            return checks

        entries = payload.get("recommendations", [])
        checks.append(
            (
                "CLI menulis JSON valid",
                bool(entries),
                f"{len(entries)} entri, kunci puncak {', '.join(payload)}",
            )
        )

        missing = sorted(
            {
                key
                for entry in entries
                for key in REQUIRED_ENTRY_KEYS
                if key not in entry
            }
        )
        checks.append(
            (
                "Setiap entri JSON memuat kunci wajib",
                not missing,
                "lengkap" if not missing else "hilang: " + ", ".join(missing),
            )
        )

        differences: list[str] = []
        if len(entries) != len(results):
            differences.append(f"jumlah {len(entries)} vs {len(results)}")
        for entry, item in zip(entries, results):
            if entry.get("student") != item.student:
                differences.append(f"{entry.get('student')} vs {item.student}")
                continue
            if (
                abs(entry["predicted_total_expense_7d"] - item.predicted_total) > 0.005
                or abs(entry["recent_weekly_pace"] - item.recent_weekly_pace) > 0.005
                or abs(entry["deviation_nominal"] - item.deviation_nominal) > 0.005
                or entry["level"] != item.level
            ):
                differences.append(item.student)
        checks.append(
            (
                "CLI = modul (proyeksi, laju, deviasi, level)",
                not differences,
                f"{len(entries)} entri sama"
                if not differences
                else "beda: " + ", ".join(differences),
            )
        )

        model_block = payload.get("model", {})
        checks.append(
            (
                "CLI membawa status kelayakan dan peringatan penyajian",
                model_block.get("status") == str(artifact["status"])
                and model_block.get("usage_warning") == str(artifact["usage_warning"]),
                str(model_block.get("status")),
            )
        )
        checks.append(
            (
                "Blok rules JSON = describe_rules()",
                payload.get("rules") == recommendation.describe_rules(),
                f"versi {payload.get('rules', {}).get('version')}",
            )
        )

        short_output = directory / "short.json"
        short = _run_cli(short_output, "--as-of", "2024-07-20")
        checks.append(
            (
                "CLI keluar 3 saat riwayat < 28 hari",
                short.returncode == 3,
                f"kode {short.returncode}",
            )
        )

        short_entries: list[dict] = []
        if short_output.is_file():
            try:
                short_entries = json.loads(
                    short_output.read_text(encoding="utf-8")
                ).get("recommendations", [])
            except json.JSONDecodeError:
                short_entries = []
        checks.append(
            (
                "Entri ditolak memakai status INSUFFICIENT_HISTORY",
                bool(short_entries)
                and all(
                    entry.get("status") == "INSUFFICIENT_HISTORY"
                    and entry.get("predicted_total_expense_7d") is None
                    for entry in short_entries
                ),
                f"{len(short_entries)} entri ditolak dengan nilai null",
            )
        )

        first = directory / "first.json"
        second = directory / "second.json"
        _run_cli(first)
        _run_cli(second)
        identical = (
            first.is_file()
            and second.is_file()
            and first.read_bytes() == second.read_bytes()
        )
        checks.append(
            (
                "CLI identik antar dua eksekusi",
                identical,
                "byte-identik" if identical else "berkas berbeda",
            )
        )

    return checks


def main() -> int:
    """Menjalankan seluruh pemeriksaan parity rekomendasi."""
    artifact = forecasting.load_artifact(MODEL_PATH)
    checks = _internal_checks()
    checks.extend(_cli_checks(artifact, _module_results(artifact)))

    print("=" * 90)
    print("VERIFIKASI PARITY REKOMENDASI (MODUL = FORECASTING = CLI)")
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
    print(
        "Seluruh pemeriksaan lulus: rekomendasi hanya menambah lapisan penalaran "
        "di atas prediksi, tanpa angka baru."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
