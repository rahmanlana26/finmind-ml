"""Menjalankan prediksi total pengeluaran 7 hari langsung dari terminal.

Skrip ini adalah jalur inferensi tanpa notebook: membaca riwayat transaksi,
menyiapkan fitur dengan modul :mod:`finmind_ml.preprocessing`, lalu memprediksi
memakai artefak terlatih atau baseline global melalui :mod:`finmind_ml.forecasting`.

Contoh pemakaian (dari akar repo):

    # seluruh mahasiswa, model ML terpilih, tanggal terakhir pada data
    python scripts/predict_forecast.py

    # satu mahasiswa pada tanggal tertentu
    python scripts/predict_forecast.py --student Aarav --as-of 2024-12-01

    # memakai baseline rata-rata global sebagai pembanding
    python scripts/predict_forecast.py --method baseline_global_mean

Kode keluar:
    0  prediksi berhasil untuk seluruh mahasiswa yang diminta
    1  kesalahan lain (artefak/metadata hilang, error tak terduga)
    2  input transaksi tidak valid (berkas hilang, kolom/nilai salah)
    3  riwayat belum cukup (< 28 hari) sehingga prediksi ditolak
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from finmind_ml import forecasting, preprocessing

DEFAULT_TRANSACTIONS = PROJECT_ROOT / "data" / "raw" / "expenses.csv"
DEFAULT_ARTIFACT = PROJECT_ROOT / "models" / "expense_forecaster.joblib"
DEFAULT_METADATA = PROJECT_ROOT / "models" / "forecast_metadata.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "metrics" / "forecast_inference_example.csv"

OUTPUT_COLUMNS = (
    "prediction_date",
    "window_start",
    "window_end",
    "student",
    "method",
    "predicted_total_expense_7d",
    "lower_bound",
    "upper_bound",
    "history_days",
    "status",
)

STATUS_OK = "OK"
STATUS_INSUFFICIENT = "INSUFFICIENT_HISTORY"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INVALID_INPUT = 2
EXIT_INSUFFICIENT_HISTORY = 3


def build_parser() -> argparse.ArgumentParser:
    """Menyusun argumen CLI beserta bantuan berbahasa Indonesia."""
    parser = argparse.ArgumentParser(
        description=(
            "Prediksi total pengeluaran 7 hari ke depan untuk mahasiswa FinMind "
            "tanpa membuka notebook."
        ),
        epilog=(
            "Kode keluar: 0 sukses, 1 kesalahan lain, "
            "2 input transaksi tidak valid, 3 riwayat belum cukup (< 28 hari)."
        ),
    )
    parser.add_argument(
        "--student",
        action="append",
        metavar="NAMA",
        help="Nama mahasiswa yang diprediksi. Boleh diulang. Default: semua mahasiswa.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Prediksi untuk seluruh mahasiswa yang ada pada data transaksi.",
    )
    parser.add_argument(
        "--as-of",
        metavar="YYYY-MM-DD",
        default=None,
        help="Tanggal dasar prediksi (observasi terakhir). Default: tanggal terakhir data.",
    )
    parser.add_argument(
        "--method",
        choices=list(forecasting.SUPPORTED_METHODS),
        default=forecasting.METHOD_ML,
        help=(
            "Metode prediksi: 'ml' (model terpilih, default) atau "
            "'baseline_global_mean' (rata-rata target data latih)."
        ),
    )
    parser.add_argument(
        "--transactions",
        metavar="PATH",
        default=str(DEFAULT_TRANSACTIONS),
        help="Berkas CSV transaksi (date, student, category, amount).",
    )
    parser.add_argument(
        "--artifact",
        metavar="PATH",
        default=str(DEFAULT_ARTIFACT),
        help="Berkas artefak model (.joblib).",
    )
    parser.add_argument(
        "--metadata",
        metavar="PATH",
        default=str(DEFAULT_METADATA),
        help="Berkas metadata model (.json).",
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        default=str(DEFAULT_OUTPUT),
        help="Berkas CSV tujuan hasil prediksi.",
    )
    return parser


def resolve_students(available: list[str], requested: list[str] | None, use_all: bool) -> list[str]:
    """Menentukan daftar mahasiswa yang diprediksi tanpa duplikasi."""
    if use_all or not requested:
        return list(available)

    selected: list[str] = []
    for name in requested:
        cleaned = str(name).strip()
        if cleaned and cleaned not in selected:
            selected.append(cleaned)
    return selected


def run(args: argparse.Namespace) -> int:
    """Menjalankan seluruh alur prediksi; mengembalikan kode keluar."""
    print("=" * 78)
    print("FINMIND ML - PREDIKSI TOTAL PENGELUARAN 7 HARI (TANPA NOTEBOOK)")
    print("=" * 78)

    # --- 1. Artefak dan metadata ------------------------------------------
    try:
        artifact = forecasting.load_artifact(args.artifact)
        metadata = forecasting.load_metadata(args.metadata)
    except forecasting.ModelArtifactError as error:
        print(f"[GAGAL] Artefak/metadata model: {error}")
        return EXIT_ERROR

    info = forecasting.describe_artifact(artifact)
    print(f"Model terpilih         : {info['model_name']} "
          f"({info['n_features']} fitur, target {info['target_column']})")
    print(f"Metrik uji             : MAE {info['test_mae']} | RMSE {info['test_rmse']} "
          f"| WAPE {info['test_wape_pct']}%")
    print(f"Baseline terbaik       : {info['best_baseline']} "
          f"(RMSE {info['best_baseline_rmse']})")
    print(f"ML mengungguli baseline: {info['ml_beats_baseline']}")
    print(f"Status artefak         : {info['status']}")
    print(f"Toleransi operasional  : +/-{info['tolerance_nominal']:.2f} nominal (1,5 x MAE)")
    print(f"Baseline global mean   : "
          f"{metadata['prediction']['baseline_global_train_mean']} nominal "
          "(rata-rata target data latih)")
    print(f"Batas histori minimum  : {metadata['preprocessing']['min_history_days']} hari")

    # --- 2. Riwayat transaksi ---------------------------------------------
    try:
        transactions = preprocessing.load_transactions(args.transactions)
    except preprocessing.PreprocessingError as error:
        print(f"[GAGAL] Input transaksi tidak valid: {error}")
        return EXIT_INVALID_INPUT

    summary = preprocessing.summarize_transactions(transactions)
    print("-" * 78)
    print(f"Berkas transaksi       : {Path(args.transactions)}")
    print(f"Baris / mahasiswa      : {summary['rows']:,} transaksi / "
          f"{len(summary['students'])} mahasiswa")
    print(f"Rentang tanggal        : {summary['start']} s.d. {summary['end']}")
    print(f"Kategori               : {', '.join(summary['categories'])}")
    print(f"Total pengeluaran      : {summary['total_amount']:,.2f} nominal")

    # --- 3. Fitur inferensi per mahasiswa ---------------------------------
    students = resolve_students(summary["students"], args.student, args.all)
    print("-" * 78)
    print(f"Metode prediksi        : {args.method}")
    print(f"Tanggal dasar (as_of)  : {args.as_of or 'tanggal terakhir tiap mahasiswa'}")
    print(f"Mahasiswa diprediksi   : {', '.join(students)}")

    windows: list[preprocessing.InferenceWindow] = []
    rejected: list[dict] = []
    for name in students:
        try:
            windows.append(
                preprocessing.build_inference_features(transactions, name, args.as_of)
            )
        except preprocessing.InsufficientHistoryError as error:
            print(f"[DITOLAK] {name}: {error}")
            rejected.append(
                {
                    "prediction_date": args.as_of or "",
                    "window_start": "",
                    "window_end": "",
                    "student": name,
                    "method": args.method,
                    "predicted_total_expense_7d": float("nan"),
                    "lower_bound": float("nan"),
                    "upper_bound": float("nan"),
                    "history_days": error.history_days,
                    "status": STATUS_INSUFFICIENT,
                }
            )
        except preprocessing.PreprocessingError as error:
            print(f"[GAGAL] {name}: {error}")
            return EXIT_INVALID_INPUT

    rows: list[dict] = []
    if windows:
        feature_matrix = pd.concat(
            [window.features for window in windows], ignore_index=True
        )
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                results = forecasting.predict_batch(
                    feature_matrix, artifact, method=args.method
                )
        except forecasting.PredictionError as error:
            print(f"[GAGAL] Prediksi dibatalkan: {error}")
            return EXIT_ERROR

        unseen_categories = [
            warning
            for warning in caught
            if "unknown categories" in str(warning.message)
        ]
        if unseen_categories:
            print(
                "[CATATAN] Sebagian komponen kalender (mis. bulan) belum pernah muncul "
                "pada data latih. OneHotEncoder(handle_unknown='ignore') "
                "mengubahnya menjadi nol, sesuai desain kontrak fitur."
            )

        for window, result in zip(windows, results):
            if result.clipped:
                print(f"[CATATAN] {window.student}: prediksi mentah negatif, dipangkas ke 0.")
            rows.append(
                {
                    "prediction_date": f"{window.as_of:%Y-%m-%d}",
                    "window_start": f"{window.window_start:%Y-%m-%d}",
                    "window_end": f"{window.window_end:%Y-%m-%d}",
                    "student": window.student,
                    "method": result.method,
                    "predicted_total_expense_7d": round(result.prediction, 2),
                    "lower_bound": round(result.lower_bound, 2),
                    "upper_bound": round(result.upper_bound, 2),
                    "history_days": window.history_days,
                    "status": STATUS_OK,
                }
            )

    if not rows and not rejected:
        print("[GAGAL] Tidak ada mahasiswa yang dapat diprediksi.")
        return EXIT_INVALID_INPUT

    # --- 4. Tulis hasil ---------------------------------------------------
    frame = pd.DataFrame(rows + rejected, columns=list(OUTPUT_COLUMNS))
    frame["history_days"] = pd.array(frame["history_days"], dtype="Int64")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, float_format="%.2f")

    print("-" * 78)
    print("HASIL PREDIKSI")
    print(frame.to_string(index=False, na_rep="-"))
    print("-" * 78)
    print(f"Hasil disimpan ke      : {output_path}")
    print(f"Baris ditulis          : {len(frame)} "
          f"({len(rows)} prediksi, {len(rejected)} ditolak)")

    if not info["ml_beats_baseline"]:
        print(
            "PERINGATAN: nilai tambah Machine Learning belum terbukti pada data uji. "
            "Sajikan angka ini sebagai perkiraan berkisar, bukan kepastian."
        )
    print(f"Peringatan penyajian   : {info['usage_warning']}")
    print(f"Status kelayakan       : {info['status']}")

    if rejected:
        return EXIT_INSUFFICIENT_HISTORY
    return EXIT_OK


def main() -> int:
    """Titik masuk CLI."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nDibatalkan oleh pengguna.")
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
