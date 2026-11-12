"""Menjalankan rekomendasi anggaran 7 hari langsung dari terminal.

Skrip ini adalah jalur rekomendasi tanpa notebook: membaca riwayat transaksi,
menyiapkan fitur dengan modul :mod:`finmind_ml.preprocessing`, memprediksi dengan
:mod:`finmind_ml.forecasting`, lalu menyusun rekomendasi lewat
:mod:`finmind_ml.recommendation`.

Keluaran berupa JSON agar dapat dibaca mesin (calon kontrak API) sekaligus
ditampilkan sebagai tabel di terminal. Bentuk keluarannya mengikuti keputusan D3
pada ``docs/DECISIONS.md``: proyeksi 7 hari + toleransi ``1,5 x MAE`` + peringatan
relatif terhadap laju 28 hari terakhir. **Tidak ada saran tindakan.**

Contoh pemakaian (dari akar repo):

    # seluruh mahasiswa, model ML terpilih, tanggal terakhir pada data
    python scripts/recommend.py

    # satu mahasiswa pada tanggal tertentu
    python scripts/recommend.py --student Aarav --as-of 2024-12-01

    # memakai baseline rata-rata global sebagai pembanding
    python scripts/recommend.py --method baseline_global_mean

Kode keluar:
    0  rekomendasi berhasil untuk seluruh mahasiswa yang diminta
    1  kesalahan lain (artefak/metadata hilang, error tak terduga)
    2  input transaksi tidak valid (berkas hilang, kolom/nilai salah)
    3  riwayat belum cukup (< 28 hari) sehingga rekomendasi ditolak
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from finmind_ml import forecasting, preprocessing, recommendation

DEFAULT_TRANSACTIONS = PROJECT_ROOT / "data" / "raw" / "expenses.csv"
DEFAULT_ARTIFACT = PROJECT_ROOT / "models" / "expense_forecaster.joblib"
DEFAULT_METADATA = PROJECT_ROOT / "models" / "forecast_metadata.json"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "outputs" / "metrics" / "recommendation_example.json"
)

STATUS_OK = "OK"
STATUS_INSUFFICIENT = "INSUFFICIENT_HISTORY"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INVALID_INPUT = 2
EXIT_INSUFFICIENT_HISTORY = 3

#: Kolom tabel ringkas yang dicetak ke terminal (bukan bentuk JSON).
DISPLAY_COLUMNS = (
    "student",
    "window_start",
    "window_end",
    "predicted_total_expense_7d",
    "lower_bound",
    "upper_bound",
    "recent_weekly_pace",
    "deviation_nominal",
    "deviation_pct",
    "level",
    "status",
)


def build_parser() -> argparse.ArgumentParser:
    """Menyusun argumen CLI beserta bantuan berbahasa Indonesia."""
    parser = argparse.ArgumentParser(
        description=(
            "Rekomendasi anggaran 7 hari untuk mahasiswa FinMind tanpa membuka "
            "notebook: proyeksi + toleransi + peringatan relatif terhadap laju "
            "28 hari terakhir."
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
        help="Nama mahasiswa yang direkomendasikan. Boleh diulang. Default: semua mahasiswa.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Rekomendasi untuk seluruh mahasiswa yang ada pada data transaksi.",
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
        help="Berkas JSON tujuan hasil rekomendasi.",
    )
    return parser


def resolve_students(
    available: list[str], requested: list[str] | None, use_all: bool
) -> list[str]:
    """Menentukan daftar mahasiswa yang direkomendasikan tanpa duplikasi."""
    if use_all or not requested:
        return list(available)

    selected: list[str] = []
    for name in requested:
        cleaned = str(name).strip()
        if cleaned and cleaned not in selected:
            selected.append(cleaned)
    return selected


def rejected_entry(
    student: str, history_days: int, method: str, info: dict
) -> dict:
    """Entri JSON untuk mahasiswa yang riwayatnya belum cukup.

    Kunci tetap ditulis lengkap dengan nilai ``null`` agar pembaca JSON tidak perlu
    menebak bentuk objeknya.
    """
    return {
        "student": student,
        "as_of": "",
        "window_start": "",
        "window_end": "",
        "horizon_days": preprocessing.HORIZON_DAYS,
        "method": method,
        "model_name": info["model_name"],
        "predicted_total_expense_7d": None,
        "lower_bound": None,
        "upper_bound": None,
        "tolerance": info["tolerance_nominal"],
        "recent_window_days": recommendation.RECENT_WINDOW_DAYS,
        "recent_weekly_pace": None,
        "deviation_nominal": None,
        "deviation_pct": None,
        "level": None,
        "model_status": info["status"],
        "usage_warning": info["usage_warning"],
        "clipped": False,
        "notes": [],
        "status": STATUS_INSUFFICIENT,
        "history_days": history_days,
    }


def build_payload(
    info: dict,
    args: argparse.Namespace,
    entries: list[dict],
    n_students: int,
) -> dict:
    """Menyusun dokumen JSON lengkap beserta konteks artefak dan aturannya."""
    return {
        "schema_version": recommendation.RECOMMENDATION_VERSION,
        "model": {
            "name": info["model_name"],
            "status": info["status"],
            "tolerance_nominal": info["tolerance_nominal"],
            "ml_beats_baseline": info["ml_beats_baseline"],
            "usage_warning": info["usage_warning"],
        },
        "input": {
            "transactions": Path(args.transactions).name,
            "method": args.method,
            "as_of": args.as_of or "tanggal terakhir tiap mahasiswa",
            "n_students": n_students,
        },
        "rules": recommendation.describe_rules(),
        "recommendations": entries,
    }


def run(args: argparse.Namespace) -> int:
    """Menjalankan seluruh alur rekomendasi; mengembalikan kode keluar."""
    print("=" * 78)
    print("FINMIND ML - REKOMENDASI ANGGARAN 7 HARI (TANPA NOTEBOOK)")
    print("=" * 78)

    # --- 1. Artefak dan metadata ------------------------------------------
    try:
        artifact = forecasting.load_artifact(args.artifact)
        metadata = forecasting.load_metadata(args.metadata)
    except forecasting.ModelArtifactError as error:
        print(f"[GAGAL] Artefak/metadata model: {error}")
        return EXIT_ERROR

    info = forecasting.describe_artifact(artifact)
    rules = recommendation.describe_rules()
    print(f"Model terpilih         : {info['model_name']} "
          f"({info['n_features']} fitur, target {info['target_column']})")
    print(f"Metrik uji             : MAE {info['test_mae']} | RMSE {info['test_rmse']} "
          f"| WAPE {info['test_wape_pct']}%")
    print(f"ML mengungguli baseline: {info['ml_beats_baseline']}")
    print(f"Status artefak         : {info['status']}")
    print(f"Toleransi operasional  : +/-{info['tolerance_nominal']:.2f} nominal "
          "(1,5 x MAE)")
    print(f"Pembanding historis    : laju {rules['recent_window_days']} hari terakhir "
          f"({rules['recent_pace_column']} / {rules['weeks_in_recent_window']})")
    print(f"Aturan klasifikasi     : {rules['level_rule']}")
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

    # --- 3. Fitur inferensi per mahasiswa ---------------------------------
    students = resolve_students(summary["students"], args.student, args.all)
    print("-" * 78)
    print(f"Metode prediksi        : {args.method}")
    print(f"Tanggal dasar (as_of)  : {args.as_of or 'tanggal terakhir tiap mahasiswa'}")
    print(f"Mahasiswa diproses     : {', '.join(students)}")

    windows: list[preprocessing.InferenceWindow] = []
    rejected_history: dict[str, int] = {}
    for name in students:
        try:
            windows.append(
                preprocessing.build_inference_features(transactions, name, args.as_of)
            )
        except preprocessing.InsufficientHistoryError as error:
            print(f"[DITOLAK] {name}: {error}")
            rejected_history[name] = error.history_days
        except preprocessing.PreprocessingError as error:
            print(f"[GAGAL] {name}: {error}")
            return EXIT_INVALID_INPUT

    recommendations: dict[str, recommendation.Recommendation] = {}
    if windows:
        feature_matrix = pd.concat(
            [window.features for window in windows], ignore_index=True
        )
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                results = recommendation.recommend_batch(
                    feature_matrix,
                    artifact,
                    method=args.method,
                    students=[window.student for window in windows],
                )
        except (
            recommendation.RecommendationError,
            forecasting.PredictionError,
        ) as error:
            print(f"[GAGAL] Rekomendasi dibatalkan: {error}")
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
            # Tanggal dasar diambil dari jendela masing-masing mahasiswa, bukan dari
            # argumen CLI, agar jendela 7 hari selalu tepat setelah observasi terakhir.
            result = replace(result, as_of=window.as_of)
            recommendations[window.student] = result
            if result.clipped:
                print(
                    f"[CATATAN] {window.student}: proyeksi mentah negatif, "
                    "dipangkas ke 0."
                )
            for note in result.notes:
                print(f"[CATATAN] {window.student}: {note}")

    history = {window.student: window.history_days for window in windows}

    # --- 4. Susun keluaran JSON -------------------------------------------
    entries: list[dict] = []
    rows: list[dict] = []
    for name in students:
        result = recommendations.get(name)
        if result is None:
            entries.append(
                rejected_entry(name, rejected_history.get(name, 0), args.method, info)
            )
            continue
        entry = result.as_dict()
        entry["status"] = STATUS_OK
        entry["history_days"] = history[name]
        entries.append(entry)
        rows.append(entry)

    if not entries:
        print("[GAGAL] Tidak ada mahasiswa yang dapat direkomendasikan.")
        return EXIT_INVALID_INPUT

    payload = build_payload(info, args, entries, len(students))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("-" * 78)
    print("HASIL REKOMENDASI")
    frame = pd.DataFrame(rows, columns=list(DISPLAY_COLUMNS))
    if frame.empty:
        print("(tidak ada mahasiswa yang lolos batas histori)")
    else:
        print(frame.to_string(index=False, na_rep="-"))
    print("-" * 78)
    print(f"Hasil disimpan ke      : {output_path}")
    print(f"Mahasiswa ditulis      : {len(entries)} "
          f"({len(rows)} rekomendasi, {len(entries) - len(rows)} ditolak)")

    if not info["ml_beats_baseline"]:
        print(
            "PERINGATAN: nilai tambah Machine Learning belum terbukti pada data uji. "
            "Sajikan angka ini sebagai perkiraan berkisar, bukan kepastian."
        )
    print(f"Peringatan penyajian   : {info['usage_warning']}")
    print(f"Status kelayakan       : {info['status']}")

    if len(rows) < len(entries):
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
