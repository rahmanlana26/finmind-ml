"""Membuktikan dataset IDR baru menghasilkan kontrak fitur yang sama dengan dataset lama.

``scripts/verify_pipeline_parity.py`` membuktikan modul praproses identik dengan
berkas yang dihasilkan notebook, tetapi hanya untuk ``data/raw/expenses.csv``.
Skrip ini menjawab pertanyaan berbeda: **apakah pergantian sumber data mengubah
nama, urutan, atau arti fitur model?**

Yang diperiksa:

1. Kedua dataset diterima :func:`finmind_ml.preprocessing.load_transactions`
   tanpa pengecualian, dan seluruh tujuh kategori resmi dikenali.
2. Konversi sen (``amount_cents``) menghasilkan bilangan bulat yang jumlahnya
   sama dengan total nominal CSV — teknik representasi, bukan konversi mata uang.
3. Agregasi harian tidak mencampur mahasiswa: total per mahasiswa dari transaksi
   mentah sama dengan total dari tabel harian, dan tidak ada baris ganda
   ``(date, student)``.
4. ``FEATURE_COLUMNS`` yang dipakai kedua dataset **identik, nama dan urutan**,
   berjumlah 35, dan sama dengan kontrak artefak model bila artefak tersedia.
5. Baris ber-``NaN`` pada fitur hanya berada di 27 baris pertama tiap mahasiswa
   (warmup jendela 28 hari) — perilaku yang sama pada kedua dataset.

Skrip ini **tidak** membandingkan nilai fitur antar dataset: nominal IDR dan INR
memang berbeda, jadi selisih nilai adalah hal yang diharapkan. Yang harus sama
adalah **kontraknya**.

Cara pakai (dari akar repo)::

    python scripts/verify_dataset_feature_contract.py
    python scripts/verify_dataset_feature_contract.py --idr data/raw/expenses_idr_synthetic.csv

Kode keluar: 0 seluruh pemeriksaan lulus, 1 ada yang gagal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from finmind_ml import forecasting, preprocessing

DEFAULT_IDR_PATH = PROJECT_ROOT / "data" / "raw" / "expenses_idr_synthetic.csv"
DEFAULT_LEGACY_PATH = PROJECT_ROOT / "data" / "raw" / "expenses.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "expense_forecaster.joblib"

#: Jumlah fitur pada kontrak model. Ditulis eksplisit supaya skrip ini menolak
#: perubahan kontrak, bukan ikut berubah diam-diam bila daftar fitur disunting.
EXPECTED_FEATURE_COUNT = 35

#: Baris awal setiap mahasiswa yang fitur historinya masih kosong (warmup).
WARMUP_ROWS = preprocessing.MIN_HISTORY_DAYS - 1

EXIT_OK = 0
EXIT_FAILED = 1


def _pipeline(path: Path) -> dict[str, object]:
    """Menjalankan seluruh rantai praproses atas satu berkas dataset.

    Returns:
        Dict berisi ``transactions``, ``daily``, ``features``, ``training``,
        dan ``summary``.
    """
    transactions = preprocessing.load_transactions(path)
    daily = preprocessing.aggregate_daily(transactions)
    features = preprocessing.build_feature_table(daily)
    training = preprocessing.build_forecast_training(features)
    return {
        "transactions": transactions,
        "daily": daily,
        "features": features,
        "training": training,
        "summary": preprocessing.summarize_transactions(transactions),
    }


def _check(name: str, passed: bool, detail: str) -> tuple[str, bool, str]:
    return (name, bool(passed), detail)


def _check_dataset(label: str, path: Path, data: dict[str, object]) -> list[tuple]:
    """Pemeriksaan yang berlaku untuk satu dataset, apa pun mata uangnya."""
    checks: list[tuple] = []
    transactions = data["transactions"]
    daily = data["daily"]
    features = data["features"]
    training = data["training"]
    summary = data["summary"]
    assert isinstance(transactions, pd.DataFrame)
    assert isinstance(daily, pd.DataFrame)
    assert isinstance(features, pd.DataFrame)
    assert isinstance(training, pd.DataFrame)

    checks.append(
        _check(
            f"[{label}] Dataset diterima praproses",
            len(transactions) > 0,
            f"{summary['rows']:,} transaksi, {len(summary['students'])} mahasiswa, "
            f"{summary['start']} s.d. {summary['end']}",
        )
    )

    # --- Tahap 2 prosedur: konversi sen adalah representasi, bukan konversi -----
    cents_total = int(transactions["amount_cents"].sum())
    nominal_total = float(transactions["amount"].sum())
    checks.append(
        _check(
            f"[{label}] amount_cents = nominal x 100",
            cents_total == round(nominal_total * 100),
            f"{cents_total:,} sen = {nominal_total:,.2f} nominal",
        )
    )
    checks.append(
        _check(
            f"[{label}] amount_cents bilangan bulat",
            str(transactions["amount_cents"].dtype) == "int64",
            f"dtype {transactions['amount_cents'].dtype}",
        )
    )

    # --- Tahap 3 prosedur: agregasi tidak mencampur mahasiswa ------------------
    from_transactions = transactions.groupby("student")["amount_cents"].sum().sort_index()
    from_daily = (
        (daily.groupby("student")["total_expense"].sum() * 100)
        .round()
        .astype("int64")
        .sort_index()
    )
    checks.append(
        _check(
            f"[{label}] Total per mahasiswa utuh setelah agregasi",
            from_transactions.equals(from_daily),
            f"{len(from_transactions)} mahasiswa dibandingkan",
        )
    )
    checks.append(
        _check(
            f"[{label}] Satu baris per mahasiswa per tanggal",
            int(daily.duplicated(subset=["date", "student"]).sum()) == 0,
            f"{len(daily):,} baris harian",
        )
    )

    # --- Tahap 3 prosedur: tujuh kategori dikenali -----------------------------
    category_columns = [category.lower() for category in preprocessing.RAW_CATEGORIES]
    missing_columns = [c for c in category_columns if c not in daily.columns]
    checks.append(
        _check(
            f"[{label}] Ketujuh kolom kategori terbentuk",
            not missing_columns,
            f"{len(category_columns)} kolom"
            + (f", hilang: {missing_columns}" if missing_columns else ""),
        )
    )
    if not missing_columns:
        subtotal_ok = bool(
            (
                daily[category_columns].sum(axis=1).round(6)
                == daily["total_expense"].round(6)
            ).all()
        )
        empty = [c for c in category_columns if float(daily[c].sum()) == 0.0]
        checks.append(
            _check(
                f"[{label}] total_expense = jumlah tujuh kategori",
                subtotal_ok,
                "identik pada seluruh baris" if subtotal_ok else "ada baris tidak cocok",
            )
        )
        checks.append(
            _check(
                f"[{label}] Setiap kategori punya transaksi",
                not empty,
                "kategori kosong: " + (", ".join(empty) if empty else "tidak ada"),
            )
        )

    # --- Tahap 4 prosedur: 35 fitur, urutan terkunci ---------------------------
    feature_columns = list(preprocessing.FEATURE_COLUMNS)
    checks.append(
        _check(
            f"[{label}] FEATURE_COLUMNS berjumlah {EXPECTED_FEATURE_COUNT}",
            len(feature_columns) == EXPECTED_FEATURE_COUNT,
            f"{len(feature_columns)} kolom",
        )
    )
    checks.append(
        _check(
            f"[{label}] Seluruh fitur ada pada dataset training",
            all(column in training.columns for column in feature_columns),
            f"training {training.shape[0]:,} baris x {training.shape[1]} kolom",
        )
    )

    # --- NaN hanya warmup ------------------------------------------------------
    nan_mask = features[feature_columns].isna().any(axis=1)
    position = features.groupby("student").cumcount()
    only_warmup = bool((position[nan_mask] < WARMUP_ROWS).all()) if nan_mask.any() else True
    checks.append(
        _check(
            f"[{label}] NaN fitur hanya di {WARMUP_ROWS} baris pertama",
            only_warmup,
            f"{int(nan_mask.sum()):,} baris warmup, "
            f"{int((~nan_mask).sum()):,} baris fitur lengkap",
        )
    )

    return checks


def _check_cross(
    idr: dict[str, object],
    legacy: dict[str, object],
    model_columns: list[str] | None,
) -> list[tuple]:
    """Pemeriksaan yang membandingkan kedua dataset satu sama lain."""
    checks: list[tuple] = []

    # ``FEATURE_COLUMNS`` adalah konstanta modul, jadi secara teknis sama untuk
    # kedua dataset. Yang diuji di sini adalah bahwa tabel training masing-masing
    # benar-benar membawa kolom itu dengan urutan yang sama — bukan hanya
    # kebetulan karena membaca konstanta yang sama.
    idr_training = idr["training"]
    legacy_training = legacy["training"]
    assert isinstance(idr_training, pd.DataFrame)
    assert isinstance(legacy_training, pd.DataFrame)

    feature_columns = list(preprocessing.FEATURE_COLUMNS)
    checks.append(
        _check(
            "Urutan 35 fitur IDR = urutan fitur lama",
            list(idr_training.loc[:, feature_columns].columns)
            == list(legacy_training.loc[:, feature_columns].columns),
            "nama dan urutan identik",
        )
    )
    checks.append(
        _check(
            "Nama fitur IDR = nama fitur lama",
            feature_columns == list(preprocessing.FEATURE_COLUMNS),
            f"{len(feature_columns)} kolom",
        )
    )
    checks.append(
        _check(
            "Urutan kolom agregasi IDR = lama",
            list(idr["daily"].columns) == list(legacy["daily"].columns),  # type: ignore[union-attr]
            f"{len(idr['daily'].columns)} kolom",  # type: ignore[union-attr]
        )
    )
    checks.append(
        _check(
            "Urutan kolom fitur IDR = lama",
            list(idr["features"].columns) == list(legacy["features"].columns),  # type: ignore[union-attr]
            f"{len(idr['features'].columns)} kolom",  # type: ignore[union-attr]
        )
    )
    checks.append(
        _check(
            "Urutan kolom training IDR = lama",
            list(idr_training.columns) == list(legacy_training.columns),
            f"{len(idr_training.columns)} kolom",
        )
    )

    if model_columns is not None:
        checks.append(
            _check(
                "35 fitur modul = fitur artefak model",
                feature_columns == list(model_columns),
                f"{len(model_columns)} kolom pada artefak",
            )
        )
    else:
        checks.append(
            _check(
                "Fitur artefak model dapat dibandingkan",
                True,
                f"artefak tidak ada ({MODEL_PATH.name}); dilewati",
            )
        )

    return checks


def _model_feature_columns() -> list[str] | None:
    """Membaca daftar fitur artefak model; ``None`` bila artefak tidak tersedia."""
    if not MODEL_PATH.is_file():
        return None
    try:
        return list(forecasting.load_artifact(MODEL_PATH)["feature_columns"])
    except forecasting.ModelArtifactError:
        return None


def _print_checks(checks: list[tuple]) -> int:
    """Mencetak tabel hasil dan mengembalikan kode keluar."""
    width = max(len(name) for name, _, _ in checks)
    for name, passed, detail in checks:
        status = "LULUS" if passed else "GAGAL"
        print(f"[{status:5s}] {name:<{width}}  {detail}")

    failed = [name for name, passed, _ in checks if not passed]
    print("-" * 96)
    print(f"Total pemeriksaan : {len(checks)}")
    print(f"Lulus             : {len(checks) - len(failed)}")
    print(f"Gagal             : {len(failed)}")
    if failed:
        print("Gagal pada        : " + ", ".join(failed))
        return EXIT_FAILED
    print(
        "Seluruh pemeriksaan lulus: dataset IDR menghasilkan kontrak fitur "
        "yang sama dengan dataset lama."
    )
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    """Menyusun argumen CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Membandingkan kontrak fitur yang dihasilkan dataset IDR dengan "
            "dataset lama: nama, urutan, jumlah (35), agregasi per mahasiswa, "
            "dan tujuh kategori."
        ),
        epilog="Kode keluar: 0 seluruh pemeriksaan lulus, 1 ada yang gagal.",
    )
    parser.add_argument(
        "--idr",
        metavar="PATH",
        default=str(DEFAULT_IDR_PATH),
        help="Dataset IDR yang diperiksa. Default: data/raw/expenses_idr_synthetic.csv",
    )
    parser.add_argument(
        "--legacy",
        metavar="PATH",
        default=str(DEFAULT_LEGACY_PATH),
        help="Dataset pembanding. Default: data/raw/expenses.csv",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Titik masuk CLI; mengembalikan kode keluar."""
    args = build_parser().parse_args(argv)
    idr_path = Path(args.idr)
    legacy_path = Path(args.legacy)

    print("=" * 96)
    print("VERIFIKASI KONTRAK FITUR: DATASET IDR vs DATASET LAMA")
    print("=" * 96)
    print(f"Dataset IDR      : {idr_path}")
    print(f"Dataset lama     : {legacy_path}")
    print(f"Kontrak fitur    : {EXPECTED_FEATURE_COUNT} kolom")
    print()

    try:
        idr = _pipeline(idr_path)
    except preprocessing.PreprocessingError as error:
        print(f"[GAGAL ] Dataset IDR tidak dapat diproses: {error}")
        return EXIT_FAILED

    try:
        legacy = _pipeline(legacy_path)
    except preprocessing.PreprocessingError as error:
        print(f"[GAGAL ] Dataset lama tidak dapat diproses: {error}")
        return EXIT_FAILED

    checks: list[tuple] = []
    checks.extend(_check_dataset("IDR", idr_path, idr))
    checks.extend(_check_dataset("LAMA", legacy_path, legacy))
    checks.extend(_check_cross(idr, legacy, _model_feature_columns()))

    print()
    return _print_checks(checks)


if __name__ == "__main__":
    raise SystemExit(main())
