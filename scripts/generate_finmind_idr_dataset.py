"""Menghasilkan dataset transaksi sintetis bernominal IDR untuk FinMind-ML.

Skrip ini adalah **generator** dataset
``data/raw/expenses_idr_synthetic.csv``. Dataset lama ``data/raw/expenses.csv``
berasal dari proyek Student Expense Tracker dengan nominal INR dan **tidak
disentuh** oleh skrip ini; keduanya sengaja hidup berdampingan agar dataset lama
tetap dapat dipakai sebagai referensi dan pembanding.

Dataset yang dihasilkan:

- 30 mahasiswa sintetis (``SYNTH_001`` … ``SYNTH_030``).
- Periode satu tahun penuh: 2025-01-01 s.d. 2025-12-31.
- Tujuh kategori resmi FinMind, sama persis dengan
  ``finmind_ml.preprocessing.RAW_CATEGORIES``.
- Nominal dalam **Rupiah utuh** (tanpa sen pecahan), sehingga penjumlahan pada
  satuan sen di praproses tidak menyisakan galat floating point.

Cara pakai (dari akar repo)::

    python scripts/generate_finmind_idr_dataset.py
    python scripts/generate_finmind_idr_dataset.py --seed 42 --overwrite
    python scripts/generate_finmind_idr_dataset.py --output /tmp/coba.csv

**Determinisme.** Seluruh keacakan berasal dari satu ``random.Random`` yang
di-seed. ``--seed`` sama + parameter sama → berkas byte-identik. Skrip ini tidak
memakai ``numpy.random`` global, ``hash()``, maupun ``time``, sehingga hasilnya
tidak bergantung pada jam dinding atau nomor proses.

**Batas yang disengaja.** Angka di bawah adalah **asumsi generator**, bukan
deskripsi perilaku mahasiswa Indonesia. Tujuannya menyediakan data yang
strukturnya benar dan distribusinya wajar untuk menguji pipeline, bukan untuk
menarik kesimpulan tentang pengeluaran nyata.

Kode keluar: 0 berhasil, 1 gagal (mis. berkas tujuan sudah ada tanpa
``--overwrite``).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from finmind_ml import preprocessing

DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "expenses_idr_synthetic.csv"

#: Tanggal mulai dan berakhir periode dataset (inklusif).
START_DATE = "2025-01-01"
END_DATE = "2025-12-31"

#: Format tanggal pada CSV. Ditulis eksplisit agar tidak bergantung pada locale.
DATE_FORMAT = "%Y-%m-%d"

#: Jumlah mahasiswa sintetis dan awalan identitasnya.
STUDENT_COUNT = 30
STUDENT_PREFIX = "SYNTH"

#: Seed bawaan. Nilai ini ikut menentukan isi dataset yang dipakai repo.
DEFAULT_SEED = 20250101

#: Kategori diambil dari praproses agar tidak pernah ada dua daftar kategori.
CATEGORIES = tuple(preprocessing.RAW_CATEGORIES)

#: Peluang dasar tiap kategori per transaksi, **sebelum** penyesuaian per
#: mahasiswa dan per akhir pekan. Urutan mengikuti ``CATEGORIES``.
BASE_WEIGHTS = {
    "Food": 0.720,
    "Transport": 0.170,
    "Clothing": 0.008,
    "Utilities": 0.012,
    "Entertainment": 0.045,
    "Medical": 0.007,
    "Stationery": 0.038,
}

#: Rentang nominal per kategori (minimum, maksimum) dalam Rupiah. Dipilih agar
#: kategori "lumpy" seperti Utilities dan Clothing punya sebaran lebar, sementara
#: Food dan Transport sempit — pola yang wajar untuk pengeluaran harian.
AMOUNT_RANGES = {
    "Food": (3_000, 43_000),
    "Transport": (5_000, 35_000),
    "Clothing": (20_000, 277_000),
    "Utilities": (70_000, 424_000),
    "Entertainment": (10_000, 132_000),
    "Medical": (10_000, 193_000),
    "Stationery": (5_000, 77_000),
}

#: Kelipatan pembulatan nominal. 1.000 Rupiah menjaga nominal tetap utuh dan
#: membuat nilai yang berulang (duplikat persis) mungkin muncul secara wajar.
AMOUNT_STEP = 1_000

#: Jumlah transaksi per mahasiswa per hari: (peluang, jumlah). Dirancang agar
#: total transaksi mendekati 30.000 (sekitar 1.000 per mahasiswa per tahun),
#: dengan 2-3 transaksi per hari sebagai pola paling umum.
DAILY_COUNT_CHOICES = ((0.016, 1), (0.360, 2), (0.505, 3), (0.105, 4), (0.014, 5))


def build_calendar() -> list[pd.Timestamp]:
    """Mengembalikan seluruh tanggal periode, berurutan menaik."""
    return list(pd.date_range(START_DATE, END_DATE, freq="D"))


def student_ids(count: int = STUDENT_COUNT) -> list[str]:
    """Membentuk identitas mahasiswa sintetis, mis. ``SYNTH_001``."""
    width = max(3, len(str(count)))
    return [f"{STUDENT_PREFIX}_{index:0{width}d}" for index in range(1, count + 1)]


def pick_daily_count(rng: random.Random) -> int:
    """Mengundi jumlah transaksi dalam satu hari untuk satu mahasiswa."""
    threshold = rng.random()
    cumulative = 0.0
    for probability, count in DAILY_COUNT_CHOICES:
        cumulative += probability
        if threshold < cumulative:
            return count
    return DAILY_COUNT_CHOICES[-1][1]


def student_weights(rng: random.Random) -> dict[str, float]:
    """Menggeser peluang kategori sedikit per mahasiswa.

    Setiap mahasiswa mendapat pengganda berbeda sehingga proporsi kategori tidak
    seragam antar mahasiswa — meniru perbedaan kebiasaan, bukan satu pola global.
    Pengganda Food dan Transport dijaga agar Food tetap paling dominan.
    """
    weights: dict[str, float] = {}
    for category in CATEGORIES:
        if category == "Food":
            multiplier = rng.uniform(0.92, 1.07)
        elif category == "Transport":
            multiplier = rng.uniform(0.82, 1.15)
        else:
            multiplier = rng.uniform(0.70, 1.35)
        weights[category] = BASE_WEIGHTS[category] * multiplier
    return weights


def weekend_adjusted(weights: dict[str, float], is_weekend: bool) -> dict[str, float]:
    """Menaikkan porsi Food saat akhir pekan dan menurunkan Transport.

    Akhir pekan tidak ada perjalanan ke kampus, sehingga pola ini masuk akal
    sekaligus membuat data punya variasi harian yang dapat dipelajari model.
    """
    if not is_weekend:
        return weights
    adjusted = dict(weights)
    adjusted["Food"] *= 1.12
    adjusted["Transport"] *= 0.75
    return adjusted


def pick_category(rng: random.Random, weights: dict[str, float]) -> str:
    """Mengundi satu kategori sesuai bobot yang sudah disesuaikan."""
    names = list(weights)
    return rng.choices(names, weights=[weights[name] for name in names], k=1)[0]


def pick_amount(rng: random.Random, category: str) -> int:
    """Mengundi nominal bulat dalam Rupiah untuk satu kategori.

    Sebaran sengaja tidak seragam: dipakai gabungan dua undian agar nilai dekat
    batas bawah lebih sering muncul (pengeluaran harian) tanpa menghilangkan
    ekor panjang (pengeluaran besar seperti utilitas bulanan).
    """
    low, high = AMOUNT_RANGES[category]
    steps = max(1, (high - low) // AMOUNT_STEP)
    # minimum dua undian -> condong ke bawah, tetapi tetap menjangkau maksimum
    offset = min(rng.randint(0, steps), rng.randint(0, steps))
    return low + offset * AMOUNT_STEP


def build_frame(seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Membangun tabel transaksi lengkap secara deterministik.

    Returns:
        DataFrame empat kolom ``date, student, category, amount`` yang sudah
        diurutkan menurut tanggal dan mahasiswa.
    """
    rng = random.Random(seed)
    dates = build_calendar()
    students = student_ids()

    weights_by_student = {student: student_weights(rng) for student in students}

    rows: list[dict[str, object]] = []
    for date in dates:
        is_weekend = date.dayofweek >= 5
        for student in students:
            weights = weekend_adjusted(weights_by_student[student], is_weekend)
            for _ in range(pick_daily_count(rng)):
                category = pick_category(rng, weights)
                rows.append(
                    {
                        "date": date.strftime(DATE_FORMAT),
                        "student": student,
                        "category": category,
                        "amount": float(pick_amount(rng, category)),
                    }
                )

    frame = pd.DataFrame(rows, columns=list(preprocessing.RAW_COLUMNS))
    return frame.sort_values(
        ["date", "student", "category"], kind="stable"
    ).reset_index(drop=True)


def write_csv(frame: pd.DataFrame, path: Path, overwrite: bool) -> None:
    """Menulis berkas CSV, atau berhenti bila berkas sudah ada.

    Raises:
        SystemExit: kode 1 bila berkas tujuan sudah ada dan ``overwrite`` salah.
    """
    if path.exists() and not overwrite:
        print(f"[GAGAL] Berkas tujuan sudah ada: {path}")
        print("Pakai --overwrite bila memang ingin menimpanya.")
        raise SystemExit(1)

    path.parent.mkdir(parents=True, exist_ok=True)
    # float_format="%.2f" menjaga bentuk nominal seperti dataset yang dipakai
    # repo (23000.00) sekaligus memastikan praproses membaca dua angka desimal.
    frame.to_csv(path, index=False, float_format="%.2f", date_format=DATE_FORMAT)


def summarize(frame: pd.DataFrame) -> dict[str, object]:
    """Menghitung angka ringkasan yang dicetak setelah pembentukan dataset."""
    amounts = pd.to_numeric(frame["amount"], errors="coerce")
    per_student = frame.groupby("student").size()
    shares = frame["category"].value_counts(normalize=True).mul(100).round(2)
    return {
        "rows": len(frame),
        "students": int(frame["student"].nunique()),
        "start": frame["date"].min(),
        "end": frame["date"].max(),
        "days": int(frame["date"].nunique()),
        "total": float(amounts.sum()),
        "minimum": float(amounts.min()),
        "maximum": float(amounts.max()),
        "duplicates": int(frame.duplicated().sum()),
        "per_student_min": int(per_student.min()),
        "per_student_max": int(per_student.max()),
        "shares": shares,
    }


def print_summary(frame: pd.DataFrame, path: Path) -> None:
    """Mencetak ringkasan dataset hasil pembentukan."""
    stats = summarize(frame)
    print("-" * 90)
    print("RINGKASAN DATASET YANG DIHASILKAN")
    print(f"Berkas tujuan       : {path}")
    print(f"Jumlah transaksi    : {stats['rows']:,}")
    print(f"Jumlah mahasiswa    : {stats['students']}")
    print(f"Periode             : {stats['start']} s.d. {stats['end']} ({stats['days']} hari)")
    print(
        f"Transaksi/mahasiswa : {stats['per_student_min']:,} s.d. "
        f"{stats['per_student_max']:,}"
    )
    print(f"Total nominal       : {stats['total']:,.2f} IDR")
    print(f"Rentang nominal     : {stats['minimum']:,.0f} - {stats['maximum']:,.0f} IDR")
    print(f"Baris duplikat persis: {stats['duplicates']:,} (wajar, tidak dihapus)")
    print()
    print("PORSI TRANSAKSI PER KATEGORI")
    for category in CATEGORIES:
        share = float(stats["shares"].get(category, 0.0))
        print(f"  {category:<15} {share:6.2f}%")


def build_parser() -> argparse.ArgumentParser:
    """Menyusun argumen CLI beserta bantuan berbahasa Indonesia."""
    parser = argparse.ArgumentParser(
        description=(
            "Menghasilkan dataset transaksi sintetis bernominal IDR "
            "(30 mahasiswa, tujuh kategori, periode 2025) untuk FinMind-ML."
        ),
        epilog=(
            "Dataset lama data/raw/expenses.csv tidak disentuh. "
            "Kode keluar: 0 berhasil, 1 gagal."
        ),
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Berkas CSV tujuan. Default: data/raw/expenses_idr_synthetic.csv",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed pengacakan; seed sama menghasilkan berkas identik. Default: {DEFAULT_SEED}",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Timpa berkas tujuan bila sudah ada.",
    )
    return parser


def main() -> int:
    """Titik masuk CLI; mengembalikan kode keluar."""
    args = build_parser().parse_args()
    output_path = Path(args.output)

    print("=" * 90)
    print("GENERATOR DATASET TRANSAKSI IDR - FINMIND ML")
    print("=" * 90)
    print(f"Seed           : {args.seed}")

    frame = build_frame(args.seed)

    if not output_path.exists():
        print(f"Berkas tujuan  : {output_path} (baru)")
    else:
        print(f"Berkas tujuan  : {output_path}")

    write_csv(frame, output_path, args.overwrite)
    print_summary(frame, output_path)

    print()
    print(
        "CATATAN: seluruh angka di atas adalah asumsi generator, bukan data nyata. "
        "Jalankan"
    )
    print(
        "scripts/validate_idr_dataset.py untuk memeriksa kelayakan dataset sebelum "
        "praproses."
    )
    print()
    print("GENERATOR BERHASIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
