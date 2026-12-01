"""Memeriksa kualitas dataset transaksi bernominal IDR sebelum masuk praproses.

Skrip ini adalah **gerbang** antara generator dataset dan pipeline FinMind-ML:
dataset yang akan dipakai untuk praproses dan pelatihan harus lolos pemeriksaan
di sini lebih dulu. Pemeriksaan sengaja dipisahkan dari notebook dan skrip
pelatihan supaya setiap dataset baru (termasuk kelak data asli, bukan sintetis)
dapat diperiksa dengan cara yang sama.

Isi pemeriksaan:

1. **Struktur berkas.** Berkas ada, dapat dibaca, tidak kosong, memuat kolom
   wajib ``date, student, category, amount``, dan tidak membawa kolom tak dikenal.
2. **Skema dan tanggal.** Tanggal wajib berformat ``YYYY-MM-DD`` dan dapat
   diurai; nama mahasiswa serta kategori tidak kosong.
3. **Nilai bernilai.** Tidak ada nilai kosong, tidak ada nominal negatif atau
   nol, dan tidak ada nominal dengan lebih dari dua angka desimal.
4. **Tujuh kategori resmi.** Seluruh transaksi memakai tepat tujuh kategori
   ``Food, Transport, Clothing, Utilities, Entertainment, Medical, Stationery``
   — termasuk pemeriksaan bahwa **tidak ada** kategori resmi yang hilang.
5. **Statistik dan distribusi.** Jumlah transaksi, jumlah mahasiswa, periode,
   hari per mahasiswa, distribusi per kategori, statistik nominal keseluruhan,
   dan statistik nominal **per kategori**.
6. **Gerbang pipeline.** Validasi diulang memakai
   :func:`finmind_ml.preprocessing.validate_transactions` — aturan yang sama
   dengan yang dipakai praproses dan API — sehingga dataset dinyatakan layak
   hanya bila benar-benar diterima oleh pipeline.

Pemeriksaan tambahan yang hanya **dilaporkan**, bukan digagalkan:

- **Duplikat persis.** Beberapa baris identik seluruh kolomnya tidak selalu
  berarti kesalahan: dua transaksi Food pada hari yang sama dengan kategori dan
  nominal sama adalah kejadian yang wajar, dan praproses menjumlahkannya. Baris
  seperti ini bukan data hilang, sehingga skrip tidak menghapusnya; keputusan
  menghapus atau mempertahankan ada pada pemilik data.
- **Outlier nominal per kategori.** Diukur dengan pagar IQR (1,5 x IQR) per
  kategori. Pengeluaran *lumpy* (biaya medis, utilitas bulanan) memang wajar
  menghasilkan outlier; angka ini bahan pemeriksaan, bukan alasan menolak.

**Batas yang disengaja.** Dataset ini **sintetis**. Distribusi nominal per
kategori yang dilaporkan adalah **asumsi generator**
(``scripts/generate_finmind_idr_dataset.py``), bukan deskripsi pengeluaran
mahasiswa Indonesia.

Cara pakai (dari akar repo)::

    python scripts/validate_idr_dataset.py
    python scripts/validate_idr_dataset.py --data data/raw/expenses_idr_synthetic.csv
    python scripts/validate_idr_dataset.py --no-report --no-json

Keluaran:

- **JSON** ``outputs/validation/idr_dataset_validation.json`` — ringkasan
  terstruktur (jumlah transaksi, mahasiswa, periode, distribusi kategori,
  statistik nominal, hasil setiap pemeriksaan). Ditulis **juga** ketika
  pemeriksaan gagal, supaya kegagalan terekam; lihat kunci ``status``.
- **Markdown** ``outputs/reports/dataset_idr_validation_report.md`` — versi
  naratif dari data yang sama, untuk dibaca manusia.

Kode keluar: 0 seluruh pemeriksaan lulus, 1 ada pemeriksaan yang gagal.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from finmind_ml import preprocessing

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "expenses_idr_synthetic.csv"
DEFAULT_JSON_PATH = (
    PROJECT_ROOT / "outputs" / "validation" / "idr_dataset_validation.json"
)
DEFAULT_REPORT_PATH = (
    PROJECT_ROOT / "outputs" / "reports" / "dataset_idr_validation_report.md"
)

#: Kolom CSV yang diwajibkan; urutannya juga menjadi urutan yang diharapkan.
REQUIRED_COLUMNS = tuple(preprocessing.RAW_COLUMNS)

#: Tujuh kategori resmi FinMind, diambil langsung dari praproses agar tidak
#: pernah ada dua daftar kategori yang bercabang.
EXPECTED_CATEGORIES = tuple(preprocessing.RAW_CATEGORIES)

#: Format tanggal yang diwajibkan. Diperiksa pada string mentah, bukan hanya
#: lewat hasil konversi, agar ``01/02/2025`` atau ``2025-1-1`` ikut tertangkap.
DATE_FORMAT = "%Y-%m-%d"

#: Pagar outlier per kategori (kelipatan IQR). Dipakai hanya untuk pelaporan.
OUTLIER_IQR_FACTOR = 1.5

EXIT_OK = 0
EXIT_FAILED = 1


# =============================================================================
# Wadah hasil pemeriksaan
# =============================================================================
@dataclass
class Check:
    """Satu butir pemeriksaan beserta hasilnya.

    Attributes:
        name: Nama pemeriksaan yang dicetak apa adanya.
        passed: ``True`` bila pemeriksaan lulus.
        detail: Keterangan singkat; pada kegagalan berisi sebabnya.
    """

    name: str
    passed: bool
    detail: str


@dataclass
class ValidationResult:
    """Kumpulan hasil pemeriksaan untuk satu berkas dataset."""

    checks: list[Check] = field(default_factory=list)
    frame: pd.DataFrame | None = None

    def add(self, name: str, passed: bool, detail: str) -> None:
        """Mencatat satu hasil pemeriksaan."""
        self.checks.append(Check(name=name, passed=bool(passed), detail=detail))

    @property
    def ok(self) -> bool:
        """``True`` bila seluruh pemeriksaan lulus."""
        return all(check.passed for check in self.checks)

    @property
    def failed(self) -> list[Check]:
        """Daftar pemeriksaan yang gagal, untuk ringkasan kegagalan."""
        return [check for check in self.checks if not check.passed]


class ValidationError(RuntimeError):
    """Berkas tidak dapat dibaca sehingga pemeriksaan tidak dapat dilanjutkan."""


def sample_values(values: pd.Series, limit: int = 3) -> str:
    """Menggabungkan beberapa nilai unik menjadi teks contoh untuk pesan galat.

    Nilai dibaca sebagai objek apa adanya lalu dikonversi ke ``str`` Python
    biasa, sehingga teks pandas, numpy scalar, dan ``pd.NA`` dapat dicetak
    tanpa galat tipe. Nilai kosong ditampilkan sebagai ``(kosong)`` supaya
    penyebabnya langsung terbaca.
    """
    unique = pd.unique(values.to_numpy(dtype=object))
    samples = []
    for value in list(unique)[:limit]:
        samples.append("(kosong)" if pd.isna(value) else str(value))
    return ", ".join(samples)


def format_label() -> str:
    """Label format tanggal untuk pesan terminal dan laporan (mis. ``YYYY-MM-DD``)."""
    return DATE_FORMAT.replace("%Y", "YYYY").replace("%m", "MM").replace("%d", "DD")


# =============================================================================
# Pemuatan dan pemeriksaan struktur
# =============================================================================
def load_frame(path: Path) -> pd.DataFrame:
    """Membaca CSV sebagai teks apa adanya.

    Seluruh kolom dibaca sebagai ``str`` agar pemeriksaan format tanggal dan
    desimal terjadi pada teks mentah — konversi lebih awal dapat menyembunyikan
    penulisan seperti ``2025-1-1`` atau ``1.000,00``.

    Raises:
        ValidationError: berkas tidak ada, kosong, atau tidak dapat diurai.
    """
    if not path.is_file():
        raise ValidationError(f"Berkas dataset tidak ditemukan: {path}")

    try:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    except pd.errors.EmptyDataError as error:
        raise ValidationError(f"Berkas dataset kosong (tanpa header): {path}") from error
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValidationError(
            f"Berkas dataset tidak dapat diurai sebagai CSV: {path} ({error})"
        ) from error

    if raw.empty:
        raise ValidationError(f"Berkas dataset tidak memiliki baris data: {path}")
    return raw


def check_structure(result: ValidationResult, raw: pd.DataFrame) -> None:
    """Memeriksa kolom wajib, kolom tak dikenal, dan urutan kolom."""
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    result.add(
        "Kolom wajib tersedia",
        not missing,
        f"{len(REQUIRED_COLUMNS)} kolom wajib lengkap"
        if not missing
        else "kolom hilang: " + ", ".join(missing),
    )

    unknown = [str(column) for column in raw.columns if column not in REQUIRED_COLUMNS]
    result.add(
        "Tidak ada kolom tak dikenal",
        not unknown,
        ", ".join(REQUIRED_COLUMNS)
        if not unknown
        else "kolom tak dikenal: " + ", ".join(unknown),
    )

    result.add(
        "Urutan kolom sesuai kontrak",
        list(raw.columns) == list(REQUIRED_COLUMNS),
        ", ".join(str(column) for column in raw.columns),
    )


# =============================================================================
# Pemeriksaan isi: nilai kosong, tanggal, nominal
# =============================================================================
def check_text_columns(result: ValidationResult, raw: pd.DataFrame) -> pd.DataFrame:
    """Memeriksa nilai kosong dan format tanggal, lalu mengembalikan tabel bersih.

    Nilai kosong diperiksa **sebelum** spasi tepi dibuang, tetapi sel berisi
    spasi saja (mis. ``"   "``) dihitung kosong karena tidak membawa informasi.

    Returns:
        DataFrame empat kolom yang tanggalnya sudah bertipe ``datetime64``.
    """
    frame = raw.loc[:, list(REQUIRED_COLUMNS)].copy()
    for column in REQUIRED_COLUMNS:
        frame[column] = frame[column].astype("string").str.strip()

    null_counts = {column: int(frame[column].isna().sum()) for column in REQUIRED_COLUMNS}
    total_null = sum(null_counts.values())
    result.add(
        "Tidak ada nilai kosong",
        total_null == 0,
        "seluruh kolom terisi"
        if total_null == 0
        else "nilai kosong: "
        + ", ".join(f"{column}={count}" for column, count in null_counts.items() if count),
    )

    blank_students = int((frame["student"].fillna("") == "").sum())
    result.add(
        "Nama mahasiswa tidak kosong",
        blank_students == 0,
        "seluruh baris memiliki nama mahasiswa"
        if blank_students == 0
        else f"{blank_students} baris tanpa nama mahasiswa",
    )

    blank_categories = int((frame["category"].fillna("") == "").sum())
    result.add(
        "Kategori tidak kosong",
        blank_categories == 0,
        "seluruh baris memiliki kategori"
        if blank_categories == 0
        else f"{blank_categories} baris tanpa kategori",
    )

    # Diperiksa pada teks mentah: konversi saja dapat meloloskan penulisan
    # seperti `2025-1-1` atau `04/01/2025` yang terbaca sebagai tanggal lain.
    raw_dates = frame["date"].fillna("")
    iso_mask = raw_dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    misformatted = int((~iso_mask).sum())
    result.add(
        f"Tanggal berformat {format_label()}",
        misformatted == 0,
        f"seluruh {len(frame):,} tanggal berformat YYYY-MM-DD"
        if misformatted == 0
        else f"{misformatted} tanggal tidak berformat YYYY-MM-DD, mis. "
        + sample_values(raw_dates.loc[~iso_mask]),
    )

    if misformatted:
        return frame

    parsed = pd.to_datetime(frame["date"], format=DATE_FORMAT, errors="coerce")
    not_on_calendar = parsed.isna()
    unparseable = int(not_on_calendar.sum())
    result.add(
        "Tanggal ada pada kalender",
        unparseable == 0,
        f"{len(frame):,} tanggal valid"
        if unparseable == 0
        else f"{unparseable} tanggal tidak ada pada kalender, mis. "
        + sample_values(frame.loc[not_on_calendar, "date"]),
    )
    return frame.assign(date=parsed)


def check_amounts(result: ValidationResult, frame: pd.DataFrame) -> pd.DataFrame:
    """Memeriksa nominal: terbaca angka, positif, dan maksimal dua desimal."""
    numeric = pd.to_numeric(frame["amount"], errors="coerce")
    invalid_mask = numeric.isna()
    unreadable = int(invalid_mask.sum())
    result.add(
        "Nominal terbaca sebagai angka",
        unreadable == 0,
        f"{len(numeric):,} nominal berupa angka"
        if unreadable == 0
        else f"{unreadable} nominal bukan angka, mis. "
        + sample_values(frame.loc[invalid_mask, "amount"]),
    )

    if unreadable:
        return frame

    negative = int((numeric < 0).sum())
    result.add(
        "Tidak ada nominal negatif",
        negative == 0,
        f"nominal minimum {numeric.min():,.2f}"
        if negative == 0
        else f"{negative} baris bernominal negatif (minimum {numeric.min():,.2f})",
    )

    zero = int((numeric == 0).sum())
    result.add(
        "Tidak ada nominal nol",
        zero == 0,
        "seluruh nominal lebih dari nol" if zero == 0 else f"{zero} baris bernominal 0",
    )

    # Nominal berlebih desimal menandakan generator/konversi yang menghasilkan
    # pecahan sen. Praproses menolaknya karena penjumlahan memakai satuan sen
    # (int64) agar tidak ada sisa floating point.
    cents = numeric * 100
    deviation = float((cents - cents.round()).abs().max())
    result.add(
        "Nominal maksimal dua angka desimal",
        deviation <= 1e-6,
        "seluruh nominal berupa rupiah utuh"
        if deviation <= 1e-6
        else f"simpangan maksimum {deviation:.2e} sen dari rupiah utuh",
    )

    return frame.assign(amount=numeric)


# =============================================================================
# Pemeriksaan tujuh kategori resmi
# =============================================================================
def check_categories(result: ValidationResult, frame: pd.DataFrame) -> None:
    """Memastikan seluruh kategori dikenali dan ketujuhnya hadir."""
    found = set(frame["category"].dropna().unique())

    unknown = sorted(str(value) for value in found - set(EXPECTED_CATEGORIES))
    result.add(
        "Tidak ada kategori tak dikenal",
        not unknown,
        f"{len(found)} kategori dikenali"
        if not unknown
        else "kategori di luar daftar resmi: " + ", ".join(unknown),
    )

    missing = [category for category in EXPECTED_CATEGORIES if category not in found]
    result.add(
        "Tujuh kategori resmi terwakili",
        not missing,
        f"seluruh {len(EXPECTED_CATEGORIES)} kategori memiliki transaksi"
        if not missing
        else "kategori tanpa satu pun transaksi: " + ", ".join(missing),
    )

    # Ditulis berbeda hanya karena beda huruf besar-kecil ("food" vs "Food").
    # Kasus ini lolos pemeriksaan "tak dikenal" di atas, tetapi akan menyebar
    # menjadi kolom fitur terpisah bila lolos ke praproses.
    case_variants = sorted(
        {
            str(value)
            for value in found
            if value not in EXPECTED_CATEGORIES
            and str(value).lower() in {category.lower() for category in EXPECTED_CATEGORIES}
        }
    )
    result.add(
        "Penulisan kategori konsisten (peka huruf besar-kecil)",
        not case_variants,
        "seluruh kategori ditulis sesuai daftar resmi"
        if not case_variants
        else "penulisan berbeda huruf besar-kecil: " + ", ".join(case_variants),
    )


def check_pipeline_accepts(result: ValidationResult, raw: pd.DataFrame) -> None:
    """Menjalankan praproses sungguhan atas tabel mentah.

    Tabel yang diuji adalah tabel **mentah** (belum dibersihkan skrip ini), agar
    normalisasi milik praproses sendiri ikut teruji. Dengan begitu dataset
    dinyatakan layak hanya bila benar-benar diterima pipeline, bukan sekadar
    lolos pemeriksaan skrip ini.
    """
    try:
        accepted = preprocessing.validate_transactions(raw)
    except preprocessing.PreprocessingError as error:
        result.add("Dataset diterima praproses", False, str(error))
        return

    discarded = len(raw) - len(accepted)
    result.add(
        "Dataset diterima praproses",
        discarded == 0,
        f"{len(accepted):,} baris lolos validate_transactions tanpa dibuang"
        if discarded == 0
        else f"{discarded} baris hilang saat praproses ({len(accepted):,} diterima)",
    )


# =============================================================================
# Statistik dan distribusi
# =============================================================================
def summarize_amount_series(amounts: pd.Series) -> pd.Series:
    """Statistik deskriptif nominal dengan label berbahasa Indonesia."""
    return pd.Series(
        {
            "jumlah_transaksi": int(amounts.count()),
            "rata_rata": float(amounts.mean()),
            "std": float(amounts.std(ddof=1)),
            "min": float(amounts.min()),
            "q1": float(amounts.quantile(0.25)),
            "median": float(amounts.median()),
            "q3": float(amounts.quantile(0.75)),
            "max": float(amounts.max()),
            "total": float(amounts.sum()),
        }
    )


def summarize_dataset(frame: pd.DataFrame) -> dict[str, object]:
    """Menghitung ringkasan tingkat dataset.

    ``coverage_pct`` membandingkan jumlah transaksi dengan jumlah sel
    mahasiswa-hari. Nilai di atas 100% berarti satu mahasiswa rata-rata mencatat
    lebih dari satu transaksi per hari — bukan kesalahan, karena Food dan
    Transport memang sering tercatat beberapa kali dalam sehari.
    """
    dates = frame["date"]
    students = frame["student"].nunique()
    calendar_days = int((dates.max() - dates.min()).days) + 1
    expected_cells = students * calendar_days
    active_days = frame.groupby("student")["date"].nunique()
    month_counts = (
        dates.dt.strftime("%Y-%m")
        .value_counts()
        .sort_index()
        .to_dict()
    )

    return {
        "rows": len(frame),
        "students": int(students),
        "start": dates.min(),
        "end": dates.max(),
        "calendar_days": calendar_days,
        "expected_rows": expected_cells,
        "coverage_pct": (len(frame) / expected_cells * 100) if expected_cells else 0.0,
        "active_days_min": int(active_days.min()),
        "active_days_max": int(active_days.max()),
        "duplicates": int(frame.duplicated().sum()),
        "total_amount": float(frame["amount"].sum()),
        "month_counts": month_counts,
        "amount_stats": summarize_amount_series(frame["amount"]),
    }


def summarize_describe(frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Statistik ``describe()`` per kategori, seperti diminta prosedur TAHAP 2.

    ``frame.groupby("category")["amount"].describe()`` menghasilkan hitungan,
    rata-rata, simpangan baku, min, kuartil, dan maks untuk setiap kategori.
    Bagian ini melengkapai :func:`summarize_categories` (yang menambah porsi dan
    outlier) dengan bentuk keluaran ``describe()`` apa adanya, supaya angka pada
    JSON dapat dicocokkan langsung dengan perintah pandas yang dicantumkan pada
    prosedur.

    Kategori resmi yang tidak muncul di dataset tetap disertakan dengan nilai
    ``0``/``None``; lihat :func:`check_categories` untuk status lulusnya.
    """
    described = (
        frame.groupby("category")["amount"]
        .describe()
        .reindex(list(EXPECTED_CATEGORIES))
    )
    result: dict[str, dict[str, float | int]] = {}
    for category, row in described.iterrows():
        entry: dict[str, float | int] = {}
        for column in ("count", "mean", "std", "min", "25%", "50%", "75%", "max"):
            value = row.get(column)
            if value is None or pd.isna(value):
                entry[column] = 0 if column == "count" else None  # type: ignore[assignment]
            else:
                entry[column] = int(value) if column == "count" else float(value)
        result[str(category)] = entry
    return result


def category_value_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Jumlah transaksi per kategori lewat ``value_counts()``.

    Kategori resmi yang tidak terwakili dimunculkan sebagai ``0`` agar
    hilangnya satu kategori tidak lolos dari pandangan pembaca laporan.
    """
    counts = frame["category"].value_counts()
    return {
        category: int(counts.get(category, 0)) for category in EXPECTED_CATEGORIES
    }


def summarize_categories(frame: pd.DataFrame) -> pd.DataFrame:
    """Menghitung statistik per kategori, urut sesuai daftar kategori resmi.

    Kolom ``outlier_iqr`` menghitung baris di luar pagar
    ``[Q1 - 1,5*IQR, Q3 + 1,5*IQR]`` kategori tersebut. Angka ini bahan
    pemeriksaan, bukan dasar menolak baris.
    """
    total_amount = float(frame["amount"].sum())
    total_rows = len(frame)
    rows: list[dict[str, object]] = []

    for category in EXPECTED_CATEGORIES:
        amounts = frame.loc[frame["category"] == category, "amount"]
        count = int(amounts.count())
        if count:
            q1 = float(amounts.quantile(0.25))
            q3 = float(amounts.quantile(0.75))
            iqr = q3 - q1
            low = q1 - OUTLIER_IQR_FACTOR * iqr
            high = q3 + OUTLIER_IQR_FACTOR * iqr
            outliers = int(((amounts < low) | (amounts > high)).sum())
            mean = float(amounts.mean())
            median = float(amounts.median())
            std = float(amounts.std(ddof=1)) if count > 1 else 0.0
            minimum = float(amounts.min())
            maximum = float(amounts.max())
            subtotal = float(amounts.sum())
        else:
            q1 = q3 = mean = median = std = minimum = maximum = subtotal = 0.0
            outliers = 0

        rows.append(
            {
                "category": category,
                "transactions": count,
                "share_transactions_pct": (count / total_rows * 100) if total_rows else 0.0,
                "total_amount": subtotal,
                "share_amount_pct": (subtotal / total_amount * 100)
                if total_amount
                else 0.0,
                "mean": mean,
                "median": median,
                "std": std,
                "min": minimum,
                "q1": q1,
                "q3": q3,
                "max": maximum,
                "outlier_iqr": outliers,
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "category",
            "transactions",
            "share_transactions_pct",
            "total_amount",
            "share_amount_pct",
            "mean",
            "median",
            "std",
            "min",
            "q1",
            "q3",
            "max",
            "outlier_iqr",
        ],
    )


def validate_dataset(
    path: Path,
) -> tuple[ValidationResult, dict[str, object] | None, pd.DataFrame | None]:
    """Menjalankan seluruh pemeriksaan atas satu berkas dataset.

    Returns:
        Tuple ``(result, summary, categories)``. ``summary`` dan ``categories``
        bernilai ``None`` bila ada pemeriksaan yang gagal, karena statistik atas
        data yang belum layak hanya menyesatkan.

    Raises:
        ValidationError: berkas tidak dapat dibaca.
    """
    result = ValidationResult()
    raw = load_frame(path)
    check_structure(result, raw)

    if not all(column in raw.columns for column in REQUIRED_COLUMNS):
        return result, None, None

    frame = check_text_columns(result, raw)
    frame = check_amounts(result, frame)
    check_categories(result, frame)
    # Tabel mentah (belum dibersihkan skrip ini) yang dikirim ke praproses,
    # supaya normalisasi praproses sendiri ikut teruji.
    check_pipeline_accepts(result, raw)

    if not result.ok or frame["date"].isna().any() or frame["amount"].isna().any():
        return result, None, None

    result.frame = frame
    return result, summarize_dataset(frame), summarize_categories(frame)


# =============================================================================
# Tampilan terminal
# =============================================================================
def print_checks(result: ValidationResult) -> None:
    """Mencetak satu baris per pemeriksaan beserta statusnya."""
    total = len(result.checks)
    width = max(len(check.name) for check in result.checks) if total else 0
    for index, check in enumerate(result.checks, start=1):
        status = "LULUS " if check.passed else "GAGAL "
        print(f"[{status}] {index:>2}/{total:<2} {check.name:<{width}}  {check.detail}")


def format_amount(value: float) -> str:
    """Format nominal Rupiah dengan pemisah ribuan dan dua desimal."""
    return f"{value:,.2f}"


def print_summary(summary: dict[str, object], categories: pd.DataFrame) -> None:
    """Mencetak ringkasan dataset dan statistik per kategori."""
    stats = summary["amount_stats"]
    print()
    print("-" * 96)
    print("RINGKASAN DATASET")
    print("-" * 96)
    print(f"Jumlah transaksi           : {summary['rows']:,}")
    print(f"Jumlah mahasiswa           : {summary['students']:,}")
    print(
        f"Periode                    : {summary['start']:%Y-%m-%d} s.d. "
        f"{summary['end']:%Y-%m-%d} ({summary['calendar_days']:,} hari)"
    )
    print(
        f"Hari aktif per mahasiswa   : {summary['active_days_min']:,} s.d. "
        f"{summary['active_days_max']:,} hari"
    )
    print(
        f"Cakupan mahasiswa-hari     : {summary['coverage_pct']:.2f}% "
        f"({summary['rows']:,} transaksi atas {summary['expected_rows']:,} sel)"
    )
    print(f"Baris duplikat persis      : {summary['duplicates']:,} (dilaporkan, tidak dihapus)")
    print()
    print("STATISTIK NOMINAL (IDR)")
    print(f"  Rata-rata                : {format_amount(stats['rata_rata'])}")
    print(f"  Simpangan baku           : {format_amount(stats['std'])}")
    print(f"  Minimum                  : {format_amount(stats['min'])}")
    print(f"  Kuartil 1                : {format_amount(stats['q1'])}")
    print(f"  Median                   : {format_amount(stats['median'])}")
    print(f"  Kuartil 3                : {format_amount(stats['q3'])}")
    print(f"  Maksimum                 : {format_amount(stats['max'])}")
    print(f"  Total                    : {format_amount(stats['total'])}")
    print()
    print("TRANSAKSI PER BULAN")
    month_counts = summary["month_counts"]
    for month, count in month_counts.items():
        print(f"  {month}                   : {count:,}")
    print()
    print("STATISTIK PER KATEGORI (IDR)")
    header = (
        f"  {'Kategori':<14}{'Transaksi':>10}{'Porsi':>9}"
        f"{'Rata-rata':>14}{'Median':>13}{'Minimum':>12}{'Maksimum':>13}{'Outlier':>9}"
    )
    print(header)
    for row in categories.itertuples(index=False):
        print(
            f"  {row.category:<14}{row.transactions:>10,}"
            f"{row.share_transactions_pct:>8.2f}%"
            f"{row.mean:>14,.2f}{row.median:>13,.2f}"
            f"{row.min:>12,.2f}{row.max:>13,.2f}{row.outlier_iqr:>9,}"
        )
    print()
    total_outliers = int(categories["outlier_iqr"].sum())
    print(
        f"  Total outlier IQR: {total_outliers:,} baris. Angka ini bahan pemeriksaan, "
        "bukan dasar menolak baris."
    )


def print_passed_note() -> None:
    """Mencetak catatan penutup setelah seluruh pemeriksaan lulus."""
    print()
    print("-" * 96)
    print("CATATAN")
    print("-" * 96)
    print("  Dataset ini sintetis. Distribusi di atas adalah asumsi generator")
    print("  (scripts/generate_finmind_idr_dataset.py), bukan data pengeluaran nyata.")
    print("  Laporan lengkap dapat ditulis dengan --report (bawaan: outputs/reports/).")


# =============================================================================
# Laporan Markdown
# =============================================================================
def format_report_path(path: Path) -> str:
    """Menampilkan path relatif terhadap akar repo bila memungkinkan."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def build_report_markdown(
    data_path: Path,
    result: ValidationResult,
    summary: dict[str, object] | None,
    categories: pd.DataFrame | None,
) -> str:
    """Menyusun isi laporan Markdown untuk satu kali pemeriksaan."""
    passed = sum(1 for check in result.checks if check.passed)
    total = len(result.checks)
    verdict = "LULUS" if result.ok else "GAGAL"

    lines: list[str] = []
    lines.append("# Laporan Validasi Dataset IDR")
    lines.append("")
    lines.append(
        "Dokumen ini dihasilkan otomatis oleh `scripts/validate_idr_dataset.py`; "
        "jangan disunting manual."
    )
    lines.append("")
    lines.append("| Keterangan | Nilai |")
    lines.append("| --- | --- |")
    lines.append(f"| Dataset | `{format_report_path(data_path)}` |")
    lines.append(f"| Hasil | **{verdict}** ({passed}/{total} pemeriksaan lulus) |")
    if total != passed:
        lines.append(f"| Gagal | {total - passed} pemeriksaan |")
    lines.append("")

    lines.append("## 1. Hasil Pemeriksaan")
    lines.append("")
    lines.append("| No | Pemeriksaan | Status | Keterangan |")
    lines.append("| ---: | --- | --- | --- |")
    for index, check in enumerate(result.checks, start=1):
        status = "LULUS" if check.passed else "**GAGAL**"
        detail = check.detail.replace("|", "\\|")
        lines.append(f"| {index} | {check.name} | {status} | {detail} |")
    lines.append("")

    if summary is None or categories is None:
        lines.append("## 2. Ringkasan Dataset")
        lines.append("")
        lines.append(
            "Statistik tidak dihitung karena ada pemeriksaan yang gagal. "
            "Perbaiki dataset lalu jalankan ulang skrip ini."
        )
        lines.append("")
        return "\n".join(lines)

    stats = summary["amount_stats"]
    lines.append("## 2. Ringkasan Dataset")
    lines.append("")
    lines.append("| Keterangan | Nilai |")
    lines.append("| --- | --- |")
    lines.append(f"| Jumlah transaksi | {summary['rows']:,} |")
    lines.append(f"| Jumlah mahasiswa | {summary['students']:,} |")
    lines.append(
        f"| Periode | {summary['start']:%Y-%m-%d} s.d. {summary['end']:%Y-%m-%d} "
        f"({summary['calendar_days']:,} hari) |"
    )
    lines.append(
        f"| Hari aktif per mahasiswa | {summary['active_days_min']:,} s.d. "
        f"{summary['active_days_max']:,} hari |"
    )
    lines.append(
        f"| Cakupan mahasiswa-hari | {summary['coverage_pct']:.2f}% "
        f"({summary['rows']:,} transaksi atas {summary['expected_rows']:,} sel) |"
    )
    lines.append(f"| Baris duplikat persis | {summary['duplicates']:,} |")
    lines.append("")

    lines.append("## 3. Statistik Nominal")
    lines.append("")
    lines.append("Satuan: Rupiah (IDR).")
    lines.append("")
    lines.append("| Statistik | Nilai |")
    lines.append("| --- | ---: |")
    for label, key in (
        ("Jumlah transaksi", "jumlah_transaksi"),
        ("Rata-rata", "rata_rata"),
        ("Simpangan baku", "std"),
        ("Minimum", "min"),
        ("Kuartil 1", "q1"),
        ("Median", "median"),
        ("Kuartil 3", "q3"),
        ("Maksimum", "max"),
        ("Total", "total"),
    ):
        if key == "jumlah_transaksi":
            lines.append(f"| {label} | {int(stats[key]):,} |")
        else:
            lines.append(f"| {label} | {format_amount(float(stats[key]))} |")
    lines.append("")

    lines.append("## 4. Transaksi per Bulan")
    lines.append("")
    lines.append("| Bulan | Transaksi |")
    lines.append("| --- | ---: |")
    for month, count in summary["month_counts"].items():
        lines.append(f"| {month} | {count:,} |")
    lines.append("")

    lines.append("## 5. Statistik per Kategori")
    lines.append("")
    lines.append(
        "Kolom **Outlier IQR** menghitung baris di luar pagar "
        f"`[Q1 - {OUTLIER_IQR_FACTOR} x IQR, Q3 + {OUTLIER_IQR_FACTOR} x IQR]` "
        "kategori tersebut."
    )
    lines.append("")
    lines.append(
        "| Kategori | Transaksi | Porsi | Total | Rata-rata | Median | Std | "
        "Min | Q1 | Q3 | Maks | Outlier IQR |"
    )
    lines.append(
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: |"
    )
    for row in categories.itertuples(index=False):
        lines.append(
            f"| {row.category} | {row.transactions:,} | "
            f"{row.share_transactions_pct:.2f}% | {format_amount(row.total_amount)} | "
            f"{format_amount(row.mean)} | {format_amount(row.median)} | "
            f"{format_amount(row.std)} | {format_amount(row.min)} | "
            f"{format_amount(row.q1)} | {format_amount(row.q3)} | "
            f"{format_amount(row.max)} | {row.outlier_iqr:,} |"
        )
    lines.append("")

    lines.append("## 6. Catatan")
    lines.append("")
    lines.append(
        "- **Duplikat persis dilaporkan, tidak dihapus.** Dua transaksi Food pada "
        "hari yang sama dengan kategori dan nominal sama adalah kejadian wajar; "
        "praproses menjumlahkannya saat agregasi harian."
    )
    lines.append(
        "- **Outlier IQR dilaporkan, tidak menggagalkan pemeriksaan.** Pengeluaran "
        "*lumpy* seperti biaya medis dan utilitas bulanan memang wajar menjadi "
        "outlier."
    )
    lines.append(
        "- **Dataset ini sintetis.** Seluruh distribusi di atas adalah asumsi "
        "generator `scripts/generate_finmind_idr_dataset.py`, bukan deskripsi "
        "pengeluaran mahasiswa Indonesia."
    )
    lines.append(
        "- Pemeriksaan terakhir menjalankan "
        "`finmind_ml.preprocessing.validate_transactions` atas tabel mentah, "
        "sehingga dataset dinyatakan layak hanya bila benar-benar diterima pipeline."
    )
    lines.append("")
    return "\n".join(lines)


def write_report(path: Path, content: str) -> None:
    """Menulis laporan Markdown, membuat direktori bila belum ada."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


# =============================================================================
# Keluaran JSON terstruktur
# =============================================================================
def to_builtin(value: object) -> object:
    """Mengubah tipe numpy/pandas menjadi tipe bawaan Python yang aman-JSON.

    ``json.dumps`` menolak ``numpy.int64``, ``numpy.float64``, dan
    ``pandas.Timestamp``. Seluruh angka statistik di skrip ini berasal dari
    Series pandas, sehingga konversi eksplisit diperlukan sebelum penulisan.

    ``NaN`` dan ``inf`` sengaja dipetakan ke ``None``: JSON tidak mengenal
    keduanya, dan menuliskannya sebagai ``NaN`` menghasilkan berkas yang ditolak
    ``json.loads`` pada mode ketat.
    """
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.strftime(DATE_FORMAT)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, str)) or value is None:
        return value
    if isinstance(value, float):
        return None if value != value or value in (float("inf"), float("-inf")) else value
    if hasattr(value, "item"):  # numpy scalar (int64, float64, bool_)
        return to_builtin(value.item())
    return str(value)


def build_summary_json(
    data_path: Path,
    result: ValidationResult,
    summary: dict[str, object] | None,
    categories: pd.DataFrame | None,
) -> dict[str, object]:
    """Menyusun isi berkas JSON validasi.

    Struktur berkas dijaga stabil karena skrip lain (atau manusia) dapat
    membacanya. Kunci tingkat atas:

    ``status``
        ``"lulus"`` atau ``"gagal"``.
    ``dataset``
        Lokasi dan ukuran berkas yang diperiksa.
    ``ringkasan``
        Jumlah transaksi, mahasiswa, periode, cakupan, duplikat, total nominal.
        Bernilai ``null`` bila pemeriksaan gagal, karena statistik atas data
        yang belum layak hanya menyesatkan.
    ``statistik_nominal``
        Keluaran statistik deskriptif nominal keseluruhan (setara
        ``Series.describe()``) ditambah total.
    ``distribusi_kategori``
        Satu entri per kategori resmi, urut sesuai kontrak praproses.
    ``pemeriksaan``
        Setiap butir pemeriksaan beserta status lulus/gagal dan keterangannya.

    ``catatan`` memuat batas yang disengaja: lolos pemeriksaan teknis bukan
    bukti bahwa distribusi sintetis mewakili perilaku nyata mahasiswa Indonesia.
    """
    passed = sum(1 for check in result.checks if check.passed)
    total = len(result.checks)

    payload: dict[str, object] = {
        "status": "lulus" if result.ok else "gagal",
        "dataset": {
            "path": data_path.as_posix(),
            "nama_berkas": data_path.name,
            "ukuran_byte": data_path.stat().st_size if data_path.exists() else None,
        },
        "validasi": {
            "jumlah_pemeriksaan": total,
            "lulus": passed,
            "gagal": total - passed,
        },
        "kategori_resmi": list(EXPECTED_CATEGORIES),
        "format_tanggal": DATE_FORMAT,
        "ringkasan": None,
        "statistik_nominal": None,
        "distribusi_kategori": None,
        "jumlah_transaksi_per_kategori": None,
        "describe_nominal_per_kategori": None,
        "pemeriksaan": [
            {"nama": check.name, "lulus": check.passed, "keterangan": check.detail}
            for check in result.checks
        ],
        "catatan": [
            "Lolos pemeriksaan teknis tidak membuktikan bahwa distribusi sintetis "
            "ini mewakili perilaku nyata mahasiswa Indonesia; seluruh distribusi "
            "adalah asumsi generator scripts/generate_finmind_idr_dataset.py.",
            "Duplikat persis dilaporkan, tidak dihapus: dua transaksi Food pada "
            "hari yang sama dengan kategori dan nominal sama adalah kejadian "
            "wajar, dan praproses menjumlahkannya saat agregasi harian.",
            "Outlier IQR dilaporkan, tidak menggagalkan pemeriksaan: pengeluaran "
            "lumpy seperti biaya medis dan utilitas bulanan memang wajar menjadi "
            "outlier.",
        ],
    }

    if summary is not None:
        payload["ringkasan"] = {
            "jumlah_transaksi": summary["rows"],
            "jumlah_mahasiswa": summary["students"],
            "periode": {
                "mulai": summary["start"],
                "selesai": summary["end"],
                "jumlah_hari_kalender": summary["calendar_days"],
                "jumlah_bulan": len(summary["month_counts"]),
            },
            "sel_mahasiswa_hari": summary["expected_rows"],
            "cakupan_pct": summary["coverage_pct"],
            "hari_aktif_per_mahasiswa": {
                "min": summary["active_days_min"],
                "max": summary["active_days_max"],
            },
            "duplikat_persis": summary["duplicates"],
            "total_nominal": summary["total_amount"],
            "transaksi_per_bulan": summary["month_counts"],
        }
        stats = summary["amount_stats"]
        payload["statistik_nominal"] = {
            "mata_uang": "IDR",
            "jumlah_transaksi": int(stats["jumlah_transaksi"]),
            "total": float(stats["total"]),
            "rata_rata": float(stats["rata_rata"]),
            "std": float(stats["std"]),
            "min": float(stats["min"]),
            "q1": float(stats["q1"]),
            "median": float(stats["median"]),
            "q3": float(stats["q3"]),
            "max": float(stats["max"]),
        }

    if categories is not None:
        payload["distribusi_kategori"] = categories.to_dict(orient="records")
    if summary is not None:
        frame = result.frame
        if frame is not None:
            payload["jumlah_transaksi_per_kategori"] = category_value_counts(frame)
            payload["describe_nominal_per_kategori"] = summarize_describe(frame)
    return to_builtin(payload)  # type: ignore[return-value]


def write_json(path: Path, payload: dict[str, object]) -> None:
    """Menulis berkas JSON UTF-8, membuat direktori bila belum ada."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


# =============================================================================
# Penjaga konsistensi daftar kategori
# =============================================================================
# Skrip ini menjanjikan pemeriksaan terhadap "tujuh kategori resmi". Janji itu
# hanya benar selama daftar kategori di praproses tidak berubah di belakangnya.
# Pemeriksaan berikut berjalan saat modul diimpor, sehingga penambahan atau
# penggantian kategori di praproses langsung terlihat sebagai kegagalan jelas,
# bukan sebagai dataset yang diam-diam dilaporkan "lulus" dengan daftar basi.
if tuple(preprocessing.RAW_CATEGORIES) != EXPECTED_CATEGORIES:  # pragma: no cover
    raise RuntimeError(
        "Daftar kategori skrip validasi tidak lagi sinkron dengan praproses. "
        f"preprocessing.RAW_CATEGORIES = {tuple(preprocessing.RAW_CATEGORIES)!r}, "
        f"EXPECTED_CATEGORIES = {EXPECTED_CATEGORIES!r}. "
        "Perbarui EXPECTED_CATEGORIES di scripts/validate_idr_dataset.py."
    )


# =============================================================================
# CLI
# =============================================================================
def build_parser() -> argparse.ArgumentParser:
    """Menyusun argumen CLI beserta bantuan berbahasa Indonesia."""
    parser = argparse.ArgumentParser(
        description=(
            "Memeriksa kualitas dataset transaksi IDR sebelum praproses: "
            "struktur, tanggal, nominal, tujuh kategori resmi, statistik, dan "
            "penerimaan oleh finmind_ml.preprocessing."
        ),
        epilog=(
            "Kode keluar: 0 seluruh pemeriksaan lulus, 1 ada pemeriksaan yang gagal."
        ),
    )
    parser.add_argument(
        "--data",
        metavar="PATH",
        default=str(DEFAULT_DATA_PATH),
        help="Berkas CSV yang diperiksa. Default: data/raw/expenses_idr_synthetic.csv",
    )
    parser.add_argument(
        "--report",
        metavar="PATH",
        nargs="?",
        const=str(DEFAULT_REPORT_PATH),
        default=str(DEFAULT_REPORT_PATH),
        help=(
            "Tulis laporan Markdown ke PATH. Tanpa nilai, memakai "
            "outputs/reports/dataset_idr_validation_report.md"
        ),
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Jangan menulis laporan Markdown; cukup tampilkan di terminal.",
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        nargs="?",
        const=str(DEFAULT_JSON_PATH),
        default=str(DEFAULT_JSON_PATH),
        help=(
            "Tulis ringkasan terstruktur JSON ke PATH. Tanpa nilai, memakai "
            "outputs/validation/idr_dataset_validation.json"
        ),
    )
    parser.add_argument(
        "--no-json",
        action="store_true",
        help="Jangan menulis berkas JSON; cukup tampilkan di terminal.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Titik masuk CLI; mengembalikan kode keluar."""
    args = build_parser().parse_args(argv)
    data_path = Path(args.data)

    print("=" * 96)
    print("VALIDASI KUALITAS DATASET TRANSAKSI IDR - FINMIND ML")
    print("=" * 96)
    print(f"Dataset          : {data_path}")
    print(f"Format tanggal   : {format_label()}")
    print(f"Kategori resmi   : {len(EXPECTED_CATEGORIES)} kategori")
    print()

    try:
        result, summary, categories = validate_dataset(data_path)
    except ValidationError as error:
        print("[GAGAL ] Berkas tidak dapat diperiksa")
        print(f"          {error}")
        print()
        print("VALIDASI GAGAL - 0 pemeriksaan dapat dijalankan")
        failure = ValidationResult()
        failure.add("Berkas dapat dibaca", False, str(error))
        if not args.no_json:
            json_path = Path(args.json)
            write_json(json_path, build_summary_json(data_path, failure, None, None))
            print()
            print(f"Ringkasan JSON   : {json_path}")
        return EXIT_FAILED

    print_checks(result)

    if summary is not None and categories is not None:
        print_summary(summary, categories)

    json_path = None
    if not args.no_json:
        json_path = Path(args.json)
        write_json(
            json_path,
            build_summary_json(data_path, result, summary, categories),
        )

    report_path = None
    if not args.no_report:
        report_path = Path(args.report)
        content = build_report_markdown(data_path, result, summary, categories)
        write_report(report_path, content)

    print()
    print("=" * 96)
    passed = sum(1 for check in result.checks if check.passed)
    total = len(result.checks)
    if result.ok:
        print(f"VALIDASI LULUS - {passed}/{total} pemeriksaan lulus")
    else:
        print(f"VALIDASI GAGAL - {passed} lulus / {total - passed} gagal dari {total}")
        print()
        print("PEMERIKSAAN YANG GAGAL")
        for check in result.failed:
            print(f"  - {check.name}: {check.detail}")

    if json_path is not None:
        print()
        print(f"Ringkasan JSON   : {json_path}")
    if report_path is not None:
        print(f"Laporan          : {report_path}")
    print("=" * 96)
    return EXIT_OK if result.ok else EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
