"""Praproses transaksi pengeluaran mahasiswa menjadi fitur forecasting 7-hari.

Modul ini adalah pemindahan langsung logika yang sudah tervalidasi di notebook:

- ``notebooks/02_preprocessing/03_prepare_daily_features.ipynb``
  (agregasi harian, fitur kalender, fitur histori)
- ``notebooks/04_forecasting/01_build_forecast_dataset.ipynb``
  (target 7 hari ke depan, pemotongan baris tanpa target)

Empat aturan numerik dari notebook **wajib** dipertahankan agar hasil modul
identik dengan hasil training:

1. Seluruh penjumlahan nominal dilakukan pada satuan sen (``int64``) lalu dibagi
   100, supaya tidak muncul sisa floating point seperti ``170.17000000000002``.
2. ``rolling(window, min_periods=window)``: baris awal bernilai kosong, bukan
   nol. Aturan inilah yang menciptakan masa pemanasan (warmup) 27 hari.
3. Rata-rata bergulir dibulatkan setengah ke atas pada satuan sen:
   ``(2 * jumlah + window) // (2 * window)``.
4. Pengurutan memakai ``sort_values(..., kind="stable")`` agar deterministik.

Batas histori minimum diturunkan dari aturan nomor 2, bukan diketik manual:
``MIN_HISTORY_DAYS = max(ROLLING_WINDOWS)``. Dengan 28 hari riwayat, fitur
``expense_sum_28d`` pada hari ke-28 sudah terisi penuh; dengan 27 hari fitur
tersebut bernilai kosong sehingga prediksi tidak boleh dihasilkan.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

#: Versi kontrak praproses. Naikkan nilai ini setiap kali aturan fitur berubah,
#: lalu latih ulang artefak model. ``forecasting.load_metadata`` menolak artefak
#: yang versinya berbeda agar fitur tidak pernah tidak sinkron secara senyap.
PREPROCESSING_VERSION = "1.0.0"

# --- Skema data mentah -------------------------------------------------------
RAW_COLUMNS = ("date", "student", "category", "amount")
RAW_CATEGORIES = (
    "Food",
    "Transport",
    "Clothing",
    "Utilities",
    "Entertainment",
    "Medical",
    "Stationery",
)

CATEGORY_COLUMNS = tuple(category.lower() for category in RAW_CATEGORIES)
ID_COLUMNS = ("date", "student")
TOTAL_COLUMN = "total_expense"
TARGET_COLUMN = "target_expense_next_7d"

# --- Jendela histori ---------------------------------------------------------
HORIZON_DAYS = 7
LAG_DAYS = (1, 7, 14)
ROLLING_WINDOWS = (7, 14, 28)
CATEGORY_WINDOWS = (7, 28)

CALENDAR_COLUMNS = ("day_index", "day_of_week", "is_weekend", "day_of_month", "month")
LAG_COLUMNS = tuple(f"expense_lag_{lag}" for lag in LAG_DAYS)
ROLLING_SUM_COLUMNS = tuple(f"expense_sum_{window}d" for window in ROLLING_WINDOWS)
ROLLING_MEAN_COLUMNS = tuple(f"expense_mean_{window}d" for window in ROLLING_WINDOWS)
CATEGORY_HISTORY_COLUMNS = tuple(
    f"{category}_sum_{window}d"
    for category in CATEGORY_COLUMNS
    for window in CATEGORY_WINDOWS
)
HISTORY_COLUMNS = (
    LAG_COLUMNS + ROLLING_SUM_COLUMNS + ROLLING_MEAN_COLUMNS + CATEGORY_HISTORY_COLUMNS
)

# --- Urutan kolom setiap tahap ----------------------------------------------
AGGREGATED_COLUMNS = ID_COLUMNS + CATEGORY_COLUMNS + (TOTAL_COLUMN,)
FEATURE_TABLE_COLUMNS = AGGREGATED_COLUMNS + CALENDAR_COLUMNS + HISTORY_COLUMNS
TRAINING_COLUMNS = FEATURE_TABLE_COLUMNS + (TARGET_COLUMN,)

# --- Kontrak fitur model (identik dengan sel T2 notebook 02) ----------------
# 1. ``student`` dikeluarkan: model harus dapat melayani pengguna baru.
# 2. ``day_index`` dikeluarkan: tren waktu absolut, nilainya di luar rentang latih.
# 3. ``month`` dan ``day_of_week`` diperlakukan sebagai kategori (One-Hot),
#    bukan angka, agar bulan yang belum pernah dilihat tidak diekstrapolasi.
EXCLUDED_FEATURE_COLUMNS = (
    "date",
    "student",
    "day_index",
    "month",
    "day_of_week",
    TARGET_COLUMN,
)
NUMERIC_FEATURE_COLUMNS = tuple(
    column
    for column in TRAINING_COLUMNS
    if column not in EXCLUDED_FEATURE_COLUMNS
)
CATEGORICAL_FEATURE_COLUMNS = ("month", "day_of_week")
FEATURE_COLUMNS = NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS

#: Hari riwayat minimum agar seluruh fitur histori terisi penuh.
MIN_HISTORY_DAYS = max(ROLLING_WINDOWS)

assert len(FEATURE_COLUMNS) == 35, (
    f"Kontrak fitur berubah: {len(FEATURE_COLUMNS)} kolom (diharapkan 35)"
)
assert len(NUMERIC_FEATURE_COLUMNS) == 33, (
    f"Fitur numerik berubah: {len(NUMERIC_FEATURE_COLUMNS)} kolom (diharapkan 33)"
)
assert not set(("date", "student", "day_index", TARGET_COLUMN)) & set(FEATURE_COLUMNS), (
    "Kolom identitas/tren/target tidak boleh menjadi fitur model."
)
assert MIN_HISTORY_DAYS == 28, (
    f"Batas histori minimum berubah menjadi {MIN_HISTORY_DAYS} hari (diharapkan 28)"
)


class PreprocessingError(ValueError):
    """Input transaksi tidak memenuhi persyaratan praproses."""


class InsufficientHistoryError(PreprocessingError):
    """Riwayat tidak cukup untuk membentuk fitur histori yang lengkap.

    Attributes:
        student: Nama mahasiswa yang diperiksa (bila diketahui).
        history_days: Jumlah hari riwayat yang tersedia (bila diketahui).
    """

    def __init__(
        self,
        message: str,
        student: str | None = None,
        history_days: int | None = None,
    ) -> None:
        super().__init__(message)
        self.student = student
        self.history_days = history_days


# =============================================================================
# Lokasi proyek dan berkas
# =============================================================================
def find_project_root(start: Path | str | None = None) -> Path:
    """Mencari akar repo dari direktori kerja atau dari lokasi modul ini."""
    seeds = (
        [Path(start).resolve()]
        if start is not None
        else [Path.cwd().resolve(), Path(__file__).resolve()]
    )
    for seed in seeds:
        for candidate in [seed, *seed.parents]:
            if (candidate / "data" / "raw" / "expenses.csv").exists():
                return candidate
    raise FileNotFoundError(
        "Folder data/raw/expenses.csv tidak ditemukan. Jalankan dari dalam repo findmind-ml."
    )


# =============================================================================
# Validasi input
# =============================================================================
def validate_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Memeriksa dan menormalkan tabel transaksi mentah.

    Menerima empat kolom wajib (``date``, ``student``, ``category``, ``amount``)
    dalam urutan apa pun; kolom tambahan diabaikan. Hasilnya berisi kolom yang
    sudah dinormalkan ditambah ``amount_cents`` (bilangan bulat sen) yang dipakai
    seluruh tahap penjumlahan berikutnya.

    Raises:
        PreprocessingError: bila ada kolom wajib yang hilang, tanggal/nominal
            tidak dapat dikonversi, nilai kosong, nominal negatif, nominal
            dengan lebih dari dua angka desimal, atau kategori di luar daftar
            tujuh kategori resmi.
    """
    if not isinstance(frame, pd.DataFrame):
        raise PreprocessingError(
            f"Input harus berupa pandas.DataFrame, diterima {type(frame).__name__}."
        )

    missing_columns = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise PreprocessingError(
            "Kolom wajib tidak ditemukan: "
            f"{', '.join(missing_columns)}. Kolom yang diterima: "
            f"{', '.join(str(column) for column in frame.columns)}."
        )

    if frame.empty:
        raise PreprocessingError("Tabel transaksi kosong; tidak ada baris untuk diproses.")

    transactions = frame.loc[:, list(RAW_COLUMNS)].copy()

    null_counts = transactions.isna().sum()
    if int(null_counts.sum()) > 0:
        detail = ", ".join(
            f"{column}={int(count)}" for column, count in null_counts.items() if count
        )
        raise PreprocessingError(f"Terdapat nilai kosong pada kolom: {detail}.")

    transactions["date"] = pd.to_datetime(
        transactions["date"], format="%Y-%m-%d", errors="coerce"
    )
    invalid_dates = int(transactions["date"].isna().sum())
    if invalid_dates > 0:
        raise PreprocessingError(
            f"{invalid_dates} baris memiliki tanggal tidak valid. "
            "Format yang diharapkan: YYYY-MM-DD."
        )

    transactions["student"] = transactions["student"].astype("str").str.strip()
    transactions["category"] = transactions["category"].astype("str").str.strip()

    blank_students = int((transactions["student"] == "").sum())
    if blank_students > 0:
        raise PreprocessingError(
            f"{blank_students} baris memiliki nama mahasiswa kosong."
        )

    transactions["amount"] = pd.to_numeric(transactions["amount"], errors="coerce")
    invalid_amounts = int(transactions["amount"].isna().sum())
    if invalid_amounts > 0:
        raise PreprocessingError(
            f"{invalid_amounts} baris memiliki nominal yang tidak dapat dibaca sebagai angka."
        )

    negative_amounts = int((transactions["amount"] < 0).sum())
    if negative_amounts > 0:
        raise PreprocessingError(
            f"{negative_amounts} baris memiliki nominal negatif. "
            "Nominal pengeluaran tidak boleh negatif."
        )

    amounts_in_cents = transactions["amount"] * 100
    cents_deviation = float((amounts_in_cents - amounts_in_cents.round()).abs().max())
    if cents_deviation > 1e-6:
        raise PreprocessingError(
            "Terdapat nominal dengan lebih dari dua angka desimal "
            f"(simpangan maksimum {cents_deviation:.2e} sen)."
        )
    transactions["amount_cents"] = amounts_in_cents.round().astype("int64")

    unknown_categories = sorted(set(transactions["category"]) - set(RAW_CATEGORIES))
    if unknown_categories:
        raise PreprocessingError(
            "Kategori tidak dikenal: "
            f"{', '.join(unknown_categories)}. Kategori yang didukung: "
            f"{', '.join(RAW_CATEGORIES)}."
        )

    return (
        transactions.sort_values(
            ["date", "student", "category"], kind="stable"
        ).reset_index(drop=True)
    )


def load_transactions(path: Path | str) -> pd.DataFrame:
    """Membaca berkas transaksi CSV lalu memvalidasinya."""
    resolved = Path(path)
    if not resolved.is_file():
        raise PreprocessingError(f"Berkas transaksi tidak ditemukan: {resolved}")
    return validate_transactions(pd.read_csv(resolved))


def _ensure_validated(transactions: pd.DataFrame) -> pd.DataFrame:
    """Melewati validasi bila tabel sudah memuat kolom turunan ``amount_cents``."""
    if isinstance(transactions, pd.DataFrame) and "amount_cents" in transactions.columns:
        return transactions
    return validate_transactions(transactions)


# =============================================================================
# Tahap 1 — agregasi harian
# =============================================================================
def aggregate_daily(transactions: pd.DataFrame) -> pd.DataFrame:
    """Menjumlahkan transaksi menjadi satu baris per mahasiswa per tanggal.

    Penjumlahan dilakukan pada satuan sen (``int64``) lalu dikembalikan ke satuan
    nominal, sehingga ``total_expense`` selalu sama dengan jumlah tujuh kategori
    tanpa sisa floating point.

    Returns:
        DataFrame dengan kolom ``date, student, <7 kategori>, total_expense``
        terurut menurut ``(date, student)``.
    """
    validated = _ensure_validated(transactions)

    daily_cents = (
        validated.groupby(["date", "student", "category"], observed=True)["amount_cents"]
        .sum()
        .unstack("category", fill_value=0)
        .reindex(columns=list(RAW_CATEGORIES), fill_value=0)
        .rename(columns={category: category.lower() for category in RAW_CATEGORIES})
        .reset_index()
    )
    daily_cents.columns.name = None

    daily_cents[TOTAL_COLUMN] = daily_cents[list(CATEGORY_COLUMNS)].sum(axis=1)
    daily_cents = daily_cents.sort_values(
        list(ID_COLUMNS), kind="stable"
    ).reset_index(drop=True)

    daily = daily_cents.copy()
    daily[list(CATEGORY_COLUMNS) + [TOTAL_COLUMN]] = (
        daily_cents[list(CATEGORY_COLUMNS) + [TOTAL_COLUMN]] / 100
    )
    daily = daily.loc[:, list(AGGREGATED_COLUMNS)]

    if list(daily.columns) != list(AGGREGATED_COLUMNS):
        raise PreprocessingError(
            f"Urutan kolom agregasi tidak sesuai: {list(daily.columns)}"
        )
    return daily


# =============================================================================
# Tahap 2 — fitur kalender dan histori
# =============================================================================
def sort_by_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Mengurutkan per mahasiswa lalu tanggal; rolling bergantung pada urutan ini."""
    return frame.sort_values(list(ID_COLUMNS), kind="stable").reset_index(drop=True)


def build_calendar_features(sorted_frame: pd.DataFrame) -> pd.DataFrame:
    """Fitur kalender; hanya bergantung pada tanggal baris itu sendiri."""
    result = sorted_frame.copy()
    dates = pd.to_datetime(result["date"])

    result["day_index"] = result.groupby("student", observed=True).cumcount() + 1
    result["day_of_week"] = dates.dt.dayofweek.astype("int64")  # Senin = 0
    result["is_weekend"] = (result["day_of_week"] >= 5).astype("int64")
    result["day_of_month"] = dates.dt.day.astype("int64")
    result["month"] = dates.dt.month.astype("int64")
    return result


def build_history_features(sorted_frame: pd.DataFrame) -> pd.DataFrame:
    """Lag, jumlah bergulir, rata-rata bergulir, dan histori per kategori.

    ``min_periods=window`` membuat baris awal bernilai kosong (bukan nol). Aturan
    inilah yang menghasilkan masa pemanasan 27 hari dan menjadi dasar
    :data:`MIN_HISTORY_DAYS`.
    """
    result = sorted_frame.copy()

    # Penjumlahan pada satuan sen agar hasilnya tidak menyimpan sisa floating point.
    cents = result[["student"] + list(CATEGORY_COLUMNS) + [TOTAL_COLUMN]].copy()
    for column in list(CATEGORY_COLUMNS) + [TOTAL_COLUMN]:
        cents[column] = (cents[column] * 100).round().astype("int64")
    grouped = cents.groupby("student", observed=True)

    # Lag: satu titik di masa lalu, tidak memakai jendela.
    for lag in LAG_DAYS:
        result[f"expense_lag_{lag}"] = grouped[TOTAL_COLUMN].shift(lag) / 100

    # Jendela berakhir di t (termasuk t) dan selalu di dalam satu mahasiswa.
    for window in ROLLING_WINDOWS:
        window_sum = grouped[TOTAL_COLUMN].transform(
            lambda values, size=window: values.rolling(size, min_periods=size).sum()
        )
        result[f"expense_sum_{window}d"] = window_sum / 100
        # Pembulatan setengah ke atas pada satuan sen. Tanpa ini, nilai tepat di
        # titik x.xx5 dapat jatuh ke dua arah karena sisa floating point.
        result[f"expense_mean_{window}d"] = (
            (2 * window_sum + window) // (2 * window) / 100
        )

    for category in CATEGORY_COLUMNS:
        for window in CATEGORY_WINDOWS:
            window_sum = grouped[category].transform(
                lambda values, size=window: values.rolling(size, min_periods=size).sum()
            )
            result[f"{category}_sum_{window}d"] = window_sum / 100

    return result


def build_feature_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Pipeline lengkap: urutkan, tambah kalender, tambah histori, susun kolom."""
    missing_columns = [
        column for column in AGGREGATED_COLUMNS if column not in daily.columns
    ]
    if missing_columns:
        raise PreprocessingError(
            "Tabel agregasi harian belum lengkap; kolom hilang: "
            f"{', '.join(missing_columns)}."
        )

    ordered = sort_by_history(daily)
    enriched = build_history_features(build_calendar_features(ordered))
    features = (
        enriched.loc[:, list(FEATURE_TABLE_COLUMNS)]
        .sort_values(list(ID_COLUMNS), kind="stable")
        .reset_index(drop=True)
    )

    if list(features.columns) != list(FEATURE_TABLE_COLUMNS):
        raise PreprocessingError(
            f"Urutan kolom fitur tidak sesuai: {list(features.columns)}"
        )
    return features


# =============================================================================
# Tahap 3 — target 7 hari ke depan dan dataset training
# =============================================================================
def add_target(sorted_frame: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan target: jumlah ``total_expense`` t+1 sampai t+7 per mahasiswa.

    Jumlah dihitung pada satuan sen agar tidak muncul sisa floating point. Jendela
    tujuh hari berakhir pada t+7, lalu digeser tujuh baris ke belakang agar
    menempel pada baris t. Baris yang belum memiliki tujuh hari berikutnya
    bernilai kosong.
    """
    result = sorted_frame.copy()
    result["_total_cents"] = (result[TOTAL_COLUMN] * 100).round().astype("int64")
    next_window_cents = result.groupby("student", observed=True)[
        "_total_cents"
    ].transform(
        lambda values: values.rolling(HORIZON_DAYS, min_periods=HORIZON_DAYS)
        .sum()
        .shift(-HORIZON_DAYS)
    )
    result[TARGET_COLUMN] = next_window_cents / 100
    return result.drop(columns="_total_cents")


def build_forecast_training(feature_table: pd.DataFrame) -> pd.DataFrame:
    """Membentuk dataset training: baris tanpa target dibuang.

    Tujuh baris terakhir setiap mahasiswa dibuang karena jendela targetnya belum
    lengkap. Hasilnya memuat kolom :data:`TRAINING_COLUMNS` persis seperti
    ``data/processed/forecast_training.csv``.
    """
    frame = (
        feature_table
        if TARGET_COLUMN in feature_table.columns
        else add_target(sort_by_history(feature_table))
    )
    training = (
        frame.loc[frame[TARGET_COLUMN].notna()]
        .sort_values(["student", "date"], kind="stable")
        .reset_index(drop=True)
        .loc[:, list(TRAINING_COLUMNS)]
    )
    if list(training.columns) != list(TRAINING_COLUMNS):
        raise PreprocessingError(
            f"Urutan kolom dataset training tidak sesuai: {list(training.columns)}"
        )
    return training


# =============================================================================
# Tahap 4 — jendela inferensi untuk satu pengguna
# =============================================================================
@dataclass(frozen=True)
class InferenceWindow:
    """Hasil penyiapan fitur inferensi untuk satu mahasiswa pada satu tanggal.

    Attributes:
        student: Nama mahasiswa yang diprediksi.
        as_of: Tanggal dasar prediksi (observasi terakhir yang dipakai).
        history_days: Jumlah hari riwayat yang tersedia sampai ``as_of``.
        filled_days: Jumlah hari kalender tanpa transaksi yang diisi nol.
        features: DataFrame satu baris dengan kolom :data:`FEATURE_COLUMNS`
            dalam urutan yang sama seperti saat training.
    """

    student: str
    as_of: pd.Timestamp
    history_days: int
    filled_days: int
    features: pd.DataFrame

    @property
    def window_start(self) -> pd.Timestamp:
        """Hari pertama yang diprediksi (``as_of + 1``)."""
        return self.as_of + pd.Timedelta(days=1)

    @property
    def window_end(self) -> pd.Timestamp:
        """Hari terakhir yang diprediksi (``as_of + HORIZON_DAYS``)."""
        return self.as_of + pd.Timedelta(days=HORIZON_DAYS)

    def describe(self) -> dict:
        """Ringkasan siap cetak untuk bukti/log."""
        return {
            "student": self.student,
            "as_of": f"{self.as_of:%Y-%m-%d}",
            "window_start": f"{self.window_start:%Y-%m-%d}",
            "window_end": f"{self.window_end:%Y-%m-%d}",
            "history_days": self.history_days,
            "filled_days": self.filled_days,
            "n_features": int(self.features.shape[1]),
        }


def summarize_transactions(transactions: pd.DataFrame) -> dict:
    """Ringkasan tabel transaksi untuk ditampilkan sebelum prediksi."""
    validated = _ensure_validated(transactions)
    return {
        "rows": int(len(validated)),
        "students": sorted(validated["student"].unique().tolist()),
        "categories": sorted(validated["category"].unique().tolist()),
        "start": f"{validated['date'].min():%Y-%m-%d}",
        "end": f"{validated['date'].max():%Y-%m-%d}",
        "total_amount": float(validated["amount_cents"].sum() / 100),
    }


def build_inference_features(
    transactions: pd.DataFrame,
    student: str,
    as_of: pd.Timestamp | str | None = None,
) -> InferenceWindow:
    """Menyiapkan satu baris fitur model untuk ``student`` pada tanggal ``as_of``.

    Fungsi ini memakai aturan fitur yang sama persis dengan training
    (:func:`build_feature_table`), sehingga nama dan urutan kolom yang diterima
    model tidak pernah berubah.

    Hari kalender tanpa transaksi diisi nol agar jendela bergulir tetap sejajar
    kalender, meniru grid mahasiswa-tanggal pada data training. Jumlah hari yang
    diisi dilaporkan pada :attr:`InferenceWindow.filled_days`.

    Raises:
        InsufficientHistoryError: bila mahasiswa tidak memiliki riwayat sama
            sekali, atau riwayatnya kurang dari :data:`MIN_HISTORY_DAYS` hari
            sehingga fitur histori (mis. ``expense_sum_28d``) belum terisi.
        PreprocessingError: bila nama mahasiswa kosong atau ``as_of`` tidak valid.
    """
    validated = _ensure_validated(transactions)

    target_student = str(student).strip()
    if not target_student:
        raise PreprocessingError("Nama mahasiswa tidak boleh kosong.")

    history = validated.loc[validated["student"] == target_student]
    if history.empty:
        available = sorted(validated["student"].unique().tolist())
        raise InsufficientHistoryError(
            f"Tidak ada riwayat transaksi untuk '{target_student}'. "
            f"Diperlukan minimal {MIN_HISTORY_DAYS} hari riwayat. "
            f"Mahasiswa yang tersedia: {', '.join(available)}.",
            student=target_student,
            history_days=0,
        )

    if as_of is None:
        as_of_date = pd.Timestamp(history["date"].max()).normalize()
    else:
        parsed = pd.to_datetime(as_of, errors="coerce")
        if pd.isna(parsed):
            raise PreprocessingError(
                f"Tanggal as_of tidak valid: {as_of!r}. Gunakan format YYYY-MM-DD."
            )
        as_of_date = pd.Timestamp(parsed).normalize()

    history = history.loc[history["date"] <= as_of_date]
    if history.empty:
        earliest = pd.Timestamp(validated["date"].min())
        raise InsufficientHistoryError(
            f"Tidak ada riwayat '{target_student}' sampai {as_of_date:%Y-%m-%d}. "
            f"Riwayat terawal pada data: {earliest:%Y-%m-%d}.",
            student=target_student,
            history_days=0,
        )

    first_day = pd.Timestamp(history["date"].min()).normalize()
    calendar = pd.date_range(start=first_day, end=as_of_date, freq="D")
    history_days = int(len(calendar))

    if history_days < MIN_HISTORY_DAYS:
        raise InsufficientHistoryError(
            f"Riwayat '{target_student}' sampai {as_of_date:%Y-%m-%d} hanya "
            f"{history_days} hari, sedangkan minimal {MIN_HISTORY_DAYS} hari "
            "diperlukan agar seluruh fitur histori terisi.",
            student=target_student,
            history_days=history_days,
        )

    daily = aggregate_daily(history)
    present_days = pd.DatetimeIndex(daily["date"].unique()).normalize()
    missing_days = calendar.difference(present_days)

    if len(missing_days) > 0:
        amount_columns = list(CATEGORY_COLUMNS) + [TOTAL_COLUMN]
        daily = (
            daily.set_index("date")
            .reindex(calendar)
            .rename_axis("date")
            .reset_index()
        )
        daily["student"] = target_student
        daily[amount_columns] = daily[amount_columns].fillna(0.0)
        daily = daily.loc[:, list(AGGREGATED_COLUMNS)]

    features = build_feature_table(daily)
    row = features.loc[features["date"] == as_of_date]
    if row.empty:
        raise PreprocessingError(
            f"Baris fitur untuk {as_of_date:%Y-%m-%d} tidak terbentuk."
        )

    row = row.loc[:, list(FEATURE_COLUMNS)].reset_index(drop=True)
    incomplete = [column for column in FEATURE_COLUMNS if row[column].isna().any()]
    if incomplete:
        preview = ", ".join(incomplete[:5]) + (" ..." if len(incomplete) > 5 else "")
        raise InsufficientHistoryError(
            f"Fitur '{target_student}' pada {as_of_date:%Y-%m-%d} belum lengkap: "
            f"{preview}. Diperlukan minimal {MIN_HISTORY_DAYS} hari riwayat.",
            student=target_student,
            history_days=history_days,
        )

    return InferenceWindow(
        student=target_student,
        as_of=as_of_date,
        history_days=history_days,
        filled_days=int(len(missing_days)),
        features=row,
    )
