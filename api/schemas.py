"""Model Pydantic yang menyalin kontrak JSON hasil rekomendasi apa adanya.

Bentuk di sini **bukan** rancangan baru: seluruhnya disalin dari
``outputs/metrics/recommendation_example.json``, keluaran
``scripts/recommend.py`` yang sudah lolos ``verify_recommendation_parity.py``
29/29. Karena itu ada lima blok pada tingkat atas (``schema_version``,
``model``, ``input``, ``rules``, ``recommendations``) dan 22 kunci pada setiap
entri rekomendasi.

Aturan yang dipegang:

- ``model_status`` dan ``usage_warning`` **wajib** ada pada setiap entri dan pada
  blok ``model`` (keputusan D3). Keduanya bukan bidang opsional.
- Tidak ada kolom hitung baru di lapisan ini. Bila sebuah angka tidak berasal
  dari artefak atau dari kolom fitur, angka itu tidak boleh muncul di sini.
- Permintaan memakai ``extra="forbid"`` agar salah tulis nama bidang ditolak
  dengan jelas, bukan diabaikan diam-diam.
"""

from __future__ import annotations

from datetime import date
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from finmind_ml import forecasting, preprocessing, recommendation

#: Nama metode yang diterima. Dijaga agar tidak pernah menyimpang dari modul.
MethodName = Literal["ml", "baseline_global_mean"]

assert set(get_args(MethodName)) == set(forecasting.SUPPORTED_METHODS), (
    "Daftar metode pada skema API berbeda dengan forecasting.SUPPORTED_METHODS: "
    f"{get_args(MethodName)} vs {forecasting.SUPPORTED_METHODS}"
)


# =============================================================================
# Blok keluaran
# =============================================================================
class ModelInfo(BaseModel):
    """Blok ``model``: identitas artefak dan batas pemakaiannya."""

    name: str
    status: str
    tolerance_nominal: float
    ml_beats_baseline: bool
    usage_warning: str


class InputInfo(BaseModel):
    """Blok ``input``: konteks permintaan yang menghasilkan angka."""

    transactions: str
    method: str
    as_of: str
    n_students: int


class Rules(BaseModel):
    """Blok ``rules``: aturan rekomendasi yang berlaku (dari ``describe_rules()``)."""

    version: str
    horizon_days: int
    recent_window_days: int
    recent_pace_column: str
    weeks_in_recent_window: int
    levels: list[str]
    level_rule: str


class RecommendationEntry(BaseModel):
    """Satu entri rekomendasi; 22 kunci, termasuk status dan panjang riwayat."""

    student: str
    as_of: str
    window_start: str
    window_end: str
    horizon_days: int
    method: str
    model_name: str
    predicted_total_expense_7d: float | None = Field(
        default=None,
        description="Proyeksi total 7 hari; null bila riwayat belum cukup.",
    )
    lower_bound: float | None = None
    upper_bound: float | None = None
    tolerance: float
    recent_window_days: int
    recent_weekly_pace: float | None = None
    deviation_nominal: float | None = None
    deviation_pct: float | None = None
    level: str | None = None
    model_status: str
    usage_warning: str
    clipped: bool
    notes: list[str]
    status: str
    history_days: int


class RecommendationResponse(BaseModel):
    """Dokumen rekomendasi lengkap: lima blok, bentuk sama dengan CLI."""

    schema_version: str
    model: ModelInfo
    input: InputInfo
    rules: Rules
    recommendations: list[RecommendationEntry]


class PredictionEntry(BaseModel):
    """Satu entri prediksi murni: tanpa pembanding historis dan klasifikasi."""

    student: str
    as_of: str
    window_start: str
    window_end: str
    horizon_days: int
    method: str
    model_name: str
    target_column: str
    predicted_total_expense_7d: float | None = Field(
        default=None,
        description="Proyeksi total 7 hari; null bila riwayat belum cukup.",
    )
    lower_bound: float | None = None
    upper_bound: float | None = None
    tolerance: float
    model_status: str
    usage_warning: str
    clipped: bool
    status: str
    history_days: int


class PredictionResponse(BaseModel):
    """Dokumen prediksi lengkap: empat blok, tanpa blok ``rules`` rekomendasi."""

    schema_version: str
    model: ModelInfo
    input: InputInfo
    predictions: list[PredictionEntry]


# =============================================================================
# Blok permintaan
# =============================================================================
class TransactionIn(BaseModel):
    """Satu baris transaksi kiriman klien.

    Nilai **tidak** dibatasi di sini (mis. ``amount`` boleh negatif) supaya
    penolakan memakai pesan validasi milik :mod:`finmind_ml.preprocessing` —
    satu sumber aturan, sama seperti yang dibaca CLI dari ``expenses.csv``.
    """

    model_config = ConfigDict(extra="forbid")

    date: date
    student: str
    category: str
    amount: float


class ForecastRequest(BaseModel):
    """Permintaan prediksi/rekomendasi untuk satu mahasiswa.

    Tanpa ``transactions``, riwayat dibaca dari ``data/raw/expenses.csv``
    (perilaku yang sama dengan CLI). Dengan ``transactions``, riwayat diambil
    dari kiriman klien sehingga penolakan input tidak valid dapat diuji lewat
    HTTP, bukan hanya lewat modul.

    .. note::
       ``data/raw/expenses.csv`` adalah **dataset lama** (5 mahasiswa, nominal
       INR, 2024) yang dipertahankan sebagai pembanding. Artefak produksi
       dilatih pada ``data/raw/expenses_idr_synthetic.csv`` (30 mahasiswa,
       IDR, 2025), sehingga nama seperti ``SYNTH_001`` hanya dikenali bila
       riwayat dikirim lewat ``transactions``.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"student": "SYNTH_001", "method": "ml"},
                {"student": "SYNTH_001", "as_of": "2025-12-31"},
            ]
        },
    )

    student: str = Field(description="Nama mahasiswa yang diprediksi.")
    as_of: date | None = Field(
        default=None,
        description=(
            "Tanggal dasar prediksi. Bila kosong, dipakai tanggal transaksi "
            "terakhir mahasiswa tersebut."
        ),
    )
    method: MethodName = Field(
        default=forecasting.METHOD_ML,
        description="Metode prediksi: model terpilih atau baseline rata-rata global.",
    )
    transactions: list[TransactionIn] | None = Field(
        default=None,
        description=(
            "Riwayat transaksi kiriman klien. Bila kosong, dipakai "
            "data/raw/expenses.csv."
        ),
    )


class RecommendationRequest(ForecastRequest):
    """Permintaan rekomendasi; bidangnya sama dengan permintaan prediksi."""


#: Jumlah kunci yang wajib ada pada satu entri rekomendasi.
EXPECTED_RECOMMENDATION_KEYS = 22

assert len(RecommendationEntry.model_fields) == EXPECTED_RECOMMENDATION_KEYS, (
    "Jumlah bidang RecommendationEntry berubah dari kontrak 22 kunci: "
    f"{len(RecommendationEntry.model_fields)}"
)
assert preprocessing.MIN_HISTORY_DAYS == recommendation.RECENT_WINDOW_DAYS, (
    "Batas histori minimum berbeda dengan jendela pembanding rekomendasi: "
    f"{preprocessing.MIN_HISTORY_DAYS} vs {recommendation.RECENT_WINDOW_DAYS}"
)
