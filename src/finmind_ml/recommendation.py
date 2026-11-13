"""Menyusun rekomendasi anggaran 7 hari dari hasil prediksi forecasting.

Modul ini **tidak** memprediksi sendiri dan **tidak** melatih model. Seluruh angka
nominal berasal dari :mod:`finmind_ml.forecasting`; modul ini hanya menambah satu
lapisan penalaran yang dapat dilacak:

1. **Proyeksi** — total pengeluaran 7 hari beserta toleransi ``1,5 x MAE``.
2. **Pembanding historis** — laju belanja 28 hari terakhir, diskalakan ke 7 hari.
3. **Deviasi** — selisih proyeksi terhadap laju tersebut, nominal dan persen.
4. **Klasifikasi** — di atas / sejalan / di bawah, ditentukan oleh toleransi
   artefak, bukan ambang karangan.

Modul ini sengaja **tidak** menghasilkan saran tindakan ("kurangi jajan",
"hemat transport"). Data hanya memuat 5 mahasiswa selama 6 bulan sehingga tidak
ada dasar normatif untuk menyatakan berapa yang *seharusnya* dikeluarkan;
kalimat semacam itu adalah opini yang dibungkus angka. Batas ini ditetapkan pada
keputusan D3 di ``docs/DECISIONS.md``.

Karena itu, setiap angka yang keluar dari modul ini harus dapat ditelusuri ke satu
kolom fitur atau satu kunci artefak. Bila tidak bisa, angka itu tidak boleh ada.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import forecasting, preprocessing

#: Versi modul rekomendasi.
RECOMMENDATION_VERSION = "1.0.0"

#: Klasifikasi deviasi terhadap laju 28 hari terakhir.
LEVEL_ABOVE = "DI_ATAS_RATA_RATA_28D"
LEVEL_IN_LINE = "SEJALAN_DENGAN_RATA_RATA_28D"
LEVEL_BELOW = "DI_BAWAH_RATA_RATA_28D"
LEVELS = (LEVEL_ABOVE, LEVEL_IN_LINE, LEVEL_BELOW)

#: Jendela pembanding historis: jendela bergulir terpanjang pada kontrak fitur.
RECENT_WINDOW_DAYS = max(preprocessing.ROLLING_WINDOWS)

#: Kolom fitur yang memuat total belanja ``RECENT_WINDOW_DAYS`` hari terakhir.
RECENT_PACE_COLUMN = f"expense_sum_{RECENT_WINDOW_DAYS}d"

#: Berapa kali horizon masuk ke jendela pembanding (28 hari = 4 x 7 hari).
WEEKS_IN_RECENT_WINDOW = RECENT_WINDOW_DAYS // preprocessing.HORIZON_DAYS

assert RECENT_WINDOW_DAYS % preprocessing.HORIZON_DAYS == 0, (
    f"Jendela pembanding {RECENT_WINDOW_DAYS} hari tidak habis dibagi "
    f"horizon {preprocessing.HORIZON_DAYS} hari"
)
assert RECENT_PACE_COLUMN in preprocessing.FEATURE_COLUMNS, (
    f"Kolom '{RECENT_PACE_COLUMN}' tidak ada pada kontrak fitur model"
)

#: Status entri: rekomendasi berhasil dihitung dari artefak.
STATUS_OK = "OK"

#: Status entri: riwayat belum mencapai :data:`preprocessing.MIN_HISTORY_DAYS`.
STATUS_INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"

#: Label ``input.as_of`` ketika tanggal dasar mengikuti observasi terakhir.
DEFAULT_AS_OF_LABEL = "tanggal terakhir tiap mahasiswa"


class RecommendationError(ValueError):
    """Masukan rekomendasi tidak memenuhi kontrak modul."""


@dataclass(frozen=True)
class Recommendation:
    """Rekomendasi satu pengguna untuk satu jendela tujuh hari.

    Attributes:
        student: Nama mahasiswa, bila diketahui pemanggil (boleh kosong).
        as_of: Tanggal dasar prediksi, atau ``None`` bila tidak diberikan.
        horizon_days: Panjang horizon prediksi (hari).
        method: ``ml`` atau ``baseline_global_mean``.
        model_name: Model/baseline yang menghasilkan angka proyeksi.
        predicted_total: Proyeksi total pengeluaran ``horizon_days`` hari.
        lower_bound: ``max(0, predicted_total - tolerance)``.
        upper_bound: ``predicted_total + tolerance``.
        tolerance: Toleransi operasional (``1,5 x MAE`` data uji).
        recent_window_days: Panjang jendela pembanding historis (hari).
        recent_weekly_pace: Belanja ``recent_window_days`` hari terakhir
            diskalakan ke ``horizon_days`` hari.
        deviation_nominal: ``predicted_total - recent_weekly_pace``.
        deviation_pct: Deviasi relatif terhadap laju, ``None`` bila laju nol.
        level: Salah satu :data:`LEVELS`.
        model_status: Status kelayakan artefak hasil evaluasi notebook.
        usage_warning: Peringatan penyajian yang wajib ikut ditampilkan.
        clipped: ``True`` bila proyeksi mentah negatif dan dipangkas ke nol.
        notes: Catatan tambahan yang menjelaskan batas pembacaan angka.
    """

    student: str
    as_of: pd.Timestamp | None
    horizon_days: int
    method: str
    model_name: str
    predicted_total: float
    lower_bound: float
    upper_bound: float
    tolerance: float
    recent_window_days: int
    recent_weekly_pace: float
    deviation_nominal: float
    deviation_pct: float | None
    level: str
    model_status: str
    usage_warning: str
    clipped: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def window_start(self) -> str:
        """Hari pertama yang diprediksi, atau string kosong bila ``as_of`` kosong."""
        if self.as_of is None:
            return ""
        return f"{self.as_of + pd.Timedelta(days=1):%Y-%m-%d}"

    @property
    def window_end(self) -> str:
        """Hari terakhir yang diprediksi, atau string kosong bila ``as_of`` kosong."""
        if self.as_of is None:
            return ""
        return f"{self.as_of + pd.Timedelta(days=self.horizon_days):%Y-%m-%d}"

    def as_dict(self) -> dict:
        """Bentuk siap-JSON/siap-CSV dengan urutan kunci tetap."""
        return {
            "student": self.student,
            "as_of": "" if self.as_of is None else f"{self.as_of:%Y-%m-%d}",
            "window_start": self.window_start,
            "window_end": self.window_end,
            "horizon_days": self.horizon_days,
            "method": self.method,
            "model_name": self.model_name,
            "predicted_total_expense_7d": round(self.predicted_total, 2),
            "lower_bound": round(self.lower_bound, 2),
            "upper_bound": round(self.upper_bound, 2),
            "tolerance": round(self.tolerance, 2),
            "recent_window_days": self.recent_window_days,
            "recent_weekly_pace": round(self.recent_weekly_pace, 2),
            "deviation_nominal": round(self.deviation_nominal, 2),
            "deviation_pct": (
                None if self.deviation_pct is None else round(self.deviation_pct, 2)
            ),
            "level": self.level,
            "model_status": self.model_status,
            "usage_warning": self.usage_warning,
            "clipped": self.clipped,
            "notes": list(self.notes),
        }


# =============================================================================
# Pembanding historis dan klasifikasi
# =============================================================================
def describe_rules() -> dict:
    """Ringkasan aturan modul, dipakai untuk header CLI/API dan pengujian."""
    return {
        "version": RECOMMENDATION_VERSION,
        "horizon_days": preprocessing.HORIZON_DAYS,
        "recent_window_days": RECENT_WINDOW_DAYS,
        "recent_pace_column": RECENT_PACE_COLUMN,
        "weeks_in_recent_window": WEEKS_IN_RECENT_WINDOW,
        "levels": list(LEVELS),
        "level_rule": (
            "|deviasi| <= toleransi artefak => sejalan; di luar toleransi "
            "mengikuti tanda deviasi"
        ),
    }


def _parse_as_of(as_of: pd.Timestamp | str | None) -> pd.Timestamp | None:
    """Menormalkan tanggal dasar; ``None`` berarti tanggal tidak diketahui."""
    if as_of is None:
        return None
    parsed = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(parsed):
        raise RecommendationError(
            f"Tanggal as_of tidak valid: {as_of!r}. Gunakan format YYYY-MM-DD."
        )
    return pd.Timestamp(parsed).normalize()


def _recent_weekly_paces(features: pd.DataFrame, artifact: dict) -> list[float]:
    """Laju belanja jendela pembanding, diskalakan ke satu horizon.

    Nilainya berasal langsung dari kolom :data:`RECENT_PACE_COLUMN`
    (``expense_sum_28d``) dibagi :data:`WEEKS_IN_RECENT_WINDOW`, sehingga tidak ada
    konstanta tersembunyi di jalur ini.

    Raises:
        RecommendationError: bila kolom pembanding tidak ada atau nilainya bukan
            bilangan hingga.
    """
    ordered = forecasting.validate_feature_frame(features, artifact)
    if RECENT_PACE_COLUMN not in ordered.columns:
        raise RecommendationError(
            f"Kolom '{RECENT_PACE_COLUMN}' tidak ditemukan pada tabel fitur. "
            "Susun fitur dengan finmind_ml.preprocessing.build_inference_features."
        )

    values = ordered[RECENT_PACE_COLUMN].to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise RecommendationError(
            f"Kolom '{RECENT_PACE_COLUMN}' memuat nilai bukan bilangan hingga "
            "(NaN/inf); pembanding historis tidak dapat dihitung."
        )
    return [float(value) / WEEKS_IN_RECENT_WINDOW for value in values]


def _classify(deviation: float, tolerance: float) -> str:
    """Klasifikasi deviasi memakai toleransi artefak sebagai ambang.

    Selisih yang masih di dalam toleransi tidak dapat dibedakan dari galat model
    (``1,5 x MAE`` data uji), sehingga dilaporkan sebagai **sejalan** — bukan naik
    atau turun. Ambang ini sengaja tidak dikarang: ia diambil dari angka yang
    sudah tercatat pada artefak.
    """
    if abs(deviation) <= tolerance:
        return LEVEL_IN_LINE
    return LEVEL_ABOVE if deviation > 0 else LEVEL_BELOW


def _build_notes(
    recent_weekly_pace: float,
    tolerance: float,
    clipped: bool,
) -> tuple[str, ...]:
    """Catatan yang menjelaskan batas pembacaan angka, bukan saran tindakan."""
    notes: list[str] = []
    if recent_weekly_pace == 0.0:
        notes.append(
            f"Belanja {RECENT_WINDOW_DAYS} hari terakhir bernilai nol sehingga "
            "perbandingan relatif tidak dapat dihitung; deviasi hanya dilaporkan "
            "dalam nominal."
        )
    elif recent_weekly_pace < tolerance:
        notes.append(
            f"Laju {RECENT_WINDOW_DAYS} hari lebih kecil daripada toleransi model; "
            "persentase deviasi kurang stabil dibaca dan lebih tepat dibaca sebagai "
            "indikasi arah."
        )
    if clipped:
        notes.append("Proyeksi mentah negatif dan dipangkas ke nol.")
    return tuple(notes)


# =============================================================================
# Antarmuka publik
# =============================================================================
def recommend_batch(
    features: pd.DataFrame,
    artifact: dict,
    method: str = forecasting.METHOD_ML,
    students: list[str] | None = None,
    as_of: pd.Timestamp | str | None = None,
) -> list[Recommendation]:
    """Menyusun rekomendasi untuk setiap baris fitur yang diberikan.

    Args:
        features: Tabel fitur, satu baris per pengguna/tanggal, disiapkan oleh
            :func:`finmind_ml.preprocessing.build_inference_features`.
        artifact: Payload hasil :func:`finmind_ml.forecasting.load_artifact`.
        method: ``ml`` (default) atau ``baseline_global_mean``.
        students: Nama mahasiswa sejajar baris ``features``; boleh ``None`` bila
            pemanggil tidak memerlukan identitas pada keluaran.
        as_of: Tanggal dasar prediksi untuk seluruh baris; boleh ``None``.

    Returns:
        Daftar :class:`Recommendation` dengan urutan sama seperti baris masukan.

    Raises:
        RecommendationError: bila jumlah nama tidak sejajar dengan jumlah baris
            atau tanggal dasar tidak dapat dibaca.
        forecasting.PredictionError: bila ``features`` bukan DataFrame atau
            tidak sesuai kontrak model.
    """
    if not isinstance(features, pd.DataFrame):
        raise forecasting.PredictionError(
            f"Fitur harus berupa pandas.DataFrame, diterima {type(features).__name__}."
        )

    # Kesalahan pemanggil diperiksa sebelum model dijalankan: gagal cepat, tanpa
    # memicu peringatan encoder yang membingungkan pada keluaran.
    names: list[str] | None = None
    if students is not None:
        names = [str(name) for name in students]
        if len(names) != len(features):
            raise RecommendationError(
                f"Jumlah nama ({len(names)}) tidak sama dengan jumlah baris fitur "
                f"({len(features)})."
            )
    as_of_timestamp = _parse_as_of(as_of)

    results = forecasting.predict_batch(features, artifact, method=method)
    paces = _recent_weekly_paces(features, artifact)

    if names is None:
        names = [""] * len(results)

    recommendations: list[Recommendation] = []
    for name, result, pace in zip(names, results, paces):
        deviation = result.prediction - pace
        recommendations.append(
            Recommendation(
                student=name,
                as_of=as_of_timestamp,
                horizon_days=result.horizon_days,
                method=result.method,
                model_name=result.model_name,
                predicted_total=result.prediction,
                lower_bound=result.lower_bound,
                upper_bound=result.upper_bound,
                tolerance=result.tolerance,
                recent_window_days=RECENT_WINDOW_DAYS,
                recent_weekly_pace=pace,
                deviation_nominal=deviation,
                deviation_pct=None if pace == 0.0 else deviation / pace * 100.0,
                level=_classify(deviation, result.tolerance),
                model_status=result.model_status,
                usage_warning=result.usage_warning,
                clipped=result.clipped,
                notes=_build_notes(pace, result.tolerance, result.clipped),
            )
        )
    return recommendations


def recommend(
    features: pd.DataFrame,
    artifact: dict,
    method: str = forecasting.METHOD_ML,
    student: str = "",
    as_of: pd.Timestamp | str | None = None,
) -> Recommendation:
    """Rekomendasi satu baris fitur; melempar error bila jumlah baris bukan satu."""
    if not isinstance(features, pd.DataFrame):
        raise forecasting.PredictionError(
            f"Fitur harus berupa pandas.DataFrame, diterima {type(features).__name__}."
        )
    if len(features) != 1:
        raise RecommendationError(
            f"recommend() memerlukan tepat 1 baris fitur, diterima {len(features)}. "
            "Gunakan recommend_batch() untuk banyak baris."
        )
    return recommend_batch(
        features, artifact, method=method, students=[student], as_of=as_of
    )[0]


# =============================================================================
# Penyusunan dokumen JSON (dipakai bersama oleh CLI dan lapisan API)
# =============================================================================
def rejected_entry(
    student: str,
    history_days: int,
    method: str,
    info: dict,
) -> dict:
    """Entri JSON untuk mahasiswa yang riwayatnya belum cukup untuk diprediksi.

    Kunci tetap ditulis lengkap dengan nilai ``null`` agar pembaca JSON (termasuk
    aplikasi Flutter) tidak perlu menebak bentuk objeknya. Status entri adalah
    :data:`STATUS_INSUFFICIENT_HISTORY`, bukan galat: riwayat yang belum mencapai
    :data:`preprocessing.MIN_HISTORY_DAYS` adalah keadaan normal, bukan kegagalan
    sistem.

    Args:
        student: Nama mahasiswa yang ditolak.
        history_days: Panjang riwayat yang tersedia (hari).
        method: Metode prediksi yang diminta pemanggil.
        info: Keluaran :func:`finmind_ml.forecasting.describe_artifact`.

    Returns:
        Satu entri JSON dengan 22 kunci yang sama seperti entri berstatus
        :data:`STATUS_OK`.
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
        "recent_window_days": RECENT_WINDOW_DAYS,
        "recent_weekly_pace": None,
        "deviation_nominal": None,
        "deviation_pct": None,
        "level": None,
        "model_status": info["status"],
        "usage_warning": info["usage_warning"],
        "clipped": False,
        "notes": [],
        "status": STATUS_INSUFFICIENT_HISTORY,
        "history_days": history_days,
    }


def describe_model(info: dict) -> dict:
    """Blok ``model`` pada dokumen JSON: identitas artefak dan batas pemakaiannya.

    ``status`` dan ``usage_warning`` selalu ikut, sesuai keputusan D3: keluaran
    rekomendasi tidak boleh tampil tanpa keduanya.

    Args:
        info: Keluaran :func:`finmind_ml.forecasting.describe_artifact`.

    Returns:
        Lima kunci: ``name``, ``status``, ``tolerance_nominal``,
        ``ml_beats_baseline``, ``usage_warning``.
    """
    return {
        "name": info["model_name"],
        "status": info["status"],
        "tolerance_nominal": info["tolerance_nominal"],
        "ml_beats_baseline": info["ml_beats_baseline"],
        "usage_warning": info["usage_warning"],
    }


def describe_input(
    *,
    transactions_label: str,
    method: str,
    as_of_label: str,
    n_students: int,
) -> dict:
    """Blok ``input`` pada dokumen JSON: konteks yang menghasilkan angka.

    Args:
        transactions_label: Label sumber transaksi (nama berkas atau penanda
            payload klien).
        method: Metode prediksi yang dipakai.
        as_of_label: Label tanggal dasar; gunakan
            :data:`DEFAULT_AS_OF_LABEL` bila mengikuti observasi terakhir.
        n_students: Jumlah mahasiswa yang diminta.

    Returns:
        Empat kunci: ``transactions``, ``method``, ``as_of``, ``n_students``.
    """
    return {
        "transactions": transactions_label,
        "method": method,
        "as_of": as_of_label,
        "n_students": n_students,
    }


def build_payload(
    info: dict,
    entries: list[dict],
    *,
    transactions_label: str,
    method: str,
    as_of_label: str,
    n_students: int,
) -> dict:
    """Menyusun dokumen JSON lengkap: lima blok dengan urutan kunci tetap.

    Blok ``model`` dan ``rules`` berasal langsung dari artefak dan
    :func:`describe_rules`, sehingga status kelayakan artefak dan peringatan
    penyajian selalu ikut terbawa pada setiap keluaran — amanat keputusan D3.
    Fungsi ini dipakai bersama oleh ``scripts/recommend.py`` dan lapisan API agar
    bentuk JSON tidak pernah bercabang menjadi dua versi.

    Args:
        info: Keluaran :func:`finmind_ml.forecasting.describe_artifact`.
        entries: Daftar entri rekomendasi yang sudah siap-JSON.
        transactions_label: Label sumber transaksi pada blok ``input``.
        method: Metode prediksi yang dipakai.
        as_of_label: Label tanggal dasar; gunakan
            :data:`DEFAULT_AS_OF_LABEL` bila mengikuti observasi terakhir.
        n_students: Jumlah mahasiswa yang diminta.

    Returns:
        Dokumen siap-``json.dumps`` dengan kunci ``schema_version``, ``model``,
        ``input``, ``rules``, dan ``recommendations``.
    """
    return {
        "schema_version": RECOMMENDATION_VERSION,
        "model": describe_model(info),
        "input": describe_input(
            transactions_label=transactions_label,
            method=method,
            as_of_label=as_of_label,
            n_students=n_students,
        ),
        "rules": describe_rules(),
        "recommendations": entries,
    }

