"""Aplikasi FastAPI FinMind ML: jembatan antara artefak forecasting dan Flutter.

Lapisan ini **sengaja tipis**. Ia tidak memuat satu pun perhitungan: setiap angka
berasal dari :func:`finmind_ml.forecasting.predict` atau
:func:`finmind_ml.recommendation.recommend`, dan setiap blok JSON disusun oleh
:func:`finmind_ml.recommendation.build_payload` — fungsi yang sama yang dipakai
``scripts/recommend.py``. Konsekuensinya, respons API tidak dapat menyimpang dari
keluaran CLI yang sudah diverifikasi.

Dua endpoint:

``POST /predict``
    Proyeksi total pengeluaran 7 hari beserta toleransi artefak. Tanpa pembanding
    historis, tanpa klasifikasi.

``POST /recommend``
    Proyeksi + pembanding laju 28 hari + klasifikasi (keputusan D3).

Keduanya menerima ``transactions`` opsional:

- **kosong** — riwayat dibaca dari ``data/raw/expenses.csv``, sama seperti CLI;
- **diisi** — riwayat diambil dari kiriman klien, sehingga penolakan input tidak
  valid (nominal negatif, kategori tak dikenal) dapat terjadi lewat HTTP.

.. note::
   ``data/raw/expenses.csv`` adalah **dataset lama** (5 mahasiswa, nominal INR,
   2024) yang dipertahankan sebagai pembanding dan sebagai jalur uji tanpa
   kiriman klien. Artefak produksi dilatih pada
   ``data/raw/expenses_idr_synthetic.csv`` (30 mahasiswa, IDR, 2025). Nama
   mahasiswa IDR seperti ``SYNTH_001`` hanya dikenali bila riwayat dikirim lewat
   ``transactions``; tanpa itu permintaan dijawab ``200`` dengan
   ``status: "INSUFFICIENT_HISTORY"``, bukan galat.

Kode status yang mungkin diterima klien:

- ``200`` — berhasil. Juga dipakai untuk ``status: "INSUFFICIENT_HISTORY"``
  (riwayat < 28 hari); itu keadaan normal, bukan galat, dan
  ``predicted_total_expense_7d`` bernilai ``null``.
- ``422`` — permintaan tidak memenuhi kontrak, atau transaksi kiriman klien tidak
  valid. Pesan ``detail`` berasal dari modul praproses apa adanya.
- ``503`` — artefak model atau berkas transaksi bawaan tidak dapat dibaca.

Menjalankan (dari akar repo)::

    uvicorn api.main:app --reload --port 8000

Dokumentasi interaktif: ``http://127.0.0.1:8000/docs``.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from functools import lru_cache
from typing import Annotated, Iterator

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException

from finmind_ml import forecasting, preprocessing, recommendation

from . import PROJECT_ROOT, schemas

#: Berkas transaksi bawaan; dipakai bila permintaan tidak menyertakan riwayat.
DEFAULT_TRANSACTIONS = PROJECT_ROOT / "data" / "raw" / "expenses.csv"

#: Artefak model hasil training notebook 02 (hanya dibaca, tidak pernah ditulis).
DEFAULT_ARTIFACT = PROJECT_ROOT / "models" / "expense_forecaster.joblib"

#: Label ``input.transactions`` ketika riwayat datang dari klien.
CLIENT_PAYLOAD_LABEL = "payload klien"

#: Versi kontrak JSON, mengikuti versi modul rekomendasi.
SCHEMA_VERSION = recommendation.RECOMMENDATION_VERSION

#: Awal pesan ``UserWarning`` dari ``OneHotEncoder`` untuk kategori tak dikenal.
UNKNOWN_CATEGORY_WARNING = "Found unknown categories"

app = FastAPI(
    title="FinMind ML API",
    version=SCHEMA_VERSION,
    description=(
        "Lapisan HTTP tipis di atas artefak forecasting FinMind ML. Tidak ada "
        "perhitungan di sini: seluruh angka berasal dari modul finmind_ml, dan "
        "setiap entri membawa model_status serta usage_warning artefak."
    ),
)


@lru_cache(maxsize=1)
def load_artifact() -> dict:
    """Memuat artefak model satu kali per proses.

    ``lru_cache`` dipakai supaya berkas ``.joblib`` tidak dibaca ulang pada
    setiap permintaan. Fungsi ini tidak pernah menulis apa pun.
    """
    return forecasting.load_artifact(DEFAULT_ARTIFACT)


def get_artifact() -> dict:
    """Dependency FastAPI: artefak siap pakai, atau ``503`` bila tidak termuat."""
    try:
        return load_artifact()
    except forecasting.ModelArtifactError as error:
        raise HTTPException(
            status_code=503,
            detail=f"Artefak model tidak dapat dimuat: {error}",
        ) from error


ArtifactDep = Annotated[dict, Depends(get_artifact)]



# =============================================================================
# Penyiapan masukan (tanpa perhitungan baru)
# =============================================================================
@contextmanager
def quiet_unknown_categories() -> Iterator[None]:
    """Meredam satu peringatan ``sklearn`` yang sudah diketahui penyebabnya.

    ``OneHotEncoder(handle_unknown="ignore")`` hanya belajar kategori dari bulan
    dan hari yang muncul di data latih, sehingga transformasi untuk nilai di luar
    rentang itu (mis. Desember/Januari pada dataset lama 2024, atau hari yang
    tidak ada di data latih) memicu ``UserWarning``. Itu perilaku kontrak fitur
    yang sudah dicatat pada ``docs/HANDOVER.md``, bukan galat, dan **tidak** boleh
    menjadi catatan pada entri JSON — bentuk keluaran harus tetap sama dengan
    CLI. Peredaman dibatasi pada pesan itu saja agar peringatan lain tetap
    terlihat di log server.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=f".*{UNKNOWN_CATEGORY_WARNING}.*")
        yield


def read_transactions(
    request: schemas.ForecastRequest,
) -> tuple[pd.DataFrame, str]:
    """Menyiapkan tabel transaksi dari CSV bawaan atau dari kiriman klien.

    Args:
        request: Permintaan yang mungkin menyertakan ``transactions``.

    Returns:
        Pasangan ``(tabel_transaksi, label_sumber)``. Label inilah yang ditulis
        ke ``input.transactions`` agar asal angka selalu terbaca.

    Raises:
        HTTPException: ``422`` bila transaksi kiriman klien tidak valid,
            ``503`` bila berkas bawaan tidak dapat dibaca.
    """
    if request.transactions is None:
        try:
            return (
                preprocessing.load_transactions(DEFAULT_TRANSACTIONS),
                DEFAULT_TRANSACTIONS.name,
            )
        except preprocessing.PreprocessingError as error:
            raise HTTPException(
                status_code=503,
                detail=f"Data transaksi bawaan tidak dapat dibaca: {error}",
            ) from error

    # mode="json" mengubah tanggal menjadi "YYYY-MM-DD" agar aturan format pada
    # validate_transactions berlaku sama seperti saat membaca CSV.
    frame = pd.DataFrame(
        [item.model_dump(mode="json") for item in request.transactions],
        columns=list(preprocessing.RAW_COLUMNS),
    )
    try:
        return preprocessing.validate_transactions(frame), CLIENT_PAYLOAD_LABEL
    except preprocessing.PreprocessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def build_window(
    transactions: pd.DataFrame,
    request: schemas.ForecastRequest,
) -> tuple[preprocessing.InferenceWindow | None, int]:
    """Menyiapkan fitur satu mahasiswa pada satu tanggal dasar.

    Args:
        transactions: Tabel transaksi yang sudah tervalidasi.
        request: Permintaan yang memuat ``student`` dan ``as_of``.

    Returns:
        Pasangan ``(jendela, panjang_riwayat)``. ``jendela`` bernilai ``None``
        bila riwayat belum mencapai :data:`preprocessing.MIN_HISTORY_DAYS`;
        pemanggil lalu menyusun entri ``INSUFFICIENT_HISTORY``, bukan galat.

    Raises:
        HTTPException: ``422`` bila tanggal dasar atau nama mahasiswa tidak
            memenuhi kontrak modul praproses.
    """
    try:
        window = preprocessing.build_inference_features(
            transactions, request.student, request.as_of
        )
    except preprocessing.InsufficientHistoryError as error:
        return None, error.history_days
    except preprocessing.PreprocessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return window, window.history_days


def as_of_label(request: schemas.ForecastRequest) -> str:
    """Label ``input.as_of``; sama dengan yang ditulis CLI lewat ``--as-of``."""
    if request.as_of is None:
        return recommendation.DEFAULT_AS_OF_LABEL
    return request.as_of.isoformat()


def run_forecast(
    request: schemas.ForecastRequest,
    artifact: dict,
) -> tuple[
    forecasting.ForecastResult | None,
    preprocessing.InferenceWindow | None,
    int,
    str,
]:
    """Menjalankan prediksi satu mahasiswa dari masukan sampai hasil.

    Returns:
        ``(hasil, jendela, panjang_riwayat, label_sumber)``. ``hasil`` dan
        ``jendela`` bernilai ``None`` bila riwayat belum cukup.
    """
    transactions, label = read_transactions(request)
    window, history_days = build_window(transactions, request)
    if window is None:
        return None, None, history_days, label

    with quiet_unknown_categories():
        try:
            result = forecasting.predict(
                window.features, artifact, method=request.method
            )
        except forecasting.PredictionError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
    return result, window, history_days, label


# =============================================================================
# Endpoint
# =============================================================================
@app.get("/health", tags=["status"], summary="Cek kesiapan artefak")
def health(artifact: ArtifactDep) -> dict:
    """Memastikan artefak termuat dan kontrak JSON yang dipakai sudah benar.

    Dipakai aplikasi Flutter untuk memastikan backend siap sebelum meminta
    prediksi. Tidak ada perhitungan: isinya identitas artefak apa adanya.
    """
    info = forecasting.describe_artifact(artifact)
    return {
        "status": "ok",
        "schema_version": SCHEMA_VERSION,
        "model": recommendation.describe_model(info),
    }


@app.post(
    "/predict",
    response_model=schemas.PredictionResponse,
    tags=["forecasting"],
    summary="Proyeksi total pengeluaran 7 hari",
)
def predict(request: schemas.ForecastRequest, artifact: ArtifactDep) -> dict:
    """Proyeksi murni: angka, batas toleransi, dan status artefak.

    Tidak memuat pembanding historis maupun klasifikasi; gunakan ``/recommend``
    bila yang dibutuhkan adalah rekomendasi anggaran (keputusan D3).
    """
    info = forecasting.describe_artifact(artifact)
    result, window, history_days, label = run_forecast(request, artifact)

    if result is None or window is None:
        entry = {
            "student": request.student,
            "as_of": "",
            "window_start": "",
            "window_end": "",
            "horizon_days": preprocessing.HORIZON_DAYS,
            "method": request.method,
            "model_name": info["model_name"],
            "target_column": info["target_column"],
            "predicted_total_expense_7d": None,
            "lower_bound": None,
            "upper_bound": None,
            "tolerance": info["tolerance_nominal"],
            "model_status": info["status"],
            "usage_warning": info["usage_warning"],
            "clipped": False,
            "status": recommendation.STATUS_INSUFFICIENT_HISTORY,
            "history_days": history_days,
        }
    else:
        # describe() memakai aritmetika tanggal yang sama dengan entri
        # rekomendasi, sehingga window_start/window_end tidak dihitung ulang.
        described = window.describe()
        entry = {
            "student": described["student"],
            "as_of": described["as_of"],
            "window_start": described["window_start"],
            "window_end": described["window_end"],
            "horizon_days": result.horizon_days,
            "method": result.method,
            "model_name": result.model_name,
            "target_column": result.target_column,
            "predicted_total_expense_7d": round(result.prediction, 2),
            "lower_bound": round(result.lower_bound, 2),
            "upper_bound": round(result.upper_bound, 2),
            "tolerance": round(result.tolerance, 2),
            "model_status": result.model_status,
            "usage_warning": result.usage_warning,
            "clipped": result.clipped,
            "status": recommendation.STATUS_OK,
            "history_days": history_days,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "model": recommendation.describe_model(info),
        "input": recommendation.describe_input(
            transactions_label=label,
            method=request.method,
            as_of_label=as_of_label(request),
            n_students=1,
        ),
        "predictions": [entry],
    }


@app.post(
    "/recommend",
    response_model=schemas.RecommendationResponse,
    tags=["recommendation"],
    summary="Rekomendasi anggaran 7 hari",
)
def recommend(
    request: schemas.RecommendationRequest, artifact: ArtifactDep
) -> dict:
    """Rekomendasi lengkap: proyeksi, pembanding laju 28 hari, dan klasifikasi.

    Bentuk respons identik dengan ``outputs/metrics/recommendation_example.json``
    karena dokumennya disusun oleh
    :func:`finmind_ml.recommendation.build_payload` — fungsi yang juga dipakai
    ``scripts/recommend.py``.
    """
    info = forecasting.describe_artifact(artifact)
    result, window, history_days, label = run_forecast(request, artifact)

    if result is None or window is None:
        entries = [
            recommendation.rejected_entry(
                request.student, history_days, request.method, info
            )
        ]
    else:
        try:
            with quiet_unknown_categories():
                recommendation_result = recommendation.recommend(
                    window.features,
                    artifact,
                    method=request.method,
                    student=window.student,
                    as_of=window.as_of,
                )
        except (
            recommendation.RecommendationError,
            forecasting.PredictionError,
        ) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        entry = recommendation_result.as_dict()
        entry["status"] = recommendation.STATUS_OK
        entry["history_days"] = history_days
        entries = [entry]

    return recommendation.build_payload(
        info,
        entries,
        transactions_label=label,
        method=request.method,
        as_of_label=as_of_label(request),
        n_students=1,
    )

