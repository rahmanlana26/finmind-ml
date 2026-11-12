"""FinMind ML — modul praproses, forecasting, dan rekomendasi pengeluaran 7-hari.

Paket ini menyatukan logika yang sebelumnya hanya hidup di dalam notebook agar
dapat dipakai ulang tanpa bergantung pada kernel Jupyter.

Modul:
    preprocessing  : transaksi mentah -> agregasi harian -> fitur histori -> fitur model
    forecasting    : memuat artefak model/baseline dan menghasilkan prediksi 7 hari
    recommendation : menyusun rekomendasi anggaran dari prediksi (proyeksi + laju 28 hari)
"""

from . import forecasting, preprocessing, recommendation

__all__ = ["preprocessing", "forecasting", "recommendation"]

