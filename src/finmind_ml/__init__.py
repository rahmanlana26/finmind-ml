"""FinMind ML — modul praproses dan forecasting pengeluaran mahasiswa 7-hari.

Paket ini menyatukan logika yang sebelumnya hanya hidup di dalam notebook agar
dapat dipakai ulang tanpa bergantung pada kernel Jupyter.

Modul:
    preprocessing : transaksi mentah -> agregasi harian -> fitur histori -> fitur model
    forecasting   : memuat artefak model/baseline dan menghasilkan prediksi 7 hari
"""

from . import forecasting, preprocessing

__all__ = ["preprocessing", "forecasting"]
