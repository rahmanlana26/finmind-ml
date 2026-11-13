"""Lapisan HTTP FinMind ML untuk aplikasi Flutter.

Paket ini **tidak** memuat logika Machine Learning maupun perhitungan
rekomendasi. Seluruh angka berasal dari :mod:`finmind_ml.forecasting` dan
:mod:`finmind_ml.recommendation`; berkas di sini hanya menerjemahkan permintaan
HTTP menjadi pemanggilan fungsi tersebut lalu mengembalikan JSON dengan bentuk
yang sama seperti CLI (keputusan D3 dan D4 pada ``docs/DECISIONS.md``).

Modul:
    schemas : model Pydantic yang menyalin kontrak JSON ``recommendation_example.json``
    main    : aplikasi FastAPI dengan endpoint ``POST /predict`` dan ``POST /recommend``
"""

from __future__ import annotations

import sys
from pathlib import Path

#: Akar repo, dipakai untuk menemukan ``src/``, ``models/``, dan ``data/``.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Modul finmind_ml hidup di src/ dan tidak dipasang sebagai paket, sehingga jalur
# ini disiapkan sekali saat paket api diimpor. Pola yang sama dipakai scripts/*.py.
_SRC = str(PROJECT_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

__all__ = ["PROJECT_ROOT"]
