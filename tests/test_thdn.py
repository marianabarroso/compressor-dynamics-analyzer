# -*- coding: utf-8 -*-
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medir_thdn import N_FFT, medir_thdn  # noqa: E402


@pytest.mark.parametrize("h2, h3, ruido", [(0.04, 0.02, 0), (1e-4, 5e-5, 0), (1e-3, 0, 1e-3)])
def test_distorsion_conocida(h2, h3, ruido):
    fs, a = 96_000, 0.25
    w = 2 * np.pi * 1000 * np.arange(N_FFT) / fs
    x = a * (np.sin(w) + h2 * np.sin(2 * w) + h3 * np.sin(3 * w))
    x += a * ruido * np.random.default_rng(0).normal(size=N_FFT)
    r = medir_thdn(x, fs, 1000.0)
    # Ruido blanco: solo cuenta la parte que cae dentro de los 22 kHz.
    n2 = 2 * ruido ** 2 * 22 / 48
    assert r["fundamental_dbfs"] == pytest.approx(20 * np.log10(a), abs=0.01)
    assert r["thdn_pct"] == pytest.approx(100 * np.sqrt(h2**2 + h3**2 + n2), rel=0.02)
