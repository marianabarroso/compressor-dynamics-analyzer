# -*- coding: utf-8 -*-
"""Compresor sintético de respuesta conocida, para validar el analizador.

La ganancia se impone analíticamente; el valor verdadero de cada tiempo sale
de esa curva y no del código que se está validando.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tone_burst_generator import ToneBurst  # noqa: E402


def curva_db(t, est, gr, tau_a, tau_l, tau_l2=None, peso2=0.0):
    """Ganancia (dB): ataque exponencial y liberación de una o dos etapas."""
    g = np.zeros_like(t)
    a = (t >= est.t_ataque_s) & (t < est.t_liberacion_s)
    g[a] = -gr * (1 - np.exp(-(t[a] - est.t_ataque_s) / tau_a))
    b = t >= est.t_liberacion_s
    u = t[b] - est.t_liberacion_s
    l2 = np.exp(-u / tau_l2) if tau_l2 else 0.0
    g[b] = -gr * ((1 - peso2) * np.exp(-u / tau_l) + peso2 * l2)
    return g


def grabar(est: ToneBurst, gr=8.0, tau_a=1e-3, tau_l=0.1, tau_l2=None, peso2=0.0,
           latencia_s=0.0, h2=0.0, h3=0.0, pasaaltos_hz=0.0, ruido_dbfs=None,
           polaridad=1.0, ganancia_db=0.0):
    """Señal que registraría la interfaz a la salida del compresor."""
    n = round(est.periodo_s * est.fs) * est.repeticiones
    t = np.arange(n) / est.fs - latencia_s
    tc = np.mod(t, est.periodo_s)
    tc[t < 0] = est.periodo_s - 1e-6
    s = np.sin(2 * np.pi * est.freq_hz * tc)
    y = est.amplitud(tc) * 10 ** ((curva_db(tc, est, gr, tau_a, tau_l, tau_l2, peso2)
                                   + ganancia_db) / 20)
    y = polaridad * y * (s + h2 * s ** 2 + h3 * s ** 3)
    if pasaaltos_hz:                       # acople capacitivo de primer orden
        k = np.pi * pasaaltos_hz / est.fs
        y = lfilter([1 / (1 + k), -1 / (1 + k)], [1, -(1 - k) / (1 + k)], y)
    if ruido_dbfs is not None:
        y = y + 10 ** (ruido_dbfs / 20) * np.random.default_rng(1).normal(size=n)
    return y


def verdad(est, gr, tau_a, tau_l, tau_l2=None, peso2=0.0):
    """Tiempos verdaderos (ms) leídos de la curva analítica, con paso de 1 us."""
    t = est.t_ataque_s + np.arange(0, 0.2, 1e-6)
    ga = curva_db(t, est, gr, tau_a, tau_l)
    u = est.t_liberacion_s + np.arange(0, est.dur_post_s, 1e-5)
    gl = curva_db(u, est, gr, tau_a, tau_l, tau_l2, peso2)
    q = 1 - np.exp(-1)

    def primero(c, paso):
        return float(np.argmax(c)) * paso * 1e3 if c.any() else np.nan

    return dict(ataque_63_ms=primero(ga <= -q * gr, 1e-6),
                ataque_2db_ms=primero(ga <= -gr + 2, 1e-6),
                liberacion_63_ms=primero(gl >= -(1 - q) * gr, 1e-5),
                liberacion_2db_ms=primero(gl >= -2, 1e-5))
