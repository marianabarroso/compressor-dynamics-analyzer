# -*- coding: utf-8 -*-
"""Ganancia del MBC4000 en compresión, por separado en cada semiciclo (1 kHz).

Respalda el comentario sobre la asimetría que acompaña a la Tabla 16. Se usan
solo las muestras en que el estímulo supera la mitad de su pico (SENO_MINIMO);
el intervalo depende de ese umbral, porque la onda está deformada.

Uso: python validacion/semiciclos_mbc4000.py   (requiere ``capturas/``)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from compressor_dynamics_analyzer import (SENO_MINIMO, analizar_rafaga,  # noqa: E402
                                          cargar_audio, estimar_latencia)
from tone_burst_generator import ToneBurst  # noqa: E402

FREQ_HZ = 1000.0


def main() -> None:
    y, fs = cargar_audio(RAIZ / "capturas" / "MBC4000_1000Hz.flac")
    est = ToneBurst(freq_hz=FREQ_HZ, fs=fs)
    latencia, _ = estimar_latencia(y, est)
    limites: dict[str, list[tuple[float, float]]] = {"positivo": [], "negativo": []}
    for k in range(est.repeticiones):
        r, z = analizar_rafaga(y, est, k, latencia)
        # Segunda mitad del segmento de +12 dBu: régimen estable.
        regimen = (z.t >= 6.0) & (z.t < 7.9)
        seno = np.sin(2 * np.pi * FREQ_HZ * z.t + np.radians(r.desfase_grados))
        for nombre, m in (("positivo", seno >= SENO_MINIMO),
                          ("negativo", seno <= -SENO_MINIMO)):
            g = z.g_directa[regimen & m]
            limites[nombre].append((g.min(), g.max()))
    for nombre, v in limites.items():
        minimo, maximo = np.mean(v, axis=0)
        print(f"Semiciclo {nombre}: ganancia entre {minimo:.1f} y {maximo:.1f} dB")


if __name__ == "__main__":
    main()
