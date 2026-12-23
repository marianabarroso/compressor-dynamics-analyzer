# -*- coding: utf-8 -*-
"""Gráfico comparativo de ráfagas grabadas (forma de onda).

Cada fila es un equipo y cada columna una frecuencia. Opcionalmente se iguala
el nivel previo al escalón con el de un equipo de referencia, mediante un único
factor constante por captura. El factor se calcula **siempre con capturas de la
misma frecuencia** y no altera tiempos ni relaciones de nivel internas.

Uso: ejecutar con las capturas en ``capturas/`` (o editar CARPETA al final).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compressor_dynamics_analyzer import cargar_audio

VENTANA_PREVIA_S = (2.0, 3.0)     # tramo estable a 0 dBu de la primera ráfaga


def nivel_previo(y: np.ndarray, fs: int) -> float:
    """Amplitud de pico equivalente (raíz de 2 por valor eficaz)."""
    a, b = (round(v * fs) for v in VENTANA_PREVIA_S)
    nivel = float(np.sqrt(2 * np.mean(y[a:b] ** 2)))
    if nivel < 1e-5:
        raise ValueError("No hay señal en la ventana previa al escalón.")
    return nivel


def graficar_rafagas(capturas: dict[str, dict[float, Path]],
                     referencia: str | None = None,
                     x_lim: tuple[float, float] = (28.0, 40.0),
                     y_lim: tuple[float, float] = (-1.0, 1.0)) -> plt.Figure:
    """``capturas[equipo][frecuencia_hz] = ruta``. Devuelve la figura."""
    freqs = sorted({f for c in capturas.values() for f in c}, reverse=True)
    fig, ejes = plt.subplots(len(capturas), len(freqs), squeeze=False, sharex=True,
                             sharey=True, constrained_layout=True,
                             figsize=(6 * len(freqs), 2.6 * len(capturas)))
    nivel_ref = {}
    if referencia is not None:
        nivel_ref = {f: nivel_previo(*cargar_audio(r))
                     for f, r in capturas[referencia].items()}
    for fila, (equipo, por_freq) in zip(ejes, capturas.items()):
        for ax, f in zip(fila, freqs):
            if f not in por_freq:
                ax.set_visible(False)
                continue
            y, fs = cargar_audio(por_freq[f])
            k = nivel_ref[f] / nivel_previo(y, fs) if f in nivel_ref else 1.0
            print(f"{equipo:12} {f:6g} Hz  factor {k:.4f} ({20 * np.log10(k):+.2f} dB)")
            a, b = (round(v * fs) for v in x_lim)
            seg = y[max(a, 0):b] * k
            ax.plot(np.arange(max(a, 0), max(a, 0) + seg.size) / fs, seg,
                    color="black", lw=0.4, rasterized=True)
            ax.set(title=f"{equipo} ({f:g} Hz)", xlim=x_lim, ylim=y_lim)
            ax.grid(alpha=0.3)
    for ax in ejes[-1]:
        ax.set_xlabel("Tiempo (s)")
    for ax in ejes[:, 0]:
        ax.set_ylabel("Amplitud (lineal)")
    return fig


if __name__ == "__main__":
    CARPETA = Path(__file__).resolve().parent / "capturas"
    FET = {equipo: {f: CARPETA / f"{equipo.replace(' ', '')}_{f}Hz.flac" for f in (1000, 125)}
           for equipo in ("B176LN", "Hairball", "UA 1176")}
    graficar_rafagas(FET, referencia="B176LN")
    # El MBC4000 va aparte y sin referencia: es otra familia de equipos.
    graficar_rafagas({"MBC4000": {1000: CARPETA / "MBC4000_1000Hz.flac"}})
    plt.show()
