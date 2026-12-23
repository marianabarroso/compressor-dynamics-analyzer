# -*- coding: utf-8 -*-
"""THD y THD+N en la meseta de compresión de una captura de tone burst.

Usa una FFT de 262.144 puntos, ventana Blackman-Harris de siete términos y banda
de 20 Hz a 22 kHz, sin ponderar. La banda difiere de la de las lecturas de REW
(0 a 45,6 kHz), así que ambas series no son intercambiables. El tramo (5,0 a 7,73 s de cada ráfaga, a 96 kHz) queda dentro del segmento de
+12 dBu y lejos del ataque y de la liberación.

Uso::

    python medir_thdn.py capturas/MBC4000_1000Hz.flac --freq 1000
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from compressor_dynamics_analyzer import cargar_audio
from tone_burst_generator import ToneBurst

N_FFT = 262_144
INICIO_S = 5.0
BANDA_HZ = (20.0, 22_000.0)
# Coeficientes de la ventana Blackman-Harris de siete términos.
BH7 = (0.27105140069342, 0.43329793923448, 0.21812299954311, 0.06592544638803,
       0.01081174209837, 0.00077658482522, 0.00001388721735)
SEMIANCHO = 12      # bins a cada lado que abarcan el lóbulo principal


def medir_thdn(x: np.ndarray, fs: int, f: float) -> dict[str, float]:
    """Mide un tramo estacionario. Devuelve niveles en dBFS de pico y %."""
    n = x.size
    k = np.arange(n)
    w = sum((-1) ** i * c * np.cos(2 * np.pi * i * k / n) for i, c in enumerate(BH7))
    p = np.abs(np.fft.rfft((x - x.mean()) * w)) ** 2
    fr = np.fft.rfftfreq(n, 1 / fs)

    def potencia(fc: float) -> float:
        return float(p[np.abs(fr - fc) <= SEMIANCHO * fs / n].sum())

    fund = potencia(f)
    arm = [potencia(h * f) for h in range(2, int(BANDA_HZ[1] // f) + 1)]
    total = float(p[(fr >= BANDA_HZ[0]) & (fr <= BANDA_HZ[1])].sum())
    # Amplitud de pico de un seno cuya potencia ventaneada es `fund`.
    amplitud = np.sqrt(4 * fund / (n * np.sum(w ** 2)))
    return dict(fundamental_dbfs=float(20 * np.log10(amplitud)),
                h2_pct=float(100 * np.sqrt(arm[0] / fund)),
                h3_pct=float(100 * np.sqrt(arm[1] / fund)),
                thd_pct=float(100 * np.sqrt(sum(arm) / fund)),
                thdn_pct=float(100 * np.sqrt(max(total - fund, 0) / fund)))


def medir_captura(ruta: str | Path, f: float, canal: int | None = None) -> list[dict]:
    """Una medición por ráfaga, en la meseta de compresión."""
    y, fs = cargar_audio(ruta, canal)
    est = ToneBurst(freq_hz=f, fs=fs)
    if INICIO_S + N_FFT / fs > est.t_liberacion_s:
        raise ValueError("La FFT no entra en la meseta a esta frecuencia de muestreo.")
    out = []
    for k in range(est.repeticiones):
        i = round((k * est.periodo_s + INICIO_S) * fs)
        if i + N_FFT <= y.size:
            out.append(medir_thdn(y[i:i + N_FFT], fs, f))
    return out


def guardar_thdn(capturas: list[tuple[str, Path]], f: float, destino: Path) -> None:
    """CSV con la media y el desvío estándar entre ráfagas de cada equipo."""
    with open(destino, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        for i, (equipo, ruta) in enumerate(capturas):
            r = medir_captura(ruta, f)
            if i == 0:
                w.writerow(["equipo"] + [f"{c}_{s}" for c in r[0] for s in ("media", "de")]
                           + ["rafagas"])
            fila = [equipo]
            for c in r[0]:
                v = np.array([x[c] for x in r])
                fila += [f"{v.mean():.4f}", f"{v.std(ddof=1):.4f}"]
            w.writerow(fila + [len(r)])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="THD+N en la meseta de compresión")
    p.add_argument("archivos", type=Path, nargs="+")
    p.add_argument("--freq", type=float, required=True)
    a = p.parse_args(argv)
    for ruta in a.archivos:
        r = medir_captura(ruta, a.freq)
        m = {c: np.array([x[c] for x in r]) for c in r[0]}
        print(f"{ruta.name}: fundamental {m['fundamental_dbfs'].mean():.2f} dBFS, "
              f"H2 {m['h2_pct'].mean():.3f} %, H3 {m['h3_pct'].mean():.3f} %, "
              f"THD {m['thd_pct'].mean():.3f} %, THD+N {m['thdn_pct'].mean():.3f} % "
              f"(DE {m['thdn_pct'].std(ddof=1):.3f}, n = {len(r)})")


if __name__ == "__main__":
    main()
