# -*- coding: utf-8 -*-
"""Generador de ráfagas sinusoidales (tone bursts) para ensayar compresores.

Estructura de cada ciclo, según A. Moore, Till y Wakefield (2016), que siguen
el método de Metzler:

    0 dBu (4 s)  ->  +12 dBu (4 s)  ->  0 dBu (4 s)  ->  silencio (2 s)

Los valores por defecto reproducen, muestra por muestra, los archivos
``toneburst_1kHz_dBu_TEST.wav`` y ``toneburst_125Hz_dBu_TEST.wav`` empleados
en la tesis (0 dBu = -12,3 dBFS de pico; ciclo de 14 s; 10 repeticiones).

Uso::

    python tone_burst_generator.py --freq 1000 125 --outdir tonebursts
    python tone_burst_generator.py --freq 1000 --cal_dbfs -18

Referencias
-----------
Moore, A., Till, R., & Wakefield, J. P. (2016). An investigation into the sonic
    signature of three classic dynamic range compressors (Convention Paper
    9572). 140th AES Convention, París.
Metzler, B. (2005). The audio measurement handbook (como se citó en Moore
    et al., 2016).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class ToneBurst:
    """Especificación del estímulo. Niveles en dBFS de pico, tiempos en s."""

    freq_hz: float = 1000.0
    fs: int = 96_000
    nivel_ref_dbfs: float = -12.3   # nivel de pico que corresponde a 0 dBu
    salto_db: float = 12.0          # incremento del segmento central
    dur_pre_s: float = 4.0
    dur_alto_s: float = 4.0
    dur_post_s: float = 4.0
    silencio_s: float = 2.0
    repeticiones: int = 10

    def __post_init__(self) -> None:
        if not 0 < self.freq_hz < self.fs / 2:
            raise ValueError("La frecuencia debe estar entre 0 y fs/2.")
        if self.salto_db <= 0:
            raise ValueError("salto_db debe ser positivo.")
        if min(self.dur_pre_s, self.dur_alto_s, self.dur_post_s) <= 0:
            raise ValueError("Los tres segmentos deben tener duración positiva.")
        if self.silencio_s < 0 or self.repeticiones < 1:
            raise ValueError("Silencio >= 0 y repeticiones >= 1.")
        # Un estímulo recortado agrega distorsión propia que después se
        # atribuiría al compresor; por eso es un error y no una advertencia.
        if self.nivel_ref_dbfs + self.salto_db > 0:
            raise ValueError("El segmento alto supera 0 dBFS: bajá nivel_ref_dbfs.")

    # Instantes de los escalones dentro de cada ciclo.
    @property
    def t_ataque_s(self) -> float:
        return self.dur_pre_s

    @property
    def t_liberacion_s(self) -> float:
        return self.dur_pre_s + self.dur_alto_s

    @property
    def t_fin_s(self) -> float:
        return self.t_liberacion_s + self.dur_post_s

    @property
    def periodo_s(self) -> float:
        return self.t_fin_s + self.silencio_s

    def amplitud(self, t: np.ndarray) -> np.ndarray:
        """Amplitud de pico del estímulo en el instante t (s) del ciclo."""
        ref = 10 ** (self.nivel_ref_dbfs / 20)
        alto = ref * 10 ** (self.salto_db / 20)
        a = np.where((t >= self.t_ataque_s) & (t < self.t_liberacion_s), alto, ref)
        return np.where((t >= 0) & (t < self.t_fin_s), a, 0.0)


def generar(cfg: ToneBurst) -> np.ndarray:
    """Devuelve la señal completa (float64, mono)."""
    n = round(cfg.periodo_s * cfg.fs)
    # Los límites de segmento se fijan en muestras enteras; el corrimiento de
    # media muestra evita que un error de redondeo mueva el escalón.
    t = np.arange(n) / cfg.fs
    # La fase es continua en todo el ciclo. Con 4 s por segmento y frecuencia
    # entera, cada escalón cae en un cruce por cero y no hay discontinuidad.
    ciclo = cfg.amplitud(t + 0.5 / cfg.fs) * np.sin(2 * np.pi * cfg.freq_hz * t)
    return np.tile(ciclo, cfg.repeticiones)


def guardar(cfg: ToneBurst, destino: str | Path) -> Path:
    """Escribe el estímulo en WAV PCM de 24 bits y devuelve la ruta."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destino), generar(cfg), cfg.fs, subtype="PCM_24")
    return destino


def main(argv: list[str] | None = None) -> None:
    d = ToneBurst()
    p = argparse.ArgumentParser(
        description="Genera tone bursts para el ensayo de compresores.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--freq", type=float, nargs="+", default=[1000.0, 125.0],
                   help="una o más frecuencias, separadas por espacios (Hz)")
    p.add_argument("--sr", type=int, default=d.fs, help="frecuencia de muestreo")
    p.add_argument("--cal_dbfs", type=float, default=d.nivel_ref_dbfs,
                   help="dBFS de pico que corresponden a 0 dBu")
    p.add_argument("--salto_db", type=float, default=d.salto_db)
    p.add_argument("--silencio", type=float, default=d.silencio_s)
    p.add_argument("--repeticiones", type=int, default=d.repeticiones)
    p.add_argument("--outdir", type=Path, default=Path("tonebursts"))
    a = p.parse_args(argv)
    for f in a.freq:
        cfg = ToneBurst(freq_hz=f, fs=a.sr, nivel_ref_dbfs=a.cal_dbfs,
                        salto_db=a.salto_db, silencio_s=a.silencio,
                        repeticiones=a.repeticiones)
        ruta = guardar(cfg, a.outdir / f"toneburst_{f:g}Hz.wav")
        print(f"{ruta}: {cfg.nivel_ref_dbfs:g} / {cfg.nivel_ref_dbfs + cfg.salto_db:g} dBFS, "
              f"ciclo de {cfg.periodo_s:g} s x {cfg.repeticiones}")


if __name__ == "__main__":
    main()
