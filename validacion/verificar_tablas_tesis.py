# -*- coding: utf-8 -*-
"""Recalcula las Tablas 13, 14 y 16 desde las capturas y las compara con la tesis.

Uso: python validacion/verificar_tablas_tesis.py   (requiere ``capturas/``)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from compressor_dynamics_analyzer import analizar_archivo, resumir  # noqa: E402
from medir_thdn import medir_captura  # noqa: E402

CAPTURAS = RAIZ / "capturas"
# Valores publicados: (media, desvío estándar) de diez ráfagas.
TABLA_13 = {
    "B176LN": dict(ataque_63_ms=(2.02, 0.01), ataque_2db_ms=(2.03, 0.01),
                   liberacion_63_ms=(143.72, 2.77), liberacion_2db_ms=(149.61, 3.16),
                   gr_db=(5.53, 0.01), sobrepico_db=(4.99, 0.01)),
    "Hairball": dict(ataque_63_ms=(0.68, 0.00), ataque_2db_ms=(0.71, 0.00),
                     liberacion_63_ms=(150.65, 0.44), liberacion_2db_ms=(213.65, 1.18),
                     gr_db=(6.30, 0.01), sobrepico_db=(4.34, 0.01)),
    "UA1176": dict(ataque_63_ms=(0.63, 0.01), ataque_2db_ms=(0.74, 0.00),
                   liberacion_63_ms=(115.74, 1.14), liberacion_2db_ms=(370.27, 7.22),
                   gr_db=(9.38, 0.01), sobrepico_db=(6.81, 0.03)),
    "MBC4000": dict(ataque_63_ms=(0.20, 0.00), ataque_2db_ms=(0.23, 0.00),
                    liberacion_63_ms=(78.12, 0.09), liberacion_2db_ms=(105.87, 0.10),
                    gr_db=(7.58, 0.00), sobrepico_db=(3.04, 0.00)),
}
TABLA_14 = {
    "B176LN": dict(liberacion_63_ms=(149.44, 14.55), liberacion_2db_ms=(156.54, 16.87),
                   gr_db=(5.54, 0.03)),
    "Hairball": dict(liberacion_63_ms=(148.52, 1.17), liberacion_2db_ms=(194.14, 1.98),
                     gr_db=(6.10, 0.01)),
    "UA1176": dict(liberacion_63_ms=(113.03, 1.33), liberacion_2db_ms=(351.69, 6.14),
                   gr_db=(9.25, 0.01)),
}
# (THD+N, 2.º armónico, 3.er armónico) en %, y fundamental de salida en dBFS.
TABLA_16 = {"B176LN": (0.14, 0.05, 0.10, -7.9), "Hairball": (0.22, 0.09, 0.19, -5.3),
            "UA1176": (0.33, 0.03, 0.31, -13.2), "MBC4000": (3.96, 3.45, 1.87, -15.8)}


def comparar(nombre: str, tesis: float, valor: float, paso: float) -> bool:
    # Medio paso de redondeo, más un margen para los empates en el último dígito.
    ok = abs(valor - tesis) <= 0.55 * paso
    print(f"  {nombre:24} tesis {tesis:8.2f}   recalculado {valor:9.3f}   "
          f"{'ok' if ok else 'DIFIERE'}")
    return ok


def main(carpeta: Path = CAPTURAS) -> bool:
    todo = True
    latencia: dict[str, float] = {}
    for tabla, f, equipos in ((13, 1000, TABLA_13), (14, 125, TABLA_14)):
        for equipo, valores in equipos.items():
            res, _, _ = analizar_archivo(carpeta / f"{equipo}_{f}Hz.flac", f,
                                         latencia_ms=latencia.get(equipo))
            latencia.setdefault(equipo, res[0].latencia_ms)
            s = resumir(res)
            print(f"\nTabla {tabla}, {equipo}, {f} Hz")
            for m, (media, de) in valores.items():
                todo &= comparar(m, media, s[m]["media"], 0.01)
                todo &= comparar(m + " (DE)", de, s[m]["de"], 0.01)
            if f == 125:
                todo &= bool(np.isnan(s["ataque_63_ms"]["media"]))
    for equipo, (thdn, h2, h3, fund) in TABLA_16.items():
        r = medir_captura(carpeta / f"{equipo}_1000Hz.flac", 1000.0)
        m = {c: float(np.mean([x[c] for x in r])) for c in r[0]}
        print(f"\nTabla 16, {equipo}")
        todo &= comparar("thdn_pct", thdn, m["thdn_pct"], 0.01)
        todo &= comparar("h2_pct", h2, m["h2_pct"], 0.01)
        todo &= comparar("h3_pct", h3, m["h3_pct"], 0.01)
        todo &= comparar("fundamental_dbfs", fund, m["fundamental_dbfs"], 0.1)
    print("\nTodas coinciden." if todo else "\nHay diferencias.")
    return todo


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
