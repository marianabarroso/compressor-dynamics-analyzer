# -*- coding: utf-8 -*-
"""Analiza todas las capturas de la tesis. Se ejecuta con F5 en Spyder.

Escribe en SALIDA un CSV por captura (una fila por ráfaga), un resumen con
media y desvío estándar, una figura de control por captura y la THD+N a 1 kHz.
De ahí salen las Tablas 13, 14 y 16. No modifica las capturas.
"""
from __future__ import annotations

import csv
from pathlib import Path

from compressor_dynamics_analyzer import (METRICAS, analizar_archivo, graficar,
                                          guardar_csv, imprimir, resumir)
from medir_thdn import guardar_thdn

# ----------------------------- CONFIGURACIÓN ------------------------------
RAIZ = Path(__file__).resolve().parent
CARPETA = RAIZ / "capturas"         # carpeta con las grabaciones
SALIDA = RAIZ / "resultados"
CAPTURAS = [                        # (equipo, frecuencia en Hz, archivo)
    ("B176LN", 1000, "B176LN_1000Hz.flac"),
    ("Hairball", 1000, "Hairball_1000Hz.flac"),
    ("UA 1176", 1000, "UA1176_1000Hz.flac"),
    ("MBC4000", 1000, "MBC4000_1000Hz.flac"),
    ("B176LN", 125, "B176LN_125Hz.flac"),
    ("Hairball", 125, "Hairball_125Hz.flac"),
    ("UA 1176", 125, "UA1176_125Hz.flac"),
    ("MBC4000", 125, "MBC4000_125Hz.flac"),
]
# --------------------------------------------------------------------------


def main(carpeta: Path = CARPETA, salida: Path = SALIDA) -> None:
    import matplotlib.pyplot as plt

    salida.mkdir(parents=True, exist_ok=True)
    filas = []
    # La latencia es de la cadena, no de la frecuencia: se estima a 1 kHz,
    # donde es más precisa, y se aplica también a la captura de 125 Hz.
    latencia: dict[str, float] = {}
    for equipo, f, archivo in CAPTURAS:
        res, y, est = analizar_archivo(carpeta / archivo, f,
                                       latencia_ms=latencia.get(equipo))
        latencia.setdefault(equipo, res[0].latencia_ms)
        nombre = f"{equipo.replace(' ', '')}_{f}Hz"
        imprimir(res, f"{equipo}, {f} Hz")
        guardar_csv(res, salida / f"{nombre}.csv")
        fig = graficar(y, est, res[1], equipo)
        fig.savefig(salida / f"{nombre}.png", dpi=150)
        plt.close(fig)
        s = resumir(res)
        avisos = " | ".join(dict.fromkeys(a for r in res for a in r.avisos))
        filas.append([equipo, f] + [v for m in METRICAS for v in
                                    (f"{s[m]['media']:.3f}", f"{s[m]['de']:.3f}")]
                     + [s["gr_db"]["n"], avisos])
    with open(salida / "resumen.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["equipo", "frecuencia_hz"]
                   + [c for m in METRICAS for c in (f"{m}_media", f"{m}_de")]
                   + ["rafagas", "avisos"])
        w.writerows(filas)
    guardar_thdn([(e, carpeta / a) for e, f, a in CAPTURAS if f == 1000], 1000.0,
                 salida / "thdn_1kHz.csv")


if __name__ == "__main__":
    main()
