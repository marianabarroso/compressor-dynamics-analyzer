# -*- coding: utf-8 -*-
"""Validación del analizador con compresores sintéticos de respuesta conocida.

Compara, para cada caso, el valor verdadero con la lectura del analizador. Escribe validacion_sintetica.csv.
"""
from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from compresor_sintetico import ToneBurst, grabar, verdad
from compressor_dynamics_analyzer import analizar_senal  # ruta agregada por compresor_sintetico

MEDIDAS = ("ataque_63_ms", "ataque_2db_ms", "liberacion_63_ms", "liberacion_2db_ms")
# Cadena realista: valores del orden de los observados en las capturas FET
# (acople con desfase de unos 12 grados a 125 Hz, latencia de 0,25 ms).
REAL = dict(latencia_s=0.25e-3, h2=0.003, h3=0.008, pasaaltos_hz=27.0, ruido_dbfs=-75.0)
TAUS = ((0.1, 20), (0.2, 50), (0.3, 80), (0.5, 100), (0.8, 150), (1, 200),
        (2, 300), (5, 500), (10, 800))


def casos():
    for f in (1000.0, 125.0):
        for nombre, cadena in (("ideal", {}), ("cadena real", REAL)):
            for ta, tl in TAUS:
                yield f, nombre, dict(gr=8.0, tau_a=ta / 1e3, tau_l=tl / 1e3), cadena
        for gr in (3.0, 5.5, 9.4):
            yield f, "cadena real", dict(gr=gr, tau_a=6e-4, tau_l=0.12), REAL
        yield f, "liberacion en dos etapas", dict(
            gr=9.4, tau_a=6e-4, tau_l=0.07, tau_l2=0.6, peso2=0.35), REAL


def evaluar(caso):
    f, nombre, din, cadena = caso
    est = ToneBurst(freq_hz=f, repeticiones=2)
    y = grabar(est, **din, **cadena)
    real = verdad(est, **din)
    r = analizar_senal(y, est)[1]
    return [dict(frecuencia_hz=f, cadena=nombre, gr_db=din["gr"], medida=m,
                 verdadero=real[m], analizador=getattr(r, m))
            for m in MEDIDAS] + [dict(
                frecuencia_hz=f, cadena=nombre, gr_db=din["gr"], medida="gr_db",
                verdadero=din["gr"], analizador=r.gr_db)]


def main() -> list[dict]:
    with ProcessPoolExecutor() as ex:
        filas = [x for b in ex.map(evaluar, list(casos())) for x in b]
    destino = Path(__file__).with_name("validacion_sintetica.csv")
    with open(destino, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"{'f':>5} {'medida':18}{'verdadero':>10}{'analizador':>11}  cadena")
    for x in filas:
        print(f"{x['frecuencia_hz']:5.0f} {x['medida']:18}{x['verdadero']:10.2f}"
              f"{x['analizador']:11.2f}  {x['cadena']}")
    return filas


if __name__ == "__main__":
    main()
