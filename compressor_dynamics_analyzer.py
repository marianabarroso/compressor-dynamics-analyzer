# -*- coding: utf-8 -*-
"""Análisis de la respuesta dinámica de compresores a partir de tone bursts.

Principio
---------
El estímulo es conocido, así que no hace falta deducir el comportamiento del
compresor de la forma de la envolvente de salida: se calcula directamente la
**ganancia en función del tiempo**, G(t) = salida / estímulo, en dB. Con el
equipo en bypass, G(t) es constante. Los tiempos se miden sobre G(t):

    G_pre   ganancia estable antes del escalón (sin compresión)
    G_comp  ganancia estable durante el segmento de +12 dB
    GR      G_pre - G_comp, reducción de ganancia estacionaria (dB)

    Ataque 63,2 %      del escalón de subida hasta que se completa el 63,2 %
                       del recorrido G_pre -> G_comp
    Ataque 2 dB        del escalón de subida hasta quedar a 2 dB de G_comp
    Liberación 63,2 %  del escalón de bajada hasta recuperar el 63,2 % de GR
    Liberación 2 dB    del escalón de bajada hasta quedar a 2 dB de G_pre

El 63,2 % (1 - 1/e) es la definición de constante de tiempo de Giannoulis,
Massberg y Reiss (2012). Un tiempo al 63,2 % solo equivale a la constante tau
de un circuito RC si la respuesta es exponencial, cosa que aquí no se supone.
El 63,2 % se toma sobre la ganancia en dB, la unidad en que se expresa la GR.
Sobre amplitud lineal el resultado es otro:
la liberación de los 1176 da 244 a 264 ms en vez de 116 a 151 ms a 1 kHz. Hay
que declarar siempre la escala.
El criterio de 2 dB es el de la IEC 60268-8:1973 (cláusulas 20.1 y 21.1), que
cuenta ambos tiempos desde el escalón de entrada, no desde el pico de salida.
El estímulo es el de Moore et al. (2016) y no el de la norma, que pide un
escalón de 6 dB sobre el nivel de referencia y, de preferencia, 10 kHz.

El criterio de 2 dB depende de cuánto se comprime: con GR = 9 dB exige
recuperar el 78 % y con GR = 5,5 dB, el 64 %. Para comparar equipos con
distinta GR corresponde usar el 63,2 %.

Dos estimadores de G(t)
-----------------------
* ``ganancia_directa`` (para el ataque): cociente muestra a muestra, solo donde
  el estímulo supera la mitad de su pico. Resuelve fracciones de período.
* ``ganancia_sincronica`` (para niveles y liberación): cociente de amplitudes
  de la fundamental, promediadas en un período. Es inmune a armónicos y a
  tensión continua, pero no resuelve menos de un período.

La envolvente de Hilbert no se usa para medir: su núcleo no es causal y ante un
escalón oscila antes y después de él; con una portadora de 125 Hz ese error es
del orden del ataque de un 1176.

Límites (ver validacion/): lo que no se puede medir se informa como NaN con su
motivo en ``avisos``. Nunca hay que reemplazarlo por 0.

Uso::

    python compressor_dynamics_analyzer.py capturas/B176LN_1000Hz.flac --freq 1000
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import soundfile as sf

from tone_burst_generator import ToneBurst

VERSION = "1.0-thesis"

FRACCION = 1 - np.exp(-1)      # 63,2 %
TOLERANCIA_DB = 2.0            # criterio de 2 dB
SENO_MINIMO = 0.5              # |sen| mínimo para el cociente directo
MARGEN_S = 0.1                 # silencio que se conserva antes de cada ráfaga

# Umbrales de aceptación (criterios propios, justificados en validacion/).
GR_MINIMA_DB = 1.0             # por debajo no hay transición que medir
DERIVA_MAX_DB = 0.2            # cambio admitido dentro de una ventana estable
RECUPERACION_MAX_DB = 0.5      # |G_post - G_pre| admitido al final
THD_AVISO = 0.03               # por encima se avisa
THD_MAX = 0.10                 # por encima "envolvente" deja de tener sentido
FASE_MAX_GRADOS = 5.0          # desfase de la cadena que degrada el ataque


@dataclass
class ResultadoDinamico:
    """Resultado de una ráfaga. Tiempos en ms, niveles y ganancias en dB."""

    rafaga: int = 1
    ataque_63_ms: float = np.nan
    ataque_2db_ms: float = np.nan
    liberacion_63_ms: float = np.nan
    liberacion_2db_ms: float = np.nan
    gr_db: float = np.nan             # reducción de ganancia estacionaria
    sobrepico_db: float = np.nan      # pico de la onda respecto del régimen
    g_pre_db: float = np.nan
    g_comp_db: float = np.nan
    g_post_db: float = np.nan
    thd_comp_pct: float = np.nan      # armónicos 2 a 10, régimen comprimido
    latencia_ms: float = np.nan
    desfase_grados: float = np.nan    # fase de la cadena a la frecuencia del tono
    avisos: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------

def _db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def cargar_audio(ruta: str | Path, canal: Optional[int] = None) -> tuple[np.ndarray, int]:
    """Lee un archivo de audio. Si es estéreo exige elegir canal (0 o 1).

    No se promedian canales: si difieren en latencia o polaridad, la suma
    alteraría la envolvente que se quiere medir.
    """
    x, fs = sf.read(str(ruta), dtype="float64", always_2d=True)
    if x.shape[1] > 1 and canal is None:
        raise ValueError(f"{ruta}: tiene {x.shape[1]} canales; indicá cuál analizar.")
    return x[:, canal or 0], fs


def _fasor(y: np.ndarray, t: np.ndarray, f: float, t0: float, t1: float) -> complex:
    """Amplitud y fase (respecto de sen) de la componente f entre t0 y t1."""
    # Número entero de períodos: así las demás armónicas y la continua se anulan.
    t1 = t0 + np.floor((t1 - t0) * f) / f
    m = (t >= t0) & (t < t1)
    return 2j * np.mean(y[m] * np.exp(-2j * np.pi * f * t[m]))


def primer_cruce(g: np.ndarray, i0: int, i1: int, umbral: float,
                 sube: bool, permanencia: int) -> float:
    """Índice fraccionario del primer cruce que se sostiene ``permanencia``
    muestras; NaN si no lo hay. La permanencia descarta el rizado."""
    seg = g[i0:i1]
    c = seg >= umbral if sube else seg <= umbral
    acum = np.r_[0, np.cumsum(c)]
    k = max(1, permanencia)
    j = np.flatnonzero(acum[k:] - acum[:-k] == k)
    if j.size == 0:
        return np.nan
    j = int(j[0])
    if j == 0:
        return float(i0)
    a, b = seg[j - 1], seg[j]
    return i0 + j - 1 + (umbral - a) / (b - a)


# --------------------------------------------------------------------------
# Alineación temporal
# --------------------------------------------------------------------------

def estimar_latencia(y: np.ndarray, est: ToneBurst) -> tuple[float, float]:
    """Retardo (s) de la grabación, medido en el arranque de cada ráfaga.

    La ráfaga nace del silencio con fase cero, de modo que se busca el retardo
    que mejor ajusta un seno que empieza en ese instante. Usar solo el primer
    0,6 ms evita que influyan la acción del compresor y el desfase de los
    acoples. Devuelve la mediana entre ráfagas y el residuo relativo.
    """
    fs, f = est.fs, est.freq_hz
    ds, res = [], []
    # La primera ráfaga puede estar cortada si la latencia es negativa.
    for k in range(1 if est.repeticiones > 1 else 0, est.repeticiones):
        i0 = round(k * est.periodo_s * fs)
        a = max(0, i0 - round(0.05 * fs))
        seg = y[a:i0 + round(0.1 * fs)]
        if seg.size < round(0.1 * fs):
            break
        pico = np.max(np.abs(seg))
        if pico < 1e-4:
            continue
        # Inicio aproximado: 5 % del pico, muy por encima del ruido de fondo.
        n0 = a + int(np.flatnonzero(np.abs(seg) > 0.05 * pico)[0])
        n = np.arange(max(0, n0 - round(3e-4 * fs)), n0 + round(6e-4 * fs))
        t = (n - i0) / fs
        yy = y[n]

        def residuo(d: float) -> float:
            m = np.sin(2 * np.pi * f * (t - d)) * (t >= d)
            return 1 - (m @ yy) ** 2 / ((m @ m) * (yy @ yy) + 1e-30)

        centro = (n0 - i0) / fs
        for paso in (1e-5, 1e-6):                  # búsqueda gruesa y fina
            malla = centro + np.arange(-40, 41) * paso
            r = [residuo(d) for d in malla]
            centro = float(malla[int(np.argmin(r))])
        ds.append(centro)
        res.append(min(r))
    if not ds:
        raise RuntimeError("No se encontró el comienzo de ninguna ráfaga: "
                           "revisá la frecuencia y el período del estímulo.")
    return float(np.median(ds)), float(np.median(res))


# --------------------------------------------------------------------------
# Estimadores de ganancia
# --------------------------------------------------------------------------

def ganancia_directa(y: np.ndarray, amp: np.ndarray, seno: np.ndarray,
                     t: np.ndarray) -> np.ndarray:
    """G(t) en dB por cociente muestra a muestra.

    Cerca de los cruces por cero el cociente está mal condicionado, así que
    allí se interpola linealmente entre las muestras válidas vecinas.
    """
    ok = (np.abs(seno) >= SENO_MINIMO) & (amp > 0)
    return np.interp(t, t[ok], _db(y[ok] / (amp[ok] * seno[ok])))


def ganancia_sincronica(y: np.ndarray, x: np.ndarray, t: np.ndarray,
                        est: ToneBurst) -> np.ndarray:
    """G(t) en dB de la fundamental, por detección síncrona en un período.

    Se aplica la misma operación a la salida y al estímulo; el efecto del
    promediado sobre los escalones se compensa en el cociente.
    """
    n = max(2, round(est.fs / est.freq_hz))

    def amplitud(v: np.ndarray) -> np.ndarray:
        z = np.r_[0, np.cumsum(v * np.exp(-2j * np.pi * est.freq_hz * t))]
        a = np.zeros(v.size)
        h = n // 2
        a[h:h + v.size - n + 1] = 2 * np.abs(z[n:] - z[:-n]) / n
        return a

    ax = amplitud(x)
    g = _db(amplitud(y)) - _db(ax)
    g[ax < 1e-3 * ax.max()] = np.nan      # silencio: la ganancia no existe
    return g


# --------------------------------------------------------------------------
# Análisis
# --------------------------------------------------------------------------

@dataclass
class Trazas:
    """Señales intermedias de una ráfaga, para graficar o inspeccionar.
    ``t`` se cuenta desde el comienzo de la ráfaga, ya sin latencia."""

    t: np.ndarray
    y: np.ndarray
    g_directa: np.ndarray
    g_sincronica: np.ndarray


def analizar_rafaga(y: np.ndarray, est: ToneBurst, k: int,
                    latencia_s: float) -> tuple[ResultadoDinamico, Trazas]:
    """Analiza la ráfaga k (desde 0) de la grabación completa ``y``."""
    fs, f = est.fs, est.freq_hz
    i0 = round((k * est.periodo_s - MARGEN_S) * fs)
    n = np.arange(i0, i0 + round((MARGEN_S + est.t_fin_s + MARGEN_S) * fs))
    if n[-1] >= y.size + round(MARGEN_S * fs):
        raise ValueError(f"La grabación termina antes que la ráfaga {k + 1}.")
    # Fuera del archivo se completa con silencio (ráfaga 1 y última).
    dentro = (n >= 0) & (n < y.size)
    seg = np.zeros(n.size)
    seg[dentro] = y[n[dentro]]
    t = n / fs - k * est.periodo_s - latencia_s

    ta, tl, tf = est.t_ataque_s, est.t_liberacion_s, est.t_fin_s
    r = ResultadoDinamico(rafaga=k + 1, latencia_ms=latencia_s * 1e3)

    # Referencia: el estímulo ideal con la fase que tiene el tono en régimen.
    # El desfase proviene de los acoples de la cadena (pasaaltos), no de la
    # latencia, y sin esta corrección el cociente directo se deforma.
    # Ventanas estables: la segunda mitad de cada segmento.
    v_pre = (ta / 2, ta - 0.1)
    v_comp = ((ta + tl) / 2, tl - 0.1)
    v_post = ((tl + tf) / 2, tf - 0.1)
    fase = float(np.angle(_fasor(seg, t, f, *v_pre)))
    amp = est.amplitud(t)
    seno = np.sin(2 * np.pi * f * t + fase)
    gd = ganancia_directa(seg, amp, seno, t)
    gs = ganancia_sincronica(seg, amp * seno, t, est)
    trazas = Trazas(t, seg, gd, gs)

    # Un desfase de 180 grados es una inversión de polaridad, no un acople.
    r.desfase_grados = (np.degrees(fase) + 90) % 180 - 90

    def nivel(v: tuple[float, float]) -> tuple[float, float]:
        a, b = v
        m1 = np.nanmean(gs[(t >= a) & (t < (a + b) / 2)])
        m2 = np.nanmean(gs[(t >= (a + b) / 2) & (t < b)])
        return float((m1 + m2) / 2), float(m2 - m1)

    r.g_pre_db, d_pre = nivel(v_pre)
    r.g_comp_db, d_comp = nivel(v_comp)
    r.g_post_db, _ = nivel(v_post)
    r.gr_db = r.g_pre_db - r.g_comp_db

    fund = abs(_fasor(seg, t, f, *v_comp))
    arm = [abs(_fasor(seg, t, h * f, *v_comp)) for h in range(2, 11) if h * f < fs / 2]
    r.thd_comp_pct = 100 * float(np.sqrt(np.sum(np.square(arm))) / max(fund, 1e-12))

    # --- Condiciones sin las cuales no hay tiempos que medir -------------
    if r.gr_db < GR_MINIMA_DB:
        r.avisos.append(f"GR de {r.gr_db:.2f} dB: no hay compresión medible.")
        return r, trazas
    if r.thd_comp_pct > 100 * THD_MAX:
        r.avisos.append(
            f"THD de {r.thd_comp_pct:.0f} % en compresión: la onda está deformada dentro "
            "de cada ciclo y no existe una envolvente de la que medir tiempos.")
        return r, trazas
    if r.thd_comp_pct > 100 * THD_AVISO:
        r.avisos.append(f"THD de {r.thd_comp_pct:.1f} % en compresión: revisar la captura.")

    paso_a = int(np.searchsorted(t, ta))
    paso_l = int(np.searchsorted(t, tl))
    fin = int(np.searchsorted(t, tf - 1 / f))
    periodo = round(fs / f)

    # Sobrepico de la forma de onda respecto de la amplitud de régimen.
    tramo = np.abs(seg[paso_a:paso_a + round(0.1 * fs)])
    r.sobrepico_db = float(_db(tramo.max()) - _db(fund))

    def tiempo(g, a, b, umbral, sube, perm, t0) -> float:
        i = primer_cruce(g, a, b, umbral, sube, perm)
        # i es fraccionario; t es uniforme, así que alcanza con extrapolar.
        return (t[0] + i / fs - t0) * 1e3

    # --- Ataque -----------------------------------------------------------
    if abs(d_comp) > DERIVA_MAX_DB or abs(d_pre) > DERIVA_MAX_DB:
        r.avisos.append("Los niveles de referencia no están estabilizados.")
    # Media onda de permanencia: el cociente se renueva en cada semiciclo.
    a63 = tiempo(gd, paso_a, paso_l, r.g_pre_db - FRACCION * r.gr_db, False, periodo // 2, ta)
    a2 = tiempo(gd, paso_a, paso_l, r.g_comp_db + TOLERANCIA_DB, False, periodo // 2, ta)
    # Resolución: un décimo de período; dos períodos si la cadena desfasa el
    # tono, porque el transitorio del acople se superpone con el ataque.
    limite = 1e3 / f * (2.0 if abs(r.desfase_grados) > FASE_MAX_GRADOS else 0.1)
    for nombre, valor in (("ataque_63_ms", a63), ("ataque_2db_ms", a2)):
        if nombre == "ataque_2db_ms" and r.gr_db <= TOLERANCIA_DB:
            r.avisos.append("GR menor que 2 dB: el criterio de 2 dB no aplica.")
        elif np.isnan(valor):
            r.avisos.append(f"{nombre}: no se alcanza el umbral.")
        elif valor < limite:
            r.avisos.append(f"{nombre}: menor que la resolución a {f:g} Hz "
                            f"(< {limite:g} ms).")
        else:
            setattr(r, nombre, valor)

    # --- Liberación -------------------------------------------------------
    if abs(r.g_post_db - r.g_pre_db) > RECUPERACION_MAX_DB:
        r.avisos.append("La ganancia no vuelve a su valor inicial antes del fin "
                        "del tono: los tiempos de liberación pueden ser mayores.")
    l63 = tiempo(gs, paso_l, fin, r.g_comp_db + FRACCION * r.gr_db, True, periodo, tl)
    l2 = tiempo(gs, paso_l, fin, r.g_pre_db - TOLERANCIA_DB, True, periodo, tl)
    for nombre, valor in (("liberacion_63_ms", l63), ("liberacion_2db_ms", l2)):
        if nombre == "liberacion_2db_ms" and r.gr_db <= TOLERANCIA_DB:
            continue
        if np.isnan(valor):
            r.avisos.append(f"{nombre}: no se alcanza el umbral.")
        elif valor < 1e3 / f:
            r.avisos.append(f"{nombre}: menor que un período ({1e3 / f:g} ms).")
        else:
            setattr(r, nombre, valor)
    return r, trazas


def analizar_senal(y: np.ndarray, est: ToneBurst,
                   latencia_ms: Optional[float] = None) -> list[ResultadoDinamico]:
    """Analiza todas las ráfagas. Si no se da la latencia, la estima."""
    aviso = None
    if latencia_ms is None:
        lat, residuo = estimar_latencia(y, est)
        if residuo > 1e-3:
            aviso = (f"Latencia estimada con residuo alto ({residuo:.1e}); conviene "
                     "indicar la medida en la captura de 1 kHz de la misma cadena.")
    else:
        lat = latencia_ms / 1e3
    out = [analizar_rafaga(y, est, k, lat)[0] for k in range(est.repeticiones)]
    if aviso:
        for r in out:
            r.avisos.insert(0, aviso)
    return out


def analizar_archivo(ruta: str | Path, freq_hz: float, canal: Optional[int] = None,
                     latencia_ms: Optional[float] = None,
                     **estimulo) -> tuple[list[ResultadoDinamico], np.ndarray, ToneBurst]:
    """Analiza un WAV. ``estimulo`` admite los campos de ToneBurst."""
    y, fs = cargar_audio(ruta, canal)
    est = ToneBurst(freq_hz=freq_hz, fs=fs, **estimulo)
    return analizar_senal(y, est, latencia_ms), y, est


# --------------------------------------------------------------------------
# Salidas
# --------------------------------------------------------------------------

METRICAS = [c.name for c in fields(ResultadoDinamico) if c.name not in ("rafaga", "avisos")]


def resumir(res: Sequence[ResultadoDinamico]) -> dict[str, dict[str, float]]:
    """Media, desvío estándar muestral y cantidad de ráfagas válidas."""
    out = {}
    for m in METRICAS:
        v = np.array([getattr(r, m) for r in res], float)
        v = v[np.isfinite(v)]
        out[m] = dict(media=float(v.mean()) if v.size else np.nan,
                      de=float(v.std(ddof=1)) if v.size > 1 else np.nan,
                      n=int(v.size))
    return out


def imprimir(res: Sequence[ResultadoDinamico], titulo: str = "") -> None:
    print(f"\n{titulo}\n{'':22}{'media':>10}{'DE':>10}{'n':>5}")
    for m, s in resumir(res).items():
        print(f"{m:22}{s['media']:10.3f}{s['de']:10.3f}{s['n']:5d}")
    for a in dict.fromkeys(a for r in res for a in r.avisos):
        print("  aviso:", a)


def guardar_csv(res: Sequence[ResultadoDinamico], destino: str | Path) -> None:
    with open(destino, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["rafaga", *METRICAS, "avisos"])
        for r in res:
            w.writerow([r.rafaga, *(f"{getattr(r, m):.4f}" for m in METRICAS),
                        " | ".join(r.avisos)])


def graficar(y: np.ndarray, est: ToneBurst, r: ResultadoDinamico, titulo: str = ""):
    """Figura de control: ganancia durante el ataque y la liberación."""
    import matplotlib.pyplot as plt

    _, z = analizar_rafaga(y, est, r.rafaga - 1, r.latencia_ms / 1e3)
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    paneles = (
        (ejes[0], z.g_directa, est.t_ataque_s, (-2, max(12, 3e3 / est.freq_hz)),
         r.g_pre_db - FRACCION * r.gr_db, r.ataque_63_ms, "Ataque"),
        (ejes[1], z.g_sincronica, est.t_liberacion_s, (-50, 1000),
         r.g_comp_db + FRACCION * r.gr_db, r.liberacion_63_ms, "Liberación"))
    for ax, g, t0, lim, umbral, valor, nombre in paneles:
        ms = (z.t - t0) * 1e3
        m = (ms >= lim[0]) & (ms <= lim[1])
        ax.plot(ms[m], g[m], color="black", lw=1.2)
        ax.axhline(r.g_pre_db, color="0.6", lw=0.8, ls=":")
        ax.axhline(r.g_comp_db, color="0.6", lw=0.8, ls=":")
        ax.axhline(umbral, color="tab:red", lw=0.8, ls="--", label="63,2 % de la GR")
        if np.isfinite(valor):
            ax.axvline(valor, color="tab:blue", lw=1,
                       label=f"{valor:.2f} ms".replace(".", ","))
        ax.set(title=f"{nombre} ({est.freq_hz:g} Hz)", xlim=lim,
               xlabel="Tiempo desde el escalón (ms)", ylabel="Ganancia (dB)")
        ax.grid(alpha=0.3)
        ax.legend()
    if titulo:
        fig.suptitle(titulo)
    return fig


def main(argv: Optional[Sequence[str]] = None) -> None:
    d = ToneBurst()
    p = argparse.ArgumentParser(
        description=f"Análisis dinámico de compresores, versión {VERSION}",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("archivo", type=Path)
    p.add_argument("--freq", type=float, required=True, help="frecuencia del tono (Hz)")
    p.add_argument("--canal", type=int, help="0 o 1, solo si el WAV es estéreo")
    p.add_argument("--latencia_ms", type=float, help="si se omite, se estima")
    p.add_argument("--repeticiones", type=int, default=d.repeticiones)
    p.add_argument("--silencio", type=float, default=d.silencio_s)
    p.add_argument("--cal_dbfs", type=float, default=d.nivel_ref_dbfs)
    p.add_argument("--csv", type=Path)
    p.add_argument("--figura", type=Path, help="guarda la figura de control")
    a = p.parse_args(argv)
    res, y, est = analizar_archivo(
        a.archivo, a.freq, a.canal, a.latencia_ms, repeticiones=a.repeticiones,
        silencio_s=a.silencio, nivel_ref_dbfs=a.cal_dbfs)
    imprimir(res, a.archivo.name)
    if a.csv:
        guardar_csv(res, a.csv)
    if a.figura:
        graficar(y, est, res[min(1, len(res) - 1)], a.archivo.stem).savefig(a.figura, dpi=200)


if __name__ == "__main__":
    main()
