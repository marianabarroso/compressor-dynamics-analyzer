"""
compressor_dynamics_analyzer.py
================================
Análisis de parámetros dinámicos de compresores analógicos a partir de
señales de tone burst. 

Este script implementa la evaluación de la constante de tiempo física RC (τ ≈ 63.2 %) 
fundamentada en la teoría de circuitos detectores de envolvente, aplicada empíricamente 
bajo la metodología de caracterización de Moore, Till & Wakefield (2016). 
Adicionalmente, incorpora los criterios normativos internacionales de estabilización 
de nivel según el estándar IEC 60268-8.

Parámetros medidos
------------------
* **Spike**       : Duración del pico transitorio inicial (latencia del detector u 
                    overshoot antes de que comience la atenuación efectiva).
* **Ataque IEC**  : (IEC 60268-8 §20.1) Tiempo transcurrido desde el incremento de 
                    la señal hasta que el nivel de salida se reduce a un valor 
                    exactamente +2 dB por encima del nivel comprimido estabilizado.
* **Ataque (τ)**  : Constante de tiempo RC. Intervalo requerido para que la 
                    reducción de ganancia alcance el 63.2 % de su valor de 
                    estado estacionario.
* **Release IEC** : (IEC 60268-8 §21.1) Tiempo transcurrido desde la caída de 
                    la señal hasta que el nivel de salida se recupera a un valor 
                    exactamente -2 dB por debajo del nivel original sin comprimir.
* **Release (τ)** : Constante de tiempo RC. Intervalo requerido para que la curva 
                    de recuperación (descarga) complete el 63.2 % de su trayecto 
                    de regreso hacia el nivel estacionario sin comprimir.

Uso desde línea de comandos
---------------------------
::

    python compressor_dynamics_analyzer.py \
        --device "UREI 1176LN" \
        --file_1k  "urei_1k.wav"
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import librosa
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from scipy.signal import hilbert

# ---------------------------------------------------------------------------
# Constantes de análisis
# ---------------------------------------------------------------------------

BURST_WINDOW_S: float = 12.5
STABLE_UNCOMP_START_S: float = 2.0
STABLE_UNCOMP_END_S:   float = 3.0
STABLE_COMP_START_S: float = 6.0
STABLE_COMP_END_S:   float = 7.0
DIP_SEARCH_WINDOW_S: float = 0.05
ATK_ONSET_FACTOR: float = 1.5
REL_ONSET_FACTOR: float = 0.5
IEC_TOLERANCE_DB: float = 2.0
TAU_PERCENT: float = 0.632


# ---------------------------------------------------------------------------
# Estructura de resultados
# ---------------------------------------------------------------------------

@dataclass
class DynamicResults:
    spike_ms:       float = 0.0
    attack_iec_ms:  float = 0.0
    attack_tau_ms:  float = 0.0
    release_iec_s:  float = 0.0
    release_moore_s: float = 0.0

    t_start_atk:    float = 0.0
    t_peak:         float = 0.0
    t_end_atk_iec:  float = 0.0
    t_end_atk_tau:  float = 0.0
    t_start_rel:    float = 0.0
    t_end_rel_iec:  float = 0.0
    t_end_rel_moore: float = 0.0

    level_uncomp: float = 0.0
    level_comp:   float = 0.0

    def print_summary(self, device: str = "", frequency: str = "") -> None:
        header = f"  {device}  |  {frequency}  " if (device or frequency) else ""
        print("\n" + "=" * 52)
        if header.strip():
            print(f"  DISPOSITIVO : {device}")
            print(f"  FRECUENCIA  : {frequency}")
        print("=" * 52)
        print(f"  Spike (pico)         : {self.spike_ms:>8.2f} ms")
        print("-" * 52)
        print(f"  Ataque (IEC 60268-8)   : {self.attack_iec_ms:>8.2f} ms")
        print(f"  Ataque (τ)         : {self.attack_tau_ms:>8.2f} ms")
        print("-" * 52)
        print(f"  Release (IEC 60268-8)  : {self.release_iec_s:>8.3f} s")
        print(f"  Release (τ)            : {self.release_moore_s:>8.3f} s")
        print("=" * 52 + "\n")


# ---------------------------------------------------------------------------
# Carga de audio y envolvente
# ---------------------------------------------------------------------------

def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")
    signal, sr = librosa.load(str(path), sr=None, mono=True)
    return signal, int(sr)

def compute_envelope(signal: np.ndarray) -> np.ndarray:
    return np.abs(hilbert(signal))


# ---------------------------------------------------------------------------
# Módulo de análisis dinámico
# ---------------------------------------------------------------------------

def analyze_dynamics(
    signal: np.ndarray,
    sample_rate: int,
    burst_window_s: float = BURST_WINDOW_S,
) -> tuple[DynamicResults, np.ndarray, np.ndarray, np.ndarray]:
    
    n_burst = int(burst_window_s * sample_rate)
    y_burst = signal[:n_burst]
    time_axis = np.linspace(0.0, burst_window_s, num=n_burst, endpoint=False)
    env_burst = compute_envelope(y_burst)

    # 1. Niveles de referencia
    def _mean_level(start_s: float, end_s: float) -> float:
        i0 = int(start_s * sample_rate)
        i1 = int(end_s   * sample_rate)
        return float(np.mean(env_burst[i0:i1]))

    L_uncomp = _mean_level(STABLE_UNCOMP_START_S, STABLE_UNCOMP_END_S)
    L_comp   = _mean_level(STABLE_COMP_START_S,   STABLE_COMP_END_S)

    # 2. Detección de flancos
    onset_mask = np.where(env_burst > ATK_ONSET_FACTOR * L_uncomp)[0]
    if len(onset_mask) == 0:
        raise RuntimeError("No se detectó ningún flanco de ataque.")
    idx_start_atk = int(onset_mask[0])
    t_start_atk   = float(time_axis[idx_start_atk])

    rel_mask = np.where(env_burst[idx_start_atk:] < REL_ONSET_FACTOR * L_comp)[0]
    if len(rel_mask) == 0:
        raise RuntimeError("No se detectó el flanco de release.")
    idx_start_rel = int(idx_start_atk + rel_mask[0])
    t_start_rel   = float(time_axis[idx_start_rel])

    # 3. Pico del spike
    idx_peak = int(np.argmax(env_burst[idx_start_atk:idx_start_rel]) + idx_start_atk)
    t_peak   = float(time_axis[idx_peak])
    spike_ms = (t_peak - t_start_atk) * 1_000.0
    L_peak   = float(env_burst[idx_peak]) # <-- Nivel lineal máximo del overshoot

    # 4. Dip mínimo al inicio del release
    n_dip_window = int(DIP_SEARCH_WINDOW_S * sample_rate)
    idx_dip = int(np.argmin(env_burst[idx_start_rel : idx_start_rel + n_dip_window]) + idx_start_rel)
    L_dip = float(env_burst[idx_dip])

    # 5. Umbrales de detección
    thresh_atk_iec = L_comp  * (10.0 ** ( IEC_TOLERANCE_DB / 20.0))
    thresh_rel_iec   = L_uncomp * (10.0 ** (-IEC_TOLERANCE_DB / 20.0))
    
    # CORRECCIÓN DE MOORE (63% de suma directa en recuperación)
    thresh_rel_moore = L_dip + TAU_PERCENT * (L_uncomp - L_dip)

    # ------------------------------------------------------------------
    # CÁLCULO DEL ATAQUE (Constante de tiempo τ - 63.2%)
    # ------------------------------------------------------------------
    # La reducción de ganancia total ocurre desde el transitorio máximo 
    # sin comprimir (L_peak) cayendo hacia el nivel de estado estacionario (L_comp).
    steady_state_gr = L_peak - L_comp
    target_gr = TAU_PERCENT * steady_state_gr
    thresh_atk_tau = L_peak - target_gr

    # ------------------------------------------------------------------

    def _find_crossing_after(env: np.ndarray, idx_from: int, idx_to: int, threshold: float, direction: str = "below") -> Optional[int]:
        segment = env[idx_from:idx_to]
        if direction == "below":
            mask = np.where(segment <= threshold)[0]
        else:
            mask = np.where(segment >= threshold)[0]
        return int(idx_from + mask[0]) if len(mask) > 0 else None

    # Fin del ataque (IEC)
    idx_end_atk_iec = _find_crossing_after(env_burst, idx_peak, idx_start_rel, thresh_atk_iec, "below")
    if idx_end_atk_iec is not None:
        t_end_atk_iec  = float(time_axis[idx_end_atk_iec])
        attack_iec_ms  = (t_end_atk_iec - t_start_atk) * 1_000.0
    else:
        t_end_atk_iec, attack_iec_ms = t_start_atk, 0.0

    # Fin del ataque (τ 63.2 %)
    idx_end_atk_tau = _find_crossing_after(env_burst, idx_peak, idx_start_rel, thresh_atk_tau, "below")
    if idx_end_atk_tau is not None:
        t_end_atk_tau  = float(time_axis[idx_end_atk_tau])
        attack_tau_ms  = (t_end_atk_tau - t_start_atk) * 1_000.0
    else:
        t_end_atk_tau, attack_tau_ms = t_start_atk, 0.0

    # Fin del release (IEC y Moore)
    idx_end_rel_iec = _find_crossing_after(env_burst, idx_dip, len(env_burst), thresh_rel_iec, "above")
    if idx_end_rel_iec is not None:
        t_end_rel_iec  = float(time_axis[idx_end_rel_iec])
        release_iec_s  = t_end_rel_iec - t_start_rel
    else:
        t_end_rel_iec, release_iec_s = t_start_rel, 0.0

    idx_end_rel_moore = _find_crossing_after(env_burst, idx_dip, len(env_burst), thresh_rel_moore, "above")
    if idx_end_rel_moore is not None:
        t_end_rel_moore  = float(time_axis[idx_end_rel_moore])
        release_moore_s  = t_end_rel_moore - t_start_rel
    else:
        t_end_rel_moore, release_moore_s = t_start_rel, 0.0

    results = DynamicResults(
        spike_ms       = spike_ms,
        attack_iec_ms  = attack_iec_ms,
        attack_tau_ms  = attack_tau_ms,
        release_iec_s  = release_iec_s,
        release_moore_s= release_moore_s,
        t_start_atk    = t_start_atk,
        t_peak         = t_peak,
        t_end_atk_iec  = t_end_atk_iec,
        t_end_atk_tau  = t_end_atk_tau,
        t_start_rel    = t_start_rel,
        t_end_rel_iec  = t_end_rel_iec,
        t_end_rel_moore= t_end_rel_moore,
        level_uncomp   = L_uncomp,
        level_comp     = L_comp,
    )
    return results, time_axis, y_burst, env_burst


# ---------------------------------------------------------------------------
# Módulo de visualización
# ---------------------------------------------------------------------------

def _apply_common_style(ax: plt.Axes) -> None:
    ax.grid(True, alpha=0.35, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)

def plot_dynamic_analysis(
    results: DynamicResults,
    time_axis: np.ndarray,
    y_burst: np.ndarray,
    env_burst: np.ndarray,
    device: str = "",
    title_suffix: str = "",
    ax: Optional[plt.Axes] = None,
    x_lim: Optional[tuple[float, float]] = None,
    y_lim: Optional[tuple[float, float]] = (-0.65, 0.65),
    show_attack: bool = True,
    show_release: bool = True,
    x_ticks_step: Optional[float] = None
) -> plt.Axes:
    
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 5))

    # --- Señal y envolvente ---
    ax.plot(time_axis, y_burst, color="black", linewidth=0.4, alpha=0.7, rasterized=True, label="Señal")
    ax.plot(time_axis, env_burst, color="darkorange", linewidth=1.3, alpha=0.9, label="Envolvente (Hilbert)")

    # --- Marcadores de ataque ---
    if show_attack:
        ax.axvline(results.t_start_atk, color="red", linestyle="--", linewidth=1.6, label="Inicio transitorio")
        ax.axvline(results.t_peak, color="purple", linestyle=":", linewidth=2.0, label=f"Spike (pico):  {results.spike_ms:.2f} ms")
        ax.axvline(results.t_end_atk_tau, color="deeppink", linestyle="-.", linewidth=1.8, label=f"Ataque (τ) %:  {results.attack_tau_ms:.2f} ms")
        ax.axvline(results.t_end_atk_iec, color="red", linestyle="-", linewidth=1.5, alpha=0.65, label=f"Ataque (IEC):  {results.attack_iec_ms:.2f} ms")

    # --- Marcadores de release ---
    if show_release:
        ax.axvline(results.t_start_rel, color="steelblue", linestyle="--", linewidth=1.6, label="Inicio release")
        ax.axvline(results.t_end_rel_moore, color="seagreen", linestyle="-.", linewidth=1.8, label=f"Release (63 %):  {results.release_moore_s:.3f} s")
        ax.axvline(results.t_end_rel_iec, color="steelblue", linestyle="-", linewidth=1.5, alpha=0.65, label=f"Release (IEC):  {results.release_iec_s:.3f} s")

    # --- Estilo y etiquetas ---
    title_base = f"Análisis Dinámico — {device}" if device else "Análisis Dinámico"
    ax.set_title(title_base + title_suffix, fontsize=13, fontweight="bold")
    ax.set_xlabel("Tiempo (s)", fontsize=11)
    ax.set_ylabel("Amplitud (lineal)", fontsize=11)

    # Configuración de límites Y
    if y_lim is not None:
        ax.set_ylim(y_lim[0], y_lim[1])
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
    
    # Configuración dinámica de límites y Ticks X según el zoom
    if x_lim is not None:
        ax.set_xlim(x_lim[0], x_lim[1])
        if x_ticks_step is not None:
            ax.xaxis.set_major_locator(ticker.MultipleLocator(x_ticks_step))
        else:
            ax.xaxis.set_major_locator(ticker.MaxNLocator(10)) # divisiones automáticas limpias
    else:
        ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
        ax.set_xlim(0.0, float(time_axis[-1]))

    ax.legend(framealpha=0.92, fontsize=8.5, ncol=2, loc="upper right", edgecolor="lightgray")
    _apply_common_style(ax)
    return ax


# ---------------------------------------------------------------------------
# Función principal de análisis
# ---------------------------------------------------------------------------

def analyze_compressor(
    file_1k:   str | Path,
    device:    str = "",
) -> DynamicResults:
    
    # --- Carga de audio ---
    signal_1k, sr_1k = load_audio(file_1k)

    # --- Análisis dinámico ---
    results_1k, t_1k, y_b_1k, env_1k = analyze_dynamics(signal_1k, sr_1k)

    # --- Resumen en consola ---
    results_1k.print_summary(device=device, frequency="1 kHz")

    # --- Gráficos de análisis dinámico (GRÁFICOS INDIVIDUALES) ---
    
    # 1. Vista General (Incluye marcadores de Ataque y Release)
    fig_gen, ax_gen = plt.subplots(figsize=(13, 5))
    plot_dynamic_analysis(
        results_1k, t_1k, y_b_1k, env_1k, device=device, 
        title_suffix=" (Vista General)", ax=ax_gen,
        show_attack=True, show_release=True
    )
    fig_gen.tight_layout()

    # 2. Zoom al Ataque (Solo marcadores de Ataque)
    fig_atk, ax_atk = plt.subplots(figsize=(13, 5))
    t_atk_start = max(0.0, results_1k.t_start_atk - 0.01)
    t_atk_end = results_1k.t_start_atk + 0.05
    plot_dynamic_analysis(
        results_1k, t_1k, y_b_1k, env_1k, device=device, 
        title_suffix=" (ZOOM Ataque y Overshoot)", ax=ax_atk, 
        x_lim=(t_atk_start, t_atk_end), y_lim=(-0.65, 0.65),
        show_attack=True, show_release=False
    )
    fig_atk.tight_layout()

    # 3. Zoom al Release (Solo marcadores de Release y mayor detalle en el Eje X)
    fig_rel, ax_rel = plt.subplots(figsize=(13, 5))
    plot_dynamic_analysis(
        results_1k, t_1k, y_b_1k, env_1k, device=device, 
        title_suffix=" (ZOOM Release)", ax=ax_rel, 
        x_lim=(7.5, 8.5), y_lim=(-0.65, 0.65),
        show_attack=False, show_release=True,
        x_ticks_step=0.05  # Esto fuerza a que existan ticks de tiempo cada 0.05s
    )
    fig_rel.tight_layout()

    # Mostrar todas las figuras generadas simultáneamente
    plt.show()
    
    return results_1k


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compressor_dynamics_analyzer",
        description=(
            "Extrae parámetros dinámicos de tone bursts (1 kHz) "
            "procesados por compresores analógicos."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--file_1k", required=True, metavar="PATH",
        help="Ruta al archivo WAV del tone burst de 1 kHz.",
    )
    parser.add_argument(
        "--device", default="", metavar="NOMBRE",
        help="Nombre del dispositivo (p. ej., 'UREI 1176LN').",
    )
    return parser

def main(argv: list[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    analyze_compressor(
        file_1k   = args.file_1k,
        device    = args.device,
    )

if __name__ == "__main__":
    # -----------------------------------------------------------------------
    # Uso directo (sin CLI): descomenta el bloque del dispositivo que quieras
    # analizar y ejecuta el script.
    # -----------------------------------------------------------------------

    # -- UREI 1176LN original --
    analyze_compressor(
        file_1k  = "UREI 1176_TONE BURST 1K.wav",
        device   = "UREI 1176LN",
    )

    sys.exit(0)