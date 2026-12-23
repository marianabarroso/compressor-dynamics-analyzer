# -*- coding: utf-8 -*-
"""Pruebas automáticas. Ejecutar con ``pytest`` desde la carpeta raíz.

Las que usan las grabaciones de la tesis se omiten si no está la carpeta
``capturas/`` (se descarga con la versión v1.0-thesis; ver README).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "validacion")]

import tone_burst_generator as gen                              # noqa: E402
from compresor_sintetico import grabar, verdad                  # noqa: E402
from compressor_dynamics_analyzer import (analizar_senal, cargar_audio,  # noqa: E402
                                          estimar_latencia, primer_cruce)
from tone_burst_generator import ToneBurst                      # noqa: E402

CAPTURAS = RAIZ / "capturas"
con_capturas = pytest.mark.skipif(not CAPTURAS.is_dir(), reason="falta capturas/")
EST = ToneBurst(repeticiones=2)
CADENA = dict(latencia_s=0.25e-3, h2=0.003, h3=0.008, pasaaltos_hz=27, ruido_dbfs=-75)


def medir(est=EST, **kw):
    return analizar_senal(grabar(est, **kw), est)[1]


# ---------------------------------------------------------------- generador

def test_niveles_y_duraciones():
    y = gen.generar(EST)
    fs = EST.fs
    assert y.size == 28 * fs
    assert np.abs(y[:4 * fs]).max() == pytest.approx(10 ** (-12.3 / 20), rel=1e-6)
    assert np.abs(y[4 * fs:8 * fs]).max() == pytest.approx(10 ** (-0.3 / 20), rel=1e-6)
    assert np.all(y[12 * fs:14 * fs] == 0)


def test_rechaza_recorte_digital():
    with pytest.raises(ValueError):
        ToneBurst(nivel_ref_dbfs=-6)


def test_cli_genera_todas_las_frecuencias(tmp_path):
    gen.main(["--freq", "1000", "125", "--repeticiones", "1", "--outdir", str(tmp_path)])
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "toneburst_1000Hz.wav", "toneburst_125Hz.wav"]


@con_capturas
@pytest.mark.parametrize("f, nombre", [(1000, "estimulo_1000Hz.flac"),
                                       (125, "estimulo_125Hz.flac")])
def test_reproduce_los_estimulos_de_la_tesis(tmp_path, f, nombre):
    a, _ = sf.read(gen.guardar(ToneBurst(freq_hz=f), tmp_path / "x.wav"), dtype="int32")
    b, _ = sf.read(CAPTURAS / nombre, dtype="int32")
    assert a.size == b.size
    # Un escalón de cuantización de 24 bits (256 en int32).
    assert np.abs(a.astype("int64") - b).max() <= 256


# --------------------------------------------------------------- analizador

def test_bypass_no_inventa_tiempos():
    r = medir(gr=0.0)
    assert abs(r.gr_db) < 0.01 and np.isnan(r.ataque_63_ms) and np.isnan(r.liberacion_63_ms)


@pytest.mark.parametrize("tau_ms", [0.2, 0.5, 1, 2, 5, 10])
def test_ataque_1khz(tau_ms):
    r = medir(tau_a=tau_ms / 1e3, **CADENA)
    assert r.ataque_63_ms == pytest.approx(tau_ms, abs=0.15)


@pytest.mark.parametrize("f", [1000, 125])
@pytest.mark.parametrize("tau_ms", [50, 200, 800])
def test_liberacion(f, tau_ms):
    r = medir(ToneBurst(freq_hz=f, repeticiones=2), tau_l=tau_ms / 1e3, **CADENA)
    v = verdad(EST, 8.0, 1e-3, tau_ms / 1e3)
    assert r.liberacion_63_ms == pytest.approx(v["liberacion_63_ms"], abs=1.5)
    assert r.liberacion_2db_ms == pytest.approx(v["liberacion_2db_ms"], abs=1.5)
    assert r.gr_db == pytest.approx(8.0, abs=0.02)


def test_ataque_rapido_a_125hz_se_declara_no_medible():
    r = medir(ToneBurst(freq_hz=125, repeticiones=2), tau_a=6e-4, **CADENA)
    assert np.isnan(r.ataque_63_ms) and any("resolución" in a for a in r.avisos)


def test_onda_deformada_se_rechaza():
    r = medir(h3=-0.7)
    assert np.isnan(r.liberacion_63_ms) and any("THD" in a for a in r.avisos)


def test_no_depende_de_ganancia_ni_polaridad():
    # Sin ruido: la invariancia tiene que ser exacta, no solo aproximada.
    limpia = {**CADENA, "ruido_dbfs": None}
    a = medir(**limpia)
    b = medir(ganancia_db=-9, polaridad=-1, **limpia)
    for m in ("ataque_63_ms", "liberacion_63_ms", "gr_db"):
        assert getattr(a, m) == pytest.approx(getattr(b, m), abs=0.02)


@pytest.mark.parametrize("lat_ms", [-0.31, 0.0, 0.25, 7.4])
def test_latencia(lat_ms):
    y = grabar(EST, **{**CADENA, "latencia_s": lat_ms / 1e3})
    assert estimar_latencia(y, EST)[0] * 1e3 == pytest.approx(lat_ms, abs=0.02)


def test_otra_frecuencia_de_muestreo():
    r = medir(ToneBurst(fs=48_000, repeticiones=2), tau_a=1e-3, **CADENA)
    assert r.ataque_63_ms == pytest.approx(1.0, abs=0.15)


def test_silencio_da_error():
    with pytest.raises(RuntimeError):
        analizar_senal(np.zeros(28 * EST.fs), EST)


def test_grabacion_corta_da_error():
    with pytest.raises(ValueError):
        analizar_senal(grabar(EST)[:20 * EST.fs], EST)


def test_estereo_exige_canal(tmp_path):
    ruta = tmp_path / "st.wav"
    sf.write(ruta, np.zeros((100, 2)), 48_000)
    with pytest.raises(ValueError):
        cargar_audio(ruta)


def test_cruce_con_permanencia():
    g = np.array([0, 2, 0, 0, 2, 2, 2], float)
    assert primer_cruce(g, 0, 7, 1.0, True, 3) == pytest.approx(3.5)
    assert np.isnan(primer_cruce(g, 0, 4, 1.0, True, 2))


@con_capturas
def test_se_reproducen_las_tablas_de_la_tesis():
    from verificar_tablas_tesis import main
    assert main()
