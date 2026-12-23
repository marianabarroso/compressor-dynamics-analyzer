# Análisis dinámico de compresores con ráfagas de tono

Código en Python para caracterizar compresores de audio con ráfagas sinusoidales (*tone bursts*). Genera el estímulo, mide la reducción de ganancia, los tiempos de ataque y liberación y la distorsión armónica total más ruido (THD+N), y grafica las grabaciones. Contiene los datos y resultados que respaldan las Tablas 13, 14 y 16 de la tesis.

![Ganancia del UA 1176 durante el ataque y la liberación a 1 kHz](resultados/UA1176_1000Hz.png)

## Archivos

| Archivo | Función |
|---|---|
| `tone_burst_generator.py` | Genera el estímulo (1 kHz y 125 Hz) |
| `compressor_dynamics_analyzer.py` | Mide una grabación (biblioteca y línea de comandos) |
| `medir_thdn.py` | THD y THD+N en el régimen de compresión de la ráfaga |
| `ejecutar_analisis.py` | Procesa las ocho grabaciones y escribe `resultados/` |
| `tone_burst_visualizer.py` | Formas de onda comparadas |
| `validacion/validar_analizador.py` | Compara el analizador con compresores sintéticos de respuesta conocida |
| `validacion/verificar_tablas_tesis.py` | Recalcula las Tablas 13, 14 y 16 y las compara con lo publicado |
| `validacion/semiciclos_mbc4000.py` | Asimetría de la onda comprimida del MBC4000 (comentario de la Tabla 16) |
| `tests/` | Pruebas automáticas |
| `resultados/` | Mediciones por ráfaga, resúmenes y figuras de control |

## Instalación

```bash
python -m pip install -r requirements.txt
python -m pytest
```

Sin las grabaciones, se omiten las tres pruebas que las necesitan.

## Grabaciones

Las ocho grabaciones y los dos estímulos están adjuntos a la versión [`v1.0-thesis`](https://github.com/marianabarroso/compressor-dynamics-analyzer/releases/tag/v1.0-thesis). Son diez archivos FLAC (sin pérdida) de 96 kHz y 24 bits, con las mismas muestras que los WAV originales. Para usarlos, hay que crear una carpeta `capturas/` en la raíz del repositorio y descargarlos ahí, sin cambiarles el nombre.

```bash
python ejecutar_analisis.py                    # regenera resultados/
python validacion/verificar_tablas_tesis.py    # compara con la tesis
```

En Spyder alcanza con abrir cada archivo y presionar F5.

Para analizar otra grabación del mismo estímulo:

```bash
python tone_burst_generator.py --freq 1000 125
python compressor_dynamics_analyzer.py "grabacion.wav" --freq 1000 --figura control.png
```

## Estímulo

Diez ráfagas por archivo, cada una con 4 s a 0 dBu, 4 s a +12 dBu, 4 s a 0 dBu y 2 s de silencio, según A. Moore et al. (2016). Los picos son de −12,3 y −0,3 dBFS (0 dBFS = +12 dBu; margen de 0,3 dB).

| Equipo | Relación | Ataque | Liberación |
|---|---|---|---|
| B176LN, Hairball, UA 1176 | 4:1 | 3 (perilla) | 7 (perilla) |
| MBC4000 (selector en CLN) | 4:1 | 0,1 ms | 100 ms |

El objetivo de −8 dB de reducción de ganancia se ajustó en el pico inicial del segmento de +12 dBu, con el medidor de cada equipo. En régimen, la reducción medida fue de 5,5 a 9,4 dB.

## Definiciones

Se mide la ganancia G(t) = salida / estímulo, en dB. Los tiempos se cuentan desde el escalón del estímulo, descontada la latencia de la grabación.

- **Reducción de ganancia (GR)**: ganancia antes del escalón menos ganancia en régimen comprimido.
- **Ataque o liberación al 63,2 %**: hasta completar el 63,2 % de la GR.
- **Ataque a 2 dB**: hasta quedar a 2 dB de la ganancia de régimen.
- **Liberación a 2 dB**: hasta quedar a 2 dB de la ganancia sin compresión.

Se toma el primer cruce del umbral que se sostiene al menos medio ciclo (ataque) o un ciclo (liberación), para descartar el rizado de la ganancia.

El 63,2 % se calcula sobre la ganancia en dB. Sobre amplitud lineal los tiempos son otros, por lo que no deben compararse valores obtenidos con escalas distintas.

Los tiempos a 2 dB siguen las definiciones de las cláusulas 20.1 y 21.1 de la IEC 60268-8:1973. **El ensayo no es el de la norma**: aquí el escalón es de 12 dB, a 1 kHz y 125 Hz; la norma pide 6 dB sobre el nivel de referencia y una frecuencia alta, de preferencia 10 kHz.

## Validación

Error máximo frente a compresores sintéticos con latencia, armónicos, ruido y acople capacitivo (`validacion/validacion_sintetica.csv`):

| Medida | 1 kHz | 125 Hz |
|---|---|---|
| GR | < 0,01 dB | < 0,01 dB |
| Ataque al 63,2 % | 0,12 ms | no medible por debajo de 16 ms |
| Ataque a 2 dB | 0,23 ms | no medible por debajo de 16 ms |
| Liberación al 63,2 % | 0,30 ms | 1,00 ms |
| Liberación a 2 dB | 1,30 ms | 1,00 ms |

Lo que no se puede medir se informa como `nan`, con el motivo. No debe reemplazarse por 0.

## THD+N

| | Ráfagas (Tabla 16) | REW (Tablas 11 y 15) |
|---|---|---|
| Señal | Segmento de +12 dBu, 1 kHz | Tono continuo, 997 Hz o 1 kHz |
| FFT y ventana | 262.144 puntos, Blackman-Harris de 7 términos | Igual |
| Banda | 20 Hz a 22 kHz | 0 a 45,6 kHz |
| Cálculo | `medir_thdn.py` | Lectura de pantalla |

Los valores de las Tablas 11 y 15 se leyeron en Room EQ Wizard (REW) y no se calculan con este código. Las pantallas no se incluyen en el repositorio.

Las dos series difieren en banda, nivel y ajuste de los equipos, por lo que no son intercambiables.

## Limitaciones

- El MBC4000 a 125 Hz presentó una THD de 25 % en compresión. La onda está deformada dentro de cada ciclo y no hay una envolvente de la que medir tiempos. La grabación se incluye, pero la tesis no informa esos valores.
- La diferencia de ataque entre el Hairball y el UA 1176 a 1 kHz (0,05 ms) es menor que el error del método.
- El desvío estándar es entre las diez ráfagas de una misma grabación. Describe la repetibilidad dentro de la toma, no la variación entre unidades ni entre sesiones.

## Versiones probadas

| Python | NumPy | SciPy | soundfile | Matplotlib | Pruebas |
|---|---|---|---|---|---|
| 3.13.18 | 2.5.3 | 1.18.1 | 0.14.0 | 3.11.2 | 34 superadas, con las grabaciones |
| 3.8.20 | 1.22.4 | 1.7.3 | 0.13.1 | 3.5.3 | 31 superadas y 3 omitidas, sin las grabaciones |

En ambos entornos, `verificar_tablas_tesis.py` reproduce todos los valores de las Tablas 13, 14 y 16.

## Referencias

- Giannoulis, D., Massberg, M., & Reiss, J. D. (2012). Digital dynamic range compressor design: A tutorial and analysis. *Journal of the Audio Engineering Society, 60*(6), 399-408.
- International Electrotechnical Commission. (1973). *Sound system equipment - Part 8: Automatic gain control devices* (IEC 60268-8:1973).
- Moore, A., Till, R., & Wakefield, J. P. (2016). *An investigation into the sonic signature of three classic dynamic range compressors* (Convention Paper 9572). 140th AES Convention, París.

## Cómo citar

Barroso, M. M. (2026). *compressor-dynamics-analyzer* (Versión v1.0-thesis) [Software]. GitHub. https://github.com/marianabarroso/compressor-dynamics-analyzer

## Licencia

Código bajo licencia MIT (ver `LICENSE`).
