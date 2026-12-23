# Resultados

Generados con `ejecutar_analisis.py` a partir de las grabaciones adjuntas a la versión `v1.0-thesis`.

| Archivo | Contenido | Tabla de la tesis |
|---|---|---|
| `resumen.csv` | Media y desvío estándar de diez ráfagas, por equipo y frecuencia | 13 (1 kHz) y 14 (125 Hz) |
| `thdn_1kHz.csv` | THD+N, armónicos y nivel de salida en el segmento de +12 dBu | 16 |
| `<equipo>_<frecuencia>Hz.csv` | Una fila por ráfaga | Respaldo de 13 y 14 |
| `<equipo>_<frecuencia>Hz.png` | Figura de control de la segunda ráfaga | No se incluye |

Tiempos en ms, ganancias en dB y distorsión en %. `nan` indica que la medida no es posible; el motivo está en la columna `avisos`. Los archivos `MBC4000_125Hz` se conservan como respaldo de la exclusión (THD de 25 %).

`thd_comp_pct` (armónicos 2 a 10) es un control de validez de la envolvente. El valor informado en la tesis es la THD+N de `thdn_1kHz.csv`.
