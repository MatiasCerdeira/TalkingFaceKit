# Benchmark v2: resultados para el informe

> **Reemplazado por el [benchmark final](benchmark_final.md)**, que adopta como default la variante
> de SyncNet centrada en +80 ms analizada abajo y agrega una métrica secundaria con collar. Este
> documento queda como registro de la corrida con tolerancia simétrica.

Corrida del 26 de noviembre de 2026, **recalculada el mismo día** después de corregir la ventana de
`Mastering Street Interviews.mp4` (ver [corrección de datos](#corrección-de-datos-mastering-street-interviews)).
Los artefactos de la corrida (JSON de evaluación, comparador HTML, gráficos y logs) no se versionan:
quedan en el equipo donde se corrió. Este documento reemplaza al informe previo a la corrección.

Las métricas son **por tiempo** sobre la línea temporal original:
- precisión = segundos conservados que el humano también usaría / segundos conservados;
- recall = segundos útiles recuperados / segundos útiles;
- F1 = 2·TP / (2·TP + FP + FN).

Los agregados son micro (sumas de segundos), no promedios de porcentajes por video. N/D = cociente
no definido (por ejemplo, ninguna selección humana ni de la librería).

## Resumen

| Grupo | Casos | Ventana (s) | Útil humano (s) | Conservado librería (s) | Precisión | Recall | F1 | Mal conservados (s) | Útiles perdidos (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ajuste | 14 | 825.0 | 292.0 | 256.1 | 93.6 % | 82.1 % | 87.5 % | 16.37 | 52.30 |
| Reservados | 6 | 288.1 | 79.9 | 40.9 | 41.2 % | 21.1 % | 27.9 % | 24.04 | 63.06 |
| Total | 20 | 1113.1 | 371.9 | 296.9 | 86.4 % | 69.0 % | 76.7 % | 40.41 | 115.36 |

Antes de la corrección, Reservados daba R 15.1 % / F1 22.1 % y el total R 63.5 % / F1 73.2 %. La
diferencia son 31.9 s "útiles perdidos" de `Mastering` que no existen en el archivo. Precisión y
segundos mal conservados no cambian, porque ninguna predicción caía fuera del video.

- En los casos de ajuste la selección se comporta como en las corridas anteriores: alta precisión,
  recall algo menor.
- **En los casos reservados el rendimiento cae fuertemente.** Es la estimación honesta sobre material
  que no se usó para decidir reglas, aunque son sólo 6 videos y 79.9 s útiles.
- **SyncNet es la principal causa de segundos útiles perdidos.** 69.8 s de 115.4 s (60 %) se pierden
  por rechazos `audio_video_offset`. La mayoría de las ventanas que pasan miden +40/+80 ms; los
  rechazos caen en +120/+160 ms, justo afuera de la tolerancia de ±80 ms. Restar un desfase constante
  de +80 ms, estimado sólo con las ventanas de ajuste, llevaría el F1 de reservados de 27.9 % a
  62.8 % (ver [análisis por etapas](#análisis-por-etapas)). Es un análisis posterior con límites
  importantes y no cambia los defaults.
- Por F1, **la etapa estructural sola supera al pipeline completo en ambos grupos** (ajuste 90.2 %
  frente a 87.5 %, reservados 58.9 % frente a 27.9 %). SyncNet reduce a menos de la mitad los
  segundos mal conservados, pero pierde más segundos útiles de los que ahorra.
- El filtro visual casi no cambia las métricas (antes del filtro, total P 86.5 %, R 70.0 %,
  F1 77.4 %).
- `joerogan` 46–60 s queda marcado como **caso ambiguo** (oclusión por micrófono): explica 13.2 de
  los 24.0 s mal conservados en reservados. Su anotación no se modificó.

## Datos

20 casos, 1113.1 s de ventanas anotadas sobre media existente, 18 videos fuente distintos.
- **Manifiesto:** regenerado con `prepare-benchmark` y verificado con `--check` (commit `2915670`).
  SHA-256: `70ba8adf61e92cddfbbc0ab6030cdde6d2b202fb6a8e895c2c368a8438e484c6`.
- **Corrida original:** usó el manifiesto anterior, `d8de44c5…af3b0` (commit `9f32f2c`).
- **Validación nueva** (commit `24a1b2d`): `prepare-benchmark` y `--check` fallan si una ventana termina
  después del final del video local.

La separación entre grupos está registrada en [`benchmark/README.md`](../../benchmark/README.md):

- **Ajuste (14):** `A_Flute_on_the_Space_Station.webm`, `Entrevista_01.webm`,
  `FactsMatter2016.webm`, `How-to-start.mp4`, `Piers_Sellers_JSC_2016_interview.mp4`, `anne1.mp4`,
  `anne2.mp4`, `murphy1.mp4`, `murphy2.mp4`, `murphy3.mp4`, `JetJ.mp4`, `trump_inicio.mp4`,
  `trump_mitad.mp4`, `tfk_iphone_1,5min.mp4`.
  - Ya se usaron para decidir reglas o umbrales (filtro visual, SyncNet, `AdaptiveDetector`), o
    aparecen evaluados en reportes anteriores.
- **Reservados (6):** `How to Record Professional Quality Street Interviews.mp4`,
  `Mastering Street Interviews.mp4`, `NYC Street Interviews.mp4`, `joerogan.mp4`, `niño.mp4`,
  `niño22.mp4`.
  - No se usaron para ajustar reglas ni se habían evaluado contra etiquetas.
  - `niño.mp4` sólo se usó en una prueba de FLAME (55–63 s), nunca en la selección.

### Correcciones de anotaciones

Las anotaciones de `niño.mp4` y `niño22.mp4` se incorporaron desde las copias locales de los
anotadores.

Tres tramos se corrigieron **por cortes de plano verificados mirando los frames del video, antes de
ver cualquier predicción de esta corrida**:
- los cortes se ubicaron por diferencia entre frames consecutivos;
- se confirmó visualmente quién aparece a cada lado de cada corte;
- las correcciones se aprobaron antes de commitear (`9f32f2c`).

| Video | Tramo original | Tramo corregido | Motivo |
| --- | --- | --- | --- |
| `niño.mp4` | [45, 51] | [45, 50.6] | Corte a 50.61 s del niño a un primer plano del adulto (y plano general a 51.95 s). |
| `niño.mp4` | [19, 23] | [19.4, 23] | 19.0–19.38 s sigue siendo el plano general con dos personas, antes del corte al adulto elegido. |
| `niño22.mp4` | [36, 40] | [36.4, 40] | 36.0–36.38 s sigue mostrando al niño, antes del corte al adulto elegido. |

Otros dos cortes caen a menos de 50 ms del inicio de un tramo (`niño22` 10.05 s y 29.01 s). Están
por debajo de la precisión que pide la guía de anotación y no se modificaron. El resto de las
anotaciones no cambió.

### Corrección de datos: Mastering Street Interviews

Es una corrección **de datos, no de etiquetas**. El archivo de Drive `Mastering Street Interviews.mp4`
dura 39.1 s: 1173 frames a 30 fps; el contenedor y el video terminan a 39.100 s y el audio a 39.067 s.
Está truncado respecto de la versión que se anotó con la ventana 16–140 s. Los tramos humanos
posteriores a 39.1 s se contaban como "útiles perdidos" aunque ahí no hay video.

Sólo se recortó la ventana, desde 16 s hasta el final real del archivo. El criterio humano dentro de
16–39.1 s no cambió:

| | Ventana | Selección |
| --- | --- | --- |
| Anotado | 16–140 | [18, 33], [39, 53], [88, 97], [125, 134] |
| Ahora (`2915670`) | 16–39.1 | [18, 33], [39, 39.1] |

- `[39, 53]` queda cortado en el final del archivo.
- `[88, 97]` y `[125, 134]` salen sólo porque el formato exige que la selección quede dentro de la
  ventana.
- Los tramos originales quedaron registrados en `benchmark/README.md` ("Correcciones de datos") para
  restaurarlos si aparece el archivo completo.
- `prepare-benchmark` no había detectado el problema; ahora falla en ese caso (`24a1b2d`).

**Métricas recalculadas desde las predicciones guardadas, sin volver a correr modelos.**
- Todas las predicciones de `Mastering` terminan antes de 37.12 s, así que la predicción dentro de
  16–39.1 s no cambia. Los otros 19 casos reproducen exactamente sus métricas guardadas.
- La evaluación recalculada (local, fuera de Git) es la corrida original con el caso nuevo del
  manifiesto, el hash nuevo y las métricas rescoreadas.
- Para que el comparador acepte la ventana recortada, los diagnósticos de `Mastering` posteriores a
  39.1 s se recortaron sólo en esa copia. Son 1 s por segmento preliminar rechazado hasta 140 s, y un
  candidato rechazado de 39.0–39.58 s.

## Configuración

Corrida principal, sin variar parámetros. `<videos>`, `<syncnet_v2.model>` y `<salida>` son rutas
locales de la máquina de prueba, fuera de Git:

```bash
DEEPTALK_ASD_OFFLINE=1 uv run --no-sync python -m talkingfacekit evaluate-benchmark \
  benchmark/manifest.json --videos-dir <videos> \
  --syncnet-model <syncnet_v2.model> --visual-filter \
  --output <salida>/evaluation.json
```

| Etapa | Valores (defaults de la librería, registrados en `evaluation.json`) |
| --- | --- |
| ASD | DeepTalk-ASD 0.3.1 (InspireFace, Silero VAD, LR-ASD ONNX), CPU, modo offline |
| Política estructural | duración mínima 2.0 s, cobertura de rostro ≥ 0.90, hueco de rostro ≤ 0.20 s, puente ≤ 1.25 s |
| SyncNet-v2 | tolerancia ±0.08 s, confianza mínima 3.0, ventanas de 5 s (mínimo 2 s), búsqueda ±1 s; checkpoint SHA-256 `961e8696…2c605442` |
| Filtro visual | \|yaw\| ≤ 70°, \|pitch\| ≤ 40°, \|roll\| ≤ 45°, rostro ≥ 64 px y ≥ 0.04 del ancho, recorte ≤ 0.05, hueco ≤ 0.20 s, duración ≥ 2 s, observado ≥ 0.90, dentro de límites ≥ 0.90 |

**Corrida auxiliar sin SyncNet**, sólo para el análisis por etapas:
- mismo comando sin `--syncnet-model`, sobre los 9 casos donde SyncNet no aprobó algún candidato
  estructural;
- con un manifiesto derivado que contiene sólo esos 9 casos;
- código en `24a1b2d`, sin cambios en el análisis.

**Código.** La corrida principal empezó sobre `84535a4` con las anotaciones nuevas y el manifiesto
todavía sin commitear, y terminó después de commitearlos en `c958c59`.
- El JSON registra `c958c59` (sin cambios locales) porque la revisión se lee al guardar.
- Entre ambos commits sólo cambiaron archivos de `benchmark/`: el código de la librería es idéntico.
- Los commits posteriores (`2915670`, `24a1b2d`) cambian datos y la validación del manifiesto, no el
  análisis.

**Hardware y versiones.**
- Intel Core i5-12450H (12 CPUs lógicas), 15 GB RAM, sin GPU, Linux 7.0.0 x86_64.
- Python 3.11.16, onnxruntime 1.30.0, torch 2.14.1 (CPU), PyAV 18.0.0, scenedetect 0.7.2,
  NumPy 1.26.4.
- El detalle (commit, hashes, salida de `time`) quedó en el registro local de la corrida.

**Tiempos.**
- 65 min de pared (incluye verificación de hashes y escritura).
- Suma de tiempos de análisis por caso: 3898 s sobre 1113.1 s de media existente, es decir
  **210.1 s por minuto de video (RTF 3.50)**.
  - El informe anterior daba 192.7 s/min porque dividía por los 1214 s de ventana, que incluían los
    100.9 s inexistentes de `Mastering`.
- Por etapa: DeepTalk 3222 s, SyncNet 676 s, filtro visual < 1 s; inicialización de SyncNet 2.6 s.
- Uso medio de CPU 702 %, memoria máxima 1.08 GB.
- Es una sola pasada; para tiempos comparables usar `talkingfacekit medir` según
  [el protocolo de medición](../performance.md).

## Resultados por video

### Casos de ajuste

| Video | Ventana (s) | Útil humano (s) | Conservado (s) | Precisión | Recall | F1 | Mal conservados (s) | Útiles perdidos (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_Flute_on_the_Space_Station.webm` | 0–90 | 0.0 | 0.0 | N/D | N/D | N/D | 0.00 | 0.00 |
| `Entrevista_01.webm` | 0–38 | 0.0 | 0.0 | N/D | N/D | N/D | 0.00 | 0.00 |
| `FactsMatter2016.webm` | 30–120 | 20.0 | 18.8 | 89.7 % | 84.5 % | 87.0 % | 1.94 | 3.11 |
| `How-to-start.mp4` | 90–180 | 11.5 | 12.5 | 91.9 % | 100.0 % | 95.8 % | 1.02 | 0.00 |
| `JetJ.mp4` | 0–46 | 40.0 | 40.4 | 96.4 % | 97.3 % | 96.9 % | 1.44 | 1.07 |
| `Piers_Sellers_JSC_2016_interview.mp4` | 0–90 | 56.5 | 59.2 | 93.4 % | 97.9 % | 95.6 % | 3.89 | 1.21 |
| `anne1.mp4` | 0–35 | 10.0 | 10.1 | 89.3 % | 90.0 % | 89.6 % | 1.08 | 1.00 |
| `anne2.mp4` | 0–62 | 46.0 | 42.8 | 98.0 % | 91.3 % | 94.6 % | 0.84 | 4.00 |
| `tfk_iphone_1,5min.mp4` | 0–93 | 30.0 | 27.7 | 100.0 % | 92.4 % | 96.0 % | 0.00 | 2.28 |
| `murphy1.mp4` | 0–35 | 0.0 | 0.0 | N/D | N/D | N/D | 0.00 | 0.00 |
| `murphy2.mp4` | 0–38 | 27.0 | 28.2 | 89.9 % | 94.0 % | 91.9 % | 2.84 | 1.63 |
| `murphy3.mp4` | 0–47 | 14.0 | 5.5 | 54.3 % | 21.4 % | 30.7 % | 2.52 | 11.00 |
| `trump_inicio.mp4` | 0–34 | 15.0 | 10.8 | 92.6 % | 66.7 % | 77.5 % | 0.80 | 5.00 |
| `trump_mitad.mp4` | 0–37 | 22.0 | 0.0 | N/D | 0.0 % | 0.0 % | 0.00 | 22.00 |

Los tres videos sin selección humana (`A_Flute`, `Entrevista_01`, `murphy1`) son descartes
correctos: la librería tampoco conservó nada.

### Casos reservados

| Video | Ventana (s) | Útil humano (s) | Conservado (s) | Precisión | Recall | F1 | Mal conservados (s) | Útiles perdidos (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `How to Record Professional Quality Street Interviews.mp4` | 0–90 | 5.0 | 3.4 | 0.0 % | 0.0 % | 0.0 % | 3.40 | 5.00 |
| `Mastering Street Interviews.mp4` | 16–39.1 | 15.1 | 12.9 | 52.9 % | 45.3 % | 48.8 % | 6.08 | 8.26 |
| `NYC Street Interviews.mp4` | 0–8 | 5.0 | 0.0 | N/D | 0.0 % | 0.0 % | 0.00 | 5.00 |
| `joerogan.mp4` ⚠ | 0–60 | 8.0 | 20.2 | 34.7 % | 87.5 % | 49.7 % | 13.16 | 1.00 |
| `niño.mp4` | 0–66 | 29.2 | 4.4 | 68.2 % | 10.3 % | 17.9 % | 1.40 | 26.20 |
| `niño22.mp4` | 0–41 | 17.6 | 0.0 | N/D | 0.0 % | 0.0 % | 0.00 | 17.60 |

⚠ `joerogan` 46–60 s es un caso ambiguo; ver [abajo](#caso-ambiguo-joerogan-4660-s).

### Antes y después del filtro visual

Misma inferencia; métricas sobre las predicciones previas al filtro visual (ya después de SyncNet).

| Grupo | Precisión | Recall | F1 |
| --- | ---: | ---: | ---: |
| Ajuste | 93.6 % | 82.1 % | 87.5 % |
| Reservados | 46.1 % | 25.8 % | 33.1 % |
| Total | 86.5 % | 70.0 % | 77.4 % |

El filtro visual quita 0.12 s en ajuste y 3.8 s en reservados. De esos, 3.68 s son todo lo que se
había conservado de `NYC Street Interviews` (rostro chico, `face_too_small_pixels`).

## Análisis por etapas

Todas las variantes evalúan los mismos candidatos estructurales de la corrida principal. Ninguna
cambia defaults ni anotaciones.

**Cómo se obtuvo.**
- Estructural, +SyncNet y completa salen exactamente de la corrida principal.
- El filtro visual sólo había corrido sobre los candidatos que SyncNet aprobó, y las observaciones
  de rostro por frame no se guardan. Por eso, para "+visual sin SyncNet" se repitió el análisis sin
  SyncNet en los 9 casos con candidatos que SyncNet no aprobó.
- DeepTalk reprodujo en esos 9 casos exactamente los mismos candidatos estructurales y, donde había
  ambas, las mismas decisiones visuales. Esa comprobación quedó en el resumen por etapas local.
- El filtro visual recorta cada candidato por separado, así que su decisión no depende de SyncNet y
  las combinaciones son exactas.

| Grupo | Etapas | Precisión | Recall | F1 | Mal conservados (s) | Útiles perdidos (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ajuste | Estructural | 88.4 % | 92.0 % | 90.2 % | 35.30 | 23.26 |
| Ajuste | Estructural + visual | 88.4 % | 92.0 % | 90.2 % | 35.10 | 23.34 |
| Ajuste | Estructural + SyncNet | 93.6 % | 82.1 % | 87.5 % | 16.45 | 52.26 |
| Ajuste | Completa (+SyncNet +visual) | 93.6 % | 82.1 % | 87.5 % | 16.37 | 52.30 |
| Reservados | Estructural | 48.9 % | 73.8 % | 58.9 % | 61.48 | 20.96 |
| Reservados | Estructural + visual | 47.5 % | 60.6 % | 53.2 % | 53.52 | 31.51 |
| Reservados | Estructural + SyncNet | 46.1 % | 25.8 % | 33.1 % | 24.08 | 59.30 |
| Reservados | Completa (+SyncNet +visual) | 41.2 % | 21.1 % | 27.9 % | 24.04 | 63.06 |
| Total | Estructural | 77.2 % | 88.1 % | 82.3 % | 96.78 | 44.22 |
| Total | Estructural + visual | 78.2 % | 85.3 % | 81.5 % | 88.62 | 54.85 |
| Total | Estructural + SyncNet | 86.5 % | 70.0 % | 77.4 % | 40.53 | 111.56 |
| Total | Completa (+SyncNet +visual) | 86.4 % | 69.0 % | 76.7 % | 40.41 | 115.36 |

**SyncNet.**
- Es la etapa que más cambia el resultado. En ambos grupos reduce a menos de la mitad los segundos
  mal conservados: ajuste 35.3 → 16.5 s, reservados 61.5 → 24.1 s.
- A la vez, multiplica por más de dos los útiles perdidos: ajuste 23.3 → 52.3 s, reservados
  21.0 → 59.3 s.
- Con F1, que pesa igual ambos errores, la etapa estructural sola queda mejor. Si para entrenar
  FLAME un segundo mal conservado cuesta más que uno perdido, la comparación cambia. Esa es una
  decisión del equipo; este benchmark no la mide.

**Filtro visual.**
- En ajuste casi no actúa.
- En reservados, sin SyncNet, quita 10.6 s útiles y 8.0 s mal conservados:
  - útiles: `NYC` 3.7 s (rostro chico), `Mastering` 3.0 s, `How to Record` 2.0 s, `niño` 1.9 s;
  - mal conservados: los 7.9 s son de `joerogan` y caen dentro del tramo ambiguo.

### Variante: SyncNet con corrección de desfase constante

Análisis posterior; **no cambia defaults** y no se aplica en el código.
- Se resta un desfase constante *c* a cada ventana medible de SyncNet.
- Se re-juzga la ventana con la misma tolerancia: |offset − *c*| ≤ 80 ms y confianza ≥ 3.0, ya
  exigida en la corrida.
- Las ventanas inciertas siguen inciertas.
- La decisión por candidato usa `decide_synchronization` de la librería: una ventana fuera de
  tolerancia rechaza el candidato entero.
- Las decisiones visuales salen de la corrida sin SyncNet.

Hay dos formas de elegir *c*:
- **Por video:** la mediana de las ventanas medibles de ese mismo video. Es la variante pedida. Es
  transductiva: *c* se estima con las mismas ventanas que después juzga.
- **Global, estimada en ajuste:** la mediana de las 76 ventanas medibles de los 14 casos de ajuste,
  **+80 ms**, aplicada a todos. No usa ventanas de los reservados.

| Grupo | Variante | Precisión | Recall | F1 | Mal conservados (s) | Útiles perdidos (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ajuste | Completa (default) | 93.6 % | 82.1 % | 87.5 % | 16.37 | 52.30 |
| Ajuste | Completa, *c* por video | 91.5 % | 92.0 % | 91.7 % | 25.01 | 23.34 |
| Ajuste | Completa, *c* global +80 ms | 93.7 % | 92.0 % | 92.9 % | 18.01 | 23.34 |
| Reservados | Completa (default) | 41.2 % | 21.1 % | 27.9 % | 24.04 | 63.06 |
| Reservados | Completa, *c* por video | 65.2 % | 60.6 % | 62.8 % | 25.80 | 31.51 |
| Reservados | Completa, *c* global +80 ms | 65.2 % | 60.6 % | 62.8 % | 25.80 | 31.51 |
| Total | Completa (default) | 86.4 % | 69.0 % | 76.7 % | 40.41 | 115.36 |
| Total | Completa, *c* por video | 86.2 % | 85.3 % | 85.7 % | 50.81 | 54.85 |
| Total | Completa, *c* global +80 ms | 87.9 % | 85.3 % | 86.5 % | 43.81 | 54.85 |

Sólo cambian 5 videos; en los otros 15 la corrección no altera ninguna decisión.

| Video | Grupo | Offsets medibles (ms) | *c* por video | F1 default | F1 *c* por video | F1 *c* global |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `niño.mp4` | Reservado | 80 ×3, 120 ×5 | +120 ms | 17.9 % | 88.4 % | 88.4 % |
| `niño22.mp4` | Reservado | 120 ×3, 160 | +120 ms | 0.0 % | 68.1 % | 68.1 % |
| `trump_mitad.mp4` | Ajuste | 80 ×3, 120 ×2 | +80 ms | 0.0 % | 91.6 % | 91.6 % |
| `murphy3.mp4` | Ajuste | 40, 80 ×2, 120 | +80 ms | 30.7 % | 84.2 % | 84.2 % |
| `Entrevista_01.webm` | Ajuste | −560 ×2 | −560 ms | N/D (0 s) | 0.0 % (+7.0 s mal conservados) | N/D (0 s) |

**Contraste con la [verificación de SyncNet](syncnet_verification.md).**

1. **Los +40/+80 ms son lo normal de esta adaptación.**
   - En el experimento controlado, el clip original de Piers (20–25 s) ya mide +80 ms.
   - Los desplazamientos inyectados (±160, ±320 ms) se recuperaron exactos con resolución de 40 ms.
   - El documento aclara que el cero absoluto de ese clip no se anotó de forma independiente.
   - Que la mediana de ajuste sea también +80 ms es coherente con eso. Los +120 ms de `niño`,
     `niño22`, `trump_mitad` y `murphy3` están a 1–2 frames del valor típico. No es un desfase
     grosero como el −560 ms de `Entrevista_01`.
2. **Un desfase por video puede aprobar un desfase real.**
   - El documento advierte que no hay que inferir un único corrimiento por archivo cuando los
     offsets cambian, y que la librería sólo da un agregado cuando las ventanas son consistentes.
   - La mediana por video es una regla más laxa, y `Entrevista_01` muestra el riesgo: su desfase
     documentado de −560 ms queda "sincronizado" al restar −560 ms, y suma 7 s que el humano
     descartó.
   - La constante global de +80 ms no tiene ese problema: equivale a aceptar ventanas entre 0 y
     +160 ms y sigue rechazando −560/−640 ms.
3. **Corregir la selección no corrige el clip.**
   - El documento deja la corrección automática fuera de la implementación: un desfase positivo
     requiere adelantar el audio al exportar.
   - Si la tolerancia se corre sin desplazar el audio en la exportación, se aceptan clips con hasta
     160 ms de audio tarde. Para entrenar un modelo con audio, eso importa más que para el acuerdo
     con la anotación.
4. **Qué conclusión sostiene cada variante.**
   - La *c* por video está ajustada sobre las propias ventanas de `niño` y `niño22`. Si se adoptara
     una regla así, esos casos tendrían que pasar a ajuste según la regla de `benchmark/README.md`.
   - La *c* global se estimó sólo en ajuste, pero la idea de probarla surgió de mirar los errores de
     los reservados. Es evidencia a favor, no una validación limpia.
   - Para decidir un cambio de default conviene repetir el experimento de desplazamientos conocidos
     sobre varios videos de ajuste y medir de nuevo en material reservado nuevo.

## Causas de error

Errores de al menos 0.5 s, atribuidos a la última etapa que decidió sobre el instante central del
error.

| Grupo | Tipo | Segundos | Causa |
| --- | --- | ---: | --- |
| Ajuste | Útil perdido | 30.0 | SyncNet rechaza por desfase (`audio_video_offset`) |
| Ajuste | Útil perdido | 11.0 | Candidato demasiado corto tras recortes (`candidate_too_short`) |
| Ajuste | Útil perdido | 5.5 | Varios rostros visibles (`multiple_visible_faces`) |
| Ajuste | Útil perdido | 4.5 | Cambio de identidad, score ASD no positivo, sin voz |
| Ajuste | Mal conservado | 12.5 | Bordes: la librería extiende tramos 0.5–1.1 s más allá del humano |
| Reservados | Útil perdido | 39.8 | SyncNet rechaza por desfase (`audio_video_offset`) |
| Reservados | Útil perdido | 7.2 | Candidato demasiado corto |
| Reservados | Útil perdido | 5.0 | Rostro demasiado chico (`face_too_small_pixels`) |
| Reservados | Útil perdido | 4.0 | Sin voz detectada (`no_speech`), en `niño22` 1–5 s |
| Reservados | Útil perdido | 7.0 | Score ASD no positivo, sync no verificada, varios rostros, identidad |
| Reservados | Mal conservado | 24.0 | Candidatos que pasan todas las etapas pero el humano no usaría (13.2 s en `joerogan`, ambiguo) |

Con la corrección de `Mastering` desaparece la fila "sin voz, sin rostros observados" de 36.0 s:
32 s de esos eran los tramos inexistentes.

**SyncNet.** Sobre 113 ventanas:
- 90 sincronizadas, con desfases de 0 ms (16), +40 ms (34) y +80 ms (40);
- 12 rechazadas a +120 ms (11) o +160 ms (1);
- 3 rechazadas a −560/−640 ms;
- 8 inciertas.

La distribución está corrida hacia audio tarde, y la tolerancia de ±80 ms corta justo antes del
siguiente valor medido. Los rechazos a +120/+160 ms explican casi todo el recall perdido de `niño`,
`niño22`, `trump_mitad` y `murphy3`. El análisis por etapas lo cuantifica.

### Caso ambiguo: joerogan 46–60 s

- El humano eligió sólo 38–46 s.
- La librería conserva 39.0–55.64 s y 56.48–60.0 s, que pasan todas las etapas (rostro 1).
- Según la revisión en el comparador, en 46–60 s el micrófono tapa parte de la boca. Es un criterio
  de anotación discutible, no un error claro de la librería ni del anotador. No lo verifiqué
  mirando los frames.
- **La anotación no se tocó y las métricas oficiales lo cuentan como mal conservado (13.16 s).**

Sólo como sensibilidad: si 46–60 s se marcara como `ignore`, reservados pasaría de P 41.2 % a
60.8 % (F1 27.9 % → 31.3 %) y el total de P 86.4 % a 90.4 % (F1 76.7 % → 78.3 %). El recall no
cambia. No usar estas cifras como resultado principal.

## Errores más notorios por video (para revisar en el comparador)

En el comparador HTML de la corrida (`render-benchmark`), elegir el caso y saltar al timestamp. Se
listan hasta seis errores por video, de mayor a menor duración; tiempos en segundos del video
original.

### Reservados

**`How to Record Professional Quality Street Interviews.mp4`**

- Mal conservado **46.00–49.40 s** (3.40 s): pasó todas las etapas (rostro 21).
- Útil perdido **0.00–2.00 s** (2.00 s): sincronía no verificable (`synchronization_not_verified`).
- Útil perdido **80.00–82.00 s** (2.00 s): candidato demasiado corto (rostro 45).
- Útil perdido **66.00–67.00 s** (1.00 s): varios rostros visibles (12 y 35).

**`Mastering Street Interviews.mp4`** (ventana 16–39.1 s)

- Útil perdido **20.80–26.00 s** (5.20 s): candidato demasiado corto (rostro 6).
- Mal conservado **33.00–37.12 s** (4.12 s): pasó todas las etapas (rostro 1).
- Útil perdido **29.16–32.12 s** (2.96 s): SyncNet, desfase de −640 ms.
- Mal conservado **16.04–18.00 s** (1.96 s): pasó todas las etapas (rostro 1).

**`NYC Street Interviews.mp4`**

- Útil perdido **0.00–5.00 s** (5.00 s): rostro demasiado chico en píxeles (filtro visual).

**`joerogan.mp4`**

- Mal conservado **46.00–55.64 s** (9.64 s): pasó todas las etapas (rostro 1). Caso ambiguo:
  oclusión por micrófono; el humano sólo eligió 38–46 s.
- Mal conservado **56.48–60.00 s** (3.52 s): pasó todas las etapas (rostro 1). Mismo caso ambiguo.
- Útil perdido **38.00–39.00 s** (1.00 s): cambio de identidad (rostros 1 y 2).

**`niño.mp4`**

- Útil perdido **55.00–66.00 s** (11.00 s): SyncNet, ventana a +120 ms (rostro 2).
- Útil perdido **45.00–50.60 s** (5.60 s): SyncNet, ventana a +120 ms (rostro 2).
- Útil perdido **37.00–41.00 s** (4.00 s): SyncNet, ventana a +120 ms (rostro 4).
- Útil perdido **19.40–23.00 s** (3.60 s): SyncNet, ventana a +120 ms (rostro 4).
- Útil perdido **2.00–4.00 s** (2.00 s): SyncNet, ventana a +120 ms (rostro 3).
- Mal conservado **14.00–15.40 s** (1.40 s): pasó todas las etapas (rostro 3).

**`niño22.mp4`**

- Útil perdido **1.00–5.00 s** (4.00 s): sin voz detectada (rostro 1 visible).
- Útil perdido **36.40–40.00 s** (3.60 s): SyncNet, desfase de +120 ms.
- Útil perdido **10.00–13.00 s** (3.00 s): score ASD no positivo (−0.65).
- Útil perdido **29.00–32.00 s** (3.00 s): SyncNet, desfase de +120 ms.
- Útil perdido **21.00–23.00 s** (2.00 s): SyncNet, desfase de +160 ms.
- Útil perdido **25.00–27.00 s** (2.00 s): SyncNet, desfase de +120 ms.

### Ajuste

**`trump_mitad.mp4`**

- Útil perdido **0.00–11.00 s** (11.00 s): SyncNet; una ventana a +120 ms rechaza todo el candidato 0–12.2 s.
- Útil perdido **24.00–33.00 s** (9.00 s): SyncNet; una ventana a +120 ms rechaza el candidato 24–33.4 s.
- Útil perdido **35.00–37.00 s** (2.00 s): candidato demasiado corto.

**`murphy3.mp4`**

- Útil perdido **37.00–47.00 s** (10.00 s): SyncNet, una ventana a +120 ms rechaza el candidato 38–47 s (rostro 8).
- Mal conservado **2.00–3.12 s** (1.12 s) y **13.00–14.08 s** (1.08 s): bordes extendidos (rostro 1).
- Útil perdido **30.00–31.00 s** (1.00 s): candidato demasiado corto.

**`trump_inicio.mp4`**

- Útil perdido **9.00–12.00 s** (3.00 s): candidato demasiado corto (rostro 3).
- Útil perdido **13.00–14.00 s** (1.00 s): varios rostros visibles.
- Útil perdido **30.00–31.00 s** (1.00 s): cambio de identidad.
- Mal conservado **16.00–16.72 s** (0.72 s): borde extendido (rostro 7).

**`anne2.mp4`**

- Útil perdido **6.00–9.00 s** (3.00 s): candidato demasiado corto (rostro 2).
- Útil perdido **51.00–52.00 s** (1.00 s): varios rostros visibles.
- Mal conservado **47.00–47.84 s** (0.84 s): borde extendido.

**`FactsMatter2016.webm`**

- Útil perdido **57.00–58.50 s** (1.50 s) y **59.00–60.00 s** (1.00 s): varios rostros visibles.
- Mal conservado **96.50–97.60 s** (1.10 s) y **67.00–67.68 s** (0.68 s): bordes extendidos.
- Útil perdido **88.00–88.53 s** (0.53 s): sin voz detectada.

**`Piers_Sellers_JSC_2016_interview.mp4`**

- Útil perdido **74.00–75.00 s** (1.00 s): cambio de identidad (rostros 1 y 25).
- Mal conservado **12.50–13.48 s**, **6.09–7.00 s**, **48.00–48.72 s**: bordes extendidos 0.7–1 s.

**`murphy2.mp4`**

- Útil perdido **25.00–26.00 s** (1.00 s): candidato demasiado corto.
- Mal conservado **31.00–31.92 s**, **23.00–23.88 s**, **2.44–3.00 s**: bordes extendidos.

**`tfk_iphone_1,5min.mp4`**

- Útil perdido **27.00–28.00 s** y **84.00–85.00 s** (1.00 s cada uno): score ASD no positivo (−1.79 y −0.27).

**`anne1.mp4`**

- Útil perdido **21.00–22.00 s** (1.00 s): varios rostros visibles.
- Mal conservado **11.00–11.72 s** (0.72 s): borde extendido.

**`JetJ.mp4`**

- Útil perdido **35.97–37.00 s** (1.03 s): candidato demasiado corto.
- Mal conservado **28.00–28.64 s** (0.64 s): borde extendido.

**`How-to-start.mp4`**

- Mal conservado **146.00–146.60 s** (0.60 s): borde extendido con un hueco visual tolerado.

## Figuras y archivos

Las tablas de este documento salen de la evaluación recalculada contra el manifiesto corregido.
Ninguno de los artefactos se versiona:

- el comparador humano/librería por caso, con diferencias navegables y motivos;
- los gráficos de la corrida completa y por grupo, con sus CSV/JSON de métricas;
- el resumen por grupo con la lista de errores y su causa;
- el resumen exacto por etapas y de la variante de desfase constante;
- la corrida auxiliar sin SyncNet y la corrida original sin recalcular (ventana de `Mastering`
  16–140 s);
- los registros de commit, hardware, versiones, hashes, salida y tiempos.

Se regeneran desde el manifiesto con `evaluate-benchmark`, `render-benchmark` y `graficar`, con los
videos locales.

## Limitaciones

- **Tamaño del grupo reservado.** Es chico: 6 videos y 79.9 s útiles. `NYC Street Interviews` aporta
  sólo 8 s y `Mastering`, ahora, 15.1 s. Sirve para mostrar la brecha, no para estimar un valor
  preciso.
- **Anotadores.** Hay una sola anotación humana por video; no se midió acuerdo entre anotadores.
  `joerogan` 46–60 s muestra que hay tramos de criterio discutible.
- **Repeticiones.** Una sola corrida principal: no hay variabilidad entre repeticiones.
- **Qué mide.** Las métricas miden acuerdo temporal con la selección humana, no la calidad de FLAME
  ni la exactitud de identidad.
- **Versión de `Mastering`.** No se dispone de la versión completa que se anotó. Se asume, por el
  hallazgo en el comparador, que el archivo de Drive es esa versión truncada y no otro corte.
