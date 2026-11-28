# Benchmark final: resultados para el informe

Corrida del 28 de noviembre de 2026 sobre la rama `syncnet-offset`, commit `01e4b68` (sin cambios
locales). Reemplaza al [benchmark v2](benchmark_v2.md) como resultado principal del informe. Usa los
mismos 20 casos, las mismas anotaciones y el mismo manifiesto. Cambian dos cosas, decididas por el
equipo:

1. **SyncNet con tolerancia centrada.** Una ventana pasa si |offset − (+80 ms)| ≤ 80 ms, es decir,
   si su desfase está entre 0 y +160 ms de audio tarde. Antes pasaba entre −80 y +80 ms.
2. **Métrica secundaria con collar de ±0.5 s.** Además de la métrica estricta, que sigue siendo la
   principal, se informa una que no puntúa el tiempo a ±0.5 s de cada borde humano.

Las métricas estrictas se calculan igual que en el v2: por tiempo, sobre la línea temporal
original, con agregados micro (sumas de segundos). F1 = 2·TP / (2·TP + FP + FN). N/D = cociente no
definido. Los artefactos de la corrida no se versionan (ver [archivos](#archivos)).

## Aclaración de honestidad

- **El +80 ms se estimó sólo con casos de ajuste.** Es la mediana de las 76 ventanas medibles de
  SyncNet de los 14 casos de ajuste del v2. No usa ninguna ventana de los reservados. Coincide con
  el desfase que mide el clip original de Piers (20–25 s) en el
  [experimento controlado](syncnet_verification.md).
- **Pero la idea de centrar la tolerancia surgió al revisar los errores de los reservados.** Los
  rechazos a +120/+160 ms de `niño` y `niño22` motivaron la prueba. Por eso **las métricas de
  reservados con este default son optimistas**: son un indicio, no una validación sobre material
  no visto.
- [`benchmark/README.md`](../../benchmark/README.md) dice que un caso reservado deja de serlo si se
  cambia una regla mirando sus errores. Este cambio cumple esa condición. Para comparar con el v2,
  este documento sigue reportando los 6 casos como reservados. La tabla de grupos de
  `benchmark/README.md` no se modificó; si `niño` y `niño22` pasan a ajuste, lo decide el equipo.
  Como referencia se informa también el subgrupo de los 4 reservados restantes.
- **Collar.** La definición exacta de "borde" se fijó para reproducir la referencia del equipo
  sobre ajuste (P 98.0 / R 85.1 / F1 91.1), no mirando reservados. Ver [collar](#métrica-con-collar).

## Resumen

Pipeline completo (estructural + SyncNet + filtro visual), métrica estricta salvo la última
columna:

| Grupo | Casos | Útil humano (s) | Conservado librería (s) | Precisión | Recall | F1 | Mal conservados (s) | Útiles perdidos (s) | F1 collar ±0.5 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ajuste | 14 | 292.0 | 286.7 | 93.7 % | 92.0 % | 92.9 % | 18.01 | 23.34 | 96.7 % |
| Reservados | 6 | 79.9 | 74.2 | 65.2 % | 60.6 % | 62.8 % | 25.80 | 31.51 | 62.9 % |
| Total | 20 | 371.9 | 360.9 | 87.9 % | 85.3 % | 86.5 % | 43.81 | 54.85 | 90.1 % |

Comparación con el v2 (misma corrida de modelos salvo la regla de aceptación de SyncNet):

| Grupo | Precisión v2 → final | Recall v2 → final | F1 v2 → final | F1 collar v2 → final | Mal conservados (s) v2 → final | Útiles perdidos (s) v2 → final |
| --- | --- | --- | --- | --- | --- | --- |
| Ajuste | 93.6 → 93.7 % | 82.1 → 92.0 % | **87.5 → 92.9 %** | 91.1 → 96.7 % | 16.37 → 18.01 | 52.30 → 23.34 |
| Reservados | 41.2 → 65.2 % | 21.1 → 60.6 % | **27.9 → 62.8 %** | 29.2 → 62.9 % | 24.04 → 25.80 | 63.06 → 31.51 |
| Total | 86.4 → 87.9 % | 69.0 → 85.3 % | **76.7 → 86.5 %** | 80.5 → 90.1 % | 40.41 → 43.81 | 115.36 → 54.85 |
| Reservados sin `niño`/`niño22` | 37.9 → 37.9 % | 41.8 → 41.8 % | 39.8 → 39.8 % | 40.8 → 40.8 % | 22.64 → 22.64 | 19.26 → 19.26 |

- **Ajuste.** El recall sube de 82.1 a 92.0 % sin perder precisión: los útiles perdidos bajan de
  52.3 a 23.3 s y los mal conservados suben sólo 1.6 s.
- **Reservados.** El F1 pasa de 27.9 a 62.8 %, pero es una cifra optimista (ver
  [aclaración](#aclaración-de-honestidad)). Toda la mejora viene de `niño` (17.9 → 88.4 %) y
  `niño22` (0.0 → 68.1 %). Los otros 4 reservados quedan idénticos, con F1 39.8 %.
- **SyncNet ahora mejora el resultado en vez de empeorarlo.** En el v2 la etapa estructural sola
  superaba al pipeline completo. Ahora estructural + SyncNet supera a la estructural en todos los
  grupos (total 82.3 → 87.4 %). En ajuste, SyncNet reduce a la mitad los mal conservados
  (35.3 → 18.1 s) sin perder ningún segundo útil. Sólo quedan 3 ventanas rechazadas, a −560 y
  −640 ms.
- **El filtro visual no mejora el F1 en ningún grupo.** En reservados quita 5.7 s útiles (`NYC`
  3.7 s por rostro chico, `niño` 1.9 s) y baja el F1 de 67.7 a 62.8 %. Sin el filtro, el total
  sería 87.4 % en vez de 86.5 %.
- **Collar.** En ajuste, el F1 con collar es 96.7 %: la mayor parte del error que queda está a
  menos de medio segundo de un borde humano (mal conservados 18.0 → 5.1 s, útiles perdidos
  23.3 → 11.3 s). En reservados casi no cambia (62.9 %): esos errores son tramos enteros, no
  bordes.
- **Tiempo.** RTF 3.61, es decir 216.3 s de cómputo por minuto de video. DeepTalk se lleva el 83 %
  y SyncNet el 17 %. El cambio no agrega costo: la diferencia de +3 % con el v2 es variación entre
  corridas (ver [tiempos](#tiempos)).

## Configuración

```bash
DEEPTALK_ASD_OFFLINE=1 uv run --no-sync python -m talkingfacekit evaluate-benchmark \
  benchmark/manifest.json --videos-dir <videos> \
  --syncnet-model <syncnet_v2.model> --visual-filter \
  --output <salida>/evaluation.json
```

Sin parámetros extra: todos los valores son los defaults nuevos de la librería, registrados en
`evaluation.json`.

| Etapa | Valores |
| --- | --- |
| ASD | DeepTalk-ASD 0.3.1 (InspireFace, Silero VAD, LR-ASD ONNX), CPU, modo offline |
| Política estructural | duración mínima 2.0 s, cobertura de rostro ≥ 0.90, hueco de rostro ≤ 0.20 s, puente ≤ 1.25 s |
| SyncNet-v2 | **centro +0.08 s**, tolerancia ±0.08 s (pasa de 0 a +0.16 s), confianza mínima 3.0, ventanas de 5 s (mínimo 2 s), búsqueda ±1 s; checkpoint SHA-256 `961e8696…2c605442` |
| Filtro visual | \|yaw\| ≤ 70°, \|pitch\| ≤ 40°, \|roll\| ≤ 45°, rostro ≥ 64 px y ≥ 0.04 del ancho, recorte ≤ 0.05, hueco ≤ 0.20 s, duración ≥ 2 s, observado ≥ 0.90, dentro de límites ≥ 0.90 |
| Métrica secundaria | collar ±0.5 s alrededor de cada borde humano (`boundary_collar_seconds`) |

- **Código:** commit `01e4b68` en `syncnet-offset`, sin cambios locales (`code_revision` del JSON).
  El commit siguiente sólo agrega este documento y enlaces desde el README y el v2.
- **Datos:** manifiesto `benchmark/manifest.json`, SHA-256
  `70ba8adf61e92cddfbbc0ab6030cdde6d2b202fb6a8e895c2c368a8438e484c6`, igual que el v2 recalculado.
  20 casos, 1113.1 s de ventana, 18 videos fuente.
- **Grupos:** los mismos del v2 (ver [aclaración](#aclaración-de-honestidad)).
- **Hardware:** el mismo equipo del v2. Intel Core i5-12450H (12 CPUs lógicas), 15 GB RAM, sin GPU,
  Linux 7.0.0 x86_64.
- **Versiones:** Python 3.11.16, deeptalk-asd 0.3.1, onnxruntime 1.30.0, torch 2.14.1 (CPU),
  PyAV 18.0.0, scenedetect 0.7.2, NumPy 1.26.4.

## Resultados por grupo

Sin puntuar = segundos excluidos de la puntuación (`ignore` humano más collar). En la métrica
estricta no hay tramos `ignore` en estos 20 casos.

| Grupo | Casos | Ventana (s) | Útil humano (s) | Conservado (s) | Métrica | Precisión | Recall | F1 | Mal conservados (s) | Útiles perdidos (s) | Sin puntuar (s) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ajuste | 14 | 825.0 | 292.0 | 286.7 | Estricta | 93.7 % | 92.0 % | 92.9 % | 18.01 | 23.34 | 0.0 |
| | | | | | Collar ±0.5 s | 97.9 % | 95.6 % | 96.7 % | 5.11 | 11.27 | 71.5 |
| Reservados | 6 | 288.1 | 79.9 | 74.2 | Estricta | 65.2 % | 60.6 % | 62.8 % | 25.80 | 31.51 | 0.0 |
| | | | | | Collar ±0.5 s | 63.0 % | 62.8 % | 62.9 % | 22.74 | 23.00 | 35.1 |
| Total | 20 | 1113.1 | 371.9 | 360.9 | Estricta | 87.9 % | 85.3 % | 86.5 % | 43.81 | 54.85 | 0.0 |
| | | | | | Collar ±0.5 s | 91.0 % | 89.1 % | 90.1 % | 27.85 | 34.27 | 106.6 |
| Reservados sin `niño`/`niño22` | 4 | 181.1 | 33.1 | 36.5 | Estricta | 37.9 % | 41.8 % | 39.8 % | 22.64 | 19.26 | 0.0 |
| | | | | | Collar ±0.5 s | 36.9 % | 45.7 % | 40.8 % | 21.14 | 14.66 | 11.6 |

- El collar deja sin puntuar 106.6 s, el 9.6 % de la ventana total.
- En ajuste, el collar elimina el 72 % de los segundos mal conservados y el 52 % de los útiles
  perdidos. Esos errores son, sobre todo, diferencias de borde con anotaciones a segundos enteros.
- En reservados, la precisión con collar es menor que la estricta (65.2 → 63.0 %). Los segundos
  mal conservados son tramos que el humano no usaría, como `joerogan` 46–60 s, y no bordes. Al
  quitar bordes correctos, su peso relativo sube.
- El subgrupo de 4 reservados no cambia respecto del v2: SyncNet aprueba lo mismo en esos videos.

## Análisis por etapas

Mismos candidatos estructurales en todas las filas. Cómo se obtuvo cada etapa:

- **Estructural:** los candidatos `candidate` de la corrida final.
- **+ SyncNet:** `predicted_before_visual_filter` de la corrida final.
- **Completa:** `predicted` de la corrida final.
- **+ visual sin SyncNet:** el filtro visual sólo corre sobre lo que SyncNet aprueba. Para cada
  candidato estructural se usa su decisión visual de esta corrida si SyncNet lo aprobó, y si no, la
  de la corrida auxiliar sin SyncNet del v2.
  - Esa combinación es exacta: el filtro decide cada candidato por separado y DeepTalk reprodujo
    los mismos candidatos estructurales en los 20 casos.

| Grupo | Etapas | Precisión | Recall | F1 | Mal conservados (s) | Útiles perdidos (s) | F1 collar ±0.5 s | F1 v2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ajuste | Estructural | 88.4 % | 92.0 % | 90.2 % | 35.30 | 23.26 | 93.5 % | 90.2 % |
| Ajuste | Estructural + visual | 88.4 % | 92.0 % | 90.2 % | 35.10 | 23.34 | 93.6 % | 90.2 % |
| Ajuste | Estructural + SyncNet | 93.7 % | 92.0 % | 92.9 % | 18.09 | 23.26 | 96.7 % | 87.5 % |
| Ajuste | Completa (+SyncNet +visual) | 93.7 % | 92.0 % | 92.9 % | 18.01 | 23.34 | 96.7 % | 87.5 % |
| Reservados | Estructural | 48.9 % | 73.8 % | 58.8 % | 61.48 | 20.96 | 56.9 % | 58.8 % |
| Reservados | Estructural + visual | 47.5 % | 60.6 % | 53.2 % | 53.52 | 31.51 | 51.4 % | 53.2 % |
| Reservados | Estructural + SyncNet | 67.7 % | 67.7 % | 67.7 % | 25.84 | 25.84 | 68.3 % | 33.1 % |
| Reservados | Completa (+SyncNet +visual) | 65.2 % | 60.6 % | 62.8 % | 25.80 | 31.51 | 62.9 % | 27.9 % |
| Total | Estructural | 77.2 % | 88.1 % | 82.3 % | 96.78 | 44.22 | 84.6 % | 82.3 % |
| Total | Estructural + visual | 78.2 % | 85.3 % | 81.5 % | 88.62 | 54.85 | 84.0 % | 81.5 % |
| Total | Estructural + SyncNet | 88.0 % | 86.8 % | 87.4 % | 43.93 | 49.10 | 90.9 % | 77.4 % |
| Total | Completa (+SyncNet +visual) | 87.9 % | 85.3 % | 86.5 % | 43.81 | 54.85 | 90.1 % | 76.7 % |

El v2 informaba 58.9 % para reservados estructural. El valor exacto es 58.846 %, así que el
redondeo correcto es 58.8 %: el v2 tenía un error de redondeo, no hay diferencia de datos.

**SyncNet.**
- Con la tolerancia centrada, SyncNet mejora el F1 sobre la etapa estructural en los tres grupos:
  ajuste 90.2 → 92.9 %, reservados 58.8 → 67.7 %, total 82.3 → 87.4 %. En el v2 lo empeoraba.
- **Ajuste:**
  - mal conservados 35.30 → 18.09 s. Son `Entrevista_01`, −14.77 s (6–13 s rechazado a −560 ms;
    16–18 s y 26–31.77 s inciertos), y `murphy2`, −2.44 s (incierto);
  - útiles perdidos sin cambio (23.26 s). El humano no marcó nada donde SyncNet rechaza o deja
    incierto.
- **Reservados:**
  - mal conservados 61.48 → 25.84 s. Son `joerogan`, −33.20 s (4–37.2 s incierto), y `niño`,
    −2.44 s (incierto);
  - útiles perdidos 20.96 → 25.84 s. Son `Mastering` 2.88 s (29.16–32.04 s, rechazado a
    −640 ms) y `How to Record` 2.00 s (0–2 s, incierto).
- Casi todo el ahorro en mal conservados viene de candidatos **inciertos**. Quedan así porque
  alguna de sus ventanas no se pudo verificar, y no se aprueban. Las causas son confianza < 3.0,
  un hueco en el rostro o una discontinuidad del audio. Esa parte no depende de la tolerancia y ya
  estaba en el v2. Lo que cambió es que el
  centro en +80 ms dejó de rechazar los +120/+160 ms de `niño`, `niño22`, `trump_mitad` y
  `murphy3`.
- La pregunta del v2 sobre cuánto cuesta un segundo mal conservado frente a uno perdido sigue
  abierta, pero ya no decide nada: con este default, SyncNet mejora ambos errores en ajuste.

**Filtro visual.**
- En ajuste casi no actúa (±0.08 s).
- En reservados, después de SyncNet, quita 5.67 s útiles y sólo 0.04 s mal conservados. Los útiles
  son `NYC Street Interviews` 3.68 s (`face_too_small_pixels`) y `niño` 1.91 s.
- Es experimental y sigue en el pipeline porque es la configuración pedida. Por F1, la mejor
  configuración medida es estructural + SyncNet (total 87.4 %).

## SyncNet: ventanas y cambios respecto del v2

Las 113 ventanas tienen los mismos límites, offsets, confianzas e incertidumbre que en el v2. Sólo
cambia la regla de aceptación.

| Offset medido | Ajuste | Reservados | Total | v2 (±80 ms en 0) | Final (±80 ms en +80) |
| --- | ---: | ---: | ---: | --- | --- |
| −640 ms | 0 | 1 | 1 | rechazada | rechazada |
| −560 ms | 2 | 0 | 2 | rechazada | rechazada |
| 0 ms | 11 | 5 | 16 | pasa | pasa (borde inclusivo) |
| +40 ms | 24 | 10 | 34 | pasa | pasa |
| +80 ms | 36 | 4 | 40 | pasa | pasa |
| +120 ms | 3 | 8 | 11 | rechazada | pasa |
| +160 ms | 0 | 1 | 1 | rechazada | pasa (borde inclusivo) |
| Incierta (6 con confianza < 3.0, 1 hueco de rostro, 1 discontinuidad de audio) | 4 | 4 | 8 | incierta | incierta |
| **Total** | 80 | 33 | 113 | | |

- La mediana de las 76 ventanas medibles de ajuste es +80 ms, igual que en el v2. En reservados
  (29 medibles, no usadas) es +40 ms.
- Cambian de rechazada a sincronizada 12 ventanas: 11 a +120 ms y 1 a +160 ms.
  - `niño`: 5 ventanas, 5 candidatos;
  - `niño22`: 4 ventanas, 4 candidatos;
  - `trump_mitad`: 2 ventanas, 2 candidatos;
  - `murphy3`: 1 ventana, 1 candidato.
- Decisiones por candidato:
  - v2: 42 aprobados, 6 inciertos, 14 rechazados;
  - final: 54 aprobados, 6 inciertos, 2 rechazados (`Entrevista_01` 6–13 s y `Mastering`
    29.16–32.04 s).
- 16 ventanas a 0 ms y 1 a +160 ms pasan justo en el borde inclusivo. Correr el centro o la
  tolerancia un paso de 40 ms cambiaría decisiones.

## Tiempos

Una sola pasada, mismo equipo que el v2. Los tiempos son la suma por caso de lo que mide la
librería, sobre 1113.1 s de media existente.

| Grupo | Media (s) | DeepTalk (s) | SyncNet (s) | Filtro visual (s) | Total (s) | RTF | s por min de video |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ajuste | 825.0 | 2453.1 | 479.4 | 0.47 | 2933.0 | 3.56 | 213.3 |
| Reservados | 288.1 | 879.6 | 200.7 | 0.15 | 1080.5 | 3.75 | 225.0 |
| Total | 1113.1 | 3332.6 | 680.2 | 0.62 | 4013.5 | 3.61 | 216.3 |

El total incluye 0.07 s de pasos menores fuera de las tres etapas.

| Etapa (total) | Tiempo (s) | RTF | s por min de video | % del total | v2 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepTalk-ASD | 3332.6 | 2.99 | 179.6 | 83.0 % | 3221.7 |
| SyncNet-v2 | 680.2 | 0.61 | 36.7 | 16.9 % | 675.8 |
| Filtro visual | 0.62 | < 0.01 | 0.03 | < 0.1 % | 0.56 |
| **Total** | **4013.5** | **3.61** | **216.3** | 100 % | 3898.2 (RTF 3.50, 210.1 s/min) |

- **Pared:** 1:07:00, incluye verificación de hashes y escritura (v2: 1:05:04).
- **Inicialización de SyncNet:** 2.6 s.
- **CPU:** uso medio 691 % (v2: 702 %).
- **Memoria:** máximo 1.11 GB (v2: 1.08 GB).
- **Diferencia con el v2:** +115 s (+3.0 %), de los cuales +111 s son de DeepTalk.
  - No la explica el cambio: DeepTalk recibe la misma entrada y produjo los mismos candidatos.
  - Se concentra en 5 casos de ajuste: `A_Flute` +60.3 s (+18 %), `FactsMatter` +23.7 s,
    `Piers` +20.5 s, `anne2` +13.6 s y `anne1` +8.1 s.
  - Los otros 15 casos quedan entre −10.4 y +1.3 s.
  - Es variación entre corridas en un equipo de escritorio.
- **SyncNet:** +4.4 s (+0.7 %). Mide las mismas 113 ventanas; la regla nueva sólo cambia qué
  aprueba.
- Para tiempos comparables usar `talkingfacekit medir` según
  [el protocolo de medición](../performance.md).

## Resultados por video

Métrica estricta, salvo la última columna. Ventana en segundos del video original.

| Video | Grupo | Ventana (s) | Útil humano (s) | Conservado (s) | P | R | F1 | F1 v2 | F1 collar |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_Flute_on_the_Space_Station.webm` | Ajuste | 0–90 | 0.0 | 0.0 | N/D | N/D | N/D | N/D | N/D |
| `Entrevista_01.webm` | Ajuste | 0–38 | 0.0 | 0.0 | N/D | N/D | N/D | N/D | N/D |
| `FactsMatter2016.webm` | Ajuste | 30–120 | 20.0 | 18.8 | 89.7 % | 84.5 % | 87.0 % | 87.0 % | 94.3 % |
| `How-to-start.mp4` | Ajuste | 90–180 | 11.5 | 12.5 | 91.9 % | 100.0 % | 95.8 % | 95.8 % | 99.5 % |
| `JetJ.mp4` | Ajuste | 0–46 | 40.0 | 40.4 | 96.4 % | 97.3 % | 96.9 % | 96.9 % | 99.2 % |
| `Piers_Sellers_JSC_2016_interview.mp4` | Ajuste | 0–90 | 56.5 | 59.2 | 93.4 % | 97.9 % | 95.6 % | 95.6 % | 98.3 % |
| `anne1.mp4` | Ajuste | 0–35 | 10.0 | 10.1 | 89.3 % | 90.0 % | 89.6 % | 89.6 % | 95.4 % |
| `anne2.mp4` | Ajuste | 0–62 | 46.0 | 42.8 | 98.0 % | 91.3 % | 94.6 % | 94.6 % | 96.6 % |
| `tfk_iphone_1,5min.mp4` | Ajuste | 0–93 | 30.0 | 27.7 | 100.0 % | 92.4 % | 96.0 % | 96.0 % | 98.2 % |
| `murphy1.mp4` | Ajuste | 0–35 | 0.0 | 0.0 | N/D | N/D | N/D | N/D | N/D |
| `murphy2.mp4` | Ajuste | 0–38 | 27.0 | 28.2 | 89.9 % | 94.0 % | 91.9 % | 91.9 % | 99.0 % |
| `murphy3.mp4` | Ajuste | 0–47 | 14.0 | 14.5 | 82.6 % | 85.7 % | **84.2 %** | 30.7 % | 91.8 % |
| `trump_inicio.mp4` | Ajuste | 0–34 | 15.0 | 10.8 | 92.6 % | 66.7 % | 77.5 % | 77.5 % | 80.1 % |
| `trump_mitad.mp4` | Ajuste | 0–37 | 22.0 | 21.6 | 92.4 % | 90.7 % | **91.6 %** | 0.0 % | 95.5 % |
| `How to Record Professional Quality Street Interviews.mp4` | Reservados | 0–90 | 5.0 | 3.4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % |
| `Mastering Street Interviews.mp4` | Reservados | 16–39.1 | 15.1 | 12.9 | 52.9 % | 45.3 % | 48.8 % | 48.8 % | 46.9 % |
| `NYC Street Interviews.mp4` | Reservados | 0–8 | 5.0 | 0.0 | N/D | 0.0 % | 0.0 % | 0.0 % | 0.0 % |
| `joerogan.mp4` | Reservados | 0–60 | 8.0 | 20.2 | 34.7 % | 87.5 % | 49.7 % | 49.7 % | 49.7 % |
| `niño.mp4` | Reservados | 0–66 | 29.2 | 27.8 | 90.6 % | 86.2 % | **88.4 %** | 17.9 % | 90.2 % |
| `niño22.mp4` | Reservados | 0–41 | 17.6 | 9.9 | 94.4 % | 53.2 % | **68.1 %** | 0.0 % | 68.9 % |

Sólo cambian los 4 videos en negrita; los otros 16 tienen exactamente las mismas predicciones que
en el v2. En `A_Flute`, `Entrevista_01` y `murphy1` ni el humano ni la librería conservan nada. Las
causas de error de los videos sin cambios están en el
[v2](benchmark_v2.md#errores-más-notorios-por-video-para-revisar-en-el-comparador).

## Verificación contra la variante calculada

Antes de correr modelos, se re-juzgaron las ventanas guardadas del v2 con el código nuevo:

- con `expected_offset_seconds = 0` se reprodujeron exactamente las 20 predicciones del v2;
- con el default nuevo se obtuvo la variante "*c* global +80 ms" del v2: ajuste F1 92.854 %,
  reservados 62.808 %, total 86.536 %;
- el collar sobre la corrida v2 reprodujo la referencia de ajuste: P 98.001 / R 85.130 /
  F1 91.113 %.

Después de la corrida, una verificación automática sobre `evaluation.json` pasó 82 de 82
comprobaciones:

- **Procedencia:**
  - commit `01e4b68` sin cambios locales;
  - mismo manifiesto y mismos 20 casos;
  - política de SyncNet igual al default nuevo;
  - política visual sin cambios;
  - collar registrado en 0.5 s.
- **Modelos:**
  - los 20 casos reproducen los mismos candidatos estructurales que el v2;
  - las 113 ventanas de SyncNet reproducen límites, offsets, confianzas e incertidumbre;
  - las decisiones visuales coinciden con las de las corridas guardadas.
- **Resultados:**
  - las 20 predicciones son idénticas a las de la variante calculada antes;
  - las métricas estrictas y con collar guardadas coinciden con las recalculadas, por caso y en
    total;
  - el F1 de cada etapa y grupo coincide con el esperado.

**Diferencias encontradas:** ninguna en predicciones ni métricas. Las únicas diferencias son:

- el tiempo de cómputo (+3 %, variación entre corridas, ver [tiempos](#tiempos));
- el redondeo de 58.9 % del v2 para reservados estructural (exacto 58.846 %).

## Métrica con collar

Las anotaciones humanas están a segundos enteros, así que medio segundo de diferencia en un borde
puede ser imprecisión de la anotación y no un error de la librería. La métrica con collar mide el
acuerdo sin esa zona.

**Definición** (`score_evaluation_case(..., boundary_collar_seconds=0.5)` en
`talkingfacekit.evaluation`):

1. Se unen los tramos `selected` humanos que se tocan. Por ejemplo, `murphy2` anotado como
   (…, 19) y (19, …) es un solo tramo, sin borde en 19 s.
2. Los bordes son el inicio y el fin de cada tramo unido, incluidos los que coinciden con el borde
   de la ventana.
3. Alrededor de cada borde se toma [borde − 0.5 s, borde + 0.5 s], recortado a la ventana.
4. Esos intervalos se unen con los `ignore` humanos y se excluyen de predicciones y etiquetas: no
   cuentan como TP, FP ni FN.

- Con collar 0 la métrica reproduce exactamente la estricta, con valores de punto flotante
  idénticos; está cubierto por tests.
- Se guarda en `evaluation.json` como `metrics_with_boundary_collar` por caso,
  `overall_with_boundary_collar` en total y `boundary_collar_seconds`.
- La consola de `evaluate-benchmark` la imprime como línea secundaria. El comparador HTML y los
  gráficos siguen usando la estricta.

**Alternativas probadas** sobre ajuste de la corrida v2, para elegir la definición que reproduce la
referencia del equipo (98.0 / 85.1 / 91.1):

| Variante | Precisión | Recall | F1 |
| --- | ---: | ---: | ---: |
| **Elegida:** tramos unidos, con bordes de ventana | 98.00 % | 85.13 % | 91.11 % |
| Sin unir tramos que se tocan | 97.99 % | 85.21 % | 91.15 % |
| Sin collar en los bordes de la ventana | 98.0 % | 84.8 % | 91.0 % |

Las tres difieren en menos de 0.4 puntos.

## Limitaciones

- **El clip exportado no adelanta el audio.** El centro de +80 ms sólo cambia qué ventanas se
  aceptan. Un clip aceptado conserva el audio original y puede llegar con hasta 160 ms de audio
  tarde. Para entrenar un modelo con audio, eso importa más que para el acuerdo con la anotación.
  Corregirlo requiere desplazar el audio al exportar, y eso no está implementado.
- **Reservados optimistas y chicos.** 6 videos y 79.9 s útiles. La mejora se concentra en 2 videos
  que motivaron el cambio (ver [aclaración](#aclaración-de-honestidad)). Para una validación
  limpia hace falta material reservado nuevo y repetir el experimento de desplazamientos conocidos
  sobre varios videos de ajuste.
- **Cuantización de SyncNet.** Los offsets vienen en pasos de 40 ms y 17 ventanas caen justo en los
  bordes del rango aceptado.
- **Anotadores.** Una sola anotación por video, a segundos enteros; no se midió acuerdo entre
  anotadores. `joerogan` 46–60 s sigue siendo un
  [caso ambiguo](benchmark_v2.md#caso-ambiguo-joerogan-4660-s). Cuenta 13.16 s mal conservados y
  su anotación no se tocó.
- **Repeticiones.** Una sola corrida; los tiempos varían alrededor de 3 % entre corridas.
- **Qué mide.** Acuerdo temporal con la selección humana, no la calidad de FLAME ni la exactitud de
  identidad.

## Archivos

Ninguno se versiona. Quedan en `reports/benchmark-final/` del equipo donde se corrió:

- `evaluation.json`: la corrida completa;
- `evaluation-ajuste.json` y `evaluation-reservados.json`: la corrida separada por grupo, con
  totales recalculados con `combine_evaluation_metrics`;
- `comparison.html`: comparador humano/librería (`render-benchmark`);
- `graficos/` y `graficos-por-grupo/`: gráficos con sus CSV/JSON de métricas (`graficar`);
- `final-tables.json`: las tablas de este documento y las 82 comprobaciones;
- `scripts/`: los scripts de análisis usados, que sólo leen los JSON;
- `run-info.txt`, `run.log` y `time.txt`: commit, hardware, versiones, hashes, salida y tiempos.

Se regeneran con `evaluate-benchmark`, `render-benchmark` y `graficar` usando los videos locales. El
análisis por etapas necesita además la corrida auxiliar sin SyncNet del v2.
