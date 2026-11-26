# Medición del costo de procesamiento

El objetivo es informar cuántos segundos de cómputo cuesta un minuto de material y usar esa tasa
para presupuestar colecciones secuenciales. El benchmark de selección contra anotaciones evalúa
calidad; `measure-performance` evalúa tiempo y no necesita cambiar esas anotaciones ni el manifiesto.

La entrada habitual ahora es `uv run --no-sync talkingfacekit medir video.mp4` o la misma acción
sobre una carpeta. `analizar` registra tiempos mientras genera los resultados completos, sin
necesidad de repetir el trabajo para conocer cuánto tardó. Ambos leen `talkingfacekit.toml`.
`evaluar` usa esa misma configuración y las anotaciones para medir calidad; `graficar` sólo lee
registros existentes. Las opciones técnicas anteriores siguen bajo `avanzado`.

## Qué métricas y gráficos usar en el informe

| Pregunta | Métrica / gráfico | Límite de interpretación |
| --- | --- | --- |
| ¿Cuánto tarda un minuto? | s/min y RTF por intento; resumen ponderado por duración | Separar máquinas, configuración, primera pasada y repeticiones |
| ¿Dónde se va el tiempo? | Barras apiladas por etapa | DeepTalk agrupa carga, preparación e inferencia; no identifica su cuello interno |
| ¿Crece con la duración? | Dispersión de segundos de video frente a segundos de proceso | Requiere distintas duraciones; dos muestras del mismo minuto no prueban escalabilidad |
| ¿Cuánto material conserva? | Porcentaje de duración seleccionada por intento | Mide rendimiento de selección, no precisión |
| ¿Qué segmentos genera? | Histograma de duraciones seleccionadas | No se inventa distribución para registros antiguos sin esas duraciones |
| ¿Por qué descarta? | Conteos de motivos de descarte/incertidumbre | Una decisión puede tener varios motivos; no es una partición porcentual del video |
| ¿Coincide con las etiquetas humanas? | Precisión, recall, F1 y segundos TP/FP/FN | Sólo con anotaciones; los intervalos ignorados se excluyen |
| ¿SMIRK obtuvo parámetros? | Porcentaje de frames con estimación y tiempos de extracción | Disponibilidad no equivale a exactitud ni identidad correcta |

Ejecutar `uv run --no-sync talkingfacekit graficar resultado.json` genera un reporte HTML offline,
CSV y JSON numérico. Acepta resultados de rendimiento, análisis individual, benchmark evaluado o
resumen de extracción FLAME. También acepta varias rutas para comparar experimentos en secciones
separadas. No vuelve a abrir videos ni modelos, no necesita acceso a las fuentes y no verifica que
los videos actuales coincidan con sus hashes: describe exactamente los datos guardados.

Los cocientes se recalculan desde tiempos y duraciones; las métricas de calidad se recalculan desde
las etiquetas y predicciones guardadas, en vez de confiar en porcentajes anteriores. La agregación
de calidad es micro por duración, no un promedio de porcentajes por video. F1 = 2 TP / (2 TP + FP + FN).
Un denominador cero se muestra como N/D, no como 0 ni 100 %. Los valores desconocidos quedan vacíos
en CSV y como `null` en JSON; una selección vacía medida sí vale cero.

El botón de cámara de cada gráfico descarga un SVG para el informe. Conservar también CSV/JSON
para recalcular tablas o crear figuras con otro estilo. Para una tabla mínima del informe, incluir
equipo, configuración, fuentes/ventanas, repeticiones, s/min, rango observado, cantidad de fallos y
porcentaje conservado. Agregar precisión/recall/F1 sólo si hubo evaluación humana.

## Protocolo reproducible

1. Preparar modelos locales y el entorno con los extras necesarios. Habilitar
   `DEEPTALK_ASD_OFFLINE=1` para que una descarga no contamine las mediciones.
2. Elegir material representativo: resolución, FPS, una o varias personas, cambios de plano y voz
   fuera de cuadro. Conservar nombres y hashes del material. Cerrar otras cargas pesadas y registrar
   si el equipo está conectado a corriente y su modo de energía en las notas del experimento.
3. Fijar el pipeline: ASD estructural, ASD + visual o ASD + SyncNet + visual. Comparar configuraciones
   en archivos de resultados separados. La extracción SMIRK/FLAME requiere otro experimento.
4. Medir muestras de 60 segundos con al menos tres pasadas. Repetir en otra zona con
   `--start-seconds`; evitar inferir el comportamiento de todo el dataset solamente desde sus inicios.
5. Contrastar muestras de 30 y 120 segundos y algunos videos completos con `--full-video`.
   Esto permite observar cuánto pesa la carga por archivo y si la extrapolación del minuto representa
   videos largos. Una carpeta con muchos videos cortos tiene otro costo por minuto.
6. Conservar JSON, CSV y las notas de la máquina junto al informe. Los outputs permanecen bajo
   `reports/`, ignorados por Git. El código y el protocolo sí se versionan.

Los comandos y las opciones están en la [sección de tiempos del README](../README.md#medir-tiempos-para-el-informe).
Para un video completo sin repetir trabajo tres veces, usar `--full-video --repetitions 1`.
El comando procesa cada video en orden antes de comenzar la siguiente pasada; no introduce procesos
paralelos ni modifica el mecanismo de carga de modelos.

## Qué reportar

| Dato | Interpretación |
| --- | --- |
| Equipo y versiones | CPU, cantidad de CPUs lógicas, SO, Python, paquetes y revisión de código del JSON |
| Configuración | Etapas habilitadas y políticas exactas; resolución/FPS de cada fuente |
| Tamaño del ensayo | Videos únicos, segundos analizados por intento y número de repeticiones |
| Tiempo por video | `processing_seconds`: inspección + análisis; no incluye guardar resultados ni HTML |
| Tiempo por etapa | ASD, SyncNet y filtro visual; ASD agrupa preparación, carga e inferencia |
| Inicialización compartida | `runner_initialization_seconds`, una vez por corrida; no sumarla por video |
| Segundos por minuto | `60 × suma(processing_seconds) / suma(media_seconds)` |
| RTF | Tiempo de procesamiento dividido por duración analizada; 2 significa dos veces tiempo real |
| Variabilidad | Tasas individuales, mediana, mínimo, máximo y desviación muestral; no son intervalos de confianza |
| Errores y cobertura | Intentos fallidos y fuentes con cobertura A/V incompleta; quedan fuera de la proyección |

La duración analizada es el tramo continuo cubierto por las ventanas ASD sobre la línea temporal
fuente. Cuenta también las ventanas sin scores/rostros y el material descartado. Los segundos
seleccionados se registran aparte: dividir por ellos mediría otra cosa y fallaría si no se selecciona
ningún intervalo. No usar los FPS nominales ni la duración del contenedor como duración observada.

El costo por minuto agregado se calcula como cociente de sumas, no como promedio simple de tasas
de videos de distinta longitud. `first_pass` y `repeat` se resumen por separado: las repeticiones
reutilizan proceso y SyncNet, pero DeepTalk se construye en cada intento. No hay purga de cachés ni
garantía de arranque frío. Para estudiar procesos nuevos, ejecutar el comando varias veces con
`--repetitions 1`, en archivos diferentes.

## Estimar una carpeta

Si la tasa medida es `S` segundos por minuto y hay `M` minutos de material:

```text
tiempo de procesamiento aproximado en horas = S × M / 3600
presupuesto total ≈ inicialización compartida + procesamiento + guardado/rendering necesarios
```

`--estimate-minutes M` guarda la primera parte de la proyección en ambos resúmenes. La extrapolación
asume la misma máquina, políticas, mezcla de escenas y distribución de tamaños/duraciones. No debe
presentarse como duración garantizada. En particular SyncNet procesa candidatos, por lo que conviene
comparar también `synchronization_candidate_seconds`. El costo de exportar parámetros o meshes no
puede deducirse de una medición que sólo ejecutó selección.

## Registros e interrupciones

Se guardan checkpoints JSON y CSV después de cada intento, antes del callback de progreso. Cada
archivo se publica atómicamente; ambos archivos no forman una transacción conjunta. Si una escritura
falla entre los dos, el JSON es el registro principal y el CSV puede contener el checkpoint anterior.
Los errores de entrada/modelo se registran y permiten seguir con el siguiente video. Errores de
configuración compartida, escritura y callbacks se propagan. Ctrl+C marca la corrida como interrumpida
y conserva los intentos completados; el intento interrumpido no se cuenta como medición completa.
Una terminación forzada puede dejar el último checkpoint con estado `running`.

Los hashes fuente se calculan al finalizar todas las inferencias, para que ese recorrido adicional
del archivo no caliente una medición posterior. `hashing_seconds` registra ese costo por separado;
una interrupción puede dejar hashes pendientes. No hay carga automática ni reanudación de corridas.
`run_wall_seconds` empieza al entrar a la función y termina antes de publicar el último checkpoint:
incluye preparación de registros, intentos, checkpoints anteriores, callbacks y hashing, pero no el
arranque de Python/uv, la escritura final ni reportes HTML externos.
