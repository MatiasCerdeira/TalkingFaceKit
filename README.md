# TalkingFaceKit

TalkingFaceKit es una biblioteca modular en Python para analizar videos y localizar intervalos útiles
para datasets de personas hablando. La siguiente etapa integra parámetros de animación facial
compatibles con FLAME sobre los segmentos seleccionados.

## Qué correr

Preparar una vez el entorno para análisis y gráficos:

```bash
uv sync --extra active-speaker-deeptalk --extra rendering --inexact
```

Con los modelos de DeepTalk preparados según la sección del adapter:

| Quiero… | Comando |
| --- | --- |
| Analizar un video completo | `uv run --no-sync talkingfacekit analizar video.mp4` |
| Analizar una carpeta completa | `uv run --no-sync talkingfacekit analizar data/eval/videos` |
| Medir velocidad con muestras y repeticiones | `uv run --no-sync talkingfacekit medir data/eval/videos` |
| Evaluar contra anotaciones humanas | `uv run --no-sync talkingfacekit evaluar data/eval/videos` |
| Graficar resultados guardados | `uv run --no-sync talkingfacekit graficar reports/mi-corrida` |
| Extraer FLAME de la selección guardada | `uv run --no-sync talkingfacekit extraer-flame reports/mi-analisis` |

`analizar` procesa una vez hasta EOF y guarda evidencia JSON, HTML diagnóstico por video, tiempos
y gráficos. `medir` usa la misma selección y, por defecto, muestras de hasta 60 segundos con tres
pasadas. Aceptan video o carpeta. La consola indica la carpeta nueva de salida bajo `reports/`;
`--salida reports/experimento-01` permite elegir una carpeta nueva o vacía. No se reemplazan corridas.

La configuración compartida está en [`talkingfacekit.toml`](talkingfacekit.toml): ASD + filtro visual
por defecto, sin SyncNet. Allí se cambian recursividad, duración de muestra, repeticiones, modelos y
políticas. `--config otro.toml` permite otro experimento; las rutas de modelos se resuelven desde
el TOML. Las claves desconocidas o inválidas fallan antes de cargar modelos. Los comandos técnicos
anteriores siguen disponibles directamente y en `talkingfacekit avanzado --help`.
También sigue disponible `uv run --no-sync python -m talkingfacekit`.

`evaluar` usa `benchmark/manifest.json`; `--anotaciones ruta` permite otro manifiesto, JSON simple
o carpeta de etiquetas revisadas. Procesa sólo las ventanas anotadas de las fuentes elegidas,
verifica sus hashes y no modifica etiquetas. Fuentes sin anotaciones y nombres sin coincidencia
quedan registrados; no se consideran ejemplos negativos.

Cada `graficos/` contiene **`index.html`, `metrics.csv` y `metrics.json`**. El HTML funciona sin
conexión, incluye tabla y gráficos interactivos y permite descargar cada figura como SVG con el
botón de cámara ([opciones de exportación de Plotly](https://plotly.com/python/configuration-options/#customizing-modebar-download-plot-button)).
Para comparar varios resultados sin volver a ejecutar modelos:

```bash
uv run --no-sync talkingfacekit graficar reports/a/performance.json reports/b/performance.json
```

Cada archivo y pasada conserva su resumen. Hay gráficos de costo por minuto y etapa, tiempo frente
a duración, porcentaje conservado y distribución de segmentos. Los motivos de descarte aparecen
cuando están registrados. Precisión, recall y F1 sólo se calculan con anotaciones humanas;
conservar más material no implica mayor precisión. Ver el [protocolo de métricas](docs/performance.md).

`extraer-flame` requiere los extras y modelos SMIRK descritos más abajo. Reutiliza un encoder para
los intervalos seleccionados guardados y verifica los hashes de los videos. Guarda un NPZ por
intervalo y métricas/gráficos de tiempos y disponibilidad por frame. Una selección vacía no carga
modelos. SMIRK estima un rostro por imagen y no impone la identidad seleccionada en escenas con
varias personas; disponibilidad de parámetros no mide exactitud geométrica.

`extraer-flame` sirve para medir tiempos y disponibilidad sobre un análisis ya guardado; no arma
un dataset. Escribe un `NNNN-nombre.npz` suelto por intervalo y un resumen `flame.json`, sin
`clip.mp4` ni `segment.json`, y no aplica la validación de fuente e intervalo de
`export_segments`. Para obtener clips enlazados con sus parámetros usar
[`export_segments` o `build_dataset`](#exportar-segmentos-con-sus-parámetros-flame).

## Dirección actual del proyecto

El objetivo principal ya no es asumir que cada entrada es un video de tipo *talking head*. La
biblioteca debe poder recibir videos arbitrarios y responder, sobre la línea temporal original:

- cuándo hay habla audible;
- qué rostros aparecen y cómo se mantienen sus identidades locales;
- qué rostro visible, si alguno, parece producir esa voz;
- qué intervalos cumplen criterios posteriores de orientación a cámara, calidad y sincronización;
- por qué un intervalo fue aceptado, rechazado o marcado como incierto.

El análisis de **un solo video** y su extensión a colecciones secuenciales ya generan resultados
estructurados y reportes inspeccionables. DeepTalk-ASD es el backend experimental para
detección/tracking de rostros, VAD y scores de hablante activo. Permanece detrás de una integración
y no se considera todavía una dependencia estable. TalkingFaceKit conserva los timestamps fuente,
traduce los outputs a contratos propios y decide la política de segmentos. La pose de InspireFace
y sus bounding boxes alimentan un filtro visual experimental opcional; MediaPipe conserva su flujo
de landmarks y mesh. SyncNet-v2 verifica sincronización A/V explícita como etapa opcional posterior
a los candidatos.

Prioridades acordadas el 1 de noviembre de 2026:

1. simplificar la API pública para video, carpeta, extracción facial y guardado/carga;
2. iniciar una integración de extracción de parámetros FLAME sobre un clip seleccionado;
3. medir y optimizar los costos dominantes de procesamiento;
4. consolidar recorridos compartidos y eliminar redundancias del código;
5. completar la evaluación y la carga de resultados persistidos.

Los landmarks y meshes MediaPipe existentes se conservan. SMIRK ya ofrece estimación experimental
de parámetros FLAME por frame y un decoder separado genera geometría FLAME2020 desde esos resultados.
La dirección y los criterios de aceptación están en [`PROJECT_DIRECTION.md`](PROJECT_DIRECTION.md).
El [plan del equipo](docs/team_tasks.md) distribuye tareas y entregables entre Juanita, Juan y Matias;
el [`roadmap`](docs/blueprint/roadmap.md) ordena las entregas.

> **Estado:** análisis de un video, colecciones secuenciales, benchmark, sincronía y filtro visual
> están disponibles como flujos experimentales. Mirada ocular y evaluación integral de calidad siguen
> pendientes, junto con validación geométrica para entrenamiento, carga de análisis guardados y
> reanudación automática.

## Integración experimental SMIRK

Está disponible una preparación experimental de entrada en
`talkingfacekit.integrations.smirk.iter_smirk_inputs`. Usa nuestro decoder por streaming y conserva
los índices y timestamps del video fuente. Reproduce la configuración MediaPipe en modo imagen y
el recorte de la demo SMIRK. Se puede inspeccionar esta preparación por separado del encoder.

Con MediaPipe, scikit-image y un modelo local Face Landmarker preparados:

```python
from contextlib import closing

from talkingfacekit import TalkingFaceSequence
from talkingfacekit.integrations.smirk import SmirkMissingFrame, iter_smirk_inputs

clip = TalkingFaceSequence.from_video("video.mp4").clip(20.0, 25.0)
with closing(iter_smirk_inputs(clip, landmarker_model="models/face_landmarker.task")) as inputs:
    for item in inputs:
        if isinstance(item, SmirkMissingFrame):
            print(item.frame_index, item.timestamp_seconds, item.reason)
            continue
        print(item.frame_index, item.timestamp_seconds, item.image.shape)
```

`image` es un array NumPy RGB `float32` con forma `(1, 3, 224, 224)` y valores entre 0 y 1, listo para
convertir a tensor en la frontera del encoder. `source_to_crop` conserva la transformación
de píxeles fuente al recorte. Si MediaPipe no devuelve landmarks, el iterador entrega un
`SmirkMissingFrame` con índice, timestamp y motivo `face_landmarks_unavailable`, y continúa.
La ausencia no distingue qué etapa interna de MediaPipe falló ni declara inválida la imagen para
otros estimadores. `closing` libera los recursos incluso si se interrumpe el bucle.

El extra `tracking-smirk` incluye MediaPipe, scikit-image, PyTorch, torchvision y timm:

```bash
uv sync --extra tracking-smirk --inexact
```

Las dependencias y modelos no se descargan al importar el módulo ni al construir el encoder.
Preparar explícitamente el [checkpoint oficial SMIRK_em1](https://drive.google.com/file/d/1T65uEd9dVLHgVw5KiUYL66NUee-MCzoE/view)
en `models/smirk/SMIRK_em1.pt` y el Face Landmarker en `models/face_landmarker.task`.
El SHA-256 del checkpoint oficial usado en la prueba local es
`26b234e3cc31a5de226bcba4321bb5d7343a2ad48234c028b57a1c2f8c2d22d0`.

Para estimar parámetros sobre un intervalo, reutilizando un encoder cargado una sola vez:

```python
from contextlib import closing

from talkingfacekit import TalkingFaceSequence
from talkingfacekit.integrations.smirk import SmirkEncoder, SmirkMissingFrame

clip = TalkingFaceSequence.from_video("data/eval/videos/Piers_Sellers_JSC_2016_interview.mp4").clip(
    20.0, 25.0
)
encoder = SmirkEncoder("models/smirk/SMIRK_em1.pt", device="cpu")

with closing(encoder.track(clip, landmarker_model="models/face_landmarker.task")) as predictions:
    for result in predictions:
        print(result.frame_index, result.timestamp_seconds)
        if isinstance(result, SmirkMissingFrame):
            print("Sin estimación:", result.reason)
            continue
        print(result.parameters.shape.shape)  # (300,)
        print(result.parameters.expression.shape)  # (50,)
        print(result.parameters.jaw_pose)  # axis-angle, radians
```

`FlameParameters`, en `talkingfacekit.flame`, contiene parámetros NumPy independientes del framework:
variante FLAME, forma, expresión y pose de cabeza/mandíbula. `SmirkParameterFrame` agrega identidad
del frame, párpados específicos de SMIRK, cámara ortográfica del recorte, transformación de imagen y
hash del checkpoint. Los ojos y el cuello no se reportan como estimados. Las salidas son crudas por
imagen, sin suavizado ni agregación de identidad; valores finitos no garantizan exactitud facial.

La carga usa `weights_only=True`, exige el estado completo del encoder y evita descargas adicionales
de ImageNet. El código adaptado conserva los nombres y operaciones del encoder oficial. CPU es la
referencia comprobada; `mps` y `cuda` son selecciones explícitas cuya compatibilidad queda por validar.
La geometría se evalúa por separado; todavía no hay método `reconstruct()` en la API de secuencias.
`track` devuelve un `SmirkParameterFrame` o un `SmirkMissingFrame` por cada frame
decodificado del intervalo. Cuando faltan landmarks, no ejecuta el encoder ni inventa parámetros;
continúa con el siguiente frame conservando los tiempos originales. Los errores de configuración,
decoder, detector, geometría del recorte o encoder se propagan.

Esta extracción no interpola huecos, modifica segmentos ni decide qué ventanas sirven para entrenar.
Un intervalo con todos sus frames sin detección devuelve todos sus registros de ausencia, sin
predicciones; quien consuma el resultado debe comprobar cuántas estimaciones obtuvo.

### Guardar y recuperar un intervalo FLAME

`extract` reúne las salidas compactas del intervalo en un `FlameResult` independiente del tracker.
Reutiliza `track` y el encoder cargado; no conserva imágenes ni tensores:

```python
from talkingfacekit.flame import FlameResult

result = encoder.extract(clip, landmarker_model="models/face_landmarker.task")
result.save("reports/smirk/piers-20-25.npz")

# No necesita el encoder, los modelos ni el video original.
loaded = FlameResult.load("reports/smirk/piers-20-25.npz")
print(loaded.frame_count, loaded.estimated_count)
print(loaded.shape.shape, loaded.expression.shape)  # (N, 300), (N, 50) para SMIRK
print(loaded.frame_indices[~loaded.estimated])
print(loaded.extras["smirk_camera"].shape)  # (N, 3)
```

El resultado conserva fuente y metadata, intervalo, hash del video, índices `int64`, PTS `float64`,
parámetros `float32`, máscara `estimated` y motivos de ausencia. Las filas sin estimación contienen
solo `NaN`, incluidos los datos adicionales; son marcadores de ausencia, no parámetros estimados.
La máscara indica disponibilidad, no calidad facial o aptitud para entrenamiento.

`extras` conserva `smirk_camera`, `smirk_eyelids` y `smirk_source_to_crop`, con sus significados en
`extra_conventions`. `provenance` registra backend, hashes de checkpoint y Face Landmarker,
revisión upstream, versiones de paquetes, dispositivo y configuración de preparación.
El video se lee para calcular SHA-256 durante `extract`, además de su decodificación; guardar y
cargar no vuelven a abrir los assets. La ruta fuente se registra absoluta, sin copiar el video.

El NPZ comprimido usa un esquema versionado, arrays numéricos y metadata JSON, sin pickle. La carga
valida dimensiones, dtypes, línea temporal y consistencia de las ausencias. El guardado crea los
directorios padre y completa el archivo antes de publicarlo. Para reemplazar un resultado existente
hay que pasar `overwrite=True`. Esta operación materializa los parámetros del intervalo completo;
para consumir resultados frame a frame sigue disponible `track`.

El [ejemplo ejecutable](examples/smirk_parameters.py) imprime parámetros, ausencias y un recuento final:

```bash
uv run --no-sync python examples/smirk_parameters.py \
  data/eval/videos/Piers_Sellers_JSC_2016_interview.mp4 --start 20 --end 25
```

Para guardar el intervalo con el mismo ejemplo, agregar
`--output reports/smirk/piers-20-25.npz`; `--overwrite` habilita su reemplazo explícito.

La prueba con modelos reales es opt-in y usa archivos locales, sin descargas:

```bash
TALKINGFACEKIT_SMIRK_CHECKPOINT=models/smirk/SMIRK_em1.pt \
TALKINGFACEKIT_SMIRK_LANDMARKER=models/face_landmarker.task \
TALKINGFACEKIT_SMIRK_VIDEO=data/eval/videos/Piers_Sellers_JSC_2016_interview.mp4 \
uv run --no-sync pytest tests/test_smirk_e2e.py -q
```

`TALKINGFACEKIT_SMIRK_DURATION_SECONDS=5` extiende la prueba de persistencia a cinco segundos;
la prueba del iterador por frame conserva su ventana corta de 0.1 s.

### Generar meshes FLAME2020 desde parámetros guardados

`FlameDecoder` carga el modelo local una vez y convierte un `FlameResult` en el `FaceMeshTrack`
existente. Funciona con NumPy en CPU, sin SMIRK, MediaPipe, Chumpy, SciPy ni PyTorch en ejecución:

```python
from talkingfacekit.flame import FlameResult
from talkingfacekit.integrations.flame import FlameDecoder
from talkingfacekit.rendering import render_face_mesh_html

result = FlameResult.load("reports/smirk/piers-20-25.npz")
decoder = FlameDecoder(
    "models/flame2020/generic_model.pkl",
    smirk_eyelids="models/smirk",
)
mesh = decoder.decode(result)
render_face_mesh_html(mesh, "reports/smirk/flame-mesh.html")
```

Preparar `generic_model.pkl` de la descarga oficial **FLAME2020**. Para los resultados SMIRK también
se necesitan `l_eyelid.npy` y `r_eyelid.npy` de la revisión upstream usada; se colocan localmente en
el directorio indicado por `smirk_eyelids`. En este workspace ya están preparados. Los assets no se
descargan ni distribuyen con la biblioteca. Usar el modelo genérico correcto: la estructura del
pickle no demuestra por sí sola su año o variante. La lectura reconoce el almacenamiento numérico
antiguo de Chumpy/CSC, sin ejecutar esos paquetes; los archivos deben venir de una fuente confiable.

El decoder acepta la base `flame-2020-generic`, hasta 300 coeficientes de forma y las expresiones
disponibles en el modelo. Conserva shape por frame, expresión y pose de cabeza/mandíbula; cuello y
rotación ocular se fijan neutrales explícitamente. Aplica los offsets de párpados SMIRK después de
la articulación, igual que la referencia. Omitir sus assets produce un error explícito. La cámara
del recorte y su transformación se conservan en los parámetros, sin alterar el mesh 3D.

La salida mantiene unidades/ejes nativos del asset, índices, PTS y máscara. Los frames sin estimación
contienen solo `NaN`. No hay cambios de versión, interpolación, suavizado o agregación de identidad.
`batch_size=32` limita los temporales numéricos; el mesh completo sí se materializa. Los hashes de
los assets y las suposiciones están en `decoder.provenance`; la topología identifica el modelo por
su hash. Este primer decoder no ofrece gradientes ni ejecución GPU.

Con el extra de rendering ya instalado, el ejemplo genera un HTML offline con controles de cámara
y reproducción. No vuelve a abrir el video ni ejecutar el encoder:

```bash
uv run --no-sync python examples/flame_mesh.py reports/smirk/piers-20-25.npz
```

El visor Plotly existente conserva los timestamps en los controles, pero reproduce con una duración
mediana por frame. Sirve para inspección geométrica breve; todavía no es una superposición con el
video ni una comprobación de sincronía A/V. El HTML materializa todos los frames y puede ser grande.

Para mostrar el video original junto al mesh, el mismo renderer acepta `source_video`:

```python
render_face_mesh_html(
    mesh,
    "reports/smirk/flame-comparison.html",
    source_video=result.source.path,
)
```

Este modo usa el reloj del video y los PTS del resultado para actualizar el mesh. Tiene reproducción,
pausa, una barra por frames y botones anterior/siguiente; las ausencias ocultan la superficie. Usa
`requestVideoFrameCallback` cuando el navegador lo ofrece, y su tiempo de reproducción como fallback.
No utiliza el FPS nominal ni el reloj de animación del visor 3D independiente. El render puede
demorarse si el navegador está ocupado: pausar y avanzar por frames permite inspección puntual.

La página referencia el video local sin copiarlo. Si el navegador no lo carga o se movió el archivo,
el botón **Elegir video local** permite seleccionar el mismo original sin subirlo a un servidor.
Por defecto se asume que tiempo del navegador y PTS fuente coinciden. Para un desplazamiento
conocido, `video_time_offset_seconds` declara la relación `PTS fuente = tiempo del video + offset`;
no se infiere ni corrige sincronía automáticamente. Los controles propios recorren desde el primer
PTS hasta el último del mesh. Esto compara lado a lado, sin proyectar geometría sobre el video.

En esta comparación se guardan los vértices como float32 binario y una sola conectividad, además
de Plotly embebido. Todos los frames siguen materializados, pero se evita duplicar triángulos y
serializar cada coordenada como texto por frame. Con el ejemplo:

```bash
uv run --no-sync python examples/flame_mesh.py reports/smirk/piers-20-25.npz \
  --with-video --output reports/smirk/flame-comparison.html
```

La prueba con assets locales es opt-in:

```bash
TALKINGFACEKIT_FLAME_MODEL=models/flame2020/generic_model.pkl \
TALKINGFACEKIT_FLAME_RESULT=reports/smirk/piers-20-25.npz \
TALKINGFACEKIT_FLAME_SMIRK_EYELIDS=models/smirk \
uv run --no-sync pytest tests/test_flame_e2e.py -q
```

Ver alcance, evidencia y pendientes en la [nota de integración](docs/research/flame_integration.md).

### Ajustar GNM Head v3.0 desde los parámetros FLAME (experimental)

GNM es el modelo paramétrico de cabeza de Google (Apache-2.0). No trae un estimador desde imagen, y
su paquete oficial exige Python 3.12 y TensorFlow. Por eso TalkingFaceKit evalúa sus ecuaciones en
NumPy y **ajusta** GNM, frame por frame, a los 68 landmarks 3D de la reconstrucción FLAME/SMIRK que
ya existe. El ajuste combina una alineación rígida del cuello con mínimos cuadrados regularizados
sobre identidad y expresión. Es un *retargeting* de SMIRK/FLAME, no una estimación GNM
independiente.

Assets locales, fuera de Git y sin dependencias nuevas:

```bash
mkdir -p models/gnm
curl -L -o models/gnm/gnm_head.npz https://huggingface.co/google/gnm-v3/resolve/c01e90d298d82301f9fd18f54806be751775cb7c/v3_0/gnm_head.npz
curl -L -o models/gnm/head_sparse_68.txt https://raw.githubusercontent.com/google/GNM/981a191ac4ecfca5ccf18fb9ce2dc90671af4c98/gnm/shape/data/landmarks/head_sparse_68.txt
curl -L -o models/smirk/landmark_embedding.npy https://raw.githubusercontent.com/georgeretsi/smirk/c7de404c4389f073906a6db1adabf62efcea3f35/assets/landmark_embedding.npy
```

Los SHA-256 esperados son `61d78bbf…ce3747eb` (`gnm_head.npz`, 53 328 601 bytes),
`d8b6066a…a22219d0` (`head_sparse_68.txt`) y `8095348e…6d667954` (`landmark_embedding.npy`). Los
dos archivos GNM son Apache-2.0. El embedding es el de DECA y tiene licencia MPI, solo para
investigación no comercial: no se redistribuye.

```python
from talkingfacekit.flame import FlameResult
from talkingfacekit.integrations.flame import FlameDecoder
from talkingfacekit.integrations.gnm import GnmHead

flame = FlameDecoder(
    "models/flame2020/generic_model.pkl",
    smirk_eyelids="models/smirk",
    landmark_embedding="models/smirk/landmark_embedding.npy",
)
gnm = GnmHead("models/gnm/gnm_head.npz", landmarks="models/gnm/head_sparse_68.txt")
result = FlameResult.load("reports/smirk/piers-20-25.npz")
fitted = gnm.fit(result, flame.landmarks(flame.decode(result)))
fitted.save("reports/gnm/piers-20-25-gnm.npz")
mesh = gnm.decode(FlameResult.load("reports/gnm/piers-20-25-gnm.npz"))
```

El resultado es el mismo `FlameResult` con extras `gnm_*` agregados:

- `gnm_identity (N, 253)`, `gnm_expression (N, 383)` y `gnm_rotations (N, 4, 3)` (cuello, cabeza
  y ojos, en radianes).
- `gnm_translation (N, 3)` en metros y `gnm_landmark_rmse (N, 1)`.
- El provenance `gnm_*`: hashes, revisión y configuración del ajuste.

Se guarda y carga con el mismo NPZ, y `gnm.decode` produce el `FaceMeshTrack` de 17 821 vértices
para `render_face_mesh_html`. El ejemplo hace todo el recorrido: ajusta, guarda, recarga y genera
el HTML, opcionalmente junto al video.

```bash
uv run --no-sync python examples/gnm_mesh.py reports/smirk/piers-20-25.npz \
  --output reports/gnm/piers-20-25-gnm.npz --html reports/gnm/piers-20-25-gnm.html --with-video
```

Para incluir GNM al exportar un dataset, alcanza con componer el extractor existente (cada
`flame.npz` queda con sus extras `gnm_*`):

```python
def extract_with_gnm(sequence):
    result = encoder.extract(sequence)  # SmirkEncoder
    return gnm.fit(result, flame.landmarks(flame.decode(result)))


exports = export_segments(segments, "outputs/dataset", extract_flame=extract_with_gnm)
```

Limitaciones:

- Hereda los errores de SMIRK y la expresividad de FLAME.
- Las regiones sin landmarks siguen el prior de GNM.
- Mirada, articulación `head`, lengua y dientes no se estiman: quedan neutrales.
- La identidad se estima por frame, sin suavizado ni interpolación.
- El RMSE mide acuerdo con FLAME, no exactitud. Con 636 coeficientes y 204 ecuaciones, refleja
  sobre todo la regularización.
- El HTML de 150 frames con video pesa 49 MB.

`regularization=3.0` (el default) es el menor valor probado que mantiene todos los coeficientes de
Piers 20–25 s dentro del rango típico de GNM (±3). Con él, el RMSE mediano frente a FLAME es
2,74 mm. Valores menores siguen mejor la boca, a costa de coeficientes fuera de ese rango. La
paridad del forward con `gnm_numpy` oficial da una diferencia máxima de 1,2e-7 m. Ver la
[evidencia](docs/research/flame_integration.md#extensión-gnm-head-v30-28-de-noviembre-de-2026).

La prueba real es opt-in:

```bash
TALKINGFACEKIT_GNM_MODEL=models/gnm/gnm_head.npz \
TALKINGFACEKIT_GNM_LANDMARKS=models/gnm/head_sparse_68.txt \
TALKINGFACEKIT_FLAME_LANDMARK_EMBEDDING=models/smirk/landmark_embedding.npy \
TALKINGFACEKIT_FLAME_MODEL=models/flame2020/generic_model.pkl \
TALKINGFACEKIT_FLAME_RESULT=reports/smirk/piers-20-25.npz \
TALKINGFACEKIT_FLAME_SMIRK_EYELIDS=models/smirk \
uv run --no-sync pytest tests/test_gnm_e2e.py -q
```

## Preprocesar desde Python

Instalar el extra de análisis con `uv sync --extra active-speaker-deeptalk`. El backend continúa
siendo experimental; sus pesos se resuelven al ejecutar el análisis, nunca al importar el paquete.
Para una demo offline, preparar los modelos de antemano según la sección DeepTalk y usar
`DEEPTALK_ASD_OFFLINE=1`.

```python
from talkingfacekit import AnalysisConfig, TalkingFaceSequence, VisualPolicy

sequence = TalkingFaceSequence.from_video("conversation.mp4")
result = sequence.analyze(AnalysisConfig(visual_policy=VisualPolicy()))

for segment in result.selected_segments:
    print(segment.start_seconds, segment.end_seconds, segment.reason_codes)
    clip = segment.to_sequence()
    clip.export_clip(f"clips/{segment.start_seconds:.3f}-{segment.end_seconds:.3f}.mp4")

result.save("reports/conversation.json")
result.render_report("reports/conversation.html")  # reutiliza la misma inferencia
```

`from_video` inspecciona metadata; `analyze` ejecuta los modelos. Devuelve `VideoAnalysisResult`,
con la fuente y sus límites, `active_speaker`, `synchronization`, `visual_filter`, `timings` y
`selected_segments`. `segments` conserva las decisiones finales sobre los runs estructurales;
los descartes preliminares de voz/rostros siguen en `active_speaker.preliminary_segments`.
Los tiempos siempre corresponden al video original. La secuencia no se modifica y los resultados
no contienen frames ni objetos de los frameworks. Sin configuración se ejecuta la selección
estructural; el filtro visual y SyncNet son explícitos.

`export_clip` requiere una secuencia con final definido, decodifica el intervalo semiabierto y
recodifica video H.264 y, cuando existe, audio AAC mediante PyAV. El MP4 usa un origen común para
ambas pistas: el tiempo de salida es el timestamp fuente menos `start_seconds`. Se conservan la
rotación de visualización y el sample aspect ratio de la fuente. Como H.264 `yuv420p` exige
dimensiones pares, un ancho o alto impar recibe una columna o fila replicada a la derecha o abajo,
sin desplazar las coordenadas de los píxeles originales. El archivo de destino debe terminar en
`.mp4`, no se sobrescribe por defecto y se publica sólo después de una codificación completa. Para varios segmentos alcanza con el bucle sobre `selected_segments`; no hay
un segundo pipeline batch. SMIRK/FLAME puede seguir trabajando sobre `segment.to_sequence()` y sus
timestamps fuente. Si se procesa en cambio el MP4 exportado, sus timestamps son relativos al clip
y se convierten nuevamente a tiempo fuente sumando `segment.start_seconds`. La exportación conserva
el sample aspect ratio; si el intervalo no contiene muestras de una pista de audio existente,
produce un MP4 sólo con video. Los layouts PCM genéricos de uno o dos canales se representan como
mono o estéreo para que AAC pueda codificarlos.

Para una prueba manual reproducible sobre un video y modelos locales ya preparados:

```bash
DEEPTALK_ASD_OFFLINE=1 uv run python examples/export_selected_clips.py \
  data/eval/videos/video.mp4 reports/exported-clips
```

El comando imprime `inicio-fin -> archivo` para comparar cada corte con el original. Agregar
`--syncnet-model models/syncnet_v2.model` habilita la verificación opcional existente; `--overwrite`
permite repetir deliberadamente la exportación. No descarga modelos ni datos desde el ejemplo.

### Exportar segmentos con sus parámetros FLAME

`talkingfacekit.dataset.export_segments` vincula en una carpeta por segmento el clip, los
parámetros y su metadata. Reutiliza `export_clip`, el extractor indicado y `FlameResult.save`:

```python
from talkingfacekit.dataset import export_segments
from talkingfacekit.integrations.smirk import SmirkEncoder

encoder = SmirkEncoder("models/smirk/SMIRK_em1.pt")  # se carga una sola vez
exports = export_segments(
    result.selected_segments,
    "dataset/conversation",
    extract_flame=lambda sequence: encoder.extract(
        sequence, landmarker_model="models/face_landmarker.task"
    ),
)
for item in exports:
    print(item.directory, item.error)
```

Cada segmento produce `segment_001/clip.mp4`, `flame.npz` y, al final, `segment.json`. SMIRK se
ejecuta sobre `segment.to_sequence()`, es decir sobre el video original y su timeline, no sobre el
MP4 recodificado; ambos cubren los mismos frames decodificados. `segment.json` registra fuente y
SHA-256, intervalo, `face_id`, estado, motivos, rutas relativas, cantidad de frames estimados y
`clip.source_time_offset_seconds`: el tiempo `t` del clip corresponde al PTS fuente
`t + source_time_offset_seconds`. Ese mismo valor es el `video_time_offset_seconds` del visor
comparativo.

Un error en un segmento queda en `item.error` (etapa, tipo y mensaje), se eliminan sus archivos
parciales y continúan los siguientes. Si ya existe alguna salida, la llamada falla antes de
procesar el primer segmento, salvo con `overwrite=True`. El resultado del extractor debe describir
exactamente la misma fuente e intervalo. La identidad del rostro no se verifica en esta etapa:
la selección ya rechaza intervalos con más de un rostro visible.

Al sobrescribir, se retira el `segment.json` anterior antes de reemplazar archivos y se vuelve a
publicar sólo al completar todas las salidas. Si el proceso termina abruptamente, pueden quedar
archivos parciales; un segmento sin `segment.json` debe considerarse incompleto.

Para una carpeta, `build_dataset` combina `TalkingFaceCollection.analyze` y `export_segments`:

```python
from talkingfacekit import AnalysisConfig, TalkingFaceCollection, VisualPolicy
from talkingfacekit.dataset import build_dataset

videos = build_dataset(
    TalkingFaceCollection.from_folder("data/raw"),
    "dataset",
    extract_flame=lambda sequence: encoder.extract(
        sequence, landmarker_model="models/face_landmarker.task"
    ),
    config=AnalysisConfig(visual_policy=VisualPolicy()),
)
```

Cada video se exporta apenas termina su análisis, así que una interrupción conserva los videos
completos. La salida queda como `analysis/` (los JSON de la colección), una carpeta
`NNNN-nombre/segment_NNN/` por video y `dataset.json`, que se reescribe atómicamente después de
cada video. Ese índice lista fuente, análisis, segmentos con su metadata y errores por video
(inspección o análisis) y por segmento (etapa, tipo y mensaje), con rutas relativas a la raíz. Un
error no detiene los videos ni segmentos siguientes. Si ya existe `dataset.json` o la carpeta de
algún video, falla antes de cargar modelos, salvo con `overwrite=True`; en ese caso, archivos de
corridas anteriores que no se reescriben quedan en disco pero fuera de `dataset.json`.

El [ejemplo ejecutable](examples/build_dataset.py) recorre un video completo: carga SMIRK, analiza
con el filtro visual, exporta los segmentos e imprime frames estimados o el error de cada uno.
`--render` agrega `comparison.html` por segmento, con la malla FLAME2020 junto a su clip y el
offset temporal ya aplicado. Requiere los extras `active-speaker-deeptalk`, `tracking-smirk` y,
para `--render`, `rendering`, además de los modelos locales:

```bash
DEEPTALK_ASD_OFFLINE=1 uv run python examples/build_dataset.py \
  data/eval/videos/video.mp4 reports/dataset/video --render
```

`--start` y `--end` limitan el análisis a un intervalo de la fuente; `--syncnet-model` habilita la
verificación A/V opcional. La salida debe estar vacía salvo con `--overwrite`; si una corrida
anterior dejó más carpetas de segmentos, el ejemplo las informa sin borrarlas.

La prueba con modelos reales es opt-in y exige que el intervalo tenga al menos un segmento
seleccionado:

```bash
DEEPTALK_ASD_OFFLINE=1 \
TALKINGFACEKIT_DATASET_VIDEO=data/eval/videos/video.mp4 \
TALKINGFACEKIT_SMIRK_CHECKPOINT=models/smirk/SMIRK_em1.pt \
TALKINGFACEKIT_SMIRK_LANDMARKER=models/face_landmarker.task \
uv run pytest tests/test_dataset_e2e.py -q
```

`TALKINGFACEKIT_DATASET_START_SECONDS` y `TALKINGFACEKIT_DATASET_END_SECONDS` acotan el análisis.

Para una carpeta, sin manifiestos ni anotaciones humanas:

```python
from talkingfacekit import TalkingFaceCollection

collection = TalkingFaceCollection.from_folder("data/raw", recursive=False)
report = collection.analyze(output_dir="reports/collection")

for video in report.results:
    print(video.source.path, len(video.selected_segments))

for failure in report.failures:
    print(failure.path, failure.error_type, failure.message)

for segment in report.selected_segments:
    print(segment.source.path, segment.start_seconds, segment.end_seconds)
```

La colección contiene rutas absolutas, ordenadas por nombre relativo, y no abre los videos al
descubrirlos. Reconoce extensiones de video comunes sin distinguir mayúsculas. La inspección ocurre
por archivo al analizarlo, de modo que uno corrupto queda como error individual. Para elegir rutas
manualmente se puede usar `TalkingFaceCollection.from_videos([...])`, que conserva el orden dado.
Una carpeta vacía produce una colección vacía y no carga modelos.

El procesamiento es secuencial. `on_error="continue"` registra errores de inspección/modelos y
continúa; `on_error="raise"` registra y propaga el primero. Una selección vacía es un resultado
exitoso. `on_progress` recibe un `CollectionProgress` después de cada resultado/error y su guardado;
la capa de colección no configura logging ni imprime. El backend experimental puede emitir logs y
mensajes del SDK durante su inicialización. Los errores de configuración, escritura y callbacks,
así como `KeyboardInterrupt`, se propagan.

Con `output_dir` se guarda un JSON completo por éxito y se actualiza atómicamente `collection.json`
después de cada archivo, incluidos los fallidos. Los resultados completados permanecen disponibles
si una corrida se interrumpe. Los nombres llevan un índice para evitar colisiones entre videos
homónimos. Los archivos existentes requieren `overwrite=True`; no hay caché ni reanudación
automática. El guardado lee la fuente para registrar SHA-256 y conserva el esquema JSON v1 de la CLI.
`render_report` genera HTML que referencia el video original; no exporta clips físicos
automáticamente.

Todas las entradas usan el mismo `AnalysisConfig`. Para verificar sincronización, instalar también
`synchronization-syncnet` y proporcionar `syncnet_model=Path("models/syncnet_v2.model")` con el
checkpoint oficial descrito más abajo. `synchronization_policy` permite cambiar sus umbrales y
`candidate_policy` los estructurales. `VideoAnalyzer(config)` permite reutilizar el verificador de
SyncNet al analizar manualmente varias secuencias. Cada video mantiene su propio estado DeepTalk.

El [ejemplo ejecutable](examples/preprocess_folder.py) incluye progreso, errores y HTML por video.
Los comandos existentes `analyze-video` y `evaluate-benchmark` delegan en la misma operación pública.

Para la demo está [`examples/demo_preprocessing.py`](examples/demo_preprocessing.py): carga todos
los videos de `data/eval/videos` y llama a `collection.evaluate(...)` sobre las **ventanas con
anotación humana** de `benchmark/annotations`. Habilita filtro visual y SyncNet y guarda
`reports/demo/demo.json` y `reports/demo/demo.html`, el comparador existente con selector de video,
bandas humano/librería, precisión, recall y motivos. Con ambos extras y los modelos locales, ejecutar
`DEEPTALK_ASD_OFFLINE=1 uv run python examples/demo_preprocessing.py` desde el repositorio.

`evaluate` devuelve `EvaluationResult`: `cases` conserva referencias humanas y `VideoAnalysisResult`,
`metrics` agrega por duración y `selected_segments` devuelve una tupla de `TalkingFaceSegment` lista
para seguir trabajando. `save` guarda esos candidatos (fuente, inicio, fin, identidad y razones) y
los datos de evaluación en JSON; `render_benchmark_report` es una vista opcional de ese archivo, sin
inferencia adicional. La evaluación no exporta clips físicos automáticamente. Las fuentes sin
anotaciones aparecen en
`unannotated_videos`, y las anotaciones fuera de la colección en `unmatched_annotation_files`;
ninguna se cuenta como un caso negativo. `video_aliases` permite mapear nombres explícitamente sin
editar etiquetas. Para un manifiesto aprobado se puede llamar directamente
`evaluate_benchmark("benchmark/manifest.json", "data/eval/videos", config)` desde el paquete raíz;
verifica hashes y conserva el comportamiento estricto de la CLI.

El flujo habitual sin ground truth sigue siendo `collection.analyze()`. `evaluate` agrega la
comparación humana para esta demostración. Ver el [recorrido de la demo](docs/demo_friday.md).

## Funcionalidad actual

La primera versión inspecciona un archivo de video local y expone la metadata de su primer stream
de video:

- ancho y alto en píxeles;
- FPS promedio, cuando el archivo lo informa;
- duración en segundos, cuando el stream o el contenedor la informan;
- presencia de al menos un stream de audio.

```python
from talkingfacekit import TalkingFaceSequence

sequence = TalkingFaceSequence.from_video("video.webm")
source_metadata = sequence.source.metadata

print(sequence.source.path)
print(source_metadata.width)
print(source_metadata.height)
print(source_metadata.average_fps)
print(source_metadata.stream_duration_seconds)
print(source_metadata.has_audio)
```

Los FPS y la duración son `None` cuando el archivo no informa esos valores. `from_video` valida que
la ruta exista, que sea un archivo regular y que el contenedor tenga al menos un stream de video.
`VideoSource` separa explícitamente la identidad del archivo y la metadata del stream completo. Una
o más `TalkingFaceSequence` pueden compartir esa fuente y representar intervalos diferentes. La
clase ofrece la API principal, pero delega la inspección a la integración con PyAV; construir los
modelos directamente no abre archivos ni realiza otras operaciones de entrada/salida. Ninguno
conserva frames decodificados ni audio en memoria.

`VideoMetadata` exige dimensiones enteras positivas y presencia de audio booleana. Cuando los FPS
o la duración están disponibles, también deben ser valores finitos y positivos.

### Decodificar frames por streaming

La decodificación también está centralizada en la integración de video. `stream_video_frames`
abre el primer stream de video con PyAV y entrega un frame RGB por vez, sin materializar el video
completo en memoria:

```python
from talkingfacekit import stream_video_frames

for frame in stream_video_frames("portrait.webm", start_seconds=0.0, end_seconds=1.0):
    print(frame.frame_index)
    print(frame.timestamp_seconds)
    print(frame.rgb.shape)  # (alto, ancho, 3), RGB uint8
```

El intervalo es semiabierto: `[start_seconds, end_seconds)`. Los índices y timestamps provienen del
stream original; la función no usa los FPS para inventar tiempos. La integración conserva como
máximo el frame que está entregando en ese momento. Un consumidor puede retener explícitamente sus
arrays, pero hacerlo para muchos frames aumenta el uso de memoria.

`TalkingFaceSequence` usa las mismas reglas: el inicio debe ser finito y no negativo, y el final,
cuando existe, debe ser finito y posterior al inicio.

Un clip lógico reutiliza el mismo `VideoSource` sin decodificar ni copiar el video. Sus timestamps
permanecen sobre la línea temporal original, comienza sin tracks adjuntos y expone la duración de
su propio intervalo por separado de la duración informada por la fuente. La copia física sólo se
crea al llamar explícitamente a `export_clip`:

```python
sequence = TalkingFaceSequence.from_video("portrait.webm")
clip = sequence.clip(0.5, 1.5)

print(clip.source is sequence.source)  # True
print(clip.duration_seconds)  # 1.0
print(clip.source.metadata.stream_duration_seconds)  # duración informada del video completo
clip.export_clip("clips/portrait-0.5-1.5.mp4")
```

La fuente y los límites de una secuencia no se pueden reasignar después de construirla. Una
secuencia creada con `from_video` queda abierta hasta EOF (`end_seconds=None`): la duración
informada permanece como metadata y no se usa como si fuera un timestamp final exacto.

### Decodificar audio por streaming

`stream_audio_chunks` abre el primer stream de audio y entrega chunks sobre el mismo timeline de
fuente, sin cargar la pista completa:

```python
from talkingfacekit import stream_audio_chunks

for chunk in stream_audio_chunks("portrait.webm", start_seconds=0.5, end_seconds=1.5):
    print(chunk.start_sample_index)
    print(chunk.start_timestamp_seconds)
    print(chunk.samples.shape)  # (cantidad_de_samples, cantidad_de_canales)
    print(chunk.sample_rate_hz, chunk.channel_layout)
```

Cada buffer es C-contiguous, sample-major y `float32`. PCM entero se normaliza a full scale;
fuentes de punto flotante conservan su amplitud y no se recortan. La función no cambia sample rate,
no mezcla canales y recorta los chunks que cruzan los límites solicitados con precisión de sample.
Los índices continúan referidos al stream decodificado completo y los timestamps son PTS de fuente,
no valores calculados desde la duración del video.

### Adapter experimental DeepTalk-ASD

El primer adapter offline de hablante activo se instala mediante su extra opcional:

```bash
uv sync --extra active-speaker-deeptalk
```

El adapter prepara una sola secuencia para DeepTalk y copia observaciones de rostros —incluidos
bounding box, pose cruda `yaw/pitch/roll` en grados y score crudo de calidad—, intervalos VAD y
ventanas diagnósticas con los scores finales devueltos por el backend, sin convertirlos en
probabilidades ni decisiones finales de speaking o suitability visual:

```python
from talkingfacekit import TalkingFaceSequence
from talkingfacekit.integrations.deeptalk import analyze_sequence

sequence = TalkingFaceSequence.from_video("conversation.mp4")
result = analyze_sequence(sequence)

print(result.face_observations)
print(result.speech_intervals)
print(result.score_windows)
print(result.shot_boundaries)
print(result.preliminary_segments)
print(result.provenance)
print(result.audio_timeline_repairs)
print(result.issues)
```

Para probar distintos videos durante una demo sin editar código, la CLI imprime un resumen de
rostros, intervalos VAD y scores crudos por ventana:

```bash
uv run --extra active-speaker-deeptalk python -m talkingfacekit analyze-video \
  /ruta/al/video.mp4
```

También se puede limitar el análisis a un fragmento sobre la timeline original:

```bash
uv run --extra active-speaker-deeptalk python -m talkingfacekit analyze-video \
  /ruta/al/video.mp4 \
  --start-seconds 5 \
  --end-seconds 15
```

Para inspeccionarlo visualmente durante una demo, `--report` genera una página HTML sincronizada que
referencia el video original sin copiarlo ni recodificarlo:

```bash
uv run --extra active-speaker-deeptalk python -m talkingfacekit analyze-video \
  /ruta/al/video.mp4 \
  --report /ruta/al/reporte.html
```

Al abrir el HTML en el navegador, los boxes, IDs, pose, calidad, scores crudos, estado de voz,
cortes de plano y cursor de la timeline siguen el tiempo del reproductor. El rostro con mayor score
durante un intervalo de voz se marca como `top candidate`, nunca como probabilidad o decisión
final. Los ángulos se muestran en grados; `--visual-filter` aplica límites explícitos de
orientación, tamaño y encuadre. Q permanece como evidencia cruda sin umbral de aceptación. Hacer click en el gráfico mueve el video a ese instante. El archivo depende de que
el video original continúe en la misma ruta. El panel **Decisiones por segmento** distingue
decisiones `INSTANTÁNEO` y `FINAL`, muestra `CONSERVAR`, `DESCARTAR` o `REVISAR`, resume las razones
y métricas, y permite saltar al comienzo de cada región con un click. La banda inferior de la
timeline conserva la clasificación preliminar, incluidos los scores ASD negativos; una banda
separada justo encima muestra el candidate run final. Si el destino ya existe, la CLI crea
automáticamente un hermano numerado como `reporte-2.html`; `--overwrite` permite reemplazar
deliberadamente el nombre solicitado.

El resultado también contiene una primera clasificación conservadora por subintervalo:

- `rejected` cuando no hay habla, no se observa una cara, aparecen varias caras, cambia la
  identidad dentro de la ventana o el único rostro tiene score no positivo;
- `uncertain` cuando hay voz y un único rostro, pero DeepTalk no devolvió su score;
- `candidate` únicamente cuando hay voz, se observa una sola identidad y su score crudo es
  positivo.

Cada segmento incluye razones machine-readable, los IDs observados y el score sin modificar. Un
`candidate` preliminar no es todavía un clip aceptado. TalkingFaceKit detecta cortes de escena con
`AdaptiveDetector` de PySceneDetect usando sus valores por defecto. El detector recibe los mismos
frames ya decodificados y muestreados a 25 Hz para DeepTalk, sin abrir ni decodificar el video otra
vez, y compara cambios de color e intensidad en vez de limitarse a frames negros. El timestamp de
fuente queda en `shot_boundaries`; los intervalos preliminares se dividen allí y dos candidatos
nunca se unen a través del corte, aunque DeepTalk reutilice el mismo `face_id`.

Los candidatos adyacentes de la misma identidad dentro de un mismo plano se unen luego en
`candidate_runs` continuos. La política temporal también puede unir dos candidatos separados por un
hueco de hasta 1,25 segundos, pero solamente si el hueco contiene decisiones ASD no positivas o una
interrupción breve de VAD, se observa únicamente el mismo `face_id` con al menos 90% de cobertura,
no hay un hueco de detección mayor a 200 ms y no existe un corte de plano. Debe haber evidencia ASD
positiva inmediatamente antes y después: una región negativa al final no se agrega al run. Por eso
el límite funciona como una gracia de decisión offline, no como padding de silencio.

Los intervalos tolerados quedan explícitos en `bridged_gap_intervals`. La clasificación preliminar y
los scores crudos no se modifican; durante un puente el HTML puede mostrar simultáneamente el rechazo
ASD instantáneo y la conservación final por continuidad. El resumen mínimo/promedio/máximo del run
usa sólo los segmentos con score positivo, mientras los valores negativos siguen visibles en las
ventanas y segmentos preliminares.

Cada run mide duración, cobertura de detecciones a 25 Hz, mayor hueco sin rostro y score crudo
mínimo/promedio temporal/máximo de su evidencia positiva. La política estructural inicial exige al
menos 2 segundos, 90% de cobertura y ningún hueco visual mayor a 200 ms; un run que falla queda
preservado como `rejected` con razones explícitas. Estos valores son puntos de partida conservadores,
no thresholds calibrados.

Incluso un run que pasa esta etapa sigue sin ser un clip aceptado: faltan calibración del score,
pose, calidad visual y sincronización. La regla positiva sólo conserva candidatos para esas etapas;
no presenta `raw_score > 0` como garantía final. La CLI y el HTML muestran tanto el segmento
preliminar como el resultado estructural continuo para que la demo permita entender cada rechazo.

La primera ejecución adquiere los modelos faltantes mediante el model manager de DeepTalk. El
resumen es diagnóstico: muestra los valores LR-ASD sin convertirlos en probabilidades ni elegir un
hablante final. La CLI oculta los logs internos del backend para que esa salida sea fácil de leer.

El código de adaptación muestrea video a 25 Hz y convierte audio a mono PCM `int16` de 16 kHz dentro
del boundary experimental. Usa únicamente tiempo de medio relativo para alimentar el detector y
devuelve todos los timestamps sobre la timeline fuente. Desactiva las expiraciones por wall clock
del flujo offline, conserva sólo los frames visuales necesarios después de evaluar cada ventana y
reporta audio/video incompletos mediante `issues`. Los intervalos VAD conservan si DeepTalk los
confirmó, rechazó o si quedaron incompletos al llegar a EOF.

Antes del resampling, el adapter normaliza el audio sobre una grilla de samples anclada al intervalo
fuente. Los gaps de timestamps se rellenan con silencio y los samples solapados se recortan, siempre
por streaming. Cada corrección queda visible en `audio_timeline_repairs` con tipo, intervalo, sample
rate y cantidad de samples ajustados; `issues` incluye `audio_gap_filled` o
`audio_overlap_trimmed`. La cuantización menor a un milisegundo se trata como jitter de timestamps y
no genera una reparación.

TalkingFaceKit adquiere mediante el model manager público de DeepTalk solamente los cinco assets que
esta ruta usa: InspireFace, Silero VAD y los tres modelos LR-ASD. Los hashes del registry upstream se
verifican y los archivos quedan fuera del repositorio. El modelo de voiceprints no se adquiere y los
speaker embeddings se desactivan deliberadamente para que el fallo de linkage de `sherpa-onnx` en
macOS no cambie silenciosamente los scores. `result.provenance` registra esa capacidad como no
disponible.

Además de los tests sintéticos, esta ruta se validó en CPU con DeepTalk-ASD 0.3.1 y sus modelos
oficiales sobre un MP4 H.264/AAC de 10,6 segundos con una sola persona frontal. El smoke test obtuvo
una identidad estable y scores finitos; no evalúa todavía precisión, calibración ni escenas con
varias personas.

El test con modelos y video reales es explícitamente opt-in y se omite en la suite normal:

```bash
TALKINGFACEKIT_DEEPTALK_TEST_VIDEO=/ruta/al/video.mp4 \
  uv run --extra active-speaker-deeptalk pytest tests/test_deeptalk_e2e.py
```

### Filtrar pose útil, tamaño y encuadre

`--visual-filter` agrega una etapa experimental sin nuevos modelos ni dependencias. Reutiliza
pose y boxes de InspireFace sobre el video original. Sin el flag, la selección anterior se
conserva. Si se habilita SyncNet, el filtro visual trabaja después: nunca recupera intervalos
rechazados o inciertos por sincronía y sólo recorta dentro de candidatos que ya la pasaron.

```bash
uv run --extra active-speaker-deeptalk --extra synchronization-syncnet \
  python -m talkingfacekit analyze-video data/eval/videos/Piers_Sellers_JSC_2016_interview.mp4 \
  --start-seconds 0 --end-seconds 90 --syncnet-model models/syncnet_v2.model \
  --visual-filter --output reports/visual/piers.json --report reports/visual/piers.html
```

Los límites iniciales son experimentales y configurables; no están calibrados como garantías:

| Flag | Default | Qué mide |
| --- | ---: | --- |
| `--visual-maximum-yaw` | 70° | Giro lateral absoluto; admite vistas de tres cuartos |
| `--visual-maximum-pitch` | 40° | Inclinación vertical absoluta |
| `--visual-maximum-roll` | 45° | Inclinación hacia el hombro, independiente de frontalidad |
| `--visual-minimum-face-pixels` | 64 px | Lado menor del box en píxeles fuente |
| `--visual-minimum-face-width-fraction` | 0.04 | Ancho visible del rostro / ancho del video |
| `--visual-maximum-clipped-fraction` | 0.05 | Fracción del área del box fuera del cuadro |
| `--visual-maximum-bad-gap-seconds` | 0.20 s | Interrupción breve tolerable entre observaciones válidas |
| `--visual-minimum-duration-seconds` | 2 s | Duración mínima después de recortar |
| `--visual-minimum-observed-fraction` | 0.90 | Fracción de tiempo con box y pose medibles |
| `--visual-minimum-passing-fraction` | 0.90 | Fracción de tiempo dentro de todos los límites |

El criterio habitual admite vistas laterales moderadas: no exige cabeza frontal ni contacto
visual. Los ángulos se comparan por valor absoluto y los límites son inclusivos. El tamaño se mide antes
de redimensionar cualquier recorte de modelo. El encuadre usa la intersección del box con la
imagen; no representa visibilidad real de labios u ojos. `--visual-maximum-bad-gap-seconds 0`
desactiva los puentes. Los umbrales personalizados requieren `--visual-filter`.

Cada observación cubre como máximo un período de la grilla de 25 Hz, hasta la siguiente
observación si llega antes. La ausencia de evidencia se registra como `uncertain`, no se interpola
pose ni se considera frontal. Sólo se toleran interrupciones acotadas con evidencia válida a ambos
lados y respetando ambas fracciones mínimas. Los giros sostenidos dividen el candidato; los
fragmentos cortos se descartan. No se unen intervalos a través de cortes de plano o identidades.
Los fallos originales y los puentes tolerados quedan registrados por separado.

El JSON conserva `candidate_runs`, `synchronization`, `visual_filter` y `selected_intervals`.
El HTML muestra los límites, las métricas, las razones y los segundos seleccionados antes/después.
La banda superior adicional y las decisiones finales reflejan el filtro visual; el overlay Y/P/R
y las decisiones ASD originales siguen disponibles. **No mide mirada ocular, nitidez ni oclusión;
Q sigue siendo diagnóstico.**

Para evaluar sin cambiar las anotaciones:

```bash
uv run --extra active-speaker-deeptalk --extra synchronization-syncnet \
  python -m talkingfacekit evaluate-benchmark benchmark/manifest.json \
  --videos-dir data/eval/videos --syncnet-model models/syncnet_v2.model --visual-filter \
  --output reports/visual/benchmark-run01.json
uv run python -m talkingfacekit render-benchmark reports/visual/benchmark-run01.json \
  --videos-dir data/eval/videos --output reports/visual/comparison.html
```

La misma inferencia produce `predicted_before_visual_filter`, `metrics_before_visual_filter`
y `overall_before_visual_filter`, además de las predicciones y métricas posteriores. Como métrica
**secundaria**, `metrics_with_boundary_collar` y `overall_with_boundary_collar` no puntúan el tiempo
a ±`boundary_collar_seconds` (0.5 s) de cada borde humano, porque las anotaciones son a segundos
enteros. Los bordes son el inicio y el fin de cada tramo seleccionado después de unir tramos
contiguos, incluidos los que coinciden con el borde de la ventana; el collar se recorta a la ventana
y se excluye como `ignore`. Las métricas estrictas (`metrics`, `overall`) siguen siendo las
principales. El comparador
recalcula las métricas desde los intervalos guardados, muestra una banda **Antes visual**, los
límites y motivos de cada decisión. Los archivos antiguos siguen siendo legibles. Los valores
porcentuales evalúan utilidad temporal contra estas anotaciones, no exactitud angular o mirada.
La [evaluación y revisión del criterio](docs/research/visual_selection.md) conserva las corridas:
los límites estrictos iniciales (yaw 25°, pitch 20°, rostro 96px) bajaban el recall a 46.65%.
El criterio actual, que admite vistas de tres cuartos, recupera el recall de 95.09% de la selección
anterior y da 92.43% de precisión en los mismos cinco videos. Es una comprobación sobre material
ya inspeccionado, no una validación independiente. La configuración estricta sigue disponible
con `--visual-maximum-yaw 25 --visual-maximum-pitch 20 --visual-minimum-face-pixels 96
--visual-minimum-face-width-fraction 0.08`.

Desde Python, `talkingfacekit.visual.assess_visual_suitability` consume `VisualRegion` y
`VisualObservation` independientes del backend, junto con dimensiones fuente, frecuencia de las
observaciones y `VisualPolicy`. Devuelve `VisualResult` sin I/O ni inferencia y sin modificar las
observaciones del backend. Puede aplicarse a evidencia guardada sin volver a cargar modelos.

### Verificar sincronización de candidatos con SyncNet

La etapa opcional recibe los `candidate_runs` de DeepTalk. Reutiliza sus IDs y boxes: no vuelve a
detectar caras ni escenas. Lee ventanas acotadas del original con PyAV, prepara recortes BGR de
224×224 a 25 Hz y audio mono PCM de 16 kHz, y ejecuta el núcleo SyncNet-v2 en CPU. PyTorch se
instala únicamente con el extra; no se incorpora el pipeline completo `syncnet-python` ni su
dependencia incompatible de PySceneDetect.
Dentro de cada video, la verificación avanza una sola vez por cada stream y conserva únicamente
las ventanas y frames de borde necesarios, sin volver a decodificar el prefijo para cada candidato.

```bash
uv sync --extra active-speaker-deeptalk --extra synchronization-syncnet
mkdir -p models reports/syncnet
curl -fL https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model \
  -o models/syncnet_v2.model

uv run --extra active-speaker-deeptalk --extra synchronization-syncnet \
  python -m talkingfacekit analyze-video data/eval/videos/Entrevista_01.webm \
  --start-seconds 0 --end-seconds 38 --syncnet-model models/syncnet_v2.model \
  --report reports/syncnet/entrevista.html --output reports/syncnet/entrevista.json
```

El modelo oficial se valida por SHA-256 antes de cargar tensores con `weights_only=True`. No se
descarga automáticamente ni se guarda en Git. La atribución del código adaptado se conserva en
`THIRD_PARTY_NOTICES.md` y en la licencia incluida con el paquete.

Un offset **positivo** significa que el audio llega **tarde** respecto de la boca. Las mediciones
se expresan en segundos y tienen pasos de 40 ms; la confianza es una diferencia cruda de distancias,
no una probabilidad. Los defaults experimentales son tolerancia de ±80 ms **centrada en +80 ms**
y confianza mínima de 3.0: una ventana pasa si su offset está entre 0 y +160 ms. Se configuran con
`--sync-tolerance-ms`, `--sync-expected-offset-ms` y `--sync-minimum-confidence` (en el TOML,
`tolerance_seconds`, `expected_offset_seconds` y `minimum_confidence`). El centro de +80 ms es la
mediana de las 76 ventanas medibles de los 14 casos de ajuste del benchmark v2 y coincide con el
clip sin desplazar del experimento controlado; `--sync-expected-offset-ms 0` recupera la tolerancia
simétrica anterior (±80 ms alrededor de cero). El efecto sobre el benchmark está en
[el benchmark final](docs/research/benchmark_final.md). **El centro sólo cambia la selección: el clip
exportado conserva el audio original**, así que puede llegar con hasta 160 ms de audio tarde. El
rango buscado es de ±1 segundo (`--sync-maximum-offset-seconds`), reducido en ventanas cortas para
conservar al menos un segundo de evidencia común a todos los desplazamientos. Un óptimo en el borde
queda incierto.

Las ventanas particionan completamente cada candidato, con un máximo de 5 segundos y mínimo de
2 segundos para intentar medir. Nunca se unen a través de un corte ni otra identidad. Un desfase
confiable en cualquier ventana rechaza todo ese candidato. Sólo pasa sincronía cuando todas sus
ventanas son verificables y están dentro de la tolerancia; los casos cortos, discontinuos, débiles
o incompletos quedan inciertos y fuera de la selección automática. Pasar sincronía aún requiere
el filtro visual opcional descrito abajo. Ninguna de estas etapas certifica mirada ocular,
nitidez u oclusiones; no es una aceptación final para entrenamiento.

La salida conserva las decisiones estructurales y añade mediciones y decisiones de sincronía,
hash del modelo, política y tiempos. El HTML muestra la evidencia por ventana; no corrige ni
reescribe el video. Cuando los offsets confiables cambian entre ventanas, no publica un offset
global como si bastara desplazar toda la pista. No hay corrección automática en esta versión.

Para comparar contra las anotaciones humanas fijas:

```bash
uv run --extra active-speaker-deeptalk --extra synchronization-syncnet \
  python -m talkingfacekit evaluate-benchmark benchmark/manifest.json \
  --videos-dir data/eval/videos --syncnet-model models/syncnet_v2.model \
  --output reports/syncnet/benchmark-run01.json
uv run python -m talkingfacekit render-benchmark reports/syncnet/benchmark-run01.json \
  --videos-dir data/eval/videos --output reports/syncnet/comparison.html
```

Con el flag, las predicciones incluyen únicamente candidatos que pasaron sincronía. Sin el flag se
conserva la evaluación estructural anterior. `--verify-only` y `render-benchmark` no cargan modelos.
Los resultados antiguos siguen siendo legibles. La validación real, sus límites y los tiempos
observados se documentan en [el spike de SyncNet](docs/research/syncnet_verification.md).

La prueba diferencial con modelos reales es opt-in; requiere modelos de DeepTalk ya cacheados y un
video de habla clara. Comprueba la recuperación de adelantos y atrasos PCM conocidos respecto del
offset original del clip, sin afirmar que ese offset original sea exactamente cero:

```bash
TALKINGFACEKIT_SYNCNET_TEST_MODEL=models/syncnet_v2.model \
TALKINGFACEKIT_SYNCNET_TEST_VIDEO=data/eval/videos/Piers_Sellers_JSC_2016_interview.mp4 \
TALKINGFACEKIT_SYNCNET_TEST_START_SECONDS=20 \
uv run --extra active-speaker-deeptalk --extra synchronization-syncnet \
  pytest tests/test_syncnet_e2e.py
```

Los trackers consumen este stream compartido en lugar de abrir el video por su cuenta. Así, la
selección del stream, la conversión a RGB y las reglas de timestamps permanecen iguales para
MediaPipe y futuros backends como FLAME.

También está disponible un primer flujo vertical opcional de tracking facial con MediaPipe Face
Landmarker. MediaPipe se instala por separado porque no es necesario para inspeccionar metadata:

```bash
uv sync --extra tracking-mediapipe
```

Ambos backends pueden instalarse para usarlos en etapas diferentes del mismo proceso:

```bash
uv sync --extra active-speaker-deeptalk --extra tracking-mediapipe
```

DeepTalk declara `opencv-python` y MediaPipe declara `opencv-contrib-python`; el lock los fija en la
misma versión de OpenCV y la suite combinada verifica que `cv2`, DeepTalk y MediaPipe se importen en
el mismo entorno. Esta convivencia sigue siendo una restricción del packaging upstream y debe
revalidarse al actualizar cualquiera de los dos backends.

TalkingFaceKit no descarga ni incluye modelos. El usuario debe proporcionar un modelo compatible
de Face Landmarker en formato `.task`:

```python
from pathlib import Path

from talkingfacekit import TalkingFaceSequence
from talkingfacekit.tracking.mediapipe import MediaPipeFaceTracker

sequence = TalkingFaceSequence.from_video("portrait.webm")
tracker = MediaPipeFaceTracker(Path("models/face_landmarker.task"))

landmarks = sequence.track_landmarks(tracker, name="mediapipe")

print(landmarks.landmarks.shape)  # (cantidad_de_frames, 478, 3)
print(landmarks.detected)  # una máscara booleana por frame
print(sequence.landmark_tracks["mediapipe"] is landmarks)
```

El tracker procesa un solo rostro. Consume los frames RGB de la integración compartida, los envía a
MediaPipe y no conserva sus píxeles. El resultado sí se conserva: índices de frame, timestamps
originales en segundos, 478 puntos `(x, y, z)` en `float32` y una máscara que indica en qué frames
se detectó el rostro. Los frames sin detección permanecen en la línea temporal y contienen `NaN` en
sus landmarks.

Los resultados se guardan por nombre para permitir futuras comparaciones entre backends o
configuraciones. Un nombre existente no se sobrescribe salvo que se use `overwrite=True`. El
resultado se adjunta a la secuencia solamente cuando el tracking termina correctamente; un error no
deja estado parcial.

### Extraer los landmarks de un video completo

La biblioteca incluye una CLI para ejecutar el flujo real de punta a punta y conservar su resultado.
Primero hay que instalar el extra opcional, crear las carpetas locales ignoradas por Git y colocar un
modelo Face Landmarker compatible dentro de `models/`:

```powershell
uv sync --extra tracking-mediapipe
New-Item -ItemType Directory -Force models, outputs
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task" `
  -OutFile models/face_landmarker.task
```

Después se procesa el video completo:

```powershell
uv run python -m talkingfacekit extract-landmarks `
  tests/fixtures/example1.webm `
  --model models/face_landmarker.task `
  --output outputs/example1-landmarks.npz
```

Para procesar solamente un intervalo, se agregan límites sobre la línea temporal original:

```powershell
uv run python -m talkingfacekit extract-landmarks `
  tests/fixtures/example1.webm `
  --model models/face_landmarker.task `
  --output outputs/example1-clip-landmarks.npz `
  --start-seconds 0.5 `
  --end-seconds 1.5
```

El archivo comprimido conserva una entrada de landmarks por cada frame decodificado dentro del
intervalo, incluidos los frames sin detección. No conserva los píxeles RGB. Para comprobar y
resumir un resultado guardado:

```powershell
uv run python -m talkingfacekit inspect-landmarks outputs/example1-landmarks.npz
```

También se puede volver a cargar desde Python sin ejecutar MediaPipe otra vez:

```python
from talkingfacekit import load_landmark_track

track = load_landmark_track("outputs/example1-landmarks.npz")

print(track.landmarks.shape)
print(track.timestamps_seconds)
print(track.detected)
```

Los modelos y resultados se mantienen fuera de Git mediante `models/` y `outputs/`. La CLI no
descarga modelos automáticamente ni sobrescribe un archivo existente salvo que se agregue
`--overwrite`.

### Construir una superficie facial triangular

Un track de MediaPipe puede convertirse en una secuencia de meshes en memoria sin volver a
procesar el video. El ancho y el alto se proporcionan explícitamente porque son necesarios para
corregir la relación de aspecto de las coordenadas normalizadas:

```python
from talkingfacekit import build_mediapipe_face_mesh, load_landmark_track
from talkingfacekit.io.video import inspect_video_metadata

video_path = "tests/fixtures/example1.webm"
metadata = inspect_video_metadata(video_path)
landmarks = load_landmark_track("outputs/example1-landmarks.npz")

mesh = build_mediapipe_face_mesh(
    landmarks,
    image_width=metadata.width,
    image_height=metadata.height,
)

print(mesh.vertices.shape)  # (cantidad_de_frames, 468, 3)
print(mesh.triangles.shape)  # (852, 3)
```

Los vértices 0 a 467 forman la superficie triangular oficial de MediaPipe. Los diez landmarks de
iris quedan fuera porque MediaPipe los expone como contornos separados, no como parte de la piel
teselada. La conversión centra las coordenadas, orienta `y` hacia arriba y corrige `x` y `z` usando
`image_width / image_height`. El resultado conserva índices de frame, timestamps y detecciones,
pero sigue usando profundidad relativa de MediaPipe: es adecuado para visualización y animación,
no una reconstrucción métrica de la cabeza.

### Renderizar el mesh animado

El renderer interactivo es opcional. Se instala junto con MediaPipe sin convertir Plotly en una
dependencia del núcleo de la biblioteca:

```powershell
uv sync --extra tracking-mediapipe --extra rendering
```

El comando siguiente carga los landmarks ya extraídos, usa el video solamente para recuperar su
ancho y alto, construye el mesh y escribe un único HTML autocontenido que funciona offline:

```powershell
uv run python -m talkingfacekit render-mesh `
  outputs\example1-landmarks.npz `
  --video tests\fixtures\example1.webm `
  --output outputs\example1-mesh.html
```

El visor ofrece reproducción, pausa, selección temporal, zoom y cámara orbital. Usa un material
uniforme con iluminación virtual; no vuelve a decodificar los píxeles ni toma colores del video.
Por defecto conserva la profundidad relativa con `--depth-scale 1.0`. Un valor distinto modifica
sólo la presentación, no el `FaceMeshTrack`:

```powershell
uv run python -m talkingfacekit render-mesh `
  outputs\example1-landmarks.npz `
  --video tests\fixtures\example1.webm `
  --output outputs\example1-mesh-depth-2.html `
  --depth-scale 2.0
```

### Medir tiempos para el informe

`measure-performance` mide el mismo análisis que `analyze-video`, sobre un video o una carpeta,
sin anotaciones humanas. Guarda JSON y un CSV con una fila por intento, actualizados después de
cada video. No agrega dependencias. Preparar primero el entorno y los modelos de DeepTalk según
la sección del adapter; `--no-sync` conserva el entorno ya preparado.

Por defecto analiza los primeros 60 segundos y hace tres pasadas secuenciales:

```powershell
$env:DEEPTALK_ASD_OFFLINE = "1"
uv run --no-sync python -m talkingfacekit measure-performance `
  "data/eval/videos/How-to-start.mp4" --visual-filter `
  --output reports/performance/video-60s.json
```

Para medir una muestra de cada video de la carpeta y proyectar 600 minutos de material:

```powershell
uv run --no-sync python -m talkingfacekit measure-performance data/eval/videos `
  --duration-seconds 60 --repetitions 3 --visual-filter --estimate-minutes 600 `
  --output reports/performance/folder-60s.json
```

`--recursive` incluye subcarpetas; `--full-video` procesa hasta EOF en lugar de muestrear.
`--start-seconds 120` permite probar otra zona de los videos. Si la metadata indica que una muestra
alcanza el final, se pide EOF; la duración usada en los cálculos proviene de las ventanas realmente
analizadas, no de la duración estimada del contenedor. Un archivo que falla queda registrado y el
siguiente se procesa; el comando devuelve código 1 si hubo errores. Las fallas y las coberturas A/V
incompletas no entran en la estimación. Una selección vacía sí cuenta como análisis exitoso.
Un Ctrl+C conserva los intentos ya completados. Reanudar automáticamente todavía no está disponible.
Usar un nombre nuevo por experimento; `--overwrite` permite reemplazar explícitamente JSON y CSV.

El JSON incluye equipo, versiones, commit/estado del código, configuración, metadata, hashes fuente,
duraciones y tiempos por etapa. El CSV permite calcular tablas y gráficos en una hoja de cálculo.
Los resúmenes separan `first_pass` de `repeat` y muestran mediana, mínimo, máximo y desviación
estándar muestral de las tasas individuales. La tasa agregada se pondera por duración:

```text
RTF = suma(segundos de procesamiento) / suma(segundos de video analizado)
segundos por minuto de video = RTF × 60
tiempo estimado de carpeta = minutos de material × segundos por minuto de video
```

Por ejemplo, **120 s/min** equivalen a un RTF de **2**: una hora de video llevaría aproximadamente
dos horas de procesamiento. Es un ejemplo aritmético, no una medición del proyecto.
`processing_seconds` incluye inspección y análisis, incluida la creación de DeepTalk por video.
`runner_initialization_seconds` se registra una sola vez por corrida e incluye la construcción
compartida de SyncNet cuando está habilitada; se suma una sola vez al presupuestar una carpeta.
Hashes, registros, reportes HTML y extracción SMIRK/FLAME quedan fuera de las tasas.
`run_wall_seconds` incluye el trabajo de la corrida hasta preparar su último checkpoint; la escritura
final y el arranque del intérprete/uv quedan fuera de ese reloj.

Para medir con sincronización, agregar `--syncnet-model models/syncnet_v2.model`, con su extra y
checkpoint ya preparados. Sus tiempos dependen también de cuántos segundos candidatos genere ASD;
el CSV registra `synchronization_candidate_seconds`. Comparar siempre la misma configuración.
Las repeticiones comparten proceso y SyncNet; DeepTalk vuelve a crearse en cada video. La primera
pasada no garantiza cachés frías. Las pruebas cortas amortizan poco la carga de modelos; para el
informe conviene contrastar ventanas de 30, 60 y 120 segundos, distintos tipos de escena y algunas
corridas completas. La proyección es lineal y aproximada: no incluye los costos de salida ni predice
paralelismo. Ver el [protocolo de medición](docs/performance.md).

### Benchmark con selecciones humanas

El equipo completa un JSON simple con cuatro campos por caso: `file`, `start_seconds`,
`end_seconds` y `selected`. La [guía de recolección](benchmark/README.md) explica cómo elegir y anotar
los videos e incluye una [plantilla](benchmark/annotations.example.json). Las anotaciones se guardan
en Git, un JSON por video dentro de [`benchmark/annotations/`](benchmark/annotations/README.md).
El [reparto](benchmark/assignments.md) coordina quién anota cada video. Los videos siguen en Drive;
cada persona los descarga a `data/eval/videos/` conservando sus nombres.

`benchmark/manifest.json` también está versionado. Después de revisar cambios en las anotaciones,
una persona lo actualiza con identificadores y hashes automáticos y sube ambos cambios juntos:

```bash
uv run python -m talkingfacekit prepare-benchmark benchmark/annotations \
  --videos-dir data/eval/videos --output benchmark/manifest.json --overwrite
```

Para usar la versión compartida, actualizar el repositorio y comprobar que las anotaciones, el
manifiesto y los videos coincidan. `--check` no escribe archivos y falla si el manifiesto quedó
desactualizado. Tanto la generación como `--check` fallan si la ventana de un caso termina después
del final del video local, por ejemplo con una copia truncada. La verificación no carga modelos:

```bash
uv run python -m talkingfacekit prepare-benchmark benchmark/annotations \
  --videos-dir data/eval/videos --output benchmark/manifest.json --check

uv run python -m talkingfacekit evaluate-benchmark benchmark/manifest.json \
  --videos-dir data/eval/videos --verify-only
```

La corrida completa requiere el extra DeepTalk y puede guardar métricas y predicciones en JSON:

```bash
uv run --extra active-speaker-deeptalk python -m talkingfacekit evaluate-benchmark \
  benchmark/manifest.json --videos-dir data/eval/videos \
  --output reports/benchmark-run.json
```

La corrida completa compara los `candidate_runs` con la selección humana del manifiesto y verifica
los videos antes de ejecutar modelos. Su JSON registra el hash del manifiesto y la versión de código.
Los JSON únicos del flujo anterior siguen admitidos por `prepare-benchmark`.

Para inspeccionar dónde difieren las selecciones humanas y la librería, generar un comparador a
partir del JSON de una corrida. No vuelve a ejecutar modelos ni modifica las anotaciones:

```bash
uv run python -m talkingfacekit render-benchmark reports/benchmark-run.json \
  --videos-dir data/eval/videos --output reports/comparison.html
```

El HTML permite elegir un caso, reproducir su video original, comparar las bandas **Humano** y
**Librería**, y navegar las diferencias **Conservado de más** y **Útil perdido**. Seleccionar una
diferencia amplía su entorno; **Reproducir diferencia con contexto** reproduce desde 1,5 segundos
antes hasta 1,5 segundos después, limitado a la ventana evaluada. El tiempo `ignore` queda excluido.
Los límites de cada intervalo siguen visibles, incluso cuando son contiguos.
Cuando una selección está vacía, su banda muestra **Sin intervalos conservados**. La comparación
**Ambos descartan** indica acuerdo en el descarte; **Sin evaluar** identifica tiempo excluido.

Las nuevas corridas guardan automáticamente decisiones preliminares, segmentos candidatos,
motivos y cortes para inspeccionar qué regla se aplicó en ese instante. Los JSON anteriores también
funcionan, pero el comparador indica cuando no tienen ese detalle. No infiere motivos ausentes.
La tabla muestra métricas por caso y globales, recalculadas con los intervalos guardados.

El comando verifica los hashes de los videos y el HTML referencia sus rutas locales sin copiarlos.
Abrirlo como archivo local en un navegador con soporte para el formato de video y mantener las
rutas de los videos. Su carpeta de destino debe existir; `--overwrite` permite reemplazar el HTML.
El comparador no requiere el extra de DeepTalk. Ver la [guía de demo](docs/demo_friday.md).

## Regla principal

El proyecto usa **Python 3.11** y **uv**. No usamos `pip`, Conda ni entornos creados manualmente para este repositorio.

`uv` crea una `.venv` local y se asegura de que todos usemos las mismas versiones de Python y de las librerías.

## Preparación inicial

Esto se hace una sola vez por computadora.

### 1. Instalar Git

Descargar Git desde [git-scm.com](https://git-scm.com/downloads) si todavía no está instalado.

### 2. Instalar uv

macOS y Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Después de instalarlo, cerrar y volver a abrir la terminal.

### 3. Clonar y preparar el proyecto

```bash
git clone https://github.com/MatiasCerdeira/TalkingFaceKit.git
cd TalkingFaceKit
uv sync
uv run pytest
uv run mypy
```

`uv sync` crea `.venv`, obtiene Python 3.11 si hace falta e instala las dependencias del proyecto.

## Cómo empezar a trabajar cada día

Antes de modificar archivos:

```bash
git switch main
git pull --ff-only
uv sync
```

Esto trae los últimos cambios del equipo y actualiza las librerías locales.

## Cómo ejecutar Python

No hace falta activar `.venv`. Usar `uv run` delante del comando:

```bash
uv run python mi_script.py
uv run python
uv run pytest
uv run ruff check .
```

Por ejemplo, en lugar de:

```bash
python main.py
```

usar:

```bash
uv run python main.py
```

## Cómo agregar o eliminar librerías

Agregar una librería necesaria para el proyecto:

```bash
uv add numpy
```

Agregar una herramienta usada solamente para desarrollar:

```bash
uv add --dev nombre-de-la-herramienta
```

Eliminar una librería:

```bash
uv remove numpy
```

`uv add` y `uv remove` actualizan `pyproject.toml` y `uv.lock`. Estos dos archivos deben subirse a Git.

No usar:

```bash
pip install nombre-de-la-libreria
conda install nombre-de-la-libreria
```

Antes de agregar dependencias grandes como PyTorch, modelos de tracking o librerías con CUDA, hablarlo con el equipo. Pueden necesitar configuraciones diferentes en macOS y Windows.

## Estilo, tipado y arquitectura

El código, los identificadores, comentarios, docstrings y mensajes de error se escriben en inglés.

El proyecto usa:

- **Ruff** para formato, imports y errores comunes.
- **mypy en modo estricto** para verificar type hints.
- **pytest** para verificar comportamiento.
- Docstrings estilo **NumPy** para la API pública.

Las reglas completas están en [`AGENTS.md`](AGENTS.md). Las decisiones de diseño están en
[`docs/architecture.md`](docs/architecture.md).

Codex lee `AGENTS.md` directamente. Claude Code lee [`CLAUDE.md`](CLAUDE.md), que importa las
mismas reglas. Cuando el equipo cambia una regla o decisión arquitectónica, debe actualizar esos
documentos en el mismo commit que el código afectado.

Reglas básicas de tipado:

- Tipar parámetros y retornos de todas las funciones de producción.
- Usar sintaxis de Python 3.11 como `list[str]` y `Value | None`.
- Evitar `Any` y no desactivar mypy globalmente por una librería problemática.
- Documentar y validar shape, dtype, unidades, rangos y ejes de los arrays NumPy.
- Usar `pathlib.Path` para rutas públicas del filesystem.

## Cómo subir cambios

Primero revisar y probar:

```bash
uv run ruff format .
uv run ruff check .
uv run mypy
uv run pytest
git status
```

Si todo funciona:

```bash
git add .
git commit -m "descripción corta del cambio"
git pull --rebase
git push
```

Ejemplos de mensajes de commit:

```text
Add video loading function
Fix audio duration validation
Add numpy dependency
Update setup instructions
```

## Cómo recibir cambios de otra persona

```bash
git pull --ff-only
uv sync
```

Siempre ejecutar `uv sync` después de un pull que haya modificado `pyproject.toml` o `uv.lock`.

## Reglas para no romper el proyecto

- Avisar al equipo qué archivos o funcionalidad está tocando cada uno.
- Hacer `git pull --ff-only` antes de empezar a trabajar.
- Hacer commits chicos y con mensajes claros.
- Ejecutar Ruff, mypy y pytest antes de cada push.
- No usar `git push --force` sobre `main`.
- No editar manualmente `uv.lock`.
- No subir `.venv`, datasets, videos generados, modelos, outputs ni archivos `.env`.
- No guardar contraseñas, tokens o credenciales en el repositorio.
- No instalar dependencias del proyecto con `pip` o Conda.
- Si aparece un conflicto de Git y no está claro cómo resolverlo, no adivinar: hablar con la persona que modificó ese archivo.

## Archivos importantes

```text
.python-version    Versión de Python usada por el proyecto
pyproject.toml     Configuración y lista de dependencias
uv.lock            Versiones exactas resueltas por uv
AGENTS.md           Reglas compartidas para humanos y agentes
CLAUDE.md           Importa AGENTS.md para Claude Code
PROJECT_DIRECTION.md Orientación de producto, opciones y decisiones de backend
docs/architecture.md Decisiones arquitectónicas vigentes
docs/blueprint/      Contratos objetivo y roadmap de implementación
src/               Código de TalkingFaceKit
tests/             Tests automáticos
.venv/             Entorno local; nunca se sube a Git
```

## Comprobación rápida

Si hay dudas sobre el entorno:

```bash
uv run python --version
uv run ruff check .
uv run mypy
uv run pytest
```

Python debe mostrar una versión `3.11.x` y los tests deben terminar correctamente.
