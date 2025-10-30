# Bakery - YOLOv11 Export Pipeline

Exporta modelos YOLO a múltiples precisiones (FP32, FP16, INT8) con OpenVINO.

**Batch Processing**: Procesa automáticamente todos los `.pt` en `models/`

---

**🧪 ¿Querés verificar que INT8 realmente funcione en tu hardware?**
→ Ver [EXPERIMENTS.md](EXPERIMENTS.md) - Suite completa de verificación INT8/VNNI

---

## 🎯 Filosofía

> "Complejidad por diseño, no por accidente"

- **Separación clara**: Export → Quantize (pipeline de dos pasos)
- **Fail Fast**: Validaciones tempranas, errores claros
- **Single Responsibility**: Cada función tiene un propósito único

## 📋 Pipeline

```
yolov11n.pt → ONNX/FP32 (320, 640) → FP16 (OpenVINO)
                                    ↘ INT8 (OpenVINO)
```

### ¿Por qué este orden?

1. **ONNX primero (FP32)**: Formato intermedio agnóstico al framework
2. **FP16/INT8 después**: Conversión de precisión se aplica sobre el modelo ONNX

## 🚀 Uso

### 0. Verificar dispositivos disponibles

```bash
uv run check_devices.py
```

Muestra qué dispositivos OpenVINO están disponibles (CPU, GPU, etc.).

**Si tenés iGPU Intel (HD Graphics, Iris, UHD) en Linux, puede que necesites:**
```bash
# Arch/Manjaro
sudo pacman -S intel-compute-runtime intel-media-driver

# Ubuntu/Debian
sudo apt install intel-opencl-icd intel-media-va-driver
```

### 1. Preparar modelos

Coloca tus modelos `.pt` en la carpeta `models/`:

```bash
mkdir -p models
# Copiar tus modelos, ejemplo:
# cp yolov11n.pt yolov11s.pt yolov11m.pt models/
```

### 2. Exportar modelos (FP32, FP16, INT8)

```bash
uv run main.py
```

El pipeline:
1. **Escanea** todos los `.pt` en `models/`
2. **Exporta** cada modelo a 3 precisiones (FP32, FP16, INT8)
3. **Genera** 2 resoluciones (320×320, 640×640) por precisión

**Ejemplo con 2 modelos** (yolov11n.pt, yolov11s.pt):

```
exports/
├── fp32/                      # ONNX (FP32) - CPU/GPU general
│   ├── yolov11n/
│   │   ├── yolov11n_320.onnx
│   │   └── yolov11n_640.onnx
│   └── yolov11s/
│       ├── yolov11s_320.onnx
│       └── yolov11s_640.onnx
├── fp16/                      # OpenVINO FP16 - GPU (iGPU Intel)
│   ├── yolov11n/
│   │   ├── yolov11n_320_fp16/
│   │   │   ├── yolov11n_320_fp16.xml
│   │   │   └── yolov11n_320_fp16.bin
│   │   └── yolov11n_640_fp16/
│   │       ├── yolov11n_640_fp16.xml
│   │       └── yolov11n_640_fp16.bin
│   └── yolov11s/
│       ├── yolov11s_320_fp16/
│       └── yolov11s_640_fp16/
└── int8/                      # OpenVINO INT8 - CPU (máximo rendimiento)
    ├── yolov11n/
    │   ├── yolov11n_320_int8/
    │   │   ├── yolov11n_320_int8.xml
    │   │   └── yolov11n_320_int8.bin
    │   └── yolov11n_640_int8/
    │       ├── yolov11n_640_int8.xml
    │       └── yolov11n_640_int8.bin
    └── yolov11s/
        ├── yolov11s_320_int8/
        └── yolov11s_640_int8/

🔢 Total exports: 2 modelos × 2 resoluciones × 3 precisiones = 12 archivos
```

### 3. Inferencia con video

**Requisito**: Video en `videos/vehicles-1280x720.mp4`

#### Opción A: ONNX/FP32 con Ultralytics (más simple)

**Selección dinámica de modelos por CLI:**

```bash
# Todos los modelos FP32, todas las resoluciones
uv run inference.py

# Solo yolov11n, todas las resoluciones
uv run inference.py --model yolov11n

# Solo resolución 320, todos los modelos
uv run inference.py --resolution 320

# Modelo específico con resolución específica
uv run inference.py --model yolov11n --resolution 640

# Cambiar video de entrada
uv run inference.py --video mi_video.mp4
```

Usa Ultralytics para cargar modelos ONNX. Más simple, abstrae pre/post-processing.

#### Opción B: FP16 Segmentation con OpenVINO + Supervision (🆕)

**Nueva versión con supervision para anotaciones profesionales:**

```bash
# Todos los modelos FP16 segmentation con supervision
uv run inference_fp16_segmentation_sv.py

# Con live preview (debugging)
uv run inference_fp16_segmentation_sv.py --show

# Lente específico + preview
uv run inference_fp16_segmentation_sv.py --lens medium --show

# Video custom
uv run inference_fp16_segmentation_sv.py --video mi_video.mp4

# GPU específico
uv run inference_fp16_segmentation_sv.py --device GPU
```

**Ventajas de la versión con supervision:**
- ✅ **Anotaciones profesionales**: `MaskAnnotator` + `LabelAnnotator` en 2 líneas
- ✅ **Live preview opcional**: Flag `--show` para debugging en tiempo real
- ✅ **Código más limpio**: supervision abstrae complejidad visual
- ⚡ **Misma inferencia optimizada**: OpenVINO FP16 en iGPU Intel

**Diferencia vs `inference_fp16_segmentation.py`:**
- Versión original: Visualización manual con OpenCV (máscaras + boxes custom)
- Versión supervision: Anotaciones profesionales con library estándar

**Output:**
- Videos anotados en: `results_fp16_segmentation_sv/`

#### Opción C: FP16/INT8 con OpenVINO Runtime

**Selección dinámica de modelos y precisiones por CLI:**

```bash
# Todos los modelos INT8, CPU (default)
uv run inference_int8.py

# Todos los modelos FP16
uv run inference_int8.py --precision fp16

# Solo yolov11n INT8, todas las resoluciones
uv run inference_int8.py --model yolov11n

# Solo resolución 320 INT8, todos los modelos
uv run inference_int8.py --resolution 320

# Modelo específico con resolución específica FP16
uv run inference_int8.py --model yolov11n --resolution 640 --precision fp16

# GPU (iGPU Intel)
uv run inference_int8.py --device GPU

# AUTO (OpenVINO elige automáticamente)
uv run inference_int8.py --device AUTO

# Combinar múltiples parámetros
uv run inference_int8.py --model yolov11s --resolution 640 --precision fp16 --device GPU
```

Usa OpenVINO Runtime directamente. Pre/post-processing manual, mayor control.

**GPU vs CPU:**
- **GPU (iGPU)**: Mayor throughput, mejor para resoluciones altas (640)
- **CPU**: Menor latencia, mejor para batch pequeños o resoluciones bajas (320)

**Output esperado:**
```
📊 COMPARACIÓN DE MODELOS
═══════════════════════════════════════════════════════════
Modelo                    FPS        Detecciones     Tiempo
───────────────────────────────────────────────────────────
yolov11n_320 (FP32)       19.98      1.8             26.93s
yolov11n_640 (FP32)       11.29      3.1             47.66s

yolov11n_320 (FP16)       22.40      1.8             24.01s
yolov11n_640 (FP16)       12.80      3.1             42.00s

yolov11n_320 (INT8)       25.50      1.8             21.08s
yolov11n_640 (INT8)       14.20      3.1             37.92s

🏆 INT8 es ~25% más rápido que FP32
```

**Resultados:**
- FP32 (ONNX): `results/`
- FP16: `results_fp16/`
- INT8: `results_int8/`

### 4. Benchmark de carga operacional

```bash
# CPU (default)
uv run benchmark_cpu.py

# GPU (iGPU Intel)
uv run benchmark_cpu.py --device GPU

# AUTO (OpenVINO elige automáticamente)
uv run benchmark_cpu.py --device AUTO
```

**¿Qué mide?**
- **CPU%**: Utilización promedio del procesador
- **CPU-segundos**: Tiempo × CPU% (carga operacional total)
- **Memoria**: RAM usada por el proceso
- **Temperatura**: Temp promedio del CPU (si disponible)

**Output esperado:**
```
📊 COMPARACIÓN DE CARGA OPERACIONAL
══════════════════════════════════════════════════════════════════════════════════════
Modelo                         FPS      CPU%     CPU-s      Mem(MB)    Temp°C
──────────────────────────────────────────────────────────────────────────────────────
yolov11n_320_int8              25.50    85.0     17.90      450.0      65.0
yolov11n_640_int8              14.20    90.0     34.10      720.0      72.0

🔍 ANÁLISIS
══════════════════════════════════════════════════════════════════════════════════════
🏆 Mejor FPS: yolov11n_320_int8 (25.50 FPS)
⚡ Menor carga operacional: yolov11n_320_int8 (17.90 CPU-s)
🧠 Menor memoria: yolov11n_320_int8 (450.0 MB)

📐 Relación 320→640:
   CPU-segundos: 640 requiere 1.90x más carga que 320
   (Teórico: 4x píxeles, Real: 1.9x carga operacional)
```

**¿Por qué no es 4x?**
- **Píxeles**: 640 tiene 4x más píxeles que 320
- **Operaciones**: ~4x más FLOPs en capas tempranas
- **Tiempo real**: ~1.7-2x más lento (overheads de I/O, post-processing)
- **Carga CPU**: ~1.9-2x más CPU-segundos

**Conclusión:** La relación es cuadrática en píxeles, pero lineal (~2x) en carga operacional real.

## 📦 Dependencias

- **ultralytics**: Export YOLO → ONNX + Inferencia
- **openvino**: ONNX → INT8 (OpenVINO IR)
- **openvino-dev**: Herramientas de conversión

## 🔧 Estructura del Código

### `main.py` - Pipeline de exportación

#### `scan_models(models_dir)`
Busca todos los modelos `.pt` en el directorio especificado.

**Decisión de diseño**: Fail Fast - valida directorio antes de procesar.

**Ubicación**: `main.py:19-50`

#### `export_to_onnx(model_path, imgsz, output_dir)`
Exporta modelo YOLO a ONNX (FP32) con resolución específica.

**Decisiones de diseño:**
- `simplify=True`: Simplifica el grafo ONNX (elimina nodos redundantes)
- `dynamic=False`: Resolución fija para mejor optimización en OpenVINO
- Renombra archivos con resolución en el nombre

**Ubicación**: `main.py:53-97`

#### `convert_to_fp16(onnx_path, output_dir)`
Convierte modelo ONNX (FP32) a FP16 usando OpenVINO.

**Decisión**: `compress_to_fp16=True` reduce tamaño ~50% con mínima pérdida de accuracy.

**Ubicación**: `main.py:100-141`

#### `quantize_to_int8(onnx_path, output_dir)`
Cuantiza modelo ONNX a INT8 usando OpenVINO.

**Nota**: Esta implementación usa compresión de pesos básica. Para cuantización completa con calibración (más precisa pero requiere dataset), usar NNCF.

**Ubicación**: `main.py:144-187`

#### `main()`
Pipeline orquestador: escanea models/, itera sobre cada modelo y resolución, ejecuta export → FP16 → INT8.

**Decisión de diseño**: Batch processing con feedback de progreso (X/Total).

**Ubicación**: `main.py:190-262`

### `inference.py` - Script de prueba (ONNX + Ultralytics)

Usa Ultralytics para cargar ONNX. Más simple, abstrae pre/post-processing.

#### `validate_files(video_path, model_paths)`
Fail Fast: valida que video y modelos existan antes de procesar.

**Ubicación**: `inference.py:17-29`

#### `run_inference(model_path, video_path, output_dir)`
Ejecuta inferencia en video y retorna métricas (FPS, detecciones, tiempo).

**Ubicación**: `inference.py:32-74`

#### `compare_models(metrics_list)`
Compara performance entre modelos. Muestra tabla y mejor FPS.

**Ubicación**: `inference.py:77-97`

### `inference_int8.py` - Script de prueba (INT8 + OpenVINO)

Usa OpenVINO Runtime directamente. Pre/post-processing manual, mayor control.

#### `letterbox(img, new_shape, color)`
Resize con aspect ratio mantenido (padding). Estándar YOLO.

**Ubicación**: `inference_int8.py:18-47`

#### `preprocess(img, input_shape)`
Pre-procesa frame: letterbox → RGB → normalize → CHW → batch.

**Ubicación**: `inference_int8.py:50-70`

#### `postprocess(output, conf_threshold, iou_threshold)`
Post-procesa salida YOLO: parse boxes → filter confidence → NMS.

**Decisión**: NMS manual (no dependencia de Ultralytics).

**Ubicación**: `inference_int8.py:115-156`

#### `run_inference_int8(model_path, video_path, output_dir, device)`
Pipeline completo: load INT8 → procesar video → métricas.

**Decisión**: OpenVINO Runtime para explotar INT8 real.

**Ubicación**: `inference_int8.py:159-288`

### `benchmark_cpu.py` - Benchmark de carga operacional

Mide carga CPU real, no solo tiempo de ejecución.

#### `CPUMonitor`
Monitor en background thread que registra CPU%, memoria y temperatura cada 0.1s.

**Decisión**: Thread separado para no interferir con inferencia.

**Ubicación**: `benchmark_cpu.py:29-87`

#### `benchmark_int8(model_path, video_path, device)`
Pipeline de benchmark: inicia monitor → inferencia → recolecta métricas.

**Métricas clave:**
- `cpu_seconds = tiempo × (cpu_percent / 100)` → Carga operacional total
- `avg_memory_mb` → Uso de RAM promedio
- `avg_temp_celsius` → Temperatura promedio (si disponible)

**Ubicación**: `benchmark_cpu.py:165-265`

#### `compare_metrics(metrics_list)`
Análisis comparativo: mejor FPS, menor carga, relación 320→640.

**Ubicación**: `benchmark_cpu.py:268-326`

## 🧪 Experimentos de Verificación

Scripts para verificar que INT8 realmente se ejecute en hardware (no fallback a FP32).

### Suite Completa de Experimentos

**Ejecutar todos los experimentos automáticamente:**

```bash
# Suite completa (CPU + GPU)
uv run run_experiments.py

# Solo CPU (sin iGPU)
uv run run_experiments.py --skip-gpu

# Modelo y resolución específicos
uv run run_experiments.py --model yolov11n --resolution 640
```

### Experimento 1: Verificar VNNI en CPU

**VNNI = Vector Neural Network Instructions** (aceleración hardware de INT8 en CPU Intel).

```bash
uv run verify_vnni.py
```

**Qué verifica:**
- Flags de CPU (`/proc/cpuinfo`, `lscpu`)
- Capabilities de OpenVINO (`OPTIMIZATION_CAPABILITIES`)
- Generación de CPU (Ice Lake+, Alder Lake+)

**Output esperado:**
```
🎯 VEREDICTO FINAL
══════════════════════════════════════════════════════════
✅ VNNI HABILITADO

   Tu CPU tiene aceleración hardware de INT8.
   INT8 inference en CPU será ~2-4x más rápido que FP32.

   💡 Recomendación: Usar INT8 en CPU para mejor performance.
```

**Sin VNNI:**
- CPU anterior a Ice Lake (2019)
- INT8 se ejecuta en software (más lento)
- FP32 puede ser más rápido que INT8

### Experimento 2: Verificar Ejecución INT8 Real

Verifica que OpenVINO no haga fallback a FP32/FP16.

```bash
# INT8 en CPU
uv run verify_int8_execution.py --device CPU

# INT8 en GPU
uv run verify_int8_execution.py --device GPU

# Modelo específico
uv run verify_int8_execution.py --model yolov11n --resolution 640 --device CPU
```

**Qué verifica:**
- % de operaciones INT8 vs FP32/FP16 en el grafo del modelo
- Capabilities del device (INT8 support, VNNI support)
- Compiled model properties

**Output esperado:**
```
📊 Analizando grafo del modelo...
   📌 Total operaciones: 150
      INT8 ops: 120 (80.0%)
      FP16 ops: 20 (13.3%)
      FP32 ops: 10 (6.7%)

🎯 VEREDICTO DE EJECUCIÓN
══════════════════════════════════════════════════════════
✅ MODELO ES REALMENTE INT8
   La mayoría de operaciones usan INT8.

✅ CPU SOPORTA INT8
✅ CPU TIENE VNNI (aceleración hardware de INT8)
```

**Si >70% INT8 ops:** Modelo es realmente INT8
**Si 30-70% INT8 ops:** Parcialmente INT8 (normal, primera/última capa suelen ser FP32)
**Si <30% INT8 ops:** Posible fallback a FP32/FP16

### Experimento 3: Benchmark Cruzado CPU vs GPU

Compara performance de INT8 en CPU (VNNI) vs GPU (Xe-LP) vs FP16 GPU.

```bash
# Benchmark completo
uv run benchmark_cross_device.py

# Modelo específico
uv run benchmark_cross_device.py --model yolov11n --resolution 640
```

**Qué mide:**
- FPS (frames per second)
- CPU% (utilización)
- CPU-segundos (carga operacional total)
- Memoria (RAM usage)

**Output esperado:**
```
📊 COMPARACIÓN CROSS-DEVICE
══════════════════════════════════════════════════════════════════════════════════════
Config                         FPS      CPU%     CPU-s      Mem(MB)    Temp°C
──────────────────────────────────────────────────────────────────────────────────────
INT8 @ CPU                    25.50    85.0     17.90      450.0      65.0
INT8 @ GPU                    22.40    45.0     12.00      520.0      N/A
FP16 @ GPU                    20.10    43.0     11.50      580.0      N/A

🔍 ANÁLISIS COMPARATIVO
══════════════════════════════════════════════════════════════════════════════════════
🏆 Mejor FPS: INT8 @ CPU (25.50 FPS)
⚡ Menor carga operacional: FP16 @ GPU (11.50 CPU-s)
🧠 Menor memoria: INT8 @ CPU (450.0 MB)

📈 Speedup INT8 CPU vs FP16 GPU: 1.27x
   ✅ INT8 CPU es más rápido (probablemente VNNI habilitado)
```

**Interpretación:**
- **INT8 CPU > GPU @ 320:** Overhead de GPU > ganancia paralela
- **INT8 GPU > CPU @ 640:** Más operaciones favorecen GPU
- **CPU-segundos GPU < CPU:** GPU libera CPU para otras tareas

### Experimento 4: Monitor de GPU (Avanzado)

Monitorea utilización real de iGPU Intel durante inferencia.

**Requiere:**
- `intel-gpu-tools` instalado
- Permisos root (o `CAP_PERFMON` capability)

```bash
# Instalar herramientas
sudo pacman -S intel-gpu-tools  # Arch/Manjaro
sudo apt install intel-gpu-tools  # Ubuntu/Debian

# Modo live (manual)
sudo uv run monitor_gpu_bandwidth.py

# Benchmark automatizado
sudo uv run monitor_gpu_bandwidth.py --benchmark --model yolov11n --resolution 640
```

**Qué monitorea:**
- Render/3D engine utilization (%)
- Video engine utilization (%)
- Memory bandwidth (MB/s)

**Output esperado:**
```
📊 MÉTRICAS DE GPU
══════════════════════════════════════════════════════════════════════════════════════
Render utilization: 78.5%
Video utilization: 2.1%
Samples recolectados: 537

🎯 INTERPRETACIÓN
══════════════════════════════════════════════════════════════════════════════════════
✅ GPU BIEN SATURADA
   - Alta utilización de Render engine
   - GPU es el cuello de botella (bueno)
   - Throughput está limitado por GPU, no por CPU/IO
```

**Interpretación:**
- **>70% utilization:** GPU saturada, config óptima
- **40-70% utilization:** GPU parcialmente utilizada, considerar batch size mayor
- **<40% utilization:** CPU/IO son cuello de botella, GPU desaprovechada

### Preguntas Frecuentes - Experimentos

**Q: ¿Por qué INT8 en CPU es tan rápido?**
A: VNNI (Vector Neural Network Instructions) da aceleración hardware. Sin VNNI, INT8 es lento.

**Q: ¿Mi iGPU Intel soporta INT8?**
A: Xe-LP (Gen11+) tiene soporte parcial (DP4a instruction). Verificar con `verify_int8_execution.py --device GPU`.

**Q: ¿INT8 en GPU es mejor que CPU?**
A: Depende de resolución. 320: CPU gana. 640: GPU gana (si tiene VNNI en CPU, competencia es pareja).

**Q: ¿Por qué hay operaciones FP32 en modelo INT8?**
A: Primera/última capa suelen ser FP32 para mantener accuracy. 70-80% INT8 ops es normal.

**Q: ¿Cómo sé si mi CPU tiene VNNI?**
A: Ejecutá `uv run verify_vnni.py`. Ice Lake (10th gen, 2019+) tiene AVX-512 VNNI. Alder Lake (12th gen, 2021+) tiene AVX2 VNNI.

## ⚠️ Notas

### Precisiones Disponibles

**FP32 (ONNX)**:
- ✅ Máxima precisión (baseline)
- ✅ Compatible con cualquier runtime (ONNX Runtime, OpenVINO, TensorRT)
- ❌ Mayor tamaño de modelo
- ❌ Mayor latencia

**FP16 (OpenVINO)**:
- ✅ ~50% tamaño vs FP32
- ✅ ~1.5-2x más rápido en GPU (iGPU Intel)
- ✅ Pérdida mínima de accuracy (<1%)
- ⚠️ Requiere hardware con soporte FP16

**INT8 (OpenVINO)**:
- ✅ ~75% tamaño vs FP32
- ✅ ~2-4x más rápido en CPU
- ✅ Menor consumo de energía
- ⚠️ Pérdida de accuracy (~1-3% dependiendo del modelo)

**Nota sobre INT8**: La implementación actual usa compresión de pesos básica. Para cuantización **completa con calibración** (mejor accuracy), considerar:

```python
import nncf

# Requiere dataset de calibración
calibration_dataset = ...
quantized_model = nncf.quantize(model, calibration_dataset)
```

### Resoluciones

El código valida `imgsz in [320, 640]`. Para agregar resoluciones, modificar lista en `main.py:195`:

```python
RESOLUTIONS = [320, 640, 1280]  # Agregar 1280x1280
```

### Batch Processing

El pipeline está diseñado para procesar múltiples modelos automáticamente:

**Ventajas:**
- ✅ **Sin hardcode**: No necesitás editar código para agregar modelos
- ✅ **Escalable**: Agrega N modelos simplemente copiándolos a `models/`
- ✅ **Feedback**: Progreso en tiempo real (X/Total exports)
- ✅ **Resiliente**: Si un modelo falla, continúa con los siguientes

**Ejemplo de uso:**
```bash
# Agregar modelos
cp ~/Downloads/yolov11*.pt models/

# Exportar todos
uv run main.py

# Output:
# 📦 Encontrados 5 modelos:
#    - yolov11n.pt
#    - yolov11s.pt
#    - yolov11m.pt
#    - yolov11l.pt
#    - yolov11x.pt
# 🔄 Procesando 5 modelos × 2 resoluciones × 3 precisiones
#    Total de exports: 30
```

### Diferencia: Scripts de inferencia

#### `inference.py` (FP32/ONNX + Ultralytics)
- ✅ **Pro**: Simple, Ultralytics abstrae todo
- ✅ **Pro**: Menos código, menos bugs
- ✅ **Pro**: Selección dinámica de modelos por CLI
- ❌ **Con**: Solo FP32 (no usa FP16/INT8)
- ❌ **Con**: Menos control sobre pre/post-processing

**Casos de uso:**
- Prototipado rápido
- Benchmark de baseline (FP32)
- Cuando simplicidad > performance

#### `inference_int8.py` (FP16/INT8 + OpenVINO)
- ✅ **Pro**: Soporta FP16 e INT8 → ~25-50% más rápido
- ✅ **Pro**: Control total del pipeline
- ✅ **Pro**: Menor uso de memoria
- ✅ **Pro**: Selección dinámica de modelos, precisiones y dispositivos
- ❌ **Con**: Pre/post-processing manual
- ❌ **Con**: Más código, mayor superficie de error

**Casos de uso:**
- Producción en edge devices
- Benchmarking de precisiones (FP16 vs INT8)
- Cuando performance es crítico
- Uso de GPU (iGPU Intel)

**Decisión de diseño**: Dos scripts separados (SRP) en vez de uno con condicionales. Cada uno especializado en su dominio.

### Uso de iGPU Intel

OpenVINO soporta GPUs integradas Intel (HD Graphics, Iris, UHD). Ventajas:

**Cuándo usar GPU (iGPU):**
- ✅ Resoluciones altas (640+)
- ✅ Batch processing (múltiples frames)
- ✅ Throughput es prioritario
- ✅ Liberar CPU para otras tareas

**Cuándo usar CPU:**
- ✅ Resoluciones bajas (320)
- ✅ Latencia es prioritaria
- ✅ Single frame processing
- ✅ Portabilidad (no todos tienen GPU habilitada)

**Performance esperada (GPU vs CPU):**
```
320×320:
- CPU: ~25 FPS
- GPU: ~20 FPS (overhead de transferencia > ganancia)
- ⚡ CPU gana

640×640:
- CPU: ~14 FPS
- GPU: ~22 FPS (más operaciones = GPU gana)
- ⚡ GPU gana
```

**Por qué GPU es mejor en 640:**
- Más operaciones paralelas → GPU saturada eficientemente
- Memory bandwidth de GPU compensa overhead de transferencia
- CPU se libera para otras tareas

**Nota**: Para producción en edge devices, considerar:
- INT8 + CPU + 320 → Menor consumo energético
- INT8 + GPU + 640 → Mayor throughput

## 🎸 "El diablo sabe por diablo, no por viejo"

Diseño limpio, no complejo. Patterns con propósito, no por checklist.
