# Sauron Eye - Model Export Summary

**Arquitectura "Ojo de Sauron"**: Estrategia de lentes móviles con modelos optimizados por resolución.

> "Complejidad por diseño, no por accidente"

---

## 📊 Resumen Ejecutivo

| Task | Models | Total Size | Lenses | Uso |
|------|--------|-----------|--------|-----|
| **Detection** | 7 files | 441MB | macro, medium, wide | Ubicar objetos (bbox) |
| **Segmentation** | 4 files | 190MB | medium, wide | Contornos precisos (masks) |
| **Classification** | 5 files | 88MB | macro, medium | Estado/postura |
| **Pose** | 4 files | 180MB | medium, wide | Keypoints (17 COCO) |
| **OBB** | 4 files | 179MB | medium, wide | Bboxes rotados (ángulos) |
| **TOTAL** | **24 files** | **~1.08GB** | - | **5 tareas completas** |

**vs Over-engineering:** Si compiláramos todo (n,s,m,l,x × 3 res × 3 precisiones × 5 tasks) → **~225 archivos, +8GB**

---

## 🎯 Estrategia por Tarea

### 1. Detection (Detección)

**Objetivo:** Ubicar objetos en escena (bounding boxes)

| Lente | Resolución | Modelo | Precisión | Device | Tamaño | Caso de Uso |
|-------|-----------|--------|-----------|--------|--------|-------------|
| **MACRO** | 160×160 | YOLOn (2.5M) | INT8 | CPU | 11MB | Rostro, objeto específico |
| **MEDIUM** | 320×320 | YOLOs (9.4M) | INT8 + FP16 | CPU/GPU | 56MB | Zona cama, postura |
| **WIDE** | 640×640 | YOLOx (56.9M) | FP16 | GPU | 329MB | Habitación completa |

**Total Detection:** 7 archivos, 441MB

---

### 2. Segmentation (Segmentación)

**Objetivo:** Contornos precisos de objetos (máscaras)

| Lente | Resolución | Modelo | Precisión | Device | Tamaño | Caso de Uso |
|-------|-----------|--------|-----------|--------|--------|-------------|
| **MEDIUM** | 320×320 | YOLOs-seg (10.1M) | FP16 | GPU | 58MB | Persona en cama, objetos cercanos |
| **WIDE** | 640×640 | YOLOm-seg (22.4M) | FP16 | GPU | 132MB | Habitación, muebles, zonas |

**Total Segmentation:** 4 archivos, 190MB

**Nota:** No se incluye MACRO (160px) porque las máscaras pierden demasiado detalle.

---

### 3. Classification (Clasificación)

**Objetivo:** Clasificar estado/postura de objetos detectados

| Lente | Resolución | Modelo | Precisión | Device | Tamaño | Caso de Uso |
|-------|-----------|--------|-----------|--------|--------|-------------|
| **MACRO** | 160×160 | YOLOn-cls (2.8M) | INT8 | CPU | 21MB | Estado facial, ojos abiertos/cerrados |
| **MEDIUM** | 224×224 | YOLOs-cls (6.7M) | INT8 + FP16 | CPU/GPU | 67MB | Postura, actividad |

**Total Classification:** 5 archivos, 88MB

**Nota:** 224px es el standard ImageNet para mejor accuracy en clasificación.

---

### 4. Pose (Keypoints)

**Objetivo:** Detectar keypoints corporales (17 puntos COCO)

| Lente | Resolución | Modelo | Precisión | Device | Tamaño | Caso de Uso |
|-------|-----------|--------|-----------|--------|--------|-------------|
| **MEDIUM** | 320×320 | YOLOs-pose (9.9M) | FP16 | GPU | 57MB | Postura en cama, brazos/piernas |
| **WIDE** | 640×640 | YOLOm-pose (20.9M) | FP16 | GPU | 120MB | Keypoints detallados, full body |

**Total Pose:** 4 archivos, 180MB

**Keypoints COCO (17 puntos):**
- Cara: nariz, ojos, orejas
- Torso: hombros, caderas
- Brazos: hombros, codos, muñecas
- Piernas: caderas, rodillas, tobillos

**Casos de uso:**
- Análisis ergonómico de postura
- Detección de caídas (keypoints fuera de posición)
- Tracking de movimiento (trayectorias)
- Brazos extendidos/recogidos, piernas dobladas/estiradas

---

### 5. OBB (Oriented Bounding Boxes)

**Objetivo:** Bounding boxes rotados con ángulo

| Lente | Resolución | Modelo | Precisión | Device | Tamaño | Caso de Uso |
|-------|-----------|--------|-----------|--------|--------|-------------|
| **MEDIUM** | 320×320 | YOLOs-obb (9.7M) | FP16 | GPU | 56MB | Objetos cercanos con orientación |
| **WIDE** | 640×640 | YOLOm-obb (20.9M) | FP16 | GPU | 120MB | OBB detallado, ángulos precisos |

**Total OBB:** 4 archivos, 179MB

**OBB vs Detection estándar:**
- Detection: `[x1, y1, x2, y2]` → bbox alineado a ejes
- OBB: `[cx, cy, w, h, angle]` → bbox rotado

**Cuándo usar OBB:**
- Orientación del objeto importa (silla de ruedas, cama)
- Necesitas ángulo exacto para planificación
- Objetos alargados que rotan

**Casos de uso:**
- Silla de ruedas: ángulo respecto a cama
- Objetos caídos/volcados
- Planificación de rutas considerando orientación
- Análisis de espacio libre con ángulos precisos

**Nota:** OBB es ~20-30% más lento que Detection. Usar solo cuando orientación es relevante.

---

## 🗂️ Estructura de Directorios

```
exports/
├── fp32/                     (ONNX FP32 - baseline)
│   ├── sauron_detection/
│   │   ├── macro/    yolo11n_160.onnx (11MB)
│   │   ├── medium/   yolo11s_320.onnx (37MB)
│   │   └── wide/     yolo11x_640.onnx (218MB)
│   ├── sauron_segmentation/
│   │   ├── medium/   yolo11s-seg_320.onnx (39MB)
│   │   └── wide/     yolo11m-seg_640.onnx (86MB)
│   ├── sauron_classification/
│   │   ├── macro/    yolo11n-cls_160.onnx (11MB)
│   │   └── medium/   yolo11s-cls_224.onnx (26MB)
│   ├── sauron_pose/
│   │   ├── medium/   yolo11s-pose_320.onnx (38MB)
│   │   └── wide/     yolo11m-pose_640.onnx (80MB)
│   └── sauron_obb/
│       ├── medium/   yolo11s-obb_320.onnx (37MB)
│       └── wide/     yolo11m-obb_640.onnx (80MB)
│
├── fp16/                     (OpenVINO FP16 - GPU)
│   ├── sauron_detection/
│   │   ├── medium/   yolo11s_320_fp16_gpu/ (19MB)
│   │   └── wide/     yolo11x_640_fp16_gpu/ (111MB)
│   ├── sauron_segmentation/
│   │   ├── medium/   yolo11s-seg_320_fp16_gpu/ (20MB)
│   │   └── wide/     yolo11m-seg_640_fp16_gpu/ (45MB)
│   ├── sauron_classification/
│   │   └── medium/   yolo11s-cls_224_fp16_gpu/ (14MB)
│   ├── sauron_pose/
│   │   ├── medium/   yolo11s-pose_320_fp16_gpu/ (19MB)
│   │   └── wide/     yolo11m-pose_640_fp16_gpu/ (41MB)
│   └── sauron_obb/
│       ├── medium/   yolo11s-obb_320_fp16_gpu/ (19MB)
│       └── wide/     yolo11m-obb_640_fp16_gpu/ (41MB)
│
└── int8/                     (OpenVINO INT8 - CPU)
    ├── sauron_detection/
    │   ├── macro/    yolo11n_160_int8_cpu/ (11MB)
    │   └── medium/   yolo11s_320_int8_cpu/ (37MB)
    └── sauron_classification/
        ├── macro/    yolo11n-cls_160_int8_cpu/ (11MB)
        └── medium/   yolo11s-cls_224_int8_cpu/ (26MB)
```

---

## 🔧 Scripts de Exportación

| Script | Descripción | Uso |
|--------|-------------|-----|
| `export_sauron_detection.py` | Exporta modelos de detección | `uv run export_sauron_detection.py` |
| `export_sauron_segmentation.py` | Exporta modelos de segmentación | `uv run export_sauron_segmentation.py` |
| `export_sauron_classification.py` | Exporta modelos de clasificación | `uv run export_sauron_classification.py` |
| `export_sauron_pose.py` | Exporta modelos de pose estimation | `uv run export_sauron_pose.py` |
| `export_sauron_obb.py` | Exporta modelos de OBB | `uv run export_sauron_obb.py` |

**Opciones comunes:**
```bash
# Exportar todo
uv run export_sauron_detection.py

# Solo un lente específico
uv run export_sauron_detection.py --lens macro

# Preview (dry-run)
uv run export_sauron_detection.py --dry-run
```

---

## 💡 Pipeline de Inferencia

### Estrategia "Ojo de Sauron"

```
1. Scene Expert analiza estado del gemelo digital
   ↓
2. Selecciona "lente" según contexto:
   - MACRO (160):  Foco en objeto pequeño (rostro)
   - MEDIUM (320): Balance detalle/contexto (zona cama)
   - WIDE (640):   Contexto completo (habitación)
   ↓
3. Mueve "lente cuadrado" a región de interés
   ↓
4. Crop frame → Inferencia con modelo apropiado
   ↓
5. Resultados → Actualiza gemelo digital
```

### Ejemplo: Monitoreo Nocturno

```python
# Pseudocódigo del orquestador

if person_state == "sleeping_stable":
    # Dormido estable → MACRO lens en rostro
    lens_size = 160
    roi = move_lens_to(face_position)
    result = yolo11n_160_int8_cpu.infer(roi)  # INT8 CPU (muy eficiente)
    # → Detecta: eyes_closed, head_position

elif person_state == "restless":
    # Inquieto → MEDIUM lens en cama
    lens_size = 320
    roi = move_lens_to(bed_center)
    result = yolo11s_320_fp16_gpu.infer(roi)  # FP16 GPU (más preciso)
    # → Detecta: body_position, arm_extended, blanket_off

elif person_state == "getting_up":
    # Levantándose → WIDE lens, contexto completo
    lens_size = 640
    roi = full_frame
    result = yolo11x_640_fp16_gpu.infer(roi)  # Máxima precisión
    # → Detecta: person, wheelchair, distance, obstacles
```

---

## 📈 Métricas Estimadas (i7-1195G7 + Intel Xe)

| Modelo | Device | Latencia | FPS | Uso RAM |
|--------|--------|----------|-----|---------|
| YOLOn 160 INT8 | CPU | ~8ms | ~125 | 10MB |
| YOLOs 320 INT8 | CPU | ~60ms | ~16 | 30MB |
| YOLOs 320 FP16 | GPU | ~30ms | ~33 | 30MB |
| YOLOx 640 FP16 | GPU | ~120ms | ~8 | 200MB |

**Nota:** Estas son estimaciones. Ejecutar benchmarks reales con `benchmark_cpu.py` y `benchmark_cross_device.py`.

---

## 🎸 Filosofía de Diseño

### "Complejidad por Diseño, no por Accidente"

#### ✅ Lo que SÍ hicimos:

1. **Un modelo óptimo por resolución**
   - MACRO (160): YOLOn → ligero, suficiente para objetos pequeños
   - MEDIUM (320): YOLOs → balance perfecto
   - WIDE (640): YOLOx → máxima calidad cuando se necesita

2. **Precisión según dispositivo**
   - INT8 CPU: Para modelos pequeños (macro, medium detection/cls)
   - FP16 GPU: Para modelos grandes o segmentación

3. **Simplicidad estructural**
   - 24 archivos totales (vs 225 si compiláramos todo)
   - Nomenclatura clara (lens → modelo → precisión)
   - Un script por tarea (5 scripts para 5 tareas)

#### ❌ Lo que NO hicimos (deliberadamente):

1. **NO compilar todos los tamaños (n,s,m,l,x)**
   - YOLOx @ 160px es desperdicio (overkill)
   - YOLOn @ 640px es insuficiente

2. **NO usar INT8 para segmentación**
   - Segmentación necesita precisión en máscaras
   - FP16 GPU es mínimo razonable

3. **NO crear 3 resoluciones para cada modelo**
   - 160, 320, 640 son suficientes
   - Más resoluciones = complejidad sin beneficio

---

## 🔄 Próximos Pasos

### 1. Calibración INT8 Completa (Opcional)

```bash
# Extraer frames de calibración
uv run extract_calibration_frames.py

# Calibrar modelos INT8 con NNCF
uv run calibrate_int8.py --model yolo11n --resolution 160
uv run calibrate_int8.py --model yolo11s --resolution 320
uv run calibrate_int8.py --model yolo11n-cls --resolution 160
uv run calibrate_int8.py --model yolo11s-cls --resolution 224
```

**Beneficio:** +2-3% accuracy, pero toma 5-10 min por modelo.

### 2. Inferencia y Benchmarks

```bash
# Probar detection
uv run inference_int8.py --model yolo11n --resolution 160 --device CPU

# Probar segmentation
uv run inference_int8.py --model yolo11s-seg --resolution 320 \
    --precision fp16 --device GPU

# Benchmarks
uv run benchmark_cpu.py  # Comparar CPU models
uv run benchmark_cross_device.py  # CPU vs GPU
```

### 3. Orquestador Completo

Crear script que integre:
- Scene Expert (gemelo digital del room)
- Selector de lentes (macro/medium/wide)
- Pipeline: detection → segmentation → classification → pose → obb
- Actualización de estado
- Decisión de qué tarea usar según contexto

---

## 📚 Referencias

- **YOLOv11 Docs:** https://docs.ultralytics.com/models/yolo11/
- **OpenVINO:** https://docs.openvino.ai/
- **NNCF:** https://github.com/openvinotoolkit/nncf
- **Manifiesto Visiona:** `CLAUDE.md`

---

## 🎯 Conclusión

**Pipeline Sauron Eye = 16 modelos estratégicos = 719MB**

vs

**Over-engineering = 135+ modelos = +5GB de desperdicio**

> "Un diseño limpio no es un diseño complejo, pero la complejidad se ataca con diseño."

---

*Generado: 2025-10-30*
*Co-Authored-By: Gaby <noreply@visiona.app>*
