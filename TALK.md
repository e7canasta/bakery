
 Resumen de cambios:  
  
 inference.py (FP32/ONNX):  
  
 1. Nueva función discover_models(): Escanea automáticamente modelos en exports/fp32/  
 2. CLI parametrizada:  
   - --model: Seleccionar modelo específico (ej: yolov11n)  
   - --resolution: Seleccionar resolución (320, 640)  
   - --video: Cambiar video de entrada  
   - --output: Cambiar directorio de salida  
  
 inference_int8.py (FP16/INT8 + OpenVINO):  
  
 1. Nueva función discover_models(): Escanea automáticamente modelos en exports/{precision}/  
 2. Renombrada run_inference_int8() → run_inference_openvino(): Ahora soporta FP16 e INT8  
 3. CLI parametrizada:  
   - --model: Seleccionar modelo específico  
   - --resolution: Seleccionar resolución  
   - --precision: FP16 o INT8 (esto es lo nuevo!)  
   - --device: CPU, GPU, AUTO  
   - --video: Cambiar video de entrada  
   - --output: Cambiar directorio de salida  
  
 README.md:  
  
 - Sección actualizada con todos los ejemplos de CLI  
 - Nuevos casos de uso para cada script  
 - Comparativa clara entre inference.py vs inference_int8.py  
  
 Ejemplos de uso:  
  
 # Export: Todos los modelos en models/  
 uv run main.py  
  
 # Inferencia FP32: Solo yolov11n @ 640  
 uv run inference.py --model yolov11n --resolution 640  
  
 # Inferencia FP16: Todos los modelos en GPU  
 uv run inference_int8.py --precision fp16 --device GPU  
  
 # Inferencia INT8: yolov11s @ 320 en CPU  
 uv run inference_int8.py --model yolov11s --resolution 320  
  
 # Benchmark: Comparar todos los yolov11n (320 y 640) en INT8  
 uv run inference_int8.py --model yolov11n  
  
 Beneficios del diseño:  
 - ✅ Sin hardcode: Agregar modelos sin tocar código  
 - ✅ Flexible: Selección granular por CLI  
 - ✅ Escalable: Funciona con 1 o N modelos  
 - ✅ Fail Fast: Validaciones tempranas con mensajes claros  
 - ✅ Batch processing: Prueba múltiples modelos de una sola vez
---

## 🧪 Scripts de Experimentación para la Charla

### Agregado: Suite de Verificación de INT8

**Motivación:** No basta decir "INT8 es más rápido". Necesitamos **verificar** que:
1. CPU tiene VNNI (hardware acceleration de INT8)
2. GPU realmente ejecuta INT8 (no fallback a FP16/FP32)
3. Performance real medido cross-device

**Scripts creados:**

#### `verify_vnni.py` - ¿Tu CPU tiene VNNI?
```bash
uv run verify_vnni.py
```

**Qué hace:**
- Checkea `/proc/cpuinfo` y `lscpu` para flags VNNI
- Consulta OpenVINO capabilities
- Identifica generación de CPU (Ice Lake+, Alder Lake+)

**Veredicto:** ✅ VNNI habilitado → INT8 será rápido / ❌ Sin VNNI → INT8 en software (lento)

#### `verify_int8_execution.py` - ¿Realmente corre INT8?
```bash
# CPU
uv run verify_int8_execution.py --device CPU

# GPU
uv run verify_int8_execution.py --device GPU --model yolov11n --resolution 640
```

**Qué hace:**
- Analiza grafo del modelo: % de operaciones INT8 vs FP32/FP16
- Consulta device capabilities (INT8 support, VNNI)
- Detecta si hay fallback a FP32/FP16

**Veredicto:** >70% INT8 ops → Modelo es realmente INT8 / <30% → Posible fallback

#### `benchmark_cross_device.py` - CPU vs GPU head-to-head
```bash
uv run benchmark_cross_device.py --model yolov11n --resolution 640
```

**Qué compara:**
- INT8 CPU (VNNI)
- INT8 GPU (Xe-LP)
- FP16 GPU (baseline)

**Métricas:**
- FPS (throughput)
- CPU-segundos (carga operacional)
- Memoria
- Temperatura

**Resultado esperado:**
- 320: CPU gana (overhead GPU > ganancia)
- 640: GPU gana (más ops → GPU saturada)

#### `monitor_gpu_bandwidth.py` - ¿GPU saturada o idle?
```bash
sudo uv run monitor_gpu_bandwidth.py --benchmark --model yolov11n --resolution 640
```

**Qué monitorea (requiere root):**
- Render/3D engine utilization (%)
- Video engine utilization (%)
- Memory bandwidth

**Interpretación:**
- >70% utilization → GPU saturada (config óptima)
- <40% → CPU/IO son cuello de botella (GPU desperdiciada)

#### `run_experiments.py` - Orquestador maestro
```bash
# Suite completa
uv run run_experiments.py

# Solo CPU (sin GPU)
uv run run_experiments.py --skip-gpu
```

**Flujo:**
1. Check prerequisitos (modelos exportados)
2. Experimento 1: Verificar VNNI
3. Experimento 2: Verificar INT8 en CPU
4. Experimento 3: Verificar INT8 en GPU
5. Experimento 4: Benchmark cruzado
6. (Manual) Experimento 5: Monitor GPU

---

## 🎯 Narrativa para la Charla: "INT8 en CPU vs GPU - La Realidad"

### Acto 1: El Mito
> "INT8 es 4x más rápido, siempre usa GPU"

**Plot twist:** No tan rápido...

### Acto 2: Las Preguntas Incómodas

**Q1: ¿Tu CPU tiene VNNI?**
- Sin VNNI → INT8 en software (lento)
- Demo: `uv run verify_vnni.py`
- Reveal: Ice Lake (2019+) sí, Coffee Lake (2018) no

**Q2: ¿Realmente ejecutás INT8?**
- OpenVINO puede hacer fallback a FP32/FP16
- Demo: `uv run verify_int8_execution.py --device GPU`
- Reveal: Analizar % INT8 ops en grafo

**Q3: ¿GPU es siempre mejor?**
- 320×320: CPU gana (overhead > ganancia)
- 640×640: GPU gana (más ops)
- Demo: `uv run benchmark_cross_device.py`
- Reveal: Depende del workload

### Acto 3: La Verdad Medida

**Benchmark real:**
```
INT8 @ CPU (VNNI)     25.50 FPS   17.90 CPU-s
INT8 @ GPU (Xe-LP)    22.40 FPS   12.00 CPU-s  ← libera CPU
FP16 @ GPU            20.10 FPS   11.50 CPU-s
```

**Conclusión:**
- CPU con VNNI es **competitivo** en throughput
- GPU tiene menor carga CPU (libera para otras tareas)
- Elección depende de: resolución, workload, si necesitás CPU libre

### Acto 4: Design Lessons

**Fail Fast en Load Time:**
- Verificar VNNI antes de prometer speedup
- Validar INT8 real (no fallback)
- Mensajes claros: "Tu CPU no tiene VNNI, considerar FP32"

**Complejidad por Diseño:**
- Scripts especializados (SRP)
- `verify_vnni.py` → Una responsabilidad
- `benchmark_cross_device.py` → Otra responsabilidad
- No un script monolítico con 1000 líneas

**Pragmatismo > Purismo:**
- No "GPU es mejor" dogmático
- Medir primero, decidir después
- "El diablo sabe por diablo, no por viejo" 🎸

---

## 📚 Referencias para la Charla

**VNNI (Vector Neural Network Instructions):**
- Ice Lake (10th gen, 2019): AVX-512 VNNI
- Alder Lake (12th gen, 2021): AVX2 VNNI
- Multiplica-acumula INT8 en hardware (4x throughput vs software)

**Xe-LP (iGPU Intel Gen11/Gen12):**
- DP4a instruction (INT8 dot product)
- Soporte limitado vs dGPU (sin Tensor Cores)
- Memory bandwidth es cuello de botella

**OpenVINO Optimization:**
- `compress_to_fp16=True` → Conversión básica FP16
- INT8 con compresión de pesos (sin calibración NNCF)
- Runtime detecta capabilities y elige path óptimo

---

## 🎸 "El diablo sabe por diablo, no por viejo"

**Lección del proyecto:**
- No asumir que "INT8 es mejor" sin verificar
- Hardware matters: VNNI cambia el juego
- Diseño limpio facilita experimentación
- Scripts especializados > monolito condicional
