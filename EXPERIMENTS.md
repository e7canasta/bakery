# 🧪 Experimentos de Verificación INT8 - Guía Ejecutiva

## 🎯 Objetivo

Verificar empíricamente que:
1. **CPU tiene aceleración hardware INT8 (VNNI)**
2. **GPU realmente ejecuta INT8** (no fallback a FP16/FP32)
3. **Performance real** medido cross-device con métricas objetivas

## 📋 Pre-requisitos

```bash
# 1. Exportar modelos (si no lo hiciste)
uv run main.py

# 2. Verificar que tengas modelos INT8 y FP16
ls -la exports/int8/
ls -la exports/fp16/

# 3. Verificar video de test
ls -la videos/vehicles-1280x720.mp4
```

## 🚀 Quick Start

### Opción A: Suite completa (recomendado)

```bash
# Todo automatizado (CPU + GPU)
uv run run_experiments.py

# Solo CPU (si no tenés iGPU)
uv run run_experiments.py --skip-gpu

# Modelo específico
uv run run_experiments.py --model yolov11n --resolution 640
```

### Opción B: Experimentos individuales

#### 1️⃣ Verificar VNNI en CPU (2 min)

```bash
uv run verify_vnni.py
```

**Qué esperar:**
- ✅ Si tenés Ice Lake (2019+) o Alder Lake (2021+): VNNI habilitado
- ❌ Si tenés Coffee Lake (2018) o anterior: Sin VNNI

**Por qué importa:**
- Con VNNI: INT8 será ~2-4x más rápido que FP32
- Sin VNNI: INT8 en software (puede ser más lento que FP32)

---

#### 2️⃣ Verificar INT8 en CPU (3 min)

```bash
uv run verify_int8_execution.py --device CPU
```

**Qué esperar:**
```
📊 Analizando grafo del modelo...
   INT8 ops: 120 (80.0%)  ← Buscamos >70%
   FP16 ops: 20 (13.3%)
   FP32 ops: 10 (6.7%)

✅ MODELO ES REALMENTE INT8
✅ CPU TIENE VNNI
```

**Interpretación:**
- **>70% INT8 ops:** Modelo es realmente INT8 ✅
- **30-70%:** Parcialmente INT8 (normal, primeras/últimas capas son FP32)
- **<30%:** Posible fallback, revisar

---

#### 3️⃣ Verificar INT8 en GPU (3 min)

```bash
uv run verify_int8_execution.py --device GPU --model yolov11n --resolution 640
```

**Qué esperar:**
```
✅ GPU SOPORTA INT8
   Device: Intel(R) UHD Graphics 630 (iGPU)

📌 INT8 ops: 75.2%
```

**Plot twist esperado:**
- iGPU Intel (Xe-LP) tiene soporte **parcial** de INT8
- DP4a instruction existe, pero sin Tensor Cores
- Memory bandwidth puede ser limitante

---

#### 4️⃣ Benchmark Cruzado (10-15 min)

```bash
uv run benchmark_cross_device.py --model yolov11n --resolution 640
```

**Qué esperar:**

**Escenario A: Resolución 320 (baja)**
```
INT8 @ CPU    25.50 FPS  ← Winner (VNNI)
INT8 @ GPU    20.40 FPS  (overhead GPU > ganancia)
FP16 @ GPU    18.10 FPS
```
**Conclusión:** CPU gana en 320 (workload chico)

**Escenario B: Resolución 640 (alta)**
```
INT8 @ GPU    22.40 FPS  ← Winner (saturada)
INT8 @ CPU    14.20 FPS
FP16 @ GPU    20.10 FPS
```
**Conclusión:** GPU gana en 640 (más ops paralelas)

**Métrica clave: CPU-segundos**
```
INT8 @ CPU    17.90 CPU-s  (CPU ocupada 85%)
INT8 @ GPU    12.00 CPU-s  (CPU ocupada 45%) ← Libera CPU
```

---

#### 5️⃣ Monitor de GPU (Avanzado, 5 min)

**Requiere root y `intel-gpu-tools`:**

```bash
# Instalar (si no lo tenés)
sudo pacman -S intel-gpu-tools  # Arch
sudo apt install intel-gpu-tools  # Ubuntu

# Ejecutar
sudo uv run monitor_gpu_bandwidth.py --benchmark --model yolov11n --resolution 640
```

**Qué esperar:**
```
Render utilization: 78.5%  ← Buscamos >70%
Video utilization: 2.1%

✅ GPU BIEN SATURADA
   - Throughput limitado por GPU (no por CPU/IO)
```

**Interpretación:**
- **>70%:** GPU es cuello de botella (config óptima) ✅
- **40-70%:** Parcialmente utilizada, considerar batch size mayor
- **<40%:** CPU/IO son cuello de botella, GPU desperdiciada ❌

---

## 📊 Tabla de Decisión

| Escenario | Resolución | VNNI | Recomendación |
|-----------|------------|------|---------------|
| Edge device, baja latencia | 320 | ✅ Sí | **INT8 CPU** (25 FPS, baja latencia) |
| Edge device, baja latencia | 320 | ❌ No | **FP32 CPU** (INT8 sin VNNI es lento) |
| Edge device, throughput | 640 | ✅ Sí | **INT8 CPU o GPU** (competencia pareja) |
| Servidor, batch processing | 640 | ✅ Sí | **INT8 GPU** (libera CPU para otras tareas) |
| Laptop, multitasking | 640 | ✅ Sí | **INT8 GPU** (menor carga CPU = más battery life) |

---

## 🎯 Checklist para la Charla

Antes de presentar, verificar:

- [ ] **Experimento 1:** VNNI habilitado en tu CPU
- [ ] **Experimento 2:** Modelo INT8 tiene >70% INT8 ops
- [ ] **Experimento 3:** GPU soporta INT8 (aunque sea parcialmente)
- [ ] **Experimento 4:** Benchmark cross-device ejecutado
- [ ] **Números reales:** Copiar tabla de resultados para slides
- [ ] **Screenshots:** Capturar outputs de verify_vnni.py y benchmark

**Narrativa sugerida:**

1. **Setup:** "Tenemos INT8 exportado, ¿pero realmente funciona?"
2. **Reveal 1:** "Verificamos VNNI → ✅ Mi CPU tiene Ice Lake"
3. **Reveal 2:** "Analizamos grafo → 80% INT8 ops, es real"
4. **Reveal 3:** "Benchmark → CPU gana en 320, GPU en 640"
5. **Conclusión:** "No hay silver bullet, depende del workload"

---

## 🔍 Troubleshooting

### "No se encontraron modelos INT8"
```bash
# Exportar modelos primero
uv run main.py
```

### "GPU no disponible"
```bash
# Verificar que OpenVINO detecta GPU
uv run check_devices.py

# Si falla, instalar drivers
sudo pacman -S intel-compute-runtime intel-media-driver  # Arch
sudo apt install intel-opencl-icd intel-media-va-driver  # Ubuntu
```

### "intel_gpu_top: command not found"
```bash
sudo pacman -S intel-gpu-tools  # Arch
sudo apt install intel-gpu-tools  # Ubuntu
```

### "VNNI no detectado pero CPU es reciente"
- Verificar que CPU es realmente Ice Lake+ (lscpu | grep "Model name")
- Algunos Xeon/mobile chips pueden no tener VNNI
- Ejecutar: `cat /proc/cpuinfo | grep flags | head -1`

---

## 📚 Referencias Rápidas

**Generaciones Intel con VNNI:**
- Ice Lake (10th gen, 2019): AVX-512 VNNI
- Tiger Lake (11th gen, 2020): AVX-512 VNNI
- Alder Lake (12th gen, 2021): AVX2 VNNI (P-cores)
- Raptor Lake (13th gen, 2022): AVX2 VNNI

**iGPU Intel con INT8:**
- Gen9 (Skylake, 2015): ❌ Sin INT8
- Gen11 (Ice Lake, 2019): ✅ DP4a (INT8 básico)
- Xe-LP (Tiger Lake, 2020): ✅ DP4a (INT8 mejorado)
- Xe-HPG (Arc, 2022): ✅ XMX engines (INT8 nativo)

---

## 🎸 "El diablo sabe por diablo, no por viejo"

**Design lessons aplicados:**

1. **Fail Fast:** Verificar VNNI antes de prometer speedup
2. **SRP:** Cada script tiene una responsabilidad
3. **Pragmatismo:** Medir primero, decidir después
4. **Mensajes claros:** "Sin VNNI, considerar FP32" (no tecnicismos)

**No hacer:**
- ❌ Asumir "INT8 es mejor" sin verificar hardware
- ❌ Script monolítico de 2000 líneas
- ❌ Dogmatismo "GPU es siempre mejor"

**Sí hacer:**
- ✅ Scripts especializados y componibles
- ✅ Validaciones tempranas con feedback claro
- ✅ Decisiones basadas en datos, no en hype

---

**Próximo paso:** Ejecutar `uv run run_experiments.py` y copiar outputs para la charla.
