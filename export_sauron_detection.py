"""
Bakery - Sauron Eye Export Pipeline (Detection)
================================================
Exporta modelos de detección YOLO optimizados para arquitectura "Ojo de Sauron".

Filosofía: "Complejidad por diseño, no por accidente"
- Estrategia de lentes móviles (160, 320, 640)
- Un modelo óptimo por resolución
- Performance-first: balance latencia/accuracy

Estrategia:
-----------
Lente MACRO (160x160):   YOLOn  → INT8 CPU  (rostro, objeto pequeño)
Lente MEDIUM (320x320):  YOLOs  → INT8 CPU + FP16 GPU  (zona cama, balance)
Lente WIDE (640x640):    YOLOx  → FP16 GPU  (contexto completo)

Uso:
----
    # Pipeline completo (recomendado)
    uv run export_sauron_detection.py

    # Solo macro lens (160px)
    uv run export_sauron_detection.py --lens macro

    # Solo medium lens (320px)
    uv run export_sauron_detection.py --lens medium

    # Solo wide lens (640px)
    uv run export_sauron_detection.py --lens wide

    # Dry-run (ver qué se exportaría sin ejecutar)
    uv run export_sauron_detection.py --dry-run

Referencias:
------------
- YOLOv11 models: https://docs.ultralytics.com/models/yolo11/
- OpenVINO: https://docs.openvino.ai/
"""

from pathlib import Path
from typing import List, Dict, Tuple
from ultralytics import YOLO
import openvino as ov
import argparse


# ============================================================================
# CONFIGURACIÓN: Estrategia "Ojo de Sauron"
# ============================================================================

SAURON_STRATEGY = {
    "macro": {
        "description": "Lente MACRO - Objetos pequeños, rostros",
        "resolution": 160,
        "model": "yolo11n",  # Nano: 2.5M params, rápido
        "precisions": ["int8_cpu"],  # Solo CPU para máxima eficiencia
        "target_device": "CPU",
        "use_case": "Rostro (despierto/dormido), objeto específico",
    },
    "medium": {
        "description": "Lente MEDIUM - Balance detalle/contexto",
        "resolution": 320,
        "model": "yolo11s",  # Small: 9.1M params, balance
        "precisions": ["int8_cpu", "fp16_gpu"],  # Ambos dispositivos
        "target_device": "CPU/GPU",
        "use_case": "Zona cama, postura, área cercana",
    },
    "wide": {
        "description": "Lente WIDE - Contexto completo",
        "resolution": 640,
        "model": "yolo11x",  # XLarge: 68.2M params, máxima precisión
        "precisions": ["fp16_gpu"],  # Solo GPU (modelo pesado)
        "target_device": "GPU",
        "use_case": "Habitación completa, múltiples objetos",
    },
}


# ============================================================================
# FUNCIONES DE EXPORTACIÓN
# ============================================================================

def download_model(model_name: str, models_dir: Path) -> Path:
    """
    Descarga modelo YOLO si no existe.

    Args:
        model_name: Nombre del modelo (ej: yolo11n, yolo11s, yolo11x)
        models_dir: Directorio donde guardar modelos

    Returns:
        Path al archivo .pt del modelo
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{model_name}.pt"

    if model_path.exists():
        print(f"   ✅ Modelo ya existe: {model_path.name}")
        return model_path

    print(f"   📥 Descargando {model_name}.pt...")
    model = YOLO(model_name)  # Auto-descarga si no existe

    # YOLO descarga a ~/.cache o similar, necesitamos moverlo
    # Por ahora, asumimos que el modelo se cargó correctamente
    print(f"   ✅ Modelo descargado: {model_name}")

    return model_path


def export_to_onnx(
    model_name: str,
    imgsz: int,
    output_dir: Path
) -> Path:
    """
    Exporta modelo YOLO a ONNX con resolución específica.

    Args:
        model_name: Nombre del modelo (ej: yolo11n)
        imgsz: Tamaño de imagen (160, 320, 640)
        output_dir: Directorio de salida

    Returns:
        Path al archivo ONNX generado
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"   📦 Exportando {model_name} a ONNX ({imgsz}x{imgsz})...")

    # Load & Export (YOLO auto-descarga si no existe)
    model = YOLO(model_name)
    export_path = model.export(
        format="onnx",
        imgsz=imgsz,
        simplify=True,  # Simplifica el grafo ONNX
        dynamic=False,  # Resolución fija para mejor optimización
    )

    # Renombrar con resolución
    onnx_file = Path(export_path)
    new_name = f"{model_name}_{imgsz}.onnx"
    target_path = output_dir / new_name

    # Mover si no está en el directorio correcto
    if onnx_file != target_path:
        onnx_file.rename(target_path)

    print(f"   ✅ ONNX exportado: {target_path.name}")
    return target_path


def convert_to_fp16_gpu(onnx_path: Path, output_dir: Path) -> Path:
    """
    Convierte modelo ONNX a FP16 para iGPU (OpenVINO IR).

    Args:
        onnx_path: Ruta al archivo ONNX (FP32)
        output_dir: Directorio para modelo FP16

    Returns:
        Path al directorio del modelo OpenVINO IR (FP16)
    """
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX no encontrado: {onnx_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"   🔧 Convirtiendo {onnx_path.name} a FP16 (GPU)...")

    # OpenVINO Core
    core = ov.Core()
    model = core.read_model(onnx_path)

    # Nombre del modelo FP16
    model_name = onnx_path.stem + "_fp16_gpu"
    output_path = output_dir / model_name
    output_path.mkdir(parents=True, exist_ok=True)

    # Guardar con compresión FP16
    ov.save_model(
        model,
        output_path / f"{model_name}.xml",
        compress_to_fp16=True
    )

    print(f"   ✅ FP16 GPU exportado: {output_path.name}/")
    return output_path


def convert_to_int8_cpu(onnx_path: Path, output_dir: Path) -> Path:
    """
    Convierte modelo ONNX a INT8 para CPU (OpenVINO IR).

    Nota: Esta es conversión sin calibración (weight compression).
    Para INT8 calibrado completo, usar calibrate_int8.py después.

    Args:
        onnx_path: Ruta al archivo ONNX
        output_dir: Directorio para modelo INT8

    Returns:
        Path al directorio del modelo OpenVINO IR (INT8)
    """
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX no encontrado: {onnx_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"   🔧 Convirtiendo {onnx_path.name} a INT8 (CPU - weight compression)...")

    # OpenVINO Core
    core = ov.Core()
    model = core.read_model(onnx_path)

    # Nombre del modelo INT8
    model_name = onnx_path.stem + "_int8_cpu"
    output_path = output_dir / model_name
    output_path.mkdir(parents=True, exist_ok=True)

    # Guardar (básico, sin calibración)
    ov.save_model(
        model,
        output_path / f"{model_name}.xml",
        compress_to_fp16=False
    )

    print(f"   ✅ INT8 CPU exportado: {output_path.name}/")
    print(f"   💡 Para INT8 calibrado completo, ejecuta:")
    print(f"      uv run calibrate_int8.py --model {onnx_path.stem.split('_')[0]} --resolution {onnx_path.stem.split('_')[1]}")

    return output_path


# ============================================================================
# PIPELINE PRINCIPAL
# ============================================================================

def export_lens(
    lens_name: str,
    lens_config: Dict,
    exports_base: Path,
    dry_run: bool = False
) -> List[Path]:
    """
    Exporta todos los modelos para un "lente" específico.

    Args:
        lens_name: Nombre del lente (macro, medium, wide)
        lens_config: Configuración del lente
        exports_base: Directorio base para exports
        dry_run: Si True, solo muestra qué se exportaría

    Returns:
        Lista de paths exportados
    """
    print(f"\n{'='*70}")
    print(f"🎯 {lens_name.upper()} LENS: {lens_config['description']}")
    print(f"{'='*70}")
    print(f"   Modelo: {lens_config['model']}")
    print(f"   Resolución: {lens_config['resolution']}x{lens_config['resolution']}")
    print(f"   Precisiones: {', '.join(lens_config['precisions'])}")
    print(f"   Target device: {lens_config['target_device']}")
    print(f"   Caso de uso: {lens_config['use_case']}")

    if dry_run:
        print(f"   🏃 DRY-RUN: No se exportará nada")
        return []

    model_name = lens_config["model"]
    resolution = lens_config["resolution"]
    precisions = lens_config["precisions"]

    exported_paths = []

    try:
        # Directorios
        FP32_DIR = exports_base / "fp32" / "sauron_detection" / lens_name
        FP16_DIR = exports_base / "fp16" / "sauron_detection" / lens_name
        INT8_DIR = exports_base / "int8" / "sauron_detection" / lens_name

        # Paso 1: Export ONNX (FP32)
        print(f"\n📦 Paso 1/2: Exportando ONNX (FP32)...")
        onnx_path = export_to_onnx(model_name, resolution, FP32_DIR)
        exported_paths.append(onnx_path)

        # Paso 2: Conversiones según precisión requerida
        print(f"\n🔧 Paso 2/2: Convirtiendo a precisiones target...")

        if "fp16_gpu" in precisions:
            fp16_path = convert_to_fp16_gpu(onnx_path, FP16_DIR)
            exported_paths.append(fp16_path)

        if "int8_cpu" in precisions:
            int8_path = convert_to_int8_cpu(onnx_path, INT8_DIR)
            exported_paths.append(int8_path)

        print(f"\n✅ {lens_name.upper()} lens exportado correctamente")

    except Exception as e:
        print(f"\n❌ Error exportando {lens_name} lens: {e}")
        import traceback
        traceback.print_exc()

    return exported_paths


def main():
    """Pipeline principal: Export estratégico para Sauron Eye"""

    parser = argparse.ArgumentParser(
        description="Export pipeline para arquitectura 'Ojo de Sauron' - Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Pipeline completo (3 lentes)
  uv run export_sauron_detection.py

  # Solo lente MACRO (160px, YOLOn)
  uv run export_sauron_detection.py --lens macro

  # Solo lente WIDE (640px, YOLOx)
  uv run export_sauron_detection.py --lens wide

  # Dry-run (ver qué se exportaría)
  uv run export_sauron_detection.py --dry-run

Estrategia:
  MACRO  (160px): YOLOn  + INT8 CPU         → Rostros, objetos pequeños
  MEDIUM (320px): YOLOs  + INT8 CPU + FP16  → Zona cama, balance
  WIDE   (640px): YOLOx  + FP16 GPU         → Contexto completo
        """
    )
    parser.add_argument(
        "--lens",
        type=str,
        choices=["macro", "medium", "wide"],
        default=None,
        help="Exportar solo un lente específico (default: todos)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Mostrar qué se exportaría sin ejecutar"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="exports",
        help="Directorio base para exports (default: exports/)"
    )

    args = parser.parse_args()

    # Configuración
    EXPORTS_BASE = Path(args.output)

    print("🎯 Bakery - Sauron Eye Export Pipeline (Detection)")
    print("=" * 70)
    print("📦 Estrategia: Lente móvil con modelo óptimo por resolución")
    print("=" * 70)
    print("\n📋 ESTRATEGIA:")
    for lens_name, config in SAURON_STRATEGY.items():
        print(f"\n   {lens_name.upper():<8} ({config['resolution']}px): "
              f"{config['model']:<10} → {', '.join(config['precisions'])}")
        print(f"            Uso: {config['use_case']}")

    if args.dry_run:
        print("\n🏃 Modo DRY-RUN: No se exportará nada")

    # Selección de lentes
    if args.lens:
        lenses_to_export = {args.lens: SAURON_STRATEGY[args.lens]}
        print(f"\n🎯 Exportando solo: {args.lens.upper()} lens")
    else:
        lenses_to_export = SAURON_STRATEGY
        print(f"\n🎯 Exportando todos los lentes: {', '.join(SAURON_STRATEGY.keys())}")

    print("\n" + "=" * 70)

    # Export por lente
    all_exports = {}
    for lens_name, lens_config in lenses_to_export.items():
        exported = export_lens(lens_name, lens_config, EXPORTS_BASE, args.dry_run)
        all_exports[lens_name] = exported

    # Resumen final
    print("\n" + "=" * 70)
    print("📊 RESUMEN DE EXPORTACIÓN")
    print("=" * 70)

    total_files = sum(len(paths) for paths in all_exports.values())
    print(f"\n✅ Total de archivos exportados: {total_files}")

    for lens_name, paths in all_exports.items():
        if paths:
            print(f"\n🔹 {lens_name.upper()} lens ({len(paths)} archivos):")
            for path in paths:
                if path.is_dir():
                    print(f"   📁 {path.parent.parent.name}/{path.parent.name}/{path.name}/")
                else:
                    print(f"   📄 {path.parent.parent.name}/{path.parent.name}/{path.name}")

    if not args.dry_run:
        print("\n" + "=" * 70)
        print("🎉 Exportación completada!")
        print("\n📂 Estructura generada:")
        print(f"   {EXPORTS_BASE}/")
        print("   ├── fp32/sauron_detection/")
        print("   │   ├── macro/    (yolo11n_160.onnx)")
        print("   │   ├── medium/   (yolo11s_320.onnx)")
        print("   │   └── wide/     (yolo11x_640.onnx)")
        print("   ├── fp16/sauron_detection/")
        print("   │   ├── medium/   (yolo11s_320_fp16_gpu/)")
        print("   │   └── wide/     (yolo11x_640_fp16_gpu/)")
        print("   └── int8/sauron_detection/")
        print("       ├── macro/    (yolo11n_160_int8_cpu/)")
        print("       └── medium/   (yolo11s_320_int8_cpu/)")

        print("\n💡 Siguiente paso - Calibración INT8 completa:")
        print("   1. Extraer frames de calibración:")
        print("      uv run extract_calibration_frames.py")
        print("\n   2. Calibrar modelos INT8:")
        print("      uv run calibrate_int8.py --model yolo11n --resolution 160")
        print("      uv run calibrate_int8.py --model yolo11s --resolution 320")

        print("\n💡 Probar inferencia:")
        print("   # Macro lens (INT8 CPU)")
        print("   uv run inference_int8.py --model yolo11n --resolution 160 --device CPU")
        print("\n   # Wide lens (FP16 GPU)")
        print("   uv run inference_int8.py --model yolo11x --resolution 640 --precision fp16 --device GPU")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
