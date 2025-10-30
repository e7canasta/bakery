"""
Bakery - Sauron Eye Export Pipeline (Segmentation)
===================================================
Exporta modelos de segmentación YOLO optimizados para arquitectura "Ojo de Sauron".

Filosofía: "Complejidad por diseño, no por accidente"
- Segmentación para análisis detallado de escena
- GPU-only (segmentación es computacionalmente intensiva)
- Balance precisión/latencia

Estrategia:
-----------
Lente MEDIUM (320x320):  YOLOs-seg  → FP16 GPU  (zona cama, objetos cercanos)
Lente WIDE (640x640):    YOLOm-seg  → FP16 GPU  (habitación completa, alta precisión)

Nota: No incluimos MACRO (160px) porque segmentación en resolución tan baja pierde
      demasiado detalle en las máscaras. 320px es el mínimo razonable.

Uso:
----
    # Pipeline completo (recomendado)
    uv run export_sauron_segmentation.py

    # Solo medium lens (320px)
    uv run export_sauron_segmentation.py --lens medium

    # Solo wide lens (640px)
    uv run export_sauron_segmentation.py --lens wide

    # Dry-run (ver qué se exportaría sin ejecutar)
    uv run export_sauron_segmentation.py --dry-run

Referencias:
------------
- YOLOv11 Segmentation: https://docs.ultralytics.com/tasks/segment/
- Instance segmentation para tracking de objetos (silla, almohada, persona)
"""

from pathlib import Path
from typing import List, Dict
from ultralytics import YOLO
import openvino as ov
import argparse


# ============================================================================
# CONFIGURACIÓN: Estrategia "Ojo de Sauron" - Segmentación
# ============================================================================

SAURON_STRATEGY_SEG = {
    "medium": {
        "description": "Lente MEDIUM - Segmentación zona cercana",
        "resolution": 320,
        "model": "yolo11s-seg",  # Small-seg: 9.4M params + seg head
        "precisions": ["fp16_gpu"],  # Solo GPU (segmentación es pesada)
        "target_device": "GPU",
        "use_case": "Segmentar objetos en zona cama (persona, almohada, sábana)",
    },
    "wide": {
        "description": "Lente WIDE - Segmentación escena completa",
        "resolution": 640,
        "model": "yolo11m-seg",  # Medium-seg: 25.9M params + seg head, balance
        "precisions": ["fp16_gpu"],  # Solo GPU
        "target_device": "GPU",
        "use_case": "Segmentación detallada habitación (silla, cama, muebles, persona)",
    },
}

# Nota sobre modelos:
# - yolo11n-seg: Muy rápido pero baja precisión de máscaras
# - yolo11s-seg: Balance razonable para 320px ✅
# - yolo11m-seg: Mejor calidad máscaras para 640px ✅
# - yolo11l-seg: Más lento, no justifica en este contexto
# - yolo11x-seg: Demasiado lento para tiempo real


# ============================================================================
# FUNCIONES DE EXPORTACIÓN
# ============================================================================

def export_to_onnx(
    model_name: str,
    imgsz: int,
    output_dir: Path
) -> Path:
    """
    Exporta modelo YOLO segmentation a ONNX con resolución específica.

    Args:
        model_name: Nombre del modelo (ej: yolo11s-seg)
        imgsz: Tamaño de imagen (320, 640)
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
    Convierte modelo ONNX segmentation a FP16 para iGPU (OpenVINO IR).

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
        lens_name: Nombre del lente (medium, wide)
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
        FP32_DIR = exports_base / "fp32" / "sauron_segmentation" / lens_name
        FP16_DIR = exports_base / "fp16" / "sauron_segmentation" / lens_name

        # Paso 1: Export ONNX (FP32)
        print(f"\n📦 Paso 1/2: Exportando ONNX (FP32)...")
        onnx_path = export_to_onnx(model_name, resolution, FP32_DIR)
        exported_paths.append(onnx_path)

        # Paso 2: Conversiones según precisión requerida
        print(f"\n🔧 Paso 2/2: Convirtiendo a precisiones target...")

        if "fp16_gpu" in precisions:
            fp16_path = convert_to_fp16_gpu(onnx_path, FP16_DIR)
            exported_paths.append(fp16_path)

        print(f"\n✅ {lens_name.upper()} lens exportado correctamente")

    except Exception as e:
        print(f"\n❌ Error exportando {lens_name} lens: {e}")
        import traceback
        traceback.print_exc()

    return exported_paths


def main():
    """Pipeline principal: Export estratégico para Sauron Eye - Segmentation"""

    parser = argparse.ArgumentParser(
        description="Export pipeline para arquitectura 'Ojo de Sauron' - Segmentation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Pipeline completo (2 lentes)
  uv run export_sauron_segmentation.py

  # Solo lente MEDIUM (320px, YOLOs-seg)
  uv run export_sauron_segmentation.py --lens medium

  # Solo lente WIDE (640px, YOLOm-seg)
  uv run export_sauron_segmentation.py --lens wide

  # Dry-run (ver qué se exportaría)
  uv run export_sauron_segmentation.py --dry-run

Estrategia:
  MEDIUM (320px): YOLOs-seg + FP16 GPU → Zona cama, objetos cercanos
  WIDE   (640px): YOLOm-seg + FP16 GPU → Habitación completa, alta precisión

  Nota: No se incluye MACRO (160px) porque las máscaras de segmentación
        pierden demasiado detalle en resoluciones tan bajas.
        """
    )
    parser.add_argument(
        "--lens",
        type=str,
        choices=["medium", "wide"],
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

    print("🎯 Bakery - Sauron Eye Export Pipeline (Segmentation)")
    print("=" * 70)
    print("📦 Estrategia: Lente móvil con segmentación instance-aware")
    print("=" * 70)
    print("\n📋 ESTRATEGIA:")
    for lens_name, config in SAURON_STRATEGY_SEG.items():
        print(f"\n   {lens_name.upper():<8} ({config['resolution']}px): "
              f"{config['model']:<14} → {', '.join(config['precisions'])}")
        print(f"            Uso: {config['use_case']}")

    if args.dry_run:
        print("\n🏃 Modo DRY-RUN: No se exportará nada")

    # Selección de lentes
    if args.lens:
        lenses_to_export = {args.lens: SAURON_STRATEGY_SEG[args.lens]}
        print(f"\n🎯 Exportando solo: {args.lens.upper()} lens")
    else:
        lenses_to_export = SAURON_STRATEGY_SEG
        print(f"\n🎯 Exportando todos los lentes: {', '.join(SAURON_STRATEGY_SEG.keys())}")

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
        print("   ├── fp32/sauron_segmentation/")
        print("   │   ├── medium/   (yolo11s-seg_320.onnx)")
        print("   │   └── wide/     (yolo11m-seg_640.onnx)")
        print("   └── fp16/sauron_segmentation/")
        print("       ├── medium/   (yolo11s-seg_320_fp16_gpu/)")
        print("       └── wide/     (yolo11m-seg_640_fp16_gpu/)")

        print("\n💡 Casos de uso - Segmentación:")
        print("   MEDIUM (320px):")
        print("   - Segmentar persona en cama (contorno corporal)")
        print("   - Detectar objetos cercanos (almohada, control, vaso)")
        print("   - Tracking de postura (área ocupada en cama)")
        print("\n   WIDE (640px):")
        print("   - Segmentación completa de habitación")
        print("   - Muebles (cama, silla, mesa)")
        print("   - Zonas de riesgo (distancia silla-cama)")
        print("   - Oclusiones (objetos bloqueando acceso)")

        print("\n💡 Integración con Detection:")
        print("   1. Detection (YOLOn/s/x) → Ubicar objetos (bbox)")
        print("   2. Segmentation (YOLOs/m-seg) → Refinar contornos (mask)")
        print("   3. Orquestador decide cuándo usar cada uno según necesidad")

        print("\n💡 Próximos pasos:")
        print("   # Exportar modelos de clasificación")
        print("   uv run export_sauron_classification.py")
        print("\n   # O probar inferencia de segmentación")
        print("   uv run inference_int8.py --model yolo11s-seg --resolution 320 \\")
        print("       --precision fp16 --device GPU")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
