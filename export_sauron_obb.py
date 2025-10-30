"""
Bakery - Sauron Eye Export Pipeline (OBB - Oriented Bounding Boxes)
====================================================================
Exporta modelos OBB optimizados para arquitectura "Ojo de Sauron".

Filosofía: "Complejidad por diseño, no por accidente"
- Bounding boxes rotados para objetos con orientación
- GPU-optimized (OBB es más complejo que detection estándar)
- Casos de uso específicos donde orientación importa

Estrategia:
-----------
Lente MEDIUM (320x320):  YOLOs-obb  → FP16 GPU  (objetos cercanos con orientación)
Lente WIDE (640x640):    YOLOm-obb  → FP16 GPU  (escena completa, ángulos precisos)

Nota: OBB es útil cuando la orientación del objeto importa:
      - Silla de ruedas en ángulo
      - Cama rotada
      - Objetos caídos/volcados
      Para objetos sin orientación relevante, usar Detection estándar.

Casos de Uso:
-------------
- Silla de ruedas: detectar ángulo exacto respecto a cama
- Objetos caídos: detectar si objeto está volcado/inclinado
- Planificación de rutas: calcular espacio libre considerando orientación
- Ergonomía: ángulo de muebles respecto a accesos

Uso:
----
    # Pipeline completo (recomendado)
    uv run export_sauron_obb.py

    # Solo medium lens (320px)
    uv run export_sauron_obb.py --lens medium

    # Solo wide lens (640px)
    uv run export_sauron_obb.py --lens wide

    # Dry-run (ver qué se exportaría sin ejecutar)
    uv run export_sauron_obb.py --dry-run

Referencias:
------------
- YOLOv11 OBB: https://docs.ultralytics.com/tasks/obb/
- OBB format: [cx, cy, w, h, angle] (centro, ancho, alto, ángulo de rotación)
"""

from pathlib import Path
from typing import List, Dict
from ultralytics import YOLO
import openvino as ov
import argparse


# ============================================================================
# CONFIGURACIÓN: Estrategia "Ojo de Sauron" - OBB
# ============================================================================

SAURON_STRATEGY_OBB = {
    "medium": {
        "description": "Lente MEDIUM - OBB zona cercana",
        "resolution": 320,
        "model": "yolo11s-obb",  # Small-obb: 9.4M params + obb head
        "precisions": ["fp16_gpu"],  # Solo GPU (OBB es más complejo)
        "target_device": "GPU",
        "use_case": "Objetos cercanos con orientación (silla, objetos en mesa)",
    },
    "wide": {
        "description": "Lente WIDE - OBB escena completa",
        "resolution": 640,
        "model": "yolo11m-obb",  # Medium-obb: 25.9M params + obb head
        "precisions": ["fp16_gpu"],  # Solo GPU
        "target_device": "GPU",
        "use_case": "OBB detallado: ángulos precisos, planificación de espacio",
    },
}

# Nota sobre cuándo usar OBB vs Detection:
# - OBB: Cuando orientación importa (silla de ruedas, muebles, objetos caídos)
# - Detection: Cuando solo importa ubicación (persona, objetos verticales)
#
# OBB es más lento que Detection (~20-30% overhead), usar solo cuando necesario.


# ============================================================================
# FUNCIONES DE EXPORTACIÓN
# ============================================================================

def export_to_onnx(
    model_name: str,
    imgsz: int,
    output_dir: Path
) -> Path:
    """
    Exporta modelo YOLO OBB a ONNX con resolución específica.

    Args:
        model_name: Nombre del modelo (ej: yolo11s-obb)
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
    Convierte modelo ONNX OBB a FP16 para iGPU (OpenVINO IR).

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
        FP32_DIR = exports_base / "fp32" / "sauron_obb" / lens_name
        FP16_DIR = exports_base / "fp16" / "sauron_obb" / lens_name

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
    """Pipeline principal: Export estratégico para Sauron Eye - OBB"""

    parser = argparse.ArgumentParser(
        description="Export pipeline para arquitectura 'Ojo de Sauron' - Oriented Bounding Boxes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Pipeline completo (2 lentes)
  uv run export_sauron_obb.py

  # Solo lente MEDIUM (320px, YOLOs-obb)
  uv run export_sauron_obb.py --lens medium

  # Solo lente WIDE (640px, YOLOm-obb)
  uv run export_sauron_obb.py --lens wide

  # Dry-run (ver qué se exportaría)
  uv run export_sauron_obb.py --dry-run

Estrategia:
  MEDIUM (320px): YOLOs-obb + FP16 GPU → Objetos cercanos con orientación
  WIDE   (640px): YOLOm-obb + FP16 GPU → OBB detallado, ángulos precisos

  Nota: OBB es más lento que Detection estándar (~20-30% overhead).
        Usar solo cuando orientación del objeto es relevante.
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

    print("🎯 Bakery - Sauron Eye Export Pipeline (Oriented Bounding Boxes)")
    print("=" * 70)
    print("📦 Estrategia: OBB para objetos con orientación relevante")
    print("=" * 70)
    print("\n📋 ESTRATEGIA:")
    for lens_name, config in SAURON_STRATEGY_OBB.items():
        print(f"\n   {lens_name.upper():<8} ({config['resolution']}px): "
              f"{config['model']:<12} → {', '.join(config['precisions'])}")
        print(f"            Uso: {config['use_case']}")

    if args.dry_run:
        print("\n🏃 Modo DRY-RUN: No se exportará nada")

    # Selección de lentes
    if args.lens:
        lenses_to_export = {args.lens: SAURON_STRATEGY_OBB[args.lens]}
        print(f"\n🎯 Exportando solo: {args.lens.upper()} lens")
    else:
        lenses_to_export = SAURON_STRATEGY_OBB
        print(f"\n🎯 Exportando todos los lentes: {', '.join(SAURON_STRATEGY_OBB.keys())}")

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
        print("   ├── fp32/sauron_obb/")
        print("   │   ├── medium/   (yolo11s-obb_320.onnx)")
        print("   │   └── wide/     (yolo11m-obb_640.onnx)")
        print("   └── fp16/sauron_obb/")
        print("       ├── medium/   (yolo11s-obb_320_fp16_gpu/)")
        print("       └── wide/     (yolo11m-obb_640_fp16_gpu/)")

        print("\n💡 Casos de uso - OBB (Oriented Bounding Boxes):")
        print("   MEDIUM (320px):")
        print("   - Silla de ruedas: ángulo respecto a cama")
        print("   - Objetos en mesa: orientación para acceso")
        print("   - Detección de objetos caídos/volcados")
        print("\n   WIDE (640px):")
        print("   - OBB detallado de muebles (cama, silla, mesa)")
        print("   - Planificación de rutas considerando orientación")
        print("   - Análisis de espacio libre con ángulos precisos")
        print("   - Ergonomía: ángulo de accesos")

        print("\n💡 OBB vs Detection estándar:")
        print("   Detection: [x1, y1, x2, y2] → bbox alineado a ejes")
        print("   OBB:       [cx, cy, w, h, angle] → bbox rotado")
        print("\n   Usa OBB cuando:")
        print("   - Orientación del objeto importa (silla, cama, objetos caídos)")
        print("   - Necesitas ángulo exacto para planificación")
        print("   - Objetos alargados que rotan (silla de ruedas)")
        print("\n   Usa Detection cuando:")
        print("   - Solo importa ubicación (persona, objetos verticales)")
        print("   - Necesitas máxima velocidad")

        print("\n💡 Integración con Detection:")
        print("   1. Detection → Ubicar objetos rápido (bbox estándar)")
        print("   2. OBB → Refinar ángulo solo para objetos relevantes")
        print("   3. Orquestador decide cuándo usar cada uno")

        print("\n💡 Pipeline completo Sauron Eye:")
        print("   5 tareas disponibles:")
        print("   1. Detection       (ubicación)")
        print("   2. Segmentation    (contornos)")
        print("   3. Classification  (estado/postura)")
        print("   4. Pose            (keypoints)")
        print("   5. OBB             (orientación)")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
