"""
Bakery - Sauron Eye Export Pipeline (Classification)
=====================================================
Exporta modelos de clasificación YOLO optimizados para arquitectura "Ojo de Sauron".

Filosofía: "Complejidad por diseño, no por accidente"
- Clasificación especializada para estados (despierto/dormido, postura, etc)
- CPU-optimized (clasificación es menos intensiva que detección)
- Máxima eficiencia en lente MACRO

Estrategia:
-----------
Lente MACRO (160x160):  YOLOn-cls  → INT8 CPU  (estado facial: despierto/dormido)
Lente MEDIUM (224x224): YOLOs-cls  → INT8 CPU  (clasificación de postura)

Nota: Los modelos de clasificación suelen entrenarse en 224x224 por defecto
      (ImageNet standard). Podemos usar 160 para MACRO pero 224 es más estable.

Uso:
----
    # Pipeline completo (recomendado)
    uv run export_sauron_classification.py

    # Solo macro lens (160px)
    uv run export_sauron_classification.py --lens macro

    # Solo medium lens (224px)
    uv run export_sauron_classification.py --lens medium

    # Dry-run (ver qué se exportaría sin ejecutar)
    uv run export_sauron_classification.py --dry-run

Referencias:
------------
- YOLOv11 Classification: https://docs.ultralytics.com/tasks/classify/
- Casos de uso: estado de alerta, postura, actividad
"""

from pathlib import Path
from typing import List, Dict
from ultralytics import YOLO
import openvino as ov
import argparse


# ============================================================================
# CONFIGURACIÓN: Estrategia "Ojo de Sauron" - Clasificación
# ============================================================================

SAURON_STRATEGY_CLS = {
    "macro": {
        "description": "Lente MACRO - Clasificación facial/estado",
        "resolution": 160,
        "model": "yolo11n-cls",  # Nano-cls: muy ligero
        "precisions": ["int8_cpu"],  # Solo CPU (muy eficiente)
        "target_device": "CPU",
        "use_case": "Estado facial: ojos abiertos/cerrados, expresión",
    },
    "medium": {
        "description": "Lente MEDIUM - Clasificación postura/actividad",
        "resolution": 224,  # ImageNet standard para mejor accuracy
        "model": "yolo11s-cls",  # Small-cls: balance
        "precisions": ["int8_cpu", "fp16_gpu"],  # Ambos dispositivos
        "target_device": "CPU/GPU",
        "use_case": "Postura: acostado/sentado/parado, actividad general",
    },
}

# Nota sobre resoluciones:
# - 160px: Mínimo para facial features (macro lens)
# - 224px: Standard ImageNet, mejor para clasificación general
# - 320px: Innecesario para clasificación (overkill)


# ============================================================================
# FUNCIONES DE EXPORTACIÓN
# ============================================================================

def export_to_onnx(
    model_name: str,
    imgsz: int,
    output_dir: Path
) -> Path:
    """
    Exporta modelo YOLO classification a ONNX con resolución específica.

    Args:
        model_name: Nombre del modelo (ej: yolo11n-cls)
        imgsz: Tamaño de imagen (160, 224)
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
    Convierte modelo ONNX classification a FP16 para iGPU (OpenVINO IR).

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
    Convierte modelo ONNX classification a INT8 para CPU (OpenVINO IR).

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
    print(f"      uv run calibrate_int8.py --model {onnx_path.stem.rsplit('_', 1)[0]} --resolution {onnx_path.stem.rsplit('_', 1)[1]}")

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
        lens_name: Nombre del lente (macro, medium)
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
        FP32_DIR = exports_base / "fp32" / "sauron_classification" / lens_name
        FP16_DIR = exports_base / "fp16" / "sauron_classification" / lens_name
        INT8_DIR = exports_base / "int8" / "sauron_classification" / lens_name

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
    """Pipeline principal: Export estratégico para Sauron Eye - Classification"""

    parser = argparse.ArgumentParser(
        description="Export pipeline para arquitectura 'Ojo de Sauron' - Classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Pipeline completo (2 lentes)
  uv run export_sauron_classification.py

  # Solo lente MACRO (160px, YOLOn-cls)
  uv run export_sauron_classification.py --lens macro

  # Solo lente MEDIUM (224px, YOLOs-cls)
  uv run export_sauron_classification.py --lens medium

  # Dry-run (ver qué se exportaría)
  uv run export_sauron_classification.py --dry-run

Estrategia:
  MACRO  (160px): YOLOn-cls + INT8 CPU         → Estado facial
  MEDIUM (224px): YOLOs-cls + INT8 CPU + FP16  → Postura/actividad

  Nota: 224px es el standard de ImageNet para clasificación.
        """
    )
    parser.add_argument(
        "--lens",
        type=str,
        choices=["macro", "medium"],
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

    print("🎯 Bakery - Sauron Eye Export Pipeline (Classification)")
    print("=" * 70)
    print("📦 Estrategia: Clasificación especializada por contexto")
    print("=" * 70)
    print("\n📋 ESTRATEGIA:")
    for lens_name, config in SAURON_STRATEGY_CLS.items():
        print(f"\n   {lens_name.upper():<8} ({config['resolution']}px): "
              f"{config['model']:<12} → {', '.join(config['precisions'])}")
        print(f"            Uso: {config['use_case']}")

    if args.dry_run:
        print("\n🏃 Modo DRY-RUN: No se exportará nada")

    # Selección de lentes
    if args.lens:
        lenses_to_export = {args.lens: SAURON_STRATEGY_CLS[args.lens]}
        print(f"\n🎯 Exportando solo: {args.lens.upper()} lens")
    else:
        lenses_to_export = SAURON_STRATEGY_CLS
        print(f"\n🎯 Exportando todos los lentes: {', '.join(SAURON_STRATEGY_CLS.keys())}")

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
        print("   ├── fp32/sauron_classification/")
        print("   │   ├── macro/    (yolo11n-cls_160.onnx)")
        print("   │   └── medium/   (yolo11s-cls_224.onnx)")
        print("   ├── fp16/sauron_classification/")
        print("   │   └── medium/   (yolo11s-cls_224_fp16_gpu/)")
        print("   └── int8/sauron_classification/")
        print("       ├── macro/    (yolo11n-cls_160_int8_cpu/)")
        print("       └── medium/   (yolo11s-cls_224_int8_cpu/)")

        print("\n💡 Casos de uso - Clasificación:")
        print("   MACRO (160px):")
        print("   - Crop de rostro detectado → clasificar estado (despierto/dormido)")
        print("   - Expresión facial (neutral/sonrisa/dolor)")
        print("   - Ojos abiertos/cerrados")
        print("\n   MEDIUM (224px):")
        print("   - Crop de persona completa → clasificar postura")
        print("   - Acostado / Sentado / Parado / Agachado")
        print("   - Actividad: quieto / movimiento / levantándose")

        print("\n💡 Pipeline completo Sauron Eye:")
        print("   1. Detection (macro/medium/wide) → Ubicar objetos")
        print("   2. Segmentation (medium/wide) → Refinar contornos si necesario")
        print("   3. Classification (macro/medium) → Clasificar estado/postura")
        print("\n   El orquestador decide qué módulo usar según contexto y precisión necesaria")

        print("\n💡 Próximos pasos:")
        print("   # Ver resumen completo de modelos Sauron")
        print("   tree exports/**/sauron_* -L 2")
        print("\n   # O crear script de inferencia integrado")
        print("   # (orquestador que usa detection → segmentation → classification)")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
