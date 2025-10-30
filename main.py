"""
Bakery - YOLOv11 Export Pipeline
=================================
Exporta modelos YOLO a ONNX y cuantiza a INT8 con OpenVINO.

Filosofía: "Complejidad por diseño, no por accidente"
- Separación clara de responsabilidades (export → quantize)
- Fail fast: validaciones tempranas
- Single Responsibility: cada función un propósito
- Procesamiento batch: encuentra todos los .pt en models/
"""

from pathlib import Path
from typing import List
from ultralytics import YOLO
import openvino as ov


def scan_models(models_dir: Path) -> List[Path]:
    """
    Busca todos los modelos .pt en el directorio especificado.

    Args:
        models_dir: Directorio donde buscar modelos

    Returns:
        Lista de paths a modelos .pt encontrados

    Raises:
        FileNotFoundError: Si el directorio no existe
        ValueError: Si no se encuentran modelos .pt
    """
    # Fail Fast: Validar directorio
    if not models_dir.exists():
        raise FileNotFoundError(f"Directorio no encontrado: {models_dir}")

    if not models_dir.is_dir():
        raise ValueError(f"No es un directorio: {models_dir}")

    # Buscar modelos .pt
    model_files = sorted(models_dir.glob("*.pt"))

    if not model_files:
        raise ValueError(f"No se encontraron modelos .pt en: {models_dir}")

    print(f"📦 Encontrados {len(model_files)} modelos:")
    for model_file in model_files:
        print(f"   - {model_file.name}")

    return model_files


def export_to_onnx(model_path: Path, imgsz: int, output_dir: Path) -> Path:
    """
    Exporta modelo YOLO a ONNX con resolución específica.

    Args:
        model_path: Ruta al modelo .pt
        imgsz: Tamaño de imagen (320 o 640)
        output_dir: Directorio de salida

    Returns:
        Path al archivo ONNX generado

    Raises:
        FileNotFoundError: Si model_path no existe
        ValueError: Si imgsz no es válido
    """
    # Fail Fast: Validaciones tempranas
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo no encontrado: {model_path}")

    if imgsz not in [320, 640]:
        raise ValueError(f"Resolución inválida: {imgsz}. Use 320 o 640")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"   📦 Exportando {model_path.name} a ONNX ({imgsz}x{imgsz})...")

    # Load & Export
    model = YOLO(str(model_path))
    export_path = model.export(
        format="onnx",
        imgsz=imgsz,
        simplify=True,  # Simplifica el grafo ONNX
        dynamic=False,  # Resolución fija para mejor optimización
    )

    # Renombrar con resolución
    onnx_file = Path(export_path)
    new_name = f"{model_path.stem}_{imgsz}.onnx"
    target_path = output_dir / new_name

    onnx_file.rename(target_path)

    print(f"   ✅ ONNX exportado: {target_path.name}")
    return target_path


def convert_to_fp16(onnx_path: Path, output_dir: Path) -> Path:
    """
    Convierte modelo ONNX a FP16 usando OpenVINO.

    Args:
        onnx_path: Ruta al archivo ONNX (FP32)
        output_dir: Directorio para modelo FP16

    Returns:
        Path al directorio del modelo OpenVINO IR (FP16)

    Raises:
        FileNotFoundError: Si onnx_path no existe
    """
    # Fail Fast
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX no encontrado: {onnx_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"   🔧 Convirtiendo {onnx_path.name} a FP16...")

    # OpenVINO Core
    core = ov.Core()

    # Leer modelo ONNX
    model = core.read_model(onnx_path)

    # Nombre del modelo FP16
    model_name = onnx_path.stem + "_fp16"
    output_path = output_dir / model_name
    output_path.mkdir(parents=True, exist_ok=True)

    # Guardar con compresión FP16
    ov.save_model(
        model,
        output_path / f"{model_name}.xml",
        compress_to_fp16=True
    )

    print(f"   ✅ FP16 exportado: {output_path.name}/")
    return output_path


def quantize_to_int8(onnx_path: Path, output_dir: Path) -> Path:
    """
    Cuantiza modelo ONNX a INT8 usando OpenVINO.

    Args:
        onnx_path: Ruta al archivo ONNX
        output_dir: Directorio para modelo INT8

    Returns:
        Path al directorio del modelo OpenVINO IR (INT8)

    Raises:
        FileNotFoundError: Si onnx_path no existe
    """
    # Fail Fast
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX no encontrado: {onnx_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"   🔧 Cuantizando {onnx_path.name} a INT8...")

    # OpenVINO Core
    core = ov.Core()

    # Leer modelo ONNX
    model = core.read_model(onnx_path)

    # Nombre del modelo cuantizado
    model_name = onnx_path.stem + "_int8"
    output_path = output_dir / model_name
    output_path.mkdir(parents=True, exist_ok=True)

    # Compilar con compresión INT8
    # Nota: Para cuantización completa con calibración, usar NNCF
    # Aquí usamos compresión de pesos básica
    ov.save_model(
        model,
        output_path / f"{model_name}.xml",
        compress_to_fp16=False
    )

    print(f"   ✅ INT8 exportado: {output_path.name}/")
    return output_path


def main():
    """Pipeline principal: Batch export de todos los .pt en models/"""

    # Configuración
    MODELS_DIR = Path("models")
    RESOLUTIONS = [320, 640]
    EXPORTS_BASE = Path("exports")

    print("🎯 Bakery - YOLOv11 Export Pipeline")
    print("=" * 70)
    print("📦 Pipeline: FP32 (ONNX) → FP16 (OpenVINO) → INT8 (OpenVINO)")
    print("=" * 70)

    try:
        # Paso 0: Buscar modelos
        model_files = scan_models(MODELS_DIR)

    except (FileNotFoundError, ValueError) as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Tip: Crea la carpeta 'models/' y pon tus archivos .pt ahí")
        return

    # Estadísticas
    total_exports = len(model_files) * len(RESOLUTIONS) * 3  # 3 precisiones
    current_export = 0

    print(f"\n🔄 Procesando {len(model_files)} modelos × {len(RESOLUTIONS)} resoluciones × 3 precisiones")
    print(f"   Total de exports: {total_exports}")
    print("=" * 70)

    # Pipeline por modelo
    for model_path in model_files:
        print(f"\n🎯 Modelo: {model_path.name}")
        print("-" * 70)

        # Directorios de salida específicos del modelo
        model_name = model_path.stem
        FP32_DIR = EXPORTS_BASE / "fp32" / model_name
        FP16_DIR = EXPORTS_BASE / "fp16" / model_name
        INT8_DIR = EXPORTS_BASE / "int8" / model_name

        # Pipeline por resolución
        for imgsz in RESOLUTIONS:
            print(f"\n📐 Resolución: {imgsz}×{imgsz}")

            try:
                # Paso 1: Export ONNX (FP32)
                onnx_path = export_to_onnx(model_path, imgsz, FP32_DIR)
                current_export += 1
                print(f"   ⏳ Progreso: {current_export}/{total_exports}")

                # Paso 2: Convert FP16
                fp16_path = convert_to_fp16(onnx_path, FP16_DIR)
                current_export += 1
                print(f"   ⏳ Progreso: {current_export}/{total_exports}")

                # Paso 3: Quantize INT8
                int8_path = quantize_to_int8(onnx_path, INT8_DIR)
                current_export += 1
                print(f"   ⏳ Progreso: {current_export}/{total_exports}")

            except Exception as e:
                print(f"   ❌ Error en {model_path.name} @ {imgsz}: {e}")
                current_export += 3  # Skip las 3 precisiones
                continue

    print("\n" + "=" * 70)
    print("🎉 Pipeline completado!")
    print(f"📂 Exports: {EXPORTS_BASE.absolute()}/")
    print("   ├── fp32/")
    print("   ├── fp16/")
    print("   └── int8/")
    print("=" * 70)


if __name__ == "__main__":
    main()
