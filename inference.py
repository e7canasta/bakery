"""
Bakery - Inference Test
========================
Prueba modelos ONNX exportados con video de prueba.

Filosofía: "Complejidad por diseño, no por accidente"
- Comparación clara entre resoluciones
- Métricas de performance medibles
- Fail fast: validaciones tempranas
- Selección dinámica de modelos por CLI
"""

from pathlib import Path
from ultralytics import YOLO
import time
import argparse
from typing import List


def discover_models(
    base_dir: Path,
    model_name: str = None,
    resolution: int = None
) -> List[Path]:
    """
    Descubre modelos ONNX (FP32) disponibles en exports/.

    Args:
        base_dir: Directorio base (exports/fp32)
        model_name: Nombre del modelo (ej: yolov11n) o None para todos
        resolution: Resolución (320, 640) o None para todas

    Returns:
        Lista de paths a modelos ONNX encontrados

    Raises:
        ValueError: Si no se encuentran modelos
    """
    if not base_dir.exists():
        raise FileNotFoundError(f"Directorio no encontrado: {base_dir}")

    models = []

    # Si se especifica modelo, buscar solo en esa carpeta
    if model_name:
        model_dir = base_dir / model_name
        if not model_dir.exists():
            raise FileNotFoundError(f"Modelo no encontrado: {model_name}")

        # Buscar por resolución o todas
        if resolution:
            onnx_file = model_dir / f"{model_name}_{resolution}.onnx"
            if onnx_file.exists():
                models.append(onnx_file)
        else:
            models.extend(sorted(model_dir.glob("*.onnx")))

    else:
        # Buscar todos los modelos
        for model_dir in sorted(base_dir.iterdir()):
            if not model_dir.is_dir():
                continue

            if resolution:
                onnx_file = model_dir / f"{model_dir.name}_{resolution}.onnx"
                if onnx_file.exists():
                    models.append(onnx_file)
            else:
                models.extend(sorted(model_dir.glob("*.onnx")))

    if not models:
        raise ValueError(
            f"No se encontraron modelos ONNX en {base_dir} "
            f"(modelo={model_name}, resolución={resolution})"
        )

    return models


def validate_files(video_path: str, model_paths: List[Path]) -> None:
    """
    Valida que archivos necesarios existan.

    Fail Fast: Error temprano si falta algo.
    """
    # Validar video
    video = Path(video_path)
    if not video.exists():
        raise FileNotFoundError(f"Video no encontrado: {video_path}")

    # Validar modelos
    for model_path in model_paths:
        if not model_path.exists():
            raise FileNotFoundError(f"Modelo no encontrado: {model_path}")


def run_inference(model_path: Path, video_path: str, output_dir: Path) -> dict:
    """
    Ejecuta inferencia en video con modelo específico.

    Args:
        model_path: Ruta al modelo ONNX
        video_path: Ruta al video
        output_dir: Directorio para resultados

    Returns:
        Dict con métricas de performance
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = model_path.stem
    print(f"\n🎬 Procesando con: {model_name}")
    print("-" * 60)

    # Cargar modelo
    model = YOLO(model_path)

    # Output video path
    output_video = output_dir / f"output_{model_name}.mp4"

    # Track tiempo
    start_time = time.time()

    # Inferencia en video
    results = model.predict(
        source=video_path,
        save=True,
        project=str(output_dir),
        name=model_name,
        conf=0.25,  # Confidence threshold
        iou=0.45,   # IoU threshold para NMS
        verbose=False,
    )

    elapsed_time = time.time() - start_time

    # Calcular métricas
    total_frames = len(results)
    fps = total_frames / elapsed_time if elapsed_time > 0 else 0
    avg_detections = sum(len(r.boxes) for r in results) / total_frames

    metrics = {
        "model": model_name,
        "total_frames": total_frames,
        "elapsed_time": elapsed_time,
        "fps": fps,
        "avg_detections": avg_detections,
        "output_path": output_dir / model_name / f"{Path(video_path).stem}.mp4"
    }

    print(f"⏱️  Tiempo total: {elapsed_time:.2f}s")
    print(f"🎞️  FPS: {fps:.2f}")
    print(f"📦 Detecciones promedio: {avg_detections:.1f} por frame")
    print(f"💾 Video guardado: {metrics['output_path']}")

    return metrics


def compare_models(metrics_list: list[dict]) -> None:
    """
    Compara métricas entre modelos.

    Muestra tabla comparativa de performance.
    """
    print("\n" + "=" * 60)
    print("📊 COMPARACIÓN DE MODELOS")
    print("=" * 60)
    print(f"{'Modelo':<25} {'FPS':<10} {'Detecciones':<15} {'Tiempo':<10}")
    print("-" * 60)

    for metrics in metrics_list:
        print(
            f"{metrics['model']:<25} "
            f"{metrics['fps']:<10.2f} "
            f"{metrics['avg_detections']:<15.1f} "
            f"{metrics['elapsed_time']:<10.2f}s"
        )

    # Mejor FPS
    best_fps = max(metrics_list, key=lambda x: x['fps'])
    print("\n🏆 Mejor FPS: " + best_fps['model'])


def main():
    """Pipeline de inferencia: valida → procesa → compara"""

    # Parse argumentos
    parser = argparse.ArgumentParser(
        description="Inferencia con modelos ONNX (FP32)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Todos los modelos, todas las resoluciones
  uv run inference.py

  # Solo yolov11n, todas las resoluciones
  uv run inference.py --model yolov11n

  # Solo resolución 320, todos los modelos
  uv run inference.py --resolution 320

  # Modelo específico con resolución específica
  uv run inference.py --model yolov11n --resolution 640

  # Cambiar video de entrada
  uv run inference.py --video mi_video.mp4
        """
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Nombre del modelo (ej: yolov11n, yolov11s). Si no se especifica, prueba todos."
    )
    parser.add_argument(
        "--resolution",
        type=int,
        choices=[320, 640],
        default=None,
        help="Resolución del modelo (320 o 640). Si no se especifica, prueba todas."
    )
    parser.add_argument(
        "--video",
        type=str,
        default="videos/vehicles-1280x720.mp4",
        help="Ruta al video de entrada"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results",
        help="Directorio de salida para resultados"
    )

    args = parser.parse_args()

    # Configuración
    VIDEO_PATH = args.video
    OUTPUT_DIR = Path(args.output)
    EXPORTS_DIR = Path("exports/fp32")

    print("🎯 Bakery - Inference Test (FP32/ONNX)")
    print("=" * 70)
    print(f"📹 Video: {VIDEO_PATH}")
    print(f"📂 Buscando modelos en: {EXPORTS_DIR}")
    if args.model:
        print(f"🎯 Modelo: {args.model}")
    if args.resolution:
        print(f"📐 Resolución: {args.resolution}")

    # Descubrir modelos
    try:
        MODELS = discover_models(EXPORTS_DIR, args.model, args.resolution)
        print(f"\n📦 Modelos encontrados: {len(MODELS)}")
        for model in MODELS:
            print(f"   - {model.parent.name}/{model.name}")

    except (FileNotFoundError, ValueError) as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Tip: Ejecuta 'uv run main.py' para exportar modelos primero")
        return

    # Fail Fast: Validar archivos
    try:
        validate_files(VIDEO_PATH, MODELS)
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        return

    print("\n✅ Archivos validados")
    print("=" * 70)

    # Inferencia por modelo
    all_metrics = []
    for model_path in MODELS:
        try:
            metrics = run_inference(model_path, VIDEO_PATH, OUTPUT_DIR)
            all_metrics.append(metrics)
        except Exception as e:
            print(f"❌ Error con {model_path.name}: {e}")
            continue

    # Comparar resultados
    if all_metrics:
        compare_models(all_metrics)

    print("\n" + "=" * 70)
    print("🎉 Inferencia completada!")


if __name__ == "__main__":
    main()
