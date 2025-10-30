"""
Bakery - Calibration Dataset Extractor
========================================
Extrae frames uniformemente distribuidos de un video para calibración INT8.

Filosofía: "Complejidad por diseño, no por accidente"
- Dataset representativo: frames distribuidos uniformemente
- Múltiples resoluciones: 320x320 y 640x640 pre-procesados
- Fail fast: validaciones tempranas
- Reutilizable: genera dataset una vez, calibra N modelos

Uso:
    # Extraer 300 frames para calibración
    uv run extract_calibration_frames.py --num-frames 300

    # Custom video
    uv run extract_calibration_frames.py --video mi_video.mp4 --num-frames 500
"""

from pathlib import Path
import cv2
import numpy as np
import argparse
from typing import Tuple


def letterbox(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114)
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Resize imagen manteniendo aspect ratio (letterbox).

    Returns:
        img: Imagen resized con padding
        ratio: Ratio de resize
        (dw, dh): Padding aplicado
    """
    shape = img.shape[:2]  # current shape [height, width]

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    # Compute padding
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    return img, r, (dw, dh)


def preprocess_for_yolo(img: np.ndarray, input_size: int) -> np.ndarray:
    """
    Pre-procesa imagen para inferencia YOLO.

    Args:
        img: Imagen BGR (OpenCV)
        input_size: Tamaño del input (320 o 640)

    Returns:
        Tensor listo para inferencia [1, 3, H, W]
    """
    # Letterbox resize
    img_resized, _, _ = letterbox(img, new_shape=(input_size, input_size))

    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

    # Normalize to [0, 1]
    img_norm = img_rgb.astype(np.float32) / 255.0

    # HWC to CHW
    img_chw = np.transpose(img_norm, (2, 0, 1))

    # Add batch dimension
    img_batch = np.expand_dims(img_chw, axis=0)

    return img_batch


def extract_frames(
    video_path: str,
    num_frames: int,
    output_dir: Path,
    resolutions: list = [320, 640]
) -> dict:
    """
    Extrae frames uniformemente distribuidos del video.

    Args:
        video_path: Ruta al video
        num_frames: Número de frames a extraer
        output_dir: Directorio de salida
        resolutions: Resoluciones para pre-procesar (320, 640)

    Returns:
        Dict con estadísticas de extracción
    """
    # Fail Fast: Validar video
    video_file = Path(video_path)
    if not video_file.exists():
        raise FileNotFoundError(f"Video no encontrado: {video_path}")

    # Crear directorios de salida
    output_dir.mkdir(parents=True, exist_ok=True)

    # Directorios por resolución
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(exist_ok=True)

    resolution_dirs = {}
    for res in resolutions:
        res_dir = output_dir / f"preprocessed_{res}"
        res_dir.mkdir(exist_ok=True)
        resolution_dirs[res] = res_dir

    print(f"📹 Abriendo video: {video_path}")

    # Abrir video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    # Propiedades del video
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"📊 Video info:")
    print(f"   Total frames: {total_video_frames}")
    print(f"   FPS: {fps:.2f}")
    print(f"   Resolución: {width}x{height}")

    # Validar num_frames
    if num_frames > total_video_frames:
        print(f"⚠️  Solicitaste {num_frames} frames, pero el video tiene {total_video_frames}")
        num_frames = total_video_frames
        print(f"   Usando {num_frames} frames")

    # Calcular índices de frames uniformemente distribuidos
    if num_frames == total_video_frames:
        frame_indices = list(range(total_video_frames))
    else:
        step = total_video_frames / num_frames
        frame_indices = [int(i * step) for i in range(num_frames)]

    print(f"\n🔄 Extrayendo {num_frames} frames uniformemente distribuidos...")
    print(f"   Guardando en: {output_dir}")

    extracted_count = 0
    for idx, frame_idx in enumerate(frame_indices):
        # Seek to frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if not ret:
            print(f"⚠️  No se pudo leer frame {frame_idx}")
            continue

        # Guardar frame raw (para visualización)
        raw_path = raw_dir / f"frame_{idx:04d}.jpg"
        cv2.imwrite(str(raw_path), frame)

        # Pre-procesar para cada resolución
        for res in resolutions:
            # Pre-procesar
            preprocessed = preprocess_for_yolo(frame, res)

            # Guardar como .npy (para calibración NNCF)
            npy_path = resolution_dirs[res] / f"frame_{idx:04d}.npy"
            np.save(npy_path, preprocessed)

        extracted_count += 1

        # Progress
        if (idx + 1) % 50 == 0:
            print(f"   Progreso: {idx + 1}/{num_frames}")

    cap.release()

    stats = {
        "video_path": video_path,
        "total_video_frames": total_video_frames,
        "extracted_frames": extracted_count,
        "resolutions": resolutions,
        "output_dir": str(output_dir),
    }

    print(f"\n✅ Extracción completada!")
    print(f"   Frames extraídos: {extracted_count}")
    print(f"   Raw frames: {raw_dir}/")
    for res in resolutions:
        print(f"   Preprocessed {res}x{res}: {resolution_dirs[res]}/")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Extrae frames de video para calibración INT8",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Extraer 300 frames (default recomendado)
  uv run extract_calibration_frames.py

  # Extraer 500 frames para mejor calibración
  uv run extract_calibration_frames.py --num-frames 500

  # Custom video
  uv run extract_calibration_frames.py --video mi_video.mp4

  # Solo resolución 320
  uv run extract_calibration_frames.py --resolutions 320
        """
    )
    parser.add_argument(
        "--video",
        type=str,
        default="videos/vehicles-1280x720.mp4",
        help="Ruta al video de entrada"
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=300,
        help="Número de frames a extraer (default: 300, recomendado 300-1000)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="calibration_data",
        help="Directorio de salida para frames"
    )
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs="+",
        default=[320, 640],
        choices=[320, 640],
        help="Resoluciones para pre-procesar (default: 320 640)"
    )

    args = parser.parse_args()

    print("🎯 Bakery - Calibration Dataset Extractor")
    print("=" * 70)

    try:
        stats = extract_frames(
            video_path=args.video,
            num_frames=args.num_frames,
            output_dir=Path(args.output),
            resolutions=args.resolutions
        )

        print("\n" + "=" * 70)
        print("📊 RESUMEN")
        print("=" * 70)
        print(f"Video: {stats['video_path']}")
        print(f"Total frames en video: {stats['total_video_frames']}")
        print(f"Frames extraídos: {stats['extracted_frames']}")
        print(f"Resoluciones: {stats['resolutions']}")
        print(f"\n💡 Siguiente paso:")
        print("   uv run calibrate_int8.py")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
