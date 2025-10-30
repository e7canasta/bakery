"""
Bakery - FP16 Inference Test (iGPU)
====================================
Prueba modelos FP16 (OpenVINO IR) en Intel iGPU.

Filosofía: "Complejidad por diseño, no por accidente"
- FP16 optimizado para iGPU Intel Xe
- Pre/post-processing explícito
- Métricas de performance medibles
- Comparación directa: FP32 vs FP16 en GPU

Uso típico:
    # Todos los modelos FP16 en iGPU
    uv run inference_fp16.py

    # Modelo específico
    uv run inference_fp16.py --model yolov11n

    # Resolución específica
    uv run inference_fp16.py --resolution 320
"""

from pathlib import Path
import openvino as ov
import cv2
import numpy as np
import time
import argparse
from typing import Tuple, List


def discover_models(
    base_dir: Path,
    model_name: str = None,
    resolution: int = None
) -> List[Path]:
    """
    Descubre modelos FP16 (OpenVINO IR) disponibles en exports/fp16/.

    Args:
        base_dir: Directorio base (exports/fp16)
        model_name: Nombre del modelo (ej: yolov11n) o None para todos
        resolution: Resolución (320, 640) o None para todas

    Returns:
        Lista de paths a archivos .xml de modelos encontrados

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
            model_subdir = model_dir / f"{model_name}_{resolution}_fp16"
            xml_file = model_subdir / f"{model_name}_{resolution}_fp16.xml"
            if xml_file.exists():
                models.append(xml_file)
        else:
            # Todas las resoluciones
            for subdir in sorted(model_dir.iterdir()):
                if subdir.is_dir():
                    xml_file = subdir / f"{subdir.name}.xml"
                    if xml_file.exists():
                        models.append(xml_file)

    else:
        # Buscar todos los modelos
        for model_dir in sorted(base_dir.iterdir()):
            if not model_dir.is_dir():
                continue

            if resolution:
                model_subdir = model_dir / f"{model_dir.name}_{resolution}_fp16"
                xml_file = model_subdir / f"{model_dir.name}_{resolution}_fp16.xml"
                if xml_file.exists():
                    models.append(xml_file)
            else:
                # Todas las resoluciones
                for subdir in sorted(model_dir.iterdir()):
                    if subdir.is_dir():
                        xml_file = subdir / f"{subdir.name}.xml"
                        if xml_file.exists():
                            models.append(xml_file)

    if not models:
        raise ValueError(
            f"No se encontraron modelos FP16 en {base_dir} "
            f"(modelo={model_name}, resolución={resolution})"
        )

    return models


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


def preprocess(img: np.ndarray, input_shape: Tuple[int, int]) -> np.ndarray:
    """
    Pre-procesa imagen para inferencia YOLO.

    Args:
        img: Imagen BGR (OpenCV)
        input_shape: (height, width) del modelo

    Returns:
        Tensor listo para inferencia [1, 3, H, W]
    """
    # Letterbox resize
    img, ratio, (dw, dh) = letterbox(img, new_shape=input_shape)

    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0

    # HWC to CHW
    img = np.transpose(img, (2, 0, 1))

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    return img


def preprocess_with_metadata(
    img: np.ndarray,
    input_shape: Tuple[int, int]
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """
    Pre-procesa imagen para inferencia YOLO, retornando metadata para scaling.

    Args:
        img: Imagen BGR (OpenCV)
        input_shape: (height, width) del modelo

    Returns:
        Tuple con:
        - Tensor listo para inferencia [1, 3, H, W]
        - ratio: Scale ratio aplicado
        - (pad_w, pad_h): Padding aplicado en cada eje
    """
    # Letterbox resize
    img_resized, ratio, (dw, dh) = letterbox(img, new_shape=input_shape)

    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

    # Normalize to [0, 1]
    img_norm = img_rgb.astype(np.float32) / 255.0

    # HWC to CHW
    img_chw = np.transpose(img_norm, (2, 0, 1))

    # Add batch dimension
    img_batch = np.expand_dims(img_chw, axis=0)

    return img_batch, ratio, (dw, dh)


def xywh2xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convierte boxes de [x_center, y_center, w, h] a [x1, y1, x2, y2]"""
    boxes_xyxy = np.copy(boxes)
    boxes_xyxy[..., 0] = boxes[..., 0] - boxes[..., 2] / 2  # x1
    boxes_xyxy[..., 1] = boxes[..., 1] - boxes[..., 3] / 2  # y1
    boxes_xyxy[..., 2] = boxes[..., 0] + boxes[..., 2] / 2  # x2
    boxes_xyxy[..., 3] = boxes[..., 1] + boxes[..., 3] / 2  # y2
    return boxes_xyxy


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list:
    """
    Non-Maximum Suppression (NMS).

    Args:
        boxes: Array [N, 4] en formato [x1, y1, x2, y2]
        scores: Array [N] con confidence scores
        iou_threshold: Threshold de IoU

    Returns:
        Indices de boxes a mantener
    """
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        iou = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


def postprocess(
    output: np.ndarray,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Post-procesa salida de YOLO.

    Args:
        output: Salida del modelo [1, 84, 8400] (v11) o [1, 8400, 84] (depende del modelo)
        conf_threshold: Threshold de confidence
        iou_threshold: Threshold de IoU para NMS

    Returns:
        (boxes, scores, class_ids)
    """
    # YOLOv11 output: [1, 84, 8400] -> [8400, 84]
    if output.shape[1] == 84:
        output = output.squeeze(0).T  # [1, 84, 8400] -> [8400, 84]
    else:
        output = output.squeeze(0)  # [1, 8400, 84] -> [8400, 84]

    # Boxes: primeros 4 valores [x, y, w, h]
    boxes = output[:, :4]

    # Scores: max de las clases (columnas 4 en adelante)
    class_scores = output[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(class_ids)), class_ids]

    # Filtrar por confidence
    mask = scores > conf_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    # Convert xywh to xyxy
    boxes = xywh2xyxy(boxes)

    # NMS
    if len(boxes) > 0:
        indices = nms(boxes, scores, iou_threshold)
        boxes = boxes[indices]
        scores = scores[indices]
        class_ids = class_ids[indices]

    return boxes, scores, class_ids


def run_inference_fp16(
    model_path: Path,
    video_path: str,
    output_dir: Path,
    device: str = "GPU"
) -> dict:
    """
    Ejecuta inferencia con modelo FP16 en iGPU.

    Args:
        model_path: Ruta al .xml del modelo OpenVINO IR (FP16)
        video_path: Ruta al video
        output_dir: Directorio para resultados
        device: Dispositivo OpenVINO (GPU para iGPU Intel)

    Returns:
        Dict con métricas de performance
    """
    # Fail Fast: Validar archivos
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo no encontrado: {model_path}")

    video_file = Path(video_path)
    if not video_file.exists():
        raise FileNotFoundError(f"Video no encontrado: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = model_path.stem
    print(f"\n🎬 Procesando con: {model_name} (FP16)")
    print("-" * 60)

    # Cargar modelo OpenVINO
    print(f"🔧 Cargando modelo FP16 en {device}...")
    core = ov.Core()
    model = core.read_model(model_path)

    # Verificar que GPU está disponible
    available_devices = core.available_devices
    if device == "GPU" and "GPU" not in available_devices:
        print(f"⚠️  GPU no disponible. Dispositivos: {available_devices}")
        print("   Fallback a CPU...")
        device = "CPU"

    compiled_model = core.compile_model(model, device)
    print(f"✅ Modelo compilado en: {device}")

    # Input/Output
    input_layer = compiled_model.input(0)
    output_layer = compiled_model.output(0)

    # Input shape: [1, 3, H, W]
    input_shape = input_layer.shape
    _, _, input_h, input_w = input_shape

    print(f"📐 Input shape: {input_shape}")

    # Abrir video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    # Propiedades del video
    fps_video = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Output video
    output_video = output_dir / f"output_{model_name}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video), fourcc, fps_video, (width, height))

    # Procesar frames
    start_time = time.time()
    frame_count = 0
    total_detections = 0

    print(f"🎥 Procesando {total_frames} frames...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Pre-process (guardamos ratio y padding para deshacer transformación)
        input_tensor, ratio, (pad_w, pad_h) = preprocess_with_metadata(frame, (input_h, input_w))

        # Inference
        result = compiled_model([input_tensor])[output_layer]

        # Post-process
        boxes, scores, class_ids = postprocess(result)

        total_detections += len(boxes)

        # Dibujar detecciones
        for box, score, class_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = box

            # Deshacer letterbox: restar padding y dividir por ratio
            x1 = (x1 - pad_w) / ratio
            y1 = (y1 - pad_h) / ratio
            x2 = (x2 - pad_w) / ratio
            y2 = (y2 - pad_h) / ratio

            # Convertir a int y clampear a dimensiones del frame
            x1 = int(max(0, min(x1, width)))
            y1 = int(max(0, min(y1, height)))
            x2 = int(max(0, min(x2, width)))
            y2 = int(max(0, min(y2, height)))

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"ID:{class_id} {score:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        out.write(frame)
        frame_count += 1

    elapsed_time = time.time() - start_time

    cap.release()
    out.release()

    # Métricas
    fps = frame_count / elapsed_time if elapsed_time > 0 else 0
    avg_detections = total_detections / frame_count if frame_count > 0 else 0

    metrics = {
        "model": f"{model_name} (FP16)",
        "device": device,
        "total_frames": frame_count,
        "elapsed_time": elapsed_time,
        "fps": fps,
        "avg_detections": avg_detections,
        "output_path": output_video
    }

    print(f"⏱️  Tiempo total: {elapsed_time:.2f}s")
    print(f"🎞️  FPS: {fps:.2f}")
    print(f"📦 Detecciones promedio: {avg_detections:.1f} por frame")
    print(f"💾 Video guardado: {output_video}")

    return metrics


def main():
    """Pipeline de inferencia FP16 en iGPU"""

    # Parse argumentos
    parser = argparse.ArgumentParser(
        description="Inferencia FP16 en Intel iGPU (Xe Graphics)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Todos los modelos FP16 en iGPU
  uv run inference_fp16.py

  # Solo yolov11n FP16
  uv run inference_fp16.py --model yolov11n

  # Solo resolución 320
  uv run inference_fp16.py --resolution 320

  # Modelo + resolución específica
  uv run inference_fp16.py --model yolov11n --resolution 640

  # Forzar CPU (para debug)
  uv run inference_fp16.py --device CPU

  # Video custom
  uv run inference_fp16.py --video mi_video.mp4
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
        "--device",
        type=str,
        default="GPU",
        help="Dispositivo OpenVINO (GPU, CPU, AUTO). Default: GPU (iGPU Intel)"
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
        default="results_fp16",
        help="Directorio de salida para resultados"
    )

    args = parser.parse_args()

    # Configuración
    VIDEO_PATH = args.video
    OUTPUT_DIR = Path(args.output)
    FP16_DIR = Path("exports/fp16")
    DEVICE = args.device

    print("🎯 Bakery - FP16 Inference Test (iGPU)")
    print("=" * 70)
    print(f"📹 Video: {VIDEO_PATH}")
    print(f"🖥️  Dispositivo target: {DEVICE}")
    print(f"📂 Buscando modelos en: {FP16_DIR}")
    if args.model:
        print(f"🎯 Modelo: {args.model}")
    if args.resolution:
        print(f"📐 Resolución: {args.resolution}")

    # Verificar GPU disponible
    core = ov.Core()
    available_devices = core.available_devices
    print(f"\n🔍 Dispositivos OpenVINO disponibles: {available_devices}")

    if "GPU" not in available_devices:
        print("\n⚠️  GPU no detectada por OpenVINO")
        print("   Posibles causas:")
        print("   - Drivers Intel no instalados (intel-opencl-icd)")
        print("   - iGPU deshabilitada en BIOS")
        print("   - OpenVINO no compilado con soporte GPU")

    # Descubrir modelos
    try:
        MODELS = discover_models(FP16_DIR, args.model, args.resolution)
        print(f"\n📦 Modelos FP16 encontrados: {len(MODELS)}")
        for model in MODELS:
            print(f"   - {model.parent.parent.name}/{model.parent.name}/{model.name}")

    except (FileNotFoundError, ValueError) as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Tip: Ejecuta 'uv run main.py' para exportar modelos primero")
        return

    # Fail Fast: Validar video
    if not Path(VIDEO_PATH).exists():
        print(f"\n❌ Error: Video no encontrado: {VIDEO_PATH}")
        return

    print("\n✅ Archivos validados")
    print("=" * 70)

    # Inferencia por modelo
    all_metrics = []
    for model_path in MODELS:
        try:
            metrics = run_inference_fp16(model_path, VIDEO_PATH, OUTPUT_DIR, DEVICE)
            all_metrics.append(metrics)
        except Exception as e:
            print(f"❌ Error con {model_path.name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Comparar resultados
    if all_metrics:
        print("\n" + "=" * 70)
        print("📊 COMPARACIÓN DE MODELOS (FP16)")
        print("=" * 70)
        print(f"{'Modelo':<40} {'Device':<8} {'FPS':<10} {'Detecciones':<15} {'Tiempo':<10}")
        print("-" * 70)

        for metrics in all_metrics:
            print(
                f"{metrics['model']:<40} "
                f"{metrics['device']:<8} "
                f"{metrics['fps']:<10.2f} "
                f"{metrics['avg_detections']:<15.1f} "
                f"{metrics['elapsed_time']:<10.2f}s"
            )

        best_fps = max(all_metrics, key=lambda x: x['fps'])
        print(f"\n🏆 Mejor FPS: {best_fps['model']} en {best_fps['device']}")

    print("\n" + "=" * 70)
    print("🎉 Inferencia FP16 completada!")
    print(f"\n💡 Tip: Compará con FP32 ejecutando:")
    print("   uv run inference.py")


if __name__ == "__main__":
    main()
