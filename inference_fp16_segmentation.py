"""
Bakery - FP16 Segmentation Inference Test (iGPU)
=================================================
Prueba modelos FP16 de segmentación (OpenVINO IR) en Intel iGPU.

Filosofía: "Complejidad por diseño, no por accidente"
- Segmentación FP16 optimizada para iGPU Intel Xe
- Pre/post-processing explícito para máscaras
- Métricas de performance medibles
- Visualización de máscaras de instancia

Uso típico:
    # Todos los modelos FP16 segmentation en iGPU
    uv run inference_fp16_segmentation.py

    # Lente específico (medium/wide)
    uv run inference_fp16_segmentation.py --lens medium

    # Video custom
    uv run inference_fp16_segmentation.py --video mi_video.mp4
"""

from pathlib import Path
import openvino as ov
import cv2
import numpy as np
import time
import argparse
from typing import Tuple, List


def discover_segmentation_models(
    base_dir: Path,
    lens: str = None
) -> List[Path]:
    """
    Descubre modelos FP16 de segmentación en exports/fp16/sauron_segmentation/.

    Args:
        base_dir: Directorio base (exports/fp16/sauron_segmentation)
        lens: Lente específico (medium, wide) o None para todos

    Returns:
        Lista de paths a archivos .xml de modelos encontrados

    Raises:
        ValueError: Si no se encuentran modelos
    """
    if not base_dir.exists():
        raise FileNotFoundError(f"Directorio no encontrado: {base_dir}")

    models = []

    # Si se especifica lente, buscar solo en esa carpeta
    if lens:
        lens_dir = base_dir / lens
        if not lens_dir.exists():
            raise FileNotFoundError(f"Lente no encontrado: {lens}")

        # Buscar modelo FP16 GPU
        for subdir in sorted(lens_dir.iterdir()):
            if subdir.is_dir() and "_fp16_gpu" in subdir.name:
                xml_file = subdir / f"{subdir.name}.xml"
                if xml_file.exists():
                    models.append(xml_file)
    else:
        # Buscar todos los lentes
        for lens_dir in sorted(base_dir.iterdir()):
            if not lens_dir.is_dir():
                continue

            for subdir in sorted(lens_dir.iterdir()):
                if subdir.is_dir() and "_fp16_gpu" in subdir.name:
                    xml_file = subdir / f"{subdir.name}.xml"
                    if xml_file.exists():
                        models.append(xml_file)

    if not models:
        raise ValueError(
            f"No se encontraron modelos FP16 segmentation en {base_dir} "
            f"(lens={lens})"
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


def preprocess_with_metadata(
    img: np.ndarray,
    input_shape: Tuple[int, int]
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """
    Pre-procesa imagen para inferencia YOLO segmentation.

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


def process_mask(
    protos: np.ndarray,
    mask_coef: np.ndarray,
    box: np.ndarray,
    input_shape: Tuple[int, int],
    upsample: bool = True
) -> np.ndarray:
    """
    Procesa mask coefficients para generar máscara de segmentación.

    Args:
        protos: Prototipos de máscaras [mask_dim, mask_h, mask_w] (ej: [32, 80, 80])
        mask_coef: Coeficientes del mask head [mask_dim] (ej: [32])
        box: Bounding box [x1, y1, x2, y2] en coordenadas del input
        input_shape: (height, width) del input del modelo
        upsample: Si True, upsamples mask a input_shape

    Returns:
        Máscara binaria [H, W] en rango [0, 1]
    """
    # Matmul: [mask_dim] @ [mask_dim, mask_h, mask_w] -> [mask_h, mask_w]
    mask = np.einsum('i,ijk->jk', mask_coef, protos)

    # Sigmoid para [0, 1]
    mask = 1 / (1 + np.exp(-mask))

    # Upsample a input shape si es necesario
    if upsample:
        mask = cv2.resize(mask, (input_shape[1], input_shape[0]), interpolation=cv2.INTER_LINEAR)

    # Crop mask a bounding box (IMPORTANTE: bbox ya está en coords del input)
    x1, y1, x2, y2 = box.astype(int)
    x1 = max(0, min(x1, mask.shape[1] - 1))
    y1 = max(0, min(y1, mask.shape[0] - 1))
    x2 = max(0, min(x2, mask.shape[1]))
    y2 = max(0, min(y2, mask.shape[0]))

    # Máscara solo dentro del bbox
    mask_bbox = np.zeros_like(mask)
    if x2 > x1 and y2 > y1:
        mask_bbox[y1:y2, x1:x2] = mask[y1:y2, x1:x2]

    return mask_bbox


def postprocess_segmentation(
    output_boxes: np.ndarray,
    output_masks: np.ndarray,
    input_shape: Tuple[int, int],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Post-procesa salida de YOLO segmentation.

    Args:
        output_boxes: Salida detección [1, num_classes + 4 + mask_dim, num_anchors]
                      Ej: [1, 116, 2100] = [1, 80 + 4 + 32, 2100]
        output_masks: Prototipos de máscaras [1, mask_dim, mask_h, mask_w]
                      Ej: [1, 32, 80, 80]
        input_shape: (height, width) del input del modelo
        conf_threshold: Threshold de confidence
        iou_threshold: Threshold de IoU para NMS

    Returns:
        (boxes, scores, class_ids, masks)
        - boxes: [N, 4] en formato [x1, y1, x2, y2]
        - scores: [N]
        - class_ids: [N]
        - masks: [N, H, W] máscaras binarias
    """
    # YOLOv11 segmentation output: [1, 116, 2100] -> [2100, 116]
    # La dimensión de features (116) debe quedar al final, anchors (2100) al inicio
    output_boxes = output_boxes.squeeze(0)  # [1, 116, 2100] -> [116, 2100]

    # Si la dimensión de features está primero, hacer transpose
    # Features esperados: 116 = 4 + 80 + 32
    # Anchors: variable según resolución (2100 para 320x320)
    if output_boxes.shape[0] < output_boxes.shape[1]:
        # Shape es [features, anchors], necesitamos [anchors, features]
        output_boxes = output_boxes.T  # [116, 2100] -> [2100, 116]

    # Debug: verificar shape
    num_predictions = output_boxes.shape[0]
    num_features = output_boxes.shape[1]

    # Extraer componentes
    boxes = output_boxes[:, :4]  # [x, y, w, h]

    # Determinar número de clases basado en shape
    # Shape esperado: [num_predictions, 4 + num_classes + mask_dim]
    # Para YOLOv11-seg: 116 = 4 (box) + 80 (clases) + 32 (mask coefs)
    num_classes = 80
    mask_dim = 32

    class_scores = output_boxes[:, 4:4+num_classes]  # 80 clases COCO
    mask_coefs = output_boxes[:, 4+num_classes:]  # 32 coeficientes de máscara

    # Verificar dimensiones
    if mask_coefs.shape[1] != mask_dim:
        if verbose:
            print(f"⚠️  Warning: Esperábamos {mask_dim} coefs, encontramos {mask_coefs.shape[1]}")
        mask_dim = mask_coefs.shape[1]

    # Scores y class IDs
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(class_ids)), class_ids]

    # Filtrar por confidence
    mask = scores > conf_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]
    mask_coefs = mask_coefs[mask]

    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    # Convert xywh to xyxy
    boxes = xywh2xyxy(boxes)

    # NMS
    indices = nms(boxes, scores, iou_threshold)
    boxes = boxes[indices]
    scores = scores[indices]
    class_ids = class_ids[indices]
    mask_coefs = mask_coefs[indices]

    # Generar máscaras
    output_masks = output_masks.squeeze(0)  # [1, 32, 80, 80] -> [32, 80, 80]

    # Verificar que mask_coefs y output_masks tengan dimensiones compatibles
    if len(mask_coefs) > 0:
        if mask_coefs.shape[1] != output_masks.shape[0]:
            if verbose:
                print(f"⚠️  Shape mismatch: mask_coefs={mask_coefs.shape}, output_masks={output_masks.shape}")
            # Intentar reshape o truncar
            expected_dim = output_masks.shape[0]
            if mask_coefs.shape[1] > expected_dim:
                # Truncar a la dimensión esperada
                if verbose:
                    print(f"   Truncando mask_coefs de {mask_coefs.shape[1]} a {expected_dim}")
                mask_coefs = mask_coefs[:, :expected_dim]
            else:
                # No se puede arreglar, retornar sin máscaras
                return boxes, scores, class_ids, np.array([])

    masks = []

    for box, coef in zip(boxes, mask_coefs):
        mask = process_mask(output_masks, coef, box, input_shape, upsample=True)
        masks.append(mask)

    masks = np.array(masks) if masks else np.array([])

    return boxes, scores, class_ids, masks


def run_inference_fp16_segmentation(
    model_path: Path,
    video_path: str,
    output_dir: Path,
    device: str = "GPU"
) -> dict:
    """
    Ejecuta inferencia con modelo FP16 segmentation en iGPU.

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
    print(f"\n🎬 Procesando con: {model_name} (FP16 Segmentation)")
    print("-" * 60)

    # Cargar modelo OpenVINO
    print(f"🔧 Cargando modelo FP16 segmentation en {device}...")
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
    output_boxes_layer = compiled_model.output(0)  # Detecciones + mask coefs
    output_masks_layer = compiled_model.output(1)  # Prototipos de máscaras

    # Input shape: [1, 3, H, W]
    input_shape = input_layer.shape
    _, _, input_h, input_w = input_shape

    print(f"📐 Input shape: {input_shape}")
    print(f"📐 Output boxes shape: {output_boxes_layer.shape}")
    print(f"📐 Output masks shape: {output_masks_layer.shape}")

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

    # Colores para visualización (10 colores distintos)
    COLORS = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
        (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0)
    ]

    # Procesar frames
    start_time = time.time()
    frame_count = 0
    total_detections = 0

    # DEBUG: Hacer una inferencia de prueba para ver shapes
    print(f"\n" + "="*70)
    print(f"🔍 DEBUG - Shapes reales del modelo:")
    print(f"="*70)

    # Leer primer frame para test
    cap_test = cv2.VideoCapture(video_path)
    ret_test, frame_test = cap_test.read()
    if ret_test:
        input_test, _, _ = preprocess_with_metadata(frame_test, (input_h, input_w))
        result_test = compiled_model([input_test])
        output_boxes_test = result_test[output_boxes_layer]
        output_masks_test = result_test[output_masks_layer]

        print(f"   output_boxes raw shape: {output_boxes_test.shape}")
        print(f"   output_masks raw shape: {output_masks_test.shape}")

        # Analizar estructura
        reshaped = output_boxes_test.squeeze(0)  # [1, 116, 2100] -> [116, 2100]
        if reshaped.shape[0] < reshaped.shape[1]:
            reshaped = reshaped.T  # [116, 2100] -> [2100, 116]

        print(f"   output_boxes reshaped: {reshaped.shape}")
        print(f"\n   Análisis:")
        print(f"   - Estructura esperada: [num_anchors, 4 + 80 + 32] = [num_anchors, 116]")
        print(f"   - Estructura real: [{reshaped.shape[0]}, {reshaped.shape[1]}]")

        if reshaped.shape[1] == 116:
            print(f"   ✅ Formato correcto: 4 (bbox) + 80 (clases) + 32 (mask coefs)")
        else:
            print(f"   ⚠️  Formato no estándar!")
            print(f"   - Dimensión features: {reshaped.shape[1]}")
            print(f"   - Diferencia: {reshaped.shape[1] - 116}")
    cap_test.release()
    print(f"="*70)

    print(f"\n🎥 Procesando {total_frames} frames...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Pre-process (guardamos ratio y padding para deshacer transformación)
        input_tensor, ratio, (pad_w, pad_h) = preprocess_with_metadata(frame, (input_h, input_w))

        # Inference
        result = compiled_model([input_tensor])
        output_boxes = result[output_boxes_layer]
        output_masks = result[output_masks_layer]

        # Post-process (verbose solo en primer frame)
        boxes, scores, class_ids, masks = postprocess_segmentation(
            output_boxes, output_masks, (input_h, input_w), verbose=(frame_count == 0)
        )

        total_detections += len(boxes)

        # Dibujar máscaras y boxes
        overlay = frame.copy()

        for i, (box, score, class_id, mask) in enumerate(zip(boxes, scores, class_ids, masks)):
            x1, y1, x2, y2 = box

            # Deshacer letterbox del bbox: restar padding y dividir por ratio
            x1_orig = (x1 - pad_w) / ratio
            y1_orig = (y1 - pad_h) / ratio
            x2_orig = (x2 - pad_w) / ratio
            y2_orig = (y2 - pad_h) / ratio

            # Convertir a int y clampear
            x1_orig = int(max(0, min(x1_orig, width)))
            y1_orig = int(max(0, min(y1_orig, height)))
            x2_orig = int(max(0, min(x2_orig, width)))
            y2_orig = int(max(0, min(y2_orig, height)))

            # Deshacer letterbox de la máscara (la máscara está en coords del input 320x320)
            # 1. Primero remover el padding de la máscara
            mask_h, mask_w = mask.shape
            pad_top = int(pad_h)
            pad_bottom = int(pad_h)
            pad_left = int(pad_w)
            pad_right = int(pad_w)

            # Crop máscara para remover padding
            mask_unpadded = mask[pad_top:mask_h-pad_bottom, pad_left:mask_w-pad_right]

            # 2. Resize a dimensiones del frame original
            if mask_unpadded.shape[0] > 0 and mask_unpadded.shape[1] > 0:
                mask_resized = cv2.resize(mask_unpadded, (width, height), interpolation=cv2.INTER_LINEAR)
            else:
                # Si el crop falló, usar resize directo
                mask_resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)

            # Threshold para máscara binaria
            mask_bin = (mask_resized > 0.5).astype(np.uint8)

            # Color de instancia
            color = COLORS[i % len(COLORS)]

            # Overlay máscara con transparencia
            overlay[mask_bin == 1] = color

            # Draw box
            cv2.rectangle(frame, (x1_orig, y1_orig), (x2_orig, y2_orig), color, 2)
            label = f"ID:{class_id} {score:.2f}"
            cv2.putText(frame, label, (x1_orig, y1_orig - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Blend original con overlay (alpha=0.4 para máscaras semi-transparentes)
        frame = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)

        out.write(frame)
        frame_count += 1

    elapsed_time = time.time() - start_time

    cap.release()
    out.release()

    # Métricas
    fps = frame_count / elapsed_time if elapsed_time > 0 else 0
    avg_detections = total_detections / frame_count if frame_count > 0 else 0

    metrics = {
        "model": f"{model_name} (FP16 Segmentation)",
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
    """Pipeline de inferencia FP16 segmentation en iGPU"""

    # Parse argumentos
    parser = argparse.ArgumentParser(
        description="Inferencia FP16 Segmentation en Intel iGPU (Xe Graphics)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Todos los modelos FP16 segmentation en iGPU
  uv run inference_fp16_segmentation.py

  # Solo lente MEDIUM (320px, YOLOs-seg)
  uv run inference_fp16_segmentation.py --lens medium

  # Solo lente WIDE (640px, YOLOm-seg)
  uv run inference_fp16_segmentation.py --lens wide

  # Forzar CPU (para debug)
  uv run inference_fp16_segmentation.py --device CPU

  # Video custom
  uv run inference_fp16_segmentation.py --video mi_video.mp4
        """
    )
    parser.add_argument(
        "--lens",
        type=str,
        choices=["medium", "wide"],
        default=None,
        help="Lente específico (medium, wide). Si no se especifica, prueba todos."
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
        default="results_fp16_segmentation",
        help="Directorio de salida para resultados"
    )

    args = parser.parse_args()

    # Configuración
    VIDEO_PATH = args.video
    OUTPUT_DIR = Path(args.output)
    SEG_DIR = Path("exports/fp16/sauron_segmentation")
    DEVICE = args.device

    print("🎯 Bakery - FP16 Segmentation Inference Test (iGPU)")
    print("=" * 70)
    print(f"📹 Video: {VIDEO_PATH}")
    print(f"🖥️  Dispositivo target: {DEVICE}")
    print(f"📂 Buscando modelos en: {SEG_DIR}")
    if args.lens:
        print(f"🎯 Lente: {args.lens}")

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
        MODELS = discover_segmentation_models(SEG_DIR, args.lens)
        print(f"\n📦 Modelos FP16 segmentation encontrados: {len(MODELS)}")
        for model in MODELS:
            lens_name = model.parent.parent.name
            print(f"   - {lens_name}/{model.parent.name}/{model.name}")

    except (FileNotFoundError, ValueError) as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Tip: Ejecuta 'uv run export_sauron_segmentation.py' para exportar modelos primero")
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
            metrics = run_inference_fp16_segmentation(model_path, VIDEO_PATH, OUTPUT_DIR, DEVICE)
            all_metrics.append(metrics)
        except Exception as e:
            print(f"❌ Error con {model_path.name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Comparar resultados
    if all_metrics:
        print("\n" + "=" * 70)
        print("📊 COMPARACIÓN DE MODELOS (FP16 Segmentation)")
        print("=" * 70)
        print(f"{'Modelo':<45} {'Device':<8} {'FPS':<10} {'Detecciones':<15} {'Tiempo':<10}")
        print("-" * 70)

        for metrics in all_metrics:
            print(
                f"{metrics['model']:<45} "
                f"{metrics['device']:<8} "
                f"{metrics['fps']:<10.2f} "
                f"{metrics['avg_detections']:<15.1f} "
                f"{metrics['elapsed_time']:<10.2f}s"
            )

        best_fps = max(all_metrics, key=lambda x: x['fps'])
        print(f"\n🏆 Mejor FPS: {best_fps['model']} en {best_fps['device']}")

    print("\n" + "=" * 70)
    print("🎉 Inferencia FP16 Segmentation completada!")
    print(f"\n💡 Tip: Compará con detección ejecutando:")
    print("   uv run inference_fp16.py")

    print(f"\n💡 Casos de uso - Segmentación:")
    print("   MEDIUM (320px): Segmentar persona en cama, objetos cercanos")
    print("   WIDE (640px): Segmentación completa de habitación, muebles")


if __name__ == "__main__":
    main()
