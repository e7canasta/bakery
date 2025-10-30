"""
Bakery - FP16 Segmentation Inference with Focus Lens (iGPU)
===========================================================
Versión con "focus lens" - crop cuadrado antes de inferencia.

Filosofía: "Complejidad por diseño, no por accidente"
- Inferencia optimizada OpenVINO FP16 en iGPU Intel Xe
- **Focus Lens**: Crop 640x640 (batalla naval) antes de inferir
- Anotaciones profesionales con supervision library
- Live preview opcional para debugging
- Métricas de performance medibles

Nuevo feature - Focus Lens:
  🎯 Crop cuadrado configurable (default 640x640) antes de inferir
  📍 Posición configurable (x, y) o centrado automático
  🎯 Mejora precisión en región de interés (más píxeles dedicados)
  🗺️ Mapeo automático de coordenadas crop -> frame original
  📦 Visualización del área de crop en video output

Uso típico:
    # Focus lens centrado 640x640
    uv run inference_fp16_segmentation_sv_lens.py --focus-size 640

    # Focus lens en posición específica
    uv run inference_fp16_segmentation_sv_lens.py --focus-size 640 --focus-x 200 --focus-y 100

    # Con live preview
    uv run inference_fp16_segmentation_sv_lens.py --focus-size 640 --show

    # Lente específico + focus lens
    uv run inference_fp16_segmentation_sv_lens.py --lens medium --focus-size 640
"""

from pathlib import Path
import openvino as ov
import cv2
import numpy as np
import time
import argparse
from typing import Tuple, List
import supervision as sv
from tqdm import tqdm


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


def apply_focus_lens(
    frame: np.ndarray,
    focus_size: int,
    focus_x: int = None,
    focus_y: int = None,
    strategy: str = "zoom"
) -> Tuple[np.ndarray, int, int, float]:
    """
    Aplica "focus lens" - crop cuadrado del frame antes de inferencia.

    Filosofía: Batalla naval - crop cuadrado para concentrar píxeles
    en región de interés, mejorando precisión sin cambiar resolución modelo.

    Args:
        frame: Frame completo BGR (OpenCV)
        focus_size: Tamaño del crop cuadrado (ej: 640, debe ser múltiplo de 80)
        focus_x: Posición X del crop (None = centrado)
        focus_y: Posición Y del crop (None = centrado)
        strategy: Estrategia si frame < focus_size:
                  - "zoom": Ampliar frame a focus_size (scale up)
                  - "pad": Rellenar con negro (letterbox inverso)

    Returns:
        Tuple con:
        - crop: Región cropeada/procesada [focus_size, focus_size, 3]
        - crop_x: Posición X real del crop (después de clamping)
        - crop_y: Posición Y real del crop (después de clamping)
        - scale_factor: Factor de escala aplicado (1.0 si no hubo resize)
    """
    frame_h, frame_w = frame.shape[:2]

    # Fail Fast: Validar que focus_size sea múltiplo de 80
    if focus_size % 80 != 0:
        raise ValueError(
            f"focus_size debe ser múltiplo de 80 (80, 160, 240, 320, 400, 480, 560, 640...)\n"
            f"Recibido: {focus_size}"
        )

    # Si frame es más chico que focus_size, aplicar estrategia
    if frame_w < focus_size or frame_h < focus_size:
        print(f"⚠️  Frame ({frame_w}x{frame_h}) más chico que focus_size ({focus_size})")

        if strategy == "zoom":
            # Ampliar frame a focus_size (scale up)
            scale = focus_size / min(frame_w, frame_h)
            new_w = int(frame_w * scale)
            new_h = int(frame_h * scale)
            frame_resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            print(f"   Estrategia 'zoom': Ampliando a {new_w}x{new_h} (scale={scale:.2f}x)")

            # Ahora aplicar crop centrado sobre el frame ampliado
            frame = frame_resized
            frame_h, frame_w = frame.shape[:2]
            scale_factor = scale

        elif strategy == "pad":
            # Rellenar con negro (letterbox inverso)
            pad_w = max(0, focus_size - frame_w)
            pad_h = max(0, focus_size - frame_h)
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top

            frame_padded = cv2.copyMakeBorder(
                frame,
                pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0)  # Negro
            )
            print(f"   Estrategia 'pad': Rellenando con negro a {frame_padded.shape[1]}x{frame_padded.shape[0]}")

            frame = frame_padded
            frame_h, frame_w = frame.shape[:2]
            scale_factor = 1.0

        else:
            raise ValueError(f"Estrategia inválida: {strategy}. Usar 'zoom' o 'pad'")

    else:
        scale_factor = 1.0

    # Centrar automáticamente si no se especifica posición
    if focus_x is None:
        focus_x = max(0, (frame_w - focus_size) // 2)
    if focus_y is None:
        focus_y = max(0, (frame_h - focus_size) // 2)

    # Clampear posición para que crop no se salga del frame
    focus_x = max(0, min(focus_x, frame_w - focus_size))
    focus_y = max(0, min(focus_y, frame_h - focus_size))

    # Crop cuadrado
    crop = frame[focus_y:focus_y+focus_size, focus_x:focus_x+focus_size]

    return crop, focus_x, focus_y, scale_factor


def map_detections_to_full_frame(
    detections: sv.Detections,
    crop_x: int,
    crop_y: int,
    full_frame_width: int,
    full_frame_height: int
) -> sv.Detections:
    """
    Mapea detecciones del crop al frame completo.

    Args:
        detections: Detecciones en coordenadas del crop
        crop_x: Offset X del crop en frame completo
        crop_y: Offset Y del crop en frame completo
        full_frame_width: Ancho del frame completo
        full_frame_height: Alto del frame completo

    Returns:
        Detecciones en coordenadas del frame completo con máscaras redimensionadas
    """
    if len(detections) == 0:
        return detections

    # Crear nuevo array de boxes con offset aplicado
    boxes_full = detections.xyxy.copy()
    boxes_full[:, [0, 2]] += crop_x  # x1, x2
    boxes_full[:, [1, 3]] += crop_y  # y1, y2

    # Redimensionar máscaras del crop al frame completo
    masks_full = None
    if detections.mask is not None and len(detections.mask) > 0:
        # Máscaras están en tamaño del crop, necesitamos expandirlas al frame completo
        crop_height, crop_width = detections.mask[0].shape
        masks_full = []

        for mask in detections.mask:
            # Crear máscara vacía del tamaño del frame completo
            mask_full = np.zeros((full_frame_height, full_frame_width), dtype=bool)

            # Posicionar la máscara del crop en el frame completo
            y_end = min(crop_y + crop_height, full_frame_height)
            x_end = min(crop_x + crop_width, full_frame_width)

            # Calcular dimensiones actuales del crop en el frame
            actual_h = y_end - crop_y
            actual_w = x_end - crop_x

            # Copiar la máscara del crop (recortada si es necesario)
            mask_full[crop_y:y_end, crop_x:x_end] = mask[:actual_h, :actual_w]
            masks_full.append(mask_full)

        masks_full = np.array(masks_full)

    # Crear nuevo sv.Detections con boxes offseteadas y máscaras expandidas
    detections_full = sv.Detections(
        xyxy=boxes_full,
        confidence=detections.confidence,
        class_id=detections.class_id,
        mask=masks_full
    )

    return detections_full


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
    output_boxes = output_boxes.squeeze(0)  # [1, 116, 2100] -> [116, 2100]

    # Si la dimensión de features está primero, hacer transpose
    if output_boxes.shape[0] < output_boxes.shape[1]:
        output_boxes = output_boxes.T  # [116, 2100] -> [2100, 116]

    # Extraer componentes
    boxes = output_boxes[:, :4]  # [x, y, w, h]

    # Para YOLOv11-seg: 116 = 4 (box) + 80 (clases) + 32 (mask coefs)
    num_classes = 80
    mask_dim = 32

    class_scores = output_boxes[:, 4:4+num_classes]
    mask_coefs = output_boxes[:, 4+num_classes:]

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

    # Verificar dimensiones
    if len(mask_coefs) > 0:
        if mask_coefs.shape[1] != output_masks.shape[0]:
            if verbose:
                print(f"⚠️  Shape mismatch: mask_coefs={mask_coefs.shape}, output_masks={output_masks.shape}")
            expected_dim = output_masks.shape[0]
            if mask_coefs.shape[1] > expected_dim:
                if verbose:
                    print(f"   Truncando mask_coefs de {mask_coefs.shape[1]} a {expected_dim}")
                mask_coefs = mask_coefs[:, :expected_dim]
            else:
                return boxes, scores, class_ids, np.array([])

    masks = []
    for box, coef in zip(boxes, mask_coefs):
        mask = process_mask(output_masks, coef, box, input_shape, upsample=True)
        masks.append(mask)

    masks = np.array(masks) if masks else np.array([])

    return boxes, scores, class_ids, masks


def convert_to_supervision_detections(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    masks: np.ndarray,
    ratio: float,
    pad_w: float,
    pad_h: float,
    orig_width: int,
    orig_height: int
) -> sv.Detections:
    """
    Convierte outputs de OpenVINO a formato supervision.Detections.

    Args:
        boxes: [N, 4] en formato [x1, y1, x2, y2] (coords del input model)
        scores: [N] confidence scores
        class_ids: [N] class IDs
        masks: [N, H, W] máscaras en coords del input model
        ratio: Scale ratio del letterbox
        pad_w, pad_h: Padding del letterbox
        orig_width, orig_height: Dimensiones del frame original

    Returns:
        sv.Detections con boxes y masks en coordenadas del frame original
    """
    if len(boxes) == 0:
        return sv.Detections.empty()

    # 1. Deshacer letterbox de boxes
    boxes_orig = boxes.copy()
    boxes_orig[:, [0, 2]] = (boxes[:, [0, 2]] - pad_w) / ratio  # x1, x2
    boxes_orig[:, [1, 3]] = (boxes[:, [1, 3]] - pad_h) / ratio  # y1, y2

    # Clampear a dimensiones originales
    boxes_orig[:, [0, 2]] = np.clip(boxes_orig[:, [0, 2]], 0, orig_width)
    boxes_orig[:, [1, 3]] = np.clip(boxes_orig[:, [1, 3]], 0, orig_height)

    # 2. Deshacer letterbox de masks
    masks_orig = []
    for mask in masks:
        # Remover padding de la máscara (mask está en input_shape coords)
        mask_h, mask_w = mask.shape
        pad_top = int(pad_h)
        pad_bottom = int(pad_h)
        pad_left = int(pad_w)
        pad_right = int(pad_w)

        # Crop máscara para remover padding
        mask_unpadded = mask[pad_top:mask_h-pad_bottom, pad_left:mask_w-pad_right]

        # Resize a dimensiones del frame original
        if mask_unpadded.shape[0] > 0 and mask_unpadded.shape[1] > 0:
            mask_resized = cv2.resize(
                mask_unpadded,
                (orig_width, orig_height),
                interpolation=cv2.INTER_LINEAR
            )
        else:
            # Fallback: resize directo
            mask_resized = cv2.resize(
                mask,
                (orig_width, orig_height),
                interpolation=cv2.INTER_LINEAR
            )

        # Threshold para máscara binaria
        mask_bin = (mask_resized > 0.5).astype(bool)
        masks_orig.append(mask_bin)

    masks_orig = np.array(masks_orig)

    # 3. Crear sv.Detections
    detections = sv.Detections(
        xyxy=boxes_orig,
        confidence=scores,
        class_id=class_ids.astype(int),
        mask=masks_orig
    )

    return detections


def run_inference_fp16_segmentation_sv_lens(
    model_path: Path,
    video_path: str,
    output_dir: Path,
    device: str = "GPU",
    show_live: bool = False,
    focus_size: int = None,
    focus_x: int = None,
    focus_y: int = None,
    focus_strategy: str = "zoom"
) -> dict:
    """
    Ejecuta inferencia con modelo FP16 segmentation usando supervision + focus lens.

    Args:
        model_path: Ruta al .xml del modelo OpenVINO IR (FP16)
        video_path: Ruta al video
        output_dir: Directorio para resultados
        device: Dispositivo OpenVINO (GPU para iGPU Intel)
        show_live: Si True, muestra preview en vivo (cv2.imshow)
        focus_size: Tamaño del crop cuadrado (None = sin crop, múltiplo de 80)
        focus_x: Posición X del crop (None = centrado)
        focus_y: Posición Y del crop (None = centrado)
        focus_strategy: Estrategia si frame < focus_size ("zoom" o "pad")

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
    focus_info = f" + Focus Lens {focus_size}x{focus_size}" if focus_size else ""
    print(f"\n🎬 Procesando con: {model_name} (FP16 Seg + Supervision{focus_info})")
    print("-" * 60)

    if focus_size:
        focus_pos = f"({focus_x}, {focus_y})" if focus_x is not None and focus_y is not None else "(centrado)"
        print(f"🎯 Focus Lens: {focus_size}x{focus_size} en {focus_pos} | Estrategia: {focus_strategy}")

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
    output_boxes_layer = compiled_model.output(0)
    output_masks_layer = compiled_model.output(1)

    # Input shape: [1, 3, H, W]
    input_shape = input_layer.shape
    _, _, input_h, input_w = input_shape

    print(f"📐 Input shape: {input_shape}")
    print(f"📐 Output boxes shape: {output_boxes_layer.shape}")
    print(f"📐 Output masks shape: {output_masks_layer.shape}")
    
    # Configurar supervision annotators (múltiples capas para visualización profesional)
    # Background: efecto monocromático (gris oscuro, no negro puro)
    background_overlay_annotator = sv.BackgroundOverlayAnnotator(
        opacity=0.6  # Menos opaco = más sutil, mantiene algo del color original
    )
    
    box_annotator = sv.BoxAnnotator(thickness=2)  # Bounding boxes
    
    # Máscaras: Mantener color original con overlay sutil para aclarar
    mask_annotator = sv.MaskAnnotator(
        opacity=0.3  # Muy transparente = mantiene color original, solo aclara
    )
    
    label_annotator = sv.LabelAnnotator(
        text_position=sv.Position.TOP_LEFT,  # Labels sobre bbox
        text_scale=0.5,
        text_thickness=1,
        text_padding=5
    )

    # Obtener info del video
    video_info = sv.VideoInfo.from_video_path(video_path)
    frame_generator = sv.get_video_frames_generator(video_path)

    # Output video
    output_video = output_dir / f"output_{model_name}_sv.mp4"

    # Métricas
    start_time = time.time()
    frame_count = 0
    total_detections = 0

    # Procesar video con supervision
    print(f"\n🎥 Procesando {video_info.total_frames} frames...")
    if show_live:
        print("👁️  Live preview habilitado (presiona 'q' para salir)")

    with sv.VideoSink(target_path=str(output_video), video_info=video_info) as sink:
        for frame in tqdm(frame_generator, total=video_info.total_frames, desc="Frames"):
            # Aplicar focus lens si está configurado
            if focus_size:
                crop, crop_x, crop_y, scale_factor = apply_focus_lens(
                    frame, focus_size, focus_x, focus_y, focus_strategy
                )
                frame_to_infer = crop
                crop_width = crop.shape[1]
                crop_height = crop.shape[0]
            else:
                frame_to_infer = frame
                crop_x = 0
                crop_y = 0
                crop_width = video_info.width
                crop_height = video_info.height
                scale_factor = 1.0

            # Pre-process
            input_tensor, ratio, (pad_w, pad_h) = preprocess_with_metadata(
                frame_to_infer, (input_h, input_w)
            )

            # Inference OpenVINO
            result = compiled_model([input_tensor])
            output_boxes = result[output_boxes_layer]
            output_masks = result[output_masks_layer]

            # Post-process (verbose solo en primer frame)
            boxes, scores, class_ids, masks = postprocess_segmentation(
                output_boxes, output_masks, (input_h, input_w),
                verbose=(frame_count == 0)
            )

            total_detections += len(boxes)

            # Convertir a supervision.Detections (en coords del crop)
            detections = convert_to_supervision_detections(
                boxes, scores, class_ids, masks,
                ratio, pad_w, pad_h,
                crop_width, crop_height
            )

            # Si usamos focus lens, mapear detecciones al frame completo
            if focus_size:
                detections = map_detections_to_full_frame(
                    detections, crop_x, crop_y,
                    video_info.width, video_info.height
                )

            # Anotar frame con supervision (aplicar capas en orden)
            annotated_frame = frame.copy()
            
            # 1. Background Overlay: Oscurece fondo, mantiene color original dentro de bboxes (efecto spotlight)
            annotated_frame = background_overlay_annotator.annotate(
                scene=annotated_frame,
                detections=detections
            )
            
            # 2. Máscaras de segmentación (con transparencia)
            annotated_frame = mask_annotator.annotate(
                scene=annotated_frame,
                detections=detections
            )
            
            # 3. Bounding boxes (rectángulos alrededor de objetos)
            annotated_frame = box_annotator.annotate(
                scene=annotated_frame,
                detections=detections
            )
            
            # 4. Labels: "ID:class_id conf"
            if len(detections) > 0:
                labels = [
                    f"ID:{class_id} {conf:.2f}"
                    for class_id, conf in zip(detections.class_id, detections.confidence)
                ]
                annotated_frame = label_annotator.annotate(
                    scene=annotated_frame,
                    detections=detections,
                    labels=labels
                )

            # Dibujar rectángulo del focus lens (si está activo)
            if focus_size:
                # Rectángulo verde semi-transparente mostrando área de crop
                cv2.rectangle(
                    annotated_frame,
                    (crop_x, crop_y),
                    (crop_x + focus_size, crop_y + focus_size),
                    color=(0, 255, 0),  # Verde
                    thickness=3
                )
                # Label del focus lens
                cv2.putText(
                    annotated_frame,
                    f"Focus Lens {focus_size}x{focus_size}",
                    (crop_x + 10, crop_y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),  # Verde
                    2
                )

            # Guardar frame
            sink.write_frame(frame=annotated_frame)

            # Live preview (opcional)
            if show_live:
                # Resize para display si es muy grande
                display_frame = annotated_frame
                if video_info.width > 1280:
                    scale = 1280 / video_info.width
                    new_w = int(video_info.width * scale)
                    new_h = int(video_info.height * scale)
                    display_frame = cv2.resize(annotated_frame, (new_w, new_h))

                cv2.imshow(f"Inference - {model_name}", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n⚠️  Live preview cancelado por usuario")
                    break

            frame_count += 1

    if show_live:
        cv2.destroyAllWindows()

    elapsed_time = time.time() - start_time

    # Métricas
    fps = frame_count / elapsed_time if elapsed_time > 0 else 0
    avg_detections = total_detections / frame_count if frame_count > 0 else 0

    metrics = {
        "model": f"{model_name} (FP16 Seg + Supervision)",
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
    """Pipeline de inferencia FP16 segmentation con supervision"""

    # Parse argumentos
    parser = argparse.ArgumentParser(
        description="Inferencia FP16 Segmentation con Supervision (iGPU Intel Xe)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:

  # Focus lens 480x480 (múltiplo de 80, frame 768x432)
  uv run inference_fp16_segmentation_sv_lens.py --focus-size 480

  # Focus lens 400x400 con zoom (frame chico se amplía)
  uv run inference_fp16_segmentation_sv_lens.py --focus-size 400 --focus-strategy zoom

  # Focus lens 400x400 con padding (frame chico se rellena negro)
  uv run inference_fp16_segmentation_sv_lens.py --focus-size 400 --focus-strategy pad

  # Focus lens en posición específica
  uv run inference_fp16_segmentation_sv_lens.py --focus-size 480 --focus-x 200 --focus-y 100

  # Focus lens + live preview para debugging
  uv run inference_fp16_segmentation_sv_lens.py --focus-size 480 --show

  # Focus lens + lente específico
  uv run inference_fp16_segmentation_sv_lens.py --lens medium --focus-size 320

  # Sin focus lens (frame completo)
  uv run inference_fp16_segmentation_sv_lens.py

  # Video custom con focus lens
  uv run inference_fp16_segmentation_sv_lens.py --video mi_video.mp4 --focus-size 560

IMPORTANTE - Focus Size:
  - Debe ser múltiplo de 80: 80, 160, 240, 320, 400, 480, 560, 640...
  - Error si no es múltiplo de 80

Estrategias si frame < focus_size:
  - zoom (default): Amplía el frame (scale up) → mejor calidad, puede distorsionar
  - pad: Rellena con negro → mantiene aspect ratio, agrega barras negras

Caso de uso típico:
  Video 768x432 (como vador3.mp4):
  - --focus-size 400 (zoom): Amplía frame a 400x400, luego infiere
  - --focus-size 400 (pad): Rellena frame con negro a 400x400, luego infiere
  - Detecciones se mapean al frame original automáticamente
  - Rectángulo verde muestra área de crop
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
        default="results_fp16_segmentation_sv",
        help="Directorio de salida para resultados"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Mostrar live preview durante inferencia (útil para debugging)"
    )
    parser.add_argument(
        "--focus-size",
        type=int,
        default=None,
        help="Tamaño del focus lens (crop cuadrado). Ej: 640. Si no se especifica, usa frame completo."
    )
    parser.add_argument(
        "--focus-x",
        type=int,
        default=None,
        help="Posición X del focus lens (None = centrado)"
    )
    parser.add_argument(
        "--focus-y",
        type=int,
        default=None,
        help="Posición Y del focus lens (None = centrado)"
    )
    parser.add_argument(
        "--focus-strategy",
        type=str,
        choices=["zoom", "pad"],
        default="zoom",
        help="Estrategia si frame < focus_size: 'zoom' (ampliar) o 'pad' (rellenar negro). Default: zoom"
    )

    args = parser.parse_args()

    # Configuración
    VIDEO_PATH = args.video
    OUTPUT_DIR = Path(args.output)
    SEG_DIR = Path("exports/fp16/sauron_segmentation")
    DEVICE = args.device
    SHOW_LIVE = args.show
    FOCUS_SIZE = args.focus_size
    FOCUS_X = args.focus_x
    FOCUS_Y = args.focus_y
    FOCUS_STRATEGY = args.focus_strategy

    print("🎯 Bakery - FP16 Segmentation with Focus Lens (iGPU)")
    print("=" * 70)
    print(f"📹 Video: {VIDEO_PATH}")
    print(f"🖥️  Dispositivo target: {DEVICE}")
    print(f"📂 Buscando modelos en: {SEG_DIR}")
    if args.lens:
        print(f"🎯 Lente: {args.lens}")
    if FOCUS_SIZE:
        focus_pos = f"({FOCUS_X}, {FOCUS_Y})" if FOCUS_X is not None and FOCUS_Y is not None else "(centrado)"
        print(f"🎯 Focus Lens: {FOCUS_SIZE}x{FOCUS_SIZE} en {focus_pos} | Estrategia: {FOCUS_STRATEGY}")
    if SHOW_LIVE:
        print(f"👁️  Live preview: ENABLED")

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
            metrics = run_inference_fp16_segmentation_sv_lens(
                model_path, VIDEO_PATH, OUTPUT_DIR, DEVICE, SHOW_LIVE,
                FOCUS_SIZE, FOCUS_X, FOCUS_Y, FOCUS_STRATEGY
            )
            all_metrics.append(metrics)
        except Exception as e:
            print(f"❌ Error con {model_path.name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Comparar resultados
    if all_metrics:
        print("\n" + "=" * 70)
        print("📊 COMPARACIÓN DE MODELOS (FP16 Seg + Supervision)")
        print("=" * 70)
        print(f"{'Modelo':<50} {'Device':<8} {'FPS':<10} {'Detecciones':<15} {'Tiempo':<10}")
        print("-" * 70)

        for metrics in all_metrics:
            print(
                f"{metrics['model']:<50} "
                f"{metrics['device']:<8} "
                f"{metrics['fps']:<10.2f} "
                f"{metrics['avg_detections']:<15.1f} "
                f"{metrics['elapsed_time']:<10.2f}s"
            )

        best_fps = max(all_metrics, key=lambda x: x['fps'])
        print(f"\n🏆 Mejor FPS: {best_fps['model']} en {best_fps['device']}")

    print("\n" + "=" * 70)
    print("🎉 Inferencia FP16 Segmentation + Focus Lens completada!")
    print(f"\n💡 Ventajas de Focus Lens:")
    print("   🎯 Mejora precisión concentrando píxeles en región de interés")
    print("   📍 Configurable: tamaño y posición del crop")
    print("   🗺️ Mapeo automático: detecciones crop → frame completo")
    print("   📦 Visualización: rectángulo verde muestra área de crop")
    print(f"\n💡 Ventajas de supervision:")
    print("   ✅ Anotaciones profesionales con 2 líneas de código")
    print("   ✅ Live preview opcional (--show flag)")
    print("   ✅ Código más limpio y mantenible")
    print(f"\n💡 Casos de uso - Focus Lens:")
    print("   Cama en centro (1280x720): --focus-size 640 (crop centrado en cama)")
    print("   Zona específica: --focus-size 640 --focus-x 200 --focus-y 100")
    print("   Sin crop: omitir --focus-size (usa frame completo)")
    print(f"\n💡 Casos de uso - Segmentación:")
    print("   MEDIUM (320px): Segmentar persona en cama, objetos cercanos")
    print("   WIDE (640px): Segmentación completa de habitación, muebles")


if __name__ == "__main__":
    main()
