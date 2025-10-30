"""
Bakery - Accuracy Comparison: FP32 vs INT8
===========================================
Compara precision de detecciones entre FP32 (ground truth) y INT8 (calibrado/sin calibrar).

Filosofía: "Complejidad por diseño, no por accidente"
- FP32 como ground truth
- Métricas de accuracy: IoU, Precision, Recall
- Frame-by-frame comparison
- Reporte detallado de diferencias

Uso:
    # Comparar yolov11n 320: FP32 vs INT8 calibrado vs INT8 sin calibrar
    uv run compare_accuracy.py --model yolov11n --resolution 320

    # Solo comparar FP32 vs INT8 calibrado
    uv run compare_accuracy.py --model yolov11n --resolution 320 --skip-uncalibrated
"""

from pathlib import Path
import cv2
import numpy as np
import argparse
from typing import Tuple, List, Dict
import openvino as ov
from ultralytics import YOLO
from dataclasses import dataclass


@dataclass
class Detection:
    """Single detection box"""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int


@dataclass
class FrameMetrics:
    """Metrics for a single frame"""
    frame_idx: int
    fp32_detections: int
    int8_cal_detections: int
    int8_uncal_detections: int
    avg_iou_cal: float
    avg_iou_uncal: float
    matched_boxes_cal: int
    matched_boxes_uncal: int


def letterbox(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114)
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize imagen manteniendo aspect ratio (letterbox)"""
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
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


def preprocess_for_openvino(img: np.ndarray, input_size: int) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Pre-procesa imagen para OpenVINO, retornando metadata"""
    img_resized, ratio, (dw, dh) = letterbox(img, new_shape=(input_size, input_size))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype(np.float32) / 255.0
    img_chw = np.transpose(img_norm, (2, 0, 1))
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
    """Non-Maximum Suppression (NMS)"""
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


def postprocess_openvino(
    output: np.ndarray,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45
) -> List[Detection]:
    """Post-procesa salida de OpenVINO IR"""
    if output.shape[1] == 84:
        output = output.squeeze(0).T  # [1, 84, 8400] -> [8400, 84]
    else:
        output = output.squeeze(0)  # [1, 8400, 84] -> [8400, 84]

    boxes = output[:, :4]
    class_scores = output[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(class_ids)), class_ids]

    mask = scores > conf_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    boxes = xywh2xyxy(boxes)

    if len(boxes) > 0:
        indices = nms(boxes, scores, iou_threshold)
        boxes = boxes[indices]
        scores = scores[indices]
        class_ids = class_ids[indices]

    detections = []
    for box, score, class_id in zip(boxes, scores, class_ids):
        detections.append(Detection(
            x1=box[0], y1=box[1], x2=box[2], y2=box[3],
            confidence=float(score), class_id=int(class_id)
        ))

    return detections


def postprocess_ultralytics(result, conf_threshold: float = 0.25) -> List[Detection]:
    """Post-procesa salida de Ultralytics YOLO"""
    detections = []

    if result.boxes is None or len(result.boxes) == 0:
        return detections

    for box in result.boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue

        xyxy = box.xyxy[0].cpu().numpy()
        class_id = int(box.cls[0])

        detections.append(Detection(
            x1=float(xyxy[0]), y1=float(xyxy[1]),
            x2=float(xyxy[2]), y2=float(xyxy[3]),
            confidence=conf, class_id=class_id
        ))

    return detections


def calculate_iou(det1: Detection, det2: Detection) -> float:
    """Calcula IoU entre dos detecciones"""
    x1 = max(det1.x1, det2.x1)
    y1 = max(det1.y1, det2.y1)
    x2 = min(det1.x2, det2.x2)
    y2 = min(det1.y2, det2.y2)

    if x2 < x1 or y2 < y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)
    area1 = (det1.x2 - det1.x1) * (det1.y2 - det1.y1)
    area2 = (det2.x2 - det2.x1) * (det2.y2 - det2.y1)
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def match_detections(
    ground_truth: List[Detection],
    predictions: List[Detection],
    iou_threshold: float = 0.5
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """
    Matchea detecciones entre ground truth y predicciones.

    Returns:
        - matched: List[(gt_idx, pred_idx, iou)]
        - unmatched_gt: Indices de GT sin match
        - unmatched_pred: Indices de pred sin match
    """
    if len(ground_truth) == 0 or len(predictions) == 0:
        return [], list(range(len(ground_truth))), list(range(len(predictions)))

    # Matriz de IoU
    iou_matrix = np.zeros((len(ground_truth), len(predictions)))
    for i, gt in enumerate(ground_truth):
        for j, pred in enumerate(predictions):
            if gt.class_id == pred.class_id:  # Solo matchear misma clase
                iou_matrix[i, j] = calculate_iou(gt, pred)

    matched = []
    unmatched_gt = set(range(len(ground_truth)))
    unmatched_pred = set(range(len(predictions)))

    # Greedy matching: mejor IoU primero
    while True:
        max_iou = np.max(iou_matrix)
        if max_iou < iou_threshold:
            break

        i, j = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
        matched.append((i, j, iou_matrix[i, j]))
        unmatched_gt.discard(i)
        unmatched_pred.discard(j)

        # Eliminar fila y columna
        iou_matrix[i, :] = 0
        iou_matrix[:, j] = 0

    return matched, list(unmatched_gt), list(unmatched_pred)


def compare_models(
    video_path: str,
    fp32_onnx_path: Path,
    int8_calibrated_path: Path,
    int8_uncalibrated_path: Path = None,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.5
) -> Tuple[List[FrameMetrics], Dict]:
    """
    Compara modelos frame a frame.

    Args:
        video_path: Video de entrada
        fp32_onnx_path: Modelo FP32 ONNX (ground truth)
        int8_calibrated_path: Modelo INT8 calibrado (OpenVINO IR)
        int8_uncalibrated_path: Modelo INT8 sin calibrar (OpenVINO IR)
        conf_threshold: Threshold de confidence
        iou_threshold: Threshold de IoU para matching

    Returns:
        - frame_metrics: Métricas por frame
        - summary: Resumen global
    """
    print(f"\n🔧 Cargando modelos...")
    print(f"   FP32 ONNX: {fp32_onnx_path.name}")
    print(f"   INT8 Calibrated: {int8_calibrated_path.name}")
    if int8_uncalibrated_path:
        print(f"   INT8 Uncalibrated: {int8_uncalibrated_path.name}")

    # Cargar modelos
    model_fp32 = YOLO(fp32_onnx_path)

    core = ov.Core()
    model_int8_cal = core.read_model(int8_calibrated_path)
    compiled_int8_cal = core.compile_model(model_int8_cal, "CPU")

    if int8_uncalibrated_path:
        model_int8_uncal = core.read_model(int8_uncalibrated_path)
        compiled_int8_uncal = core.compile_model(model_int8_uncal, "CPU")
    else:
        compiled_int8_uncal = None

    # Input/Output layers
    input_layer_cal = compiled_int8_cal.input(0)
    output_layer_cal = compiled_int8_cal.output(0)
    input_shape = input_layer_cal.shape
    _, _, input_h, input_w = input_shape

    if compiled_int8_uncal:
        output_layer_uncal = compiled_int8_uncal.output(0)

    print(f"   ✅ Modelos cargados")
    print(f"   Input shape: {input_shape}")

    # Abrir video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\n🎬 Procesando {total_frames} frames...")

    frame_metrics = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Inferencia FP32 (Ultralytics YOLO)
        results_fp32 = model_fp32.predict(frame, conf=conf_threshold, verbose=False)
        detections_fp32 = postprocess_ultralytics(results_fp32[0], conf_threshold)

        # Pre-procesar para OpenVINO
        input_tensor, ratio, (pad_w, pad_h) = preprocess_for_openvino(frame, input_h)

        # Inferencia INT8 Calibrated
        result_int8_cal = compiled_int8_cal([input_tensor])[output_layer_cal]
        detections_int8_cal_raw = postprocess_openvino(result_int8_cal, conf_threshold)

        # Escalar boxes de INT8 Calibrated a coordenadas originales
        height, width = frame.shape[:2]
        detections_int8_cal = []
        for det in detections_int8_cal_raw:
            x1 = (det.x1 - pad_w) / ratio
            y1 = (det.y1 - pad_h) / ratio
            x2 = (det.x2 - pad_w) / ratio
            y2 = (det.y2 - pad_h) / ratio
            detections_int8_cal.append(Detection(
                x1=max(0, min(x1, width)),
                y1=max(0, min(y1, height)),
                x2=max(0, min(x2, width)),
                y2=max(0, min(y2, height)),
                confidence=det.confidence,
                class_id=det.class_id
            ))

        # Inferencia INT8 Uncalibrated (si existe)
        detections_int8_uncal = []
        if compiled_int8_uncal:
            result_int8_uncal = compiled_int8_uncal([input_tensor])[output_layer_uncal]
            detections_int8_uncal_raw = postprocess_openvino(result_int8_uncal, conf_threshold)

            for det in detections_int8_uncal_raw:
                x1 = (det.x1 - pad_w) / ratio
                y1 = (det.y1 - pad_h) / ratio
                x2 = (det.x2 - pad_w) / ratio
                y2 = (det.y2 - pad_h) / ratio
                detections_int8_uncal.append(Detection(
                    x1=max(0, min(x1, width)),
                    y1=max(0, min(y1, height)),
                    x2=max(0, min(x2, width)),
                    y2=max(0, min(y2, height)),
                    confidence=det.confidence,
                    class_id=det.class_id
                ))

        # Matchear detecciones
        matched_cal, unmatched_gt_cal, unmatched_pred_cal = match_detections(
            detections_fp32, detections_int8_cal, iou_threshold
        )

        avg_iou_cal = np.mean([iou for _, _, iou in matched_cal]) if matched_cal else 0.0

        if compiled_int8_uncal:
            matched_uncal, unmatched_gt_uncal, unmatched_pred_uncal = match_detections(
                detections_fp32, detections_int8_uncal, iou_threshold
            )
            avg_iou_uncal = np.mean([iou for _, _, iou in matched_uncal]) if matched_uncal else 0.0
        else:
            matched_uncal = []
            avg_iou_uncal = 0.0

        # Guardar métricas del frame
        frame_metrics.append(FrameMetrics(
            frame_idx=frame_idx,
            fp32_detections=len(detections_fp32),
            int8_cal_detections=len(detections_int8_cal),
            int8_uncal_detections=len(detections_int8_uncal),
            avg_iou_cal=avg_iou_cal,
            avg_iou_uncal=avg_iou_uncal,
            matched_boxes_cal=len(matched_cal),
            matched_boxes_uncal=len(matched_uncal)
        ))

        frame_idx += 1

        if frame_idx % 50 == 0:
            print(f"   Progreso: {frame_idx}/{total_frames}")

    cap.release()

    # Calcular resumen global
    total_fp32 = sum(m.fp32_detections for m in frame_metrics)
    total_int8_cal = sum(m.int8_cal_detections for m in frame_metrics)
    total_int8_uncal = sum(m.int8_uncal_detections for m in frame_metrics)

    total_matched_cal = sum(m.matched_boxes_cal for m in frame_metrics)
    total_matched_uncal = sum(m.matched_boxes_uncal for m in frame_metrics)

    avg_iou_global_cal = np.mean([m.avg_iou_cal for m in frame_metrics if m.avg_iou_cal > 0])
    avg_iou_global_uncal = np.mean([m.avg_iou_uncal for m in frame_metrics if m.avg_iou_uncal > 0])

    precision_cal = total_matched_cal / total_int8_cal if total_int8_cal > 0 else 0.0
    recall_cal = total_matched_cal / total_fp32 if total_fp32 > 0 else 0.0

    summary = {
        "total_frames": len(frame_metrics),
        "total_fp32_detections": total_fp32,
        "total_int8_cal_detections": total_int8_cal,
        "total_int8_uncal_detections": total_int8_uncal,
        "matched_cal": total_matched_cal,
        "matched_uncal": total_matched_uncal,
        "precision_cal": precision_cal,
        "recall_cal": recall_cal,
        "avg_iou_cal": avg_iou_global_cal,
        "avg_iou_uncal": avg_iou_global_uncal,
    }

    if compiled_int8_uncal:
        precision_uncal = total_matched_uncal / total_int8_uncal if total_int8_uncal > 0 else 0.0
        recall_uncal = total_matched_uncal / total_fp32 if total_fp32 > 0 else 0.0
        summary["precision_uncal"] = precision_uncal
        summary["recall_uncal"] = recall_uncal

    return frame_metrics, summary


def print_report(summary: Dict, has_uncalibrated: bool):
    """Imprime reporte de accuracy"""
    print("\n" + "=" * 70)
    print("📊 REPORTE DE ACCURACY")
    print("=" * 70)

    print(f"\n📈 Detecciones totales:")
    print(f"   FP32 (Ground Truth):      {summary['total_fp32_detections']}")
    print(f"   INT8 Calibrated:          {summary['total_int8_cal_detections']}")
    if has_uncalibrated:
        print(f"   INT8 Uncalibrated:        {summary['total_int8_uncal_detections']}")

    print(f"\n🎯 INT8 Calibrated vs FP32:")
    print(f"   Matched boxes:            {summary['matched_cal']}")
    print(f"   Precision:                {summary['precision_cal']:.2%}")
    print(f"   Recall:                   {summary['recall_cal']:.2%}")
    print(f"   Avg IoU (matched):        {summary['avg_iou_cal']:.3f}")

    if has_uncalibrated:
        print(f"\n🎯 INT8 Uncalibrated vs FP32:")
        print(f"   Matched boxes:            {summary['matched_uncal']}")
        print(f"   Precision:                {summary.get('precision_uncal', 0):.2%}")
        print(f"   Recall:                   {summary.get('recall_uncal', 0):.2%}")
        print(f"   Avg IoU (matched):        {summary['avg_iou_uncal']:.3f}")

    print("\n" + "=" * 70)
    print("💡 CONCLUSIONES")
    print("=" * 70)

    # Análisis de calibrado
    if summary['precision_cal'] > 0.95 and summary['recall_cal'] > 0.95:
        print("✅ INT8 Calibrated: Excelente accuracy (~FP32)")
    elif summary['precision_cal'] > 0.90 and summary['recall_cal'] > 0.90:
        print("✅ INT8 Calibrated: Buena accuracy (pérdida aceptable)")
    else:
        print("⚠️  INT8 Calibrated: Accuracy degradada (revisar calibración)")

    # Análisis de no calibrado
    if has_uncalibrated:
        precision_uncal = summary.get('precision_uncal', 0)
        recall_uncal = summary.get('recall_uncal', 0)

        if precision_uncal > 0.95 and recall_uncal > 0.95:
            print("✅ INT8 Uncalibrated: Excelente accuracy")
        elif precision_uncal > 0.85 and recall_uncal > 0.85:
            print("⚠️  INT8 Uncalibrated: Accuracy moderada")
        else:
            print("❌ INT8 Uncalibrated: Accuracy pobre (calibración necesaria)")

        # Comparación
        improvement = (summary['precision_cal'] - precision_uncal) * 100
        print(f"\n📊 Mejora de calibración: +{improvement:.1f}% precision")


def main():
    parser = argparse.ArgumentParser(
        description="Compara accuracy entre FP32 (ONNX) y INT8 (calibrado/sin calibrar)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Comparar yolov11n 320: FP32 vs INT8 calibrado vs INT8 sin calibrar
  uv run compare_accuracy.py --model yolov11n --resolution 320

  # Solo comparar FP32 vs INT8 calibrado
  uv run compare_accuracy.py --model yolov11n --resolution 320 --skip-uncalibrated

  # Custom video
  uv run compare_accuracy.py --model yolov11n --resolution 320 --video mi_video.mp4
        """
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Nombre del modelo (ej: yolov11n, yolov11s)"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        choices=[320, 640],
        required=True,
        help="Resolución del modelo (320 o 640)"
    )
    parser.add_argument(
        "--video",
        type=str,
        default="videos/vehicles-1280x720.mp4",
        help="Ruta al video de entrada"
    )
    parser.add_argument(
        "--skip-uncalibrated",
        action="store_true",
        help="No comparar INT8 sin calibrar"
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)"
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="IoU threshold para matching (default: 0.5)"
    )

    args = parser.parse_args()

    print("🎯 Bakery - Accuracy Comparison: FP32 vs INT8")
    print("=" * 70)
    print(f"📹 Video: {args.video}")
    print(f"🎯 Modelo: {args.model}")
    print(f"📐 Resolución: {args.resolution}")

    # Rutas de modelos
    fp32_onnx = Path(f"exports/fp32/{args.model}/{args.model}_{args.resolution}.onnx")
    int8_cal = Path(f"exports/int8_calibrated/{args.model}/{args.model}_{args.resolution}_int8_calibrated/{args.model}_{args.resolution}_int8_calibrated.xml")
    int8_uncal = None if args.skip_uncalibrated else Path(f"exports/int8/{args.model}/{args.model}_{args.resolution}_int8/{args.model}_{args.resolution}_int8.xml")

    # Validar que existen
    if not fp32_onnx.exists():
        print(f"\n❌ Error: FP32 ONNX no encontrado: {fp32_onnx}")
        return

    if not int8_cal.exists():
        print(f"\n❌ Error: INT8 Calibrated no encontrado: {int8_cal}")
        print("💡 Ejecuta primero: uv run calibrate_int8.py")
        return

    if int8_uncal and not int8_uncal.exists():
        print(f"\n⚠️  INT8 Uncalibrated no encontrado: {int8_uncal}")
        print("   Saltando comparación con INT8 sin calibrar")
        int8_uncal = None

    # Comparar modelos
    try:
        frame_metrics, summary = compare_models(
            args.video,
            fp32_onnx,
            int8_cal,
            int8_uncal,
            args.conf_threshold,
            args.iou_threshold
        )

        # Imprimir reporte
        print_report(summary, int8_uncal is not None)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
