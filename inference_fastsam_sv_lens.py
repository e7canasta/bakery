"""
Bakery - FastSAM Inference with Focus Lens + Supervision
=========================================================
Inferencia con FastSAM (Fast Segment Anything Model) usando supervision.

Filosofía: "Complejidad por diseño, no por accidente"
- FastSAM = YOLO architecture + "segment anything" capability
- Focus Lens para concentrar inferencia en región de interés
- Supervision para anotaciones profesionales
- Live preview opcional

Diferencia vs YOLO-seg:
  - FastSAM segmenta TODO (no necesita clases COCO)
  - Prompt-agnostic: segmenta objetos sin saber qué son
  - Más rápido que SAM original, calidad similar

Uso típico:
    # FastSAM con focus lens 400x400
    uv run inference_fastsam_sv_lens.py --focus-size 400 --show

    # FastSAM sin crop (frame completo)
    uv run inference_fastsam_sv_lens.py --show

    # Video custom
    uv run inference_fastsam_sv_lens.py --video mi_video.mp4 --focus-size 400
"""

from pathlib import Path
import cv2
import numpy as np
import time
import argparse
from typing import Tuple
import supervision as sv
from tqdm import tqdm
from ultralytics import YOLO


def apply_focus_lens(
    frame: np.ndarray,
    focus_size: int,
    focus_x: int = None,
    focus_y: int = None,
    strategy: str = "zoom"
) -> Tuple[np.ndarray, int, int, float]:
    """
    Aplica "focus lens" - crop cuadrado del frame antes de inferencia.

    Args:
        frame: Frame completo BGR (OpenCV)
        focus_size: Tamaño del crop cuadrado (múltiplo de 80)
        focus_x: Posición X del crop (None = centrado)
        focus_y: Posición Y del crop (None = centrado)
        strategy: "zoom" (ampliar) o "pad" (rellenar negro)

    Returns:
        (crop, crop_x, crop_y, scale_factor)
    """
    frame_h, frame_w = frame.shape[:2]

    # Validar múltiplo de 80
    if focus_size % 80 != 0:
        raise ValueError(
            f"focus_size debe ser múltiplo de 80 (80, 160, 240, 320, 400, 480, 560, 640...)\n"
            f"Recibido: {focus_size}"
        )

    # Si frame < focus_size, aplicar estrategia
    if frame_w < focus_size or frame_h < focus_size:
        print(f"⚠️  Frame ({frame_w}x{frame_h}) más chico que focus_size ({focus_size})")

        if strategy == "zoom":
            scale = focus_size / min(frame_w, frame_h)
            new_w = int(frame_w * scale)
            new_h = int(frame_h * scale)
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            print(f"   Estrategia 'zoom': Ampliando a {new_w}x{new_h} (scale={scale:.2f}x)")
            frame_h, frame_w = frame.shape[:2]
            scale_factor = scale

        elif strategy == "pad":
            pad_w = max(0, focus_size - frame_w)
            pad_h = max(0, focus_size - frame_h)
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top

            frame = cv2.copyMakeBorder(
                frame, pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            print(f"   Estrategia 'pad': Rellenando con negro a {frame.shape[1]}x{frame.shape[0]}")
            frame_h, frame_w = frame.shape[:2]
            scale_factor = 1.0
        else:
            raise ValueError(f"Estrategia inválida: {strategy}")
    else:
        scale_factor = 1.0

    # Centrar automáticamente
    if focus_x is None:
        focus_x = max(0, (frame_w - focus_size) // 2)
    if focus_y is None:
        focus_y = max(0, (frame_h - focus_size) // 2)

    # Clampear
    focus_x = max(0, min(focus_x, frame_w - focus_size))
    focus_y = max(0, min(focus_y, frame_h - focus_size))

    # Crop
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
    """
    if len(detections) == 0:
        return detections

    # Offset de boxes
    boxes_full = detections.xyxy.copy()
    boxes_full[:, [0, 2]] += crop_x
    boxes_full[:, [1, 3]] += crop_y

    # Expandir máscaras al frame completo
    masks_full = None
    if detections.mask is not None and len(detections.mask) > 0:
        crop_height, crop_width = detections.mask[0].shape
        masks_full = []

        for mask in detections.mask:
            mask_full = np.zeros((full_frame_height, full_frame_width), dtype=bool)
            y_end = min(crop_y + crop_height, full_frame_height)
            x_end = min(crop_x + crop_width, full_frame_width)
            actual_h = y_end - crop_y
            actual_w = x_end - crop_x
            mask_full[crop_y:y_end, crop_x:x_end] = mask[:actual_h, :actual_w]
            masks_full.append(mask_full)

        masks_full = np.array(masks_full)

    # Crear sv.Detections
    detections_full = sv.Detections(
        xyxy=boxes_full,
        confidence=detections.confidence if detections.confidence is not None else None,
        class_id=detections.class_id if detections.class_id is not None else None,
        mask=masks_full
    )

    return detections_full


def run_inference_fastsam_lens(
    model_path: Path,
    video_path: str,
    output_dir: Path,
    show_live: bool = False,
    focus_size: int = None,
    focus_x: int = None,
    focus_y: int = None,
    focus_strategy: str = "zoom",
    conf_threshold: float = 0.4,
    iou_threshold: float = 0.9,
    infer_fps: float = None
) -> dict:
    """
    Ejecuta inferencia FastSAM con focus lens.

    Args:
        model_path: Ruta al modelo FastSAM (.pt)
        video_path: Ruta al video
        output_dir: Directorio de salida
        show_live: Live preview
        focus_size: Tamaño del crop (None = frame completo)
        focus_x, focus_y: Posición del crop
        focus_strategy: "zoom" o "pad"
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold para NMS
        infer_fps: FPS de inferencia (None = todos los frames, 1.0 = 1 frame/seg)

    Returns:
        Dict con métricas
    """
    # Fail Fast
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo no encontrado: {model_path}")
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Video no encontrado: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = model_path.stem
    focus_info = f" + Focus Lens {focus_size}x{focus_size}" if focus_size else ""
    print(f"\n🎬 Procesando con: {model_name} (FastSAM{focus_info})")
    print("-" * 60)

    if focus_size:
        focus_pos = f"({focus_x}, {focus_y})" if focus_x is not None and focus_y is not None else "(centrado)"
        print(f"🎯 Focus Lens: {focus_size}x{focus_size} en {focus_pos} | Estrategia: {focus_strategy}")

    # Cargar FastSAM con Ultralytics
    print(f"🔧 Cargando FastSAM...")
    model = YOLO(str(model_path))
    print(f"✅ Modelo cargado: {model_name}")

    # Configurar supervision annotators
    mask_annotator = sv.MaskAnnotator()
    label_annotator = sv.LabelAnnotator(
        text_position=sv.Position.CENTER_OF_MASS,
        text_scale=0.5,
        text_thickness=1
    )

    # Video info
    video_info = sv.VideoInfo.from_video_path(video_path)
    frame_generator = sv.get_video_frames_generator(video_path)

    # Output video
    output_video = output_dir / f"output_{model_name}_sv.mp4"

    # Métricas
    start_time = time.time()
    frame_count = 0
    total_detections = 0
    inference_count = 0

    # Calcular intervalo de inferencia
    infer_interval = None
    if infer_fps is not None:
        infer_interval = int(video_info.fps / infer_fps)
        print(f"🎯 Inferencia: 1 cada {infer_interval} frames ({infer_fps} FPS)")
        print(f"   Display: {video_info.fps} FPS (todos los frames con última máscara)")

    print(f"\n🎥 Procesando {video_info.total_frames} frames...")
    if show_live:
        print("👁️  Live preview habilitado (presiona 'q' para salir)")

    # Variable para mantener última detección
    last_detections = sv.Detections.empty()
    last_crop_x = 0
    last_crop_y = 0

    with sv.VideoSink(target_path=str(output_video), video_info=video_info) as sink:
        for frame_idx, frame in enumerate(tqdm(frame_generator, total=video_info.total_frames, desc="Frames")):
            # Determinar si debemos inferir en este frame
            should_infer = (infer_interval is None) or (frame_idx % infer_interval == 0)

            if should_infer:
                # Aplicar focus lens si está configurado
                if focus_size:
                    crop, crop_x, crop_y, scale_factor = apply_focus_lens(
                        frame, focus_size, focus_x, focus_y, focus_strategy
                    )
                    frame_to_infer = crop
                    last_crop_x = crop_x
                    last_crop_y = crop_y
                else:
                    frame_to_infer = frame
                    crop_x = 0
                    crop_y = 0
                    last_crop_x = 0
                    last_crop_y = 0

                # Inferencia FastSAM (Ultralytics)
                results = model(
                    frame_to_infer,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    verbose=False
                )[0]

                # Convertir a sv.Detections
                detections = sv.Detections.from_ultralytics(results)

                total_detections += len(detections)
                inference_count += 1

                # Mapear al frame completo si usamos focus lens
                if focus_size:
                    detections = map_detections_to_full_frame(
                        detections, crop_x, crop_y,
                        video_info.width, video_info.height
                    )

                # Guardar como última detección
                last_detections = detections
            else:
                # Reutilizar última detección
                detections = last_detections
                crop_x = last_crop_x
                crop_y = last_crop_y

            # Anotar frame
            annotated_frame = mask_annotator.annotate(
                scene=frame.copy(),
                detections=detections
            )

            # Labels
            if len(detections) > 0 and detections.confidence is not None:
                labels = [f"{conf:.2f}" for conf in detections.confidence]
                annotated_frame = label_annotator.annotate(
                    scene=annotated_frame,
                    detections=detections,
                    labels=labels
                )

            # Dibujar rectángulo del focus lens
            if focus_size:
                cv2.rectangle(
                    annotated_frame,
                    (crop_x, crop_y),
                    (crop_x + focus_size, crop_y + focus_size),
                    color=(0, 255, 0),
                    thickness=3
                )
                cv2.putText(
                    annotated_frame,
                    f"Focus Lens {focus_size}x{focus_size}",
                    (crop_x + 10, crop_y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            # Guardar frame
            sink.write_frame(frame=annotated_frame)

            # Live preview
            if show_live:
                display_frame = annotated_frame
                if video_info.width > 1280:
                    scale = 1280 / video_info.width
                    new_w = int(video_info.width * scale)
                    new_h = int(video_info.height * scale)
                    display_frame = cv2.resize(annotated_frame, (new_w, new_h))

                cv2.imshow(f"FastSAM - {model_name}", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n⚠️  Live preview cancelado")
                    break

            frame_count += 1

    if show_live:
        cv2.destroyAllWindows()

    elapsed_time = time.time() - start_time

    # Métricas
    fps = frame_count / elapsed_time if elapsed_time > 0 else 0
    avg_detections = total_detections / inference_count if inference_count > 0 else 0
    infer_fps_actual = inference_count / elapsed_time if elapsed_time > 0 else 0

    metrics = {
        "model": f"{model_name} (FastSAM)",
        "total_frames": frame_count,
        "inference_frames": inference_count,
        "elapsed_time": elapsed_time,
        "fps": fps,
        "infer_fps": infer_fps_actual,
        "avg_detections": avg_detections,
        "output_path": output_video
    }

    print(f"⏱️  Tiempo total: {elapsed_time:.2f}s")
    print(f"🎞️  FPS display: {fps:.2f}")
    if infer_fps is not None:
        print(f"🎯 FPS inferencia real: {infer_fps_actual:.2f} ({inference_count} inferencias)")
    print(f"📦 Segmentos promedio: {avg_detections:.1f} por inferencia")
    print(f"💾 Video guardado: {output_video}")

    return metrics


def main():
    """Pipeline FastSAM con focus lens"""

    parser = argparse.ArgumentParser(
        description="Inferencia FastSAM con Focus Lens + Supervision",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:

  # FastSAM con inferencia 1 FPS (fluido, máscara se actualiza 1x/seg)
  uv run inference_fastsam_sv_lens.py --infer-fps 1.0 --show --video videos/vador3.mp4

  # FastSAM con inferencia 0.5 FPS (1 cada 2 segundos) + focus lens
  uv run inference_fastsam_sv_lens.py --infer-fps 0.5 --focus-size 400 --show --video videos/vador3.mp4

  # FastSAM con todos los frames (sin throttling)
  uv run inference_fastsam_sv_lens.py --show --video videos/vador3.mp4

  # FastSAM 1 FPS con focus lens 400x400
  uv run inference_fastsam_sv_lens.py --infer-fps 1.0 --focus-size 400 --show --video videos/vador3.mp4

  # Estrategia pad (rellenar negro)
  uv run inference_fastsam_sv_lens.py --infer-fps 1.0 --focus-size 400 --focus-strategy pad --show --video videos/vador3.mp4

Diferencias FastSAM vs YOLO-seg:
  - FastSAM segmenta TODO (no necesita saber qué es)
  - Más rápido que SAM original, calidad similar
  - Arquitectura YOLO (familiar, optimizable)

Thresholds recomendados:
  - conf: 0.4 (default, más estricto que YOLO)
  - iou: 0.9 (default, más permisivo para máscaras)
        """
    )

    parser.add_argument(
        "--model",
        type=str,
        default="models/FastSAM-s.pt",
        help="Ruta al modelo FastSAM (.pt). Default: models/FastSAM-s.pt"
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
        default="results_fastsam",
        help="Directorio de salida"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Mostrar live preview"
    )
    parser.add_argument(
        "--focus-size",
        type=int,
        default=None,
        help="Tamaño del focus lens (múltiplo de 80)"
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
        help="Estrategia si frame < focus_size"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Confidence threshold (default: 0.4)"
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.9,
        help="IoU threshold para NMS (default: 0.9)"
    )
    parser.add_argument(
        "--infer-fps",
        type=float,
        default=None,
        help="FPS de inferencia (ej: 1.0 = 1 frame/seg, None = todos los frames). Default: None"
    )

    args = parser.parse_args()

    print("🎯 Bakery - FastSAM Inference with Focus Lens")
    print("=" * 70)
    print(f"📹 Video: {args.video}")
    print(f"🤖 Modelo: {args.model}")
    if args.focus_size:
        focus_pos = f"({args.focus_x}, {args.focus_y})" if args.focus_x is not None else "(centrado)"
        print(f"🎯 Focus Lens: {args.focus_size}x{args.focus_size} en {focus_pos} | Estrategia: {args.focus_strategy}")
    if args.show:
        print(f"👁️  Live preview: ENABLED")
    print(f"⚙️  Confidence: {args.conf} | IoU: {args.iou}")
    if args.infer_fps:
        print(f"🎯 Inferencia: {args.infer_fps} FPS (muestra todos los frames con última máscara)")

    # Validar modelo
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"\n❌ Error: Modelo no encontrado: {model_path}")
        print(f"\n💡 Tip: Descargar FastSAM:")
        print(f"   wget https://github.com/CASIA-IVA-Lab/FastSAM/releases/download/v0.1.0/FastSAM-s.pt -P models/")
        return

    # Validar video
    if not Path(args.video).exists():
        print(f"\n❌ Error: Video no encontrado: {args.video}")
        return

    print("\n✅ Archivos validados")
    print("=" * 70)

    # Inferencia
    try:
        metrics = run_inference_fastsam_lens(
            model_path, args.video, Path(args.output),
            args.show, args.focus_size, args.focus_x, args.focus_y,
            args.focus_strategy, args.conf, args.iou, args.infer_fps
        )

        print("\n" + "=" * 70)
        print("🎉 Inferencia FastSAM completada!")
        print(f"\n💡 FastSAM = Segment Anything rápido:")
        print("   ✅ Segmenta TODO (no necesita clases)")
        print("   ⚡ Arquitectura YOLO (más rápido que SAM original)")
        print("   🎯 Focus Lens mejora precisión en región de interés")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
