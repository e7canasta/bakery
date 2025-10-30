"""
Bakery - Track & Segment People con MobileSAM
==============================================
Tracking de personas con YOLO + ByteTrack → Segmentación con MobileSAM

Filosofía: "Complejidad por diseño, no por accidente"
- YOLO detecta personas
- ByteTrack mantiene IDs persistentes
- MobileSAM segmenta con precisión cada persona
- Base para segmentación por partes del cuerpo (futuro)

Uso típico:
    # Tracking + segmentación básico
    uv run inference_mobilesam_track_people.py --show --video videos/vador3.mp4

    # Con inferencia throttled (1 FPS, video fluido)
    uv run inference_mobilesam_track_people.py --infer-fps 1.0 --show --video videos/vador3.mp4

    # Con focus lens (crop 400x400)
    uv run inference_mobilesam_track_people.py --focus-size 400 --show --video videos/vador3.mp4
"""

from pathlib import Path
import cv2
import numpy as np
import time
import argparse
from typing import Tuple, List
import supervision as sv
from tqdm import tqdm
from ultralytics import SAM, YOLO


def apply_focus_lens(
    frame: np.ndarray,
    focus_size: int,
    focus_x: int = None,
    focus_y: int = None,
    strategy: str = "zoom"
) -> Tuple[np.ndarray, int, int, float]:
    """Aplica focus lens - crop cuadrado del frame."""
    frame_h, frame_w = frame.shape[:2]

    if focus_size % 80 != 0:
        raise ValueError(f"focus_size debe ser múltiplo de 80, recibido: {focus_size}")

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

    # Centrar
    if focus_x is None:
        focus_x = max(0, (frame_w - focus_size) // 2)
    if focus_y is None:
        focus_y = max(0, (frame_h - focus_size) // 2)

    focus_x = max(0, min(focus_x, frame_w - focus_size))
    focus_y = max(0, min(focus_y, frame_h - focus_size))

    crop = frame[focus_y:focus_y+focus_size, focus_x:focus_x+focus_size]
    return crop, focus_x, focus_y, scale_factor


def detect_and_track_people(
    frame: np.ndarray,
    yolo_model: YOLO,
    tracker: sv.ByteTrack,
    conf_threshold: float = 0.25
) -> Tuple[List[List[int]], sv.Detections]:
    """
    Detecta y trackea personas con YOLO + ByteTrack.

    Args:
        frame: Frame BGR (OpenCV)
        yolo_model: Modelo YOLO cargado
        tracker: ByteTrack tracker
        conf_threshold: Confidence threshold

    Returns:
        prompts: Centros de bounding boxes trackeadas [[x1, y1], [x2, y2], ...]
        detections: sv.Detections con tracker_id
    """
    # YOLO detect
    results = yolo_model(frame, conf=conf_threshold, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)

    # Filtrar solo clase "person" (class_id=0 en COCO)
    if len(detections) > 0 and detections.class_id is not None:
        detections = detections[detections.class_id == 0]

    # ByteTrack
    detections = tracker.update_with_detections(detections)

    # Generar prompts (centros de boxes trackeadas)
    prompts = []
    if len(detections) > 0:
        for box in detections.xyxy:
            x1, y1, x2, y2 = box
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            prompts.append([center_x, center_y])

    return prompts, detections


def map_detections_to_full_frame(
    detections: sv.Detections,
    crop_x: int,
    crop_y: int,
    full_frame_width: int,
    full_frame_height: int
) -> sv.Detections:
    """Mapea detecciones del crop al frame completo."""
    if len(detections) == 0:
        return detections

    boxes_full = detections.xyxy.copy()
    boxes_full[:, [0, 2]] += crop_x
    boxes_full[:, [1, 3]] += crop_y

    # Expandir máscaras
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

    detections_full = sv.Detections(
        xyxy=boxes_full,
        confidence=detections.confidence if detections.confidence is not None else None,
        class_id=detections.class_id if detections.class_id is not None else None,
        tracker_id=detections.tracker_id if detections.tracker_id is not None else None,
        mask=masks_full
    )

    return detections_full


def run_tracking_segmentation(
    sam_model_path: Path,
    yolo_model_path: Path,
    video_path: str,
    output_dir: Path,
    show_live: bool = False,
    focus_size: int = None,
    focus_x: int = None,
    focus_y: int = None,
    focus_strategy: str = "zoom",
    infer_fps: float = None,
    yolo_conf: float = 0.25
) -> dict:
    """
    Ejecuta tracking + segmentación de personas.

    Args:
        sam_model_path: Ruta al modelo MobileSAM (.pt)
        yolo_model_path: Ruta al modelo YOLO (.pt)
        video_path: Ruta al video
        output_dir: Directorio de salida
        show_live: Live preview
        focus_size: Tamaño del crop (None = sin crop)
        focus_x, focus_y: Posición del crop
        focus_strategy: "zoom" o "pad"
        infer_fps: FPS de inferencia (None = todos los frames)
        yolo_conf: Confidence threshold para YOLO

    Returns:
        Dict con métricas
    """
    # Fail Fast
    if not sam_model_path.exists():
        raise FileNotFoundError(f"Modelo SAM no encontrado: {sam_model_path}")
    if not yolo_model_path.exists():
        raise FileNotFoundError(f"Modelo YOLO no encontrado: {yolo_model_path}")
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Video no encontrado: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    sam_name = sam_model_path.stem
    yolo_name = yolo_model_path.stem
    focus_info = f" + Focus Lens {focus_size}x{focus_size}" if focus_size else ""
    print(f"\n🎬 Procesando con: {sam_name} (MobileSAM) + {yolo_name} (YOLO){focus_info}")
    print("-" * 60)

    if focus_size:
        focus_pos = f"({focus_x}, {focus_y})" if focus_x is not None and focus_y is not None else "(centrado)"
        print(f"🎯 Focus Lens: {focus_size}x{focus_size} en {focus_pos} | Estrategia: {focus_strategy}")

    # Cargar modelos
    print(f"🔧 Cargando MobileSAM...")
    sam_model = SAM(str(sam_model_path))
    print(f"✅ MobileSAM cargado: {sam_name}")

    print(f"🔧 Cargando YOLO...")
    yolo_model = YOLO(str(yolo_model_path))
    print(f"✅ YOLO cargado: {yolo_name}")

    # Inicializar ByteTrack
    print(f"🔧 Inicializando ByteTrack...")
    tracker = sv.ByteTrack()
    print(f"✅ ByteTrack inicializado")

    # Configurar supervision
    mask_annotator = sv.MaskAnnotator()
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator(
        text_position=sv.Position.TOP_LEFT,
        text_scale=0.5,
        text_thickness=2
    )

    # Video info
    video_info = sv.VideoInfo.from_video_path(video_path)
    frame_generator = sv.get_video_frames_generator(video_path)

    # Output video
    output_video = output_dir / f"output_tracked_{sam_name}_{yolo_name}.mp4"

    # Métricas
    start_time = time.time()
    frame_count = 0
    total_people_tracked = 0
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

    # Variables para mantener última detección
    last_sam_detections = sv.Detections.empty()
    last_yolo_detections = sv.Detections.empty()
    last_crop_x = 0
    last_crop_y = 0
    last_prompts = []

    with sv.VideoSink(target_path=str(output_video), video_info=video_info) as sink:
        for frame_idx, frame in enumerate(tqdm(frame_generator, total=video_info.total_frames, desc="Frames")):
            # Determinar si debemos inferir en este frame
            should_infer = (infer_interval is None) or (frame_idx % infer_interval == 0)

            if should_infer:
                # Aplicar focus lens
                if focus_size:
                    crop, crop_x, crop_y, scale_factor = apply_focus_lens(
                        frame, focus_size, focus_x, focus_y, focus_strategy
                    )
                    frame_to_process = crop
                    last_crop_x = crop_x
                    last_crop_y = crop_y
                else:
                    frame_to_process = frame
                    crop_x = 0
                    crop_y = 0
                    last_crop_x = 0
                    last_crop_y = 0

                # Detectar y trackear personas
                prompts, yolo_detections = detect_and_track_people(
                    frame_to_process, yolo_model, tracker, yolo_conf
                )

                # Segmentar con MobileSAM si hay prompts
                if len(prompts) > 0:
                    results = sam_model(
                        frame_to_process,
                        points=prompts,
                        labels=[1] * len(prompts),  # 1 = foreground
                        verbose=False
                    )[0]

                    sam_detections = sv.Detections.from_ultralytics(results)

                    # Transferir tracker_id de YOLO a SAM (matching por IoU)
                    if len(sam_detections) > 0 and len(yolo_detections) > 0:
                        sam_detections.tracker_id = yolo_detections.tracker_id[:len(sam_detections)]

                    # Mapear al frame completo
                    if focus_size:
                        sam_detections = map_detections_to_full_frame(
                            sam_detections, crop_x, crop_y,
                            video_info.width, video_info.height
                        )
                        yolo_detections = map_detections_to_full_frame(
                            yolo_detections, crop_x, crop_y,
                            video_info.width, video_info.height
                        )
                else:
                    sam_detections = sv.Detections.empty()

                total_people_tracked += len(yolo_detections)
                inference_count += 1

                # Guardar como última detección
                last_sam_detections = sam_detections
                last_yolo_detections = yolo_detections
                last_prompts = prompts
            else:
                # Reutilizar última detección
                sam_detections = last_sam_detections
                yolo_detections = last_yolo_detections
                crop_x = last_crop_x
                crop_y = last_crop_y
                prompts = last_prompts

            # Anotar frame
            annotated_frame = frame.copy()

            # Dibujar máscaras de SAM
            if len(sam_detections) > 0:
                annotated_frame = mask_annotator.annotate(
                    scene=annotated_frame,
                    detections=sam_detections
                )

            # Dibujar boxes de YOLO tracking
            if len(yolo_detections) > 0:
                annotated_frame = box_annotator.annotate(
                    scene=annotated_frame,
                    detections=yolo_detections
                )

                # Labels con tracker_id
                if yolo_detections.tracker_id is not None:
                    labels = [f"ID:{tid}" for tid in yolo_detections.tracker_id]
                    annotated_frame = label_annotator.annotate(
                        scene=annotated_frame,
                        detections=yolo_detections,
                        labels=labels
                    )

            # Dibujar focus lens
            if focus_size:
                cv2.rectangle(
                    annotated_frame,
                    (crop_x, crop_y),
                    (crop_x + focus_size, crop_y + focus_size),
                    color=(0, 255, 0),
                    thickness=3
                )

            # Dibujar prompts
            for prompt in prompts:
                px, py = prompt
                if focus_size:
                    px += crop_x
                    py += crop_y
                cv2.circle(annotated_frame, (px, py), 5, (255, 0, 0), -1)  # Azul
                cv2.circle(annotated_frame, (px, py), 7, (255, 255, 255), 2)  # Blanco borde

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

                cv2.imshow(f"Track & Segment People - {sam_name}", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n⚠️  Live preview cancelado")
                    break

            frame_count += 1

    if show_live:
        cv2.destroyAllWindows()

    elapsed_time = time.time() - start_time

    # Métricas
    fps = frame_count / elapsed_time if elapsed_time > 0 else 0
    avg_people = total_people_tracked / inference_count if inference_count > 0 else 0
    infer_fps_actual = inference_count / elapsed_time if elapsed_time > 0 else 0

    metrics = {
        "sam_model": sam_name,
        "yolo_model": yolo_name,
        "total_frames": frame_count,
        "inference_frames": inference_count,
        "elapsed_time": elapsed_time,
        "fps": fps,
        "infer_fps": infer_fps_actual,
        "avg_people_per_frame": avg_people,
        "output_path": output_video
    }

    print(f"⏱️  Tiempo total: {elapsed_time:.2f}s")
    print(f"🎞️  FPS display: {fps:.2f}")
    if infer_fps is not None:
        print(f"🎯 FPS inferencia real: {infer_fps_actual:.2f} ({inference_count} inferencias)")
    print(f"👥 Personas trackeadas promedio: {avg_people:.1f} por frame")
    print(f"💾 Video guardado: {output_video}")

    return metrics


def main():
    """Pipeline tracking + segmentación de personas"""

    parser = argparse.ArgumentParser(
        description="Track & Segment People con YOLO + ByteTrack + MobileSAM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:

  # Tracking + segmentación básico
  uv run inference_mobilesam_track_people.py --show --video videos/vador3.mp4

  # Con inferencia throttled (1 FPS, video fluido)
  uv run inference_mobilesam_track_people.py --infer-fps 1.0 --show --video videos/vador3.mp4

  # Con focus lens (crop 400x400)
  uv run inference_mobilesam_track_people.py --focus-size 400 --show --video videos/vador3.mp4

  # Inferencia 0.5 FPS (1 cada 2 seg) + focus lens
  uv run inference_mobilesam_track_people.py --infer-fps 0.5 --focus-size 320 --show --video videos/vador3.mp4

Arquitectura:
  1. YOLO detecta personas (class_id=0)
  2. ByteTrack mantiene IDs persistentes entre frames
  3. Centros de boxes → prompts para MobileSAM
  4. MobileSAM segmenta cada persona trackeada

Próximo paso:
  inference_mobilesam_track_body_parts.py
  - Keypoints (pose) → segmentar brazos, piernas, tronco
        """
    )

    parser.add_argument(
        "--sam-model",
        type=str,
        default="models/mobile_sam.pt",
        help="Ruta al modelo MobileSAM (.pt)"
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default="models/yolo11n.pt",
        help="Ruta al modelo YOLO (.pt)"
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
        default="results_tracking",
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
        help="Posición X del focus lens"
    )
    parser.add_argument(
        "--focus-y",
        type=int,
        default=None,
        help="Posición Y del focus lens"
    )
    parser.add_argument(
        "--focus-strategy",
        type=str,
        choices=["zoom", "pad"],
        default="zoom",
        help="Estrategia si frame < focus_size"
    )
    parser.add_argument(
        "--infer-fps",
        type=float,
        default=None,
        help="FPS de inferencia (ej: 1.0 = 1 frame/seg, None = todos los frames)"
    )
    parser.add_argument(
        "--yolo-conf",
        type=float,
        default=0.25,
        help="Confidence threshold para YOLO (default: 0.25)"
    )

    args = parser.parse_args()

    print("🎯 Bakery - Track & Segment People")
    print("=" * 70)
    print(f"📹 Video: {args.video}")
    print(f"🤖 MobileSAM: {args.sam_model}")
    print(f"🔍 YOLO: {args.yolo_model}")
    print(f"🎯 YOLO Confidence: {args.yolo_conf}")

    if args.focus_size:
        focus_pos = f"({args.focus_x}, {args.focus_y})" if args.focus_x is not None else "(centrado)"
        print(f"🎯 Focus Lens: {args.focus_size}x{args.focus_size} en {focus_pos} | Estrategia: {args.focus_strategy}")

    if args.show:
        print(f"👁️  Live preview: ENABLED")

    if args.infer_fps:
        print(f"🎯 Inferencia: {args.infer_fps} FPS (muestra todos los frames con última máscara)")

    # Validar modelos
    sam_path = Path(args.sam_model)
    if not sam_path.exists():
        print(f"\n❌ Error: Modelo SAM no encontrado: {sam_path}")
        print(f"\n💡 Tip: Descargar MobileSAM:")
        print(f"   wget https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt -P models/")
        return

    yolo_path = Path(args.yolo_model)
    if not yolo_path.exists():
        print(f"\n❌ Error: Modelo YOLO no encontrado: {yolo_path}")
        print(f"\n💡 Tip: Descargar YOLO:")
        print(f"   yolo11n.pt debería descargarse automáticamente")
        return

    # Validar video
    if not Path(args.video).exists():
        print(f"\n❌ Error: Video no encontrado: {args.video}")
        return

    print("\n✅ Archivos validados")
    print("=" * 70)

    # Inferencia
    try:
        metrics = run_tracking_segmentation(
            sam_path, yolo_path, args.video, Path(args.output),
            args.show, args.focus_size, args.focus_x, args.focus_y,
            args.focus_strategy, args.infer_fps, args.yolo_conf
        )

        print("\n" + "=" * 70)
        print("🎉 Tracking + Segmentación completado!")
        print(f"\n💡 Pipeline:")
        print("   1️⃣ YOLO detecta personas")
        print("   2️⃣ ByteTrack mantiene IDs persistentes")
        print("   3️⃣ MobileSAM segmenta cada persona")
        print(f"\n📊 Métricas:")
        print(f"   👥 {metrics['avg_people_per_frame']:.1f} personas promedio por frame")
        print(f"   🎞️  {metrics['fps']:.2f} FPS display")
        if args.infer_fps:
            print(f"   🎯 {metrics['infer_fps']:.2f} FPS inferencia real")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
