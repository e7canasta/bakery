"""
Bakery - Track & Segment Body Parts con MobileSAM
==================================================
Segmentación de partes del cuerpo usando keypoints de YOLO Pose

Filosofía: "Complejidad por diseño, no por accidente"
- YOLO Pose detecta personas + keypoints (17 puntos COCO)
- ByteTrack mantiene IDs persistentes
- Keypoints agrupados por parte del cuerpo:
  * Brazo derecho: hombro, codo, muñeca
  * Brazo izquierdo: hombro, codo, muñeca
  * Pierna derecha: cadera, rodilla, tobillo
  * Pierna izquierda: cadera, rodilla, tobillo
  * Tronco: hombros + caderas
- MobileSAM segmenta cada parte individualmente

Uso típico:
    # Segmentación de partes del cuerpo básico
    uv run inference_mobilesam_track_body_parts.py --show --video videos/vador3.mp4

    # Con inferencia throttled (1 FPS)
    uv run inference_mobilesam_track_body_parts.py --infer-fps 1.0 --show --video videos/vador3.mp4

    # Con focus lens
    uv run inference_mobilesam_track_body_parts.py --focus-size 400 --show --video videos/vador3.mp4

    # Solo algunas partes (ej: solo brazos)
    uv run inference_mobilesam_track_body_parts.py --parts left_arm right_arm --show --video videos/vador3.mp4
"""

from pathlib import Path
import cv2
import numpy as np
import time
import argparse
from typing import Tuple, List, Dict
import supervision as sv
from tqdm import tqdm
from ultralytics import SAM, YOLO


# COCO Keypoints (17 puntos)
COCO_KEYPOINTS = {
    0: "nose",
    1: "left_eye",
    2: "right_eye",
    3: "left_ear",
    4: "right_ear",
    5: "left_shoulder",
    6: "right_shoulder",
    7: "left_elbow",
    8: "right_elbow",
    9: "left_wrist",
    10: "right_wrist",
    11: "left_hip",
    12: "right_hip",
    13: "left_knee",
    14: "right_knee",
    15: "left_ankle",
    16: "right_ankle"
}

# Agrupación de keypoints por parte del cuerpo
BODY_PARTS = {
    "left_arm": [5, 7, 9],      # left_shoulder, left_elbow, left_wrist
    "right_arm": [6, 8, 10],    # right_shoulder, right_elbow, right_wrist
    "left_leg": [11, 13, 15],   # left_hip, left_knee, left_ankle
    "right_leg": [12, 14, 16],  # right_hip, right_knee, right_ankle
    "torso": [5, 6, 11, 12],    # shoulders + hips
}

# Colores por parte del cuerpo (BGR)
PART_COLORS = {
    "left_arm": (255, 0, 0),     # Azul
    "right_arm": (0, 255, 0),    # Verde
    "left_leg": (0, 0, 255),     # Rojo
    "right_leg": (255, 255, 0),  # Cyan
    "torso": (255, 0, 255),      # Magenta
}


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

    if focus_x is None:
        focus_x = max(0, (frame_w - focus_size) // 2)
    if focus_y is None:
        focus_y = max(0, (frame_h - focus_size) // 2)

    focus_x = max(0, min(focus_x, frame_w - focus_size))
    focus_y = max(0, min(focus_y, frame_h - focus_size))

    crop = frame[focus_y:focus_y+focus_size, focus_x:focus_x+focus_size]
    return crop, focus_x, focus_y, scale_factor


def extract_keypoints_per_person(
    results,
    conf_threshold: float = 0.5
) -> List[np.ndarray]:
    """
    Extrae keypoints por persona desde YOLO Pose.

    Args:
        results: Resultados de YOLO Pose
        conf_threshold: Confidence threshold para keypoints

    Returns:
        Lista de arrays de keypoints por persona
        Cada array tiene shape (17, 3) donde 3 = (x, y, confidence)
    """
    if results.keypoints is None:
        return []

    keypoints_data = results.keypoints.data.cpu().numpy()  # Shape: (num_people, 17, 3)

    people_keypoints = []
    for person_kpts in keypoints_data:
        # Filtrar keypoints con baja confianza
        valid_kpts = person_kpts.copy()
        valid_kpts[person_kpts[:, 2] < conf_threshold] = [0, 0, 0]
        people_keypoints.append(valid_kpts)

    return people_keypoints


def generate_prompts_for_body_parts(
    keypoints: np.ndarray,
    body_parts: List[str],
    min_keypoints: int = 2
) -> Dict[str, List[List[int]]]:
    """
    Genera prompts para partes del cuerpo basados en keypoints.

    Args:
        keypoints: Array (17, 3) con keypoints de una persona
        body_parts: Lista de partes a segmentar (ej: ["left_arm", "right_arm"])
        min_keypoints: Mínimo de keypoints válidos para generar prompt

    Returns:
        Dict {part_name: [[x1, y1], [x2, y2], ...]}
    """
    prompts_by_part = {}

    for part_name in body_parts:
        if part_name not in BODY_PARTS:
            continue

        part_indices = BODY_PARTS[part_name]
        part_keypoints = []

        for idx in part_indices:
            x, y, conf = keypoints[idx]
            if conf > 0:  # Keypoint válido
                part_keypoints.append([int(x), int(y)])

        # Solo generar prompt si hay suficientes keypoints
        if len(part_keypoints) >= min_keypoints:
            prompts_by_part[part_name] = part_keypoints

    return prompts_by_part


def detect_and_track_people_pose(
    frame: np.ndarray,
    yolo_pose_model: YOLO,
    tracker: sv.ByteTrack,
    conf_threshold: float = 0.25
) -> Tuple[sv.Detections, List[np.ndarray]]:
    """
    Detecta personas con pose + tracking.

    Returns:
        detections: sv.Detections con tracker_id
        keypoints_list: Lista de keypoints por persona
    """
    results = yolo_pose_model(frame, conf=conf_threshold, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)

    # ByteTrack
    detections = tracker.update_with_detections(detections)

    # Extraer keypoints
    keypoints_list = extract_keypoints_per_person(results)

    return detections, keypoints_list


def segment_body_parts_with_sam(
    sam_model: SAM,
    frame: np.ndarray,
    keypoints_list: List[np.ndarray],
    body_parts: List[str],
    min_keypoints: int = 2
) -> Dict[str, List[np.ndarray]]:
    """
    Segmenta partes del cuerpo con MobileSAM.

    Args:
        sam_model: Modelo SAM cargado
        frame: Frame BGR
        keypoints_list: Lista de keypoints por persona
        body_parts: Partes a segmentar
        min_keypoints: Mínimo de keypoints para segmentar

    Returns:
        Dict {part_name: [mask1, mask2, ...]} - Una máscara por persona
    """
    masks_by_part = {part: [] for part in body_parts}

    for person_keypoints in keypoints_list:
        prompts_by_part = generate_prompts_for_body_parts(
            person_keypoints, body_parts, min_keypoints
        )

        for part_name, prompts in prompts_by_part.items():
            if len(prompts) == 0:
                continue

            # Segmentar esta parte con SAM
            results = sam_model(
                frame,
                points=prompts,
                labels=[1] * len(prompts),  # Todos foreground
                verbose=False
            )[0]

            detections = sv.Detections.from_ultralytics(results)

            # Guardar máscaras
            if detections.mask is not None and len(detections.mask) > 0:
                # Tomar la primera máscara (SAM puede generar varias, usamos la principal)
                mask = detections.mask[0]
                masks_by_part[part_name].append(mask)

    return masks_by_part


def run_body_parts_segmentation(
    sam_model_path: Path,
    yolo_pose_model_path: Path,
    video_path: str,
    output_dir: Path,
    body_parts: List[str],
    show_live: bool = False,
    focus_size: int = None,
    focus_x: int = None,
    focus_y: int = None,
    focus_strategy: str = "zoom",
    infer_fps: float = None,
    yolo_conf: float = 0.25,
    kpt_conf: float = 0.5,
    min_keypoints: int = 2
) -> dict:
    """
    Ejecuta tracking + segmentación de partes del cuerpo.

    Args:
        sam_model_path: Ruta al modelo MobileSAM
        yolo_pose_model_path: Ruta al modelo YOLO Pose
        video_path: Ruta al video
        output_dir: Directorio de salida
        body_parts: Lista de partes a segmentar
        show_live: Live preview
        focus_size: Tamaño del crop
        focus_x, focus_y: Posición del crop
        focus_strategy: "zoom" o "pad"
        infer_fps: FPS de inferencia
        yolo_conf: Confidence threshold para YOLO
        kpt_conf: Confidence threshold para keypoints
        min_keypoints: Mínimo keypoints para segmentar parte

    Returns:
        Dict con métricas
    """
    # Fail Fast
    if not sam_model_path.exists():
        raise FileNotFoundError(f"Modelo SAM no encontrado: {sam_model_path}")
    if not yolo_pose_model_path.exists():
        raise FileNotFoundError(f"Modelo YOLO Pose no encontrado: {yolo_pose_model_path}")
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Video no encontrado: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    sam_name = sam_model_path.stem
    yolo_name = yolo_pose_model_path.stem
    focus_info = f" + Focus Lens {focus_size}x{focus_size}" if focus_size else ""

    print(f"\n🎬 Procesando con: {sam_name} (MobileSAM) + {yolo_name} (YOLO Pose){focus_info}")
    print("-" * 60)
    print(f"🎯 Partes a segmentar: {', '.join(body_parts)}")

    if focus_size:
        focus_pos = f"({focus_x}, {focus_y})" if focus_x is not None and focus_y is not None else "(centrado)"
        print(f"🎯 Focus Lens: {focus_size}x{focus_size} en {focus_pos} | Estrategia: {focus_strategy}")

    # Cargar modelos
    print(f"🔧 Cargando MobileSAM...")
    sam_model = SAM(str(sam_model_path))
    print(f"✅ MobileSAM cargado: {sam_name}")

    print(f"🔧 Cargando YOLO Pose...")
    yolo_pose_model = YOLO(str(yolo_pose_model_path))
    print(f"✅ YOLO Pose cargado: {yolo_name}")

    # Inicializar ByteTrack
    print(f"🔧 Inicializando ByteTrack...")
    tracker = sv.ByteTrack()
    print(f"✅ ByteTrack inicializado")

    # Video info
    video_info = sv.VideoInfo.from_video_path(video_path)
    frame_generator = sv.get_video_frames_generator(video_path)

    # Output video
    parts_str = "_".join(body_parts)
    output_video = output_dir / f"output_body_parts_{sam_name}_{yolo_name}.mp4"

    # Métricas
    start_time = time.time()
    frame_count = 0
    total_people_tracked = 0
    total_parts_segmented = 0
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
    last_detections = sv.Detections.empty()
    last_masks_by_part = {part: [] for part in body_parts}
    last_keypoints_list = []
    last_crop_x = 0
    last_crop_y = 0

    with sv.VideoSink(target_path=str(output_video), video_info=video_info) as sink:
        for frame_idx, frame in enumerate(tqdm(frame_generator, total=video_info.total_frames, desc="Frames")):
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

                # Detectar personas con pose + tracking
                detections, keypoints_list = detect_and_track_people_pose(
                    frame_to_process, yolo_pose_model, tracker, yolo_conf
                )

                # Segmentar partes del cuerpo con SAM
                if len(keypoints_list) > 0:
                    masks_by_part = segment_body_parts_with_sam(
                        sam_model, frame_to_process, keypoints_list,
                        body_parts, min_keypoints
                    )

                    # Mapear máscaras al frame completo si usamos focus lens
                    if focus_size:
                        for part_name in masks_by_part:
                            mapped_masks = []
                            for mask in masks_by_part[part_name]:
                                mask_full = np.zeros((video_info.height, video_info.width), dtype=bool)
                                crop_h, crop_w = mask.shape
                                y_end = min(crop_y + crop_h, video_info.height)
                                x_end = min(crop_x + crop_w, video_info.width)
                                actual_h = y_end - crop_y
                                actual_w = x_end - crop_x
                                mask_full[crop_y:y_end, crop_x:x_end] = mask[:actual_h, :actual_w]
                                mapped_masks.append(mask_full)
                            masks_by_part[part_name] = mapped_masks
                else:
                    masks_by_part = {part: [] for part in body_parts}

                total_people_tracked += len(detections)
                total_parts_segmented += sum(len(masks) for masks in masks_by_part.values())
                inference_count += 1

                last_detections = detections
                last_masks_by_part = masks_by_part
                last_keypoints_list = keypoints_list
            else:
                # Reutilizar última detección
                detections = last_detections
                masks_by_part = last_masks_by_part
                keypoints_list = last_keypoints_list
                crop_x = last_crop_x
                crop_y = last_crop_y

            # Anotar frame
            annotated_frame = frame.copy()

            # Dibujar máscaras por parte del cuerpo (con colores distintos)
            for part_name, masks in masks_by_part.items():
                color = PART_COLORS.get(part_name, (255, 255, 255))
                for mask in masks:
                    # Crear overlay con color específico
                    colored_mask = np.zeros_like(annotated_frame)
                    colored_mask[mask] = color
                    annotated_frame = cv2.addWeighted(annotated_frame, 1.0, colored_mask, 0.4, 0)

            # Dibujar keypoints
            if focus_size:
                # Ajustar keypoints al frame completo
                for person_kpts in keypoints_list:
                    for kpt_idx, (x, y, conf) in enumerate(person_kpts):
                        if conf > 0:
                            px = int(x + crop_x)
                            py = int(y + crop_y)
                            cv2.circle(annotated_frame, (px, py), 3, (0, 255, 255), -1)
            else:
                for person_kpts in keypoints_list:
                    for kpt_idx, (x, y, conf) in enumerate(person_kpts):
                        if conf > 0:
                            cv2.circle(annotated_frame, (int(x), int(y)), 3, (0, 255, 255), -1)

            # Dibujar focus lens
            if focus_size:
                cv2.rectangle(
                    annotated_frame,
                    (crop_x, crop_y),
                    (crop_x + focus_size, crop_y + focus_size),
                    color=(0, 255, 0),
                    thickness=3
                )

            # Leyenda de colores
            y_offset = 30
            for part_name in body_parts:
                color = PART_COLORS.get(part_name, (255, 255, 255))
                cv2.putText(
                    annotated_frame,
                    f"{part_name}",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )
                y_offset += 30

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

                cv2.imshow(f"Body Parts Segmentation - {sam_name}", display_frame)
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
    avg_parts = total_parts_segmented / inference_count if inference_count > 0 else 0
    infer_fps_actual = inference_count / elapsed_time if elapsed_time > 0 else 0

    metrics = {
        "sam_model": sam_name,
        "yolo_model": yolo_name,
        "body_parts": body_parts,
        "total_frames": frame_count,
        "inference_frames": inference_count,
        "elapsed_time": elapsed_time,
        "fps": fps,
        "infer_fps": infer_fps_actual,
        "avg_people_per_frame": avg_people,
        "avg_parts_per_frame": avg_parts,
        "output_path": output_video
    }

    print(f"⏱️  Tiempo total: {elapsed_time:.2f}s")
    print(f"🎞️  FPS display: {fps:.2f}")
    if infer_fps is not None:
        print(f"🎯 FPS inferencia real: {infer_fps_actual:.2f} ({inference_count} inferencias)")
    print(f"👥 Personas trackeadas promedio: {avg_people:.1f} por frame")
    print(f"🦾 Partes segmentadas promedio: {avg_parts:.1f} por frame")
    print(f"💾 Video guardado: {output_video}")

    return metrics


def main():
    """Pipeline tracking + segmentación de partes del cuerpo"""

    parser = argparse.ArgumentParser(
        description="Track & Segment Body Parts con YOLO Pose + ByteTrack + MobileSAM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:

  # Segmentar todas las partes del cuerpo
  uv run inference_mobilesam_track_body_parts.py --show --video videos/vador3.mp4

  # Solo brazos
  uv run inference_mobilesam_track_body_parts.py --parts left_arm right_arm --show --video videos/vador3.mp4

  # Solo piernas con inferencia throttled
  uv run inference_mobilesam_track_body_parts.py --parts left_leg right_leg --infer-fps 1.0 --show --video videos/vador3.mp4

  # Brazos + tronco con focus lens
  uv run inference_mobilesam_track_body_parts.py --parts left_arm right_arm torso --focus-size 400 --show --video videos/vador3.mp4

Partes disponibles:
  - left_arm: Brazo izquierdo (hombro, codo, muñeca)
  - right_arm: Brazo derecho (hombro, codo, muñeca)
  - left_leg: Pierna izquierda (cadera, rodilla, tobillo)
  - right_leg: Pierna derecha (cadera, rodilla, tobillo)
  - torso: Tronco (hombros + caderas)

Arquitectura:
  1. YOLO Pose detecta personas + 17 keypoints COCO
  2. ByteTrack mantiene IDs persistentes
  3. Keypoints agrupados por parte del cuerpo
  4. MobileSAM segmenta cada parte usando keypoints como prompts
  5. Cada parte tiene color único en visualización
        """
    )

    parser.add_argument(
        "--sam-model",
        type=str,
        default="models/mobile_sam.pt",
        help="Ruta al modelo MobileSAM (.pt)"
    )
    parser.add_argument(
        "--yolo-pose-model",
        type=str,
        default="models/yolo11n-pose.pt",
        help="Ruta al modelo YOLO Pose (.pt)"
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
        default="results_body_parts",
        help="Directorio de salida"
    )
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["left_arm", "right_arm", "left_leg", "right_leg", "torso"],
        choices=["left_arm", "right_arm", "left_leg", "right_leg", "torso"],
        help="Partes del cuerpo a segmentar"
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
    parser.add_argument(
        "--kpt-conf",
        type=float,
        default=0.5,
        help="Confidence threshold para keypoints (default: 0.5)"
    )
    parser.add_argument(
        "--min-keypoints",
        type=int,
        default=2,
        help="Mínimo keypoints válidos para segmentar parte (default: 2)"
    )

    args = parser.parse_args()

    print("🎯 Bakery - Track & Segment Body Parts")
    print("=" * 70)
    print(f"📹 Video: {args.video}")
    print(f"🤖 MobileSAM: {args.sam_model}")
    print(f"🔍 YOLO Pose: {args.yolo_pose_model}")
    print(f"🦾 Partes: {', '.join(args.parts)}")
    print(f"🎯 YOLO Confidence: {args.yolo_conf}")
    print(f"🎯 Keypoint Confidence: {args.kpt_conf}")
    print(f"🎯 Min Keypoints: {args.min_keypoints}")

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

    yolo_pose_path = Path(args.yolo_pose_model)
    if not yolo_pose_path.exists():
        print(f"\n❌ Error: Modelo YOLO Pose no encontrado: {yolo_pose_path}")
        print(f"\n💡 Tip: El modelo se descargará automáticamente al ejecutar por primera vez")
        print(f"   O descarga manualmente: yolo11n-pose.pt")
        return

    # Validar video
    if not Path(args.video).exists():
        print(f"\n❌ Error: Video no encontrado: {args.video}")
        return

    print("\n✅ Archivos validados")
    print("=" * 70)

    # Colores de partes
    print("\n🎨 Colores de partes:")
    for part in args.parts:
        color = PART_COLORS.get(part, (255, 255, 255))
        color_name = {
            (255, 0, 0): "Azul",
            (0, 255, 0): "Verde",
            (0, 0, 255): "Rojo",
            (255, 255, 0): "Cyan",
            (255, 0, 255): "Magenta"
        }.get(color, "Blanco")
        print(f"   {part}: {color_name}")

    print("=" * 70)

    # Inferencia
    try:
        metrics = run_body_parts_segmentation(
            sam_path, yolo_pose_path, args.video, Path(args.output),
            args.parts, args.show, args.focus_size, args.focus_x, args.focus_y,
            args.focus_strategy, args.infer_fps, args.yolo_conf,
            args.kpt_conf, args.min_keypoints
        )

        print("\n" + "=" * 70)
        print("🎉 Segmentación de partes del cuerpo completada!")
        print(f"\n💡 Pipeline:")
        print("   1️⃣ YOLO Pose detecta personas + 17 keypoints")
        print("   2️⃣ ByteTrack mantiene IDs persistentes")
        print("   3️⃣ Keypoints agrupados por parte del cuerpo")
        print("   4️⃣ MobileSAM segmenta cada parte individualmente")
        print(f"\n📊 Métricas:")
        print(f"   👥 {metrics['avg_people_per_frame']:.1f} personas promedio por frame")
        print(f"   🦾 {metrics['avg_parts_per_frame']:.1f} partes segmentadas promedio por frame")
        print(f"   🎞️  {metrics['fps']:.2f} FPS display")
        if args.infer_fps:
            print(f"   🎯 {metrics['infer_fps']:.2f} FPS inferencia real")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
