"""
Bakery - MobileSAM Inference with Focus Lens + Supervision
===========================================================
Inferencia con MobileSAM (Mobile Segment Anything Model) usando supervision.

Filosofía: "Complejidad por diseño, no por accidente"
- MobileSAM = SAM optimizado para mobile/edge
- Focus Lens para región de interés
- Supervision para anotaciones profesionales
- Múltiples estrategias de prompting configurables

Estrategias de Prompting:
  1. center: Punto central del frame/crop
  2. grid: Grid de puntos uniformemente distribuidos
  3. yolo: Detectar con YOLO primero, usar boxes como prompts
  4. fixed: Punto fijo configurable (x, y)

Uso típico:
    # MobileSAM con prompt center + focus lens
    uv run inference_mobilesam_sv_lens.py --prompt-strategy center --focus-size 400 --show

    # MobileSAM con grid de prompts (4x4)
    uv run inference_mobilesam_sv_lens.py --prompt-strategy grid --grid-size 4 --show

    # MobileSAM con YOLO pre-detection
    uv run inference_mobilesam_sv_lens.py --prompt-strategy yolo --yolo-model models/yolo11n.pt --show

    # MobileSAM con punto fijo
    uv run inference_mobilesam_sv_lens.py --prompt-strategy fixed --prompt-x 384 --prompt-y 216 --show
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


def generate_prompts_center(frame_width: int, frame_height: int) -> List[List[int]]:
    """Genera prompt en el centro del frame."""
    center_x = frame_width // 2
    center_y = frame_height // 2
    return [[center_x, center_y]]


def generate_prompts_grid(
    frame_width: int,
    frame_height: int,
    grid_size: int = 3
) -> List[List[int]]:
    """
    Genera grid de prompts uniformemente distribuidos.

    Args:
        frame_width: Ancho del frame
        frame_height: Alto del frame
        grid_size: NxN grid (ej: 3 = 3x3 = 9 puntos)

    Returns:
        Lista de puntos [[x1, y1], [x2, y2], ...]
    """
    points = []
    step_x = frame_width // (grid_size + 1)
    step_y = frame_height // (grid_size + 1)

    for i in range(1, grid_size + 1):
        for j in range(1, grid_size + 1):
            x = step_x * j
            y = step_y * i
            points.append([x, y])

    return points


def generate_prompts_yolo(
    frame: np.ndarray,
    yolo_model: YOLO,
    conf_threshold: float = 0.25
) -> List[List[int]]:
    """
    Genera prompts usando YOLO para detectar objetos.

    Args:
        frame: Frame BGR (OpenCV)
        yolo_model: Modelo YOLO cargado
        conf_threshold: Confidence threshold

    Returns:
        Lista de centros de bounding boxes [[x1, y1], [x2, y2], ...]
    """
    results = yolo_model(frame, conf=conf_threshold, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)

    if len(detections) == 0:
        # Fallback: centro del frame
        return generate_prompts_center(frame.shape[1], frame.shape[0])

    # Usar centros de boxes como prompts
    points = []
    for box in detections.xyxy:
        x1, y1, x2, y2 = box
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        points.append([center_x, center_y])

    return points


def generate_prompts_fixed(x: int, y: int) -> List[List[int]]:
    """Genera prompt en posición fija."""
    return [[x, y]]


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
        mask=masks_full
    )

    return detections_full


def run_inference_mobilesam_lens(
    model_path: Path,
    video_path: str,
    output_dir: Path,
    show_live: bool = False,
    focus_size: int = None,
    focus_x: int = None,
    focus_y: int = None,
    focus_strategy: str = "zoom",
    prompt_strategy: str = "center",
    grid_size: int = 3,
    yolo_model_path: str = None,
    prompt_x: int = None,
    prompt_y: int = None,
    infer_fps: float = None
) -> dict:
    """
    Ejecuta inferencia MobileSAM con focus lens.

    Args:
        model_path: Ruta al modelo MobileSAM (.pt)
        video_path: Ruta al video
        output_dir: Directorio de salida
        show_live: Live preview
        focus_size: Tamaño del crop
        focus_x, focus_y: Posición del crop
        focus_strategy: "zoom" o "pad"
        prompt_strategy: "center", "grid", "yolo", "fixed"
        grid_size: Tamaño del grid (para strategy=grid)
        yolo_model_path: Modelo YOLO (para strategy=yolo)
        prompt_x, prompt_y: Posición fija (para strategy=fixed)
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
    print(f"\n🎬 Procesando con: {model_name} (MobileSAM{focus_info})")
    print("-" * 60)

    if focus_size:
        focus_pos = f"({focus_x}, {focus_y})" if focus_x is not None and focus_y is not None else "(centrado)"
        print(f"🎯 Focus Lens: {focus_size}x{focus_size} en {focus_pos} | Estrategia: {focus_strategy}")

    print(f"🎯 Prompt Strategy: {prompt_strategy}")
    if prompt_strategy == "grid":
        print(f"   Grid size: {grid_size}x{grid_size} = {grid_size*grid_size} puntos")
    elif prompt_strategy == "yolo":
        print(f"   YOLO model: {yolo_model_path}")
    elif prompt_strategy == "fixed":
        print(f"   Posición fija: ({prompt_x}, {prompt_y})")

    # Cargar MobileSAM
    print(f"🔧 Cargando MobileSAM...")
    model = SAM(str(model_path))
    print(f"✅ Modelo cargado: {model_name}")

    # Cargar YOLO si es necesario
    yolo_model = None
    if prompt_strategy == "yolo":
        if yolo_model_path is None:
            raise ValueError("prompt_strategy='yolo' requiere --yolo-model")
        print(f"🔧 Cargando YOLO para prompts...")
        yolo_model = YOLO(yolo_model_path)
        print(f"✅ YOLO cargado")

    # Configurar supervision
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

    # Variables para mantener última detección y prompts
    last_detections = sv.Detections.empty()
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
                    frame_to_infer = crop
                    infer_width = crop.shape[1]
                    infer_height = crop.shape[0]
                    last_crop_x = crop_x
                    last_crop_y = crop_y
                else:
                    frame_to_infer = frame
                    crop_x = 0
                    crop_y = 0
                    infer_width = video_info.width
                    infer_height = video_info.height
                    last_crop_x = 0
                    last_crop_y = 0

                # Generar prompts según estrategia
                if prompt_strategy == "center":
                    prompts = generate_prompts_center(infer_width, infer_height)
                elif prompt_strategy == "grid":
                    prompts = generate_prompts_grid(infer_width, infer_height, grid_size)
                elif prompt_strategy == "yolo":
                    prompts = generate_prompts_yolo(frame_to_infer, yolo_model)
                elif prompt_strategy == "fixed":
                    if prompt_x is None or prompt_y is None:
                        raise ValueError("prompt_strategy='fixed' requiere --prompt-x y --prompt-y")
                    prompts = generate_prompts_fixed(prompt_x, prompt_y)
                else:
                    raise ValueError(f"Estrategia inválida: {prompt_strategy}")

                # Inferencia MobileSAM con prompts
                results = model(
                    frame_to_infer,
                    points=prompts,
                    labels=[1] * len(prompts),  # 1 = foreground
                    verbose=False
                )[0]

                # Convertir a sv.Detections
                detections = sv.Detections.from_ultralytics(results)

                total_detections += len(detections)
                inference_count += 1

                # Mapear al frame completo
                if focus_size:
                    detections = map_detections_to_full_frame(
                        detections, crop_x, crop_y,
                        video_info.width, video_info.height
                    )

                # Guardar como última detección y prompts
                last_detections = detections
                last_prompts = prompts
            else:
                # Reutilizar última detección
                detections = last_detections
                crop_x = last_crop_x
                crop_y = last_crop_y
                prompts = last_prompts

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

            # Dibujar prompts y focus lens
            if focus_size:
                cv2.rectangle(
                    annotated_frame,
                    (crop_x, crop_y),
                    (crop_x + focus_size, crop_y + focus_size),
                    color=(0, 255, 0),
                    thickness=3
                )

            # Dibujar puntos de prompts (ajustados al frame completo)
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

                cv2.imshow(f"MobileSAM - {model_name}", display_frame)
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
        "model": f"{model_name} (MobileSAM)",
        "prompt_strategy": prompt_strategy,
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
    """Pipeline MobileSAM con prompting strategies"""

    parser = argparse.ArgumentParser(
        description="Inferencia MobileSAM con Focus Lens + Supervision",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:

  # MobileSAM con inferencia 1 FPS (fluido, máscara se actualiza 1x/seg)
  uv run inference_mobilesam_sv_lens.py --infer-fps 1.0 --prompt-strategy center --show --video videos/vador3.mp4

  # MobileSAM con inferencia 0.5 FPS (1 cada 2 segundos) + grid 4x4
  uv run inference_mobilesam_sv_lens.py --infer-fps 0.5 --prompt-strategy grid --grid-size 4 --show --video videos/vador3.mp4

  # MobileSAM con YOLO pre-detection + focus lens + 1 FPS
  uv run inference_mobilesam_sv_lens.py --infer-fps 1.0 --prompt-strategy yolo --yolo-model models/yolo11n.pt --focus-size 400 --show --video videos/vador3.mp4

  # MobileSAM con punto fijo + todos los frames (sin throttling)
  uv run inference_mobilesam_sv_lens.py --prompt-strategy fixed --prompt-x 384 --prompt-y 216 --show --video videos/vador3.mp4

  # MobileSAM con prompt center (default)
  uv run inference_mobilesam_sv_lens.py --prompt-strategy center --show

  # MobileSAM con grid 4x4 + focus lens 400
  uv run inference_mobilesam_sv_lens.py --prompt-strategy grid --grid-size 4 --focus-size 400 --show

Estrategias de Prompting:
  center: Un punto en el centro del frame (rápido, simple)
  grid: Grid NxN de puntos (más cobertura, más lento)
  yolo: YOLO detecta objetos primero, usa boxes como prompts (preciso)
  fixed: Punto fijo configurable (útil para objeto estático)

Performance (sin --infer-fps):
  - center: ~30 FPS (1 prompt)
  - grid 3x3: ~10 FPS (9 prompts)
  - grid 4x4: ~6 FPS (16 prompts)
  - yolo: Variable según detecciones

Con --infer-fps:
  - Video fluido a FPS nativo (todos los frames se muestran)
  - Inferencia cada N frames según --infer-fps
  - Última máscara se reutiliza en frames intermedios
        """
    )

    parser.add_argument(
        "--model",
        type=str,
        default="models/mobile_sam.pt",
        help="Ruta al modelo MobileSAM (.pt)"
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
        default="results_mobilesam",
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
        "--prompt-strategy",
        type=str,
        choices=["center", "grid", "yolo", "fixed"],
        default="center",
        help="Estrategia de prompting"
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=3,
        help="Tamaño del grid para strategy=grid (default: 3 = 3x3 = 9 puntos)"
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default=None,
        help="Modelo YOLO para strategy=yolo"
    )
    parser.add_argument(
        "--prompt-x",
        type=int,
        default=None,
        help="Posición X del prompt para strategy=fixed"
    )
    parser.add_argument(
        "--prompt-y",
        type=int,
        default=None,
        help="Posición Y del prompt para strategy=fixed"
    )
    parser.add_argument(
        "--infer-fps",
        type=float,
        default=None,
        help="FPS de inferencia (ej: 1.0 = 1 frame/seg, None = todos los frames). Default: None"
    )

    args = parser.parse_args()

    print("🎯 Bakery - MobileSAM Inference with Prompting Strategies")
    print("=" * 70)
    print(f"📹 Video: {args.video}")
    print(f"🤖 Modelo: {args.model}")
    print(f"🎯 Prompt Strategy: {args.prompt_strategy}")

    if args.focus_size:
        focus_pos = f"({args.focus_x}, {args.focus_y})" if args.focus_x is not None else "(centrado)"
        print(f"🎯 Focus Lens: {args.focus_size}x{args.focus_size} en {focus_pos} | Estrategia: {args.focus_strategy}")

    if args.prompt_strategy == "grid":
        print(f"📊 Grid size: {args.grid_size}x{args.grid_size} = {args.grid_size*args.grid_size} prompts")
    elif args.prompt_strategy == "yolo":
        print(f"🔍 YOLO model: {args.yolo_model}")
    elif args.prompt_strategy == "fixed":
        print(f"📍 Prompt fijo: ({args.prompt_x}, {args.prompt_y})")

    if args.show:
        print(f"👁️  Live preview: ENABLED")

    if args.infer_fps:
        print(f"🎯 Inferencia: {args.infer_fps} FPS (muestra todos los frames con última máscara)")

    # Validar modelo
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"\n❌ Error: Modelo no encontrado: {model_path}")
        print(f"\n💡 Tip: Descargar MobileSAM:")
        print(f"   wget https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt -P models/")
        return

    # Validar video
    if not Path(args.video).exists():
        print(f"\n❌ Error: Video no encontrado: {args.video}")
        return

    print("\n✅ Archivos validados")
    print("=" * 70)

    # Inferencia
    try:
        metrics = run_inference_mobilesam_lens(
            model_path, args.video, Path(args.output),
            args.show, args.focus_size, args.focus_x, args.focus_y,
            args.focus_strategy, args.prompt_strategy, args.grid_size,
            args.yolo_model, args.prompt_x, args.prompt_y, args.infer_fps
        )

        print("\n" + "=" * 70)
        print("🎉 Inferencia MobileSAM completada!")
        print(f"\n💡 MobileSAM = SAM optimizado:")
        print("   ✅ 60x más rápido que SAM original")
        print("   📱 Optimizado para mobile/edge")
        print("   🎯 Prompt-based: Dile qué segmentar")
        print(f"\n💡 Estrategia usada: {metrics['prompt_strategy']}")
        if metrics['prompt_strategy'] == "grid":
            print(f"   Grid más grande = más cobertura, más lento")
        elif metrics['prompt_strategy'] == "yolo":
            print(f"   YOLO guía a MobileSAM (mejor precisión)")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
