"""
Bakery - FP16 Segmentation + Pose + Privacy Effects - SINGLE MODEL WITH BLUR/PIXELATE
=====================================================================================
Versión HYBRID con Efectos de Privacidad: Segmentación + Pose skeleton + Blur/Pixelado.
Estilo visual Disney/Roger Rabbit con skeleton gris translúcido + efectos de privacidad.

Diferencias con versión original:
- Procesa 1 modelo segmentation + 1 modelo pose (hybrid approach)
- Segmentación: máscaras de color para TODOS los objetos
- Pose: skeleton (edges + vertices) solo para personas detectadas
- Estilo translúcido consistente en TODAS las anotaciones (mismo gris sutil)
- 🔒 NUEVO: Blur/Pixelado aplicable a personas (clase 0) - combinables en secuencia

Filosofía: "Complejidad por diseño, no por accidente"
- Inferencia optimizada OpenVINO FP16 en iGPU Intel Xe
- **Focus Lens**: Crop cuadrado configurable antes de inferir
- **Dual Model Pipeline**: Segmentation + Pose en paralelo
- **Anotaciones multicapa**: Background + Masks + Boxes + Labels + Skeleton
- **Privacy Effects**: Blur/Pixelado sobre MÁSCARA EXACTA de personas (silueta precisa)
- Live preview opcional para debugging
- Métricas de performance medibles

Visualización estilo Disney/Roger Rabbit (puro + esquinas + skeleton + privacy):
  🎬 Mundo B&W: Frame en gris medio (oscurecido para contraste)
  🔍 Focus Lens Region: Sutilmente más claro que el frame (~10% más brillante)
  ✨ Halo: Glow suave alrededor de detecciones (define límites sin líneas)
  📐 Esquinas bbox: Gris claro translúcido (30% opacity) - marcan los límites del bbox
  🎨 Objetos detectados:
     • Modo NORMAL: SILUETAS exactas (máscaras segmentación) - forma precisa
     • Modo SKETCH: RECTÁNGULOS (bounding boxes) - estilo celdas animación
  📊 Barra de confianza: Abajo DERECHA, gris translúcido (40% opacity, MUY discreta)
  🏷️ Labels: Abajo IZQUIERDA, TRANSLÚCIDO (40% opacity) - efecto fantasmal elegante
  🦴 Skeleton (Pose): Edges gris claro + Vertices gris medio (30% opacity) - sutil y uniforme
  🔒 Privacy Effects: Blur/Pixelado sobre MÁSCARA EXACTA (solo silueta) - aplicado ANTES del estilo Disney
  ✏️ Sketch Mode: Mundo como contornos blancos sobre negro, objetos en RECTÁNGULOS COLOR (boceto animación)
  
Estética clásica Disney (con esquinas + skeleton sutiles):
  - Frame base: gris medio oscurecido (0.6x → más contraste)
  - Focus lens: gris ligeramente más claro (1.1x del base)
  - Halo effect: Glow BLANCO/CELESTE (opacity=0.5) que define contornos como luz pura
  - Esquinas bbox: Gris claro translúcido (30% opacity) → marcan límites sin ser invasivas
  - Objetos detectados (modo normal): SILUETAS con color + brightness boost (1.2x) → forma precisa
  - Objetos detectados (modo sketch): RECTÁNGULOS con color + brightness boost → celdas de animación
  - Labels & barra: Translúcidos (40% opacity) → efecto fantasmal
  - Skeleton pose: Gris claro/medio (30% opacity) → líneas y puntos sutiles, no invasivos
  - Efecto normal: siluetas coloridas emergen del gris (toons precisos)
  - Efecto sketch: rectángulos coloridos emergen del boceto (estilo celdas clásicas)

Uso típico (versión HYBRID con POSE + Efectos de Privacidad):
    # Procesar con segmentation + pose (skeleton de personas)
    uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --focus-size 560

    # Procesar con modelo wide + pose
    uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens wide --focus-size 560

    # Filtrar solo personas (clase 0) - máscaras + skeleton
    uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --classes 0

    # Aplicar BLUR a personas para privacidad
    uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --blur

    # Aplicar PIXELADO a personas para privacidad
    uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --pixel

    # COMBINAR blur + pixelado (doble privacidad)
    uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --blur --pixel

    # Blur personalizado (kernel más grande = más blur)
    uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --blur --blur-kernel-size 101

    # Pixelado personalizado (pixel más grande = más pixelado)
    uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --pixel --pixel-size 40
    
    # Combinar blur + pixelado con parámetros custom
    uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --blur --blur-kernel-size 101 --pixel --pixel-size 30

  # Ajustar umbral de confianza (aplica a personas Y keypoints individuales)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --conf 0.5

  # Mostrar SOLO BRAZOS del skeleton (útil para análisis de movimiento de brazos)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --body-parts arms

  # Mostrar SOLO PIERNAS (análisis de marcha)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --body-parts legs

  # Mostrar TORSO + BRAZOS (parte superior del cuerpo)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --body-parts torso arms

  # Mostrar CABEZA + TORSO (estructura central)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --body-parts head torso

  # Combinar filtro anatómico + blur (privacidad con skeleton parcial)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --body-parts arms legs --blur

  # Con video y posición custom + blur
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --video videos/3.mp4 --focus-size 560 --focus-x 300 --focus-y 100 --blur

  # Con live preview para debugging
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --focus-size 560 --show

  # SKETCH MODE: Mundo como contornos blancos, objetos en COLOR (animación clásica)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --sketch

  # Sketch mode con ajuste de sensibilidad (thresholds Canny)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --sketch --sketch-low 50 --sketch-high 150

  # Combinar sketch + blur para personas (boceto + privacidad)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --sketch --blur

Diferencias entre versiones:
    - _single.py: Labels sólidos, sin esquinas bbox, sin pose, sin efectos de privacidad
    - _single_translucent.py: Labels translúcidos + esquinas bbox sutiles, sin pose, sin efectos de privacidad
    - _single_translucent_with_pose.py: Labels translúcidos + esquinas bbox + SKELETON de pose, sin efectos de privacidad
    - _single_translucent_with_pose_pixel_blur.py: Todo lo anterior + BLUR/PIXELADO para privacidad de personas
"""

from pathlib import Path
import openvino as ov
import cv2
import numpy as np
import time
import argparse
from typing import Tuple, List, Set
import supervision as sv
from tqdm import tqdm


# Definición anatómica COCO Pose (17 keypoints)
# ===============================================
# Anatomía basada en convención estándar COCO keypoints
COCO_KEYPOINT_NAMES = [
    "nose",           # 0
    "left_eye",       # 1
    "right_eye",      # 2
    "left_ear",       # 3
    "right_ear",      # 4
    "left_shoulder",  # 5
    "right_shoulder", # 6
    "left_elbow",     # 7
    "right_elbow",    # 8
    "left_wrist",     # 9
    "right_wrist",    # 10
    "left_hip",       # 11
    "right_hip",      # 12
    "left_knee",      # 13
    "right_knee",     # 14
    "left_ankle",     # 15
    "right_ankle"     # 16
]

# Grupos anatómicos (anatomía artística clásica)
# ===============================================
BODY_PARTS = {
    "head": {
        "keypoints": {0, 1, 2, 3, 4},  # nose, eyes, ears
        "edges": [
            (0, 1), (0, 2),  # nose to eyes
            (1, 3), (2, 4),  # eyes to ears
        ],
        "description": "Cabeza (nariz, ojos, orejas)"
    },
    "torso": {
        "keypoints": {5, 6, 11, 12},  # shoulders, hips
        "edges": [
            (5, 6),   # shoulders
            (11, 12), # hips
            (5, 11),  # left shoulder to left hip
            (6, 12),  # right shoulder to right hip
        ],
        "description": "Tronco (hombros, caderas, columna)"
    },
    "arms": {
        "keypoints": {5, 6, 7, 8, 9, 10},  # shoulders, elbows, wrists
        "edges": [
            (5, 7),   # left shoulder to left elbow
            (7, 9),   # left elbow to left wrist
            (6, 8),   # right shoulder to right elbow
            (8, 10),  # right elbow to right wrist
        ],
        "description": "Brazos (hombros, codos, muñecas)"
    },
    "legs": {
        "keypoints": {11, 12, 13, 14, 15, 16},  # hips, knees, ankles
        "edges": [
            (11, 13), # left hip to left knee
            (13, 15), # left knee to left ankle
            (12, 14), # right hip to right knee
            (14, 16), # right knee to right ankle
        ],
        "description": "Piernas (caderas, rodillas, tobillos)"
    }
}


def get_active_keypoints_and_edges(body_parts_filter: List[str] = None) -> Tuple[Set[int], List[Tuple[int, int]]]:
    """
    Obtiene keypoints y edges activos según filtro de partes del cuerpo.
    
    Args:
        body_parts_filter: Lista de partes del cuerpo a mostrar 
                          ["head", "torso", "arms", "legs"]
                          None = todas las partes
    
    Returns:
        Tuple con:
        - active_keypoints: Set de índices de keypoints a mostrar
        - active_edges: Lista de tuplas (start, end) de conexiones a dibujar
    
    Filosofía anatómica:
        - head: Rasgos faciales (nariz, ojos, orejas)
        - torso: Estructura central (hombros, caderas, columna)
        - arms: Extremidades superiores (hombros, codos, muñecas)
        - legs: Extremidades inferiores (caderas, rodillas, tobillos)
    
    Ejemplo:
        # Solo mostrar brazos
        active_kp, active_edges = get_active_keypoints_and_edges(["arms"])
        
        # Mostrar torso + brazos (clásico para estudios de movimiento superior)
        active_kp, active_edges = get_active_keypoints_and_edges(["torso", "arms"])
        
        # Mostrar piernas (útil para análisis de marcha)
        active_kp, active_edges = get_active_keypoints_and_edges(["legs"])
    """
    if body_parts_filter is None:
        # Sin filtro: todas las partes
        body_parts_filter = list(BODY_PARTS.keys())
    
    # Validar partes
    invalid_parts = [p for p in body_parts_filter if p not in BODY_PARTS]
    if invalid_parts:
        raise ValueError(
            f"Partes del cuerpo inválidas: {invalid_parts}. "
            f"Válidas: {list(BODY_PARTS.keys())}"
        )
    
    # Acumular keypoints y edges activos
    active_keypoints = set()
    active_edges = []
    
    for part_name in body_parts_filter:
        part_def = BODY_PARTS[part_name]
        active_keypoints.update(part_def["keypoints"])
        active_edges.extend(part_def["edges"])
    
    # Remover edges duplicados (puede pasar si hay overlap entre partes)
    active_edges = list(set(active_edges))
    
    return active_keypoints, active_edges


def filter_keypoints_by_body_parts(
    keypoints: sv.KeyPoints,
    active_keypoints: Set[int]
) -> sv.KeyPoints:
    """
    Filtra keypoints para mostrar solo partes del cuerpo especificadas.
    
    Args:
        keypoints: KeyPoints completos (17 puntos COCO)
        active_keypoints: Set de índices de keypoints a mantener visibles
    
    Returns:
        KeyPoints con puntos filtrados (no activos marcados como [0,0])
    
    Técnica:
        - Keypoints NO activos se marcan como [0, 0] (invisible)
        - Esto permite que EdgeAnnotator los ignore automáticamente
        - Mantiene la estructura de 17 keypoints (compatible con annotators)
    """
    if len(keypoints) == 0:
        return keypoints
    
    # Copiar xy y confidence
    xy_filtered = keypoints.xy.copy()
    confidence_filtered = keypoints.confidence.copy()
    
    # Crear máscara de keypoints NO activos
    num_people, num_keypoints = xy_filtered.shape[:2]
    
    for kp_idx in range(num_keypoints):
        if kp_idx not in active_keypoints:
            # Marcar como invisible (convención: [0, 0])
            xy_filtered[:, kp_idx, :] = 0
            confidence_filtered[:, kp_idx] = 0
    
    # Crear nuevo KeyPoints con filtrado aplicado
    return sv.KeyPoints(
        xy=xy_filtered,
        confidence=confidence_filtered,
        class_id=keypoints.class_id
    )


class AnatomicalEdgeAnnotator(sv.EdgeAnnotator):
    """
    EdgeAnnotator custom que dibuja solo conexiones anatómicas específicas.
    
    Hereda de sv.EdgeAnnotator pero override del método annotate
    para dibujar solo las edges especificadas (no todas las COCO estándar).
    
    Uso:
        active_edges = [(5, 7), (7, 9)]  # Solo brazo izquierdo
        annotator = AnatomicalEdgeAnnotator(
            active_edges=active_edges,
            color=sv.Color.from_rgb_tuple((200, 200, 200)),
            thickness=1
        )
    """
    def __init__(
        self,
        active_edges: List[Tuple[int, int]],
        color=sv.Color.WHITE,
        thickness: int = 2,
        **kwargs
    ):
        """
        Args:
            active_edges: Lista de conexiones (start_idx, end_idx) a dibujar
            color: Color de las líneas
            thickness: Grosor de las líneas
        """
        super().__init__(color=color, thickness=thickness, **kwargs)
        self.active_edges = active_edges
    
    def annotate(
        self,
        scene: np.ndarray,
        key_points: sv.KeyPoints
    ) -> np.ndarray:
        """
        Dibuja solo las conexiones anatómicas especificadas.
        
        Override del método padre para control fino de edges.
        """
        if len(key_points) == 0:
            return scene
        
        # Dibujar cada edge activa
        for person_idx in range(len(key_points)):
            person_kp_xy = key_points.xy[person_idx]
            person_kp_conf = key_points.confidence[person_idx]
            
            for start_idx, end_idx in self.active_edges:
                # Verificar que ambos keypoints son válidos (no [0, 0])
                start_xy = person_kp_xy[start_idx]
                end_xy = person_kp_xy[end_idx]
                start_conf = person_kp_conf[start_idx]
                end_conf = person_kp_conf[end_idx]
                
                # Solo dibujar si ambos keypoints son válidos
                if (not np.allclose(start_xy, 0) and start_conf > 0 and
                    not np.allclose(end_xy, 0) and end_conf > 0):
                    
                    # Dibujar línea
                    cv2.line(
                        scene,
                        tuple(start_xy.astype(int)),
                        tuple(end_xy.astype(int)),
                        color=self.color.as_bgr(),
                        thickness=self.thickness,
                        lineType=cv2.LINE_AA
                    )
        
        return scene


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


def discover_pose_models(
    base_dir: Path,
    lens: str = None
) -> List[Path]:
    """
    Descubre modelos FP16 de pose en exports/fp16/sauron_pose/.

    Args:
        base_dir: Directorio base (exports/fp16/sauron_pose)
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
            f"No se encontraron modelos FP16 pose en {base_dir} "
            f"(lens={lens})"
        )

    return models


def postprocess_pose(
    output_data: np.ndarray,
    input_shape: Tuple[int, int],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Post-procesa salida de YOLO pose.

    Args:
        output_data: Salida del modelo [1, num_classes + 4 + num_keypoints*3, num_anchors]
                     Ej: [1, 56, 2100] = [1, 1 + 4 + 17*3, 2100] para COCO pose
        input_shape: (height, width) del input del modelo
        conf_threshold: Threshold de confidence
        iou_threshold: Threshold de IoU para NMS

    Returns:
        (boxes, scores, class_ids, keypoints)
        - boxes: [N, 4] en formato [x1, y1, x2, y2]
        - scores: [N]
        - class_ids: [N]
        - keypoints: [N, num_keypoints, 3] (x, y, confidence)
    """
    # YOLO pose output: [1, 56, 2100] -> [2100, 56]
    output_data = output_data.squeeze(0)

    if output_data.shape[0] < output_data.shape[1]:
        output_data = output_data.T  # [56, 2100] -> [2100, 56]

    # Extraer componentes
    # Para COCO pose: 56 = 4 (box) + 1 (class score) + 51 (17 keypoints * 3)
    boxes = output_data[:, :4]  # [x, y, w, h]
    scores = output_data[:, 4]  # confidence para clase persona

    # Keypoints: 17 puntos x 3 valores (x, y, conf)
    num_keypoints = 17
    keypoints_data = output_data[:, 5:5 + num_keypoints * 3]
    keypoints = keypoints_data.reshape(-1, num_keypoints, 3)

    # Filtrar por confidence
    mask = scores > conf_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    keypoints = keypoints[mask]

    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    # Convert xywh to xyxy
    boxes = xywh2xyxy(boxes)

    # NMS
    indices = nms(boxes, scores, iou_threshold)
    boxes = boxes[indices]
    scores = scores[indices]
    keypoints = keypoints[indices]

    # Class ID siempre es 0 (persona) para pose
    class_ids = np.zeros(len(boxes), dtype=int)

    return boxes, scores, class_ids, keypoints


def convert_to_supervision_keypoints(
    keypoints: np.ndarray,
    ratio: float,
    pad_w: float,
    pad_h: float,
    orig_width: int,
    orig_height: int,
    keypoint_conf_threshold: float = 0.5
) -> sv.KeyPoints:
    """
    Convierte keypoints de OpenVINO a formato supervision.KeyPoints.

    Args:
        keypoints: [N, num_keypoints, 3] keypoints en coords del input model (x, y, conf)
        ratio: Scale ratio del letterbox
        pad_w, pad_h: Padding del letterbox
        orig_width, orig_height: Dimensiones del frame original
        keypoint_conf_threshold: Umbral de confianza para keypoints individuales (default: 0.5)

    Returns:
        sv.KeyPoints con coordenadas en el frame original

    Note:
        Keypoints con confidence < threshold son marcados como [0, 0] (no visibles)
    """
    if len(keypoints) == 0:
        return sv.KeyPoints.empty()

    # Extraer xy y confidence
    xy = keypoints[:, :, :2].copy()  # [N, 17, 2]
    confidence = keypoints[:, :, 2].copy()   # [N, 17]

    # Crear máscara de keypoints con baja confianza (filtrar DESPUÉS de transformaciones)
    low_conf_mask = confidence < keypoint_conf_threshold

    # Primero: Deshacer letterbox (antes de filtrar, para transformar coordenadas correctamente)
    xy[:, :, 0] = (xy[:, :, 0] - pad_w) / ratio  # x
    xy[:, :, 1] = (xy[:, :, 1] - pad_h) / ratio  # y

    # Clampear a dimensiones originales
    xy[:, :, 0] = np.clip(xy[:, :, 0], 0, orig_width)
    xy[:, :, 1] = np.clip(xy[:, :, 1], 0, orig_height)

    # Ahora sí: Marcar keypoints con baja confianza como [0, 0] (DESPUÉS de transformaciones)
    # Convención estándar: [0, 0] = keypoint no visible/confiable
    xy[low_conf_mask] = 0  # Marcar como no visible
    confidence[low_conf_mask] = 0  # Confidence 0 para no visibles

    # Crear sv.KeyPoints
    return sv.KeyPoints(
        xy=xy.astype(np.float32),
        confidence=confidence.astype(np.float32),
        class_id=np.zeros(len(keypoints), dtype=int)  # Siempre persona (clase 0)
    )


def map_keypoints_to_full_frame(
    keypoints: sv.KeyPoints,
    crop_x: int,
    crop_y: int
) -> sv.KeyPoints:
    """
    Mapea keypoints del crop al frame completo.

    Args:
        keypoints: KeyPoints en coordenadas del crop
        crop_x: Offset X del crop en frame completo
        crop_y: Offset Y del crop en frame completo

    Returns:
        KeyPoints en coordenadas del frame completo

    Note:
        Keypoints marcados como [0, 0] (no visibles) NO reciben offset,
        permanecen en [0, 0] para que sean ignorados por annotators.
    """
    if len(keypoints) == 0:
        return keypoints

    # Copiar xy y aplicar offset
    xy_full = keypoints.xy.copy()

    # Crear máscara de keypoints válidos (NO son [0, 0])
    # Usar allclose para manejar pequeños errores de floating point
    valid_mask = ~np.all(np.isclose(xy_full, 0), axis=2)  # Shape: [N, num_keypoints]

    # Aplicar offset SOLO a keypoints válidos
    # Expandir mask a 3D para broadcasting con xy_full
    valid_mask_expanded = np.stack([valid_mask, valid_mask], axis=2)  # [N, num_keypoints, 2]

    # Aplicar offset solo donde valid_mask es True
    xy_full[:, :, 0] = np.where(valid_mask, xy_full[:, :, 0] + crop_x, 0)  # x
    xy_full[:, :, 1] = np.where(valid_mask, xy_full[:, :, 1] + crop_y, 0)  # y

    # Crear nuevo KeyPoints con coordenadas ajustadas
    return sv.KeyPoints(
        xy=xy_full,
        confidence=keypoints.confidence,
        class_id=keypoints.class_id
    )


def create_sketch_background(
    frame: np.ndarray,
    low_threshold: int = 50,
    high_threshold: int = 150,
    blur_ksize: int = 3
) -> np.ndarray:
    """
    Crea fondo estilo "boceto" usando edge detection (Canny).
    
    Args:
        frame: Frame BGR original
        low_threshold: Threshold bajo para Canny (default: 50)
        high_threshold: Threshold alto para Canny (default: 150)
        blur_ksize: Tamaño kernel para blur antes de Canny (default: 3)
    
    Returns:
        Frame estilo boceto: contornos blancos sobre fondo negro [H, W, 3]
    
    Filosofía Disney/Roger Rabbit:
        - Fondo negro profundo (como papel negro de animación)
        - Contornos blancos del mundo (edges detectados)
        - Objetos detectados emergerán en COLOR sobre este boceto
    
    Técnica:
        1. Convertir a grayscale
        2. Blur para reducir ruido
        3. Canny edge detection
        4. Invertir: contornos blancos sobre negro
        5. Expandir a 3 canales BGR
    """
    # Convertir a grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Blur para reducir ruido (ayuda a Canny a enfocarse en edges principales)
    if blur_ksize > 1:
        gray_blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    else:
        gray_blurred = gray
    
    # Canny edge detection
    edges = cv2.Canny(gray_blurred, low_threshold, high_threshold)
    
    # Invertir: queremos contornos BLANCOS sobre fondo NEGRO
    # Canny da blancos sobre negro, así que ya está bien
    # Solo necesitamos expandir a 3 canales
    sketch_frame = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    
    return sketch_frame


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
    focus_strategy: str = "zoom",
    class_filter: List[int] = None,
    conf_threshold: float = 0.25,
    pose_model_path: Path = None,
    apply_blur: bool = False,
    apply_pixelate: bool = False,
    blur_kernel_size: int = 51,
    pixelate_pixel_size: int = 20,
    body_parts_filter: List[str] = None,
    apply_sketch: bool = False,
    sketch_low_threshold: int = 50,
    sketch_high_threshold: int = 150
) -> dict:
    """
    Ejecuta inferencia con modelo FP16 segmentation usando supervision + focus lens + pose.

    Args:
        model_path: Ruta al .xml del modelo OpenVINO IR (FP16 segmentation)
        video_path: Ruta al video
        output_dir: Directorio para resultados
        device: Dispositivo OpenVINO (GPU para iGPU Intel)
        show_live: Si True, muestra preview en vivo (cv2.imshow)
        focus_size: Tamaño del crop cuadrado (None = sin crop, múltiplo de 80)
        focus_x: Posición X del crop (None = centrado)
        focus_y: Posición Y del crop (None = centrado)
        focus_strategy: Estrategia si frame < focus_size ("zoom" o "pad")
        class_filter: Lista de IDs de clases a mostrar (None = todas)
        conf_threshold: Umbral de confianza (0.0 - 1.0). Se aplica a:
                        - Detecciones de segmentación
                        - Detecciones de personas (pose)
                        - Keypoints individuales del skeleton
        pose_model_path: Ruta al .xml del modelo pose (None = sin pose estimation)
        apply_blur: Si True, aplica blur a personas detectadas (clase 0)
        apply_pixelate: Si True, aplica pixelado a personas detectadas (clase 0)
        blur_kernel_size: Tamaño del kernel para blur (debe ser impar, default: 51)
        pixelate_pixel_size: Tamaño del pixel para pixelado (default: 20)
        body_parts_filter: Lista de partes del cuerpo a mostrar en skeleton
                          ["head", "torso", "arms", "legs"] o None para todas
        apply_sketch: Si True, fondo como contornos (sketch) y objetos en color
        sketch_low_threshold: Threshold bajo para Canny edge detection (default: 50)
        sketch_high_threshold: Threshold alto para Canny edge detection (default: 150)

    Returns:
        Dict con métricas de performance

    Note:
        El threshold se aplica en tres niveles:
        1. Segmentación: filtra detecciones de objetos con baja confianza
        2. Pose: filtra personas detectadas con baja confianza
        3. Keypoints: marca como invisibles (0,0) los keypoints con confianza < threshold
        
        Blur/Pixelate se aplican SOLO a personas (clase 0). Si ambos están activos, 
        se aplican en secuencia: primero Blur, luego Pixelado (doble privacidad).
        
        Body parts filter permite control anatómico fino del skeleton:
        - "head": Cabeza (nariz, ojos, orejas)
        - "torso": Tronco (hombros, caderas, columna)
        - "arms": Brazos (hombros, codos, muñecas)
        - "legs": Piernas (caderas, rodillas, tobillos)
        Útil para estudios anatómicos, análisis de movimiento específico, o estética.
        
        Sketch Mode (--sketch):
        Cambia el fondo del estilo Disney clásico (B&W) a un boceto (contornos blancos/negro):
        - Fondo: Negro profundo con contornos blancos (edge detection Canny)
        - Objetos detectados: RECTÁNGULOS COLOR (bounding boxes)
        - Estilo: Celdas de animación clásica emergiendo del boceto
        - Thresholds Canny ajustables para controlar detalle del boceto
        
        Comportamiento condicional de objetos detectados:
        - Modo NORMAL (sin --sketch): Usa MÁSCARAS de segmentación (siluetas exactas)
        - Modo SKETCH (con --sketch): Usa BOUNDING BOXES (rectángulos limpios)
        → En modo normal, siluetas precisas sobre gris
        → En modo sketch, rectángulos estilo celdas sobre boceto
    """
    # Fail Fast: Validar archivos
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo no encontrado: {model_path}")
    
    video_file = Path(video_path)
    if not video_file.exists():
        raise FileNotFoundError(f"Video no encontrado: {video_path}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Validar parámetros de privacidad
    if apply_blur:
        if blur_kernel_size <= 0:
            raise ValueError(f"blur_kernel_size debe ser > 0 (recibido: {blur_kernel_size})")
        if blur_kernel_size % 2 == 0:
            raise ValueError(
                f"blur_kernel_size debe ser impar (recibido: {blur_kernel_size}). "
                f"Usa valores como 51, 101, 151..."
            )
    
    if apply_pixelate:
        if pixelate_pixel_size <= 0:
            raise ValueError(f"pixelate_pixel_size debe ser > 0 (recibido: {pixelate_pixel_size})")
    
    model_name = model_path.stem
    focus_info = f" + Focus Lens {focus_size}x{focus_size}" if focus_size else ""
    print(f"\n🎬 Procesando con: {model_name} (FP16 Seg + Supervision{focus_info})")
    print("-" * 60)
    
    if focus_size:
        focus_pos = f"({focus_x}, {focus_y})" if focus_x is not None and focus_y is not None else "(centrado)"
        print(f"🎯 Focus Lens: {focus_size}x{focus_size} en {focus_pos} | Estrategia: {focus_strategy}")
    
    if class_filter is not None:
        print(f"🎨 Filtro de clases: {class_filter}")
    print(f"📊 Umbral de confianza: {conf_threshold}")
    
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

    # Cargar modelo pose si se especificó
    compiled_pose_model = None
    pose_input_layer = None
    pose_output_layer = None
    if pose_model_path is not None:
        print(f"\n🔧 Cargando modelo FP16 pose en {device}...")
        pose_model = core.read_model(pose_model_path)
        compiled_pose_model = core.compile_model(pose_model, device)
        pose_input_layer = compiled_pose_model.input(0)
        pose_output_layer = compiled_pose_model.output(0)
        print(f"✅ Modelo pose compilado en: {device}")
        print(f"📐 Pose input shape: {pose_input_layer.shape}")
        print(f"📐 Pose output shape: {pose_output_layer.shape}")
    
    # Configurar supervision annotators para estilo Disney/Roger Rabbit
    # Halo para definir mejor los límites sin líneas duras
    halo_annotator = sv.HaloAnnotator(
        color=sv.Color.from_rgb_tuple((240, 248, 255)),  # Blanco azulado (alice blue) - luz pura
        opacity=0.5,  # Glow visible pero suave
        kernel_size=40  # Tamaño del halo (más grande = más difuso)
    )
    
    # Esquinas de bounding box (sutiles y translúcidas)
    box_corner_annotator = sv.BoxCornerAnnotator(
        color=sv.Color.from_rgb_tuple((200, 200, 200)),  # Gris claro suave
        thickness=1,  # Líneas muy finas (más sutiles)
        corner_length=15  # Esquinas de tamaño medio (no muy grandes)
    )
    
    # Barra de porcentaje de confianza (abajo derecha, MUY sutil y translúcida)
    # Nota: solo dibuja barra visual, no texto - debe pasar desapercibida
    percentage_bar_annotator = sv.PercentageBarAnnotator(
        height=16,  # Altura de la barra (delgada)
        width=55,  # Ancho de la barra (compacta)
        color=sv.Color.from_rgb_tuple((90, 90, 90)),  # Gris medio (sutil)
        border_color=sv.Color.from_rgb_tuple((70, 70, 70)),  # Borde gris oscuro
        border_thickness=1,  # Borde mínimo
        position=sv.Position.BOTTOM_RIGHT  # Abajo derecha (label está abajo izquierda)
    )
    
    # Labels elegantes: blanco sobre fondo oscuro uniforme (abajo)
    label_annotator = sv.LabelAnnotator(
        text_position=sv.Position.BOTTOM_LEFT,  # Abajo para no tapar tanto
        text_scale=0.4,  # Más pequeño, más sutil
        text_thickness=1,
        text_padding=8,  # Más padding para mejor legibilidad
        text_color=sv.Color.from_rgb_tuple((255, 255, 255)),  # Texto blanco puro
        color=sv.Color.from_rgb_tuple((40, 40, 40)),  # Fondo gris muy oscuro (uniforme para todas las clases)
        border_radius=3  # Bordes redondeados (más elegante)
    )

    # Pose annotators (solo si hay modelo pose cargado)
    edge_annotator = None
    vertex_annotator = None
    active_keypoints = None
    
    if compiled_pose_model is not None:
        # Obtener keypoints y edges activos según filtro anatómico
        active_keypoints, active_edges = get_active_keypoints_and_edges(body_parts_filter)
        
        # Log de filtrado anatómico
        if body_parts_filter is not None:
            print(f"\n🦴 Filtro anatómico activo: {body_parts_filter}")
            for part_name in body_parts_filter:
                print(f"   - {part_name}: {BODY_PARTS[part_name]['description']}")
            print(f"   Total keypoints activos: {len(active_keypoints)}/17")
            print(f"   Total conexiones activas: {len(active_edges)}")
        
        # Edges: usar annotator anatómico custom para control fino
        edge_annotator = AnatomicalEdgeAnnotator(
            active_edges=active_edges,
            color=sv.Color.from_rgb_tuple((200, 200, 200)),  # Gris claro suave (como esquinas)
            thickness=1  # Líneas muy finas (sutiles como las esquinas)
        )

        # Vertices: círculos en keypoints (gris medio, más visible que edges)
        vertex_annotator = sv.VertexAnnotator(
            color=sv.Color.from_rgb_tuple((160, 160, 160)),  # Gris medio (más oscuro que edges)
            radius=3  # Círculos pequeños y sutiles
        )
    
    # Privacy effects: Blur y/o Pixelate (secuenciales si ambos están activos)
    # NOTA: Se aplican manualmente usando máscaras exactas, no annotators de supervision
    if apply_blur:
        print(f"🔒 Blur habilitado para personas - aplicado sobre MÁSCARA exacta (kernel_size={blur_kernel_size})")
    if apply_pixelate:
        print(f"🔒 Pixelado habilitado para personas - aplicado sobre MÁSCARA exacta (pixel_size={pixelate_pixel_size})")
    if apply_blur and apply_pixelate:
        print(f"   ⚡ Efectos combinados: Blur primero, luego Pixelado (doble privacidad)")
    
    # Sketch mode: Fondo como boceto (edge detection)
    if apply_sketch:
        print(f"✏️  Sketch Mode habilitado: Contornos blancos sobre negro (Canny: low={sketch_low_threshold}, high={sketch_high_threshold})")
        print(f"   Estilo: Animación clásica - objetos en COLOR emergen del boceto")
    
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
            
            # Post-process (verbose solo en primer frame) con umbral personalizado
            boxes, scores, class_ids, masks = postprocess_segmentation(
                output_boxes, output_masks, (input_h, input_w),
                conf_threshold=conf_threshold,
                verbose=(frame_count == 0)
            )
            
            total_detections += len(boxes)
            
            # Convertir a supervision.Detections (en coords del crop)
            detections = convert_to_supervision_detections(
                boxes, scores, class_ids, masks,
                ratio, pad_w, pad_h,
                crop_width, crop_height
            )
            
            # Filtrar por clases si se especificó
            if class_filter is not None and len(detections) > 0:
                mask = np.isin(detections.class_id, class_filter)
                detections = detections[mask]

            # Si usamos focus lens, mapear detecciones al frame completo
            if focus_size:
                detections = map_detections_to_full_frame(
                    detections, crop_x, crop_y,
                    video_info.width, video_info.height
                )

            # Inferencia de pose (solo si hay modelo pose cargado)
            keypoints = sv.KeyPoints.empty()
            if compiled_pose_model is not None:
                # Reusar el mismo crop y pre-processing
                pose_result = compiled_pose_model([input_tensor])
                pose_output = pose_result[pose_output_layer]

                # Post-process pose (verbose solo en primer frame)
                pose_boxes, pose_scores, pose_class_ids, pose_keypoints = postprocess_pose(
                    pose_output, (input_h, input_w),
                    conf_threshold=conf_threshold,
                    iou_threshold=0.45
                )

                # Convertir a supervision.KeyPoints (en coords del crop)
                if len(pose_keypoints) > 0:
                    keypoints = convert_to_supervision_keypoints(
                        pose_keypoints, ratio, pad_w, pad_h,
                        crop_width, crop_height,
                        keypoint_conf_threshold=conf_threshold  # Usar mismo threshold que detecciones
                    )

                    # Si usamos focus lens, mapear keypoints al frame completo
                    if focus_size:
                        keypoints = map_keypoints_to_full_frame(
                            keypoints, crop_x, crop_y
                        )
                    
                    # Aplicar filtro anatómico si está configurado
                    if body_parts_filter is not None and active_keypoints is not None:
                        keypoints = filter_keypoints_by_body_parts(keypoints, active_keypoints)
            
            # 🔒 Aplicar Blur/Pixelado a PERSONAS (clase 0) - SOBRE MÁSCARA EXACTA
            # ========================================================================
            # ANTES del efecto Disney, aplicamos privacidad usando las máscaras de segmentación
            frame_processed = frame.copy()
            
            if (apply_blur or apply_pixelate) and len(detections) > 0 and detections.mask is not None:
                # Filtrar SOLO personas (clase 0) para aplicar blur/pixelado
                person_mask = detections.class_id == 0
                if np.any(person_mask):
                    # Obtener índices de personas
                    person_indices = np.where(person_mask)[0]
                    
                    # Aplicar efecto a cada máscara de persona
                    for idx in person_indices:
                        person_seg_mask = detections.mask[idx]  # Máscara binaria [H, W]
                        
                        # PASO 1: Aplicar BLUR (si está habilitado)
                        if apply_blur:
                            # Blur usando máscara exacta (silueta de la persona)
                            # Crear ROI temporal para blur
                            frame_blurred = cv2.GaussianBlur(
                                frame_processed, 
                                (blur_kernel_size, blur_kernel_size), 
                                0
                            )
                            # Aplicar blur solo donde la máscara es True
                            mask_3ch = np.stack([person_seg_mask] * 3, axis=-1)
                            frame_processed = np.where(mask_3ch, frame_blurred, frame_processed)
                        
                        # PASO 2: Aplicar PIXELADO (si está habilitado)
                        # Se aplica DESPUÉS del blur (si ambos están activos)
                        if apply_pixelate:
                            # Pixelado usando máscara exacta (silueta de la persona)
                            # Obtener bounding box de la máscara para optimizar
                            ys, xs = np.where(person_seg_mask)
                            if len(ys) > 0 and len(xs) > 0:
                                y1, y2 = ys.min(), ys.max() + 1
                                x1, x2 = xs.min(), xs.max() + 1
                                
                                # ROI del frame
                                roi = frame_processed[y1:y2, x1:x2].copy()
                                roi_mask = person_seg_mask[y1:y2, x1:x2]
                                
                                # Pixelado: downscale -> upscale
                                h, w = roi.shape[:2]
                                if h > 0 and w > 0:
                                    # Calcular tamaño reducido
                                    small_h = max(1, h // pixelate_pixel_size)
                                    small_w = max(1, w // pixelate_pixel_size)
                                    
                                    # Downscale
                                    roi_small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
                                    # Upscale (pixelado)
                                    roi_pixelated = cv2.resize(roi_small, (w, h), interpolation=cv2.INTER_NEAREST)
                                    
                                    # Aplicar pixelado solo donde la máscara es True
                                    roi_mask_3ch = np.stack([roi_mask] * 3, axis=-1)
                                    roi_final = np.where(roi_mask_3ch, roi_pixelated, roi)
                                    
                                    # Copiar de vuelta al frame
                                    frame_processed[y1:y2, x1:x2] = roi_final
            
            # 🎨 Efecto Disney/Roger Rabbit PURO: B&W world + Colorful bright objects
            # ========================================================================
            # OPTIMIZADO: Reducir copias innecesarias + alpha blending eficiente
            
            # 1. Convertir frame completo a B&W (o SKETCH si está activo) y OSCURECER
            # IMPORTANTE: Usar frame_processed (con blur/pixelado aplicado)
            if apply_sketch:
                # SKETCH MODE: Contornos blancos sobre fondo negro (boceto animación)
                frame_bw = create_sketch_background(
                    frame_processed,
                    low_threshold=sketch_low_threshold,
                    high_threshold=sketch_high_threshold,
                    blur_ksize=3
                )
            else:
                # MODO CLÁSICO: B&W gris oscurecido
                frame_bw = cv2.cvtColor(frame_processed, cv2.COLOR_BGR2GRAY)
                frame_bw = cv2.cvtColor(frame_bw, cv2.COLOR_GRAY2BGR)  # Back to 3 channels
                # Oscurecer a gris medio (0.6x) para que objetos resalten más
                frame_bw = (frame_bw.astype(np.float32) * 0.6).astype(np.uint8)  # Sin clip (más rápido)
            
            # 2. Aclarar MUY SUTILMENTE la región del focus lens (si está activo)
            annotated_frame = frame_bw  # SIN .copy() - reusar directamente
            if focus_size:
                # Región del focus lens: solo 10% más claro que el base (in-place)
                lens_region = annotated_frame[crop_y:crop_y+focus_size, crop_x:crop_x+focus_size]
                annotated_frame[crop_y:crop_y+focus_size, crop_x:crop_x+focus_size] = \
                    np.clip(lens_region.astype(np.float32) * 1.1, 0, 255).astype(np.uint8)
            
            # 3. Aplicar HALO para definir mejor los límites (antes de pintar color)
            if len(detections) > 0:
                annotated_frame = halo_annotator.annotate(
                    scene=annotated_frame,
                    detections=detections
                )
            
            # 3.5. Aplicar esquinas de bounding box (translúcidas, sutiles)
            # OPTIMIZADO: Alpha blending manual más rápido que cv2.addWeighted
            if len(detections) > 0:
                overlay_corners = annotated_frame.copy()
                box_corner_annotator.annotate(
                    scene=overlay_corners,
                    detections=detections
                )
                # Alpha blend manual: más rápido que cv2.addWeighted
                alpha = 0.3
                annotated_frame = (annotated_frame * (1 - alpha) + overlay_corners * alpha).astype(np.uint8)
            
            # 4. "Pintar" objetos detectados con color original + BRIGHTNESS BOOST
            # IMPORTANTE: Usar frame_processed para mantener blur/pixelado en personas
            # Comportamiento CONDICIONAL según modo:
            #   - Modo NORMAL (B&W gris): Máscaras de segmentación (siluetas exactas)
            #   - Modo SKETCH (contornos): Bounding boxes (rectángulos estilo celdas animación)
            if len(detections) > 0:
                # Pre-calcular frame brillante (reutilizar para todos)
                frame_bright = np.clip(frame_processed.astype(np.float32) * 1.2, 0, 255).astype(np.uint8)
                
                if apply_sketch:
                    # SKETCH MODE: Usar BOUNDING BOXES (rectángulos limpios)
                    # Filosofía: Celdas de animación emergiendo del boceto
                    for bbox in detections.xyxy:
                        x1, y1, x2, y2 = bbox.astype(int)
                        
                        # Clampear a dimensiones del frame
                        x1 = max(0, x1)
                        y1 = max(0, y1)
                        x2 = min(video_info.width, x2)
                        y2 = min(video_info.height, y2)
                        
                        # Pintar rectángulo completo con color brillante
                        annotated_frame[y1:y2, x1:x2] = frame_bright[y1:y2, x1:x2]
                
                else:
                    # MODO NORMAL (B&W): Usar MÁSCARAS DE SEGMENTACIÓN (siluetas exactas)
                    # Filosofía: Toons con forma precisa emergiendo del mundo gris
                    if detections.mask is not None:
                        for mask in detections.mask:
                            # Expandir máscara a 3 canales
                            mask_3ch = np.stack([mask] * 3, axis=-1)
                            
                            # Donde mask=True, usar color brillante; donde mask=False, mantener B&W
                            annotated_frame = np.where(mask_3ch, frame_bright, annotated_frame)
            
            # 5. Barra de porcentaje de confianza (abajo derecha, translúcida)
            # OPTIMIZADO: Alpha blending manual más rápido
            if len(detections) > 0:
                overlay = annotated_frame.copy()
                percentage_bar_annotator.annotate(
                    scene=overlay,
                    detections=detections
                )
                # Alpha blend manual
                alpha = 0.4
                annotated_frame = (annotated_frame * (1 - alpha) + overlay * alpha).astype(np.uint8)
            
            # 6. Labels con ID y confianza (abajo izquierda, TRANSLÚCIDO)
            if len(detections) > 0:
                labels = [
                    f"ID:{class_id} {conf:.2f}"
                    for class_id, conf in zip(detections.class_id, detections.confidence)
                ]
                overlay_labels = annotated_frame.copy()
                label_annotator.annotate(
                    scene=overlay_labels,
                    detections=detections,
                    labels=labels
                )
                # Alpha blend manual
                alpha = 0.4
                annotated_frame = (annotated_frame * (1 - alpha) + overlay_labels * alpha).astype(np.uint8)
            
            # 7. Marcador SUTIL del focus lens (si está activo) - opcional
            if focus_size:
                # Línea muy delgada y semi-transparente
                overlay = annotated_frame.copy()
                cv2.rectangle(
                    overlay,
                    (crop_x, crop_y),
                    (crop_x + focus_size, crop_y + focus_size),
                    color=(150, 150, 150),  # Gris medio
                    thickness=1
                )
                # Alpha blend manual
                alpha = 0.3
                annotated_frame = (annotated_frame * (1 - alpha) + overlay * alpha).astype(np.uint8)

            # 8. Skeleton de pose (edges + vertices) - TRANSLÚCIDO gris sutil
            # OPTIMIZADO: Alpha blending manual
            if compiled_pose_model is not None and len(keypoints) > 0:
                # Edges primero (líneas del skeleton)
                overlay_skeleton = annotated_frame.copy()
                edge_annotator.annotate(
                    scene=overlay_skeleton,
                    key_points=keypoints
                )
                # Alpha blend manual
                alpha = 0.3
                annotated_frame = (annotated_frame * (1 - alpha) + overlay_skeleton * alpha).astype(np.uint8)

                # Vertices encima (círculos en keypoints)
                overlay_vertices = annotated_frame.copy()
                vertex_annotator.annotate(
                    scene=overlay_vertices,
                    key_points=keypoints
                )
                # Alpha blend manual
                annotated_frame = (annotated_frame * (1 - alpha) + overlay_vertices * alpha).astype(np.uint8)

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
    """Pipeline de inferencia FP16 segmentation con supervision - SINGLE MODEL"""
    
    # Parse argumentos
    parser = argparse.ArgumentParser(
        description="Inferencia FP16 Segmentation con Supervision (iGPU Intel Xe) - SINGLE MODEL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos (versión HYBRID con POSE + Efectos de Privacidad):

  # Procesar con segmentation + pose (skeleton de personas)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --focus-size 560

  # Aplicar BLUR a personas para privacidad
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --blur

  # Aplicar PIXELADO a personas para privacidad
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --pixel

  # Blur personalizado (kernel más grande = más blur)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --blur --blur-kernel-size 101

  # Pixelado personalizado (pixel más grande = más pixelado)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --pixel --pixel-size 40

  # COMBINAR blur + pixelado (doble privacidad - blur primero, luego pixel)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --blur --pixel

  # Combinar blur + pixelado con parámetros custom
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --blur --blur-kernel-size 101 --pixel --pixel-size 30

  # Filtrar solo personas (clase 0) + blur - máscaras + skeleton borroso
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --classes 0 --blur

  # Combinar filtros + focus lens + pixelado
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --focus-size 560 --classes 0 --pixel

  # Ajustar umbral de confianza + blur (aplica a personas Y keypoints)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --conf 0.5 --blur

  # Con video y posición custom + blur
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --video videos/3.mp4 --focus-size 560 --focus-x 300 --focus-y 100 --blur

  # Con live preview para debugging + pixelado
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --focus-size 560 --show --pixel

  # SKETCH MODE: Mundo como boceto (contornos blancos sobre negro)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --sketch

  # Sketch con thresholds ajustados (más/menos detalle)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --sketch --sketch-low 30 --sketch-high 100

  # Combinar sketch + blur (boceto + privacidad)
  uv run inference_fp16_segmentation_sv_lens_single_translucent_with_pose_pixel_blur.py --lens medium --sketch --blur

CLASES COCO MÁS COMUNES:
  0: persona          1: bicicleta       2: auto            3: motocicleta
  5: bus              7: camión          15: pájaro         16: gato
  17: perro           18: caballo        19: oveja          20: vaca
  59: bed             60: escritorio     61: televisión     62: laptop 
  56: chair           57: piso           58: puerta         59: ventana

IMPORTANTE - Efectos de Privacidad (--blur / --pixel):
  Los efectos se aplican SOLO a personas detectadas (clase 0):
  🎯 Aplicación: Sobre MÁSCARA EXACTA de segmentación (silueta precisa, no bbox)
  
  --blur: Aplica desenfoque gaussiano
    → Configuración: --blur-kernel-size (debe ser impar, default: 51)
    → Kernel mayor = más blur (ej: 101, 151)
    → Kernel menor = menos blur (ej: 21, 31)
  
  --pixel: Aplica pixelado estilo "censura"
    → Configuración: --pixel-size (default: 20)
    → Pixel mayor = más pixelado, menos detalle (ej: 40, 60)
    → Pixel menor = menos pixelado, más detalle (ej: 10, 15)
  
  ⚡ COMBINACIÓN: Puedes usar ambos efectos juntos
    → Orden: Blur primero → Pixelado después (doble privacidad)
    → Ejemplo: --blur --pixel (aplica ambos en secuencia)
  
  💡 Los efectos se aplican ANTES del estilo Disney, se integran al fondo B&W
  ✨ PRECISIÓN: Solo afecta la forma exacta de la persona (no el rectángulo completo)

IMPORTANTE - Sketch Mode (--sketch):
  Cambia el fondo del mundo de B&W gris a BOCETO (contornos blancos sobre negro):
  
  Estilo visual:
  🖤 Fondo: Negro profundo (como papel negro de animación)
  ✏️  Contornos: Blancos (edge detection Canny del mundo)
  🎨 Objetos detectados: RECTÁNGULOS en COLOR BRILLANTE (como celdas de animación)
  📦 Usa bounding boxes (no máscaras) → rectángulos limpios y definidos
  
  💡 Diferencia con modo normal:
  • SIN --sketch (modo normal): Objetos como SILUETAS exactas (máscaras de segmentación)
  • CON --sketch: Objetos como RECTÁNGULOS limpios (bounding boxes)
  → El sketch mode es ideal para efecto "celdas de animación" sobre boceto
  
  Configuración Canny edge detection:
  → --sketch-low: Threshold bajo (default: 50)
    - Menor (ej: 20, 30): MÁS contornos, más detalle
    - Mayor (ej: 80, 100): MENOS contornos, más limpio
  
  → --sketch-high: Threshold alto (default: 150)
    - Menor (ej: 100, 120): Más contornos secundarios
    - Mayor (ej: 200, 250): Solo contornos principales
  
  💡 Recomendaciones:
  - Para videos tranquilos: low=50, high=150 (default)
  - Para videos con mucho detalle: low=70, high=200 (más limpio)
  - Para efecto artístico intenso: low=30, high=100 (muy detallado)
  
  ✨ Combinable con: --blur, --pixel, --classes, --body-parts
  
  Ejemplo artístico:
  → Personas en boceto + blur: --sketch --classes 0 --blur
  → Boceto detallado + solo brazos: --sketch --body-parts arms --sketch-low 30

IMPORTANTE - Filtro Anatómico (--body-parts):
  Controla qué partes del cuerpo mostrar en el skeleton (anatomía artística):
  
  Partes disponibles:
  - head: Cabeza (nariz, ojos, orejas) - 5 keypoints
  - torso: Tronco (hombros, caderas, columna) - 4 keypoints + conexiones
  - arms: Brazos (hombros, codos, muñecas) - 6 keypoints
  - legs: Piernas (caderas, rodillas, tobillos) - 6 keypoints
  
  Uso individual:
  → --body-parts arms       # Solo brazos
  → --body-parts legs       # Solo piernas
  → --body-parts head       # Solo cabeza
  → --body-parts torso      # Solo estructura central
  
  Uso combinado (múltiples partes):
  → --body-parts torso arms      # Parte superior (como esculturas clásicas)
  → --body-parts legs torso      # Parte inferior + core
  → --body-parts head torso arms # Todo excepto piernas
  
  💡 Útil para:
  - Estudios anatómicos específicos
  - Análisis de movimiento focalizado (ej: solo brazos en deportes)
  - Análisis de marcha (solo piernas)
  - Estética artística (como dibujos anatómicos)
  
  ✨ Omitir --body-parts muestra el skeleton completo (17 keypoints)

IMPORTANTE - Umbral de Confianza (--conf):
  El umbral se aplica en TRES niveles:
  1. Detecciones de segmentación (todas las clases)
  2. Detecciones de personas (pose boxes)
  3. Keypoints individuales (cada punto del skeleton)

  → Threshold bajo (0.25): Más detecciones, más ruido
  → Threshold medio (0.5): Balance óptimo
  → Threshold alto (0.7+): Solo detecciones muy confiables, skeleton limpio

IMPORTANTE - Focus Size:
  - Debe ser múltiplo de 80: 80, 160, 240, 320, 400, 480, 560, 640...
  - Error si no es múltiplo de 80

Estrategias si frame < focus_size:
  - zoom (default): Amplía el frame (scale up) → mejor calidad, puede distorsionar
  - pad: Rellena con negro → mantiene aspect ratio, agrega barras negras
        """
    )
    parser.add_argument(
        "--lens",
        type=str,
        choices=["medium", "wide"],
        required=True,
        help="Lente específico (medium=320px, wide=640px). REQUERIDO."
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
    parser.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=None,
        help="IDs de clases COCO a detectar (ej: 0=persona, 2=auto). Si no se especifica, todas las clases."
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Umbral de confianza (0.0-1.0). Aplica a: detecciones de objetos, personas Y keypoints individuales. Default: 0.25"
    )
    parser.add_argument(
        "--blur",
        action="store_true",
        help="Aplicar blur a personas detectadas (clase 0) para privacidad"
    )
    parser.add_argument(
        "--pixel",
        action="store_true",
        help="Aplicar pixelado a personas detectadas (clase 0) para privacidad"
    )
    parser.add_argument(
        "--blur-kernel-size",
        type=int,
        default=51,
        help="Tamaño del kernel para blur (DEBE ser impar: 51, 101, 151...). Default: 51"
    )
    parser.add_argument(
        "--pixel-size",
        type=int,
        default=20,
        help="Tamaño del pixel para pixelado. Default: 20"
    )
    parser.add_argument(
        "--body-parts",
        type=str,
        nargs="+",
        choices=["head", "torso", "arms", "legs"],
        default=None,
        help="Partes del cuerpo a mostrar en skeleton (ej: arms legs). Si no se especifica, muestra todas. Útil para estudios anatómicos."
    )
    parser.add_argument(
        "--sketch",
        action="store_true",
        help="Modo boceto: fondo como contornos blancos sobre negro (edge detection Canny), objetos en COLOR"
    )
    parser.add_argument(
        "--sketch-low",
        type=int,
        default=50,
        help="Threshold bajo para Canny edge detection en sketch mode (default: 50). Menor = más contornos"
    )
    parser.add_argument(
        "--sketch-high",
        type=int,
        default=150,
        help="Threshold alto para Canny edge detection en sketch mode (default: 150). Mayor = menos contornos"
    )
    
    args = parser.parse_args()
    
    # Validar kernel_size para blur (debe ser impar y > 0)
    if args.blur and args.blur_kernel_size % 2 == 0:
        parser.error(f"--blur-kernel-size debe ser impar (recibido: {args.blur_kernel_size}). Usa valores como 51, 101, 151...")
    
    if args.blur and args.blur_kernel_size <= 0:
        parser.error(f"--blur-kernel-size debe ser mayor que 0 (recibido: {args.blur_kernel_size})")
    
    # Validar pixel_size (debe ser > 0)
    if args.pixel and args.pixel_size <= 0:
        parser.error(f"--pixel-size debe ser mayor que 0 (recibido: {args.pixel_size})")
    
    # Informar si se usan ambos efectos (blur + pixelado en secuencia)
    if args.blur and args.pixel:
        print("💡 Se aplicarán AMBOS efectos en secuencia: 1) Blur → 2) Pixelado")
    
    # Configuración
    VIDEO_PATH = args.video
    OUTPUT_DIR = Path(args.output)
    SEG_DIR = Path("exports/fp16/sauron_segmentation")
    POSE_DIR = Path("exports/fp16/sauron_pose")
    DEVICE = args.device
    SHOW_LIVE = args.show
    FOCUS_SIZE = args.focus_size
    FOCUS_X = args.focus_x
    FOCUS_Y = args.focus_y
    FOCUS_STRATEGY = args.focus_strategy
    CLASS_FILTER = args.classes
    CONF_THRESHOLD = args.conf
    APPLY_BLUR = args.blur
    APPLY_PIXELATE = args.pixel
    BLUR_KERNEL_SIZE = args.blur_kernel_size
    PIXELATE_PIXEL_SIZE = args.pixel_size
    BODY_PARTS_FILTER = args.body_parts
    APPLY_SKETCH = args.sketch
    SKETCH_LOW_THRESHOLD = args.sketch_low
    SKETCH_HIGH_THRESHOLD = args.sketch_high
    
    print("🎯 Bakery - FP16 Segmentation + Pose (iGPU)")
    print("=" * 70)
    print(f"📹 Video: {VIDEO_PATH}")
    print(f"🖥️  Dispositivo target: {DEVICE}")
    print(f"🎯 Lente: {args.lens}")
    if FOCUS_SIZE:
        focus_pos = f"({FOCUS_X}, {FOCUS_Y})" if FOCUS_X is not None and FOCUS_Y is not None else "(centrado)"
        print(f"🎯 Focus Lens: {FOCUS_SIZE}x{FOCUS_SIZE} en {focus_pos} | Estrategia: {FOCUS_STRATEGY}")
    if CLASS_FILTER is not None:
        print(f"🎨 Filtro de clases: {CLASS_FILTER}")
    print(f"📊 Umbral de confianza: {CONF_THRESHOLD} (objetos + personas + keypoints)")
    if APPLY_BLUR:
        print(f"🔒 Blur de privacidad: ENABLED (kernel={BLUR_KERNEL_SIZE})")
    if APPLY_PIXELATE:
        print(f"🔒 Pixelado de privacidad: ENABLED (pixel_size={PIXELATE_PIXEL_SIZE})")
    if APPLY_BLUR and APPLY_PIXELATE:
        print(f"   ⚡ Efectos combinados: Blur → Pixelado (doble privacidad)")
    if BODY_PARTS_FILTER is not None:
        print(f"🦴 Filtro anatómico: {', '.join(BODY_PARTS_FILTER)}")
    if APPLY_SKETCH:
        print(f"✏️  Sketch Mode: ENABLED (Canny: low={SKETCH_LOW_THRESHOLD}, high={SKETCH_HIGH_THRESHOLD})")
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
    
    # Descubrir modelo de segmentación específico
    try:
        seg_models = discover_segmentation_models(SEG_DIR, args.lens)
        if not seg_models:
            raise ValueError(f"No se encontraron modelos segmentation para lente: {args.lens}")

        # Tomar el primer modelo encontrado
        seg_model_path = seg_models[0]
        lens_name = seg_model_path.parent.parent.name
        print(f"\n📦 Modelo segmentation: {lens_name}/{seg_model_path.parent.name}/{seg_model_path.name}")

    except (FileNotFoundError, ValueError) as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Tip: Ejecuta 'uv run export_sauron_segmentation.py' para exportar modelos primero")
        return

    # Descubrir modelo de pose (mismo lente que segmentación)
    pose_model_path = None
    try:
        pose_models = discover_pose_models(POSE_DIR, args.lens)
        if pose_models:
            pose_model_path = pose_models[0]
            print(f"📦 Modelo pose:         {lens_name}/{pose_model_path.parent.name}/{pose_model_path.name}")
        else:
            print(f"⚠️  No se encontraron modelos pose para lente '{args.lens}'")
            print("   Continuar solo con segmentación (sin skeleton)")

    except (FileNotFoundError, ValueError) as e:
        print(f"\n⚠️  Modelos pose no disponibles: {e}")
        print("   Continuando solo con segmentación (sin skeleton)")
    
    # Fail Fast: Validar video
    if not Path(VIDEO_PATH).exists():
        print(f"\n❌ Error: Video no encontrado: {VIDEO_PATH}")
        return
    
    print("\n✅ Archivos validados")
    print("=" * 70)
    
    # Inferencia con modelos (segmentation + pose)
    try:
        metrics = run_inference_fp16_segmentation_sv_lens(
            seg_model_path, VIDEO_PATH, OUTPUT_DIR, DEVICE, SHOW_LIVE,
            FOCUS_SIZE, FOCUS_X, FOCUS_Y, FOCUS_STRATEGY,
            CLASS_FILTER, CONF_THRESHOLD,
            pose_model_path,  # Puede ser None si no hay modelo pose
            APPLY_BLUR, APPLY_PIXELATE,
            BLUR_KERNEL_SIZE, PIXELATE_PIXEL_SIZE,
            BODY_PARTS_FILTER,  # Control anatómico del skeleton
            APPLY_SKETCH, SKETCH_LOW_THRESHOLD, SKETCH_HIGH_THRESHOLD  # Sketch mode
        )
        
        # Mostrar resumen de métricas
        print("\n" + "=" * 70)
        print("📊 MÉTRICAS DE INFERENCIA")
        print("=" * 70)
        print(f"Modelo:              {metrics['model']}")
        print(f"Device:              {metrics['device']}")
        print(f"Frames procesados:   {metrics['total_frames']:,}")
        print(f"Tiempo total:        {metrics['elapsed_time']:.2f}s")
        print(f"FPS:                 {metrics['fps']:.2f}")
        print(f"Detecciones/frame:   {metrics['avg_detections']:.1f}")
        print(f"Video output:        {metrics['output_path']}")
        
    except Exception as e:
        print(f"❌ Error durante inferencia: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "=" * 70)
    print("🎉 Inferencia FP16 Segmentation completada!")
    print(f"\n💡 Para comparar modelos:")
    print(f"   1. Ejecuta este script con --lens medium")
    print(f"   2. Ejecuta nuevamente con --lens wide")
    print(f"   3. Compara FPS y detecciones de ambas ejecuciones")


if __name__ == "__main__":
    main()

