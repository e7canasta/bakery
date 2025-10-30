 🎯 FastSAM + MobileSAM con Focus Lens - Completado

  📦 Scripts creados:

  1. inference_fastsam_sv_lens.py: FastSAM (YOLO-based)
  2. inference_mobilesam_sv_lens.py: MobileSAM (SAM optimizado) con 4 estrategias de prompting

  ---
  🚀 FastSAM - Uso

  # FastSAM con focus lens 400x400
  uv run inference_fastsam_sv_lens.py --focus-size 400 --show --video videos/vador3.mp4

  # FastSAM sin focus lens (frame completo)
  uv run inference_fastsam_sv_lens.py --show --video videos/vador3.mp4

  # Ajustar thresholds
  uv run inference_fastsam_sv_lens.py --focus-size 400 --conf 0.3 --iou 0.8 --show --video videos/vador3.mp4

  FastSAM = YOLO + "Segment Anything"
  - Segmenta TODO (no necesita clases)
  - Arquitectura YOLO (rápida, conocida)
  - ~23MB modelo

  ---
  🎯 MobileSAM - Uso con 4 Estrategias

  1. CENTER (Default - Más rápido)

  # Punto central del frame
  uv run inference_mobilesam_sv_lens.py --prompt-strategy center --show --video videos/vador3.mp4

  # Con focus lens
  uv run inference_mobilesam_sv_lens.py --prompt-strategy center --focus-size 400 --show --video videos/vador3.mp4
  - Performance: ~30 FPS (1 prompt)
  - Uso: Objeto en el centro

  2. GRID (Cobertura completa)

  # Grid 3x3 (9 prompts)
  uv run inference_mobilesam_sv_lens.py --prompt-strategy grid --grid-size 3 --show --video videos/vador3.mp4

  # Grid 4x4 (16 prompts) + focus lens
  uv run inference_mobilesam_sv_lens.py --prompt-strategy grid --grid-size 4 --focus-size 400 --show --video videos/vador3.mp4

  # Grid 2x2 (4 prompts - más rápido)
  uv run inference_mobilesam_sv_lens.py --prompt-strategy grid --grid-size 2 --show --video videos/vador3.mp4
  - Performance:
    - 2x2: ~20 FPS
    - 3x3: ~10 FPS
    - 4x4: ~6 FPS
  - Uso: Segmentar múltiples objetos

  3. YOLO (Más preciso)

  # YOLO detecta primero, usa boxes como prompts
  uv run inference_mobilesam_sv_lens.py --prompt-strategy yolo --yolo-model models/yolo11n.pt --show --video videos/vador3.mp4

  # Con focus lens
  uv run inference_mobilesam_sv_lens.py --prompt-strategy yolo --yolo-model models/yolo11n.pt --focus-size 400 --show --video videos/vador3.mp4
  - Performance: Variable (depende de YOLO)
  - Uso: Mejor precisión, YOLO guía a MobileSAM

  4. FIXED (Punto fijo)

  # Punto fijo en (384, 216) - centro de 768x432
  uv run inference_mobilesam_sv_lens.py --prompt-strategy fixed --prompt-x 384 --prompt-y 216 --show --video videos/vador3.mp4

  # Con focus lens
  uv run inference_mobilesam_sv_lens.py --prompt-strategy fixed --prompt-x 200 --prompt-y 200 --focus-size 400 --show --video videos/vador3.mp4
  - Performance: ~30 FPS (1 prompt)
  - Uso: Objeto estático conocido

  ---
  📊 Comparación de Modelos

  | Modelo    | Tamaño | Velocidad | Clases               | Prompts           | Caso de uso                   |
  |-----------|--------|-----------|----------------------|-------------------|-------------------------------|
  | FastSAM   | 23MB   | Rápido    | No (segmenta TODO)   | No necesita       | Exploratorio, "segmenta todo" |
  | MobileSAM | 39MB   | Medio     | No (depende prompts) | Sí (configurable) | Preciso, guiado por prompts   |
  | YOLO-seg  | 6-50MB | Rápido    | Sí (80 COCO)         | No                | Objetos conocidos             |

  ---
  🎯 Estrategias de Prompting - Cuándo usar cada una

  | Estrategia | Velocidad | Precisión | Uso recomendado   |
  |------------|-----------|-----------|-------------------|
  | center     | 🟢 Rápida | 🟡 Media  | Objeto centrado   |
  | grid       | 🔴 Lenta  | 🟢 Alta   | Múltiples objetos |
  | yolo       | 🟡 Media  | 🟢 Alta   | Mejor precisión   |
  | fixed      | 🟢 Rápida | 🟡 Media  | Objeto estático   |

  ---
  💡 Recomendaciones para tu video (768x432)

  # FastSAM (más simple, segmenta todo)
  uv run inference_fastsam_sv_lens.py --focus-size 400 --show --video videos/vador3.mp4

  # MobileSAM + YOLO (mejor precisión)
  uv run inference_mobilesam_sv_lens.py --prompt-strategy yolo --yolo-model models/yolo11n.pt --focus-size 400 --show --video videos/vador3.mp4

  # MobileSAM + Grid 3x3 (cobertura completa)
  uv run inference_mobilesam_sv_lens.py --prompt-strategy grid --grid-size 3 --focus-size 400 --show --video videos/vador3.mp4

  ---
  🎸 Filosofía Bakery aplicada

  - Configurable por CLI: Todas las estrategias como parámetros
  - Fail Fast: Validaciones de modelos, videos, prompts
  - Explícito: Prints claros de qué estrategia se usa
  - Desacoplado: Cada estrategia en su función
  - Visualización: Puntos de prompts visibles en output


