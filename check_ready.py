#!/usr/bin/env python3
"""
Verifica que el sistema esté listo para ejecutar experimentos.

Checkea:
- Modelos exportados (INT8, FP16)
- Video de test disponible
- OpenVINO instalado
- GPU disponible (opcional)
- intel-gpu-tools instalado (opcional)

Uso:
    uv run check_ready.py
"""

from pathlib import Path
import subprocess
import sys


def check_models():
    """
    Verifica que modelos estén exportados.
    """
    print("📦 Checkeando modelos exportados...")

    exports_dir = Path("exports")

    if not exports_dir.exists():
        print("   ❌ Directorio exports/ no encontrado")
        print("      → Ejecutá: uv run main.py")
        return False

    # Check INT8
    int8_dir = exports_dir / "int8"
    if not int8_dir.exists():
        print("   ❌ Directorio exports/int8/ no encontrado")
        return False

    int8_models = list(int8_dir.glob("*/*.xml"))
    if not int8_models:
        print("   ❌ No se encontraron modelos INT8")
        print("      → Ejecutá: uv run main.py")
        return False

    print(f"   ✅ Modelos INT8: {len(int8_models)} encontrados")

    # Check FP16
    fp16_dir = exports_dir / "fp16"
    if not fp16_dir.exists():
        print("   ⚠️  Directorio exports/fp16/ no encontrado")
        print("      → Algunos experimentos pueden fallar")
        fp16_models = []
    else:
        fp16_models = list(fp16_dir.glob("*/*.xml"))
        if not fp16_models:
            print("   ⚠️  No se encontraron modelos FP16")
        else:
            print(f"   ✅ Modelos FP16: {len(fp16_models)} encontrados")

    return True


def check_video():
    """
    Verifica que video de test exista.
    """
    print("\n🎬 Checkeando video de test...")

    video_path = Path("videos/vehicles-1280x720.mp4")

    if not video_path.exists():
        print(f"   ❌ Video no encontrado: {video_path}")
        print("      → Copiá un video a videos/")
        return False

    # Check si es legible
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"   ❌ Video no es legible: {video_path}")
            return False

        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        print(f"   ✅ Video OK: {frames} frames @ {fps:.2f} FPS")
        return True

    except ImportError:
        print("   ⚠️  opencv no instalado, no se puede verificar video")
        print("   ✅ Asumiendo que existe")
        return True


def check_openvino():
    """
    Verifica que OpenVINO esté instalado.
    """
    print("\n🚀 Checkeando OpenVINO...")

    try:
        import openvino as ov
        print(f"   ✅ OpenVINO instalado: {ov.__version__}")

        # Check devices disponibles
        core = ov.Core()
        devices = core.available_devices()

        print(f"   📋 Devices disponibles: {', '.join(devices)}")

        # Check CPU
        if "CPU" in devices:
            cpu_name = core.get_property("CPU", "FULL_DEVICE_NAME")
            print(f"      - CPU: {cpu_name}")

        # Check GPU
        if "GPU" in devices or "GPU.0" in devices:
            gpu_device = "GPU" if "GPU" in devices else "GPU.0"
            gpu_name = core.get_property(gpu_device, "FULL_DEVICE_NAME")
            print(f"      - GPU: {gpu_name} ✅")
        else:
            print("      - GPU: No disponible ⚠️")

        return True

    except ImportError:
        print("   ❌ OpenVINO no instalado")
        print("      → Instalá con: pip install openvino")
        return False


def check_gpu_tools():
    """
    Verifica que intel-gpu-tools esté disponible (opcional).
    """
    print("\n🔧 Checkeando intel-gpu-tools (opcional)...")

    try:
        result = subprocess.run(
            ["intel_gpu_top", "--help"],
            capture_output=True,
            timeout=2
        )

        if result.returncode == 0 or "Usage" in result.stderr.decode():
            print("   ✅ intel-gpu-tools instalado")
            print("      → Experimento 5 (GPU monitoring) disponible")
            return True

    except FileNotFoundError:
        print("   ⚠️  intel-gpu-tools no instalado")
        print("      → Experimento 5 (GPU monitoring) no disponible")
        print("      → Instalar: sudo pacman -S intel-gpu-tools (opcional)")
        return False
    except Exception:
        return False


def check_vnni_preview():
    """
    Preview rápido de VNNI (sin ejecutar script completo).
    """
    print("\n🖥️  Preview de VNNI (CPU)...")

    try:
        # Check lscpu
        result = subprocess.run(
            ["lscpu"],
            capture_output=True,
            text=True,
            timeout=2
        )

        output = result.stdout.lower()

        if "avx512_vnni" in output or "avx_vnni" in output:
            print("   ✅ VNNI detectado en lscpu")
            print("      → INT8 en CPU será rápido")
        else:
            print("   ⚠️  VNNI no detectado en lscpu")
            print("      → Ejecutar verify_vnni.py para análisis completo")

    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("   ⚠️  lscpu no disponible")


def print_summary(checks):
    """
    Imprime resumen final.
    """
    print("\n" + "=" * 70)
    print("📊 RESUMEN")
    print("=" * 70)

    all_pass = all(checks.values())

    if all_pass:
        print("\n✅ Sistema LISTO para ejecutar experimentos")
        print("\n🚀 Próximo paso:")
        print("   uv run run_experiments.py")
    else:
        print("\n⚠️  Sistema PARCIALMENTE listo")

        if not checks["models"]:
            print("\n❌ Crítico: Modelos no exportados")
            print("   → Ejecutá: uv run main.py")

        if not checks["video"]:
            print("\n❌ Crítico: Video no disponible")
            print("   → Copiá video a videos/")

        if not checks["openvino"]:
            print("\n❌ Crítico: OpenVINO no instalado")
            print("   → pip install openvino")

        if checks["models"] and checks["video"] and checks["openvino"]:
            print("\n✅ Dependencias críticas OK")
            print("   → Podés ejecutar experimentos básicos")
            print("   → Algunos experimentos opcionales pueden fallar")

    print("\n📚 Para más info:")
    print("   - Guía completa: EXPERIMENTS.md")
    print("   - Scripts individuales: verify_vnni.py, verify_int8_execution.py, etc.")


def main():
    print("=" * 70)
    print("🔍 VERIFICADOR DE PREREQUISITOS")
    print("=" * 70)

    checks = {
        "models": check_models(),
        "video": check_video(),
        "openvino": check_openvino(),
        "gpu_tools": check_gpu_tools(),
    }

    check_vnni_preview()

    print_summary(checks)

    # Exit code: 0 si todo OK, 1 si falta algo crítico
    critical_checks = ["models", "video", "openvino"]
    if all(checks[k] for k in critical_checks):
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
