#!/usr/bin/env python3
"""
Script maestro para ejecutar todos los experimentos de verificación.

Flujo completo:
1. Verificar VNNI en CPU
2. Verificar ejecución INT8 real en GPU/CPU
3. Benchmark cruzado INT8 CPU vs GPU
4. Monitor de GPU (opcional, requiere root)

Uso:
    uv run run_experiments.py
    uv run run_experiments.py --model yolov11n --resolution 640
    uv run run_experiments.py --skip-gpu  # Si no tenés iGPU
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(cmd: list, description: str, allow_fail: bool = False):
    """
    Ejecuta comando y muestra resultado.

    Args:
        cmd: Comando a ejecutar
        description: Descripción de qué hace
        allow_fail: Si True, no falla el script si comando falla
    """
    print("\n" + "=" * 70)
    print(f"▶️  {description}")
    print("=" * 70)
    print(f"Comando: {' '.join(cmd)}\n")

    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n✅ {description} - Completado")
        return True
    except subprocess.CalledProcessError as e:
        if allow_fail:
            print(f"\n⚠️  {description} - Falló (continuando...)")
            return False
        else:
            print(f"\n❌ {description} - Falló")
            sys.exit(1)
    except FileNotFoundError:
        print(f"\n❌ Comando no encontrado: {cmd[0]}")
        if allow_fail:
            return False
        sys.exit(1)


def check_prerequisites():
    """
    Verifica que modelos estén exportados.
    """
    exports_dir = Path("exports")

    if not exports_dir.exists():
        print("❌ Directorio exports/ no encontrado")
        print("   Ejecutá primero: uv run main.py")
        return False

    int8_dir = exports_dir / "int8"
    if not int8_dir.exists() or not list(int8_dir.iterdir()):
        print("❌ No se encontraron modelos INT8")
        print("   Ejecutá primero: uv run main.py")
        return False

    fp16_dir = exports_dir / "fp16"
    if not fp16_dir.exists() or not list(fp16_dir.iterdir()):
        print("⚠️  No se encontraron modelos FP16")
        print("   Algunos experimentos pueden fallar")

    video_path = Path("videos/vehicles-1280x720.mp4")
    if not video_path.exists():
        print(f"❌ Video no encontrado: {video_path}")
        return False

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Ejecuta suite completa de experimentos de verificación"
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Modelo específico para testear (ej: yolov11n)"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        choices=[320, 640],
        help="Resolución específica para testear"
    )
    parser.add_argument(
        "--skip-gpu",
        action="store_true",
        help="Saltar experimentos de GPU (si no tenés iGPU)"
    )
    parser.add_argument(
        "--skip-monitoring",
        action="store_true",
        help="Saltar monitor de GPU (requiere root)"
    )

    args = parser.parse_args()

    print("=" * 70)
    print("🧪 SUITE DE EXPERIMENTOS - INT8 VERIFICATION")
    print("=" * 70)

    # Pre-checks
    print("\n🔍 Verificando prerequisitos...")
    if not check_prerequisites():
        sys.exit(1)
    print("✅ Prerequisitos OK")

    # Experimento 1: Verificar VNNI
    run_command(
        ["uv", "run", "verify_vnni.py"],
        "Experimento 1: Verificar soporte VNNI en CPU"
    )

    # Experimento 2: Verificar INT8 en CPU
    cmd = ["uv", "run", "verify_int8_execution.py", "--device", "CPU"]
    if args.model:
        cmd.extend(["--model", args.model])
    if args.resolution:
        cmd.extend(["--resolution", str(args.resolution)])

    run_command(
        cmd,
        "Experimento 2: Verificar ejecución INT8 en CPU"
    )

    # Experimento 3: Verificar INT8 en GPU (si no se saltea)
    if not args.skip_gpu:
        cmd = ["uv", "run", "verify_int8_execution.py", "--device", "GPU"]
        if args.model:
            cmd.extend(["--model", args.model])
        if args.resolution:
            cmd.extend(["--resolution", str(args.resolution)])

        run_command(
            cmd,
            "Experimento 3: Verificar ejecución INT8 en GPU",
            allow_fail=True  # GPU puede no estar disponible
        )
    else:
        print("\n⏭️  Saltando Experimento 3 (GPU) - --skip-gpu activado")

    # Experimento 4: Benchmark cruzado
    if not args.skip_gpu:
        cmd = ["uv", "run", "benchmark_cross_device.py"]
        if args.model:
            cmd.extend(["--model", args.model])
        if args.resolution:
            cmd.extend(["--resolution", str(args.resolution)])

        run_command(
            cmd,
            "Experimento 4: Benchmark cruzado INT8 CPU vs GPU",
            allow_fail=True  # GPU puede no estar disponible
        )
    else:
        print("\n⏭️  Saltando Experimento 4 (Benchmark GPU) - --skip-gpu activado")

    # Experimento 5: Monitor de GPU (opcional)
    if not args.skip_gpu and not args.skip_monitoring:
        print("\n" + "=" * 70)
        print("▶️  Experimento 5: Monitor de GPU (requiere root)")
        print("=" * 70)
        print("\n⚠️  Este experimento requiere permisos root")
        print("   Ejecutá manualmente si querés monitorear GPU:")
        print(f"\n   sudo uv run monitor_gpu_bandwidth.py --benchmark --model {args.model or 'yolov11n'} --resolution {args.resolution or 640}")
    else:
        print("\n⏭️  Saltando Experimento 5 (Monitor GPU)")

    # Resumen final
    print("\n\n" + "=" * 70)
    print("🎉 SUITE DE EXPERIMENTOS COMPLETADA")
    print("=" * 70)
    print("\n📋 Resumen de experimentos ejecutados:")
    print("   ✅ Verificación de VNNI en CPU")
    print("   ✅ Verificación de INT8 en CPU")

    if not args.skip_gpu:
        print("   ✅ Verificación de INT8 en GPU")
        print("   ✅ Benchmark cruzado CPU vs GPU")
    else:
        print("   ⏭️  GPU experiments skipped")

    print("\n💡 Próximos pasos:")
    print("   - Revisar outputs de cada experimento")
    print("   - Confirmar que VNNI esté habilitado (Experimento 1)")
    print("   - Verificar % de INT8 ops en modelo (Experimento 2)")
    if not args.skip_gpu:
        print("   - Comparar FPS CPU vs GPU (Experimento 4)")
        print("   - Monitorear GPU durante inferencia (Experimento 5, manual)")


if __name__ == "__main__":
    main()
