#!/usr/bin/env python3
"""
Monitor de memory bandwidth y utilización de GPU Intel (iGPU).

Usa intel_gpu_top para monitorear:
- GPU utilization (%)
- Memory bandwidth usage
- Engine utilization (Render, Video, Compute)

Requiere:
- intel-gpu-tools (Arch: sudo pacman -S intel-gpu-tools)
- Permisos root o CAP_PERFMON capability

Uso:
    # Monitor durante inferencia manual
    sudo uv run monitor_gpu_bandwidth.py

    # Monitor durante inferencia automatizada
    sudo uv run monitor_gpu_bandwidth.py --benchmark --model yolov11n --resolution 640
"""

import argparse
import subprocess
import sys
import time
import re
from pathlib import Path
import signal
import threading


class GPUMonitor:
    """
    Monitor de GPU Intel usando intel_gpu_top.

    Parsea output de intel_gpu_top en tiempo real para extraer:
    - Render/3D engine utilization (%)
    - Video engine utilization (%)
    - Memory bandwidth (MB/s)
    """

    def __init__(self):
        self.running = False
        self.process = None
        self.thread = None

        # Métricas recolectadas
        self.render_samples = []
        self.video_samples = []
        self.bandwidth_samples = []

    def check_intel_gpu_top(self):
        """
        Verifica que intel_gpu_top esté disponible.
        """
        try:
            subprocess.run(
                ["intel_gpu_top", "--help"],
                capture_output=True,
                check=True
            )
            return True
        except FileNotFoundError:
            print("❌ intel_gpu_top no encontrado")
            print("\n   Instalá intel-gpu-tools:")
            print("   - Arch/Manjaro: sudo pacman -S intel-gpu-tools")
            print("   - Ubuntu/Debian: sudo apt install intel-gpu-tools")
            return False
        except subprocess.CalledProcessError:
            return True  # Command exists but returned error (esperado sin args)

    def start(self):
        """
        Inicia monitoreo de GPU en background.
        """
        if not self.check_intel_gpu_top():
            return False

        self.running = True
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()
        return True

    def stop(self):
        """
        Detiene monitoreo.
        """
        self.running = False

        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()

        if self.thread:
            self.thread.join()

    def _monitor_loop(self):
        """
        Loop de monitoreo (corre en thread separado).

        Ejecuta intel_gpu_top en modo JSON y parsea output.
        """
        try:
            # intel_gpu_top -J: JSON output, actualiza cada 1s
            self.process = subprocess.Popen(
                ["intel_gpu_top", "-J"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1
            )

            # Leer línea por línea (JSON stream)
            while self.running:
                line = self.process.stdout.readline()
                if not line:
                    break

                self._parse_json_line(line)

        except Exception as e:
            print(f"⚠️  Error en monitor de GPU: {e}")

    def _parse_json_line(self, line: str):
        """
        Parsea línea JSON de intel_gpu_top.

        Formato esperado (simplificado):
        {
            "engines": {
                "Render/3D": {"busy": 45.2},
                "Video": {"busy": 12.1}
            },
            "frequency": {"actual": 1100},
            "power": {"GPU": 8.5}
        }
        """
        import json

        try:
            data = json.loads(line)

            # Extract engine utilization
            engines = data.get("engines", {})

            render_busy = None
            for key in ["Render/3D", "Render/3D/0"]:
                if key in engines:
                    render_busy = engines[key].get("busy", 0)
                    break

            video_busy = None
            for key in ["Video", "Video/0"]:
                if key in engines:
                    video_busy = engines[key].get("busy", 0)
                    break

            if render_busy is not None:
                self.render_samples.append(render_busy)
            if video_busy is not None:
                self.video_samples.append(video_busy)

            # Memory bandwidth (si disponible)
            # Nota: intel_gpu_top puede no exponer bandwidth directamente
            # Alternativamente, usar memory controller utilization

        except json.JSONDecodeError:
            pass  # Ignorar líneas inválidas
        except Exception:
            pass

    def get_metrics(self):
        """
        Retorna métricas agregadas.
        """
        avg_render = sum(self.render_samples) / len(self.render_samples) if self.render_samples else 0
        avg_video = sum(self.video_samples) / len(self.video_samples) if self.video_samples else 0
        avg_bandwidth = sum(self.bandwidth_samples) / len(self.bandwidth_samples) if self.bandwidth_samples else 0

        return {
            "avg_render_utilization": avg_render,
            "avg_video_utilization": avg_video,
            "avg_memory_bandwidth_mbs": avg_bandwidth,
            "sample_count": len(self.render_samples),
        }


def monitor_live():
    """
    Modo live: muestra utilización de GPU en tiempo real.
    """
    print("=" * 70)
    print("📊 MONITOR DE GPU INTEL (Live Mode)")
    print("=" * 70)
    print("\nPresioná Ctrl+C para detener\n")

    monitor = GPUMonitor()

    if not monitor.start():
        sys.exit(1)

    try:
        while True:
            time.sleep(1)
            metrics = monitor.get_metrics()

            if metrics["sample_count"] > 0:
                print(
                    f"\r🎮 Render: {metrics['avg_render_utilization']:>5.1f}%  "
                    f"🎬 Video: {metrics['avg_video_utilization']:>5.1f}%  "
                    f"Samples: {metrics['sample_count']}",
                    end="",
                    flush=True
                )

    except KeyboardInterrupt:
        print("\n\n⏹️  Deteniendo monitor...")
        monitor.stop()

        # Mostrar resumen
        metrics = monitor.get_metrics()
        print("\n" + "=" * 70)
        print("📊 RESUMEN")
        print("=" * 70)
        print(f"Render utilization: {metrics['avg_render_utilization']:.1f}%")
        print(f"Video utilization: {metrics['avg_video_utilization']:.1f}%")
        print(f"Samples recolectados: {metrics['sample_count']}")


def benchmark_with_monitoring(model_name: str, resolution: int):
    """
    Ejecuta benchmark de inferencia mientras monitorea GPU.

    Args:
        model_name: Nombre del modelo (ej: yolov11n)
        resolution: Resolución (320 o 640)
    """
    print("=" * 70)
    print("🚀 BENCHMARK CON MONITOREO DE GPU")
    print("=" * 70)
    print(f"\n📦 Modelo: {model_name}")
    print(f"📐 Resolución: {resolution}")

    # Verificar que modelo existe
    exports_dir = Path("exports")
    int8_dir = exports_dir / "int8" / model_name

    if not int8_dir.exists():
        print(f"❌ Modelo no encontrado: {int8_dir}")
        sys.exit(1)

    # Buscar modelo con resolución específica
    model_path = None
    for variant_dir in int8_dir.iterdir():
        if not variant_dir.is_dir():
            continue

        if f"_{resolution}_" in variant_dir.name:
            xml_files = list(variant_dir.glob("*.xml"))
            if xml_files:
                model_path = xml_files[0]
                break

    if not model_path:
        print(f"❌ Modelo con resolución {resolution} no encontrado")
        sys.exit(1)

    # Iniciar monitor de GPU
    monitor = GPUMonitor()
    if not monitor.start():
        print("⚠️  No se pudo iniciar monitor de GPU")
        print("    Continuando sin monitoreo...")
        monitor = None

    # Ejecutar inferencia
    print("\n🎬 Iniciando inferencia en GPU...")

    import subprocess

    cmd = [
        "uv", "run",
        "inference_int8.py",
        "--model", model_name,
        "--resolution", str(resolution),
        "--device", "GPU"
    ]

    try:
        result = subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error en inferencia: {e}")
        if monitor:
            monitor.stop()
        sys.exit(1)

    # Detener monitor
    if monitor:
        monitor.stop()
        metrics = monitor.get_metrics()

        print("\n" + "=" * 70)
        print("📊 MÉTRICAS DE GPU")
        print("=" * 70)
        print(f"\nRender utilization: {metrics['avg_render_utilization']:.1f}%")
        print(f"Video utilization: {metrics['avg_video_utilization']:.1f}%")
        print(f"Samples recolectados: {metrics['sample_count']}")

        # Interpretación
        render_util = metrics['avg_render_utilization']

        print("\n" + "=" * 70)
        print("🎯 INTERPRETACIÓN")
        print("=" * 70)

        if render_util > 70:
            print("\n✅ GPU BIEN SATURADA")
            print("   - Alta utilización de Render engine")
            print("   - GPU es el cuello de botella (bueno)")
            print("   - Throughput está limitado por GPU, no por CPU/IO")
        elif render_util > 40:
            print("\n⚠️  GPU PARCIALMENTE SATURADA")
            print("   - Utilización moderada")
            print("   - Posibles cuellos de botella en CPU o IO")
            print("   - Considerar batch size mayor o resolución mayor")
        else:
            print("\n❌ GPU POCO UTILIZADA")
            print("   - Baja utilización de GPU")
            print("   - CPU o IO son cuello de botella")
            print("   - GPU no está siendo aprovechada")
            print("\n   💡 Sugerencias:")
            print("      - Verificar que modelo compile en GPU (no fallback a CPU)")
            print("      - Aumentar resolución (640 saturará más GPU)")
            print("      - Revisar pre-processing (puede ser cuello de botella)")


def main():
    parser = argparse.ArgumentParser(
        description="Monitor de GPU Intel durante inferencia"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Ejecutar benchmark automatizado con monitoreo"
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Modelo para benchmark (requiere --benchmark)"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        choices=[320, 640],
        help="Resolución para benchmark (requiere --benchmark)"
    )

    args = parser.parse_args()

    # Verificar que se ejecuta como root (requerido por intel_gpu_top)
    import os
    if os.geteuid() != 0:
        print("⚠️  Este script requiere permisos root")
        print("   Ejecutá con: sudo uv run monitor_gpu_bandwidth.py")
        sys.exit(1)

    if args.benchmark:
        if not args.model or not args.resolution:
            print("❌ --benchmark requiere --model y --resolution")
            sys.exit(1)

        benchmark_with_monitoring(args.model, args.resolution)
    else:
        monitor_live()


if __name__ == "__main__":
    main()
