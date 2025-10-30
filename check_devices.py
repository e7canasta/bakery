"""
Bakery - OpenVINO Device Check
===============================
Verifica qué dispositivos están disponibles para inferencia.

Filosofía: "Fail Fast" - Validar antes de ejecutar.
"""

import openvino as ov


def main():
    print("🔍 Verificando dispositivos OpenVINO disponibles...\n")

    core = ov.Core()

    # Listar todos los devices disponibles
    available_devices = core.available_devices

    print("=" * 60)
    print("📋 DISPOSITIVOS DISPONIBLES")
    print("=" * 60)

    if not available_devices:
        print("❌ No se encontraron dispositivos disponibles")
        return

    for device in available_devices:
        print(f"\n🔧 {device}")
        print("-" * 60)

        # Propiedades del device
        try:
            device_name = core.get_property(device, "FULL_DEVICE_NAME")
            print(f"   Nombre: {device_name}")
        except:
            print(f"   Nombre: N/A")

        try:
            # Otras propiedades útiles
            if device == "CPU":
                print(f"   Optimizaciones: {core.get_property(device, 'OPTIMIZATION_CAPABILITIES')}")
            elif device.startswith("GPU"):
                try:
                    print(f"   Tipo: {core.get_property(device, 'DEVICE_TYPE')}")
                    print(f"   Arquitectura: {core.get_property(device, 'DEVICE_ARCHITECTURE')}")
                except:
                    pass
        except:
            pass

    print("\n" + "=" * 60)
    print("💡 RECOMENDACIONES")
    print("=" * 60)

    has_gpu = any('GPU' in d for d in available_devices)
    has_cpu = 'CPU' in available_devices

    if has_gpu and has_cpu:
        print("✅ Tienes GPU y CPU disponibles")
        print("   → GPU (iGPU): Mejor para throughput, menor latencia")
        print("   → CPU: Más flexible, mejor para batch pequeños")
        print("\n🎯 Para usar GPU, ejecutá:")
        print("   uv run inference_int8.py --device GPU")
        print("   uv run benchmark_cpu.py --device GPU")
    elif has_cpu:
        print("✅ Solo CPU disponible")
        print("   → Si tenés iGPU Intel, puede que necesites instalar drivers")
        print("   → En Linux: intel-opencl-icd, intel-media-va-driver")
    else:
        print("⚠️  Configuración inusual detectada")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
