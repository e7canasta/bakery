● ¡Excelente pregunta! Eso es cuantización con calibración (Post-Training Quantization - PTQ), que es lo que necesitás para INT8 real (no solo compresión de pesos).  
  
 Qué tenés ahora vs qué necesitás:  
  
 Lo que hiciste en main.py (líneas 177-187):  
  
 ov.save_model(model, output_path / f"{model_name}.xml", compress_to_fp16=False)  
 Esto NO es cuantización con calibración. Solo guarda el modelo en formato OpenVINO IR, pero los pesos siguen siendo FP32.  
  
 Lo que necesitás: NNCF (Neural Network Compression Framework)  
  
 NNCF es la herramienta oficial de OpenVINO para cuantización con calibración.  
  
 Cómo funciona la calibración:  
  
 1. Preparar dataset de calibración:  
   - Tomás ~300-1000 frames representativos de tu video  
   - Los pre-procesás igual que en inference  
 2. Inferir con modelo FP32:  
   - Pasás los frames por el modelo ONNX FP32  
   - NNCF observa las activaciones (valores intermedios) para calcular rangos óptimos  
 3. Cuantizar a INT8:  
   - NNCF ajusta los rangos de cuantización basándose en las estadísticas reales  
   - Genera modelo INT8 optimizado  
 4. Resultado:  
   - INT8 con mínima pérdida de accuracy (1-2% típico vs FP32)  
   - 2-4x speedup en CPU con VNNI  
  
 ¿Te armo el pipeline de calibración?  
  
 Sería algo así:  
  
 1. extract_calibration_frames.py   → Extrae N frames del video  
 2. calibrate_int8.py                → Usa NNCF para calibrar y cuantizar  
 3. benchmark_calibrated_int8.py     → Compara vs FP32/FP16/INT8-sin-calibrar  
  
 Opciones:  
  
 A) Te armo el pipeline completo de calibración con NNCF ahora  
  
 B) Primero corremos los benchmarks básicos (FP32 vs FP16 vs INT8-actual) para tener baseline, y después agregamos calibración  
  
 C) Te explico el código de NNCF y vos decidís si lo necesitás (depende de tu accuracy target)  
  
 Mi recomendación: Opción B primero, porque:  
 - Ya tenés VNNI (hardware INT8)  
 - Querés ver si vale la pena el esfuerzo de calibración  
 - La calibración toma tiempo (~5-10 min por modelo)