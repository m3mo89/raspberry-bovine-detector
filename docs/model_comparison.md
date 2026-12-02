# Comparación de modelos (consulta 2026-12-02)

| Modelo | Parámetros M | FLOPs G | mAP50-95 COCO % | CPU ONNX ms (no Pi) | Pi 5 ONNX ms |
|---|---:|---:|---:|---:|---:|
| YOLO11n | 2.6 | 6.5 | 39.5 | 56.1 | 147.20 |
| YOLO11s | 9.4 | 21.6 | 47.0 | 90.0 | 366.83 |
| YOLO26n | 2.4 | 5.5 | 40.9 | 38.9 | 128.42 |
| YOLO26s | 9.5 | 20.9 | 48.6 | 87.2 | 352.84 |

Fuente: https://docs.ultralytics.com/compare/yolo26-vs-yolo11 y https://docs.ultralytics.com/guides/raspberry-pi (Pi comparación ONNX v8.4.14). No son mediciones propias. YOLO26 ofrece inferencia end-to-end sin NMS en su modo correspondiente y elimina DFL; YOLO11 usa NMS convencional. El adaptador delega posprocesamiento al runtime Ultralytics; IoU puede no aplicar a modelos end-to-end.

Pi 5, YOLO26n FP32 640, v8.4.108: PyTorch 5.3 MB / 299.09 ms, ONNX 9.5 MB / 125.99 ms, NCNN 9.4 MB / 67.03 ms. Small: 19.5 MB / 848.65 ms, 36.5 MB / 355.69 ms, 36.4 MB / 172.88 ms respectivamente. No comparar mAP entre conjuntos de evaluación distintos. RAM, mAP50 bovino, calidad cenital y rendimiento propio desconocidos. NCNN, ONNX y PT soportados según documentación, no verificados localmente para todas las combinaciones. https://docs.ultralytics.com/integrations/ncnn
