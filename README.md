# Raspberry Bovine Detector

Detección local de bovinos mediante YOLO11/YOLO26 en Raspberry Pi 5, para investigación de maestría. Versión 0.1.0 experimental. No identifica estro ni animales únicos.

## Instalación (Raspberry Pi OS ARM64)

Desde la raíz del repositorio, con Internet durante la preparación:

```bash
bash scripts/setup_raspberry_pi.sh
source .venv/bin/activate
python scripts/download_models.py
python scripts/export_models.py --formats ncnn --sizes 416
bovine-detector cameras list
bovine-detector doctor
bovine-detector detect --source csi --model yolo26n --backend ncnn --headless --duration 300 --save-csv --save-jsonl
```

Para escritorio: `bovine-detector gui`. Para Mac o Linux de desarrollo: `bash scripts/setup_dev.sh`, activar `.venv`, descargar modelos y usar `--source video --input cattle.mp4 --backend pytorch --process-all --headless`. No se importará Picamera2 salvo que se use CSI. Para cambiar de tamaño, exportar nuevamente con `--imgsz 320` (o 480/640). Para ONNX, exportar `--format onnx`. Para small, descargar y exportar explícitamente la variante. El comando detect no descarga pesos: exige archivos locales. Antes de salir a campo probar con red desconectada y conservar el entorno y los modelos.

## Ejemplos

```bash
bovine-detector detect --source csi --model yolo11n --backend ncnn
bovine-detector detect --source usb --camera 0
bovine-detector detect --source video --input videos/cattle.mp4 --process-all --headless --save-video
bovine-detector detect --source images --input images --headless --save-jsonl
bovine-detector detect --source csi --weights models/bovine_best_ncnn_model --backend ncnn
bovine-detector detect --config configs/default.yaml --save-raw-video --save-video
bovine-detector export --model yolo26n --format ncnn --imgsz 416
bovine-detector benchmark --config configs/benchmark.yaml
bovine-detector detect --help
```

La configuración YAML se combina con los argumentos CLI (CLI prevalece). Para clase personalizada usar `--classes nombre`. Los resultados se almacenan en `outputs/session_*`. CSV/JSONL contienen una fila por detección, y performance.csv una por cuadro procesado. No confundir el número de detecciones con animales únicos. El video anotado a FPS nominal puede comprimirse temporalmente cuando se descartan cuadros; consultar timestamps. El video original se escribe antes de la cola de inferencia, pero la escritura puede reducir la adquisición y no garantiza capturar todos los cuadros del sensor. No se conserva audio. Ctrl+C/SIGTERM solicitan cierre cooperativo; un controlador de cámara bloqueado puede impedir liberación normal.

## Pruebas

`python -m pytest -q` con dependencias instaladas. Las pruebas comunes usan detectores simulados. No se ejecutó YOLO real ni hardware CSI al generar esta versión. Ver `docs/limitations.md`.

## Licencia

AGPL-3.0-only, opción inicial para investigación abierta. Consulte `LICENSE` y https://www.ultralytics.com/license antes de redistribuir. Ultralytics es dependencia externa; los pesos no se incluyen. No se ha realizado auditoría legal completa.
