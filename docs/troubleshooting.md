# Solución de problemas

- Picamera2 no encontrado: instalar python3-picamera2 mediante apt y crear venv con --system-site-packages.
- Sin cámaras: comprobar cinta, compatibilidad, rpicam-hello --list-cameras.
- Pesos ausentes: ejecutar scripts de preparación en línea, verificar nombre y resolución.
- Error de NCNN/ONNX: verificar wheels ARM64, versiones y exportación; probar PT u ONNX alternativo sin confundir tratamientos.
- GUI sin DISPLAY: utilizar SSH headless o escritorio remoto.
- Temperatura/alimentación: vcgencmd get_throttled; usar fuente y refrigeración adecuadas, registrar estado antes y después del benchmark.
- Disco: verificar df -h y reproducibilidad del archivo antes de borrar originales.
