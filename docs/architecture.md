# Arquitectura

Contexto C4:
```mermaid
flowchart LR
 Researcher[Investigador] --> App[Detector Edge]
 Camera[Cámara o archivo] --> App
 App --> Data[Sesiones locales]
```
Contenedores y componentes:
```mermaid
flowchart LR
 GUI[GUI Tkinter] --> P[Pipeline Python]
 CLI --> P
 P --> S[Source adapter]
 S --> Q[Bounded buffer]
 Q --> D[YOLO adapter]
 D --> O[Results and metrics]
 S --> R[Raw writer]
 O --> GUI
 O --> Files[Local files]
```
Clases:
```mermaid
classDiagram
 Pipeline --> Config
 Pipeline --> Buffer
 Pipeline --> Source
 Pipeline --> Detector
 Source <|.. CSI
 Source <|.. CVSource
 Source <|.. Images
 Detector <|.. YoloDetector
 Pipeline --> VideoWriter
```
Secuencia lógica:
```mermaid
sequenceDiagram
 participant C as Capture thread
 participant Q as Buffer
 participant I as Inference thread
 participant G as UI main thread
 C->>Q: Frame + timestamps
 par Producer
 C->>Q: Next frame
 and Consumer
 Q->>I: Frame
 I->>I: Predict and filter
 I-->>G: latest result (poll)
 I->>I: Persist metrics
 end
```
Actividad: adquirir, grabar original opcionalmente, aplicar rotación, encolar, inferir, filtrar, registrar, mostrar, repetir hasta EOF o stop. Despliegue: cámara CSI/USB conectada a Pi ARM64, proceso Python con hilos, almacenamiento local; GUI HDMI o sesión remota. Entrenamiento fuera de Pi. No se reserva afinidad de CPU ni se garantiza paralelismo físico.

## Secuencia UML MARTE (PlantUML, anotaciones conceptuales no validadas con perfil formal)
```plantuml
@startuml
participant "Capture <<RtUnit>>" as C
participant "Buffer <<StorageResource>>" as Q
participant "Inference <<RtUnit>>" as I
participant "GUI <<RtUnit>>" as G
C -> Q : frame(t_capture) <<GaStep>>
Q -> I : dequeue <<GaStep>>
I -> I : predict <<GaStep>>\n hostDemand=measured
I -> G : latest result <<GaStep>>
I -> I : log <<GaStep>>
note over C,I: CPU ARM Cortex-A76 (4 cores), scheduling OS\nlatency = t_done - t_capture (monotonic)
@enduml
```
