# Modelos Locais Offline (`models/local_ai/` e MediaPipe embutido)

## 1. Modelos já embutidos no pacote MediaPipe (100% offline, licença Apache 2.0)

O aplicativo **não baixa modelos durante o processamento das fotografias**. Ao usar `mediapipe==0.10.14` com `model_complexity=1`, os 13 modelos `.tflite` abaixo (~24,2 MB ao todo) já residem localmente dentro de `mediapipe/modules/` e são executados exclusivamente na CPU:

| Submódulo | Arquivo `.tflite` embutido | Tamanho aprox. | Finalidade anatômica |
| :--- | :--- | ---: | :--- |
| `holistic_landmark` | `hand_recrop.tflite` | 206,0 KB | Reenquadramento fino da palma/mão dentro do grafo Holistic |
| `pose_detection` | `pose_detection.tflite` | 2.912,4 KB | Localização inicial da pessoa na fotografia |
| `pose_landmark` | `pose_landmark_full.tflite` | 6.322,3 KB | 33 marcos articulares 3D + máscara corporal de pose (`model_complexity=1`) |
| `face_detection` | `face_detection_short_range.tflite` | 223,6 KB | Detecção facial próxima (rosto/busto) |
| `face_detection` | `face_detection_full_range_sparse.tflite` | 224,2 KB | Detecção facial em fotografias de corpo inteiro |
| `face_landmark` | `face_landmark.tflite` | 1.213,9 KB | Malha facial base com 468 pontos |
| `face_landmark` | `face_landmark_with_attention.tflite` | 2.437,4 KB | Malha refinada com 478 pontos (olhos, lábios, íris e contorno) |
| `iris_landmark` | `iris_landmark.tflite` | 2.660,7 KB | Refinamento preciso da íris e contorno ocular |
| `palm_detection` | `palm_detection_full.tflite` | 2.285,3 KB | Localização das palmas esquerda e direita |
| `hand_landmark` | `hand_landmark_full.tflite` | 5.344,7 KB | 21 pontos por mão (polegar até dedo mínimo) |
| `hand_landmark` | `handedness.tflite` | 36,9 KB | Classificação anatômica de mão esquerda vs mão direita |
| `selfie_segmentation` | `selfie_segmentation.tflite` | 243,2 KB | Máscara binária/contínua separando pessoa e fundo |
| `selfie_segmentation` | `selfie_segmentation_landscape.tflite` | 243,8 KB | Segmentação corporal otimizada para orientação paisagem |

### Observação sobre MediaPipe Tasks (`.task`) vs Grafos Solutions (`.tflite`)
- As classes `mp.tasks.vision` (`HolisticLandmarker`, `PoseLandmarker`, `FaceLandmarker`, `HandLandmarker`, `ImageSegmenter`) existem no pacote Python, porém exigem pacotes externos `.task` não distribuídos dentro do wheel PyPI padrão.
- Para garantir **operação 100% offline sem downloads em tempo de execução**, `engine/vision_mediapipe.py` utiliza `mp.solutions.holistic.Holistic(model_complexity=1)` como detector principal unificado + `FaceMesh`, `Hands` e `SelfieSegmentation` complementares usando exclusivamente os `.tflite` embutidos acima (nunca `model_complexity=2`, que tentaria baixar `pose_landmark_heavy.tflite`).

---

## 2. Modelos opcionais em `models/local_ai/`

Esta pasta armazena **opcionalmente** modelos compactos `.onnx` ou `.tflite` (nunca baixados automaticamente em tempo de execução):
- `selfie_multiclass_256x256.tflite` (Apache 2.0) — segmentação multiclasse em 6 classes (fundo, cabelo, pele do corpo, pele do rosto, roupa, outros).
- `hair_segmenter.tflite` (Apache 2.0) — refino específico da classe cabelo.
- `movenet_singlepose_thunder.tflite` (Apache 2.0) — 17 pontos articulares para fusão de esqueleto com o MediaPipe em `engine/skeleton_fusion.py`.
- `u2net_human_seg.onnx` ou `silueta.onnx` (Apache 2.0 / MIT) — segmentação humana ONNX CPU via `rembg` / `onnxruntime` em `engine/matting_refine.py`.
- Inferência experimental via `engine/local_ai_bridge.py` (`onnxruntime` / `tflite-runtime` / `ai_edge_litert`).
- Empacotamento direto no APK Android (via `buildozer.spec`), uma vez que o wheel PyPI de desktop do MediaPipe não compila diretamente no `python-for-android`.
- Modelos generativos pesados de difusão (Stable Diffusion / SDXL / Flux) não são executáveis em CPU de smartphone Android.
