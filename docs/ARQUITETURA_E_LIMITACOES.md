# STUDIO ANDROID CPU (v2.0.0) — Arquitetura, Bibliotecas Locais e Limitações Reais

## 1. Propósito do Aplicativo
O **STUDIO ANDROID CPU** é um editor fotográfico 100% offline executado localmente em CPU (Android/Desktop), integrando diretamente **Pillow, NumPy, OpenCV, SciPy, scikit-image e MediaPipe** ao motor anatômico por idades (1 a 60 anos), sem servidores externos, sem APIs pagas e sem simulações enganosas.

---

## 2. Papel Real de Cada Biblioteca Integrada

1. **MediaPipe (`engine/vision_mediapipe.py`)**
   - **O que executa localmente**: utiliza `MediaPipe Holistic` (`model_complexity=1`, `enable_segmentation=True`, `refine_face_landmarks=True`) como primeira opção, complementado por `FaceMesh` (com recorte automático da cabeça em fotos de corpo inteiro), `Hands` e `SelfieSegmentation`, além de inspecionar as classes `Tasks Vision` disponíveis no pacote.
   - **Anatomia e máscaras automáticas**: identifica contorno da pessoa (separação pessoa vs fundo), cabeça, pescoço, ombros, braços, antebraços, cotovelos, punhos, mãos/dedos (21 pontos/mão), tórax, abdômen, pelve, quadris, coxas, joelhos, pernas, tornozelos/pés, 19 articulações oficiais, esqueleto completo e malha facial de 478 marcos.
   - **Regiões ausentes não inventadas**: quando uma parte está oculta, de costas ou fora do enquadramento (`enquadramento_parcial`), o ponto/região é marcado em `regioes_nao_identificadas` com motivo explícito e **não** entra nas transformações automáticas.
   - **Modelos embutidos vs externos**: o pacote desktop `mediapipe==0.10.14` já traz 13 arquivos `.tflite` (total ~24,2 MB, licença Apache 2.0, detalhados em `models/local_ai/README.md`); nenhum download ocorre durante o processamento. O modo `model_complexity=2` é evitado propositalmente porque requer download externo do `pose_landmark_heavy.tflite`.
2. **OpenCV (`engine/age_model.py`, `segmentation.py`, `skin_reconstruction.py`, `facial_rejuvenation.py`, `hair_engine.py`, `body_proportions.py`, `vision_mediapipe.py`)**
   - **O que executa localmente**: extração de contornos (`cv2.findContours`), fechamento morfológico, máscaras pintadas (`cv2.circle`), conversão YCbCr, gradientes `cv2.Sobel`, filtro bilateral (`cv2.bilateralFilter`), reparo pontual (`cv2.inpaint` TELEA) e remapeamento geométrico inverso (`cv2.remap`).
3. **scikit-image (`engine/segmentation.py`, `skin_reconstruction.py`, `detail_reconstruction.py`, `quality_evaluator.py`)**
   - **O que executa localmente**: realce conservador de nitidez (`unsharp_mask`) somente após passar na auditoria de informação mínima, detecção de bordas `Sobel`, denoising bilateral opcional e métrica objetiva de similaridade estrutural `SSIM`.
4. **SciPy (`engine/age_model.py`, `facial_rejuvenation.py`, `skin_reconstruction.py`, `hair_engine.py`, `body_proportions.py`)**
   - **O que executa localmente**: suavização gaussiana de campos de deslocamento multi-região (`ndimage.gaussian_filter`), filtros locais e interpolação spline cúbica opcional (`map_coordinates`, modo `spline_scipy`).
5. **NumPy (`engine/*.py`)**
   - **O que executa localmente**: processamento vetorizado em `float32`, grades de coordenadas, proteção binária bit a bit de áreas bloqueadas (`np.where`), curvas Hermite e estatísticas de luminância.
6. **Pillow (`engine/age_model.py`, `segmentation.py`, `app/bridge_cli.py`)**
   - **O que executa localmente**: abertura de fotografias com correção automática de orientação EXIF (`ImageOps.exif_transpose`), conversão RGB segura e exportação em alta qualidade (PNG/JPEG).

---

## 3. Compatibilidade Real com Android APK (Buildozer / python-for-android)

| Biblioteca | Ambiente Linux / Python CPU | Android APK (Buildozer / p4a) | Estratégia implementada no motor |
| :--- | :--- | :--- | :--- |
| **Pillow** | Instalada e ativa | **Compatível nativa** (`pillow` no `buildozer.spec`) | Compilação direta C/NDK no APK |
| **NumPy** | Instalada (`1.24.2`) | **Compatível nativa** (`numpy` no `buildozer.spec`) | Compilação direta ARM64/ARMv7 |
| **OpenCV** | Instalada (`4.9.0`) | **Compatível nativa** (`opencv` no `buildozer.spec`) | Compilação direta C++ NDK (~25–35 MB) |
| **MediaPipe** | Instalada (`0.10.14`, `.tflite` embutidos) | **Wheel desktop NÃO compila direto via p4a** | No APK Android requer `tflite-runtime` com `.tflite` em `models/local_ai/` ou MediaPipe Android AAR via `pyjnius` |
| **SciPy** | Instalada (`1.10.1`) | **Parcial/complexa** (sem receita p4a plug-and-play por Fortran) | Fallback automático para OpenCV / NumPy sem quebrar o app |
| **scikit-image** | Instalada (`0.19.3`) | **Parcial/complexa** (depende de SciPy/Cython) | Fallback automático para OpenCV / NumPy no APK mínimo |

---

## 4. Limites Honestos de Qualidade (O Que NÃO É IA Generativa)

1. **OpenCV, Pillow, NumPy, SciPy e scikit-image NÃO são IA generativa**:
   - Eles executam álgebra de pixels, filtros espaciais/frequenciais, detecção de bordas e deformações geométricas sobre os pixels **já existentes** na foto.
   - Eles **não conseguem** inventar feições ausentes, abrir olhos fechados, criar dentes novos, regenerar calvície com fios inéditos ou trocar vestuário/calçados automaticamente.
2. **MediaPipe realiza detecção geométrica/segmentação, não geração de imagem**:
   - Ele localiza com precisão onde estão rosto, olhos, nariz, lábios, contorno, mãos, articulações e silhueta, fornecendo coordenadas reais para o motor geométrico e de máscaras.
3. **Auditoria Anti-Alucinação (`verificar_informacao_suficiente`)**:
   - Regiões menores que `6 px` ou com desvio de contraste abaixo do limiar (`3.5`) são recusadas explicitamente na reconstrução de detalhes e registradas no relatório técnico.
4. **Rejuvenescimento/Envelhecimento bidirecional (1 a 60 anos)**:
   - Cada uma das 60 idades em `models/age_profiles.json` possui parâmetros geométricos e de textura próprios; `generate_age_image` calcula razões proporcionais relativas (`source_age -> target_age`) e adapta suavização de rugas, equalização de pele, tonalidade capilar e proporções sem aplicar efeito uniforme cego.

---

## 5. Avaliação Real em CPU (10 Condições de Pose, Enquadramento e Oclusão)

Medições executadas localmente via `MediaPipe Holistic` (`model_complexity=1`, 100% offline, CPU x86_64):

| Condição testada | Postura detectada | Enquadramento | Confiança média | Articulações | Malha facial | Mãos | Máscaras geradas | Regiões não identificadas | Tempo (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Frontal em pé | `frente` | `corpo_inteiro` | 0,991 | 19/19 | 478 pts | 2 | 43 | 0 | 441,3 |
| 2. Três quartos | `tres_quartos` | `corpo_inteiro` | 0,962 | 19/19 | 478 pts | 2 | 43 | 0 | 410,0 |
| 3. De costas | `costas` | `corpo_inteiro` | 0,971 | 19/19 | 0 pts | 2 | 32 | 10 (faciais) | 346,5 |
| 4. De perfil | `perfil` | `corpo_inteiro` | 0,941 | 16/19 | 478 pts | 2 | 35 | 4 (lado oculto) | 343,3 |
| 5. Sentada | `sentada` | `corpo_inteiro` | 0,977 | 19/19 | 478 pts | 2 | 43 | 0 | 310,8 |
| 6. Braços levantados | `bracos_levantados` | `corpo_inteiro` | 0,991 | 19/19 | 478 pts | 2 | 43 | 0 | 294,5 |
| 7. Inclinada (25°) | `frente` (`Tronco inclinado 31°`) | `corpo_inteiro` | 0,991 | 19/19 | 478 pts | 2 | 43 | 0 | 284,7 |
| 8. Corpo inteiro | `frente` | `corpo_inteiro` | 0,991 | 19/19 | 478 pts | 2 | 43 | 0 | 324,3 |
| 9. Enquadramento parcial (busto) | `tres_quartos` | `enquadramento_parcial` | 0,765 | 13/19 | 478 pts | 0 | 27 | 10 (membros inf.) | 274,1 |
| 10. Oclusão parcial lateral | `frente` | `corpo_inteiro` | 0,891 | 17/19 | 478 pts | 1 | 37 | 4 (lado oculto) | 293,9 |

