# Pasta models/local_ai/

Esta pasta armazena **opcionalmente** modelos neurais compactos locais nos formatos `.onnx` ou `.tflite` para execução offline na CPU via `engine/local_ai_bridge.py`.

Regras importantes:
- O aplicativo **NÃO** inclui pesos neurais pesados por padrão (para manter o APK Android compatível com memória móvel e limite de tamanho).
- Sem arquivos `.onnx`/`.tflite` válidos e sem `onnxruntime` / `tflite_runtime` instalados, o módulo `ia_local` declara honestamente que está indisponível e não simula IA.
- Modelos pesados de difusão (Stable Diffusion / SDXL / Flux) não são executáveis em CPU de smartphone Android.
