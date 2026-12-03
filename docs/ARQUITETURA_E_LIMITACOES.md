# STUDIO ANDROID CPU (v2.0.0) — Arquitetura, Funcionamento e Limitações Reais

## 1. Propósito do Aplicativo
O **STUDIO ANDROID CPU** é um editor fotográfico offline executado localmente na CPU do smartphone (ou desktop), desenvolvido em Python (Kivy, Pillow, NumPy, OpenCV) e acompanhado de uma estação web espelho em CPU para inspeção e edição completa.

Seu objetivo é transformar a aparência corporal e facial de pessoas entre **1 e 60 anos** (por exemplo, transformar uma pessoa adulta de 46 anos em aparência natural de 18 anos mantendo identidade e coerência) sem servidores externos, sem nuvem e sem simulações enganosas.

---

## 2. Arquitetura Modular de Motores e Gerenciadores

### Motores de Processamento (`engine/`)
1. `engine/segmentation.py` — Detecção de pele em espaço YCbCr, cálculo direcional de rugas e sulcos, mapa de cabelo/brilho especular, segmentação de sub-regiões faciais e verificação `verificar_informacao_suficiente` (anti-alucinação).
2. `engine/facial_rejuvenation.py` — Separação de frequências em duas escalas (micro-poros vs sulcos médios), atenuação ou acentuação bidirecional de vincos conforme idade origem->destino, uniformização em testa/olhos/bochechas/queixo/mandíbula e proteção de expressão.
3. `engine/skin_reconstruction.py` — Filtro bilateral preservador de textura/poros em rosto e corpo, uniformização cromática em YCbCr, equalização suave de iluminação entre pele facial e corporal, reconstrução pontual por anel vizinho e suavização explícita de transição nas bordas.
4. `engine/hair_engine.py` — Ajuste geométrico de volume capilar, suavização de contorno, redução de fios brancos ou prateamento progressivo bidirecional preservando brilho especular natural e reforço direcional dos fios.
5. `engine/body_proportions.py` — Motor expandido de proporções corporais em 15 grupos independentes (incluindo `tornozelos`) ancorado em articulações e validado contra a postura corporal (`frente`, `costas`, `perfil`, `tres_quartos`, etc.).
6. `engine/detail_reconstruction.py` — Realce adaptativo anti-ruído para olhos, sobrancelhas, nariz, lábios, orelhas, contorno facial, mãos e pés, executado **somente** quando há resolução (>= 6 px) e contraste reais suficientes.
7. `engine/quality_evaluator.py` — Avaliador matemático automático que mede preservação de poros, correlação estrutural da identidade, suavidade nas bordas das máscaras, consistência luminosa e invariância absoluta (0 pixels violados) em áreas bloqueadas.
8. `engine/local_ai_bridge.py` — Inspeção real de `onnxruntime` / `tflite-runtime` e pesos INT8/FP16 em `models/local_ai/`, com executor NCHW (`executar_modelo_onnx_imagem`) quando realmente disponíveis. Nunca simula IA.
9. `engine/age_model.py` — Executor geométrico base, interpolação bilinear/bicúbica, aplicação de restrições centralizadas (`REGRAS_MOTOR_CONFIG` + 16 regras) e proteção estrita de áreas bloqueadas.
10. `engine/age_engine.py` — Pipeline integrado completo em 15 etapas (`generate_age_image`) com escalonamento proporcional relativo (origem → destino em 1–60 anos), `tracemalloc` e relatório técnico completo.

### Gerenciadores e Dados (`app/`, `models/`, `storage/`)
- `app/engines_manager.py` + `storage/engines_config.json` — Controlam estado, ativação, parâmetros editáveis e testes individuais (tempo e `tracemalloc`) para a aba **MOTORES DE TRANSFORMAÇÃO**.
- `models/anatomical_definitions.py` — 32 regiões de esqueleto/membros + 21 musculares externas + 10 faciais/detalhes + 3 capilares + 19 articulações em 15 grupos de parâmetros (com `tornozelos` independente).
- `models/age_profiles_generator.py` + `models/age_profiles.json` — 60 perfis totalmente independentes (1 a 60 anos) com parâmetros anatômicos e fatores bidirecionais dos motores.
- `app/customization_center.py` — Inspeção AST, edição por função ou arquivo completo, `"Salvar como Nova Versão"`, teste real em sandbox 32x32, diff, backup automático e restauração.

---

## 3. Matriz de Estado das Capacidades em Android CPU

1. **Efetivamente implementadas e validadas em CPU**: remapeamento proporcional relativo bidirecional (1–60), separação de frequências em duas escalas, filtro bilateral + equalização luminosa facial/corporal, motor capilar bidirecional, avaliador automático de qualidade, proteção bit a bit de áreas bloqueadas, backups/edição AST/ZIP.
2. **Implementadas parcialmente / dependentes da cobertura do usuário**: refinamento mandibular e ajuste de proporções corporais dependem da precisão das máscaras e articulações pintadas; detalhes de olhos/lábios dependem de contraste e resolução mínima reais (>= 6 px) nos pixels originais.
3. **Dependentes de modelos neurais locais opcionais (`.tflite` / `.onnx` INT8)**: segmentação automática sem pintura manual, marcos faciais automáticos e restauração neural facial INT8 (`<= 40 MB`, requer `onnxruntime`/`tflite-runtime` no APK e aparelho ARM64 com >= 4 GB RAM).
4. **Incompatíveis com hardware CPU de smartphone Android**: modelos generativos de difusão/SDXL/Flux (> 2–8 GB), troca automática de vestuário ou calçados e criação de elementos ausentes (dentes novos, olhos fechados abertos, troca de roupa como em referências ilustrativas generativas).

---

## 4. Compatibilidade Real com Android CPU & Quantização

| Componente / Abordagem | Tamanho aprox. no APK | RAM mínima no Android | Viabilidade em CPU Android | Observação técnica |
| :--- | :--- | :--- | :--- | :--- |
| Núcleo Python + Pillow + NumPy + OpenCV | ~28–45 MB | 512 MB – 1 GB | Alta (100% viável) | Execução determinística dos módulos matemáticos/visão computacional |
| `tflite-runtime` + modelo compacto INT8 (~4–12 MB) | +12–22 MB | 1.5 – 2 GB | Média/Alta (ARM64) | Viável apenas para segmentação/super-resolução leve com quantização INT8 |
| `onnxruntime` mobile + modelo INT8 (~15–40 MB) | +25–65 MB | 2 – 4 GB | Média (ARM64) | FP32 é lento demais; recomenda-se INT8 e receita python-for-android dedicada |
| Modelos de Difusão / SDXL / FLUX / Troca de roupa | > 2.000 MB | > 8 GB RAM | **Inviável em CPU celular** | Causa OOM (Out-of-Memory), superaquecimento e inviabiliza APK offline |

---

## 5. Limitações Técnicas Declaradas com Honestidade
1. **Dependência de informação real nos pixels**: O módulo `engine/detail_reconstruction.py` verifica tamanho mínimo (>= 6 px) e contraste local mínimo antes de realçar qualquer região.
2. **Sem alucinação generativa**: O aplicativo **não inventa** roupas novas, calçados, dentes ou feições inexistentes. Trabalha sobre estrutura, frequências, crominância, iluminação, contraste e proporções da foto real.
3. **Recarregamento vs. Novo APK**: Alterações em parâmetros (`age_profiles.json`, `engines_config.json`) e módulos Python aplicam-se na hora no ambiente de desenvolvimento; bibliotecas nativas (`requirements.txt`, `buildozer.spec`, binários `.so`/ARM64) exigem recompilação completa do APK via Buildozer.
