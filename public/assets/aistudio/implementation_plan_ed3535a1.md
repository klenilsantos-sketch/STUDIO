# Auditoria Técnica e Plano de Melhoria do Motor — STUDIO ANDROID CPU

Este documento apresenta a auditoria técnica real do motor atual e o plano de evolução em etapas para transformar idade, rosto, corpo, pele e cabelo com naturalidade e preservação de identidade **100% localmente na CPU do smartphone Android**, sem APIs pagas, sem nuvem e sem simulações enganosas.

> [!IMPORTANT]
> **Transparência sobre Modelos Generativos de Idade em CPU Android**
> Após auditoria de licenças, pesos e consumo de RAM/CPU: **não existe hoje nenhum modelo neural generativo de troca de idade gratuito, com licença comercial livre, compacto (< 50 MB) e executável com qualidade em CPU pura de smartphone Android**.
> - **SAM (StyleGAN2)** e **HRFAE**: licenças restritivas/acadêmicas, centenas de MB a > 1 GB e lentidão/OOM em CPU móvel.
> - **FRAN (Disney)**: implementação oficial proprietária; clones comunitários não oferecem pesos oficiais livres garantidos e exigem alta RAM em FP32.
> - **Modelos de Difusão (SD/SDXL/Flux)**: inviáveis em celular (4+ GB de pesos, exigem GPU).
> - **GFPGAN (Apache 2.0, ~340 MB)** e **Real-ESRGAN (`realesr-general-x4v3`, BSD-3, ~4,8 MB ONNX)**: são **auxiliares de restauração/nitidez**, não motores de idade.
>
> **Estratégia Escolhida:** Evoluir o motor determinístico existente ancorando-o diretamente nos **478 marcos faciais e 33 articulações reais do MediaPipe** (warping anatômico contínuo por ossos e marcos + modelagem fotométrica em 3 escalas + separação pessoa/fundo), somado à integração neural **opcional e real** para segmentação multiclasse Apache 2.0 e restauração em blocos (*tiles*) caso o usuário baixe os pesos locais compatíveis.

---

## 1. Auditoria do Motor Atual (O que Funciona vs. O que Precisa Melhorar)

| Área do Motor | O que já funciona hoje (100% offline) | Limitações identificadas na auditoria |
| :--- | :--- | :--- |
| **Visão Computacional Local** | MediaPipe Holistic (`model_complexity=1`) com 13 `.tflite` embutidos (~24,2 MB, Apache 2.0): detecta corpo inteiro, 33 juntas, 478 pontos faciais, 21 pontos/mão e máscara pessoa/fundo. | Os 478 pontos faciais e os segmentos ósseos entre articulações ainda não conduzem diretamente a malha de deformação — geram apenas caixas/elipses aproximadas. |
| **Transformação Facial e Idade** | Cálculo relativo `origem -> destino` (1–60 anos), separação de frequências em 2 escalas para sulcos/poros e leve `cv2.remap` inferior. | O rosto recebe uma única elipse radial genérica: não remodela separadamente mandíbula/papada, volume zigomático (bochechas), região periorbital (olheiras/pálpebras), sulco nasolabial anatômico, testa e pescoço. |
| **Proporções Corporais** | 16 grupos anatômicos com limites centralizados, respeito a áreas bloqueadas e checagem de postura. | Cada membro é escalado por uma elipse em volta de 1 ponto único, em vez de coordenadas ao longo do **segmento ósseo (junta A → junta B)** com isolamento do fundo; pode puxar fundo ou criar degraus entre juntas vizinhas. |
| **Pele, Cabelo e Detalhes** | Filtro bilateral 5×5, YCbCr, `cv2.inpaint` TELEA pontual, preservação de brilho especular no cabelo e bloqueio contra alucinação em áreas sem contraste. | Equalização de iluminação/tom usa janela 5×5 (curta para sombras médias e coerência rosto↔pescoço↔corpo); motor capilar não segue orientação real dos fios; detalhes usam *unsharp* único. |
| **Avaliador de Qualidade** | Mede poros (Laplaciano), correlação/SSIM, suavidade de bordas, iluminação e garante 0 pixels alterados em áreas bloqueadas. | Não separa **confiança de detecção**, **qualidade de segmentação**, **qualidade da transformação** e **preservação de identidade**; não detecta inversão/dobras da malha (Jacobiano) nem quebras de contorno articular. |
| **CPU Android & Memória** | Fallback NumPy/OpenCV puro sem travar quando SciPy/skimage não compilam no APK; medição real via `tracemalloc`. | Aloca matrizes completas da foto original em `float32` sem redimensionamento inteligente de trabalho, processamento por regiões/blocos, limite configurável de *threads* ou liberação de buffers entre etapas. |

---

## 2. Avaliação Técnica de Modelos Gratuitos Locais (Pesos, Licenças e Android CPU)

| Modelo / Componente | Finalidade Real | Licença | Tamanho em Disco | RAM Estimada (CPU) | Compatível CPU Android? | Precisa Baixar? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MediaPipe Holistic embutido** (13 `.tflite`) | Pontos faciais (478), pose (33), mãos (21) e máscara pessoa/fundo | Apache 2.0 | ~24,2 MB | ~90–140 MB | **Sim** (no APK via `tflite_runtime` ou AAR Android; desktop já embutido) | **Não** (já presente no pacote) |
| **MediaPipe Multiclass Segmenter** (`selfie_multiclass_256x256.tflite`) | Segmentação em 6 classes: fundo, cabelo, pele corpo, pele rosto, roupas e outros | Apache 2.0 | ~16,4 MB | ~80–120 MB | **Sim** (leve em CPU ARM64 via `tflite_runtime` / Tasks) | **Sim** (opcional em pasta local) |
| **MediaPipe Hair Segmenter** (`hair_segmenter.tflite`) | Isolamento fino de fios capilares para edição sem vazar para testa/fundo | Apache 2.0 | ~0,8 MB | ~45–70 MB | **Sim** (excelente custo-benefício em RAM/APK) | **Sim** (opcional em pasta local) |
| **Real-ESRGAN Compacto** (`realesr-general-x4v3` ONNX FP32 / INT8) | **Auxiliar**: recuperação de detalhes e super-resolução por *tiles* (não altera idade) | BSD-3-Clause | ~4,8 MB (FP32) / ~1,3 MB (INT8) | ~180–350 MB (em *tiles* 128–256 px) | **Sim com restrição** (somente por recortes pequenos em ARM64 ≥ 2–3 GB RAM) | **Sim** (opcional + `onnxruntime`) |
| **GFPGAN v1.3 / v1.4** (ONNX FP32) | **Auxiliar**: restauração facial em rostos degradados (não altera idade) | Apache 2.0 | ~330–340 MB | ~700–1.200 MB | **Parcial / Pesado** (APK muito grande e lento na CPU; só opcional externo) | **Sim** (não embutir no APK base) |
| **SAM / HRFAE / FRAN / Difusão (SDXL)** | Troca generativa de idade / cena | Restrita / Proprietária / Pesada | 400 MB a 4+ GB | 2 GB a 6,5+ GB | **Não** (OOM e minutos por foto na CPU móvel) | Não recomendado |

> [!WARNING]
> **Decisão sobre Runtimes e Dependências:** Manteremos `buildozer.spec` leve por padrão (`python3`, `kivy`, `pillow`, `numpy`, `opencv`), com fallback automático caso `scipy`, `scikit-image`, `onnxruntime` ou `tflite_runtime` não estejam presentes. Nenhum pacote pago ou cliente em nuvem será adicionado.

---

## 3. Arquitetura do Novo Pipeline Otimizado em CPU Local

```
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. ENTRADA & PERFIL DE HARDWARE CPU (Modos: Rápido / Equilibrado / Alta)   │
│    • Redimensionamento inteligente de trabalho + controle de threads CPU   │
│    • Liberação progressiva de memória entre etapas + recuperação de erros  │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. PERCEPÇÃO ANATÔMICA LOCAL (MediaPipe 100% Offline + Segmentador Opcional)│
│    • 478 Marcos Faciais + 33 Juntas Ósseas + Mãos + Máscara Pessoa/Fundo   │
│    • Separação de: Confiança de Detecção vs. Qualidade de Segmentação      │
└──────────────┬───────────────────────────────────────┬─────────────────────┘
               ▼                                       ▼
┌──────────────────────────────────────┐ ┌───────────────────────────────────┐
│ 3A. MALHA FACIAL MULTI-ZONA (IDADE)  │ │ 3B. MALHA CORPORAL ARTICULADA     │
│ • Mandíbula/queixo, bochechas, olhos │ │ • Eixo ósseo (Junta A → Junta B)  │
│ • Testa, sulco nasolabial, pescoço   │ │ • Preservação de fundo e roupas   │
│ • Deformação suave contínua (RBF/IDW)│ │ • Continuidade entre articulações │
└──────────────┬───────────────────────┘ └───────────────┬───────────────────┘
               └───────────────────┬─────────────────────┘
                                   ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 4. REMODELAGEM DE PELE, CABELO & DETALHES (3 Escalas + Lab/YCbCr + Tiles)  │
│    • Pele: micro-poros preservados + iluminação macro + manchas locais     │
│    • Rugas/Idade: reforço ou atenuação anatômica (testa/olhos/nasolabial)  │
│    • Cabelo: orientação por tensor de estrutura + brilho + grisalho natural│
│    • Opcional real: Super-resolução/Segmentação se pesos locais existirem  │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 5. CONTROLE DE QUALIDADE & AUDITORIA HONESTA                               │
│    • Bloqueios 0 px alterados | Jacobiano (dobras) | Identidade | Bordas   │
│    • Relatório com 4 notas independentes + aviso claro se qualidade baixa  │
│    • Todas as novas funções visíveis e editáveis na Central Personalização │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Plano de Implementação em Etapas (Testar Cada Etapa Antes de Avançar)

### Etapa 1 — Otimização Real de CPU Android, Memória e Perfis de Qualidade
- **O que será feito:** Criar gerenciamento adaptativo de resolução de trabalho, processamento por regiões/blocos, controle explícito de *threads* (`cv2.setNumThreads`), liberação controlada de buffers intermediários (`gc.collect`) e 3 modos reais de qualidade/resolução (`rapido_cpu`, `equilibrado_cpu`, `alta_fidelidade_cpu`) integrados ao orquestrador principal, às configurações de motores e ao relatório de memória (`tracemalloc`).
- **Por que primeiro:** Evita travamentos e estouros de RAM em fotos reais de câmera (12 MP+) antes de adicionar operações faciais e corporais mais ricas.

### Etapa 2 — Transformação Facial e Envelhecimento/Rejuvenescimento Guiados pelos 478 Marcos
- **O que será feito:** Evoluir os perfis etários (1–60 anos) e os módulos facial e geométrico para usar os marcos reais de **testa, olhos/olheiras, sobrancelhas, nariz, bochechas/zigomático, lábios, mandíbula/queixo e pescoço** via campo de deformação contínuo (IDW/RBF ancorado nos pontos faciais, garantindo identidade ocular/nasal/labial intacta) e decomposição fotométrica em **3 escalas** (poros finos, sulcos anatômicos reais de testa/glabela/pés-de-galinha/nasolabial, e tônus/sombreamento de flacidez ou firmeza juvenil), funcionando nos dois sentidos (**rejuvenescimento** como 46→18 e 30→20, e **envelhecimento** como 20→40 e 40→60).

### Etapa 3 — Deformação Corporal Articulada por Ossos + Proteção de Fundo e Roupas
- **O que será feito:** Aprimorar o motor de proporções corporais e o remapeamento base para calcular cada membro no sistema de coordenadas local do seu **segmento ósseo `(Junta A → Junta B)`** (cabeça, pescoço, ombros, braços, antebraços, mãos, tronco/peitoral/abdômen, quadris/glúteos, coxas, joelhos, pernas/panturrilhas, tornozelos e pés), mantendo continuidade suave nas juntas, usando a máscara de pessoa/fundo para não deformar cenário/objetos atrás dos membros e respeitando 100% as regiões bloqueadas ou ausentes da foto.

### Etapa 4 — Pele Multiescala, Cabelo Direcional, Detalhes e Ponte Neural Local Opcional
- **O que será feito:**
  - **Pele:** harmonização tonal/luminosa em macro-escala (Lab/YCbCr) entre rosto, pescoço e corpo preservando micro-textura e poros naturais.
  - **Cabelo:** mapa de orientação local de fios (tensor de gradiente) para realçar definição direcional, reflexos especulares, redução de brancos ou prateamento gradual realista sem aspecto chapado.
  - **Detalhes:** reconstrução adaptativa multi-escala (com auditoria rigorosa anti-alucinação).
  - **IA Local (`local_ai_bridge.py`):** suporte real a segmentação multiclasse (`selfie_multiclass_256x256.tflite`) e restauração por *tiles* (`realesr-general-x4v3.onnx` / `GFPGAN.onnx`) exclusivamente quando runtime e pesos gratuitos estiverem na pasta local de modelos, exibindo nome, licença, caminho, tamanho e estado real na Central de Personalização e Configurações.

### Etapa 5 — Novo Avaliador de Qualidade, Painel UI, Central de Personalização e Bateria Completa de Testes
- **O que será feito:**
  - Expandir `quality_evaluator.py` para separar **4 dimensões independentes** (`confianca_deteccao`, `qualidade_segmentacao`, `qualidade_transformacao`, `preservacao_identidade`), medir integridade da malha (detecção de dobras/Jacobiano negativo), continuidade de contornos, consistência articular, diferenças indesejadas fora da máscara e emitir alerta explícito caso a qualidade fique abaixo do limiar.
  - Atualizar relatórios/configurações na interface e garantir que **100% das novas funções e parâmetros** apareçam organizados na **Central de Personalização** com visualização, cópia, exclusão, colagem, salvamento e reinício.
  - Executar testes automatizados reais em todas as fotografias de teste do projeto (diferentes posturas, vestimentas e iluminações) para as transições obrigatórias **46→18, 30→20, 20→40 e 40→60**, verificando rosto, corpo, pele e cabelo separadamente e registrando tempo real (ms), pico de memória (KB) e resolução.

---

## 5. Decisões para Confirmação Antes da Execução

- **Compatibilidade APK base:** Manter `buildozer.spec` sem dependências pesadas obrigatórias (`scipy`/`scikit-image` seguem como aceleração opcional com fallback total em NumPy/OpenCV).
- **Pesos opcionais externos:** Nenhum peso gigante (> 50 MB) será baixado automaticamente dentro do fluxo do usuário; toda melhoria principal rodará imediatamente sem downloads extras usando o motor CPU aprimorado + MediaPipe já embutido.
