# DOCUMENTAÇÃO E CONTEXTO COMPLETO — STUDIO ANDROID CPU (v2.0.0)
Gerado automaticamente em: 2026-12-03 18:29:46

## 1. Objetivo do Aplicativo
Aplicativo offline para Android desenvolvido em Python (Kivy, Pillow, NumPy, OpenCV) com motor avançado de transformação, rejuvenescimento facial, reconstrução de pele, motor capilar, proporções corporais e reconstrução conservadora de detalhes entre 1 e 60 anos, executado localmente na CPU do aparelho sem servidores nem APIs em nuvem.

## 2. Estrutura Real de Pastas e Arquivos
- `app/__init__.py`
- `app/backup_manager.py`
- `app/body_mask_manager.py`
- `app/bridge_cli.py`
- `app/customization_center.py`
- `app/engines_manager.py`
- `app/function_catalog.py`
- `app/function_creator.py`
- `app/history_manager.py`
- `app/joints_manager.py`
- `app/library_manager.py`
- `app/main.py`
- `app/masks_manager.py`
- `app/plugins/__init__.py`
- `app/reports_manager.py`
- `app/ui_principal.py`
- `app/zip_exporter.py`
- `buildozer.spec`
- `docs/ARQUITETURA_E_LIMITACOES.md`
- `docs/CONTEXTO_COMPLETO_PARA_IA.md`
- `engine/__init__.py`
- `engine/age_engine.py`
- `engine/age_model.py`
- `engine/body_proportions.py`
- `engine/body_selection.py`
- `engine/detail_reconstruction.py`
- `engine/facial_rejuvenation.py`
- `engine/hair_engine.py`
- `engine/local_ai_bridge.py`
- `engine/matting_refine.py`
- `engine/quality_evaluator.py`
- `engine/segmentation.py`
- `engine/skeleton_fusion.py`
- `engine/skin_reconstruction.py`
- `engine/vision_mediapipe.py`
- `models/__init__.py`
- `models/age_profiles.json`
- `models/age_profiles_generator.py`
- `models/anatomical_definitions.py`
- `models/local_ai/README.md`
- `requirements.txt`
- `storage/app_settings.json`
- `storage/custom_center_manifest.json`
- `storage/engine_baseline/age_engine.py`
- `storage/engine_baseline/age_model.py`
- `storage/engine_versions.json`
- `storage/engine_versions/eng_v_original/age_engine.py`
- `storage/engine_versions/eng_v_original/age_model.py`
- `storage/engines_config.json`
- `storage/functions_registry.json`
- `storage/history.json`
- `storage/recovery_manifest.json`
- `storage/studio_android_cpu_pacote_completo.zip`
- `tests/test_studio_cpu.py`

## 3. Pipeline Integrado em 15 Etapas (`engine/age_engine.py`)
1. Receber fotografia e validar idade de origem/destino (1–60) e direção etária bidirecional.
2. Validar máscaras (corporal, muscular, esqueleto incluindo tornozelos, facial/detalhes, cabelo) e articulações.
3. Carregar perfil independente da idade (1–60), calcular razão proporcional relativa e parâmetros de `storage/engines_config.json`.
4. Verificar informação real disponível nos pixels (anti-alucinação em `engine/segmentation.py`).
5. Construir mapas de proteção estrita das regiões bloqueadas.
6. Executar proporções corporais expandidas e articulações (`engine/body_proportions.py` + `engine/age_model.py`).
7. Executar processamento facial bidirecional em duas escalas (`engine/facial_rejuvenation.py`).
8. Executar reconstrução e equalização luminosa da pele facial/corporal (`engine/skin_reconstruction.py`).
9. Executar motor de cabelo bidirecional (`engine/hair_engine.py`).
10. Executar reconstrução conservadora de detalhes (`engine/detail_reconstruction.py`).
11. Suavizar transições e consultar ponte opcional de IA local (`engine/local_ai_bridge.py`) apenas se runtime e pesos existirem.
12. Preservar áreas bloqueadas e regiões sem máscara com fidelidade absoluta.
13. Avaliar objetivamente a qualidade final (`engine/quality_evaluator.py`) e medir memória (`tracemalloc`).
14. Gerar relatório técnico completo honesto (incluindo matriz de capacidades e qualidade medida).
15. Entregar imagem final processada.

## 4. Restrições Documentadas do Motor (`engine/age_model.py`)
- **LIMITE_DEFORMACAO** (1. Limites de deformação local por região): Impede desvios percentuais acima de limite_deformacao_max (padrão 35%) em uma única região. | Motivo: Evita esticamento abrupto ou colapso dos pixels em torno do centro geométrico.
- **LIMITE_REDIMENSIONAMENTO** (2. Limites de redimensionamento (escala mínima e máxima)): Impede escala menor ou igual a zero (que apagaria a região) ou maior que escala_maxima_segura. | Motivo: Escalas negativas ou próximas de zero quebram o mapeamento inverso (divisão por zero ou dobra).
- **LIMITE_DESLOCAMENTO** (3. Limites de deslocamento vertical de região): Impede que uma máscara seja deslocada verticalmente além da metade do limite de deformação. | Motivo: Evita que uma parte do corpo se desconecte das articulações vizinhas.
- **LIMITE_INTENSIDADE** (4. Limites de intensidade global e por máscara): Restringe o multiplicador de intensidade ao intervalo 0.0 a 1.5 (0% a 150%). | Motivo: Garante que 0% preserve a imagem original e evita amplificação descontrolada.
- **LIMITE_INTERPOLACAO** (5. Limites e seleção do método de interpolação): Impede o uso de métodos inexistentes fora de ['bilinear', 'bicubica']. | Motivo: Outros métodos não padronizados quebrariam o remapeamento no Android/OpenCV.
- **LIMITE_ALTERACAO_POR_REGIAO** (6. Limites específicos de alteração por grupo anatômico): Aplica tetos individuais por região (ex.: rosto e mãos mais suaves que tronco/coxas). | Motivo: Regiões delicadas como rosto, joelhos e mãos ficam artificiais se deformadas como o tronco.
- **PROTECAO_REGIOES_BLOQUEADAS** (7. Proteção absoluta de regiões bloqueadas e áreas não mascaradas): Impede qualquer alteração de pixels dentro de máscaras com bloqueada=True ou fora das máscaras pintadas. | Motivo: Regra obrigatória de segurança do aplicativo para proteger rosto, fundo e partes travadas.
- **PREVENCAO_DEFORMACOES_EXCESSIVAS** (8. Prevenção de deformações excessivas e dobra de malha): Garante que os pesos de transformação permaneçam no intervalo [0, 1] sem inversão espacial. | Motivo: Múltiplas máscaras sobrepostas poderiam somar deslocamentos opostos e inverter pixels.
- **VALIDACAO_MASCARAS** (9. Validação estrutural e numérica das máscaras): Impede máscaras sem dicionário válido ou com coordenadas/raios NaN ou negativos. | Motivo: Dados corrompidos nas máscaras provocariam falha matemática durante a varredura de pixels.
- **VALIDACAO_ARTICULACOES** (10. Validação das articulações e pontos anatômicos): Descarta pontos excluídos e corrige coordenadas fora do intervalo normalizado [0.0, 1.0]. | Motivo: Evita que uma articulação arrastada para fora da tela jogue o centro de escala para o infinito.
- **VALIDACAO_PARAMETROS_IDADE** (11. Validação da faixa de idade e parâmetros por perfil): Impede processamento de idades fora de 1 a 60 anos ou perfis sem dicionário de regiões. | Motivo: Cada uma das 60 idades possui seu próprio perfil independente.
- **VALIDACAO_RESOLUCAO** (12. Validação de resolução mínima e máxima em CPU): Bloqueia imagens menores que resolucao_minima_lado ou maiores que resolucao_maxima_lado_cpu. | Motivo: Protege a memória RAM do smartphone contra fechamento inesperado (Out Of Memory).
- **VERIFICACAO_DADOS_INVALIDOS** (13. Verificação de tipos de dados e valores numéricos inválidos): Recusa matrizes vazias, formatos não suportados ou parâmetros não numéricos (NaN/Inf). | Motivo: Previne travamentos silenciosos e garante mensagem clara no Relatório de Erros.
- **TRATAMENTO_REGIOES_INSUFICIENTES** (14. Tratamento de regiões sem informações suficientes): Quando nenhuma máscara editável é fornecida ou o grupo não existe no perfil, preserva a foto original. | Motivo: Evita deformar a imagem inteira às cegas quando o usuário não pintou uma área válida.
- **LIMITACAO_BIOLOGICA_ALGORITMO** (15. Restrição técnica: sem síntese biológica ou IA generativa): Não cria rugas, barba, cabelo novo ou detalhes biológicos inexistentes na fotografia. | Motivo: Operação offline em CPU utiliza apenas geometria e interpolação sobre pixels existentes.
- **REGRAS_SEGURANCA_PROCESSAMENTO** (16. Regras gerais de integridade e auditoria do processamento): Proíbe ocultar erros ou simular operações não executadas nos relatórios. | Motivo: Garante transparência total para o usuário acompanhar exatamente o que a CPU executou.

## 5. Dependências (`requirements.txt`)
```
# ==============================================================================
# Nome do arquivo: requirements.txt
# Caminho: /requirements.txt
# Finalidade: Listar todas as bibliotecas Python reais necessárias para executar
#             o aplicativo STUDIO ANDROID CPU no Android (via Buildozer/p4a)
#             e em ambiente Python/Linux local, separando núcleo obrigatório,
#             bibliotecas locais de visão/imagem e runtimes opcionais de IA.
# O que ele controla: Versões e receitas de dependências Python 100% offline.
# Quais partes utilizam: Buildozer (compilação APK), Gerenciador de Bibliotecas.
# ==============================================================================

# --- NÚCLEO COMPATÍVEL COM ANDROID APK (BUILDOZER / PYTHON-FOR-ANDROID) E DESKTOP ---
# Framework de interface gráfica multiplataforma compatível com Android (Kivy)
kivy==2.3.0

# Abertura (EXIF), conversão RGB, preservação de qualidade e salvamento de fotografias
pillow==9.4.0

# Processamento matemático de matrizes de pixels, máscaras e coordenadas em CPU
# Mantido na série 1.24.x no ambiente Linux por compatibilidade ABI com SciPy/scikit-image
numpy==1.24.2

# Máscaras, cv2.remap, YCbCr, Sobel, filtro bilateral e inpainting TELEA
# Observação Android: no buildozer.spec utiliza-se a receita oficial "opencv"
opencv-python-headless==4.9.0.80

# --- BIBLIOTECAS GRATUITAS LOCAIS (ATIVAS NO AMBIENTE PYTHON CPU; FALLBACK NO APK BASE) ---
# Interpolação spline cúbica (map_coordinates) e suavização gaussiana de campos
scipy==1.10.1

# Realce de nitidez (unsharp_mask), denoising, Sobel e métrica estrutural SSIM
scikit-image==0.19.3

# Detecção local offline (modelos .tflite embutidos): FaceMesh 478 pts, Pose 33 marcos, Mãos 21 pts
# Observação Android: o wheel PyPI desktop do MediaPipe não compila direto via p4a;
# no APK Android utiliza-se tflite-runtime com pesos em models/local_ai/ ou MediaPipe Android AAR.
mediapipe==0.10.14

# --- OPCIONAIS PARA MODELOS NEURAIS COMPACTOS ADICIONAIS EM CPU ---
# Para modelos externos colocados em models/local_ai/ (sem downloads em tempo de execução):
# onnxruntime==1.19.2
# tflite-runtime==2.14.0
```

## 6. Instruções para Testar e Aplicar Alterações
1. Editar qualquer módulo pela Central de Personalização ou configurar módulos em Configurações -> MOTORES DE TRANSFORMAÇÃO.
2. Executar a validação sintática (`ast.parse` + `py_compile`) e os testes unitários (`python3 -m unittest discover -s tests -v`).
3. Criar backup automático antes de aplicar (o sistema faz isso automaticamente).
4. Aplicar a versão aprovada e recarregar o módulo ou reiniciar o aplicativo.
5. Alterações em `requirements.txt`, `buildozer.spec` ou bibliotecas nativas exigem nova compilação do APK.

## 7. Limitações Conhecidas e Avaliação Honesta de IA Local
- Algoritmos matemáticos locais ajustam proporções, atenuam rugas por separação de frequências, uniformizam pele preservando poros e tratam pigmentação/definição capilar sobre os pixels existentes.
- Regiões sem resolução mínima (lado < 6 px) ou baixo contraste têm a reconstrução de detalhes recusada honestamente sem inventar traços falsos.
- Modelos generativos de difusão/VAE não rodam de forma viável em CPU de celular; `engine/local_ai_bridge.py` suporta apenas modelos compactos ONNX/TFLite quando empacotados e nunca simula IA.
- Nenhuma fotografia pessoal, senha ou token é incluída neste pacote ZIP.