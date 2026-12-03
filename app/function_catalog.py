# ==============================================================================
# Nome do arquivo: function_catalog.py
# Caminho: /app/function_catalog.py
# Finalidade: Catalogar por CATEGORIA, NOME e FINALIDADE absolutamente todas
#             as funções, classes, métodos, constantes, regras e interfaces reais
#             do STUDIO ANDROID CPU, extrair seus códigos-fonte verdadeiros em
#             tempo real, validar/salvar edições diretamente nos arquivos reais
#             e confirmar o carregamento após reinicialização do aplicativo.
# O que ele controla:
#   - Categorias A..K com todas as funções solicitadas + auditoria AST/TS completa
#   - Extração exata do código real (por função/bloco e por arquivo completo)
#   - Verificação real de dependências Python ausentes (sem simular execução)
#   - Gravação segura com backup automático + manifesto de reinicialização
# Quais partes utilizam: app/customization_center.py, app/bridge_cli.py, server.ts.
# Bibliotecas utilizadas: ast, glob, hashlib, importlib, json, os, py_compile,
#                         re, subprocess, sys, tempfile, textwrap, time, typing.
# ==============================================================================

import ast
import glob
import hashlib
import importlib.util
import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from app.backup_manager import GerenciadorBackups


CATEGORIAS_ORDEM: List[Tuple[str, str, str]] = [
    ("A", "A. MOTOR PRINCIPAL DE GERAÇÃO", "Controlador do pipeline, executor geométrico, deformação, interpolação e proteção."),
    ("B", "B. INTELIGÊNCIA ARTIFICIAL E RECONHECIMENTO AUTOMÁTICO", "MediaPipe Holistic/Pose/FaceMesh/Hands, postura, subpostura e IA local."),
    ("C", "C. SISTEMA AUTOMÁTICO DE MÁSCARAS", "Geração automática das 53+ máscaras em 4 camadas, separação, contornos e validação."),
    ("D", "D. ESQUELETO, ARTICULAÇÕES E ANATOMIA", "19 articulações, conexões do esqueleto, precisão, exclusão e restauração."),
    ("E", "E. TRANSFORMAÇÃO POR IDADE", "Perfis independentes de 1 a 60 anos, 15 grupos anatômicos e interpolação entre idades."),
    ("F", "F. ROSTO, PELE E CABELO", "Rejuvenescimento/envelhecimento facial, textura de pele, poros, cabelo e qualidade facial."),
    ("G", "G. PROCESSAMENTO E QUALIDADE DE IMAGEM", "Pillow, OpenCV, NumPy, SciPy, scikit-image, SSIM e preservação de resolução."),
    ("H", "H. RESTRIÇÕES E REGRAS DE PROCESSAMENTO", "As 16 restrições centralizadas, proteção absoluta e regras anti-alucinação."),
    ("I", "I. CONFIGURAÇÕES DO PROCESSAMENTO", "Parâmetros dos motores, memória RAM, CPU, modelos locais, requirements e Buildozer."),
    ("J", "J. RELATÓRIOS, HISTÓRICO E VERSÕES", "Relatório técnico/erros, histórico, diff, backups, restauração e exportação ZIP."),
    ("K", "K. INTERFACE E FUNCIONAMENTO DO APLICATIVO", "Telas, importação, canvas, notificações, ponte CLI/HTTP e Central de Personalização."),
]

TITULO_POR_CATEGORIA: Dict[str, str] = {cid: tit for cid, tit, _ in CATEGORIAS_ORDEM}

MODULOS_STDLIB: Set[str] = set(getattr(sys, "stdlib_module_names", set())) | {
    "ast", "base64", "copy", "dataclasses", "difflib", "glob", "hashlib",
    "importlib", "io", "json", "math", "os", "py_compile", "re", "shutil",
    "subprocess", "sys", "tempfile", "textwrap", "time", "tracemalloc",
    "traceback", "typing", "unittest", "uuid", "zipfile",
}


def _spec(
    item_id: str,
    cat: str,
    nome: str,
    finalidade: str,
    caminho: Optional[str],
    simbolo: Optional[str],
    tipo: str,
    modo_execucao: str = "executavel_local",
    obs: str = "Executável diretamente no motor Python local (CPU).",
    marcadores: Optional[Tuple[str, str]] = None,
    dependencias: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "id": item_id,
        "categoria_id": cat,
        "categoria_titulo": TITULO_POR_CATEGORIA[cat],
        "nome": nome,
        "finalidade": finalidade,
        "caminho_relativo": caminho,
        "arquivo_nome": os.path.basename(caminho) if caminho else None,
        "simbolo_real": simbolo,
        "tipo_codigo": tipo,
        "modo_execucao": modo_execucao,
        "observacao_execucao": obs,
        "marcadores": marcadores,
        "dependencias_declaradas": dependencias or [],
    }


# Definição completa e fiel das categorias A..K solicitadas
CATALOGO_CURADO: List[Dict[str, Any]] = [
    # ==========================================================================
    # A. MOTOR PRINCIPAL DE GERAÇÃO (1..12)
    # ==========================================================================
    _spec("A.1", "A", "Motor principal de geração de imagens", "Orquestrador completo em 15 etapas que recebe foto, idades, máscaras/juntas e entrega imagem processada e relatórios.", "engine/age_engine.py", "generate_age_image", "funcao_python"),
    _spec("A.2", "A", "Controlador de processamento por idade", "Carrega e valida os perfis independentes de 1 a 60 anos para guiar o motor.", "engine/age_engine.py", "carregar_perfil_idade", "funcao_python"),
    _spec("A.3", "A", "Executor de cálculos geométricos", "Executa transformação geométrica inversa em CPU por região, respeitando limites de deformação e áreas bloqueadas.", "engine/age_model.py", "AgeModelExecutor.executar_transformacao_geometrica", "funcao_python"),
    _spec("A.4", "A", "Sistema de transformação de idade", "Calcula razão proporcional relativa entre idade de origem e idade desejada (crescimento ou rejuvenescimento).", "engine/age_engine.py", "_calcular_perfil_relativo_idade", "funcao_python"),
    _spec("A.5", "A", "Sistema de transformação de proporções", "Aplica ajustes de proporções corporais por grupo anatômico ancorado em postura e juntas.", "engine/body_proportions.py", "executar_motor_proporcoes_corporais", "funcao_python"),
    _spec("A.6", "A", "Sistema de deformação corporal", "Constrói campo vetorial de deslocamento inverso para tronco, ombros, quadris e membros com curva Hermite.", "engine/body_proportions.py", "executar_motor_proporcoes_corporais", "funcao_python"),
    _spec("A.7", "A", "Sistema de deformação facial", "Executa remapeamento e ajustes geométricos/frequenciais na região facial preservando expressão e contorno.", "engine/facial_rejuvenation.py", "executar_rejuvenescimento_facial", "funcao_python"),
    _spec("A.8", "A", "Sistema de interpolação de imagens", "Realiza amostragem bilinear/bicúbica contínua (SciPy/OpenCV/NumPy) evitando serrilhado durante remapeamentos.", "engine/age_model.py", "interpolar_bilinear_grade", "funcao_python"),
    _spec("A.9", "A", "Sistema de reconstrução de regiões", "Coordena o reparo conservador de pequenas imperfeições e detalhes visuais baseados exclusivamente em pixels reais.", "engine/skin_reconstruction.py", "reconstruir_pequenas_manchas_locais", "funcao_python"),
    _spec("A.10", "A", "Sistema de preservação da identidade visual", "Calcula métricas de preservação estrutural, poros e similaridade entre imagem original e processada.", "engine/quality_evaluator.py", "avaliar_qualidade_transformacao", "funcao_python"),
    _spec("A.11", "A", "Sistema de proteção das regiões não editadas", "Calcula peso nulo sobre máscaras bloqueadas e áreas não selecionadas para impedir alteração indevida de pixels.", "engine/age_model.py", "calcular_peso_protecao_pixel", "funcao_python"),
    _spec("A.12", "A", "Sistema de integração entre os motores", "Carrega configurações dos módulos e mescla parâmetros globais com o perfil da idade selecionada.", "engine/age_engine.py", "_carregar_config_motores_ativa", "funcao_python"),
    _spec("A.13", "A", "Perfis oficiais de CPU Android", "Define os 3 perfis de desempenho/memória (rapido_cpu, equilibrado_cpu, alta_fidelidade_cpu).", "engine/age_model.py", "PERFIS_CPU_ANDROID", "constante_python"),
    _spec("A.14", "A", "Sistema de eixos ósseos corporais locais", "Extrai vetor longitudinal e transversal (Junta A -> Junta B) para deformar membros alinhados à postura real.", "engine/body_proportions.py", "extrair_segmentos_osseos_corporais", "funcao_python"),
    _spec("A.15", "A", "Isolamento corporal de fundo e roupas", "Separa pessoa vs fundo externo e bordas rígidas de roupa para evitar arrastar cenário ao ajustar o corpo.", "engine/body_proportions.py", "construir_mapa_isolamento_fundo_corporal", "funcao_python"),

    # ==========================================================================
    # B. INTELIGÊNCIA ARTIFICIAL E RECONHECIMENTO AUTOMÁTICO (1..20)
    # ==========================================================================
    _spec("B.1", "B", "Reconhecimento automático de pessoas", "Detecta todas as pessoas presentes na fotografia com FaceDetection e Pose em recortes.", "engine/vision_mediapipe.py", "_detectar_multiplas_pessoas", "funcao_python"),
    _spec("B.2", "B", "Identificação automática do corpo inteiro", "Analisa a imagem via MediaPipe Holistic em CPU extraindo silhueta, esqueleto, músculos, mãos e rosto.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "funcao_python"),
    _spec("B.3", "B", "Identificação da cabeça e do rosto", "Extrai malha facial de até 478 pontos (com recorte automático da cabeça quando necessário) e define cabeça/crânio.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# 6. Malha Facial (478 marcos", "pontos_faciais = {")),
    _spec("B.4", "B", "Identificação dos membros superiores", "Localiza ombros, braços, cotovelos, antebraços e punhos usando marcos 11..16 do Pose.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# Membros superiores (ombro -> cotovelo", "_registrar_regiao_ausente(\"antebraco_direito\"")),
    _spec("B.5", "B", "Identificação dos membros inferiores", "Localiza quadris, coxas, joelhos, pernas e tornozelos usando marcos 23..28 do Pose.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# Membros inferiores (quadril -> joelho", "_registrar_regiao_ausente(\"perna_direita\"")),
    _spec("B.6", "B", "Identificação das mãos e dos dedos", "Extrai 21 marcos por mão via HandLandmarker ou aproximação conservadora via Pose.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# 7. Mãos e dedos (21 marcos por mão)", "\"Mão e dedos não identificados")),
    _spec("B.7", "B", "Identificação dos pés", "Identifica pés esquerdo e direito a partir dos marcos de tornozelo, calcanhar e ponta do pé (27..32).", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("pts_pe_e = [p[:2] for p in", "_registrar_regiao_ausente(\"pe_direito\"")),
    _spec("B.8", "B", "Reconhecimento de articulações", "Converte os 33 marcos do MediaPipe Pose nas 19 articulações anatômicas oficiais do aplicativo.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# 3. Extração dos 33 marcos do Pose", "if ombros_mid and quadris_mid:")),
    _spec("B.9", "B", "Reconhecimento de pontos anatômicos", "Registra pontos identificados com confiança e documenta exatamente os ausentes ou fora do quadro.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("def _registrar_articulacao(", "def _registrar_regiao_ausente(")),
    _spec("B.10", "B", "Identificação de regiões musculares visíveis", "Gera automaticamente até 21 regiões musculares externas conforme a visibilidade da vista.", "engine/vision_mediapipe.py", "_gerar_regioes_musculares_externas", "funcao_python"),
    _spec("B.11", "B", "Reconhecimento de regiões corporais", "Delimita tronco, região torácica, abdominal, pelve, ombros e quadris usando marcos e segmentação.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# Tronco, tórax, abdômen, pelve e quadris", "quad_d[2], \"mediapipe_pose\")")),
    _spec("B.12", "B", "Identificação de postura e posição corporal", "Classifica enquadramento (corpo_inteiro/parcial) e postura (frente, costas, perfil_esquerdo/direito, sentada, etc.).", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# 4. Classificação postural", "observacoes_postura.append(\"Pessoa orientada de costas")),
    _spec("B.13", "B", "Reconhecimento de pessoas de frente", "Detecta vista anterior e libera regiões anteriores (peitoral, abdômen, bíceps, rosto) sem inventar costas.", "engine/vision_mediapipe.py", "_gerar_regioes_musculares_externas", "trecho_python", marcadores=("if ve_anterior:", "add_aus(\"abdominal_inferior\"")),
    _spec("B.14", "B", "Reconhecimento de pessoas de costas", "Identifica orientação posterior pelos ombros invertidos no eixo X + nariz atrás das orelhas no eixo Z.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# Verifica orientação frente vs costas", "observacoes_postura.append(\"Pessoa orientada de costas para a câmera")),
    _spec("B.15", "B", "Reconhecimento de pessoas de perfil", "Calcula razão largura dos ombros/tronco e distingue perfil_esquerdo vs perfil_direito pela profundidade Z.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("elif razao_largura < 0.36:", "else \"Perfil anatômico direito")),
    _spec("B.16", "B", "Identificação de regiões ocultas", "Valida enquadramento [0.005..0.995] e confiança mínima antes de aceitar qualquer ponto.", "engine/vision_mediapipe.py", "_ponto_no_enquadramento", "funcao_python"),
    _spec("B.17", "B", "Avaliação da confiança das identificações", "Calcula confiança média das articulações e resumo completo das 4 camadas detectadas.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("confs_ativas = [v[\"confianca\"]", "return {")),
    _spec("B.18", "B", "Integração com MediaPipe", "Inspeciona disponibilidade do pacote mediapipe e dos modelos .tflite offline embutidos.", "engine/vision_mediapipe.py", "diagnosticar_mediapipe_local", "funcao_python"),
    _spec("B.19", "B", "Gerenciamento dos modelos locais de IA", "Audita runtimes neurais e arquivos de pesos .onnx/.tflite presentes em models/local_ai/.", "engine/local_ai_bridge.py", "inspecionar_capacidade_ia_local", "funcao_python"),
    _spec("B.20", "B", "Integração com ONNX Runtime e TensorFlow Lite", "Executa inferência neural local via ONNX Runtime / TFLite quando runtime e pesos existem (sem simular IA).", "engine/local_ai_bridge.py", "executar_inferencia_ia_local_se_disponivel", "funcao_python", modo_execucao="parcial_dependencia_opcional", obs="Executável se runtime (onnxruntime/tflite_runtime) e arquivo em models/local_ai/ estiverem instalados; MediaPipe já utiliza seus .tflite nativamente."),
    _spec("B.21", "B", "Extração de âncoras faciais dos 478 marcos", "Calcula âncoras normalizadas de testa, olheiras, pés de galinha, zigomático, nasolabial, mandíbula, queixo, pescoço e identidade fixa a partir da malha FaceMesh.", "engine/vision_mediapipe.py", "extrair_ancoras_478_norm", "funcao_python"),
    _spec("B.22", "B", "Segmentação multiclasse TFLite (6 classes)", "Executa selfie_multiclass_256x256.tflite ou hair_segmenter.tflite exclusivamente quando runtime TFLite e pesos existem.", "engine/local_ai_bridge.py", "executar_segmentacao_multiclasse_tflite", "funcao_python", modo_execucao="parcial_dependencia_opcional", obs="Executável quando tflite_runtime/ai_edge_litert e o arquivo .tflite existem em models/local_ai/."),
    _spec("B.23", "B", "Restauração neural ONNX por blocos (tiles)", "Executa realesr-general-x4v3.onnx ou GFPGANv1.4.onnx em recortes 128-256 px quando onnxruntime e pesos existem.", "engine/local_ai_bridge.py", "executar_restauracao_onnx_por_blocos", "funcao_python", modo_execucao="parcial_dependencia_opcional", obs="Executável por blocos apenas quando onnxruntime e arquivo .onnx existem em models/local_ai/."),

    # ==========================================================================
    # C. SISTEMA AUTOMÁTICO DE MÁSCARAS (1..25)
    # ==========================================================================
    _spec("C.1", "C", "Gerador automático de máscaras", "Converte as detecções automáticas do MediaPipe em máscaras completas prontas para o motor (preservando bloqueios).", "engine/age_engine.py", "_construir_mascaras_e_articulacoes_mediapipe", "funcao_python"),
    _spec("C.2", "C", "Máscara geral do corpo", "Extrai contorno poligonal da pessoa e máscara corporal a partir da segmentação SelfieSegmentation.", "engine/vision_mediapipe.py", "_extrair_contorno_e_silhueta", "funcao_python"),
    _spec("C.3", "C", "Máscara da cabeça", "Gera automaticamente as máscaras de cabeça e crânio com base em marcos faciais/pose e pescoço.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# 5. Criação automática das máscaras regionais", "num_passos=3,")),
    _spec("C.4", "C", "Máscara facial", "Segmenta sub-regiões faciais (olhos, nariz, lábios, testa, bochechas, queixo) e aplica caixas do FaceMesh.", "engine/segmentation.py", "segmentar_subregioes_faciais", "funcao_python"),
    _spec("C.5", "C", "Máscara do pescoço", "Cria máscara segmentada ao longo do eixo entre base da cabeça e ponto central do pescoço.", "engine/vision_mediapipe.py", "_criar_mascara_segmento", "funcao_python"),
    _spec("C.6", "C", "Máscaras dos ombros", "Gera máscaras esquerda, direita e região deltoide muscular sobre os ombros detectados.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("if omb_e:", "quad_d[2], \"mediapipe_pose\")")),
    _spec("C.7", "C", "Máscaras dos braços", "Gera máscaras esquerda/direita dos braços e regiões musculares de bíceps/tríceps.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("if omb_e and cot_e:", "_registrar_regiao_ausente(\"braco_direito\"")),
    _spec("C.8", "C", "Máscaras dos antebraços", "Gera máscaras esquerda/direita dos antebraços entre cotovelos e punhos.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("if cot_e and pun_e:", "_registrar_regiao_ausente(\"antebraco_direito\"")),
    _spec("C.9", "C", "Máscaras das mãos", "Gera máscaras das mãos esquerda e direita usando os 21 pontos por mão ou extremidades do Pose.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("for chave_mao, hand_raw", "\"Mão e dedos não identificados")),
    _spec("C.10", "C", "Máscara do tronco", "Delimita tronco completo, região torácica, abdominal e pelve entre ombros e quadris.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("if omb_e and omb_d and quad_e and quad_d:", "_registrar_regiao_ausente(\"tronco\"")),
    _spec("C.11", "C", "Máscara do peitoral externo", "Cria automaticamente a máscara muscular do peitoral externo em vistas anteriores.", "engine/vision_mediapipe.py", "_gerar_regioes_musculares_externas", "trecho_python", marcadores=("if ve_anterior:", "add_aus(\"peitoral_externa\"")),
    _spec("C.12", "C", "Máscara do abdômen", "Cria máscaras musculares abdominal superior, inferior e lateral do tronco.", "engine/vision_mediapipe.py", "_gerar_regioes_musculares_externas", "trecho_python", marcadores=("musc[\"abdominal_superior\"]", "musc[\"lateral_tronco\"]")),
    _spec("C.13", "C", "Máscara das costas", "Cria máscaras dorsal superior, dorsal inferior e lombar somente quando a vista posterior está visível.", "engine/vision_mediapipe.py", "_gerar_regioes_musculares_externas", "trecho_python", marcadores=("if ve_posterior:", "add_aus(\"lombar\"")),
    _spec("C.14", "C", "Máscaras dos quadris", "Cria máscaras de quadril esquerdo/direito, região dos quadris e glútea externa esquerda/direita.", "engine/vision_mediapipe.py", "_gerar_regioes_musculares_externas", "trecho_python", marcadores=("# Quadris e Região glútea externa", "add_aus(\"glutea_externa_direita\"")),
    _spec("C.15", "C", "Máscaras das coxas", "Gera máscaras de coxa esquerda/direita e divisões musculares (anteriores, posteriores, laterais).", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("if quad_e and joe_e:", "_registrar_regiao_ausente(\"coxa_direita\"")),
    _spec("C.16", "C", "Máscaras dos joelhos", "Gera máscaras individuais de joelho esquerdo/direito e região articular/muscular dos joelhos.", "engine/vision_mediapipe.py", "_gerar_regioes_musculares_externas", "trecho_python", marcadores=("pts_j = [p for p in (joe_e, joe_d)", "add_aus(\"regiao_joelhos\"")),
    _spec("C.17", "C", "Máscaras das pernas", "Gera máscaras segmentadas das pernas esquerda/direita e regiões anterior/posterior.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("if joe_e and tor_e:", "_registrar_regiao_ausente(\"perna_direita\"")),
    _spec("C.18", "C", "Máscaras das panturrilhas", "Gera máscara muscular das panturrilhas em vistas posteriores/laterais ou registra indisponibilidade frontal.", "engine/vision_mediapipe.py", "_gerar_regioes_musculares_externas", "trecho_python", marcadores=("if ve_posterior or eh_lateral_ou_obliqua:", "add_aus(\"pernas_posteriores\"")),
    _spec("C.19", "C", "Máscaras dos tornozelos", "Gera máscaras individuais de tornozelo esquerdo e direito sobre os marcos 27 e 28 do Pose.", "models/anatomical_definitions.py", "REGIOES_ESQUELETO_MEMBROS", "constante_python"),
    _spec("C.20", "C", "Máscaras dos pés", "Gera máscaras individuais dos pés esquerdo e direito sobre calcanhar/ponta do pé.", "models/anatomical_definitions.py", "REGIOES_ESQUELETO_MEMBROS", "constante_python"),
    _spec("C.21", "C", "Sistema de separação entre regiões", "Calcula matriz normalizada de pesos independentes por região respeitando bloqueios e sobreposição.", "engine/segmentation.py", "construir_mapa_peso_mascaras", "funcao_python"),
    _spec("C.22", "C", "Sistema de refinamento dos contornos", "Estima largura real do membro na segmentação e suaviza transições entre regiões editadas e fundo.", "engine/vision_mediapipe.py", "_estimar_largura_segmento", "funcao_python"),
    _spec("C.23", "C", "Sistema de transparência e visualização", "Controla visibilidade, camadas, opacidade, modo colorido/contorno/sobreposto e pintura opcional no canvas.", "app/masks_manager.py", "ConfiguracaoMascara", "classe_python"),
    _spec("C.24", "C", "Sistema de correção manual", "Gerencia pincéis de adição/remoção, reposicionamento, bloqueio e pilha desfazer/refazer opcional das máscaras.", "app/masks_manager.py", "GerenciadorMascaras", "classe_python"),
    _spec("C.25", "C", "Sistema de validação das máscaras", "Filtra máscaras ativas, protege áreas bloqueadas e garante parâmetros de segurança antes do motor.", "engine/age_model.py", "validar_e_filtrar_mascaras", "funcao_python"),
    _spec("C.26", "C", "Mapas espaciais de zonas faciais por marcos", "Gera pesos contínuos de testa/glabela, periorbital, bochechas, sulco nasolabial, mandíbula/queixo, pescoço e núcleo ocular/nasal/labial protegido.", "engine/segmentation.py", "extrair_zonas_e_ancoras_faciais", "funcao_python"),
    _spec("C.27", "C", "Pipeline automático de seleção corporal (Camadas A–G)", "Orquestra pré-processamento EXIF/CLAHE, fusão multi-candidato, matting, limpeza morfológica, esqueleto e atribuição pixel->osso.", "engine/body_selection.py", "selecionar_corpo_automatico", "funcao_python"),
    _spec("C.28", "C", "Geração de trimap para matting corporal", "Erode primeiro plano (7 px) e dilata fundo (9 px) marcando a zona incerta para GrabCut e PyMatting.", "engine/matting_refine.py", "gerar_trimap_selecao", "funcao_python"),
    _spec("C.29", "C", "Refinamento de borda por GrabCut CPU", "Executa cv2.grabCut com GC_INIT_WITH_MASK (5 iterações) ou contraste cromático em fallback puro.", "engine/matting_refine.py", "refinar_borda_grabcut", "funcao_python"),
    _spec("C.30", "C", "Refinamento alfa fino (PyMatting / Guided Filter)", "Estima alfa contínuo em cabelo e roupa solta usando PyMatting ou Guided/Bilateral Filter em CPU.", "engine/matting_refine.py", "refinar_alfa_matte", "funcao_python", modo_execucao="parcial_dependencia_opcional", obs="Usa PyMatting quando instalado ou Guided/Bilateral Filter OpenCV/Python puro como fallback."),
    _spec("C.31", "C", "Segmentação local U2Net-human/Silueta CPU", "Executa rembg ou onnxruntime CPU exclusivamente com pesos locais em models/local_ai/ (sem downloads).", "engine/matting_refine.py", "executar_rembg_u2net_cpu", "funcao_python", modo_execucao="parcial_dependencia_opcional", obs="Executável quando rembg/onnxruntime e u2net_human_seg.onnx ou silueta.onnx estão presentes localmente."),
    _spec("C.32", "C", "Refinamento regional interativo por pincel", "Recorta caixa ao redor dos traços 'É corpo'/'É fundo' e refina localmente via GrabCut.", "engine/matting_refine.py", "refinar_regiao_grabcut", "funcao_python"),
    _spec("C.33", "C", "Gerenciador de máscara manual e persistência por foto", "Controla polígono de pontos ilimitados, histórico desfazer/refazer, validação sem auto-interseção e JSON por hash SHA-256.", "app/body_mask_manager.py", "GerenciadorSelecaoCorpo", "classe_python"),
    _spec("C.34", "C", "Validação geométrica do polígono de seleção", "Garante >=3 vértices, área >1% e ausência de auto-interseção (Shapely ou teste exato de segmentos 2D).", "app/body_mask_manager.py", "validar_poligono_selecao", "funcao_python"),
    _spec("C.35", "C", "Rasterização poligonal com suavização de borda (0–12 px)", "Converte contorno poligonal normalizado em mapa alfa contínuo [0..1] para isolar o motor de deformação.", "app/body_mask_manager.py", "rasterizar_poligono_para_mascara", "funcao_python"),
    _spec("C.36", "C", "Persistência de seleção corporal por hash SHA-256", "Salva e carrega seleção completa (contorno, juntas, partes) em storage/body_selections/<hash>.json.", "app/body_mask_manager.py", "salvar_selecao_foto", "funcao_python"),

    # ==========================================================================
    # D. ESQUELETO, ARTICULAÇÕES E ANATOMIA (1..17)
    # ==========================================================================
    _spec("D.1", "D", "Gerador automático de esqueleto", "Constrói conexões anatômicas somente entre articulações realmente detectadas na fotografia.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# Conexões do esqueleto somente entre", "esqueleto_conexoes.append(")),
    _spec("D.2", "D", "Posicionamento da cabeça", "Posiciona centro_cabeca e base_cabeca combinando marcos do Pose e ponto do queixo no FaceMesh.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# Cabeça (nariz 0", "Cabeça fora do quadro")),
    _spec("D.3", "D", "Posicionamento do pescoço", "Calcula ponto intermediário entre linha dos ombros e base da cabeça.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# Pescoço e Base da cabeça", "Base da cabeça requer marcos")),
    _spec("D.4", "D", "Posicionamento dos ombros", "Posiciona ombro_esquerdo e ombro_direito com checagem de confiança dos marcos 11 e 12.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# Ombros", "motivo_pt(12, \"Ombro direito\")")),
    _spec("D.5", "D", "Posicionamento dos cotovelos", "Posiciona cotovelo_esquerdo e cotovelo_direito pelos marcos 13 e 14.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# Braços e pernas articulares", "motivo_pt(14, \"Cotovelo direito\")")),
    _spec("D.6", "D", "Posicionamento dos punhos", "Posiciona punho_esquerdo e punho_direito pelos marcos 15 e 16.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("_registrar_articulacao(\"punho_esquerdo\"", "motivo_pt(16, \"Punho direito\")")),
    _spec("D.7", "D", "Posicionamento do tórax", "Posiciona centro_torax, centro_tronco, regiao_abdominal e pelve ao longo do eixo ombros-quadris.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# Tronco intermediário (tórax", "ombros ou quadris ausentes")),
    _spec("D.8", "D", "Posicionamento dos quadris", "Posiciona quadril_esquerdo e quadril_direito pelos marcos 23 e 24.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("_registrar_articulacao(\"quadril_esquerdo\"", "motivo_pt(24, \"Quadril direito\")")),
    _spec("D.9", "D", "Posicionamento dos joelhos", "Posiciona joelho_esquerdo e joelho_direito pelos marcos 25 e 26.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("_registrar_articulacao(\"joelho_esquerdo\"", "motivo_pt(26, \"Joelho direito\")")),
    _spec("D.10", "D", "Posicionamento dos tornozelos", "Posiciona tornozelo_esquerdo e tornozelo_direito pelos marcos 27 e 28.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("_registrar_articulacao(\"tornozelo_esquerdo\"", "motivo_pt(28, \"Tornozelo / Pé direito\")")),
    _spec("D.11", "D", "Posicionamento das mãos", "Posiciona e delimita as regiões das mãos com 21 pontos por mão via MediaPipe Hands/Holistic.", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", marcadores=("# 7. Mãos e dedos", "\"Mão e dedos não identificados")),
    _spec("D.12", "D", "Posicionamento dos pés", "Posiciona caixas dos pés esquerdo/direito pelos marcos 27..32 (nas 19 articulações oficiais, o ponto ancora em Tornozelo/Pé).", "engine/vision_mediapipe.py", "detectar_anatomia_local", "trecho_python", obs="Implementado para máscaras pe_esquerdo/pe_direito; nas 19 articulações o ponto é compartilhado com tornozelo_esquerdo/direito.", marcadores=("pts_pe_e = [p[:2] for p in", "_registrar_regiao_ausente(\"pe_direito\"")),
    _spec("D.13", "D", "Sistema de conexões entre articulações", "Lista oficial de arestas do esqueleto ligando cabeça, tronco, braços e pernas.", "engine/vision_mediapipe.py", "ESQUELETO_CONEXOES_OFICIAIS", "constante_python"),
    _spec("D.14", "D", "Sistema de tolerância anatômica", "Controla precisão fina (0.1..1.0), bloqueio e movimentação amortecida das articulações.", "app/joints_manager.py", "GerenciadorArticulacoes.reposicionar_ponto", "funcao_python"),
    _spec("D.15", "D", "Sistema de exclusão temporária de pontos", "Marca um ponto articular como excluído temporariamente sem apagar sua definição oficial.", "app/joints_manager.py", "GerenciadorArticulacoes.excluir_ponto", "funcao_python"),
    _spec("D.16", "D", "Sistema de restauração dos pontos", "Restaura os 19 pontos anatômicos originais definidos em anatomical_definitions.py.", "app/joints_manager.py", "GerenciadorArticulacoes.carregar_padroes", "funcao_python"),
    _spec("D.17", "D", "Sistema de validação anatômica", "Valida e filtra apenas articulações ativas dentro das coordenadas [0..1] para o motor.", "engine/age_model.py", "validar_e_filtrar_articulacoes", "funcao_python"),
    _spec("D.18", "D", "Mapa oficial de ossos anatômicos", "Mapeamento completo das regiões corporais e musculares para pares (Junta A, Junta B) do esqueleto.", "engine/body_proportions.py", "MAPA_OSSOS_CORPORAIS_OFICIAIS", "constante_python"),
    _spec("D.19", "D", "Detecção MoveNet SinglePose Thunder offline", "Executa movenet_singlepose_thunder.tflite localmente quando runtime TFLite e pesos existem.", "engine/skeleton_fusion.py", "executar_pose_movenet_tflite", "funcao_python", modo_execucao="parcial_dependencia_opcional", obs="Executável quando tflite_runtime/ai_edge_litert e movenet_singlepose_thunder.tflite estão presentes localmente."),
    _spec("D.20", "D", "Detecção automática de vista posterior (costas)", "Identifica orientação de costas por inversão horizontal de ombros e profundidade Z para trocar esquerda/direita.", "engine/skeleton_fusion.py", "detectar_vista_costas", "funcao_python"),
    _spec("D.21", "D", "Fusão de esqueletos MediaPipe + MoveNet", "Mede distância normalizada pela largura dos ombros, sinaliza baixa confiança >6% e oculta juntas com confiança <0.5.", "engine/skeleton_fusion.py", "fundir_juntas_esqueleto", "funcao_python"),
    _spec("D.22", "D", "Atribuição contínua pixel -> osso e partes (Camada G)", "Classifica cada pixel da máscara final no segmento ósseo mais próximo e gera mapas suavizados por parte corporal.", "engine/skeleton_fusion.py", "atribuir_pixels_a_ossos", "funcao_python"),

    # ==========================================================================
    # E. TRANSFORMAÇÃO POR IDADE (1..20)
    # ==========================================================================
    _spec("E.1", "E", "Gerenciador de idades de 1 a 60 anos", "Gera os 60 perfis independentes em JSON e permite restaurar qualquer idade ao padrão original.", "models/age_profiles_generator.py", "gerar_todos_os_60_perfis", "funcao_python"),
    _spec("E.2", "E", "Parâmetros independentes por idade", "Base JSON com os 60 perfis de idade (1 a 60 anos) editáveis individualmente.", "models/age_profiles.json", None, "arquivo_json", obs="Alterações em JSON passam a valer imediatamente ao carregar o perfil."),
    _spec("E.3", "E", "Parâmetros da cabeça", "Calcula e configura fatores geométricos do grupo 'cabeca' por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"cabeca\": {", "\"rosto\": {")),
    _spec("E.4", "E", "Parâmetros do rosto", "Calcula e configura fatores geométricos do grupo 'rosto' por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"rosto\": {", "\"pescoco\": {")),
    _spec("E.5", "E", "Parâmetros do pescoço", "Calcula e configura fatores geométricos do grupo 'pescoco' por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"pescoco\": {", "\"tronco\": {")),
    _spec("E.6", "E", "Parâmetros dos ombros", "Calcula e configura fatores geométricos do grupo 'ombros' por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"ombros\": {", "\"bracos\": {")),
    _spec("E.7", "E", "Parâmetros dos braços", "Calcula e configura fatores geométricos do grupo 'bracos' por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"bracos\": {", "\"antebracos\": {")),
    _spec("E.8", "E", "Parâmetros dos antebraços", "Calcula e configura fatores geométricos do grupo 'antebracos' por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"antebracos\": {", "\"maos\": {")),
    _spec("E.9", "E", "Parâmetros das mãos", "Calcula e configura fatores geométricos do grupo 'maos' por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"maos\": {", "\"pelve\": {")),
    _spec("E.10", "E", "Parâmetros do tronco", "Calcula e configura fatores geométricos do grupo 'tronco' por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"tronco\": {", "\"ombros\": {")),
    _spec("E.11", "E", "Parâmetros do peitoral externo", "Associa a região peitoral_externa ao grupo de parâmetros 'tronco' no catálogo anatômico.", "models/anatomical_definitions.py", "REGIOES_MUSCULARES_EXTERNAS", "constante_python", obs="No modelo atual de perfis, peitoral_externa compartilha o grupo 'tronco' (sem chave separada em GRUPOS_PARAMETROS)."),
    _spec("E.12", "E", "Parâmetros do abdômen", "Associa regiao_abdominal e abdominal_superior/inferior ao grupo de parâmetros 'tronco'.", "models/anatomical_definitions.py", "REGIOES_MUSCULARES_EXTERNAS", "constante_python", obs="No modelo atual de perfis, o abdômen compartilha o grupo 'tronco' (sem chave separada em GRUPOS_PARAMETROS)."),
    _spec("E.13", "E", "Parâmetros dos quadris", "Calcula e configura fatores geométricos do grupo 'quadris' por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"quadris\": {", "\"coxas\": {")),
    _spec("E.14", "E", "Parâmetros das coxas", "Calcula e configura fatores geométricos do grupo 'coxas' por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"coxas\": {", "\"joelhos\": {")),
    _spec("E.15", "E", "Parâmetros dos joelhos", "Calcula e configura fatores geométricos do grupo 'joelhos' por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"joelhos\": {", "\"pernas\": {")),
    _spec("E.16", "E", "Parâmetros das pernas", "Calcula e configura fatores geométricos do grupo 'pernas' por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"pernas\": {", "\"tornozelos\": {")),
    _spec("E.17", "E", "Parâmetros dos pés", "Calcula e configura fatores geométricos do grupo 'pes' (e tornozelos) por idade.", "models/age_profiles_generator.py", "calcular_perfil_padrao_idade", "trecho_python", marcadores=("\"pes\": {", "motores_perfil")),
    _spec("E.18", "E", "Sistema de proporções corporais", "Lista oficial dos 15 grupos de parâmetros corporais independentes por idade.", "models/age_profiles_generator.py", "GRUPOS_PARAMETROS", "constante_python"),
    _spec("E.19", "E", "Sistema de proporções faciais", "Calcula e aplica parâmetros faciais de largura/altura/escala nos módulos de rosto.", "engine/body_proportions.py", "GRUPOS_CORPORAIS_PROPORCAO", "constante_python"),
    _spec("E.20", "E", "Sistema de interpolação entre idades", "Combina parâmetros específicos da idade com ajustes manuais nos Motores de Transformação.", "engine/age_engine.py", "_mesclar_params_modulo", "funcao_python"),

    # ==========================================================================
    # F. ROSTO, PELE E CABELO (1..13)
    # ==========================================================================
    _spec("F.1", "F", "Motor de rejuvenescimento facial", "Separa frequências médias/altas para suavizar sulcos e rugas preservando poros naturais.", "engine/facial_rejuvenation.py", "executar_rejuvenescimento_facial", "funcao_python"),
    _spec("F.2", "F", "Motor de envelhecimento facial", "Acentua microvincos e profundidade de sulcos de forma controlada quando idade_alvo > idade_referencia.", "engine/facial_rejuvenation.py", "separar_frequencias_faciais", "funcao_python"),
    _spec("F.3", "F", "Reconstrução de detalhes faciais", "Reforça olhos, lábios e contorno quando os pixels possuem informação suficiente (anti-alucinação).", "engine/detail_reconstruction.py", "executar_reconstrucao_detalhes", "funcao_python"),
    _spec("F.4", "F", "Tratamento da pele", "Coordena o pipeline completo de tratamento cutâneo (poros, tom YCbCr, manchas e iluminação).", "engine/skin_reconstruction.py", "executar_reconstrucao_pele", "funcao_python"),
    _spec("F.5", "F", "Reconstrução de textura da pele", "Aplica filtro bilateral preservando poros e microtextura cutânea sem efeito plástico.", "engine/skin_reconstruction.py", "filtro_bilateral_preservando_poros", "funcao_python"),
    _spec("F.6", "F", "Tratamento de rugas", "Gera mapa direcional de sulcos e rugas via gradientes Sobel/Laplaciano.", "engine/segmentation.py", "calcular_mapa_rugas_e_sulcos", "funcao_python"),
    _spec("F.7", "F", "Tratamento de sulcos faciais", "Uniformiza crominância YCbCr e atenua sulcos nasolabiais e periorbitais sem apagar feições.", "engine/skin_reconstruction.py", "uniformizar_tonalidade_ycbcr", "funcao_python"),
    _spec("F.8", "F", "Preservação de características individuais", "Equaliza iluminação suavemente mantendo sinais identitários e impedindo distorção de bordas.", "engine/skin_reconstruction.py", "equalizar_iluminacao_pele", "funcao_python"),
    _spec("F.9", "F", "Motor de cabelo", "Executa tratamento bidirecional de cor/volume capilar e contorno de cabelo.", "engine/hair_engine.py", "executar_motor_cabelo", "funcao_python"),
    _spec("F.10", "F", "Reconstrução de fios", "Ajusta volume capilar e define nitidez real dos fios por remapeamento.", "engine/hair_engine.py", "ajustar_volume_capilar", "funcao_python"),
    _spec("F.11", "F", "Tratamento de cabelos grisalhos", "Detecta regiões capilares e fios brancos/brilho especular para redução ou prateamento progressivo.", "engine/segmentation.py", "detectar_regioes_capilares", "funcao_python"),
    _spec("F.12", "F", "Ajuste de brilho e textura capilar", "Preserva brilho especular natural e aplica realce direcional ao longo da orientação real dos fios.", "engine/hair_engine.py", "realcar_fios_direcional", "funcao_python"),
    _spec("F.13", "F", "Avaliador de qualidade facial", "Mede preservação de poros, SSIM/identidade estrutural, suavidade de transições e iluminação em 4 dimensões.", "engine/quality_evaluator.py", "avaliar_qualidade_transformacao", "funcao_python"),
    _spec("F.14", "F", "Decomposição fotométrica facial em 3 escalas", "Separa poros finos, sulcos/rugas médios e iluminação/tônus macro por banda espacial em CPU.", "engine/facial_rejuvenation.py", "calcular_decomposicao_fotometrica_3_escalas", "funcao_python"),
    _spec("F.15", "F", "Campo contínuo IDW de deformação facial por marcos", "Aplica remapeamento contínuo guiado por âncoras de mandíbula, zigomático, queixo e pescoço travando olhos, nariz e lábios.", "engine/facial_rejuvenation.py", "aplicar_deformacao_facial_por_marcos", "funcao_python"),
    _spec("F.16", "F", "Harmonização macro Lab/YCbCr rosto↔pescoço↔corpo", "Alinha tonalidade e luminância em macro-escala entre rosto, pescoço e corpo preservando micro-poros intactos.", "engine/skin_reconstruction.py", "equalizar_macro_iluminacao_rosto_corpo", "funcao_python"),
    _spec("F.17", "F", "Tensor de estrutura para orientação de fios capilares", "Calcula Jxx, Jyy, Jxy, ângulo tangente dominante e coerência direcional local dos fios.", "engine/hair_engine.py", "calcular_orientacao_fios_tensor", "funcao_python"),
    _spec("F.18", "F", "Realce direcional anisotrópico de cabelo", "Aumenta definição transversal entre fios e suaviza falhas ao longo da orientação dominante preservando reflexos.", "engine/hair_engine.py", "realcar_fios_direcional", "funcao_python"),

    # ==========================================================================
    # G. PROCESSAMENTO E QUALIDADE DE IMAGEM (1..19)
    # ==========================================================================
    _spec("G.1", "G", "Processamento de imagem com Pillow", "Abre fotografias corrigindo orientação EXIF em RGB sem distorção de cores.", "engine/age_model.py", "abrir_fotografia_pillow", "funcao_python"),
    _spec("G.2", "G", "Processamento com OpenCV", "Converte matrizes e realiza remapeamentos geométricos rápidos (cv2.remap) e filtros em CPU.", "engine/segmentation.py", "converter_imagem_para_array_float", "funcao_python"),
    _spec("G.3", "G", "Operações matemáticas com NumPy", "Manipula grades e máscaras float32 pixel a pixel em matrizes multidimensionais.", "engine/segmentation.py", "construir_mapa_mascara_unica", "funcao_python"),
    _spec("G.4", "G", "Interpolação com SciPy", "Calcula campos espaciais suaves com gaussian_filter e interpolações contínuas.", "engine/skin_reconstruction.py", "suavizar_transicao_bordas", "funcao_python"),
    _spec("G.5", "G", "Processamento com scikit-image", "Aplica realce de detalhes (unsharp_mask), SSIM estrutural e segmentação local.", "engine/detail_reconstruction.py", "REGIOES_ELEGIVEIS_DETALHES", "constante_python"),
    _spec("G.6", "G", "Redimensionamento de imagem", "Limita resolução máxima de trabalho para proteger RAM na CPU Android e preserva dimensões finais.", "engine/age_model.py", "verificar_resolucao_trabalho", "funcao_python"),
    _spec("G.7", "G", "Correção de contornos", "Suaviza bordas e transições entre áreas editadas e preservadas sem halo artificial.", "engine/skin_reconstruction.py", "suavizar_transicao_bordas", "funcao_python"),
    _spec("G.8", "G", "Redução de artefatos", "Reduz manchas pontuais e ruídos localizados usando inpainting TELEA e blending ponderado.", "engine/skin_reconstruction.py", "reconstruir_pequenas_manchas_locais", "funcao_python"),
    _spec("G.9", "G", "Reconstrução de detalhes", "Aplica nitidez multiescala apenas em regiões aprovadas pela verificação de sinal real.", "engine/detail_reconstruction.py", "executar_reconstrucao_detalhes", "funcao_python"),
    _spec("G.10", "G", "Preservação de resolução", "Salva o resultado final em PNG/JPEG com preservação máxima de qualidade e perfil de cor.", "engine/age_model.py", "salvar_fotografia_pillow", "funcao_python"),
    _spec("G.11", "G", "Avaliação de qualidade", "Gera pontuação geral, 4 dimensões independentes, alertas e observações honestas de qualidade da saída.", "engine/quality_evaluator.py", "avaliar_qualidade_transformacao", "funcao_python"),
    _spec("G.12", "G", "Avaliação de similaridade", "Calcula luminância e SSIM estrutural entre foto original e processada.", "engine/quality_evaluator.py", "_luma", "funcao_python"),
    _spec("G.13", "G", "Controle de nitidez", "Controla ganho de microdetalhes de olhos/lábios com coring anti-ruído em banda fina e média.", "engine/detail_reconstruction.py", "aplicar_realce_multiescala_conservador", "funcao_python"),
    _spec("G.14", "G", "Controle de textura", "Preserva poros na banda de alta frequência durante a reconstrução facial e cutânea.", "engine/facial_rejuvenation.py", "separar_frequencias_faciais", "funcao_python"),
    _spec("G.15", "G", "Controle de ruído", "Controla suavização bilateral preservando bordas e evitando aspecto artificial.", "engine/skin_reconstruction.py", "filtro_bilateral_preservando_poros", "funcao_python"),
    _spec("G.16", "G", "Redimensionamento adaptativo de trabalho", "Reduz proporcionalmente fotos muito grandes para o teto do perfil CPU antes de alocar grades float32.", "engine/age_model.py", "redimensionar_trabalho_adaptativo", "funcao_python"),
    _spec("G.17", "G", "Liberação progressiva de buffers RAM", "Executa coleta controlada de buffers intermediários entre etapas pesadas para reduzir pico de RAM.", "engine/age_model.py", "liberar_buffers_cpu", "funcao_python"),
    _spec("G.18", "G", "Realce multiescala conservador de detalhes", "Combina micro-bordas 3x3 e contraste médio 5x5 com coring anti-ruído após validar informação suficiente.", "engine/detail_reconstruction.py", "aplicar_realce_multiescala_conservador", "funcao_python"),
    _spec("G.19", "G", "Auditoria de integridade da malha por Jacobiano", "Calcula determinante Jacobiano 2D para detectar dobras ou inversões geométricas nas deformações.", "engine/quality_evaluator.py", "avaliar_integridade_malha_jacobiano", "funcao_python"),

    # ==========================================================================
    # H. RESTRIÇÕES E REGRAS DE PROCESSAMENTO (1..16)
    # ==========================================================================
    _spec("H.1", "H", "Restrições anatômicas", "Catálogo completo das 16 restrições centralizadas e obrigatórias do motor.", "engine/age_model.py", "RESTRICOES_MOTOR", "constante_python"),
    _spec("H.2", "H", "Restrições de proporção", "Impõe limites seguros mínimo/máximo de escala e deslocamento para impedir colapso geométrico.", "engine/age_model.py", "aplicar_restricoes_de_seguranca", "funcao_python"),
    _spec("H.3", "H", "Restrições de articulações", "Valida pontos articulares ativos mantendo somente coordenadas válidas entre 0 e 1.", "engine/age_model.py", "validar_e_filtrar_articulacoes", "funcao_python"),
    _spec("H.4", "H", "Restrições de deformação", "Aplica teto limite_deformacao_min..max impedindo distorções agressivas.", "engine/age_model.py", "REGRAS_MOTOR_CONFIG", "constante_python"),
    _spec("H.5", "H", "Proteção de regiões não selecionadas", "Zera qualquer alteração sobre regiões sem máscara ativa ou marcadas como bloqueadas.", "engine/age_model.py", "calcular_peso_protecao_pixel", "funcao_python"),
    _spec("H.6", "H", "Proteção de identidade facial", "Avalia invariância estrutural e preserva áreas faciais não solicitadas.", "engine/age_model.py", "aplicar_restricoes_de_seguranca", "funcao_python"),
    _spec("H.7", "H", "Proteção de mãos e dedos", "Detecta mãos e aplica verificação estrita de área mínima/contraste antes de qualquer detalhe.", "engine/segmentation.py", "verificar_informacao_suficiente", "funcao_python"),
    _spec("H.8", "H", "Proteção de pés", "Recusa detalhamento ou deformação em pés minúsculos, desfocados ou cortados do enquadramento.", "engine/segmentation.py", "verificar_informacao_suficiente", "funcao_python"),
    _spec("H.9", "H", "Limites de transformação por idade", "Impõe faixa oficial válida (1 a 60 anos) rejeitando qualquer idade fora do intervalo.", "engine/age_engine.py", "validar_entrada_processamento", "funcao_python"),
    _spec("H.10", "H", "Limites de deslocamento dos pontos", "Limita valores numéricos dentro de intervalos anatômicos seguros no pipeline.", "engine/segmentation.py", "clamp_valor", "funcao_python"),
    _spec("H.11", "H", "Regras de máscaras sobrepostas", "Resolve prioridade e normalização quando múltiplas máscaras atuam sobre o mesmo pixel.", "engine/segmentation.py", "construir_mapa_peso_mascaras", "funcao_python"),
    _spec("H.12", "H", "Regras de regiões ocultas", "Identifica e lista regiões ausentes por postura ou oclusão sem inventar coordenadas.", "engine/vision_mediapipe.py", "_gerar_regioes_musculares_externas", "funcao_python"),
    _spec("H.13", "H", "Regras contra reconstruções inventadas", "Audita área em pixels e desvio-padrão mínimo antes de permitir qualquer realce de detalhe.", "engine/segmentation.py", "verificar_informacao_suficiente", "funcao_python"),
    _spec("H.14", "H", "Validação de entrada", "Valida fotografia, source_age, target_age, masks e joints antes de tocar em pixels.", "engine/age_engine.py", "validar_entrada_processamento", "funcao_python"),
    _spec("H.15", "H", "Validação de saída", "Converte grade float para saída RGB válida e audita invariância de áreas bloqueadas.", "engine/segmentation.py", "converter_grade_float_para_saida", "funcao_python"),
    _spec("H.16", "H", "Regras de segurança do processamento", "Configuração centralizada das regras obrigatórias e limites do motor.", "engine/age_model.py", "REGRAS_MOTOR_CONFIG", "constante_python"),

    # ==========================================================================
    # I. CONFIGURAÇÕES DO PROCESSAMENTO (1..13)
    # ==========================================================================
    _spec("I.1", "I", "Resolução de processamento", "Define e ajusta resolução máxima segura em CPU (resolucao_maxima_lado_cpu).", "engine/age_model.py", "verificar_resolucao_trabalho", "funcao_python"),
    _spec("I.2", "I", "Qualidade final", "Configurações globais salvas do aplicativo (resolução máxima, tema, idade padrão).", "storage/app_settings.json", None, "arquivo_json", obs="Lido diretamente como JSON pelo aplicativo."),
    _spec("I.3", "I", "Nível de detalhamento", "Controla parâmetros de reconstrução de detalhes e nitidez por módulo.", "app/engines_manager.py", "CONFIG_PADRAO_MOTORES", "constante_python"),
    _spec("I.4", "I", "Intensidade de transformação", "Aplica e combina intensidade global e fator direcional de idade.", "app/engines_manager.py", "GerenciadorMotores", "classe_python"),
    _spec("I.5", "I", "Tolerância das máscaras", "Configura margem em pixels, margem proporcional, suavização de borda e área de proteção.", "app/masks_manager.py", "GerenciadorMascaras.configurar_protecao_e_margens", "funcao_python"),
    _spec("I.6", "I", "Tolerância das articulações", "Configura sensibilidade fina (precisao 0.1..1.0) e bloqueio de movimento das articulações.", "app/joints_manager.py", "GerenciadorArticulacoes.ajustar_precisao", "funcao_python"),
    _spec("I.7", "I", "Intensidade da deformação", "Limita e controla intensidade de deformação na execução geométrica por região.", "engine/age_model.py", "aplicar_restricoes_de_seguranca", "funcao_python"),
    _spec("I.8", "I", "Configurações de interpolação", "Configura interpolação bilinear/bicúbica usada nos remapeamentos.", "engine/age_model.py", "interpolar_bilinear_grade", "funcao_python"),
    _spec("I.9", "I", "Configurações de reconstrução", "Persiste e testa os 7 módulos de transformação em storage/engines_config.json.", "app/engines_manager.py", "GerenciadorMotores.salvar_motor", "funcao_python"),
    _spec("I.10", "I", "Gerenciamento de memória RAM", "Mede pico de alocação de memória RAM real em KiB via tracemalloc durante testes e execução.", "app/engines_manager.py", "GerenciadorMotores.testar_modulo", "funcao_python"),
    _spec("I.11", "I", "Gerenciamento de CPU", "Redimensiona fotografias grandes antes da análise MediaPipe para proteção da CPU móvel.", "engine/vision_mediapipe.py", "_redimensionar_para_analise", "funcao_python"),
    _spec("I.12", "I", "Controle de tempo de processamento", "Mede tempo de execução de cada etapa em milissegundos no pipeline e nos testes.", "app/engines_manager.py", "GerenciadorMotores.testar_modulo", "funcao_python"),
    _spec("I.13", "I", "Configurações dos modelos locais", "Catálogo de modelos locais viáveis e incompatíveis em CPU Android + dependências APK.", "engine/local_ai_bridge.py", "MODELOS_IA_LOCAL_AVALIADOS", "constante_python"),
    _spec("I.14", "I", "Resolução e blocos por perfil CPU Android", "Resolve e valida o perfil ativo de desempenho/memória para execução em CPU Android.", "engine/age_model.py", "obter_perfil_cpu_android", "funcao_python"),
    _spec("I.15", "I", "Controle de threads OpenCV em CPU", "Configura com segurança o número máximo de threads CPU (cv2.setNumThreads) evitando sobrecarga.", "engine/age_model.py", "configurar_threads_cpu_android", "funcao_python"),
    _spec("I.16", "I", "Persistência do perfil CPU Android", "Salva o perfil CPU ativo e ajustes de blocos/threads em storage/engines_config.json.", "app/engines_manager.py", "GerenciadorMotores.salvar_perfil_cpu", "funcao_python"),
    _spec("I.17", "I", "Benchmark real de otimização CPU", "Executa teste real com tracemalloc comparando tempo, pico de RAM e blocos dos perfis CPU.", "app/engines_manager.py", "GerenciadorMotores.testar_otimizacao_cpu", "funcao_python"),

    # ==========================================================================
    # J. RELATÓRIOS, HISTÓRICO E VERSÕES (1..12)
    # ==========================================================================
    _spec("J.1", "J", "Gerador de relatório técnico", "Formata relatório técnico completo com bibliotecas, versões, modelos MediaPipe, juntas e qualidade.", "app/reports_manager.py", "formatar_relatorio_tecnico_texto", "funcao_python"),
    _spec("J.2", "J", "Gerador de relatório de erros", "Formata relatório de erros com arquivo, função, etapa e possível solução.", "app/reports_manager.py", "formatar_relatorio_erro_texto", "funcao_python"),
    _spec("J.3", "J", "Registro das operações executadas", "Coleta versões exatas das bibliotecas Python carregadas em tempo de execução.", "engine/age_engine.py", "_coletar_versoes_bibliotecas", "funcao_python"),
    _spec("J.4", "J", "Histórico de processamentos", "Lista e registra execuções aprovadas no histórico técnico sem gravar fotos pessoais.", "app/history_manager.py", "GerenciadorHistorico", "classe_python"),
    _spec("J.5", "J", "Histórico de parâmetros", "Salva parâmetros etários, opções, bibliotecas e relatórios no histórico.", "app/history_manager.py", "GerenciadorHistorico.salvar_configuracao", "funcao_python"),
    _spec("J.6", "J", "Histórico de máscaras", "Registra identificações de regiões e estado das máscaras no histórico e na pilha desfazer/refazer.", "app/masks_manager.py", "GerenciadorMascaras.desfazer", "funcao_python"),
    _spec("J.7", "J", "Histórico de articulações", "Mantém snapshots de desfazer/refazer e exporta JSON de posições articulares.", "app/joints_manager.py", "GerenciadorArticulacoes.salvar_posicoes", "funcao_python"),
    _spec("J.8", "J", "Histórico de versões do código", "Lista e preserva versões salvas e baseline original do motor.", "app/customization_center.py", "CentralPersonalizacao.listar_versoes_motor", "funcao_python"),
    _spec("J.9", "J", "Comparação entre versões", "Calcula unified diff linha a linha entre versões salvas e o código atual.", "app/customization_center.py", "CentralPersonalizacao.comparar_codigos_motor", "funcao_python"),
    _spec("J.10", "J", "Sistema de backup", "Cria backups automáticos e manuais por categoria em storage/backups/.", "app/backup_manager.py", "GerenciadorBackups.criar_backup", "funcao_python"),
    _spec("J.11", "J", "Sistema de restauração", "Restaura qualquer backup por arquivo/categoria ou recupera última versão estável.", "app/backup_manager.py", "GerenciadorBackups.restaurar_backup", "funcao_python"),
    _spec("J.12", "J", "Exportação das configurações", "Gera documentação técnica atualizada e pacote ZIP completo do projeto.", "app/zip_exporter.py", "gerar_pacote_completo_zip", "funcao_python"),

    # ==========================================================================
    # K. INTERFACE E FUNCIONAMENTO DO APLICATIVO (1..14)
    # ==========================================================================
    _spec("K.1", "K", "Tela principal", "Componente principal React que integra Estúdio, Histórico, Relatórios, Configurações e ponte API.", "src/App.tsx", "App", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript servida via Vite; recarregada pelo navegador após reiniciar."),
    _spec("K.2", "K", "Seleção de fotografias", "Carrega fotografia do usuário ou imagem de exemplo e dispara detecção automática MediaPipe.", "src/App.tsx", "handleSelectPhotoFile", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
    _spec("K.3", "K", "Visualização da fotografia original", "Canvas interativo que exibe a foto original, contorno, esqueleto, articulações, malha facial e máscaras.", "src/components/StudioCanvas.tsx", "StudioCanvas", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
    _spec("K.4", "K", "Visualização das máscaras", "Painel do Estúdio com controles por camada, status de identificação e correção manual opcional.", "src/components/StudioWorkspace.tsx", "StudioWorkspace", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
    _spec("K.5", "K", "Painel de articulações", "Gerenciamento de posição, precisão, bloqueio e restauração de pontos articulares na interface.", "src/App.tsx", "handleMoveJoint", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
    _spec("K.6", "K", "Painel de parâmetros por idade", "Tela de Configurações com edição e restauração individual das idades 1 a 60 e Motores de Transformação.", "src/components/SettingsPanel.tsx", "SettingsPanel", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
    _spec("K.7", "K", "Painel de geração", "Envia fotografia, parâmetros, máscaras e articulações para /api/engine/process no motor Python real.", "src/App.tsx", "handleGenerate", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
    _spec("K.8", "K", "Tela de progresso", "Controla e exibe progresso, barra de etapas e status da detecção automática e processamento CPU.", "src/App.tsx", "runMediaPipeDetection", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
    _spec("K.9", "K", "Tela de resultado", "Exibe comparação Antes/Depois, relatório técnico detalhado e métricas de qualidade na tela de Relatórios.", "src/components/ReportsPanel.tsx", "ReportsPanel", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
    _spec("K.10", "K", "Sistema de salvar imagem", "Exporta e baixa a imagem final processada pelo motor Python com nome da idade alvo.", "src/App.tsx", "handleSaveFinalImage", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
    _spec("K.11", "K", "Central de Personalização", "Controlador backend de inspeção AST, substituição de funções, testes, backups e reinicialização.", "app/customization_center.py", "CentralPersonalizacao", "classe_python"),
    _spec("K.12", "K", "Editor de código", "Interface da Central de Personalização organizada por categorias e funções reais do projeto.", "src/components/CustomizationCenterPanel.tsx", "CustomizationCenterPanel", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
    _spec("K.13", "K", "Sistema de notificações e mensagens", "Feedback de execução, erros e histórico de execuções aprovadas na interface.", "src/components/HistoryPanel.tsx", "HistoryPanel", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
    _spec("K.14", "K", "Gerenciamento de configurações", "Inicialização Android Kivy com proteção contra falhas e restauração automática do ponto estável.", "app/main.py", "inicializar_com_protecao_recuperacao", "funcao_python"),
    _spec("K.15", "K", "Editor interativo de seleção corporal em 3 etapas", "Modal guiado (Contorno ilimitado com lupa 3x + pincel GrabCut, Juntas guiadas, Partes) com pinça/zoom por toque.", "src/components/BodyMaskEditor.tsx", "BodyMaskEditor", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
    _spec("K.16", "K", "Utilitários e fallback CPU de seleção no navegador", "Calcula SHA-256 da fotografia, valida auto-interseção de polígono e executa fallback CPU quando Python carece de bibliotecas.", "src/engine/browserBodySelection.ts", "executarSelecaoCorporalNavegadorFallback", "funcao_ts", modo_execucao="interface_web_vite", obs="Interface React/TypeScript recarregada pelo navegador após reiniciar."),
]


def _classificar_arquivo_em_categoria(caminho_rel: str, simbolo: str) -> str:
    """
    Classifica automaticamente qualquer função descoberta na auditoria dentro de A..K.
    """
    nome_l = simbolo.lower()
    if caminho_rel == "engine/age_engine.py":
        return "A"
    if caminho_rel == "engine/age_model.py":
        if "restric" in nome_l or "regras" in nome_l or "validar" in nome_l or "protecao" in nome_l:
            return "H"
        if "pillow" in nome_l or "resolucao" in nome_l or "interpolar" in nome_l:
            return "G"
        return "A"
    if caminho_rel == "engine/body_proportions.py":
        return "A"
    if caminho_rel in ("engine/body_selection.py", "engine/matting_refine.py", "app/body_mask_manager.py"):
        return "C"
    if caminho_rel == "engine/skeleton_fusion.py":
        return "D"
    if caminho_rel in ("engine/vision_mediapipe.py", "engine/local_ai_bridge.py"):
        if "mascara" in nome_l or "contorno" in nome_l or "muscular" in nome_l:
            return "C"
        return "B"
    if caminho_rel == "engine/segmentation.py":
        if "verificar_informacao" in nome_l or "clamp" in nome_l:
            return "H"
        if "cabelo" in nome_l or "rugas" in nome_l:
            return "F"
        if "mascara" in nome_l or "subregioes" in nome_l:
            return "C"
        return "G"
    if caminho_rel in ("engine/facial_rejuvenation.py", "engine/skin_reconstruction.py", "engine/hair_engine.py"):
        return "F"
    if caminho_rel in ("engine/detail_reconstruction.py", "engine/quality_evaluator.py"):
        return "G"
    if caminho_rel == "app/masks_manager.py":
        return "C"
    if caminho_rel == "app/joints_manager.py":
        return "D"
    if caminho_rel in ("models/anatomical_definitions.py",):
        return "D" if "articul" in nome_l else "C"
    if caminho_rel in ("models/age_profiles_generator.py", "models/age_profiles.json"):
        return "E"
    if caminho_rel in ("app/engines_manager.py", "app/library_manager.py", "requirements.txt", "buildozer.spec", "storage/app_settings.json", "storage/engines_config.json"):
        return "I"
    if caminho_rel in ("app/reports_manager.py", "app/history_manager.py", "app/backup_manager.py", "app/zip_exporter.py", "src/components/ReportsPanel.tsx", "src/components/HistoryPanel.tsx"):
        return "J"
    return "K"


def _limpar_nome_legivel(simbolo: str, caminho_rel: str) -> str:
    base = simbolo.split(".")[-1].lstrip("_")
    palavras = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", base).replace("_", " ").strip()
    palavras = palavras[:1].upper() + palavras[1:] if palavras else simbolo
    return f"{palavras} ({simbolo})"


def _extrair_ast_python_bloco(codigo: str, simbolo: str) -> Optional[Tuple[int, int, str, str]]:
    """
    Localiza (linha_inicio, linha_fim, tipo_encontrado, docstring) para função,
    classe, método Classe.metodo ou constante MAIÚSCULA em código Python.
    """
    try:
        arvore = ast.parse(codigo)
    except SyntaxError:
        return None

    for no in arvore.body:
        if isinstance(no, ast.FunctionDef) and no.name == simbolo:
            return int(no.lineno), int(getattr(no, "end_lineno", no.lineno)), "funcao_python", (ast.get_docstring(no) or "")
        if isinstance(no, ast.ClassDef):
            if no.name == simbolo:
                return int(no.lineno), int(getattr(no, "end_lineno", no.lineno)), "classe_python", (ast.get_docstring(no) or "")
            if "." in simbolo:
                cls_n, meth_n = simbolo.split(".", 1)
                if no.name == cls_n:
                    for sub in no.body:
                        if isinstance(sub, ast.FunctionDef) and sub.name == meth_n:
                            return int(sub.lineno), int(getattr(sub, "end_lineno", sub.lineno)), "funcao_python", (ast.get_docstring(sub) or "")
        if isinstance(no, ast.Assign):
            for t in no.targets:
                if isinstance(t, ast.Name) and t.id == simbolo:
                    return int(no.lineno), int(getattr(no, "end_lineno", no.lineno)), "constante_python", ""
        if isinstance(no, ast.AnnAssign) and isinstance(no.target, ast.Name) and no.target.id == simbolo:
            return int(no.lineno), int(getattr(no, "end_lineno", no.lineno)), "constante_python", ""
    return None


def _extrair_bloco_ts(codigo: str, simbolo: str) -> Optional[Tuple[int, int]]:
    """
    Extrai o bloco completo (linha_inicio, linha_fim) de uma função, componente
    React ou constante em arquivo TypeScript/TSX contando chaves balanceadas.
    """
    linhas = codigo.splitlines()
    padrao = re.compile(
        rf"^\s*(?:export\s+)?(?:async\s+)?(?:function|const)\s+{re.escape(simbolo)}\b"
    )
    inicio_idx: Optional[int] = None
    for idx, ln in enumerate(linhas):
        if padrao.search(ln):
            inicio_idx = idx
            break
    if inicio_idx is None:
        return None

    profundidade_chaves = 0
    profundidade_parens = 0
    abriu_bloco = False
    for idx in range(inicio_idx, len(linhas)):
        ln = linhas[idx]
        # Ignora contagem dentro de strings simples aproximada apenas por segurança básica
        for ch in ln:
            if ch == "{":
                profundidade_chaves += 1
                abriu_bloco = True
            elif ch == "}":
                profundidade_chaves -= 1
            elif ch == "(":
                profundidade_parens += 1
            elif ch == ")":
                profundidade_parens -= 1
        if abriu_bloco and profundidade_chaves <= 0 and profundidade_parens <= 0:
            return inicio_idx + 1, idx + 1
        if not abriu_bloco and ln.rstrip().endswith(";") and profundidade_parens <= 0:
            return inicio_idx + 1, idx + 1

    return inicio_idx + 1, min(len(linhas), inicio_idx + 60)


def _extrair_trecho_por_marcadores(
    codigo: str,
    marcadores: Tuple[str, str],
    simbolo_pai: Optional[str] = None,
) -> Optional[Tuple[int, int]]:
    linhas = codigo.splitlines()
    ini_base = 1
    fim_base = len(linhas)
    if simbolo_pai:
        bloco_pai = _extrair_ast_python_bloco(codigo, simbolo_pai)
        if bloco_pai:
            ini_base, fim_base = bloco_pai[0], bloco_pai[1]

    m_ini, m_fim = marcadores
    idx_ini: Optional[int] = None
    for idx in range(ini_base - 1, fim_base):
        if m_ini in linhas[idx]:
            idx_ini = idx
            break
    if idx_ini is None:
        return None

    idx_fim = idx_ini
    for idx in range(idx_ini, fim_base):
        idx_fim = idx
        if m_fim in linhas[idx]:
            break
    return idx_ini + 1, idx_fim + 1


def _detectar_imports_python(codigo: str) -> Tuple[List[str], List[str]]:
    """
    Extrai módulos importados no código Python e verifica quais não estão instalados.
    """
    try:
        arvore = ast.parse(codigo)
    except SyntaxError:
        return [], []

    mods: Set[str] = set()
    for no in ast.walk(arvore):
        if isinstance(no, ast.Import):
            for alias in no.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(no, ast.ImportFrom) and no.module and no.level == 0:
            mods.add(no.module.split(".")[0])

    ordenados = sorted(mods)
    ausentes: List[str] = []
    internos = {"app", "engine", "models", "tests"}
    for m in ordenados:
        if m in MODULOS_STDLIB or m in internos:
            continue
        if importlib.util.find_spec(m) is None:
            ausentes.append(m)
    return ordenados, ausentes


class CatalogoFuncionalCompleto:
    """
    Auditor e editor unificado de todas as funções do STUDIO ANDROID CPU.
    """

    def __init__(self, raiz_projeto: Optional[str] = None) -> None:
        self.raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.backups = GerenciadorBackups(self.raiz)
        self.arquivo_manifesto = os.path.join(self.raiz, "storage", "custom_center_manifest.json")

    def _ler_manifesto(self) -> Dict[str, Any]:
        if not os.path.exists(self.arquivo_manifesto):
            return {
                "aguardando_reinicializacao": False,
                "ultimo_reinicio": None,
                "alteracoes_pendentes": [],
                "historico_aplicacoes": [],
                "status_ultimo_reinicio": None,
            }
        try:
            with open(self.arquivo_manifesto, "r", encoding="utf-8") as arq:
                dados = json.load(arq)
                return dados if isinstance(dados, dict) else {}
        except Exception:
            return {"aguardando_reinicializacao": False, "alteracoes_pendentes": []}

    def _salvar_manifesto(self, dados: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.arquivo_manifesto), exist_ok=True)
        with open(self.arquivo_manifesto, "w", encoding="utf-8") as arq:
            json.dump(dados, arq, ensure_ascii=False, indent=2)

    def _resolver_caminho_permitido(self, caminho_rel: str) -> str:
        normalizado = caminho_rel.replace("\\", "/").lstrip("/")
        if not normalizado or ".." in normalizado:
            raise PermissionError(f"Caminho inválido: {caminho_rel}")
        dirs_ok = ("app/", "engine/", "models/", "src/", "storage/", "tests/", "docs/")
        raizes_ok = ("requirements.txt", "buildozer.spec", "server.ts")
        if not (normalizado.startswith(dirs_ok) or normalizado in raizes_ok):
            raise PermissionError(f"Caminho fora das áreas permitidas de código: {caminho_rel}")
        return self.backups._resolver_caminho_seguro(normalizado)

    def _construir_entradas_auditoria(self, ja_mapeados: Set[Tuple[str, str]]) -> List[Dict[str, Any]]:
        """
        Varre todos os arquivos reais Python (.py) e TypeScript (.ts/.tsx) + configs
        do projeto para garantir que absolutamente nenhuma função/classe/constante
        fique escondida fora da Central de Personalização.
        """
        extras: List[Dict[str, Any]] = []
        arquivos_py = sorted(
            glob.glob(os.path.join(self.raiz, "app", "**", "*.py"), recursive=True)
            + glob.glob(os.path.join(self.raiz, "engine", "**", "*.py"), recursive=True)
            + glob.glob(os.path.join(self.raiz, "models", "**", "*.py"), recursive=True)
        )
        for abs_p in arquivos_py:
            if "__pycache__" in abs_p:
                continue
            rel = os.path.relpath(abs_p, self.raiz).replace("\\", "/")
            try:
                with open(abs_p, "r", encoding="utf-8") as arq_py:
                    src = arq_py.read()
                arvore = ast.parse(src)
            except Exception:
                continue

            for no in arvore.body:
                simbolos: List[Tuple[str, str, str]] = []
                if isinstance(no, ast.FunctionDef):
                    doc = ast.get_docstring(no) or ""
                    simbolos.append((no.name, "funcao_python", doc))
                elif isinstance(no, ast.ClassDef):
                    doc_c = ast.get_docstring(no) or ""
                    simbolos.append((no.name, "classe_python", doc_c))
                    for sub in no.body:
                        if isinstance(sub, ast.FunctionDef):
                            simbolos.append((f"{no.name}.{sub.name}", "funcao_python", ast.get_docstring(sub) or ""))
                elif isinstance(no, ast.Assign):
                    for t in no.targets:
                        if isinstance(t, ast.Name) and t.id.isupper():
                            simbolos.append((t.id, "constante_python", "Constante de configuração/definição do módulo."))
                elif isinstance(no, ast.AnnAssign) and isinstance(no.target, ast.Name) and no.target.id.isupper():
                    simbolos.append((no.target.id, "constante_python", "Constante tipada de configuração/definição do módulo."))

                for simb, tipo, doc in simbolos:
                    if (rel, simb) in ja_mapeados:
                        continue
                    ja_mapeados.add((rel, simb))
                    cat = _classificar_arquivo_em_categoria(rel, simb)
                    prim_linha = next((ln.strip() for ln in doc.splitlines() if ln.strip()), "")
                    prim_linha = re.sub(r"^\d+\.\s*O que é essa função:\s*", "", prim_linha)
                    finalidade = prim_linha or f"Rotina interna real '{simb}' definida em {rel}."
                    extras.append(
                        _spec(
                            f"audit_{rel}_{simb}".replace("/", "_").replace(".", "_"),
                            cat,
                            _limpar_nome_legivel(simb, rel),
                            finalidade,
                            rel,
                            simb,
                            tipo,
                            "executavel_local",
                            f"Função real auditada automaticamente em {rel}; executável após salvar e reiniciar.",
                        )
                    )

        # Varredura real de arquivos TypeScript / TSX / Servidor e Configurações
        arquivos_ts = sorted(
            glob.glob(os.path.join(self.raiz, "src", "**", "*.ts"), recursive=True)
            + glob.glob(os.path.join(self.raiz, "src", "**", "*.tsx"), recursive=True)
            + [os.path.join(self.raiz, "server.ts")]
        )
        for abs_p in arquivos_ts:
            if not os.path.exists(abs_p):
                continue
            rel = os.path.relpath(abs_p, self.raiz).replace("\\", "/")
            try:
                with open(abs_p, "r", encoding="utf-8") as arq_ts:
                    linhas = arq_ts.read().splitlines()
            except Exception:
                continue
            for ln in linhas:
                m = re.match(
                    r"^(?:export\s+)?(?:async\s+)?(?:function|const)\s+([A-Za-z0-9_]+)\s*(?::[^=]+)?=\s*(?:React\.FC|\([^)]*\)\s*=>|async\s*\([^)]*\)\s*=>|\{)|^(?:export\s+)?(?:async\s+)?function\s+([A-Za-z0-9_]+)\s*\(",
                    ln,
                )
                simb = (m.group(1) or m.group(2)) if m else None
                if not simb:
                    m2 = re.match(r"^\s{2}const\s+(handle[A-Za-z0-9_]+|run[A-Za-z0-9_]+|load[A-Za-z0-9_]+)\s*=", ln)
                    simb = m2.group(1) if m2 else None
                if not simb or (rel, simb) in ja_mapeados:
                    continue
                ja_mapeados.add((rel, simb))
                cat = _classificar_arquivo_em_categoria(rel, simb)
                extras.append(
                    _spec(
                        f"audit_{rel}_{simb}".replace("/", "_").replace(".", "_"),
                        cat,
                        _limpar_nome_legivel(simb, rel),
                        f"Função/componente de interface ou servidor web em {rel}.",
                        rel,
                        simb,
                        "funcao_ts",
                        "interface_web_vite" if rel.startswith("src/") else "config_apk_ou_servidor",
                        "Recarregado pelo Vite ao reiniciar o aplicativo."
                        if rel.startswith("src/")
                        else "Código do servidor Node/Express (exige reinício do processo servidor para entrar em vigor).",
                    )
                )

        # Arquivos completos de configuração/dependências relevantes ainda não listados
        arquivos_cfg = [
            ("storage/engines_config.json", "I", "Configuração persistida dos Motores de Transformação", "Estado ativo e parâmetros salvos dos 7 motores.", "arquivo_json", "executavel_local"),
            ("requirements.txt", "I", "Dependências oficiais Python (requirements.txt)", "Lista de bibliotecas exigidas no desktop e no APK Android.", "arquivo_config", "config_apk_ou_servidor"),
            ("buildozer.spec", "I", "Configuração de compilação APK Android (buildozer.spec)", "Parâmetros de empacotamento Android, permissões e módulos Buildozer.", "arquivo_config", "config_apk_ou_servidor"),
            ("app/bridge_cli.py", "K", "Ponte CLI Python <-> Servidor Web (bridge_cli.py)", "Despacha ações seguras via stdin/stdout entre Node/Express e os módulos Python.", "arquivo_config", "executavel_local"),
            ("server.ts", "K", "Servidor local HTTP/API e Vite (server.ts)", "Expõe rotas /api/* locais na porta 3000 sem APIs externas.", "arquivo_config", "config_apk_ou_servidor"),
        ]
        for rel, cat, nome, fin, tipo, modo in arquivos_cfg:
            if (rel, "__full__") in ja_mapeados or not os.path.exists(os.path.join(self.raiz, rel)):
                continue
            ja_mapeados.add((rel, "__full__"))
            extras.append(
                _spec(
                    f"audit_cfg_{rel}".replace("/", "_").replace(".", "_"),
                    cat,
                    nome,
                    fin,
                    rel,
                    None,
                    tipo,
                    modo,
                    "Alteração gravada diretamente no arquivo real."
                    if modo == "executavel_local"
                    else "Alterações em buildozer.spec/requirements.txt requerem recompilação do APK; em server.ts requerem reinício do servidor Node.",
                )
            )
        return extras

    def _enriquecer_item_metadados(self, item: Dict[str, Any], incluir_codigo: bool = False) -> Dict[str, Any]:
        rel = item.get("caminho_relativo")
        caminho_abs = os.path.join(self.raiz, rel) if rel else None
        existe = bool(caminho_abs and os.path.isfile(caminho_abs))
        registro = dict(item)
        registro["caminho_completo"] = os.path.abspath(caminho_abs) if caminho_abs else None
        registro["implementada"] = existe and item.get("tipo_codigo") != "nao_implementada"

        if not incluir_codigo or not existe or not caminho_abs:
            return registro

        with open(caminho_abs, "r", encoding="utf-8") as arq:
            codigo_completo = arq.read()
        linhas = codigo_completo.splitlines()

        simb = item.get("simbolo_real")
        tipo = item.get("tipo_codigo")
        linha_ini, linha_fim = 1, len(linhas)
        trecho = codigo_completo
        doc_extra = ""

        if tipo in ("funcao_python", "classe_python", "constante_python") and simb:
            achado = _extrair_ast_python_bloco(codigo_completo, simb)
            if achado:
                linha_ini, linha_fim, _, doc_extra = achado
                trecho = "\n".join(linhas[linha_ini - 1 : linha_fim])
        elif tipo == "trecho_python" and item.get("marcadores"):
            achado_t = _extrair_trecho_por_marcadores(codigo_completo, item["marcadores"], simb)
            if achado_t:
                linha_ini, linha_fim = achado_t
                trecho = "\n".join(linhas[linha_ini - 1 : linha_fim])
            elif simb:
                achado_p = _extrair_ast_python_bloco(codigo_completo, simb)
                if achado_p:
                    linha_ini, linha_fim, _, doc_extra = achado_p
                    trecho = "\n".join(linhas[linha_ini - 1 : linha_fim])
        elif tipo == "funcao_ts" and simb:
            achado_ts = _extrair_bloco_ts(codigo_completo, simb)
            if achado_ts:
                linha_ini, linha_fim = achado_ts
                trecho = "\n".join(linhas[linha_ini - 1 : linha_fim])

        deps_detectadas: List[str] = list(item.get("dependencias_declaradas") or [])
        deps_ausentes: List[str] = []
        if rel and rel.endswith(".py"):
            mods_arq, aus_arq = _detectar_imports_python(codigo_completo)
            mods_trecho, aus_trecho = _detectar_imports_python(textwrap.dedent(trecho))
            deps_detectadas = sorted(set(deps_detectadas) | set(mods_trecho) | set(mods_arq))
            deps_ausentes = sorted(set(aus_arq) | set(aus_trecho))

        registro["linha_inicio"] = linha_ini
        registro["linha_fim"] = linha_fim
        registro["total_linhas_arquivo"] = len(linhas)
        registro["codigo_funcao"] = trecho
        registro["codigo_arquivo_completo"] = codigo_completo
        registro["docstring"] = doc_extra
        registro["dependencias_necessarias"] = deps_detectadas
        registro["dependencias_ausentes"] = deps_ausentes
        registro["hash_arquivo"] = hashlib.sha256(codigo_completo.encode("utf-8")).hexdigest()[:12]
        return registro

    def listar_catalogo_completo(self) -> Dict[str, Any]:
        """
        Retorna todas as categorias (A..K) e todas as funções curadas + auditadas
        do projeto com metadados reais, status e manifesto de reinicialização.
        """
        ja_mapeados: Set[Tuple[str, str]] = set()
        itens_todos: List[Dict[str, Any]] = []

        for item in CATALOGO_CURADO:
            itens_todos.append(self._enriquecer_item_metadados(item, incluir_codigo=False))
            if item.get("caminho_relativo") and item.get("simbolo_real"):
                ja_mapeados.add((item["caminho_relativo"], item["simbolo_real"]))

        for extra in self._construir_entradas_auditoria(ja_mapeados):
            itens_todos.append(self._enriquecer_item_metadados(extra, incluir_codigo=False))

        categorias: List[Dict[str, Any]] = []
        por_cat: Dict[str, List[Dict[str, Any]]] = {cid: [] for cid, _, _ in CATEGORIAS_ORDEM}
        for it in itens_todos:
            por_cat.setdefault(it["categoria_id"], []).append(it)

        for cid, tit, desc in CATEGORIAS_ORDEM:
            lista = por_cat.get(cid, [])
            categorias.append(
                {
                    "id": cid,
                    "titulo": tit,
                    "descricao": desc,
                    "total": len(lista),
                    "funcoes": lista,
                }
            )

        manifesto = self._ler_manifesto()
        return {
            "total_funcoes": len(itens_todos),
            "categorias": categorias,
            "manifesto": manifesto,
        }

    def obter_detalhe_funcao(self, item_id: str) -> Dict[str, Any]:
        catalogo = self.listar_catalogo_completo()
        for cat in catalogo["categorias"]:
            for fn in cat["funcoes"]:
                if fn["id"] == item_id:
                    return self._enriquecer_item_metadados(fn, incluir_codigo=True)
        raise KeyError(f"Função não encontrada no catálogo: {item_id}")

    def salvar_codigo_funcao(
        self,
        item_id: str,
        novo_codigo: str,
        modo: str = "funcao",
        motivo: str = "Edição via Central de Personalização",
    ) -> Dict[str, Any]:
        """
        Valida o código editado/colado, verifica dependências necessárias, cria backup
        automático e grava diretamente no arquivo real do projeto.
        """
        detalhe = self.obter_detalhe_funcao(item_id)
        rel = detalhe.get("caminho_relativo")
        if not rel:
            return {
                "salvo": False,
                "erro": "Esta função ainda não possui arquivo implementado conectado.",
            }

        destino_abs = self._resolver_caminho_permitido(rel)
        with open(destino_abs, "r", encoding="utf-8") as arq:
            codigo_original_arq = arq.read()

        if not novo_codigo or not novo_codigo.strip():
            return {
                "salvo": False,
                "erro": "A caixa de código está vazia. Cole ou escreva um código válido antes de salvar.",
            }

        modo_real = modo if modo in ("funcao", "arquivo_completo") else "funcao"
        if modo_real == "arquivo_completo" or detalhe["tipo_codigo"] in ("arquivo_json", "arquivo_config"):
            conteudo_final = novo_codigo if novo_codigo.endswith("\n") else (novo_codigo + "\n")
        else:
            linhas_orig = codigo_original_arq.splitlines()
            ini = max(1, int(detalhe["linha_inicio"])) - 1
            fim = max(ini + 1, int(detalhe["linha_fim"]))
            linha_ref = linhas_orig[ini] if ini < len(linhas_orig) else ""
            indent_base = " " * (len(linha_ref) - len(linha_ref.lstrip(" ")))

            bloco_limpo = textwrap.dedent(novo_codigo).strip("\n")
            linhas_novas = [
                f"{indent_base}{ln}" if ln.strip() else ""
                for ln in bloco_limpo.splitlines()
            ]
            conteudo_final = "\n".join(linhas_orig[:ini] + linhas_novas + linhas_orig[fim:])
            if codigo_original_arq.endswith("\n") and not conteudo_final.endswith("\n"):
                conteudo_final += "\n"

        # Validação sintática e verificação de dependências
        deps_necessarias: List[str] = []
        deps_ausentes: List[str] = []
        executavel_atual = True
        aviso_dependencia: Optional[str] = None

        if rel.endswith(".py"):
            try:
                ast.parse(conteudo_final)
            except SyntaxError as exc:
                return {
                    "salvo": False,
                    "erro": f"Erro de sintaxe Python na linha {exc.lineno}: {exc.msg}",
                }

            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
                tmp.write(conteudo_final)
                caminho_tmp = tmp.name
            try:
                py_compile.compile(caminho_tmp, doraise=True)
            except py_compile.PyCompileError as exc:
                return {
                    "salvo": False,
                    "erro": f"Erro de compilação Python: {exc.msg}",
                }
            finally:
                if os.path.exists(caminho_tmp):
                    os.remove(caminho_tmp)

            deps_necessarias, deps_ausentes = _detectar_imports_python(conteudo_final)
            if deps_ausentes:
                executavel_atual = False
                aviso_dependencia = (
                    f"Código sintaticamente válido, porém exige biblioteca(s) não instalada(s) no ambiente atual: "
                    f"{', '.join(deps_ausentes)}. Ele não poderá ser executado até a instalação dessas dependências."
                )
        elif rel.endswith(".json"):
            try:
                json.loads(conteudo_final)
            except json.JSONDecodeError as exc:
                return {"salvo": False, "erro": f"JSON inválido na linha {exc.lineno}: {exc.msg}"}
        elif rel.endswith(".ts") or rel.endswith(".tsx"):
            if conteudo_final.count("{") != conteudo_final.count("}"):
                return {
                    "salvo": False,
                    "erro": "Chaves '{' e '}' desbalanceadas no código TypeScript/React editado.",
                }
            if detalhe["modo_execucao"] == "interface_web_vite":
                aviso_dependencia = "Alteração gravada na interface React/Vite; clique em REINICIAR APLICATIVO para recarregar o navegador."
            elif rel == "server.ts":
                aviso_dependencia = "Alteração gravada em server.ts; exige reinício do processo servidor Node para entrar em vigor."
        elif rel in ("requirements.txt", "buildozer.spec"):
            executavel_atual = False
            aviso_dependencia = f"Alteração gravada em {rel}; requer recompilação do APK Android ou reinstalação de pacotes."

        # Backup automático antes de sobrescrever o arquivo real
        backup = self.backups.criar_backup(
            categoria="completo",
            motivo=f"{motivo} ({detalhe['nome']} -> {rel})",
            arquivos_especificos=[rel],
            origem="automatico",
        )

        with open(destino_abs, "w", encoding="utf-8") as arq:
            arq.write(conteudo_final)

        manifesto = self._ler_manifesto()
        pend = list(manifesto.get("alteracoes_pendentes") or [])
        pend = [p for p in pend if p.get("id") != item_id]
        pend.append(
            {
                "id": item_id,
                "nome": detalhe["nome"],
                "caminho_relativo": rel,
                "modo_edicao": modo_real,
                "salvo_em": time.strftime("%Y-%m-%d %H:%M:%S"),
                "backup_id": backup["id"],
                "dependencias_necessarias": deps_necessarias,
                "dependencias_ausentes": deps_ausentes,
                "executavel_no_ambiente": executavel_atual,
            }
        )
        manifesto["aguardando_reinicializacao"] = True
        manifesto["alteracoes_pendentes"] = pend
        hist = list(manifesto.get("historico_aplicacoes") or [])
        hist.insert(0, pend[-1])
        manifesto["historico_aplicacoes"] = hist[:40]
        self._salvar_manifesto(manifesto)

        atualizado = self.obter_detalhe_funcao(item_id)
        return {
            "salvo": True,
            "id": item_id,
            "caminho_relativo": rel,
            "backup_id": backup["id"],
            "aguardando_reinicializacao": True,
            "dependencias_necessarias": deps_necessarias,
            "dependencias_ausentes": deps_ausentes,
            "executavel_no_ambiente": executavel_atual,
            "aviso_dependencia": aviso_dependencia,
            "funcao_atualizada": atualizado,
            "mensagem": (
                f"Código de '{detalhe['nome']}' gravado em '{rel}' (backup {backup['id']}). "
                f"Ao concluir todas as edições, clique em REINICIAR APLICATIVO no final da página."
            ),
        }

    def reiniciar_e_confirmar_aplicativo(self) -> Dict[str, Any]:
        """
        Limpa caches de bytecode, executa recarregamento limpo de todos os módulos Python
        alterados em processo isolado, verifica dependências reais e atualiza o manifesto.
        """
        manifesto = self._ler_manifesto()
        pendentes = list(manifesto.get("alteracoes_pendentes") or [])
        arquivos_py_para_validar = sorted(
            {
                p["caminho_relativo"]
                for p in pendentes
                if str(p.get("caminho_relativo", "")).endswith(".py")
            }
            | {
                "engine/age_model.py",
                "engine/age_engine.py",
                "engine/vision_mediapipe.py",
                "app/customization_center.py",
            }
        )
        arquivos_web_alterados = sorted(
            {
                p["caminho_relativo"]
                for p in pendentes
                if str(p.get("caminho_relativo", "")).startswith("src/")
            }
        )
        server_alterado = any(p.get("caminho_relativo") == "server.ts" for p in pendentes)

        modulos_validados: List[Dict[str, Any]] = []
        falhas: List[Dict[str, Any]] = []

        script_reload = textwrap.dedent(
            """
            import importlib, json, os, sys
            sys.path.insert(0, ".")
            alvos = json.loads(sys.argv[1])
            resultados = []
            for rel in alvos:
                mod_name = rel[:-3].replace("/", ".")
                try:
                    mod = importlib.import_module(mod_name)
                    importlib.reload(mod)
                    resultados.append({"caminho": rel, "modulo": mod_name, "carregado": True, "erro": None})
                except Exception as exc:
                    resultados.append({"caminho": rel, "modulo": mod_name, "carregado": False, "erro": f"{type(exc).__name__}: {exc}"})
            print(json.dumps(resultados, ensure_ascii=False))
            """
        )

        # Limpa __pycache__ de engine/, app/, models/ para garantir recompilação fresca do código salvo
        for sub in ("app", "engine", "models"):
            cache_dir = os.path.join(self.raiz, sub, "__pycache__")
            if os.path.isdir(cache_dir):
                for fname in os.listdir(cache_dir):
                    if fname.endswith(".pyc"):
                        try:
                            os.remove(os.path.join(cache_dir, fname))
                        except OSError:
                            pass

        proc = subprocess.run(
            [sys.executable, "-c", script_reload, json.dumps(arquivos_py_para_validar)],
            cwd=self.raiz,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or "Falha ao reiniciar e validar os módulos Python.")

        saida_json = json.loads(proc.stdout.strip() or "[]")
        for item in saida_json:
            if item.get("carregado"):
                modulos_validados.append(item)
            else:
                falhas.append(item)

        agora = time.strftime("%Y-%m-%d %H:%M:%S")
        resumo_status = {
            "reiniciado_em": agora,
            "sucesso": len(falhas) == 0,
            "modulos_python_carregados": modulos_validados,
            "falhas_carregamento": falhas,
            "arquivos_interface_recarregar": arquivos_web_alterados,
            "servidor_node_alterado": server_alterado,
            "alteracoes_carregadas_count": len(pendentes),
            "mensagem": (
                f"Aplicativo reiniciado em {agora}: {len(modulos_validados)} módulo(s) Python recarregado(s) com sucesso"
                + (f", {len(arquivos_web_alterados)} módulo(s) de interface pronto(s) para recarga do navegador." if arquivos_web_alterados else ".")
                if not falhas
                else f"Reinício concluído com {len(falhas)} falha(s) de carregamento/dependência em módulos alterados."
            ),
        }

        manifesto["aguardando_reinicializacao"] = False
        manifesto["ultimo_reinicio"] = agora
        manifesto["status_ultimo_reinicio"] = resumo_status
        manifesto["alteracoes_pendentes"] = []
        self._salvar_manifesto(manifesto)

        return resumo_status
