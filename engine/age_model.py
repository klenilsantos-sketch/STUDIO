# ==============================================================================
# Nome do arquivo: age_model.py
# Caminho: /engine/age_model.py
# Finalidade: Executor completo dos algoritmos matemáticos e geométricos em
#             CPU local do STUDIO ANDROID CPU.
#             IMPORTANTE: Este módulo NÃO utiliza inteligência artificial
#             generativa, modelos externos ou internet. Toda transformação é
#             feita pixel a pixel localmente na CPU por geometria e interpolação.
#
# O que este arquivo contém de forma centralizada e editável:
#   - VERSAO_MOTOR: Identificador da versão ativa do motor carregado.
#   - SEÇÃO: RESTRIÇÕES, LIMITES E REGRAS DE GERAÇÃO DE IMAGENS
#       * Regras configuráveis (limites, margens, suavização, resolução, etc.)
#       * Regras obrigatórias de proteção (não podem ser contornadas)
#   - Validação de resolução, máscaras, articulações e dados inválidos
#   - Cálculo dos fatores seguros de deformação e deslocamento
#   - Cálculo do peso de proteção pixel a pixel e suavização de bordas
#   - Interpolação bilinear e remapeamento inverso da malha
#   - Executor principal AgeModelExecutor.executar_transformacao_geometrica
#
# Quais partes do aplicativo utilizam esse arquivo:
#   - engine/age_engine.py (orquestrador principal)
#   - app/customization_center.py (Editor do Motor e testes reais)
#   - app/reports_manager.py (leitura das restrições e avisos)
#   - tests/test_studio_cpu.py
#
# Quais arquivos ele chama:
#   - models/anatomical_definitions.py
#
# Bibliotecas utilizadas:
#   - math, os, time, typing (biblioteca padrão Python)
#   - numpy, cv2, PIL, scipy (detectadas dinamicamente; possui executor Python puro)
# ==============================================================================

import gc
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from models.anatomical_definitions import MAPA_REGIOES_POR_ID

# Identificador explícito da versão do motor carregada pelo aplicativo.
# Atualizado pelo usuário ou automaticamente ao salvar nova versão no Editor.
VERSAO_MOTOR: str = "2.0.0"

# Detecção segura das bibliotecas de processamento de imagem instaladas no dispositivo.
try:
    import numpy as np  # type: ignore
    TEM_NUMPY = True
except ImportError:
    np = None  # type: ignore
    TEM_NUMPY = False

try:
    import cv2  # type: ignore
    TEM_OPENCV = True
except ImportError:
    cv2 = None  # type: ignore
    TEM_OPENCV = False

try:
    from PIL import Image, ImageOps  # type: ignore
    TEM_PILLOW = True
except ImportError:
    Image = None  # type: ignore
    ImageOps = None  # type: ignore
    TEM_PILLOW = False

try:
    from scipy import ndimage as scipy_ndimage  # type: ignore
    TEM_SCIPY = True
except ImportError:
    scipy_ndimage = None  # type: ignore
    TEM_SCIPY = False


# ==============================================================================
# RESTRIÇÕES, LIMITES E REGRAS DE GERAÇÃO DE IMAGENS
# Todas as regras, limites numéricos e proteções de geração estão centralizados
# nesta seção para facilitar leitura, auditoria e edição segura na Central.
# ==============================================================================

# --- Parâmetros configuráveis de geração (editáveis pelo usuário dentro de faixas seguras) ---
REGRAS_MOTOR_CONFIG: Dict[str, Any] = {
    # Limite mínimo e máximo de deformação relativa permitido por região (evita rasgões).
    "limite_deformacao_min": 0.02,
    "limite_deformacao_max": 0.35,

    # Limites de redimensionamento horizontal e vertical (0.65 = -35%, 1.35 = +35%).
    "escala_minima_segura": 0.65,
    "escala_maxima_segura": 1.35,

    # Limite máximo do deslocamento vertical proporcional ao limite de deformação.
    "fator_deslocamento_y_max": 0.50,

    # Faixa permitida para a intensidade global e por região.
    "intensidade_minima": 0.0,
    "intensidade_maxima": 1.5,

    # Faixa válida para tolerância e suavização de bordas nas máscaras.
    "tolerancia_minima": 0.0,
    "tolerancia_maxima": 0.80,
    "suavizacao_minima": 0.0,
    "suavizacao_maxima": 1.0,

    # Modos de interpolação suportados pelo motor em CPU.
    "modos_interpolacao_permitidos": ["bilinear", "bicubica", "spline_scipy"],
    "modo_interpolacao_padrao": "bilinear",

    # Limites individuais padrão de alteração por grupo anatômico (teto extra).
    "limite_por_grupo": {
        "cabeca": 0.25,
        "rosto": 0.20,
        "pescoco": 0.20,
        "tronco": 0.28,
        "ombros": 0.25,
        "bracos": 0.26,
        "antebracos": 0.24,
        "maos": 0.18,
        "pelve": 0.24,
        "quadris": 0.24,
        "coxas": 0.26,
        "joelhos": 0.20,
        "pernas": 0.26,
        "tornozelos": 0.18,
        "pes": 0.18,
    },

    # Faixa de idades aceita pelo aplicativo (1 a 60 anos).
    "idade_minima": 1,
    "idade_maxima": 60,

    # Limites de resolução da fotografia para evitar falta de memória na CPU móvel.
    "resolucao_minima_lado": 4,
    "resolucao_maxima_lado_cpu": 4096,

    # Perfil padrão e limites de otimização de CPU Android e memória RAM.
    "perfil_cpu_padrao": "equilibrado_cpu",
    "tamanho_bloco_min_px": 64,
    "tamanho_bloco_max_px": 512,
    "threads_cpu_min": 1,
    "threads_cpu_max": 8,

    # Margem mínima em pixels aplicada automaticamente quando uma região não informa margem.
    "margem_padrao_px": 8.0,

    # Regras obrigatórias do aplicativo (não devem ser desativadas pelo usuário).
    "protecao_obrigatoria_bloqueadas": True,
    "impedir_inversao_malha": True,
}

# --- Perfis reais de desempenho/qualidade/memória para CPU Android ---
PERFIS_CPU_ANDROID: Dict[str, Dict[str, Any]] = {
    "rapido_cpu": {
        "id": "rapido_cpu",
        "nome": "Rápido CPU (Baixa RAM)",
        "descricao": "Reduz fotos grandes para até 720px, usa 2 threads e blocos de 128px para máxima velocidade e menor consumo de RAM.",
        "max_lado_trabalho_px": 720,
        "tamanho_bloco_px": 128,
        "num_threads_cpu": 2,
        "modo_interpolacao": "bilinear",
        "liberar_buffers_intermediarios": True,
        "limite_ram_estimada_mb": 128,
    },
    "equilibrado_cpu": {
        "id": "equilibrado_cpu",
        "nome": "Equilibrado CPU (Padrão Android)",
        "descricao": "Trabalha em até 1280px com blocos de 192px, até 4 threads e liberação progressiva de buffers.",
        "max_lado_trabalho_px": 1280,
        "tamanho_bloco_px": 192,
        "num_threads_cpu": 4,
        "modo_interpolacao": "bilinear",
        "liberar_buffers_intermediarios": True,
        "limite_ram_estimada_mb": 256,
    },
    "alta_fidelidade_cpu": {
        "id": "alta_fidelidade_cpu",
        "nome": "Alta Fidelidade CPU (Detalhes Máximos)",
        "descricao": "Preserva resolução de trabalho até 2048px com blocos de 256px e interpolação bicúbica em CPU.",
        "max_lado_trabalho_px": 2048,
        "tamanho_bloco_px": 256,
        "num_threads_cpu": 4,
        "modo_interpolacao": "bicubica",
        "liberar_buffers_intermediarios": True,
        "limite_ram_estimada_mb": 512,
    },
}

# --- Catálogo completo e comentado das 16 restrições e regras do motor ---
RESTRICOES_MOTOR: List[Dict[str, Any]] = [
    {
        "id": "LIMITE_DEFORMACAO",
        "titulo": "1. Limites de deformação local por região",
        "obrigatoria": False,
        "o_que_impede": "Impede desvios percentuais acima de limite_deformacao_max (padrão 35%) em uma única região.",
        "por_que_existe": "Evita esticamento abrupto ou colapso dos pixels em torno do centro geométrico.",
        "funcao_que_aplica": "aplicar_restricoes_de_seguranca",
        "parametros_modificaveis": ["limite_deformacao_min", "limite_deformacao_max"],
        "consequencia_ao_alterar": "Valores maiores permitem edições mais fortes, porém podem causar serrilhado e distorção visível.",
        "natureza": "Matemática e visual",
    },
    {
        "id": "LIMITE_REDIMENSIONAMENTO",
        "titulo": "2. Limites de redimensionamento (escala mínima e máxima)",
        "obrigatoria": True,
        "o_que_impede": "Impede escala menor ou igual a zero (que apagaria a região) ou maior que escala_maxima_segura.",
        "por_que_existe": "Escalas negativas ou próximas de zero quebram o mapeamento inverso (divisão por zero ou dobra).",
        "funcao_que_aplica": "aplicar_restricoes_de_seguranca",
        "parametros_modificaveis": ["escala_minima_segura", "escala_maxima_segura"],
        "consequencia_ao_alterar": "Reduzir abaixo de 0.5 ou elevar acima de 1.5 gera distorções irreversíveis.",
        "natureza": "Matemática e de segurança (obrigatória contra escala <= 0)",
    },
    {
        "id": "LIMITE_DESLOCAMENTO",
        "titulo": "3. Limites de deslocamento vertical de região",
        "obrigatoria": False,
        "o_que_impede": "Impede que uma máscara seja deslocada verticalmente além da metade do limite de deformação.",
        "por_que_existe": "Evita que uma parte do corpo se desconecte das articulações vizinhas.",
        "funcao_que_aplica": "aplicar_restricoes_de_seguranca",
        "parametros_modificaveis": ["fator_deslocamento_y_max"],
        "consequencia_ao_alterar": "Valores muito altos causam degraus entre o tronco, pescoço e quadris.",
        "natureza": "Geométrica e anatômica",
    },
    {
        "id": "LIMITE_INTENSIDADE",
        "titulo": "4. Limites de intensidade global e por máscara",
        "obrigatoria": False,
        "o_que_impede": "Restringe o multiplicador de intensidade ao intervalo 0.0 a 1.5 (0% a 150%).",
        "por_que_existe": "Garante que 0% preserve a imagem original e evita amplificação descontrolada.",
        "funcao_que_aplica": "aplicar_restricoes_de_seguranca",
        "parametros_modificaveis": ["intensidade_minima", "intensidade_maxima"],
        "consequencia_ao_alterar": "Aumentar o máximo multiplica os deltas até bater no teto de deformação.",
        "natureza": "Controle de usuário",
    },
    {
        "id": "LIMITE_INTERPOLACAO",
        "titulo": "5. Limites e seleção do método de interpolação",
        "obrigatoria": False,
        "o_que_impede": "Impede o uso de métodos inexistentes fora de ['bilinear', 'bicubica'].",
        "por_que_existe": "Outros métodos não padronizados quebrariam o remapeamento no Android/OpenCV.",
        "funcao_que_aplica": "AgeModelExecutor.executar_transformacao_geometrica",
        "parametros_modificaveis": ["modo_interpolacao_padrao", "modos_interpolacao_permitidos"],
        "consequencia_ao_alterar": "Bicúbica oferece bordas mais nítidas com custo ligeiramente maior de CPU.",
        "natureza": "Processamento de sinal",
    },
    {
        "id": "LIMITE_ALTERACAO_POR_REGIAO",
        "titulo": "6. Limites específicos de alteração por grupo anatômico",
        "obrigatoria": False,
        "o_que_impede": "Aplica tetos individuais por região (ex.: rosto e mãos mais suaves que tronco/coxas).",
        "por_que_existe": "Regiões delicadas como rosto, joelhos e mãos ficam artificiais se deformadas como o tronco.",
        "funcao_que_aplica": "AgeModelExecutor.executar_transformacao_geometrica",
        "parametros_modificaveis": ["limite_por_grupo"],
        "consequencia_ao_alterar": "Aumentar o teto de 'rosto' produz mudanças geométricas mais fortes na face.",
        "natureza": "Estética e geométrica",
    },
    {
        "id": "PROTECAO_REGIOES_BLOQUEADAS",
        "titulo": "7. Proteção absoluta de regiões bloqueadas e áreas não mascaradas",
        "obrigatoria": True,
        "o_que_impede": "Impede qualquer alteração de pixels dentro de máscaras com bloqueada=True ou fora das máscaras pintadas.",
        "por_que_existe": "Regra obrigatória de segurança do aplicativo para proteger rosto, fundo e partes travadas.",
        "funcao_que_aplica": "calcular_peso_protecao_pixel",
        "parametros_modificaveis": ["margem_px", "tolerancia", "suavizacao_borda"],
        "consequencia_ao_alterar": "A proteção de regiões bloqueadas não pode ser desligada pelo editor.",
        "natureza": "Segurança obrigatória",
    },
    {
        "id": "PREVENCAO_DEFORMACOES_EXCESSIVAS",
        "titulo": "8. Prevenção de deformações excessivas e dobra de malha",
        "obrigatoria": True,
        "o_que_impede": "Garante que os pesos de transformação permaneçam no intervalo [0, 1] sem inversão espacial.",
        "por_que_existe": "Múltiplas máscaras sobrepostas poderiam somar deslocamentos opostos e inverter pixels.",
        "funcao_que_aplica": "calcular_peso_protecao_pixel",
        "parametros_modificaveis": ["suavizacao_minima", "suavizacao_maxima"],
        "consequencia_ao_alterar": "Suavização menor cria transição mais seca na fronteira da máscara.",
        "natureza": "Estabilidade matemática",
    },
    {
        "id": "VALIDACAO_MASCARAS",
        "titulo": "9. Validação estrutural e numérica das máscaras",
        "obrigatoria": True,
        "o_que_impede": "Impede máscaras sem dicionário válido ou com coordenadas/raios NaN ou negativos.",
        "por_que_existe": "Dados corrompidos nas máscaras provocariam falha matemática durante a varredura de pixels.",
        "funcao_que_aplica": "validar_e_filtrar_mascaras",
        "parametros_modificaveis": ["margem_padrao_px"],
        "consequencia_ao_alterar": "Máscaras inválidas são descartadas com aviso registrado no relatório.",
        "natureza": "Integridade de entrada",
    },
    {
        "id": "VALIDACAO_ARTICULACOES",
        "titulo": "10. Validação das articulações e pontos anatômicos",
        "obrigatoria": True,
        "o_que_impede": "Descarta pontos excluídos e corrige coordenadas fora do intervalo normalizado [0.0, 1.0].",
        "por_que_existe": "Evita que uma articulação arrastada para fora da tela jogue o centro de escala para o infinito.",
        "funcao_que_aplica": "validar_e_filtrar_articulacoes",
        "parametros_modificaveis": [],
        "consequencia_ao_alterar": "Coordenadas são sempre trazidas para os limites reais da fotografia.",
        "natureza": "Integridade espacial",
    },
    {
        "id": "VALIDACAO_PARAMETROS_IDADE",
        "titulo": "11. Validação da faixa de idade e parâmetros por perfil",
        "obrigatoria": True,
        "o_que_impede": "Impede processamento de idades fora de 1 a 60 anos ou perfis sem dicionário de regiões.",
        "por_que_existe": "Cada uma das 60 idades possui seu próprio perfil independente.",
        "funcao_que_aplica": "validar_entrada_processamento (engine/age_engine.py)",
        "parametros_modificaveis": ["idade_minima", "idade_maxima"],
        "consequencia_ao_alterar": "Idades inválidas disparam ValueError capturado no Relatório de Erros.",
        "natureza": "Regra de negócio",
    },
    {
        "id": "VALIDACAO_RESOLUCAO",
        "titulo": "12. Validação de resolução mínima e máxima em CPU",
        "obrigatoria": True,
        "o_que_impede": "Bloqueia imagens menores que resolucao_minima_lado ou maiores que resolucao_maxima_lado_cpu.",
        "por_que_existe": "Protege a memória RAM do smartphone contra fechamento inesperado (Out Of Memory).",
        "funcao_que_aplica": "verificar_resolucao_trabalho",
        "parametros_modificaveis": ["resolucao_minima_lado", "resolucao_maxima_lado_cpu"],
        "consequencia_ao_alterar": "Elevar muito o limite aumenta tempo de processamento e uso de RAM.",
        "natureza": "Hardware e memória",
    },
    {
        "id": "VERIFICACAO_DADOS_INVALIDOS",
        "titulo": "13. Verificação de tipos de dados e valores numéricos inválidos",
        "obrigatoria": True,
        "o_que_impede": "Recusa matrizes vazias, formatos não suportados ou parâmetros não numéricos (NaN/Inf).",
        "por_que_existe": "Previne travamentos silenciosos e garante mensagem clara no Relatório de Erros.",
        "funcao_que_aplica": "verificar_resolucao_trabalho",
        "parametros_modificaveis": [],
        "consequencia_ao_alterar": "Entradas corrompidas encerram com relatório estruturado.",
        "natureza": "Segurança de execução",
    },
    {
        "id": "TRATAMENTO_REGIOES_INSUFICIENTES",
        "titulo": "14. Tratamento de regiões sem informações suficientes",
        "obrigatoria": True,
        "o_que_impede": "Quando nenhuma máscara editável é fornecida ou o grupo não existe no perfil, preserva a foto original.",
        "por_que_existe": "Evita deformar a imagem inteira às cegas quando o usuário não pintou uma área válida.",
        "funcao_que_aplica": "AgeModelExecutor.executar_transformacao_geometrica",
        "parametros_modificaveis": [],
        "consequencia_ao_alterar": "Registra aviso explícito no relatório técnico informando o motivo.",
        "natureza": "Previsibilidade",
    },
    {
        "id": "LIMITACAO_BIOLOGICA_ALGORITMO",
        "titulo": "15. Restrição técnica: sem síntese biológica ou IA generativa",
        "obrigatoria": True,
        "o_que_impede": "Não cria rugas, barba, cabelo novo ou detalhes biológicos inexistentes na fotografia.",
        "por_que_existe": "Operação offline em CPU utiliza apenas geometria e interpolação sobre pixels existentes.",
        "funcao_que_aplica": "AgeModelExecutor.executar_transformacao_geometrica",
        "parametros_modificaveis": ["intensidade_maxima", "suavizacao_maxima"],
        "consequencia_ao_alterar": "Mudanças sempre serão de proporção, largura, altura e deslocamento local.",
        "natureza": "Limitação matemática real",
    },
    {
        "id": "REGRAS_SEGURANCA_PROCESSAMENTO",
        "titulo": "16. Regras gerais de integridade e auditoria do processamento",
        "obrigatoria": True,
        "o_que_impede": "Proíbe ocultar erros ou simular operações não executadas nos relatórios.",
        "por_que_existe": "Garante transparência total para o usuário acompanhar exatamente o que a CPU executou.",
        "funcao_que_aplica": "AgeModelExecutor.executar_transformacao_geometrica",
        "parametros_modificaveis": [],
        "consequencia_ao_alterar": "Toda operação real gera trilha auditável de redimensionamentos e avisos.",
        "natureza": "Auditoria e confiabilidade",
    },
]


def abrir_fotografia_pillow(origem: Any) -> Any:
    """
    1. O que é essa função: Leitor e normalizador oficial de fotografias usando Pillow (PIL).
    2. Para que serve: Abrir imagens locais, corrigir orientação EXIF, converter para RGB e preservar qualidade antes do processamento.
    3. O que ela faz na imagem: Converte modos RGBA/P/L para RGB limpo respeitando rotação da câmera.
    4. Quando é executada: Ao carregar arquivos locais de foto ou bytes para o motor Python.
    5. Quais dados recebe: Caminho de arquivo (str), objeto BytesIO/stream ou PIL.Image.
    6. Quais dados devolve: Objeto PIL.Image em modo RGB pronto para conversão em matriz NumPy.
    7. Quais bibliotecas utiliza: PIL.Image e PIL.ImageOps.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Orientação EXIF e espaço de cor RGB de entrada.
    10. Quais restrições possui: Exige Pillow instalado; não faz downloads nem acessa URLs externas.
    11. O que pode acontecer se for modificada: Sem exif_transpose, fotos de celular podem abrir giradas em 90 graus.
    """
    if not TEM_PILLOW or Image is None:
        raise RuntimeError("Pillow (PIL) não está instalado neste ambiente para abrir fotografias.")
    if isinstance(origem, Image.Image):
        img = origem
    else:
        img = Image.open(origem)
    if ImageOps is not None:
        img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def salvar_fotografia_pillow(
    imagem_saida: Any,
    caminho_destino: Any,
    qualidade_jpeg: int = 95,
    formato: Optional[str] = None,
) -> Any:
    """
    1. O que é essa função: Exportador oficial de resultados finais usando Pillow (PIL) preservando máxima qualidade.
    2. Para que serve: Salvar a imagem processada em PNG sem perdas ou JPEG de alta qualidade (subsampling=0) em arquivo ou buffer em memória.
    3. O que ela faz na imagem: Converte matriz NumPy/grade RGB para PIL.Image RGB e grava em disco local ou fluxo BytesIO.
    4. Quando é executada: Ao salvar o resultado final ou exportar arquivo/DataURL pelo backend Python.
    5. Quais dados recebe: imagem_saida (PIL.Image, np.ndarray ou grade RGB), caminho_destino (str ou buffer BytesIO), qualidade_jpeg e formato opcional.
    6. Quais dados devolve: Caminho absoluto do arquivo salvo em disco (ou objeto buffer quando fluxo em memória).
    7. Quais bibliotecas utiliza: os, PIL.Image e numpy (quando matriz ndarray).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Compressão PNG ou qualidade JPEG (60..100).
    10. Quais restrições possui: Cria diretórios pai automaticamente para caminhos em disco; não envia arquivos para rede externa.
    11. O que pode acontecer se for modificada: Reduzir qualidade_jpeg ou remover subsampling=0 degrada bordas de pele e lábios.
    """
    if not TEM_PILLOW or Image is None:
        raise RuntimeError("Pillow (PIL) não está instalado neste ambiente para salvar fotografias.")

    if isinstance(imagem_saida, Image.Image):
        img_pil = imagem_saida.convert("RGB")
    elif TEM_NUMPY and np is not None and hasattr(imagem_saida, "shape"):
        arr = np.clip(np.rint(imagem_saida), 0, 255).astype(np.uint8)
        img_pil = Image.fromarray(arr[:, :, :3], mode="RGB")
    elif isinstance(imagem_saida, list) and len(imagem_saida) > 0:
        altura = len(imagem_saida)
        largura = len(imagem_saida[0])
        img_pil = Image.new("RGB", (largura, altura))
        achatada = [
            (
                max(0, min(255, int(round(px[0])))),
                max(0, min(255, int(round(px[1])))),
                max(0, min(255, int(round(px[2])))),
            )
            for linha in imagem_saida
            for px in linha
        ]
        img_pil.putdata(achatada)
    else:
        raise ValueError("Formato de imagem inválido para salvamento via Pillow.")

    if isinstance(caminho_destino, str):
        os.makedirs(os.path.dirname(os.path.abspath(caminho_destino)), exist_ok=True)
        ext = (formato or os.path.splitext(caminho_destino)[1].lstrip(".")).upper()
        if ext in ("JPG", "JPEG"):
            img_pil.save(caminho_destino, format="JPEG", quality=max(60, min(100, int(qualidade_jpeg))), subsampling=0)
        else:
            img_pil.save(caminho_destino, format="PNG", optimize=True)
        return os.path.abspath(caminho_destino)

    fmt = (formato or "PNG").upper()
    if fmt in ("JPG", "JPEG"):
        img_pil.save(caminho_destino, format="JPEG", quality=max(60, min(100, int(qualidade_jpeg))), subsampling=0)
    else:
        img_pil.save(caminho_destino, format="PNG", optimize=True)
    return caminho_destino


def verificar_resolucao_trabalho(imagem_entrada: Any) -> Tuple[Any, int, int, str]:
    """
    1. O que é essa função: Validador e normalizador da imagem de entrada.
    2. Para que serve: Verificar tipo, integridade e dimensões antes de processar pixels.
    3. O que ela faz na imagem: Converte para estrutura RGB legível pela CPU sem alterar cores.
    4. Quando é executada: No primeiro passo de AgeModelExecutor.executar_transformacao_geometrica.
    5. Quais dados recebe: imagem_entrada (NumPy ndarray, PIL.Image ou lista 2D RGB).
    6. Quais dados devolve: Tupla (imagem_normalizada, largura_px, altura_px, modo_execucao).
    7. Quais bibliotecas utiliza: numpy e PIL (opcionais), ou listas padrão Python.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: resolucao_minima_lado e resolucao_maxima_lado_cpu.
    10. Quais restrições possui: Recusa matrizes vazias, menores que 4px ou maiores que 4096px.
    11. O que pode acontecer se for modificada: Aceitar imagens gigantes pode esgotar a RAM no Android.
    """
    usa_numpy = TEM_NUMPY and hasattr(imagem_entrada, "shape")
    if usa_numpy:
        altura, largura = int(imagem_entrada.shape[0]), int(imagem_entrada.shape[1])
        modo_execucao = "numpy_cpu"
    elif TEM_PILLOW and Image is not None and isinstance(imagem_entrada, Image.Image):
        imagem_rgb = imagem_entrada.convert("RGB")
        largura, altura = imagem_rgb.size
        if TEM_NUMPY and np is not None:
            imagem_entrada = np.array(imagem_rgb, dtype=np.uint8)
            modo_execucao = "pillow_numpy_cpu"
        else:
            bruto = list(imagem_rgb.getdata())
            imagem_entrada = [bruto[y * largura : (y + 1) * largura] for y in range(altura)]
            modo_execucao = "pillow_python_cpu"
    elif isinstance(imagem_entrada, list) and len(imagem_entrada) > 0 and isinstance(imagem_entrada[0], list):
        altura = len(imagem_entrada)
        largura = len(imagem_entrada[0])
        modo_execucao = "python_puro_cpu"
    else:
        raise ValueError(
            "Formato de fotografia não suportado pelo executor. Envie matriz NumPy, PIL.Image ou grade RGB."
        )

    min_lado = int(REGRAS_MOTOR_CONFIG.get("resolucao_minima_lado", 4))
    max_lado = int(REGRAS_MOTOR_CONFIG.get("resolucao_maxima_lado_cpu", 4096))
    if largura < min_lado or altura < min_lado:
        raise ValueError(f"Resolução muito pequena ({largura}x{altura}). Mínimo exigido: {min_lado}px.")
    if largura > max_lado or altura > max_lado:
        raise ValueError(f"Resolução ({largura}x{altura}) excede o limite de segurança da CPU ({max_lado}px).")

    return imagem_entrada, largura, altura, modo_execucao


def obter_perfil_cpu_android(
    perfil_id: Optional[str] = None,
    opcoes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Resolvedor dos perfis reais de desempenho e memória para CPU Android.
    2. Para que serve: Selecionar e validar limites de resolução de trabalho, blocos e threads CPU ('rapido_cpu', 'equilibrado_cpu', 'alta_fidelidade_cpu').
    3. O que ela faz na imagem: Não toca nos pixels; define os parâmetros de execução segura em memória.
    4. Quando é executada: No início de generate_age_image e AgeModelExecutor.executar_transformacao_geometrica.
    5. Quais dados recebe: perfil_id opcional e dicionário opcoes com eventuais ajustes personalizados.
    6. Quais dados devolve: Dicionário normalizado com id, max_lado_trabalho_px, tamanho_bloco_px, num_threads_cpu, modo_interpolacao e liberar_buffers_intermediarios.
    7. Quais bibliotecas utiliza: os e typing (biblioteca padrão Python).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: max_lado_trabalho_px, tamanho_bloco_px, num_threads_cpu e liberar_buffers_intermediarios.
    10. Quais restrições possui: Impõe tetos seguros entre 4px..4096px, blocos 64px..512px e threads 1..8.
    11. O que pode acontecer se for modificada: Aceitar blocos minúsculos ou resoluções ilimitadas pode travar smartphones com pouca RAM.
    """
    padrao_id = str(REGRAS_MOTOR_CONFIG.get("perfil_cpu_padrao", "equilibrado_cpu"))
    chave = str(perfil_id or (opcoes or {}).get("perfil_cpu") or padrao_id)
    if chave not in PERFIS_CPU_ANDROID:
        chave = padrao_id if padrao_id in PERFIS_CPU_ANDROID else "equilibrado_cpu"

    perfil = dict(PERFIS_CPU_ANDROID[chave])
    opc = opcoes or {}
    if "max_lado_trabalho_px" in opc and opc["max_lado_trabalho_px"] is not None:
        perfil["max_lado_trabalho_px"] = int(opc["max_lado_trabalho_px"])
    if "tamanho_bloco_px" in opc and opc["tamanho_bloco_px"] is not None:
        perfil["tamanho_bloco_px"] = int(opc["tamanho_bloco_px"])
    if "num_threads_cpu" in opc and opc["num_threads_cpu"] is not None:
        perfil["num_threads_cpu"] = int(opc["num_threads_cpu"])
    if "liberar_buffers_intermediarios" in opc and opc["liberar_buffers_intermediarios"] is not None:
        perfil["liberar_buffers_intermediarios"] = bool(opc["liberar_buffers_intermediarios"])

    max_cpu = int(REGRAS_MOTOR_CONFIG.get("resolucao_maxima_lado_cpu", 4096))
    bloco_min = int(REGRAS_MOTOR_CONFIG.get("tamanho_bloco_min_px", 64))
    bloco_max = int(REGRAS_MOTOR_CONFIG.get("tamanho_bloco_max_px", 512))
    thr_min = int(REGRAS_MOTOR_CONFIG.get("threads_cpu_min", 1))
    thr_max = int(REGRAS_MOTOR_CONFIG.get("threads_cpu_max", 8))

    perfil["max_lado_trabalho_px"] = max(64, min(max_cpu, int(perfil["max_lado_trabalho_px"])))
    perfil["tamanho_bloco_px"] = max(bloco_min, min(bloco_max, int(perfil["tamanho_bloco_px"])))
    cpus_disp = os.cpu_count() or 4
    perfil["num_threads_cpu"] = max(thr_min, min(min(thr_max, max(2, cpus_disp)), int(perfil["num_threads_cpu"])))
    perfil["liberar_buffers_intermediarios"] = bool(perfil.get("liberar_buffers_intermediarios", True))
    return perfil


def configurar_threads_cpu_android(num_threads: int) -> Dict[str, Any]:
    """
    1. O que é essa função: Controlador real de paralelismo em CPU (cv2.setNumThreads) para evitar sobrecarga térmica/RAM.
    2. Para que serve: Limitar ou ajustar as threads do OpenCV conforme o perfil de CPU escolhido.
    3. O que ela faz na imagem: Não altera pixels; configura o agendador de threads local da CPU.
    4. Quando é executada: Antes de iniciar o processamento de blocos ou remapeamentos.
    5. Quais dados recebe: num_threads (int >= 1).
    6. Quais dados devolve: Dicionário com threads_configuradas, opencv_ativo e cpu_count_sistema.
    7. Quais bibliotecas utiliza: os, typing e cv2 (quando disponível).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Número máximo de threads de trabalho em CPU.
    10. Quais restrições possui: Nunca falha se OpenCV estiver ausente; limita entre 1 e threads_cpu_max.
    11. O que pode acontecer se for modificada: Usar threads ilimitadas em dispositivos antigos causa aquecimento e contenção de memória.
    """
    thr_min = int(REGRAS_MOTOR_CONFIG.get("threads_cpu_min", 1))
    thr_max = int(REGRAS_MOTOR_CONFIG.get("threads_cpu_max", 8))
    alvo = max(thr_min, min(thr_max, int(num_threads)))

    opencv_ativo = False
    if TEM_OPENCV and cv2 is not None:
        try:
            cv2.setNumThreads(alvo)
            opencv_ativo = True
        except Exception:
            opencv_ativo = False

    return {
        "threads_configuradas": alvo,
        "opencv_ativo": opencv_ativo,
        "cpu_count_sistema": os.cpu_count() or 1,
    }


def redimensionar_trabalho_adaptativo(
    imagem_entrada: Any,
    max_lado_trabalho: int,
) -> Tuple[Any, int, int, int, int, float, bool]:
    """
    1. O que é essa função: Redimensionador adaptativo inteligente de trabalho para proteger memória RAM em fotos de alta resolução (12 MP+).
    2. Para que serve: Limitar o maior lado da imagem em execução ao teto do perfil CPU escolhido, preservando proporção exata.
    3. O que ela faz na imagem: Quando max(largura, altura) > max_lado_trabalho, reduz suavemente com INTER_AREA/LANCZOS/bilinear; caso contrário mantém intacta.
    4. Quando é executada: Antes da alocação de grades float32 em generate_age_image e AgeModelExecutor.
    5. Quais dados recebe: imagem_entrada (np.ndarray, PIL.Image ou grade 2D RGB) e max_lado_trabalho (int).
    6. Quais dados devolve: (imagem_trabalho, largura_trab, altura_trab, largura_orig, altura_orig, fator_escala, foi_redimensionada).
    7. Quais bibliotecas utiliza: math, typing e opcionalmente cv2, PIL e numpy.
    8. Quais outras funções chama: verificar_resolucao_trabalho.
    9. Quais parâmetros controla: max_lado_trabalho e preservação da razão de aspecto.
    10. Quais restrições possui: Nunca amplia imagens pequenas; recusa imagens inválidas via verificar_resolucao_trabalho.
    11. O que pode acontecer se for modificada: Sem este redimensionamento adaptativo, fotos 4000x3000 consomem centenas de MB extras em buffers float32.
    """
    img_norm, orig_w, orig_h, _ = verificar_resolucao_trabalho(imagem_entrada)
    teto = max(64, int(max_lado_trabalho))
    maior_lado = max(orig_w, orig_h)
    if maior_lado <= teto:
        return img_norm, orig_w, orig_h, orig_w, orig_h, 1.0, False

    escala = float(teto) / float(maior_lado)
    nova_w = max(4, int(round(orig_w * escala)))
    nova_h = max(4, int(round(orig_h * escala)))

    if TEM_NUMPY and np is not None and hasattr(img_norm, "shape"):
        if TEM_OPENCV and cv2 is not None:
            img_redim = cv2.resize(img_norm, (nova_w, nova_h), interpolation=cv2.INTER_AREA)
        elif TEM_PILLOW and Image is not None:
            pil_tmp = Image.fromarray(img_norm[:, :, :3].astype(np.uint8), mode="RGB")
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BILINEAR)
            img_redim = np.array(pil_tmp.resize((nova_w, nova_h), resample=resample), dtype=np.uint8)
        else:
            ys = np.clip(np.rint(np.linspace(0, orig_h - 1, nova_h)).astype(np.int32), 0, orig_h - 1)
            xs = np.clip(np.rint(np.linspace(0, orig_w - 1, nova_w)).astype(np.int32), 0, orig_w - 1)
            img_redim = img_norm[np.ix_(ys, xs)].copy()
        return img_redim, nova_w, nova_h, orig_w, orig_h, round(escala, 4), True

    # Fallback em Python puro bilinear
    escala_x = float(orig_w - 1) / float(max(1, nova_w - 1))
    escala_y = float(orig_h - 1) / float(max(1, nova_h - 1))
    nova_grade: List[List[Tuple[int, int, int]]] = []
    for y in range(nova_h):
        sy = y * escala_y
        y0 = int(math.floor(sy))
        y1 = min(orig_h - 1, y0 + 1)
        wy = sy - y0
        linha: List[Tuple[int, int, int]] = []
        for x in range(nova_w):
            sx = x * escala_x
            x0 = int(math.floor(sx))
            x1 = min(orig_w - 1, x0 + 1)
            wx = sx - x0
            c00 = img_norm[y0][x0]
            c10 = img_norm[y0][x1]
            c01 = img_norm[y1][x0]
            c11 = img_norm[y1][x1]
            r = int(round((1 - wx) * (1 - wy) * c00[0] + wx * (1 - wy) * c10[0] + (1 - wx) * wy * c01[0] + wx * wy * c11[0]))
            g = int(round((1 - wx) * (1 - wy) * c00[1] + wx * (1 - wy) * c10[1] + (1 - wx) * wy * c01[1] + wx * wy * c11[1]))
            b = int(round((1 - wx) * (1 - wy) * c00[2] + wx * (1 - wy) * c10[2] + (1 - wx) * wy * c01[2] + wx * wy * c11[2]))
            linha.append((max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))))
        nova_grade.append(linha)
    return nova_grade, nova_w, nova_h, orig_w, orig_h, round(escala, 4), True


def liberar_buffers_cpu(forcado: bool = True) -> Dict[str, Any]:
    """
    1. O que é essa função: Liberador explícito de buffers intermediários de memória RAM entre etapas do pipeline.
    2. Para que serve: Reduzir o pico de memória durante execuções encadeadas no Android executando coleta de lixo controlada.
    3. O que ela faz na imagem: Não toca nos pixels; libera referências não utilizadas na RAM da CPU.
    4. Quando é executada: Após blocos pesados (remapeamento base, pele, facial, cabelo) quando liberar_buffers_intermediarios=True.
    5. Quais dados recebe: forcado (bool).
    6. Quais dados devolve: Dicionário com executado (bool) e objetos_coletados (int).
    7. Quais bibliotecas utiliza: gc e typing (biblioteca padrão Python).
    8. Quais outras funções chama: gc.collect.
    9. Quais parâmetros controla: Coleta geracional de memória Python/NumPy.
    10. Quais restrições possui: Nunca remove objetos ainda referenciados pelas etapas seguintes.
    11. O que pode acontecer se for modificada: Sem liberação controlada em aparelhos de 2–3 GB de RAM, buffers grandes acumulam até o fim do pipeline.
    """
    if not forcado:
        return {"executado": False, "objetos_coletados": 0}
    coletados = gc.collect()
    return {"executado": True, "objetos_coletados": int(coletados)}


def validar_e_filtrar_mascaras(
    mascaras: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """
    1. O que é essa função: Filtro e saneamento das máscaras enviadas ao motor.
    2. Para que serve: Separar máscaras bloqueadas (protegidas) das máscaras editáveis válidas.
    3. O que ela faz na imagem: Não altera pixels diretamente; define onde a edição é permitida ou proibida.
    4. Quando é executada: Logo após validar a fotografia em executar_transformacao_geometrica.
    5. Quais dados recebe: mascaras (lista de dicionários de máscaras).
    6. Quais dados devolve: (mascaras_bloqueadas, mascaras_editaveis, avisos_validacao).
    7. Quais bibliotecas utiliza: math e typing (padrão Python).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: centro_x, centro_y, raio_x, raio_y, margem_px, tolerancia e bloqueada.
    10. Quais restrições possui: Garante que nenhuma máscara com bloqueada=True entre na lista editável.
    11. O que pode acontecer se for modificada: Permitir bloqueada=True como editável quebraria a proteção.
    """
    avisos: List[str] = []
    bloqueadas: List[Dict[str, Any]] = []
    editaveis: List[Dict[str, Any]] = []
    protecao_obrigatoria = bool(REGRAS_MOTOR_CONFIG.get("protecao_obrigatoria_bloqueadas", True))

    for masc in mascaras:
        if not isinstance(masc, dict):
            avisos.append("Entrada de máscara ignorada por não ser um dicionário válido.")
            continue

        cx = float(masc.get("centro_x", 0.5))
        cy = float(masc.get("centro_y", 0.5))
        rx = float(masc.get("raio_x", 0.14))
        ry = float(masc.get("raio_y", 0.14))
        if any(math.isnan(v) or math.isinf(v) for v in (cx, cy, rx, ry)):
            avisos.append(f"Máscara '{masc.get('id_regiao', '?')}' ignorada por conter coordenadas inválidas.")
            continue

        copia = dict(masc)
        copia["centro_x"] = max(0.0, min(1.0, cx))
        copia["centro_y"] = max(0.0, min(1.0, cy))
        copia["raio_x"] = max(0.02, min(1.0, rx))
        copia["raio_y"] = max(0.02, min(1.0, ry))

        if copia.get("bloqueada", False) and protecao_obrigatoria:
            if copia.get("ativa", True) or copia.get("tracos"):
                bloqueadas.append(copia)
        elif copia.get("ativa", True):
            editaveis.append(copia)

    return bloqueadas, editaveis, avisos


def validar_e_filtrar_articulacoes(articulacoes: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    1. O que é essa função: Saneador dos pontos anatômicos de articulação.
    2. Para que serve: Remover pontos excluídos e manter coordenadas dentro da imagem [0.0, 1.0].
    3. O que ela faz na imagem: Define os centros reais (cx, cy) usados para escalar cada parte do corpo.
    4. Quando é executada: Antes de calcular os vetores de deformação regional.
    5. Quais dados recebe: articulacoes (lista de dicionários de articulações).
    6. Quais dados devolve: Mapa {id_ponto: dados_validos}.
    7. Quais bibliotecas utiliza: math e typing (padrão Python).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: x, y, regiao_associada e excluido.
    10. Quais restrições possui: Descarta pontos marcados com excluido=True ou valores NaN.
    11. O que pode acontecer se for modificada: Coordenadas fora de [0, 1] puxam regiões para fora da foto.
    """
    mapa: Dict[str, Dict[str, Any]] = {}
    for art in articulacoes:
        if (
            not isinstance(art, dict)
            or "id_ponto" not in art
            or art.get("excluido", False)
            or art.get("visivel", True) is False
        ):
            continue
        x = float(art.get("x", 0.5))
        y = float(art.get("y", 0.5))
        if math.isnan(x) or math.isnan(y) or math.isinf(x) or math.isinf(y):
            continue
        limpo = dict(art)
        limpo["x"] = max(0.0, min(1.0, x))
        limpo["y"] = max(0.0, min(1.0, y))
        mapa[str(art["id_ponto"])] = limpo
    return mapa


def aplicar_restricoes_de_seguranca(
    fator_escala_x: float,
    fator_escala_y: float,
    deslocamento_y: float,
    limite_deformacao: float,
    intensidade_global: float,
) -> Tuple[float, float, float, List[str]]:
    """
    1. O que é essa função: Limitador matemático de segurança para escala e deslocamento.
    2. Para que serve: Aplicar os tetos de deformação, intensidade e redimensionamento de uma região.
    3. O que ela faz na imagem: Garante que nenhuma parte do corpo seja encolhida a zero ou esticada demais.
    4. Quando é executada: Para cada região mascarada antes do remapeamento de pixels.
    5. Quais dados recebe: fator_escala_x, fator_escala_y, deslocamento_y, limite_deformacao, intensidade_global.
    6. Quais dados devolve: Tupla (escala_x_segura, escala_y_segura, desloc_y_seguro, avisos).
    7. Quais bibliotecas utiliza: math e typing (padrão Python).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: limite_deformacao_min/max, escala_minima/maxima_segura, intensidade e deslocamento.
    10. Quais restrições possui: Impede inversão de malha (escala <= 0) e desvios além do teto configurado.
    11. O que pode acontecer se for modificada: Limites muito altos causam rasgões e serrilhado visível na foto.
    """
    avisos: List[str] = []
    lim_min = float(REGRAS_MOTOR_CONFIG.get("limite_deformacao_min", 0.02))
    lim_max = float(REGRAS_MOTOR_CONFIG.get("limite_deformacao_max", 0.35))
    int_min = float(REGRAS_MOTOR_CONFIG.get("intensidade_minima", 0.0))
    int_max = float(REGRAS_MOTOR_CONFIG.get("intensidade_maxima", 1.5))
    esc_min = max(0.25, float(REGRAS_MOTOR_CONFIG.get("escala_minima_segura", 0.65)))
    esc_max = min(1.75, float(REGRAS_MOTOR_CONFIG.get("escala_maxima_segura", 1.35)))
    fator_desloc_max = float(REGRAS_MOTOR_CONFIG.get("fator_deslocamento_y_max", 0.50))

    teto = max(lim_min, min(lim_max, float(limite_deformacao)))
    intensidade = max(int_min, min(int_max, float(intensidade_global)))

    delta_x = (float(fator_escala_x) - 1.0) * intensidade
    delta_y = (float(fator_escala_y) - 1.0) * intensidade
    delta_desloc_y = float(deslocamento_y) * intensidade

    if abs(delta_x) > teto:
        avisos.append(f"Delta horizontal ({delta_x:.3f}) limitado ao teto de segurança ({teto:.3f}).")
        delta_x = math.copysign(teto, delta_x)

    if abs(delta_y) > teto:
        avisos.append(f"Delta vertical ({delta_y:.3f}) limitado ao teto de segurança ({teto:.3f}).")
        delta_y = math.copysign(teto, delta_y)

    limite_desloc = teto * fator_desloc_max
    if abs(delta_desloc_y) > limite_desloc:
        delta_desloc_y = math.copysign(limite_desloc, delta_desloc_y)

    escala_x_segura = max(esc_min, min(esc_max, 1.0 + delta_x))
    escala_y_segura = max(esc_min, min(esc_max, 1.0 + delta_y))
    return escala_x_segura, escala_y_segura, delta_desloc_y, avisos


def calcular_peso_protecao_pixel(
    valor_mascara: float,
    peso_bloqueio: float,
    tolerancia: float,
    suavizacao_borda: float,
) -> float:
    """
    1. O que é essa função: Calculador do peso final de atuação (0.0 a 1.0) sobre um pixel.
    2. Para que serve: Suavizar a transição da máscara com curva Hermite e zerar áreas bloqueadas.
    3. O que ela faz na imagem: Cria bordas graduais sem degrau e impede edição em áreas protegidas.
    4. Quando é executada: Durante a geração da malha de remapeamento de cada pixel.
    5. Quais dados recebe: valor_mascara (0..1), peso_bloqueio (0..1), tolerancia e suavizacao_borda.
    6. Quais dados devolve: Peso float entre 0.0 (inalterado) e 1.0 (atuação máxima).
    7. Quais bibliotecas utiliza: Padrão Python (cálculo numérico direto).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: tolerancia_minima/maxima, suavizacao_minima/maxima e protecao_obrigatoria_bloqueadas.
    10. Quais restrições possui: Retorna obrigatoriamente 0.0 quando peso_bloqueio >= 0.99.
    11. O que pode acontecer se for modificada: Reduzir proteção ou suavização causa invasão em áreas bloqueadas ou costuras.
    """
    if bool(REGRAS_MOTOR_CONFIG.get("protecao_obrigatoria_bloqueadas", True)) and peso_bloqueio >= 0.99:
        return 0.0

    tol_min = float(REGRAS_MOTOR_CONFIG.get("tolerancia_minima", 0.0))
    tol_max = float(REGRAS_MOTOR_CONFIG.get("tolerancia_maxima", 0.8))
    tol = max(tol_min, min(tol_max, float(tolerancia)))
    if valor_mascara <= tol:
        return 0.0

    normalizado = (valor_mascara - tol) / max(1e-5, 1.0 - tol)
    normalizado = max(0.0, min(1.0, normalizado))

    suave = normalizado * normalizado * (3.0 - 2.0 * normalizado)
    s_min = float(REGRAS_MOTOR_CONFIG.get("suavizacao_minima", 0.0))
    s_max = float(REGRAS_MOTOR_CONFIG.get("suavizacao_maxima", 1.0))
    fator_suav = max(s_min, min(s_max, float(suavizacao_borda)))
    peso = (1.0 - fator_suav) * normalizado + fator_suav * suave

    if bool(REGRAS_MOTOR_CONFIG.get("protecao_obrigatoria_bloqueadas", True)):
        return max(0.0, min(1.0, peso * (1.0 - peso_bloqueio)))
    return max(0.0, min(1.0, peso))


def interpolar_bilinear_grade(
    pixels_rgb: List[List[Tuple[int, int, int]]],
    largura: int,
    altura: int,
    x_origem: float,
    y_origem: float,
) -> Tuple[int, int, int]:
    """
    1. O que é essa função: Interpolador bilinear de pixels RGB em Python puro.
    2. Para que serve: Amostrar cores suaves em coordenadas fracionárias durante deformações.
    3. O que ela faz na imagem: Mistura ponderadamente os 4 pixels vizinhos da imagem original para formar o pixel final.
    4. Quando é executada: Para cada pixel da imagem de saída quando NumPy/OpenCV não estão ativos.
    5. Quais dados recebe: Grade 2D pixels_rgb, largura, altura, coordenadas fracionárias x_origem e y_origem.
    6. Quais dados devolve: Tupla (R, G, B) com inteiros entre 0 e 255.
    7. Quais bibliotecas utiliza: math e typing (padrão Python).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Limites espaciais [0, largura-1] e [0, altura-1] e faixa RGB [0, 255].
    10. Quais restrições possui: Impede índices fora da grade e estanca valores fora de 0..255.
    11. O que pode acontecer se for modificada: Alterar os pesos de interpolação gera pixelização, desfoque ou troca de cores.
    """
    x_c = max(0.0, min(float(largura - 1), x_origem))
    y_c = max(0.0, min(float(altura - 1), y_origem))

    x0 = int(math.floor(x_c))
    y0 = int(math.floor(y_c))
    x1 = min(largura - 1, x0 + 1)
    y1 = min(altura - 1, y0 + 1)

    dx = x_c - x0
    dy = y_c - y0

    c00 = pixels_rgb[y0][x0]
    c10 = pixels_rgb[y0][x1]
    c01 = pixels_rgb[y1][x0]
    c11 = pixels_rgb[y1][x1]

    r = int(round((1 - dx) * (1 - dy) * c00[0] + dx * (1 - dy) * c10[0] + (1 - dx) * dy * c01[0] + dx * dy * c11[0]))
    g = int(round((1 - dx) * (1 - dy) * c00[1] + dx * (1 - dy) * c10[1] + (1 - dx) * dy * c01[1] + dx * dy * c11[1]))
    b = int(round((1 - dx) * (1 - dy) * c00[2] + dx * (1 - dy) * c10[2] + (1 - dx) * dy * c01[2] + dx * dy * c11[2]))

    return (
        max(0, min(255, r)),
        max(0, min(255, g)),
        max(0, min(255, b)),
    )


class AgeModelExecutor:
    """
    Classe principal do executor geométrico local em CPU do STUDIO ANDROID CPU.
    Orquestra validação da fotografia, cálculo de proteções, remapeamento inverso
    por região mascarada e interpolação de saída com registro técnico completo.
    """

    def executar_transformacao_geometrica(
        self,
        imagem_entrada: Any,
        parametros_idade: Dict[str, Any],
        mascaras: List[Dict[str, Any]],
        articulacoes: List[Dict[str, Any]],
        opcoes: Dict[str, Any],
        callback_progresso: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        """
        1. O que é essa função: Executor principal das transformações geométricas sobre os pixels da fotografia.
        2. Para que serve: Aplicar os parâmetros geométricos da idade selecionada dentro das máscaras pintadas.
        3. O que ela faz na imagem: Constrói mapas de proteção, calcula deformação inversa por região e remapeia pixels por interpolação.
        4. Quando é executada: Chamada por engine/age_engine.py ao clicar em 'Aplicar filtro e Gerar imagem'.
        5. Quais dados recebe: imagem_entrada, parametros_idade (1..60), mascaras, articulacoes, opcoes e callback_progresso.
        6. Quais dados devolve: Dicionário com imagem_saida, operacoes_executadas, redimensionamentos, interpolacoes, avisos_restricoes e métricas.
        7. Quais bibliotecas utiliza: math, time, typing e opcionalmente numpy/cv2/PIL.
        8. Quais outras funções chama: verificar_resolucao_trabalho, validar_e_filtrar_mascaras, validar_e_filtrar_articulacoes, aplicar_restricoes_de_seguranca, calcular_peso_protecao_pixel, interpolar_bilinear_grade.
        9. Quais parâmetros controla: intensidade_global, interpolacao, limite_por_grupo, margens, suavização e proteção de bloqueadas.
        10. Quais restrições possui: Todas as 16 restrições centralizadas em RESTRICOES_MOTOR e REGRAS_MOTOR_CONFIG.
        11. O que pode acontecer se for modificada: Alterar a fórmula de mapeamento inverso muda diretamente como o corpo é alongado ou reduzido.
        """
        inicio = time.perf_counter()
        operacoes_executadas: List[str] = []
        redimensionamentos: List[Dict[str, Any]] = []
        interpolacoes: List[str] = []
        avisos: List[str] = []

        if callback_progresso:
            callback_progresso(10, "Validando formato da fotografia e configurando perfil CPU Android")

        perfil_cpu = obter_perfil_cpu_android(opcoes.get("perfil_cpu"), opcoes)
        info_threads = configurar_threads_cpu_android(perfil_cpu["num_threads_cpu"])
        imagem_normalizada, orig_w, orig_h, modo_execucao = verificar_resolucao_trabalho(imagem_entrada)
        (
            imagem_normalizada,
            largura,
            altura,
            orig_w,
            orig_h,
            escala_trabalho,
            foi_redimensionada_trabalho,
        ) = redimensionar_trabalho_adaptativo(imagem_normalizada, perfil_cpu["max_lado_trabalho_px"])
        usa_numpy = TEM_NUMPY and hasattr(imagem_normalizada, "shape")
        if foi_redimensionada_trabalho:
            operacoes_executadas.append(
                f"Redimensionamento adaptativo ({orig_w}x{orig_h} -> {largura}x{altura}, perfil={perfil_cpu['id']}, threads={info_threads['threads_configuradas']}) via {modo_execucao}"
            )
        else:
            operacoes_executadas.append(
                f"Normalização de entrada ({largura}x{altura}, perfil={perfil_cpu['id']}, threads={info_threads['threads_configuradas']}) via {modo_execucao}"
            )

        # Importação local evita dependência circular com engine/body_proportions.py
        from engine.body_proportions import (
            construir_mapa_isolamento_fundo_corporal,
            extrair_segmentos_osseos_corporais,
        )

        intensidade_global = float(opcoes.get("intensidade_global", 1.0))
        mapa_articulacoes = validar_e_filtrar_articulacoes(articulacoes)
        mascaras_bloqueadas, mascaras_editaveis, avisos_mascaras = validar_e_filtrar_mascaras(mascaras)
        avisos.extend(avisos_mascaras)

        if callback_progresso:
            callback_progresso(30, "Calculando referenciais ósseos, isolamento de fundo e limites de segurança")

        info_ossos = extrair_segmentos_osseos_corporais(articulacoes, mascaras_editaveis, largura, altura)
        segmentos_por_regiao = info_ossos["segmentos_por_regiao"]
        proteger_fundo = max(0.0, min(1.0, float(opcoes.get("proteger_fundo", 0.85))))
        proteger_roupas = max(0.0, min(1.0, float(opcoes.get("proteger_roupas", 0.35))))
        continuidade_juntas = max(0.0, min(1.0, float(opcoes.get("preservacao_continuidade_juntas", 0.78))))

        transformacoes_regionais: List[Dict[str, Any]] = []
        mascaras_para_isolamento: List[Dict[str, Any]] = []
        regioes_perfil = parametros_idade.get("regioes", {})
        limites_grupo = REGRAS_MOTOR_CONFIG.get("limite_por_grupo", {})
        margem_padrao = float(REGRAS_MOTOR_CONFIG.get("margem_padrao_px", 8.0))

        for masc in mascaras_editaveis:
            id_regiao = masc.get("id_regiao", "")
            definicao = MAPA_REGIOES_POR_ID.get(id_regiao)
            grupo = definicao.grupo_parametro if definicao else masc.get("grupo_parametro", "tronco")
            params_grupo = regioes_perfil.get(grupo, {})

            if not params_grupo:
                avisos.append(f"Região '{id_regiao}' sem parâmetros no perfil de idade; ignorada com segurança.")
                continue

            seg_osso = segmentos_por_regiao.get(id_regiao)
            if seg_osso is not None and seg_osso.get("tem_osso_real"):
                centro_x = float(seg_osso["cx"])
                centro_y = float(seg_osso["cy"])
            else:
                centro_x = float(masc.get("centro_x", 0.5)) * largura
                centro_y = float(masc.get("centro_y", 0.5)) * altura
                for art in mapa_articulacoes.values():
                    if art.get("regiao_associada") == id_regiao:
                        centro_x = float(art.get("x", 0.5)) * largura
                        centro_y = float(art.get("y", 0.5)) * altura
                        break

            raio_x = max(12.0, float(masc.get("raio_x", 0.14)) * largura)
            raio_y = max(12.0, float(masc.get("raio_y", 0.14)) * altura)

            if seg_osso is not None:
                ux = float(seg_osso["ux"])
                uy = float(seg_osso["uy"])
                vx = float(seg_osso["vx"])
                vy = float(seg_osso["vy"])
                comprimento_px = max(12.0, float(seg_osso["comprimento_px"]))
                tem_osso_real = bool(seg_osso["tem_osso_real"])
                junta_a = seg_osso.get("junta_a")
                junta_b = seg_osso.get("junta_b")
                angulo_graus = float(seg_osso.get("angulo_graus", 90.0))
            else:
                ux, uy = 0.0, 1.0
                vx, vy = 1.0, 0.0
                comprimento_px = max(14.0, raio_y * 1.5)
                tem_osso_real = False
                junta_a = None
                junta_b = None
                angulo_graus = 90.0

            fator_largura = float(params_grupo.get("largura", 1.0))
            fator_altura = float(params_grupo.get("altura", 1.0))
            desloc_y = float(params_grupo.get("deslocamento_y", 0.0))
            teto_grupo = float(limites_grupo.get(grupo, 0.35))
            limite_def = min(
                teto_grupo,
                float(masc.get("limite_deformacao", params_grupo.get("limite_deformacao", 0.22))),
            )
            intens_masc = float(masc.get("intensidade", params_grupo.get("intensidade", 0.7)))

            escala_x, escala_y, desloc_y_seguro, avisos_reg = aplicar_restricoes_de_seguranca(
                fator_largura,
                fator_altura,
                desloc_y,
                limite_def,
                intensidade_global * intens_masc,
            )
            avisos.extend(avisos_reg)

            margem_reg = float(masc.get("margem_px", margem_padrao))
            rx_tot = raio_x + margem_reg
            ry_tot = raio_y + margem_reg
            if tem_osso_real:
                ry_tot = max(ry_tot, comprimento_px * 0.55 + margem_reg)
            raio_y_cull = max(ry_tot, math.hypot(rx_tot * vy, ry_tot * uy) + 2.0)

            mascaras_para_isolamento.append(masc)
            transformacoes_regionais.append(
                {
                    "id_regiao": id_regiao,
                    "grupo_parametro": grupo,
                    "centro_x": centro_x,
                    "centro_y": centro_y,
                    "raio_x": raio_x,
                    "raio_y": raio_y,
                    "ry_osso_ef": ry_tot - margem_reg,
                    "raio_y_cull": raio_y_cull,
                    "ux": ux,
                    "uy": uy,
                    "vx": vx,
                    "vy": vy,
                    "comprimento_px": comprimento_px,
                    "tem_osso_real": tem_osso_real,
                    "junta_a": junta_a,
                    "junta_b": junta_b,
                    "angulo_graus": angulo_graus,
                    "escala_x": escala_x,
                    "escala_y": escala_y,
                    "desloc_y": desloc_y_seguro * altura,
                    "margem_px": margem_reg,
                    "suavizacao": float(masc.get("suavizacao_borda", params_grupo.get("suavizacao", 0.6))),
                    "tolerancia": float(masc.get("tolerancia", 0.05)),
                    "area_protecao": float(masc.get("area_protecao", 0.25)),
                }
            )
            redimensionamentos.append(
                {
                    "regiao": id_regiao,
                    "escala_x_aplicada": round(escala_x, 4),
                    "escala_y_aplicada": round(escala_y, 4),
                    "centro_px": [round(centro_x, 1), round(centro_y, 1)],
                    "osso": [junta_a, junta_b] if tem_osso_real else None,
                    "angulo_graus": angulo_graus,
                }
            )

        if not transformacoes_regionais:
            operacoes_executadas.append("Nenhuma máscara ativa editável informada; imagem original preservada")
            tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
            return {
                "imagem_saida": imagem_normalizada,
                "operacoes_executadas": operacoes_executadas,
                "redimensionamentos": redimensionamentos,
                "interpolacoes": interpolacoes,
                "avisos_restricoes": avisos,
                "tempo_ms": tempo_ms,
                "resolucao_original": [orig_w, orig_h],
                "resolucao_final": [largura, altura],
                "perfil_cpu_aplicado": perfil_cpu,
                "corporal_articulado_resumo": {
                    "fonte_esqueleto": info_ossos["fonte_esqueleto"],
                    "total_ossos_reais": info_ossos["total_ossos_reais"],
                    "ossos_ativos": info_ossos["ossos_ativos"],
                    "protecao_fundo_ativa": proteger_fundo > 0.05,
                    "proteger_roupas": proteger_roupas,
                    "pixels_fundo_protegidos": 0,
                    "usou_contorno_pessoa": False,
                },
                "otimizacao_cpu": {
                    "perfil_id": perfil_cpu["id"],
                    "threads_configuradas": info_threads["threads_configuradas"],
                    "tamanho_bloco_px": perfil_cpu["tamanho_bloco_px"],
                    "blocos_processados": 0,
                    "foi_redimensionada_trabalho": foi_redimensionada_trabalho,
                    "escala_trabalho": escala_trabalho,
                    "buffers_liberados_objetos": 0,
                },
            }

        iso_res = construir_mapa_isolamento_fundo_corporal(
            imagem_normalizada,
            largura,
            altura,
            mascaras_para_isolamento,
            pontos_mediapipe=opcoes.get("analise_mediapipe"),
            peso_protecao_fundo=proteger_fundo,
            peso_protecao_roupas=proteger_roupas,
            retornar_numpy=usa_numpy,
        )
        mapa_isolamento = iso_res["mapa_isolamento"]

        if callback_progresso:
            callback_progresso(60, "Executando remapeamento geométrico articulado em blocos na CPU")

        modos_permitidos = REGRAS_MOTOR_CONFIG.get("modos_interpolacao_permitidos", ["bilinear", "bicubica", "spline_scipy"])
        metodo_interp = str(opcoes.get("interpolacao", perfil_cpu.get("modo_interpolacao", REGRAS_MOTOR_CONFIG.get("modo_interpolacao_padrao", "bilinear"))))
        if metodo_interp not in modos_permitidos:
            avisos.append(f"Modo de interpolação '{metodo_interp}' inválido; ajustado para 'bilinear'.")
            metodo_interp = "bilinear"

        tamanho_bloco = int(perfil_cpu["tamanho_bloco_px"])
        blocos_processados = 0
        objetos_liberados = 0
        dobras_jacobiano_total = 0
        jacobiano_minimo_global = 1.0
        pixels_jacobiano_avaliados = 0

        interpolacoes.append(f"Interpolação {metodo_interp} com suavização Hermite e normalização multi-articular")
        operacoes_executadas.append(
            f"Aplicação de transformação articulada ({info_ossos['fonte_esqueleto']}, ossos_reais={info_ossos['total_ossos_reais']}, fundo_protegido={iso_res['protecao_fundo_ativa']}) em {len(transformacoes_regionais)} região(ões) (blocos de {tamanho_bloco}px)"
        )

        if usa_numpy and np is not None:
            imagem_saida = np.empty_like(imagem_normalizada)
            mapa_iso_np = np.asarray(mapa_isolamento, dtype=np.float32)
            usa_suav_campo_scipy = bool(TEM_SCIPY and scipy_ndimage is not None and len(transformacoes_regionais) > 1)
            sigma_campo = max(0.8, min(3.0, min(largura, altura) * 0.004)) if usa_suav_campo_scipy else 0.0
            pad_bloco = int(math.ceil(sigma_campo * 3.0)) if usa_suav_campo_scipy else 0

            for y_ini in range(0, altura, tamanho_bloco):
                y_fim = min(altura, y_ini + tamanho_bloco)
                y_pad_ini = max(0, y_ini - pad_bloco)
                y_pad_fim = min(altura, y_fim + pad_bloco)
                bloco_h_pad = y_pad_fim - y_pad_ini
                blocos_processados += 1

                tr_ativas_bloco = [
                    tr
                    for tr in transformacoes_regionais
                    if not (
                        (tr["centro_y"] + tr["raio_y_cull"]) < y_pad_ini
                        or (tr["centro_y"] - tr["raio_y_cull"]) > y_pad_fim
                    )
                ]

                if not tr_ativas_bloco:
                    imagem_saida[y_ini:y_fim] = imagem_normalizada[y_ini:y_fim]
                    continue

                grade_y, grade_x = np.mgrid[y_pad_ini:y_pad_fim, 0:largura].astype(np.float32)
                desloc_x_acc = np.zeros((bloco_h_pad, largura), dtype=np.float32)
                desloc_y_acc = np.zeros((bloco_h_pad, largura), dtype=np.float32)
                peso_soma_bloco = np.zeros((bloco_h_pad, largura), dtype=np.float32)
                iso_pad = mapa_iso_np[y_pad_ini:y_pad_fim]

                peso_protegido = np.zeros((bloco_h_pad, largura), dtype=np.float32)
                for bloq in mascaras_bloqueadas:
                    tracos_b = bloq.get("tracos") or []
                    if isinstance(tracos_b, list) and len(tracos_b) > 0 and TEM_OPENCV and cv2 is not None:
                        canvas_b = np.zeros((bloco_h_pad, largura), dtype=np.float32)
                        escala_c = max(0.05, largura / 540.0)
                        marg_b = int(max(2.0, float(bloq.get("margem_px", margem_padrao))))
                        for tr_b in tracos_b:
                            tx = int(round(float(tr_b.get("x", 0.5)) * largura))
                            ty = int(round(float(tr_b.get("y", 0.5)) * altura)) - y_pad_ini
                            rad = max(2, int(round(float(tr_b.get("r", 24.0)) * escala_c + marg_b)))
                            if -rad <= ty <= bloco_h_pad + rad:
                                cv2.circle(canvas_b, (tx, ty), rad, 1.0, -1)
                        peso_protegido = np.maximum(peso_protegido, canvas_b)
                    else:
                        bx = float(bloq.get("centro_x", 0.5)) * largura
                        by = float(bloq.get("centro_y", 0.5)) * altura
                        brx = max(8.0, float(bloq.get("raio_x", 0.12)) * largura + float(bloq.get("margem_px", margem_padrao)))
                        bry = max(8.0, float(bloq.get("raio_y", 0.12)) * altura + float(bloq.get("margem_px", margem_padrao)))
                        if not ((by + bry) < y_pad_ini or (by - bry) > y_pad_fim):
                            dist_b = ((grade_x - bx) / brx) ** 2 + ((grade_y - by) / bry) ** 2
                            peso_b = np.clip(1.0 - dist_b, 0.0, 1.0)
                            peso_protegido = np.maximum(peso_protegido, peso_b)

                for tr in tr_ativas_bloco:
                    rx = tr["raio_x"] + tr["margem_px"]
                    ry = tr["ry_osso_ef"] + tr["margem_px"]
                    dx_c = grade_x - tr["centro_x"]
                    dy_c = grade_y - tr["centro_y"]
                    proj_v = dx_c * tr["vx"] + dy_c * tr["vy"]
                    proj_u = dx_c * tr["ux"] + dy_c * tr["uy"]

                    dx_norm = proj_v / max(1.0, rx)
                    dy_norm = proj_u / max(1.0, ry)
                    dist2 = dx_norm ** 2 + dy_norm ** 2

                    peso_bruto = np.clip(1.0 - dist2, 0.0, 1.0)
                    peso_suave = peso_bruto * peso_bruto * (3.0 - 2.0 * peso_bruto)
                    peso_final = peso_suave * (1.0 - peso_protegido) * iso_pad

                    if tr["tem_osso_real"] and continuidade_juntas > 0.01:
                        meio_osso = max(6.0, tr["comprimento_px"] * 0.55)
                        dist_norm_cap = np.clip(np.abs(proj_u) / meio_osso, 0.0, 1.25)
                        taper = np.clip(1.0 - 0.35 * continuidade_juntas * (dist_norm_cap ** 2), 0.55, 1.0).astype(np.float32)
                        peso_final = peso_final * taper

                    desloc_u = tr["desloc_y"] * tr["uy"]
                    alvo_v = proj_v / tr["escala_x"]
                    alvo_u = (proj_u - desloc_u) / tr["escala_y"]
                    alvo_x = tr["centro_x"] + alvo_v * tr["vx"] + alvo_u * tr["ux"]
                    alvo_y = tr["centro_y"] + alvo_v * tr["vy"] + alvo_u * tr["uy"]

                    desloc_x_acc += peso_final * (alvo_x - grade_x)
                    desloc_y_acc += peso_final * (alvo_y - grade_y)
                    peso_soma_bloco += peso_final

                fator_norm = np.where(peso_soma_bloco > 1.0, 1.0 / np.maximum(1.0, peso_soma_bloco), 1.0).astype(np.float32)
                mapa_src_x = grade_x + desloc_x_acc * fator_norm
                mapa_src_y = grade_y + desloc_y_acc * fator_norm

                if usa_suav_campo_scipy and scipy_ndimage is not None:
                    dx_campo = mapa_src_x - grade_x
                    dy_campo = mapa_src_y - grade_y
                    dx_suave = scipy_ndimage.gaussian_filter(dx_campo, sigma=sigma_campo)
                    dy_suave = scipy_ndimage.gaussian_filter(dy_campo, sigma=sigma_campo)
                    mascara_livre = (peso_protegido < 0.99).astype(np.float32)
                    mapa_src_x = grade_x + dx_suave * mascara_livre
                    mapa_src_y = grade_y + dy_suave * mascara_livre

                rec_ini = y_ini - y_pad_ini
                rec_fim = rec_ini + (y_fim - y_ini)
                mapa_x_bloco = mapa_src_x[rec_ini:rec_fim]
                mapa_y_bloco = mapa_src_y[rec_ini:rec_fim]
                peso_prot_bloco = peso_protegido[rec_ini:rec_fim]

                if mapa_x_bloco.shape[0] >= 3 and largura >= 3:
                    jxx = 0.5 * (mapa_x_bloco[1:-1, 2:] - mapa_x_bloco[1:-1, :-2])
                    jxy = 0.5 * (mapa_x_bloco[2:, 1:-1] - mapa_x_bloco[:-2, 1:-1])
                    jyx = 0.5 * (mapa_y_bloco[1:-1, 2:] - mapa_y_bloco[1:-1, :-2])
                    jyy = 0.5 * (mapa_y_bloco[2:, 1:-1] - mapa_y_bloco[:-2, 1:-1])
                    det_j = jxx * jyy - jxy * jyx
                    val_j = peso_prot_bloco[1:-1, 1:-1] < 0.99
                    n_j = int(np.sum(val_j))
                    if n_j > 0:
                        pixels_jacobiano_avaliados += n_j
                        dobras_jacobiano_total += int(np.sum(val_j & (det_j <= 0.0)))
                        jacobiano_minimo_global = min(jacobiano_minimo_global, float(np.min(det_j[val_j])))

                if metodo_interp == "spline_scipy" and TEM_SCIPY and scipy_ndimage is not None:
                    canais = [
                        scipy_ndimage.map_coordinates(
                            imagem_normalizada[:, :, c].astype(np.float32),
                            [mapa_y_bloco, mapa_x_bloco],
                            order=3,
                            mode="nearest",
                        )
                        for c in range(3)
                    ]
                    bloco_out = np.clip(np.rint(np.stack(canais, axis=-1)), 0, 255).astype(np.uint8)
                elif TEM_OPENCV and cv2 is not None:
                    interp_flag = cv2.INTER_CUBIC if metodo_interp in ("bicubica", "spline_scipy") else cv2.INTER_LINEAR
                    bloco_out = cv2.remap(
                        imagem_normalizada,
                        mapa_x_bloco,
                        mapa_y_bloco,
                        interpolation=interp_flag,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                else:
                    x0 = np.clip(np.floor(mapa_x_bloco).astype(np.int32), 0, largura - 1)
                    y0 = np.clip(np.floor(mapa_y_bloco).astype(np.int32), 0, altura - 1)
                    x1 = np.clip(x0 + 1, 0, largura - 1)
                    y1 = np.clip(y0 + 1, 0, altura - 1)
                    wx = np.clip(mapa_x_bloco - x0, 0.0, 1.0)[..., None]
                    wy = np.clip(mapa_y_bloco - y0, 0.0, 1.0)[..., None]

                    c00 = imagem_normalizada[y0, x0].astype(np.float32)
                    c10 = imagem_normalizada[y0, x1].astype(np.float32)
                    c01 = imagem_normalizada[y1, x0].astype(np.float32)
                    c11 = imagem_normalizada[y1, x1].astype(np.float32)

                    interpolado = (
                        (1 - wx) * (1 - wy) * c00
                        + wx * (1 - wy) * c10
                        + (1 - wx) * wy * c01
                        + wx * wy * c11
                    )
                    bloco_out = np.clip(np.rint(interpolado), 0, 255).astype(np.uint8)

                if np.any(peso_prot_bloco >= 0.99):
                    mascara_bloq_3 = (peso_prot_bloco >= 0.99)[..., None]
                    bloco_out = np.where(mascara_bloq_3, imagem_normalizada[y_ini:y_fim], bloco_out)

                imagem_saida[y_ini:y_fim] = bloco_out
                del grade_y, grade_x, desloc_x_acc, desloc_y_acc, peso_soma_bloco, mapa_src_x, mapa_src_y, peso_protegido, bloco_out

            del mapa_iso_np

            if usa_suav_campo_scipy:
                operacoes_executadas.append("Campo de deslocamento suavizado em blocos com scipy.ndimage.gaussian_filter")
            if metodo_interp == "spline_scipy" and TEM_SCIPY and scipy_ndimage is not None:
                operacoes_executadas.append("Remapeamento final executado em blocos com scipy.ndimage.map_coordinates (spline cúbica)")
            elif TEM_OPENCV and cv2 is not None:
                operacoes_executadas.append("Remapeamento final executado em blocos com cv2.remap")
            else:
                operacoes_executadas.append("Remapeamento final executado em blocos com interpolador bilinear NumPy")
        else:
            imagem_saida: List[List[Tuple[int, int, int]]] = []
            for y_ini in range(0, altura, tamanho_bloco):
                y_fim = min(altura, y_ini + tamanho_bloco)
                blocos_processados += 1
                tr_ativas_bloco = [
                    tr
                    for tr in transformacoes_regionais
                    if not (
                        (tr["centro_y"] + tr["raio_y_cull"]) < y_ini
                        or (tr["centro_y"] - tr["raio_y_cull"]) > y_fim
                    )
                ]
                if not tr_ativas_bloco:
                    for y in range(y_ini, y_fim):
                        imagem_saida.append([tuple(px) for px in imagem_normalizada[y]])
                    continue

                mapa_src_bloco_x: List[List[float]] = []
                mapa_src_bloco_y: List[List[float]] = []
                prot_bloco_py: List[List[float]] = []

                for y in range(y_ini, y_fim):
                    linha_saida: List[Tuple[int, int, int]] = []
                    linha_sx: List[float] = []
                    linha_sy: List[float] = []
                    linha_pr: List[float] = []
                    linha_iso = mapa_isolamento[y]
                    for x in range(largura):
                        peso_bloq_max = 0.0
                        for bloq in mascaras_bloqueadas:
                            bx = float(bloq.get("centro_x", 0.5)) * largura
                            by = float(bloq.get("centro_y", 0.5)) * altura
                            brx = max(4.0, float(bloq.get("raio_x", 0.12)) * largura + float(bloq.get("margem_px", 4.0)))
                            bry = max(4.0, float(bloq.get("raio_y", 0.12)) * altura + float(bloq.get("margem_px", 4.0)))
                            dist_b = ((x - bx) / brx) ** 2 + ((y - by) / bry) ** 2
                            if dist_b < 1.0:
                                peso_bloq_max = max(peso_bloq_max, 1.0 - dist_b)

                        iso_px = linha_iso[x]
                        dx_acc = 0.0
                        dy_acc = 0.0
                        peso_soma = 0.0

                        for tr in tr_ativas_bloco:
                            rx = tr["raio_x"] + tr["margem_px"]
                            ry = tr["ry_osso_ef"] + tr["margem_px"]
                            dx_c = float(x) - tr["centro_x"]
                            dy_c = float(y) - tr["centro_y"]
                            proj_v = dx_c * tr["vx"] + dy_c * tr["vy"]
                            proj_u = dx_c * tr["ux"] + dy_c * tr["uy"]
                            dist2 = (proj_v / max(1.0, rx)) ** 2 + (proj_u / max(1.0, ry)) ** 2
                            if dist2 < 1.0:
                                valor_bruto = 1.0 - dist2
                                peso = (
                                    calcular_peso_protecao_pixel(
                                        valor_bruto,
                                        peso_bloq_max,
                                        tr["tolerancia"],
                                        tr["suavizacao"],
                                    )
                                    * iso_px
                                )
                                if tr["tem_osso_real"] and continuidade_juntas > 0.01:
                                    meio_osso = max(6.0, tr["comprimento_px"] * 0.55)
                                    dist_norm_cap = min(1.25, abs(proj_u) / meio_osso)
                                    taper = max(0.55, min(1.0, 1.0 - 0.35 * continuidade_juntas * (dist_norm_cap ** 2)))
                                    peso *= taper
                                if peso > 0.0005:
                                    desloc_u = tr["desloc_y"] * tr["uy"]
                                    alvo_v = proj_v / tr["escala_x"]
                                    alvo_u = (proj_u - desloc_u) / tr["escala_y"]
                                    alvo_x = tr["centro_x"] + alvo_v * tr["vx"] + alvo_u * tr["ux"]
                                    alvo_y = tr["centro_y"] + alvo_v * tr["vy"] + alvo_u * tr["uy"]
                                    dx_acc += peso * (alvo_x - x)
                                    dy_acc += peso * (alvo_y - y)
                                    peso_soma += peso

                        if peso_soma > 1.0:
                            dx_acc /= peso_soma
                            dy_acc /= peso_soma
                        src_x = float(x) + dx_acc
                        src_y = float(y) + dy_acc
                        linha_sx.append(src_x)
                        linha_sy.append(src_y)
                        linha_pr.append(peso_bloq_max)

                        linha_saida.append(interpolar_bilinear_grade(imagem_normalizada, largura, altura, src_x, src_y))
                    imagem_saida.append(linha_saida)
                    mapa_src_bloco_x.append(linha_sx)
                    mapa_src_bloco_y.append(linha_sy)
                    prot_bloco_py.append(linha_pr)

                bh_py = len(mapa_src_bloco_x)
                if bh_py >= 3 and largura >= 3:
                    for ry in range(1, bh_py - 1):
                        for rx in range(1, largura - 1):
                            if prot_bloco_py[ry][rx] >= 0.99:
                                continue
                            jxx = 0.5 * (mapa_src_bloco_x[ry][rx + 1] - mapa_src_bloco_x[ry][rx - 1])
                            jxy = 0.5 * (mapa_src_bloco_x[ry + 1][rx] - mapa_src_bloco_x[ry - 1][rx])
                            jyx = 0.5 * (mapa_src_bloco_y[ry][rx + 1] - mapa_src_bloco_y[ry][rx - 1])
                            jyy = 0.5 * (mapa_src_bloco_y[ry + 1][rx] - mapa_src_bloco_y[ry - 1][rx])
                            det_j = jxx * jyy - jxy * jyx
                            pixels_jacobiano_avaliados += 1
                            if det_j < jacobiano_minimo_global:
                                jacobiano_minimo_global = det_j
                            if det_j <= 0.0:
                                dobras_jacobiano_total += 1
            operacoes_executadas.append("Remapeamento final executado em blocos com interpolador bilinear Python puro")

        del mapa_isolamento
        if perfil_cpu.get("liberar_buffers_intermediarios", True):
            objetos_liberados = liberar_buffers_cpu(True)["objetos_coletados"]

        if mascaras_bloqueadas:
            operacoes_executadas.append(
                f"Proteção aplicada em {len(mascaras_bloqueadas)} região(ões) bloqueada(s)"
            )

        if callback_progresso:
            callback_progresso(100, "Processamento geométrico articulado concluído")

        tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
        return {
            "imagem_saida": imagem_saida,
            "operacoes_executadas": operacoes_executadas,
            "redimensionamentos": redimensionamentos,
            "interpolacoes": interpolacoes,
            "avisos_restricoes": avisos,
            "tempo_ms": tempo_ms,
            "resolucao_original": [orig_w, orig_h],
            "resolucao_final": [largura, altura],
            "perfil_cpu_aplicado": perfil_cpu,
            "corporal_articulado_resumo": {
                "fonte_esqueleto": info_ossos["fonte_esqueleto"],
                "total_ossos_reais": info_ossos["total_ossos_reais"],
                "ossos_ativos": info_ossos["ossos_ativos"],
                "protecao_fundo_ativa": iso_res["protecao_fundo_ativa"],
                "proteger_roupas": proteger_roupas,
                "pixels_fundo_protegidos": iso_res["pixels_fundo_protegidos"],
                "usou_contorno_pessoa": iso_res["usou_contorno_pessoa"],
            },
            "integridade_malha_base": {
                "dobras_jacobiano_negativo": dobras_jacobiano_total,
                "jacobiano_minimo": round(jacobiano_minimo_global, 4),
                "pixels_avaliados": pixels_jacobiano_avaliados,
            },
            "otimizacao_cpu": {
                "perfil_id": perfil_cpu["id"],
                "threads_configuradas": info_threads["threads_configuradas"],
                "tamanho_bloco_px": tamanho_bloco,
                "blocos_processados": blocos_processados,
                "foi_redimensionada_trabalho": foi_redimensionada_trabalho,
                "escala_trabalho": escala_trabalho,
                "buffers_liberados_objetos": objetos_liberados,
            },
        }
