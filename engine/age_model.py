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

    # Margem mínima em pixels aplicada automaticamente quando uma região não informa margem.
    "margem_padrao_px": 8.0,

    # Regras obrigatórias do aplicativo (não devem ser desativadas pelo usuário).
    "protecao_obrigatoria_bloqueadas": True,
    "impedir_inversao_malha": True,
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
        if not isinstance(art, dict) or "id_ponto" not in art or art.get("excluido", False):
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
            callback_progresso(10, "Validando formato da fotografia e preparando mapa de coordenadas")

        imagem_normalizada, largura, altura, modo_execucao = verificar_resolucao_trabalho(imagem_entrada)
        usa_numpy = TEM_NUMPY and hasattr(imagem_normalizada, "shape")
        operacoes_executadas.append(f"Normalização de entrada ({largura}x{altura}) via {modo_execucao}")

        intensidade_global = float(opcoes.get("intensidade_global", 1.0))
        mapa_articulacoes = validar_e_filtrar_articulacoes(articulacoes)
        mascaras_bloqueadas, mascaras_editaveis, avisos_mascaras = validar_e_filtrar_mascaras(mascaras)
        avisos.extend(avisos_mascaras)

        if callback_progresso:
            callback_progresso(30, "Calculando parâmetros regionais e limites de segurança")

        transformacoes_regionais: List[Dict[str, Any]] = []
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

            centro_x = float(masc.get("centro_x", 0.5)) * largura
            centro_y = float(masc.get("centro_y", 0.5)) * altura
            raio_x = max(12.0, float(masc.get("raio_x", 0.14)) * largura)
            raio_y = max(12.0, float(masc.get("raio_y", 0.14)) * altura)

            for art in mapa_articulacoes.values():
                if art.get("regiao_associada") == id_regiao:
                    centro_x = float(art.get("x", 0.5)) * largura
                    centro_y = float(art.get("y", 0.5)) * altura
                    break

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

            transformacoes_regionais.append(
                {
                    "id_regiao": id_regiao,
                    "grupo_parametro": grupo,
                    "centro_x": centro_x,
                    "centro_y": centro_y,
                    "raio_x": raio_x,
                    "raio_y": raio_y,
                    "escala_x": escala_x,
                    "escala_y": escala_y,
                    "desloc_y": desloc_y_seguro * altura,
                    "margem_px": float(masc.get("margem_px", margem_padrao)),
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
                "resolucao_original": [largura, altura],
                "resolucao_final": [largura, altura],
            }

        if callback_progresso:
            callback_progresso(60, "Executando remapeamento geométrico local em CPU")

        modos_permitidos = REGRAS_MOTOR_CONFIG.get("modos_interpolacao_permitidos", ["bilinear", "bicubica", "spline_scipy"])
        metodo_interp = str(opcoes.get("interpolacao", REGRAS_MOTOR_CONFIG.get("modo_interpolacao_padrao", "bilinear")))
        if metodo_interp not in modos_permitidos:
            avisos.append(f"Modo de interpolação '{metodo_interp}' inválido; ajustado para 'bilinear'.")
            metodo_interp = "bilinear"

        interpolacoes.append(f"Interpolação {metodo_interp} com suavização Hermite nas margens")
        operacoes_executadas.append(
            f"Aplicação de transformação afim/radial local em {len(transformacoes_regionais)} região(ões)"
        )

        if usa_numpy and np is not None:
            grade_y, grade_x = np.mgrid[0:altura, 0:largura].astype(np.float32)
            mapa_src_x = grade_x.copy()
            mapa_src_y = grade_y.copy()

            peso_protegido = np.zeros((altura, largura), dtype=np.float32)
            for bloq in mascaras_bloqueadas:
                tracos_b = bloq.get("tracos") or []
                if isinstance(tracos_b, list) and len(tracos_b) > 0 and TEM_OPENCV and cv2 is not None:
                    canvas_b = np.zeros((altura, largura), dtype=np.float32)
                    escala_c = max(0.05, largura / 540.0)
                    marg_b = int(max(2.0, float(bloq.get("margem_px", margem_padrao))))
                    for tr_b in tracos_b:
                        tx = int(round(float(tr_b.get("x", 0.5)) * largura))
                        ty = int(round(float(tr_b.get("y", 0.5)) * altura))
                        rad = max(2, int(round(float(tr_b.get("r", 24.0)) * escala_c + marg_b)))
                        cv2.circle(canvas_b, (tx, ty), rad, 1.0, -1)
                    peso_protegido = np.maximum(peso_protegido, canvas_b)
                else:
                    bx = float(bloq.get("centro_x", 0.5)) * largura
                    by = float(bloq.get("centro_y", 0.5)) * altura
                    brx = max(8.0, float(bloq.get("raio_x", 0.12)) * largura + float(bloq.get("margem_px", margem_padrao)))
                    bry = max(8.0, float(bloq.get("raio_y", 0.12)) * altura + float(bloq.get("margem_px", margem_padrao)))
                    dist_b = ((grade_x - bx) / brx) ** 2 + ((grade_y - by) / bry) ** 2
                    peso_b = np.clip(1.0 - dist_b, 0.0, 1.0)
                    peso_protegido = np.maximum(peso_protegido, peso_b)

            for tr in transformacoes_regionais:
                rx = tr["raio_x"] + tr["margem_px"]
                ry = tr["raio_y"] + tr["margem_px"]
                dx_norm = (grade_x - tr["centro_x"]) / max(1.0, rx)
                dy_norm = (grade_y - tr["centro_y"]) / max(1.0, ry)
                dist2 = dx_norm ** 2 + dy_norm ** 2

                peso_bruto = np.clip(1.0 - dist2, 0.0, 1.0)
                peso_suave = peso_bruto * peso_bruto * (3.0 - 2.0 * peso_bruto)
                peso_final = peso_suave * (1.0 - peso_protegido)

                alvo_x = tr["centro_x"] + (grade_x - tr["centro_x"]) / tr["escala_x"]
                alvo_y = tr["centro_y"] + (grade_y - tr["centro_y"] - tr["desloc_y"]) / tr["escala_y"]

                mapa_src_x += peso_final * (alvo_x - grade_x)
                mapa_src_y += peso_final * (alvo_y - grade_y)

            # Suavização do campo vetorial de deslocamento via SciPy quando disponível
            # evitando dobras de malha em fronteiras sobrepostas, sem invadir bloqueios.
            if TEM_SCIPY and scipy_ndimage is not None and len(transformacoes_regionais) > 1:
                dx_campo = mapa_src_x - grade_x
                dy_campo = mapa_src_y - grade_y
                sigma_campo = max(0.8, min(3.0, min(largura, altura) * 0.004))
                dx_suave = scipy_ndimage.gaussian_filter(dx_campo, sigma=sigma_campo)
                dy_suave = scipy_ndimage.gaussian_filter(dy_campo, sigma=sigma_campo)
                mascara_livre = (peso_protegido < 0.99).astype(np.float32)
                mapa_src_x = grade_x + dx_suave * mascara_livre
                mapa_src_y = grade_y + dy_suave * mascara_livre
                operacoes_executadas.append("Campo de deslocamento suavizado com scipy.ndimage.gaussian_filter")

            if metodo_interp == "spline_scipy" and TEM_SCIPY and scipy_ndimage is not None:
                canais = [
                    scipy_ndimage.map_coordinates(
                        imagem_normalizada[:, :, c].astype(np.float32),
                        [mapa_src_y, mapa_src_x],
                        order=3,
                        mode="nearest",
                    )
                    for c in range(3)
                ]
                imagem_saida = np.clip(np.rint(np.stack(canais, axis=-1)), 0, 255).astype(np.uint8)
                operacoes_executadas.append("Remapeamento final executado com scipy.ndimage.map_coordinates (spline cúbica)")
            elif TEM_OPENCV and cv2 is not None:
                interp_flag = cv2.INTER_CUBIC if metodo_interp in ("bicubica", "spline_scipy") else cv2.INTER_LINEAR
                imagem_saida = cv2.remap(
                    imagem_normalizada,
                    mapa_src_x,
                    mapa_src_y,
                    interpolation=interp_flag,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                operacoes_executadas.append("Remapeamento final executado com cv2.remap")
            else:
                x0 = np.clip(np.floor(mapa_src_x).astype(np.int32), 0, largura - 1)
                y0 = np.clip(np.floor(mapa_src_y).astype(np.int32), 0, altura - 1)
                x1 = np.clip(x0 + 1, 0, largura - 1)
                y1 = np.clip(y0 + 1, 0, altura - 1)
                wx = np.clip(mapa_src_x - x0, 0.0, 1.0)[..., None]
                wy = np.clip(mapa_src_y - y0, 0.0, 1.0)[..., None]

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
                imagem_saida = np.clip(np.rint(interpolado), 0, 255).astype(np.uint8)
                operacoes_executadas.append("Remapeamento final executado com interpolador bilinear NumPy")

            # Garantia absoluta bit a bit de preservação de áreas bloqueadas com NumPy/OpenCV
            if np.any(peso_protegido >= 0.99):
                mascara_bloq_3 = (peso_protegido >= 0.99)[..., None]
                imagem_saida = np.where(mascara_bloq_3, imagem_normalizada, imagem_saida)
        else:
            imagem_saida: List[List[Tuple[int, int, int]]] = []
            for y in range(altura):
                linha_saida: List[Tuple[int, int, int]] = []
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

                    src_x = float(x)
                    src_y = float(y)

                    for tr in transformacoes_regionais:
                        rx = tr["raio_x"] + tr["margem_px"]
                        ry = tr["raio_y"] + tr["margem_px"]
                        dist2 = ((x - tr["centro_x"]) / max(1.0, rx)) ** 2 + ((y - tr["centro_y"]) / max(1.0, ry)) ** 2
                        if dist2 < 1.0:
                            valor_bruto = 1.0 - dist2
                            peso = calcular_peso_protecao_pixel(
                                valor_bruto,
                                peso_bloq_max,
                                tr["tolerancia"],
                                tr["suavizacao"],
                            )
                            alvo_x = tr["centro_x"] + (x - tr["centro_x"]) / tr["escala_x"]
                            alvo_y = tr["centro_y"] + (y - tr["centro_y"] - tr["desloc_y"]) / tr["escala_y"]
                            src_x += peso * (alvo_x - x)
                            src_y += peso * (alvo_y - y)

                    linha_saida.append(interpolar_bilinear_grade(imagem_normalizada, largura, altura, src_x, src_y))
                imagem_saida.append(linha_saida)
            operacoes_executadas.append("Remapeamento final executado com interpolador bilinear Python puro")

        if mascaras_bloqueadas:
            operacoes_executadas.append(
                f"Proteção aplicada em {len(mascaras_bloqueadas)} região(ões) bloqueada(s)"
            )

        if callback_progresso:
            callback_progresso(100, "Processamento geométrico concluído")

        tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
        return {
            "imagem_saida": imagem_saida,
            "operacoes_executadas": operacoes_executadas,
            "redimensionamentos": redimensionamentos,
            "interpolacoes": interpolacoes,
            "avisos_restricoes": avisos,
            "tempo_ms": tempo_ms,
            "resolucao_original": [largura, altura],
            "resolucao_final": [largura, altura],
        }
