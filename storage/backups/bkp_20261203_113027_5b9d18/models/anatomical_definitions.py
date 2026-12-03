# ==============================================================================
# Nome do arquivo: anatomical_definitions.py
# Caminho: /models/anatomical_definitions.py
# Finalidade: Definir de forma centralizada todas as regiões de máscaras
#             anatômicas (esqueleto/membros e regiões musculares externas),
#             os 19 pontos de articulação e as posturas/orientações corporais.
# O que ele controla: Estrutura oficial de identificadores, nomes em português,
#                     cores individuais das máscaras, visibilidade por postura,
#                     conexões entre regiões e restrições de proteção.
# Quais partes do aplicativo utilizam esse arquivo:
#   - app/masks_manager.py
#   - app/joints_manager.py
#   - app/ui_principal.py
#   - engine/age_engine.py
#   - engine/age_model.py
# Quais arquivos ele chama: Nenhum (apenas módulos padrão do Python).
# Quais arquivos dependem dele: Todos os módulos de máscaras, articulações e motor.
# Bibliotecas utilizadas: dataclasses, typing (biblioteca padrão Python).
# ==============================================================================

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class DefinicaoRegiaoMascara:
    """
    Classe de dados que descreve uma região anatômica individual de máscara.

    Cada região possui identificador único, nome legível, camada à qual
    pertence ('esqueleto' ou 'muscular'), cor RGB exclusiva para visualização,
    lado ('centro', 'esquerdo', 'direito', 'bilateral'), visibilidade esperada
    conforme a orientação corporal e regiões vizinhas conectadas.
    """

    id_regiao: str
    nome_exibicao: str
    camada: str
    cor_rgb: Tuple[int, int, int]
    lado: str
    grupo_parametro: str
    visivel_em_posturas: Tuple[str, ...] = field(default_factory=tuple)
    conectada_com: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class DefinicaoArticulacao:
    """
    Classe de dados que descreve um ponto anatômico de articulação.

    Armazena identificador, nome em português, lado anatômico e posição
    relativa sugerida apenas como guia opcional para postura frontal neutra,
    devendo sempre ser ajustada manualmente pelo usuário sobre a fotografia.
    """

    id_ponto: str
    nome_exibicao: str
    lado: str
    regiao_associada: str
    guia_x_frontal: float
    guia_y_frontal: float


# Lista oficial de posturas e posições corporais suportadas pelo sistema.
# O sistema nunca presume que a mesma região está no mesmo lugar em fotos diferentes.
POSTURAS_CORPORAIS: List[Dict[str, str]] = [
    {"id": "frente", "nome": "Pessoa de frente", "descricao": "Vista anterior completa ou parcial; prioriza regiões anteriores."},
    {"id": "costas", "nome": "Pessoa de costas", "descricao": "Vista posterior; prioriza regiões dorsais, lombares e glútea externa."},
    {"id": "perfil", "nome": "Pessoa de perfil", "descricao": "Vista lateral; prioriza regiões laterais do tronco, quadril e coxas."},
    {"id": "tres_quartos", "nome": "Pessoa em posição de três quartos", "descricao": "Vista oblíqua; combina regiões anteriores e posteriores visíveis."},
    {"id": "sentada", "nome": "Pessoa sentada", "descricao": "Tronco vertical e coxas/joelhos flexionados; permite reposicionar máscaras."},
    {"id": "agachada", "nome": "Pessoa agachada", "descricao": "Joelhos e quadris dobrados próximos; requer ajuste manual das articulações."},
    {"id": "deitada", "nome": "Pessoa deitada", "descricao": "Eixo corporal horizontal ou inclinado; orientações reajustadas manualmente."},
    {"id": "bracos_levantados", "nome": "Braços levantados", "descricao": "Ombros, braços e antebraços elevados acima da linha dos ombros."},
    {"id": "bracos_abaixados", "nome": "Braços abaixados", "descricao": "Membros superiores ao longo do tronco."},
    {"id": "pernas_abertas", "nome": "Pernas abertas", "descricao": "Coxas e pernas afastadas lateralmente."},
    {"id": "pernas_fechadas", "nome": "Pernas fechadas", "descricao": "Coxas e pernas aproximadas no eixo central."},
]


# ==============================================================================
# CAMADA 1: ESQUELETO E MEMBROS (32 regiões independentes)
# ==============================================================================
REGIOES_ESQUELETO_MEMBROS: List[DefinicaoRegiaoMascara] = [
    DefinicaoRegiaoMascara("cabeca", "Cabeça", "esqueleto", (239, 68, 68), "centro", "cabeca", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("cranio", "rosto", "pescoco")),
    DefinicaoRegiaoMascara("rosto", "Rosto", "esqueleto", (249, 115, 22), "centro", "rosto", ("frente", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("cabeca", "cranio")),
    DefinicaoRegiaoMascara("cranio", "Crânio", "esqueleto", (245, 158, 11), "centro", "cabeca", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("cabeca", "rosto")),
    DefinicaoRegiaoMascara("pescoco", "Pescoço", "esqueleto", (234, 179, 8), "centro", "pescoco", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("cabeca", "tronco", "ombro_esquerdo", "ombro_direito")),
    DefinicaoRegiaoMascara("tronco", "Tronco", "esqueleto", (132, 204, 22), "centro", "tronco", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("pescoco", "regiao_toracica", "regiao_abdominal", "pelve")),
    DefinicaoRegiaoMascara("ombro_esquerdo", "Ombro esquerdo", "esqueleto", (34, 197, 94), "esquerdo", "ombros", ("frente", "costas", "tres_quartos", "sentada", "agachada", "deitada", "bracos_levantados", "bracos_abaixados"), ("tronco", "braco_esquerdo")),
    DefinicaoRegiaoMascara("ombro_direito", "Ombro direito", "esqueleto", (16, 185, 129), "direito", "ombros", ("frente", "costas", "tres_quartos", "sentada", "agachada", "deitada", "bracos_levantados", "bracos_abaixados"), ("tronco", "braco_direito")),
    DefinicaoRegiaoMascara("braco_esquerdo", "Braço esquerdo", "esqueleto", (20, 184, 166), "esquerdo", "bracos", ("frente", "costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("ombro_esquerdo", "cotovelo_esquerdo")),
    DefinicaoRegiaoMascara("braco_direito", "Braço direito", "esqueleto", (6, 182, 212), "direito", "bracos", ("frente", "costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("ombro_direito", "cotovelo_direito")),
    DefinicaoRegiaoMascara("cotovelo_esquerdo", "Cotovelo esquerdo", "esqueleto", (14, 165, 233), "esquerdo", "bracos", ("frente", "costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("braco_esquerdo", "antebraco_esquerdo")),
    DefinicaoRegiaoMascara("cotovelo_direito", "Cotovelo direito", "esqueleto", (59, 130, 246), "direito", "bracos", ("frente", "costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("braco_direito", "antebraco_direito")),
    DefinicaoRegiaoMascara("antebraco_esquerdo", "Antebraço esquerdo", "esqueleto", (99, 102, 241), "esquerdo", "antebracos", ("frente", "costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("cotovelo_esquerdo", "punho_esquerdo")),
    DefinicaoRegiaoMascara("antebraco_direito", "Antebraço direito", "esqueleto", (139, 92, 246), "direito", "antebracos", ("frente", "costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("cotovelo_direito", "punho_direito")),
    DefinicaoRegiaoMascara("punho_esquerdo", "Punho esquerdo", "esqueleto", (168, 85, 247), "esquerdo", "antebracos", ("frente", "costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("antebraco_esquerdo", "mao_esquerda")),
    DefinicaoRegiaoMascara("punho_direito", "Punho direito", "esqueleto", (217, 70, 239), "direito", "antebracos", ("frente", "costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("antebraco_direito", "mao_direita")),
    DefinicaoRegiaoMascara("mao_esquerda", "Mão esquerda", "esqueleto", (236, 72, 153), "esquerdo", "maos", ("frente", "costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("punho_esquerdo",)),
    DefinicaoRegiaoMascara("mao_direita", "Mão direita", "esqueleto", (244, 63, 94), "direito", "maos", ("frente", "costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("punho_direito",)),
    DefinicaoRegiaoMascara("regiao_toracica", "Região torácica", "esqueleto", (220, 38, 38), "centro", "tronco", ("frente", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("pescoco", "tronco", "regiao_abdominal")),
    DefinicaoRegiaoMascara("regiao_abdominal", "Região abdominal", "esqueleto", (234, 88, 12), "centro", "tronco", ("frente", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("regiao_toracica", "pelve")),
    DefinicaoRegiaoMascara("pelve", "Pelve", "esqueleto", (217, 119, 6), "centro", "pelve", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("regiao_abdominal", "quadril_esquerdo", "quadril_direito")),
    DefinicaoRegiaoMascara("quadril_esquerdo", "Quadril esquerdo", "esqueleto", (101, 163, 13), "esquerdo", "quadris", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("pelve", "coxa_esquerda")),
    DefinicaoRegiaoMascara("quadril_direito", "Quadril direito", "esqueleto", (22, 163, 74), "direito", "quadris", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("pelve", "coxa_direita")),
    DefinicaoRegiaoMascara("coxa_esquerda", "Coxa esquerda", "esqueleto", (5, 150, 105), "esquerdo", "coxas", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada", "pernas_abertas", "pernas_fechadas"), ("quadril_esquerdo", "joelho_esquerdo")),
    DefinicaoRegiaoMascara("coxa_direita", "Coxa direita", "esqueleto", (13, 148, 136), "direito", "coxas", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada", "pernas_abertas", "pernas_fechadas"), ("quadril_direito", "joelho_direito")),
    DefinicaoRegiaoMascara("joelho_esquerdo", "Joelho esquerdo", "esqueleto", (8, 145, 178), "esquerdo", "joelhos", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("coxa_esquerda", "perna_esquerda")),
    DefinicaoRegiaoMascara("joelho_direito", "Joelho direito", "esqueleto", (2, 132, 199), "direito", "joelhos", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("coxa_direita", "perna_direita")),
    DefinicaoRegiaoMascara("perna_esquerda", "Perna esquerda", "esqueleto", (37, 99, 235), "esquerdo", "pernas", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada", "pernas_abertas", "pernas_fechadas"), ("joelho_esquerdo", "tornozelo_esquerdo")),
    DefinicaoRegiaoMascara("perna_direita", "Perna direita", "esqueleto", (79, 70, 229), "direito", "pernas", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada", "pernas_abertas", "pernas_fechadas"), ("joelho_direito", "tornozelo_direito")),
    DefinicaoRegiaoMascara("tornozelo_esquerdo", "Tornozelo esquerdo", "esqueleto", (124, 58, 237), "esquerdo", "pernas", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("perna_esquerda", "pe_esquerdo")),
    DefinicaoRegiaoMascara("tornozelo_direito", "Tornozelo direito", "esqueleto", (147, 51, 234), "direito", "pernas", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("perna_direita", "pe_direito")),
    DefinicaoRegiaoMascara("pe_esquerdo", "Pé esquerdo", "esqueleto", (192, 38, 211), "esquerdo", "pes", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("tornozelo_esquerdo",)),
    DefinicaoRegiaoMascara("pe_direito", "Pé direito", "esqueleto", (219, 39, 119), "direito", "pes", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"), ("tornozelo_direito",)),
]


# ==============================================================================
# CAMADA 2: REGIÕES MUSCULARES E ANATÔMICAS EXTERNAS (21 regiões independentes)
# Regra explícita de segurança e escopo: apenas ajustes geométricos externos,
# sem ferramentas de identificação ou edição detalhada de genitais, mamilos ou
# partes íntimas.
# ==============================================================================
REGIOES_MUSCULARES_EXTERNAS: List[DefinicaoRegiaoMascara] = [
    DefinicaoRegiaoMascara("peitoral_externa", "Região peitoral externa", "muscular", (251, 113, 133), "centro", "tronco", ("frente", "tres_quartos", "sentada", "deitada"), ("regiao_ombros", "abdominal_superior")),
    DefinicaoRegiaoMascara("abdominal_superior", "Região abdominal superior", "muscular", (251, 146, 60), "centro", "tronco", ("frente", "tres_quartos", "sentada", "deitada"), ("peitoral_externa", "abdominal_inferior")),
    DefinicaoRegiaoMascara("abdominal_inferior", "Região abdominal inferior", "muscular", (250, 204, 21), "centro", "tronco", ("frente", "tres_quartos", "sentada", "deitada"), ("abdominal_superior", "regiao_quadris")),
    DefinicaoRegiaoMascara("lateral_tronco", "Região lateral do tronco", "muscular", (163, 230, 53), "bilateral", "tronco", ("frente", "costas", "perfil", "tres_quartos"), ("peitoral_externa", "dorsal_superior", "regiao_quadris")),
    DefinicaoRegiaoMascara("dorsal_superior", "Região dorsal superior", "muscular", (74, 222, 128), "centro", "tronco", ("costas", "perfil", "tres_quartos"), ("regiao_ombros", "dorsal_inferior")),
    DefinicaoRegiaoMascara("dorsal_inferior", "Região dorsal inferior", "muscular", (52, 211, 153), "centro", "tronco", ("costas", "perfil", "tres_quartos"), ("dorsal_superior", "lombar")),
    DefinicaoRegiaoMascara("lombar", "Região lombar", "muscular", (45, 212, 191), "centro", "tronco", ("costas", "perfil", "tres_quartos"), ("dorsal_inferior", "glutea_externa_esquerda", "glutea_externa_direita")),
    DefinicaoRegiaoMascara("regiao_ombros", "Região dos ombros", "muscular", (34, 211, 238), "bilateral", "ombros", ("frente", "costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("regiao_biceps", "peitoral_externa", "dorsal_superior")),
    DefinicaoRegiaoMascara("regiao_biceps", "Região dos bíceps", "muscular", (56, 189, 248), "bilateral", "bracos", ("frente", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("regiao_ombros", "regiao_antebracos")),
    DefinicaoRegiaoMascara("regiao_triceps", "Região dos tríceps", "muscular", (96, 165, 250), "bilateral", "bracos", ("costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("regiao_ombros", "regiao_antebracos")),
    DefinicaoRegiaoMascara("regiao_antebracos", "Região dos antebraços", "muscular", (129, 140, 248), "bilateral", "antebracos", ("frente", "costas", "perfil", "tres_quartos", "bracos_levantados", "bracos_abaixados"), ("regiao_biceps", "regiao_triceps")),
    DefinicaoRegiaoMascara("regiao_quadris", "Região dos quadris", "muscular", (167, 139, 250), "bilateral", "quadris", ("frente", "costas", "perfil", "tres_quartos"), ("abdominal_inferior", "coxas_laterais")),
    DefinicaoRegiaoMascara("glutea_externa_esquerda", "Região glútea externa esquerda", "muscular", (192, 132, 252), "esquerdo", "quadris", ("costas", "perfil", "tres_quartos"), ("lombar", "coxas_posteriores")),
    DefinicaoRegiaoMascara("glutea_externa_direita", "Região glútea externa direita", "muscular", (232, 121, 249), "direito", "quadris", ("costas", "perfil", "tres_quartos"), ("lombar", "coxas_posteriores")),
    DefinicaoRegiaoMascara("coxas_anteriores", "Região das coxas anteriores", "muscular", (244, 114, 182), "bilateral", "coxas", ("frente", "tres_quartos", "sentada"), ("regiao_quadris", "regiao_joelhos")),
    DefinicaoRegiaoMascara("coxas_posteriores", "Região das coxas posteriores", "muscular", (248, 113, 113), "bilateral", "coxas", ("costas", "perfil", "tres_quartos"), ("glutea_externa_esquerda", "glutea_externa_direita", "regiao_joelhos")),
    DefinicaoRegiaoMascara("coxas_laterais", "Região das coxas laterais", "muscular", (253, 186, 116), "bilateral", "coxas", ("frente", "costas", "perfil", "tres_quartos"), ("regiao_quadris", "regiao_joelhos")),
    DefinicaoRegiaoMascara("regiao_joelhos", "Região dos joelhos", "muscular", (253, 224, 71), "bilateral", "joelhos", ("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada"), ("coxas_anteriores", "pernas_anteriores")),
    DefinicaoRegiaoMascara("regiao_panturrilhas", "Região das panturrilhas", "muscular", (190, 242, 100), "bilateral", "pernas", ("costas", "perfil", "tres_quartos"), ("regiao_joelhos", "pernas_posteriores")),
    DefinicaoRegiaoMascara("pernas_anteriores", "Região das pernas anteriores", "muscular", (134, 239, 172), "bilateral", "pernas", ("frente", "perfil", "tres_quartos", "sentada"), ("regiao_joelhos",)),
    DefinicaoRegiaoMascara("pernas_posteriores", "Região das pernas posteriores", "muscular", (103, 232, 249), "bilateral", "pernas", ("costas", "perfil", "tres_quartos"), ("regiao_panturrilhas",)),
]


TODAS_REGIOES_MASCARA: List[DefinicaoRegiaoMascara] = (
    REGIOES_ESQUELETO_MEMBROS + REGIOES_MUSCULARES_EXTERNAS
)

MAPA_REGIOES_POR_ID: Dict[str, DefinicaoRegiaoMascara] = {
    regiao.id_regiao: regiao for regiao in TODAS_REGIOES_MASCARA
}


# ==============================================================================
# PONTOS ANATÔMICOS E ARTICULAÇÕES (19 pontos obrigatórios)
# ==============================================================================
ARTICULACOES_ANATOMICAS: List[DefinicaoArticulacao] = [
    DefinicaoArticulacao("centro_cabeca", "Centro da cabeça", "centro", "cabeca", 0.50, 0.12),
    DefinicaoArticulacao("base_cabeca", "Base da cabeça", "centro", "cabeca", 0.50, 0.18),
    DefinicaoArticulacao("pescoco", "Pescoço", "centro", "pescoco", 0.50, 0.22),
    DefinicaoArticulacao("ombro_esquerdo", "Ombro esquerdo", "esquerdo", "ombro_esquerdo", 0.61, 0.27),
    DefinicaoArticulacao("ombro_direito", "Ombro direito", "direito", "ombro_direito", 0.39, 0.27),
    DefinicaoArticulacao("cotovelo_esquerdo", "Cotovelo esquerdo", "esquerdo", "cotovelo_esquerdo", 0.65, 0.40),
    DefinicaoArticulacao("cotovelo_direito", "Cotovelo direito", "direito", "cotovelo_direito", 0.35, 0.40),
    DefinicaoArticulacao("punho_esquerdo", "Punho esquerdo", "esquerdo", "punho_esquerdo", 0.67, 0.52),
    DefinicaoArticulacao("punho_direito", "Punho direito", "direito", "punho_direito", 0.33, 0.52),
    DefinicaoArticulacao("centro_torax", "Centro do tórax", "centro", "regiao_toracica", 0.50, 0.31),
    DefinicaoArticulacao("centro_tronco", "Centro do tronco", "centro", "tronco", 0.50, 0.38),
    DefinicaoArticulacao("regiao_abdominal", "Região abdominal", "centro", "regiao_abdominal", 0.50, 0.45),
    DefinicaoArticulacao("pelve", "Pelve", "centro", "pelve", 0.50, 0.52),
    DefinicaoArticulacao("quadril_esquerdo", "Quadril esquerdo", "esquerdo", "quadril_esquerdo", 0.57, 0.53),
    DefinicaoArticulacao("quadril_direito", "Quadril direito", "direito", "quadril_direito", 0.43, 0.53),
    DefinicaoArticulacao("joelho_esquerdo", "Joelho esquerdo", "esquerdo", "joelho_esquerdo", 0.56, 0.72),
    DefinicaoArticulacao("joelho_direito", "Joelho direito", "direito", "joelho_direito", 0.44, 0.72),
    DefinicaoArticulacao("tornozelo_esquerdo", "Tornozelo esquerdo", "esquerdo", "tornozelo_esquerdo", 0.56, 0.89),
    DefinicaoArticulacao("tornozelo_direito", "Tornozelo direito", "direito", "tornozelo_direito", 0.44, 0.89),
]


def listar_regioes_por_postura(postura_id: str) -> List[DefinicaoRegiaoMascara]:
    """
    Nome e finalidade: listar_regioes_por_postura — Filtra as regiões mais
    indicadas para a postura informada sem impedir o usuário de usar outras.

    Quando é executada: Sempre que o usuário altera a postura/orientação na tela.
    Dados recebidos: postura_id (str), ex.: 'frente', 'costas', 'perfil'.
    Retorno: Lista de objetos DefinicaoRegiaoMascara prioritários para a postura.
    """
    return [
        r for r in TODAS_REGIOES_MASCARA
        if not r.visivel_em_posturas or postura_id in r.visivel_em_posturas
    ]
