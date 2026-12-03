# ==============================================================================
# Nome do arquivo: age_profiles_generator.py
# Caminho: /models/age_profiles_generator.py
# Finalidade: Gerar e restaurar os 60 perfis independentes de parâmetros
#             geométricos correspondentes às idades de 1 a 60 anos.
# O que ele controla: Criação do arquivo models/age_profiles.json e restauração
#                     individual de qualquer idade aos valores originais.
# Quais partes do aplicativo utilizam esse arquivo:
#   - engine/age_engine.py (leitura do perfil escolhido)
#   - app/ui_principal.py e configurações (edição e restauração de perfis)
# Quais arquivos ele chama: Nenhum (biblioteca padrão json, math, os).
# Quais arquivos dependem dele: engine/age_engine.py, tests/test_studio_cpu.py.
# Bibliotecas utilizadas: json, math, os, typing.
# ==============================================================================

import json
import math
import os
from typing import Any, Dict, List


# Lista oficial dos 14 grupos anatômicos com parâmetros independentes por idade
GRUPOS_PARAMETROS: List[str] = [
    "cabeca",
    "rosto",
    "pescoco",
    "tronco",
    "ombros",
    "bracos",
    "antebracos",
    "maos",
    "pelve",
    "quadris",
    "coxas",
    "joelhos",
    "pernas",
    "pes",
]


def _clamp(valor: float, minimo: float, maximo: float) -> float:
    """
    Limita um valor numérico entre um mínimo e um máximo por segurança geométrica.
    """
    return max(minimo, min(maximo, valor))


def calcular_perfil_padrao_idade(idade: int) -> Dict[str, Any]:
    """
    Nome e finalidade: calcular_perfil_padrao_idade — Calcula os parâmetros
    geométricos iniciais aproximados para uma idade específica entre 1 e 60 anos.

    O que faz: Produz fatores independentes de largura, altura, proporção,
    deslocamento vertical, escala, intensidade, limite de deformação,
    suavização e interpolação para cada um dos 14 grupos anatômicos.

    Aviso técnico obrigatório: Estes valores NÃO são medidas biológicas ou
    científicas universais; são aproximações geométricas iniciais totalmente
    configuráveis pelo usuário para uso no motor matemático offline.

    Dados recebidos: idade (int) entre 1 e 60.
    Retorno: Dicionário completo do perfil daquela idade.
    Erros possíveis: ValueError se a idade estiver fora do intervalo 1..60.
    """
    if not isinstance(idade, int) or idade < 1 or idade > 60:
        raise ValueError(f"Idade inválida ({idade}). O intervalo permitido é de 1 a 60 anos.")

    # Curva matemática suave apenas para aproximação proporcional inicial:
    # Em idades infantis (1-12), cabeça relativamente maior em proporção ao tronco
    # e membros mais curtos; na fase adulta jovem (20-35), referência neutra (~1.0);
    # entre 36-60, leves ajustes geométricos de tronco/ombros/cintura configuráveis.
    t_crescimento = _clamp((idade - 1) / 21.0, 0.0, 1.0)
    t_maturidade = _clamp((idade - 25) / 35.0, 0.0, 1.0)

    # Fator de proporção relativa da cabeça (criança: mais proeminente em relação ao corpo)
    escala_cabeca = round(1.16 - 0.16 * math.pow(t_crescimento, 0.75), 4)
    largura_tronco = round(0.78 + 0.22 * math.pow(t_crescimento, 0.85) + 0.06 * t_maturidade, 4)
    altura_tronco = round(0.74 + 0.26 * math.pow(t_crescimento, 0.8) - 0.02 * t_maturidade, 4)
    largura_ombros = round(0.74 + 0.26 * math.pow(t_crescimento, 0.9) - 0.02 * t_maturidade, 4)
    altura_membros = round(0.70 + 0.30 * math.pow(t_crescimento, 0.85), 4)
    largura_membros = round(0.84 + 0.16 * math.pow(t_crescimento, 0.8) + 0.03 * t_maturidade, 4)

    regioes: Dict[str, Dict[str, Any]] = {
        "cabeca": {
            "largura": round(escala_cabeca, 4),
            "altura": round(escala_cabeca, 4),
            "proporcao": round(escala_cabeca, 4),
            "deslocamento_y": round(-0.02 * (1.0 - t_crescimento), 4),
            "escala": round(escala_cabeca, 4),
            "intensidade": 0.65,
            "limite_deformacao": 0.22,
            "suavizacao": 0.55,
            "interpolacao": "bilinear",
        },
        "rosto": {
            "largura": round(1.06 - 0.06 * t_crescimento + 0.02 * t_maturidade, 4),
            "altura": round(0.92 + 0.08 * t_crescimento, 4),
            "proporcao": round(1.0 + 0.04 * (1.0 - t_crescimento), 4),
            "deslocamento_y": round(0.01 * (1.0 - t_crescimento), 4),
            "escala": round(1.03 - 0.03 * t_crescimento, 4),
            "intensidade": 0.55,
            "limite_deformacao": 0.18,
            "suavizacao": 0.65,
            "interpolacao": "bilinear",
        },
        "pescoco": {
            "largura": round(0.86 + 0.14 * t_crescimento + 0.03 * t_maturidade, 4),
            "altura": round(0.88 + 0.12 * t_crescimento - 0.02 * t_maturidade, 4),
            "proporcao": round(0.95 + 0.05 * t_crescimento, 4),
            "deslocamento_y": 0.0,
            "escala": round(0.92 + 0.08 * t_crescimento, 4),
            "intensidade": 0.50,
            "limite_deformacao": 0.18,
            "suavizacao": 0.60,
            "interpolacao": "bilinear",
        },
        "tronco": {
            "largura": largura_tronco,
            "altura": altura_tronco,
            "proporcao": round((largura_tronco + altura_tronco) / 2.0, 4),
            "deslocamento_y": round(0.015 * (1.0 - t_crescimento), 4),
            "escala": round((largura_tronco + altura_tronco) / 2.0, 4),
            "intensidade": 0.70,
            "limite_deformacao": 0.25,
            "suavizacao": 0.60,
            "interpolacao": "bilinear",
        },
        "ombros": {
            "largura": largura_ombros,
            "altura": round(0.90 + 0.10 * t_crescimento, 4),
            "proporcao": largura_ombros,
            "deslocamento_y": round(0.01 * t_maturidade, 4),
            "escala": round((largura_ombros + 1.0) / 2.0, 4),
            "intensidade": 0.65,
            "limite_deformacao": 0.22,
            "suavizacao": 0.55,
            "interpolacao": "bilinear",
        },
        "bracos": {
            "largura": largura_membros,
            "altura": altura_membros,
            "proporcao": round(0.85 + 0.15 * t_crescimento, 4),
            "deslocamento_y": 0.0,
            "escala": round((largura_membros + altura_membros) / 2.0, 4),
            "intensidade": 0.60,
            "limite_deformacao": 0.24,
            "suavizacao": 0.55,
            "interpolacao": "bilinear",
        },
        "antebracos": {
            "largura": round(0.85 + 0.15 * t_crescimento + 0.02 * t_maturidade, 4),
            "altura": altura_membros,
            "proporcao": round(0.86 + 0.14 * t_crescimento, 4),
            "deslocamento_y": 0.0,
            "escala": round(0.86 + 0.14 * t_crescimento, 4),
            "intensidade": 0.55,
            "limite_deformacao": 0.22,
            "suavizacao": 0.55,
            "interpolacao": "bilinear",
        },
        "maos": {
            "largura": round(0.82 + 0.18 * t_crescimento, 4),
            "altura": round(0.82 + 0.18 * t_crescimento, 4),
            "proporcao": round(0.82 + 0.18 * t_crescimento, 4),
            "deslocamento_y": 0.0,
            "escala": round(0.82 + 0.18 * t_crescimento, 4),
            "intensidade": 0.45,
            "limite_deformacao": 0.16,
            "suavizacao": 0.50,
            "interpolacao": "bilinear",
        },
        "pelve": {
            "largura": round(0.82 + 0.18 * t_crescimento + 0.05 * t_maturidade, 4),
            "altura": round(0.86 + 0.14 * t_crescimento, 4),
            "proporcao": round(0.88 + 0.12 * t_crescimento, 4),
            "deslocamento_y": round(0.01 * t_maturidade, 4),
            "escala": round(0.86 + 0.14 * t_crescimento + 0.02 * t_maturidade, 4),
            "intensidade": 0.60,
            "limite_deformacao": 0.22,
            "suavizacao": 0.60,
            "interpolacao": "bilinear",
        },
        "quadris": {
            "largura": round(0.82 + 0.18 * t_crescimento + 0.05 * t_maturidade, 4),
            "altura": round(0.88 + 0.12 * t_crescimento, 4),
            "proporcao": round(0.88 + 0.12 * t_crescimento, 4),
            "deslocamento_y": 0.0,
            "escala": round(0.86 + 0.14 * t_crescimento, 4),
            "intensidade": 0.60,
            "limite_deformacao": 0.22,
            "suavizacao": 0.60,
            "interpolacao": "bilinear",
        },
        "coxas": {
            "largura": round(0.84 + 0.16 * t_crescimento + 0.03 * t_maturidade, 4),
            "altura": altura_membros,
            "proporcao": round(0.84 + 0.16 * t_crescimento, 4),
            "deslocamento_y": 0.0,
            "escala": round((0.84 + 0.16 * t_crescimento + altura_membros) / 2.0, 4),
            "intensidade": 0.65,
            "limite_deformacao": 0.24,
            "suavizacao": 0.60,
            "interpolacao": "bilinear",
        },
        "joelhos": {
            "largura": round(0.86 + 0.14 * t_crescimento, 4),
            "altura": round(0.88 + 0.12 * t_crescimento, 4),
            "proporcao": round(0.88 + 0.12 * t_crescimento, 4),
            "deslocamento_y": 0.0,
            "escala": round(0.88 + 0.12 * t_crescimento, 4),
            "intensidade": 0.50,
            "limite_deformacao": 0.18,
            "suavizacao": 0.55,
            "interpolacao": "bilinear",
        },
        "pernas": {
            "largura": round(0.84 + 0.16 * t_crescimento + 0.02 * t_maturidade, 4),
            "altura": altura_membros,
            "proporcao": round(0.84 + 0.16 * t_crescimento, 4),
            "deslocamento_y": 0.0,
            "escala": round((0.84 + 0.16 * t_crescimento + altura_membros) / 2.0, 4),
            "intensidade": 0.65,
            "limite_deformacao": 0.24,
            "suavizacao": 0.60,
            "interpolacao": "bilinear",
        },
        "pes": {
            "largura": round(0.80 + 0.20 * t_crescimento, 4),
            "altura": round(0.80 + 0.20 * t_crescimento, 4),
            "proporcao": round(0.80 + 0.20 * t_crescimento, 4),
            "deslocamento_y": 0.0,
            "escala": round(0.80 + 0.20 * t_crescimento, 4),
            "intensidade": 0.45,
            "limite_deformacao": 0.16,
            "suavizacao": 0.50,
            "interpolacao": "bilinear",
        },
    }

    return {
        "idade": idade,
        "rotulo": f"{idade} {'ano' if idade == 1 else 'anos'}",
        "personalizado": False,
        "observacao": (
            "Aproximação geométrica inicial configurável (não representa medida "
            "biológica universal)."
        ),
        "regioes": regioes,
    }


def gerar_todos_os_60_perfis() -> Dict[str, Any]:
    """
    Nome e finalidade: gerar_todos_os_60_perfis — Constrói o catálogo completo
    com 60 perfis independentes (chaves '1' a '60').
    """
    perfis: Dict[str, Any] = {}
    for idade in range(1, 61):
        perfis[str(idade)] = calcular_perfil_padrao_idade(idade)
    return {
        "versao": "1.0.0",
        "aviso": (
            "Os 60 perfis de parâmetros são aproximações geométricas iniciais "
            "independentes e editáveis em Configurações -> Parâmetros por Idade."
        ),
        "perfis": perfis,
    }


def salvar_perfis_em_disco(caminho_destino: str | None = None) -> str:
    """
    Nome e finalidade: salvar_perfis_em_disco — Grava o JSON com os 60 perfis
    na pasta models/age_profiles.json.
    """
    if caminho_destino is None:
        caminho_destino = os.path.join(os.path.dirname(__file__), "age_profiles.json")
    dados = gerar_todos_os_60_perfis()
    with open(caminho_destino, "w", encoding="utf-8") as arquivo:
        json.dump(dados, arquivo, ensure_ascii=False, indent=2)
    return caminho_destino


def restaurar_perfil_original(idade: int, caminho_arquivo: str | None = None) -> Dict[str, Any]:
    """
    Nome e finalidade: restaurar_perfil_original — Restaura SOMENTE a idade
    solicitada aos valores iniciais sem alterar nenhum dos outros 59 perfis.
    """
    if caminho_arquivo is None:
        caminho_arquivo = os.path.join(os.path.dirname(__file__), "age_profiles.json")

    if os.path.exists(caminho_arquivo):
        with open(caminho_arquivo, "r", encoding="utf-8") as arquivo:
            dados = json.load(arquivo)
    else:
        dados = gerar_todos_os_60_perfis()

    novo_perfil = calcular_perfil_padrao_idade(idade)
    dados["perfis"][str(idade)] = novo_perfil

    with open(caminho_arquivo, "w", encoding="utf-8") as arquivo:
        json.dump(dados, arquivo, ensure_ascii=False, indent=2)

    return novo_perfil


if __name__ == "__main__":
    destino = salvar_perfis_em_disco()
    print(f"60 perfis independentes gerados em: {destino}")
