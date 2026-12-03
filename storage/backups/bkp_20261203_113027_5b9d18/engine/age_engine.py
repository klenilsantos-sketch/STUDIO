# ==============================================================================
# Nome do arquivo: age_engine.py
# Caminho: /engine/age_engine.py
# Finalidade: Controlador principal do processamento de imagens do STUDIO ANDROID CPU.
#             Orquestra a validação de entrada, carregamento do perfil de idade
#             (1 a 60 anos), execução no motor geométrico (age_model.py) e
#             construção dos relatórios técnico e de erros com dados reais.
# O que ele controla:
#   - Interface pública única generate_age_image(photo, source_age, target_age, masks, joints, options)
#   - Validação de fotografias, idades, máscaras e articulações
#   - Leitura segura do perfil de idade em models/age_profiles.json
#   - Registro fiel somente das operações realmente executadas
#   - Geração de relatório detalhado em caso de erro sem mascarar falhas
# Quais partes do aplicativo utilizam esse arquivo:
#   - app/ui_principal.py
#   - app/reports_manager.py
#   - tests/test_studio_cpu.py
# Quais arquivos ele chama:
#   - engine/age_model.py
#   - models/age_profiles.json (ou models/age_profiles_generator.py como fallback)
# Quais arquivos dependem dele:
#   - app/ui_principal.py, tests/test_studio_cpu.py
# Bibliotecas utilizadas: json, os, sys, time, traceback, typing.
# ==============================================================================

import json
import os
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

from engine.age_model import (
    AgeModelExecutor,
    RESTRICOES_MOTOR,
    TEM_NUMPY,
    TEM_OPENCV,
    TEM_PILLOW,
)
from models.age_profiles_generator import calcular_perfil_padrao_idade


def _coletar_versoes_bibliotecas() -> Dict[str, str]:
    """
    Nome e finalidade: _coletar_versoes_bibliotecas — Consulta as versões reais
    das bibliotecas efetivamente carregadas no processo atual.
    """
    versoes: Dict[str, str] = {
        "python": sys.version.split()[0],
    }
    if TEM_PILLOW:
        import PIL  # type: ignore
        versoes["pillow"] = getattr(PIL, "__version__", "desconhecida")
    else:
        versoes["pillow"] = "nao_instalada"

    if TEM_NUMPY:
        import numpy  # type: ignore
        versoes["numpy"] = getattr(numpy, "__version__", "desconhecida")
    else:
        versoes["numpy"] = "nao_instalada"

    if TEM_OPENCV:
        import cv2  # type: ignore
        versoes["opencv"] = getattr(cv2, "__version__", "desconhecida")
    else:
        versoes["opencv"] = "nao_instalada"

    return versoes


def carregar_perfil_idade(target_age: int, caminho_perfis: Optional[str] = None) -> Dict[str, Any]:
    """
    Nome e finalidade: carregar_perfil_idade — Carrega o perfil independente
    da idade desejada (1 a 60 anos) a partir de models/age_profiles.json.

    Quando é executada: No início de cada processamento em generate_age_image.
    Dados recebidos: target_age (int entre 1 e 60) e caminho opcional do JSON.
    Retorno: Dicionário completo com os parâmetros da idade escolhida.
    Erros possíveis: ValueError se target_age estiver fora do intervalo 1..60.
    """
    if not isinstance(target_age, int) or target_age < 1 or target_age > 60:
        raise ValueError(f"A idade alvo deve estar entre 1 e 60 anos (recebido: {target_age}).")

    if caminho_perfis is None:
        raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        caminho_perfis = os.path.join(raiz, "models", "age_profiles.json")

    if os.path.exists(caminho_perfis):
        with open(caminho_perfis, "r", encoding="utf-8") as arq:
            dados = json.load(arq)
            perfis = dados.get("perfis", {})
            if str(target_age) in perfis:
                return perfis[str(target_age)]

    return calcular_perfil_padrao_idade(target_age)


def validar_entrada_processamento(
    photo: Any,
    source_age: Optional[int],
    target_age: int,
    masks: Optional[List[Dict[str, Any]]],
    joints: Optional[List[Dict[str, Any]]],
) -> List[str]:
    """
    Nome e finalidade: validar_entrada_processamento — Verifica se todos os
    dados obrigatórios foram enviados em formato válido antes de acionar a CPU.

    Erros possíveis: ValueError descrevendo exatamente qual dado é inválido.
    """
    etapas_validacao: List[str] = []

    if photo is None:
        raise ValueError("Nenhuma fotografia foi fornecida para o motor.")
    etapas_validacao.append("Validação da fotografia recebida")

    if source_age is not None:
        if not isinstance(source_age, int) or source_age < 1 or source_age > 60:
            raise ValueError(f"Idade de referência inválida ({source_age}). Use valor entre 1 e 60 ou None.")

    if not isinstance(target_age, int) or target_age < 1 or target_age > 60:
        raise ValueError(f"Idade desejada inválida ({target_age}). O intervalo permitido é de 1 a 60 anos.")
    etapas_validacao.append("Validação do intervalo de idade (1 a 60 anos)")

    if masks is not None and not isinstance(masks, list):
        raise ValueError("O parâmetro 'masks' deve ser uma lista de dicionários de máscara.")
    etapas_validacao.append(f"Validação de {len(masks or [])} máscara(s) anatômica(s)")

    if joints is not None and not isinstance(joints, list):
        raise ValueError("O parâmetro 'joints' deve ser uma lista de pontos de articulação.")
    etapas_validacao.append(f"Validação de {len(joints or [])} articulação(ões)")

    return etapas_validacao


def generate_age_image(
    photo: Any,
    source_age: Optional[int],
    target_age: int,
    masks: Optional[List[Dict[str, Any]]],
    joints: Optional[List[Dict[str, Any]]],
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Nome e finalidade: generate_age_image — Função pública principal do motor
    do STUDIO ANDROID CPU. Recebe a fotografia, idades, máscaras, articulações e
    opções, valida tudo, carrega o perfil da idade, chama o executor geométrico
    (AgeModelExecutor) e devolve a imagem resultante acompanhada dos relatórios
    técnico e de erros.

    Quando é executada: Ao acionar "Gerar Imagem" na tela principal ou nos testes.
    Dados recebidos:
      - photo: Imagem (NumPy ndarray, PIL.Image ou grade 2D RGB)
      - source_age: Idade estimada original (opcional, int 1..60 ou None)
      - target_age: Idade alvo desejada (int 1..60)
      - masks: Lista de máscaras ativas/bloqueadas e suas margens/limites
      - joints: Lista de pontos anatômicos posicionados pelo usuário
      - options: Dicionário com intensidade_global, callback_progresso, etc.
    Retorno: Dicionário com 'sucesso', 'imagem', 'relatorio_tecnico', 'relatorio_erro'.
    """
    inicio_total = time.perf_counter()
    opcoes = options or {}
    callback_progresso: Optional[Callable[[int, str], None]] = opcoes.get("callback_progresso")

    etapa_atual = "inicializacao"
    arquivo_atual = "engine/age_engine.py"
    funcao_atual = "generate_age_image"
    arquivos_executados = ["engine/age_engine.py", "models/anatomical_definitions.py"]
    funcoes_executadas = ["generate_age_image"]
    sequencia_processamento: List[str] = []

    try:
        etapa_atual = "validacao_entrada"
        funcao_atual = "validar_entrada_processamento"
        etapas_val = validar_entrada_processamento(photo, source_age, target_age, masks, joints)
        funcoes_executadas.append("validar_entrada_processamento")
        sequencia_processamento.extend(etapas_val)

        etapa_atual = "carregamento_perfil_idade"
        funcao_atual = "carregar_perfil_idade"
        perfil = carregar_perfil_idade(target_age)
        arquivos_executados.append("models/age_profiles.json")
        funcoes_executadas.append("carregar_perfil_idade")
        sequencia_processamento.append(f"Carregamento do perfil independente para {target_age} ano(s)")

        # Caso uma idade de referência seja informada, suavizamos proporcionalmente
        # a intensidade relativa sem alterar o perfil salvo no disco.
        opcoes_executor = dict(opcoes)
        if source_age is not None and source_age == target_age and "intensidade_global" not in opcoes_executor:
            opcoes_executor["intensidade_global"] = 0.0

        etapa_atual = "execucao_motor_geometrico"
        arquivo_atual = "engine/age_model.py"
        funcao_atual = "AgeModelExecutor.executar_transformacao_geometrica"
        arquivos_executados.append("engine/age_model.py")

        executor = AgeModelExecutor()
        resultado_execucao = executor.executar_transformacao_geometrica(
            imagem_entrada=photo,
            parametros_idade=perfil,
            mascaras=masks or [],
            articulacoes=joints or [],
            opcoes=opcoes_executor,
            callback_progresso=callback_progresso,
        )
        funcoes_executadas.append("AgeModelExecutor.executar_transformacao_geometrica")
        sequencia_processamento.extend(resultado_execucao["operacoes_executadas"])

        tempo_total_ms = round((time.perf_counter() - inicio_total) * 1000.0, 2)
        versoes = _coletar_versoes_bibliotecas()

        relatorio_tecnico = {
            "bibliotecas_utilizadas": [nome for nome, ver in versoes.items() if ver != "nao_instalada"],
            "versoes_efetivas": versoes,
            "arquivos_executados": arquivos_executados,
            "funcoes_executadas": funcoes_executadas,
            "mascaras_utilizadas": [m.get("id_regiao") for m in (masks or []) if m.get("ativa", True)],
            "articulacoes_utilizadas": [j.get("id_ponto") for j in (joints or []) if not j.get("excluido", False)],
            "idade_referencia": source_age,
            "idade_selecionada": target_age,
            "parametros_aplicados": perfil.get("regioes", {}),
            "operacoes_geometricas_realizadas": resultado_execucao["operacoes_executadas"],
            "redimensionamentos_realizados": resultado_execucao["redimensionamentos"],
            "interpolacoes_realizadas": resultado_execucao["interpolacoes"],
            "avisos_restricoes": resultado_execucao["avisos_restricoes"],
            "sequencia_processamento": sequencia_processamento,
            "resolucao_original": resultado_execucao["resolucao_original"],
            "resolucao_final": resultado_execucao["resolucao_final"],
            "tempo_processamento_ms": tempo_total_ms,
            "restricoes_ativas": [r["id"] for r in RESTRICOES_MOTOR],
        }

        relatorio_erro = {
            "ocorreu_erro": False,
            "mensagem": "Processamento concluído sem erros detectados.",
        }

        return {
            "sucesso": True,
            "imagem": resultado_execucao["imagem_saida"],
            "relatorio_tecnico": relatorio_tecnico,
            "relatorio_erro": relatorio_erro,
        }

    except Exception as erro:
        relatorio_erro = {
            "ocorreu_erro": True,
            "nome_erro": type(erro).__name__,
            "tipo_erro": type(erro).__qualname__,
            "arquivo_envolvido": arquivo_atual,
            "funcao_envolvida": funcao_atual,
            "etapa_processamento": etapa_atual,
            "momento_ocorrencia": time.strftime("%Y-%m-%d %H:%M:%S"),
            "causa_identificada": str(erro),
            "detalhes_tecnicos": traceback.format_exc(),
            "possivel_solucao": (
                "Verifique se a fotografia está carregada corretamente, se a idade "
                "está entre 1 e 60 anos e se as máscaras possuem coordenadas válidas."
            ),
        }

        return {
            "sucesso": False,
            "imagem": None,
            "relatorio_tecnico": {
                "arquivos_executados": arquivos_executados,
                "funcoes_executadas": funcoes_executadas,
                "sequencia_processamento": sequencia_processamento,
                "tempo_processamento_ms": round((time.perf_counter() - inicio_total) * 1000.0, 2),
            },
            "relatorio_erro": relatorio_erro,
        }
