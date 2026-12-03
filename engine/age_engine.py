# ==============================================================================
# Nome do arquivo: age_engine.py
# Caminho: /engine/age_engine.py
# Finalidade: Controlador principal do pipeline integrado em 15 etapas do
#             STUDIO ANDROID CPU. Orquestra validação, carregamento do perfil
#             de idade (1 a 60 anos), segmentação em CPU, proporções corporais,
#             reconstrução de detalhes (com proteção contra invenção), tratamento
#             da pele, rejuvenescimento facial, motor de cabelo, composição final,
#             correção de transições, medição de memória (tracemalloc) e
#             construção dos relatórios técnico e de erros com dados reais.
# O que ele controla:
#   - Interface pública única generate_age_image(photo, source_age, target_age, masks, joints, options)
#   - Sequência completa em 15 etapas reais executadas em CPU local
#   - Ativação modular via storage/engines_config.json ou options["engines_config"]
#   - Registro fiel somente dos motores e operações realmente executados
#   - Medição real de tempo (ms) e pico de memória (KB) via tracemalloc
# Quais partes do aplicativo utilizam esse arquivo:
#   - app/ui_principal.py, app/reports_manager.py, app/customization_center.py, tests/test_studio_cpu.py
# Quais arquivos ele chama:
#   - engine/age_model.py, engine/segmentation.py, engine/body_proportions.py,
#     engine/detail_reconstruction.py, engine/skin_reconstruction.py,
#     engine/facial_rejuvenation.py, engine/hair_engine.py, engine/local_ai_bridge.py,
#     models/age_profiles.json
# Bibliotecas utilizadas: json, os, sys, time, traceback, tracemalloc, typing.
# ==============================================================================

import json
import os
import sys
import time
import traceback
import tracemalloc
from typing import Any, Callable, Dict, List, Optional

from engine.age_model import (
    AgeModelExecutor,
    REGRAS_MOTOR_CONFIG,
    RESTRICOES_MOTOR,
    TEM_NUMPY,
    TEM_OPENCV,
    TEM_PILLOW,
    VERSAO_MOTOR,
    configurar_threads_cpu_android,
    liberar_buffers_cpu,
    obter_perfil_cpu_android,
    redimensionar_trabalho_adaptativo,
)
from engine.body_proportions import executar_motor_proporcoes_corporais
from engine.detail_reconstruction import executar_reconstrucao_detalhes
from engine.facial_rejuvenation import executar_rejuvenescimento_facial
from engine.hair_engine import executar_motor_cabelo
from engine.local_ai_bridge import (
    MATRIZ_ESTADO_CAPACIDADES,
    executar_inferencia_ia_local_se_disponivel,
)
from engine.quality_evaluator import avaliar_qualidade_transformacao
from engine.segmentation import (
    TEM_OPENCV as _SEG_CV2,
    TEM_SKIMAGE,
    construir_mapa_peso_mascaras,
    converter_grade_float_para_saida,
    converter_imagem_para_array_float,
    converter_imagem_para_grade_float,
    detectar_regioes_capilares,
    segmentar_subregioes_faciais,
)
from engine.skin_reconstruction import TEM_SCIPY, executar_reconstrucao_pele
from engine.vision_mediapipe import TEM_MEDIAPIPE, detectar_anatomia_local
from models.age_profiles_generator import calcular_perfil_padrao_idade
from models.anatomical_definitions import ARTICULACOES_ANATOMICAS, MAPA_REGIOES_POR_ID


def _coletar_versoes_bibliotecas() -> Dict[str, str]:
    """
    1. O que é essa função: Coletor das versões reais das bibliotecas de imagem e visão computacional no dispositivo.
    2. Para que serve: Registrar com fidelidade no relatório técnico quais das 6 bibliotecas locais (Pillow, NumPy, OpenCV, SciPy, scikit-image, MediaPipe) estão ativas.
    3. O que ela faz na imagem: Não altera pixels; apenas consulta o ambiente Python em execução.
    4. Quando é executada: Ao final de generate_age_image após concluir o processamento completo.
    5. Quais dados recebe: Nenhum argumento.
    6. Quais dados devolve: Dicionário {nome_biblioteca: versao_instalada_ou_nao_instalada}.
    7. Quais bibliotecas utiliza: sys e opcionalmente PIL, numpy, cv2, scipy, skimage e mediapipe.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Flags TEM_PILLOW, TEM_NUMPY, TEM_OPENCV, TEM_SCIPY, TEM_SKIMAGE e TEM_MEDIAPIPE.
    10. Quais restrições possui: Nunca simula versões nem instala pacotes durante o processamento offline.
    11. O que pode acontecer se for modificada: Pode ocultar incompatibilidades de bibliotecas no Android.
    """
    versoes: Dict[str, str] = {"python": sys.version.split()[0]}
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

    if TEM_OPENCV or _SEG_CV2:
        import cv2  # type: ignore
        versoes["opencv"] = getattr(cv2, "__version__", "desconhecida")
    else:
        versoes["opencv"] = "nao_instalada"

    if TEM_SCIPY:
        import scipy  # type: ignore
        versoes["scipy"] = getattr(scipy, "__version__", "desconhecida")
    else:
        versoes["scipy"] = "nao_instalada"

    if TEM_SKIMAGE:
        import skimage  # type: ignore
        versoes["skimage"] = getattr(skimage, "__version__", "desconhecida")
    else:
        versoes["skimage"] = "nao_instalada"

    if TEM_MEDIAPIPE:
        import mediapipe  # type: ignore
        versoes["mediapipe"] = getattr(mediapipe, "__version__", "desconhecida")
    else:
        versoes["mediapipe"] = "nao_instalada"

    return versoes


def _carregar_config_motores_ativa(opcoes: Dict[str, Any]) -> Dict[str, Any]:
    """
    1. O que é essa função: Leitor da configuração de ativação e parâmetros dos motores em CPU.
    2. Para que serve: Saber exatamente quais módulos o usuário deixou ativados/desativados e seus parâmetros.
    3. O que ela faz na imagem: Não toca nos pixels; carrega storage/engines_config.json ou opcoes["engines_config"].
    4. Quando é executada: Na etapa 6 do pipeline de 15 passos.
    5. Quais dados recebe: opcoes (dict) passado para generate_age_image.
    6. Quais dados devolve: Dicionário normalizado {motor_id: {"habilitado": bool, "parametros": dict}}.
    7. Quais bibliotecas utiliza: json, os, typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Habilitação individual de cada módulo (facial, pele, cabelo, proporções, detalhes, ia_local).
    10. Quais restrições possui: Nunca falha se storage/engines_config.json ainda não existir; usa defaults seguros.
    11. O que pode acontecer se for modificada: Pode ignorar desativações feitas pelo usuário em Configurações.
    """
    padrao = {
        "segmentacao": {"habilitado": True, "parametros": {}},
        "rejuvenescimento_facial": {"habilitado": True, "parametros": {}},
        "reconstrucao_pele": {"habilitado": True, "parametros": {}},
        "cabelo": {"habilitado": True, "parametros": {}},
        "proporcoes_corporais": {"habilitado": True, "parametros": {}},
        "reconstrucao_detalhes": {"habilitado": True, "parametros": {}},
        "ia_local": {"habilitado": False, "parametros": {}},
    }

    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    caminho = os.path.join(raiz, "storage", "engines_config.json")
    if os.path.exists(caminho):
        try:
            with open(caminho, "r", encoding="utf-8") as arq:
                dados = json.load(arq)
            for mid, mval in (dados.get("motores") or {}).items():
                if mid in padrao and isinstance(mval, dict):
                    padrao[mid]["habilitado"] = bool(mval.get("habilitado", padrao[mid]["habilitado"]))
                    if isinstance(mval.get("parametros"), dict):
                        padrao[mid]["parametros"] = dict(mval["parametros"])
        except Exception:
            pass

    override = opcoes.get("engines_config")
    if isinstance(override, dict):
        for mid, mval in override.items():
            if mid in padrao and isinstance(mval, dict):
                if "habilitado" in mval:
                    padrao[mid]["habilitado"] = bool(mval["habilitado"])
                if isinstance(mval.get("parametros"), dict):
                    p = dict(padrao[mid]["parametros"])
                    p.update(mval["parametros"])
                    padrao[mid]["parametros"] = p

    padrao["perfil_cpu_android"] = {
        "perfil_ativo": str(REGRAS_MOTOR_CONFIG.get("perfil_cpu_padrao", "equilibrado_cpu")),
    }
    if os.path.exists(caminho):
        try:
            with open(caminho, "r", encoding="utf-8") as arq:
                dados = json.load(arq)
            if isinstance(dados.get("perfil_cpu_android"), dict):
                padrao["perfil_cpu_android"].update(dados["perfil_cpu_android"])
        except Exception:
            pass

    if isinstance(override, dict) and isinstance(override.get("perfil_cpu_android"), dict):
        padrao["perfil_cpu_android"].update(override["perfil_cpu_android"])

    return padrao


def carregar_perfil_idade(target_age: int, caminho_perfis: Optional[str] = None) -> Dict[str, Any]:
    """
    1. O que é essa função: Carregador do perfil independente de parâmetros por idade (1 a 60 anos).
    2. Para que serve: Buscar as proporções geométricas e parâmetros dos módulos configurados para a idade alvo.
    3. O que ela faz na imagem: Não toca nos pixels; fornece os fatores para os motores executores.
    4. Quando é executada: Logo após validar_entrada_processamento dentro de generate_age_image.
    5. Quais dados recebe: target_age (int entre 1 e 60) e caminho_perfis opcional para models/age_profiles.json.
    6. Quais dados devolve: Dicionário com o perfil completo da idade escolhida ('regioes' e 'motores').
    7. Quais bibliotecas utiliza: json, os, typing e models.age_profiles_generator.
    8. Quais outras funções chama: calcular_perfil_padrao_idade caso o JSON não exista ou esteja incompleto.
    9. Quais parâmetros controla: idade_minima e idade_maxima de REGRAS_MOTOR_CONFIG e chave 'perfis'.
    10. Quais restrições possui: Recusa idades fora da faixa configurada (padrão 1 a 60 anos).
    11. O que pode acontecer se for modificada: Alterar o arquivo lido pode aplicar parâmetros errados de outra idade.
    """
    idade_min = int(REGRAS_MOTOR_CONFIG.get("idade_minima", 1))
    idade_max = int(REGRAS_MOTOR_CONFIG.get("idade_maxima", 60))
    if not isinstance(target_age, int) or target_age < idade_min or target_age > idade_max:
        raise ValueError(f"A idade alvo deve estar entre {idade_min} e {idade_max} anos (recebido: {target_age}).")

    if caminho_perfis is None:
        raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        caminho_perfis = os.path.join(raiz, "models", "age_profiles.json")

    padrao_calc = calcular_perfil_padrao_idade(target_age)
    if os.path.exists(caminho_perfis):
        with open(caminho_perfis, "r", encoding="utf-8") as arq:
            dados = json.load(arq)
            perfis = dados.get("perfis", {})
            if str(target_age) in perfis:
                perfil_lido = perfis[str(target_age)]
                if "motores" not in perfil_lido:
                    perfil_lido["motores"] = padrao_calc.get("motores", {})
                return perfil_lido

    return padrao_calc


def validar_entrada_processamento(
    photo: Any,
    source_age: Optional[int],
    target_age: int,
    masks: Optional[List[Dict[str, Any]]],
    joints: Optional[List[Dict[str, Any]]],
) -> List[str]:
    """
    1. O que é essa função: Portão inicial de validação de todos os dados recebidos pelo motor.
    2. Para que serve: Impedir que dados nulos, tipos errados ou idades inválidas cheguem aos algoritmos de pixels.
    3. O que ela faz na imagem: Não altera pixels; interrompe com ValueError claro antes do processamento.
    4. Quando é executada: No início de generate_age_image antes de carregar o perfil de idade.
    5. Quais dados recebe: photo, source_age (opcional), target_age, masks e joints.
    6. Quais dados devolve: Lista de etapas de validação realmente concluídas para o relatório técnico.
    7. Quais bibliotecas utiliza: typing e REGRAS_MOTOR_CONFIG.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: idade_minima, idade_maxima, obrigatoriedade da foto e tipo de lista em masks/joints.
    10. Quais restrições possui: Exige photo != None, target_age inteiro na faixa válida e masks/joints como listas.
    11. O que pode acontecer se for modificada: Relaxar validações pode causar falhas silenciosas ou erros de tipo dentro da malha.
    """
    etapas_validacao: List[str] = []
    idade_min = int(REGRAS_MOTOR_CONFIG.get("idade_minima", 1))
    idade_max = int(REGRAS_MOTOR_CONFIG.get("idade_maxima", 60))

    if photo is None:
        raise ValueError("Nenhuma fotografia foi fornecida para o motor.")
    etapas_validacao.append("Etapa 1/2: Carregamento e validação inicial da fotografia")

    if source_age is not None:
        if not isinstance(source_age, int) or source_age < idade_min or source_age > idade_max:
            raise ValueError(
                f"Idade de referência inválida ({source_age}). Use valor entre {idade_min} e {idade_max} ou None."
            )

    if not isinstance(target_age, int) or target_age < idade_min or target_age > idade_max:
        raise ValueError(
            f"Idade desejada inválida ({target_age}). O intervalo permitido é de {idade_min} a {idade_max} anos."
        )
    etapas_validacao.append(f"Validação do intervalo de idade ({idade_min} a {idade_max} anos)")

    if masks is not None and not isinstance(masks, list):
        raise ValueError("O parâmetro 'masks' deve ser uma lista de dicionários de máscara.")
    etapas_validacao.append(f"Validação de {len(masks or [])} máscara(s) anatômica(s)")

    if joints is not None and not isinstance(joints, list):
        raise ValueError("O parâmetro 'joints' deve ser uma lista de pontos de articulação.")
    etapas_validacao.append(f"Validação de {len(joints or [])} articulação(ões)")

    return etapas_validacao


def _mesclar_params_modulo(perfil_motores: Dict[str, Any], cfg_motores: Dict[str, Any], motor_id: str) -> Dict[str, Any]:
    """
    1. O que é essa função: Combinador seguro de parâmetros do perfil de idade com os ajustes do usuário em MOTORES DE TRANSFORMAÇÃO.
    2. Para que serve: Permitir que cada idade (1..60) tenha seus próprios parâmetros e o usuário ajuste globalmente nos motores.
    3. O que ela faz na imagem: Não toca nos pixels; mescla dicionários numéricos.
    4. Quando é executada: Na etapa 6 antes de chamar cada módulo especializado.
    5. Quais dados recebe: perfil_motores (da idade), cfg_motores (do usuário) e motor_id.
    6. Quais dados devolve: Dicionário final de parâmetros do módulo.
    7. Quais bibliotecas utiliza: typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Chaves específicas de cada módulo.
    10. Quais restrições possui: Nunca sobrescreve chaves com valores nulos.
    11. O que pode acontecer se for modificada: Pode fazer o motor ignorar configurações da aba MOTORES DE TRANSFORMAÇÃO.
    """
    base = dict(perfil_motores.get(motor_id, {}))
    cfg = cfg_motores.get(motor_id, {}).get("parametros", {})
    for k, v in cfg.items():
        if v is not None:
            if k in base and isinstance(base[k], (int, float)) and isinstance(v, (int, float)):
                # Média ponderada respeitando tanto o perfil específico da idade quanto o ajuste fino nos motores
                base[k] = round(0.5 * float(base[k]) + 0.5 * float(v), 4)
            else:
                base[k] = v
    return base


def _calcular_perfil_relativo_idade(
    perfil_origem: Optional[Dict[str, Any]],
    perfil_destino: Dict[str, Any],
) -> Dict[str, Any]:
    """
    1. O que é essa função: Calculador de razão proporcional relativa entre a idade de origem e a idade desejada.
    2. Para que serve: Evitar aplicar deformação absoluta em quem já tem idade próxima da desejada e suportar crescimento ou rejuvenescimento (1 a 60 anos).
    3. O que ela faz na imagem: Não toca nos pixels; calcula larguras e alturas relativas (destino / origem) e deltas verticais para AgeModelExecutor.
    4. Quando é executada: Na Etapa 6 de generate_age_image quando source_age é informada e difere de target_age.
    5. Quais dados recebe: perfil_origem (opcional) e perfil_destino carregados de age_profiles.json.
    6. Quais dados devolve: Dicionário no mesmo formato de perfil com 'regioes' ajustadas proporcionalmente.
    7. Quais bibliotecas utiliza: typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: largura, altura, deslocamento_y e escala relativa por grupo anatômico.
    10. Quais restrições possui: Nunca divide por zero; mantém teto de segurança intacto para aplicar_restricoes_de_seguranca.
    11. O que pode acontecer se for modificada: Sem razão relativa, transformar 46->18 ou 10->30 distorce a escala como se partisse sempre da mesma base.
    """
    if not perfil_origem:
        return perfil_destino

    reg_orig = perfil_origem.get("regioes", {})
    reg_dest = perfil_destino.get("regioes", {})
    relativas: Dict[str, Any] = {}
    for grupo, d in reg_dest.items():
        o = reg_orig.get(grupo, {})
        ol = max(0.35, float(o.get("largura", 1.0)))
        oa = max(0.35, float(o.get("altura", 1.0)))
        oe = max(0.35, float(o.get("escala", 1.0)))
        item = dict(d)
        item["largura"] = round(float(d.get("largura", 1.0)) / ol, 4)
        item["altura"] = round(float(d.get("altura", 1.0)) / oa, 4)
        item["escala"] = round(float(d.get("escala", 1.0)) / oe, 4)
        item["deslocamento_y"] = round(float(d.get("deslocamento_y", 0.0)) - float(o.get("deslocamento_y", 0.0)), 4)
        item["limite_deformacao"] = max(float(d.get("limite_deformacao", 0.2)), float(o.get("limite_deformacao", 0.2)))
        relativas[grupo] = item

    combinado = dict(perfil_destino)
    combinado["regioes"] = relativas
    return combinado


def _construir_mascaras_e_articulacoes_mediapipe(
    analise_mediapipe: Optional[Dict[str, Any]],
    mascaras_existentes: List[Dict[str, Any]],
    joints_existentes: List[Dict[str, Any]],
    forcar_auto_mascaras: bool = False,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool, bool]:
    """
    1. O que é essa função: Conversor automático dos resultados do MediaPipe em máscaras e articulações prontas para o motor de edição.
    2. Para que serve: Permitir que generate_age_image opere automaticamente com masks=[] ou joints=[] sem exigir desenho manual prévio.
    3. O que ela faz na imagem: Não toca nos pixels; monta dicionários padronizados de máscaras e pontos preservando áreas bloqueadas/manuais.
    4. Quando é executada: Logo após detectar_anatomia_local dentro de generate_age_image.
    5. Quais dados recebe: analise_mediapipe, mascaras_existentes, joints_existentes e forcar_auto_mascaras.
    6. Quais dados devolve: (mascaras_resultantes, joints_resultantes, usou_auto_mascaras, usou_auto_joints).
    7. Quais bibliotecas utiliza: MAPA_REGIOES_POR_ID e ARTICULACOES_ANATOMICAS.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Ativação automática por região detectada, origem e exclusão de pontos ausentes.
    10. Quais restrições possui: Nunca sobrescreve máscaras bloqueadas (bloqueada=True) nem máscaras já pintadas manualmente.
    11. O que pode acontecer se for modificada: Se sobrescrever bloqueios ou ativar regiões ausentes, quebra a invariância de áreas protegidas.
    """
    if not analise_mediapipe or not analise_mediapipe.get("detectado"):
        return mascaras_existentes, joints_existentes, False, False

    tem_masc_editavel = any(m.get("ativa", False) and not m.get("bloqueada", False) for m in mascaras_existentes)
    usou_auto_mascaras = False
    mascaras_saida = [dict(m) for m in mascaras_existentes]

    if not tem_masc_editavel or forcar_auto_mascaras:
        sug_map = analise_mediapipe.get("mascaras_sugeridas") or {}
        if isinstance(sug_map, dict) and sug_map:
            por_id: Dict[str, Dict[str, Any]] = {
                str(m.get("id_regiao", "")): dict(m)
                for m in mascaras_saida
                if m.get("id_regiao")
            }
            tem_especificas = any(k != "mascara_corporal" for k in sug_map.keys())
            for rid, box in sug_map.items():
                if not isinstance(box, dict):
                    continue
                existente = por_id.get(rid)
                if existente and (existente.get("bloqueada", False) or str(existente.get("origem", "")).lower() == "manual"):
                    continue
                if rid == "mascara_corporal" and tem_especificas:
                    continue
                definicao = MAPA_REGIOES_POR_ID.get(rid)
                camada = definicao.camada if definicao else "esqueleto"
                grupo = definicao.grupo_parametro if definicao else "tronco"
                por_id[rid] = {
                    "id_regiao": rid,
                    "nome_exibicao": definicao.nome_exibicao if definicao else rid,
                    "camada": camada,
                    "lado": definicao.lado if definicao else "centro",
                    "grupo_parametro": grupo,
                    "ativa": True,
                    "bloqueada": False,
                    "visivel": True,
                    "origem": str(box.get("origem", "mediapipe_holistic")),
                    "status": str(box.get("status", "identificada")),
                    "confianca": float(box.get("confianca", 0.85)),
                    "centro_x": float(box.get("centro_x", 0.5)),
                    "centro_y": float(box.get("centro_y", 0.5)),
                    "raio_x": float(box.get("raio_x", 0.12)),
                    "raio_y": float(box.get("raio_y", 0.12)),
                    "tracos": list(box.get("tracos") or []),
                    "margem_px": 8,
                    "margem_proporcional": 0.02,
                    "suavizacao_borda": 0.65,
                    "tolerancia": 0.05,
                    "area_protecao": 0.25,
                    "intensidade": 1.0,
                    "limite_deformacao": 0.25,
                }
                usou_auto_mascaras = True
            mascaras_saida = list(por_id.values())

    usou_auto_joints = False
    joints_saida = [dict(j) for j in joints_existentes if isinstance(j, dict)]
    if not joints_saida:
        sug_j = analise_mediapipe.get("articulacoes_sugeridas") or {}
        if isinstance(sug_j, dict) and sug_j:
            for art in ARTICULACOES_ANATOMICAS:
                encontrado = sug_j.get(art.id_ponto)
                if isinstance(encontrado, dict):
                    joints_saida.append(
                        {
                            "id_ponto": art.id_ponto,
                            "nome_exibicao": art.nome_exibicao,
                            "lado": art.lado,
                            "regiao_associada": art.regiao_associada,
                            "x": float(encontrado.get("x", art.guia_x_frontal)),
                            "y": float(encontrado.get("y", art.guia_y_frontal)),
                            "precisao": 1.0,
                            "bloqueado": False,
                            "excluido": False,
                            "confianca": float(encontrado.get("confianca", 0.85)),
                            "identificado": True,
                        }
                    )
                else:
                    joints_saida.append(
                        {
                            "id_ponto": art.id_ponto,
                            "nome_exibicao": art.nome_exibicao,
                            "lado": art.lado,
                            "regiao_associada": art.regiao_associada,
                            "x": art.guia_x_frontal,
                            "y": art.guia_y_frontal,
                            "precisao": 1.0,
                            "bloqueado": False,
                            "excluido": True,
                            "confianca": 0.0,
                            "identificado": False,
                        }
                    )
            usou_auto_joints = True

    return mascaras_saida, joints_saida, usou_auto_mascaras, usou_auto_joints


def generate_age_image(
    photo: Any,
    source_age: Optional[int],
    target_age: int,
    masks: Optional[List[Dict[str, Any]]],
    joints: Optional[List[Dict[str, Any]]],
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Orquestrador principal do pipeline integrado em 15 etapas do STUDIO ANDROID CPU.
    2. Para que serve: Executar de forma coordenada e modular todas as transformações locais em CPU com proteção absoluta de áreas bloqueadas/não mascaradas.
    3. O que ela faz na imagem:
       1. Carregamento da imagem
       2. Análise inicial e abertura de rastreamento de memória (tracemalloc)
       3. Identificação das regiões disponíveis (segmentação facial, pele e cabelo)
       4. Aplicação dos mapas de máscaras e proteção
       5. Interpretação das articulações
       6. Carregamento dos parâmetros por idade (1-60) e config dos motores
       7. Ajustes geométricos e de malha base (age_model.py)
       8. Reconstrução de detalhes (com checagem anti-alucinação)
       9. Tratamento da pele (filtro bilateral + YCbCr + pequenas manchas)
       10. Rejuvenescimento facial (separação de frequências + rugas + contorno)
       11. Processamento capilar (volume + tonalidade + fios + contorno)
       12. Processamento corporal expandido (body_proportions.py)
       13. Composição final
       14. Correção de transições e proteção estrita das regiões bloqueadas
       15. Geração do relatório técnico completo e de erros
    4. Quando é executada: Ao acionar 'Aplicar filtro e Gerar imagem', nos testes do Editor e na suíte unittest.
    5. Quais dados recebe: photo (NumPy/PIL/grade RGB), source_age (opcional), target_age (1..60), masks, joints e options.
    6. Quais dados devolve: Dicionário com 'sucesso', 'imagem', 'relatorio_tecnico' e 'relatorio_erro'.
    7. Quais bibliotecas utiliza: json, os, sys, time, traceback, tracemalloc, typing e todos os módulos engine/*.
    8. Quais outras funções chama: Todos os módulos especializados habilitados e AgeModelExecutor.
    9. Quais parâmetros controla: Fluxo completo em 15 etapas, intensidade_global, postura e engines_config.
    10. Quais restrições possui: Nunca mascara exceções; nunca simula IA; nunca edita fora de máscaras ativas ou dentro de bloqueios.
    11. O que pode acontecer se for modificada: Alterar sua assinatura ou chaves de retorno quebra a interface principal e os testes.
    """
    inicio_total = time.perf_counter()
    tracemalloc_iniciado_aqui = not tracemalloc.is_tracing()
    if tracemalloc_iniciado_aqui:
        tracemalloc.start()

    opcoes = options or {}
    callback_progresso: Optional[Callable[[int, str], None]] = opcoes.get("callback_progresso")
    postura = str(opcoes.get("postura", "frente"))

    etapa_atual = "1_carregamento"
    arquivo_atual = "engine/age_engine.py"
    funcao_atual = "generate_age_image"
    arquivos_executados = ["engine/age_engine.py", "models/anatomical_definitions.py"]
    funcoes_executadas = ["generate_age_image"]
    motores_executados: List[str] = []
    sequencia_processamento: List[str] = []
    limitacoes_informacao: List[str] = []

    try:
        # ETAPA 1 e 2: Carregamento e Análise Inicial
        etapa_atual = "1_2_carregamento_e_analise"
        funcao_atual = "validar_entrada_processamento"
        etapas_val = validar_entrada_processamento(photo, source_age, target_age, masks, joints)
        funcoes_executadas.append("validar_entrada_processamento")
        sequencia_processamento.extend(etapas_val)

        # ETAPA 6 (antecipação segura do perfil, direção etária e config de motores)
        etapa_atual = "6_carregamento_parametros"
        funcao_atual = "carregar_perfil_idade"
        perfil = carregar_perfil_idade(target_age)
        perfil_origem = carregar_perfil_idade(source_age) if source_age is not None else None
        perfil_execucao = (
            _calcular_perfil_relativo_idade(perfil_origem, perfil)
            if (perfil_origem is not None and source_age != target_age)
            else perfil
        )
        if source_age is not None:
            direcao_etaria = (
                "rejuvenescimento"
                if target_age < source_age
                else "envelhecimento"
                if target_age > source_age
                else "neutra"
            )
        else:
            direcao_etaria = "rejuvenescimento" if target_age <= 32 else "envelhecimento"

        cfg_motores = _carregar_config_motores_ativa(opcoes)
        perfil_cpu_cfg = cfg_motores.get("perfil_cpu_android", {})
        perfil_cpu_solicitado = opcoes.get("perfil_cpu") or (
            perfil_cpu_cfg.get("perfil_ativo") if isinstance(perfil_cpu_cfg, dict) else None
        )
        opcoes_cpu_merge = dict(perfil_cpu_cfg) if isinstance(perfil_cpu_cfg, dict) else {}
        opcoes_cpu_merge.update(opcoes)
        perfil_cpu_info = obter_perfil_cpu_android(perfil_cpu_solicitado, opcoes_cpu_merge)
        info_threads_cpu = configurar_threads_cpu_android(perfil_cpu_info["num_threads_cpu"])
        funcoes_executadas.extend(["obter_perfil_cpu_android", "configurar_threads_cpu_android"])

        arquivos_executados.append("models/age_profiles.json")
        funcoes_executadas.extend(["carregar_perfil_idade", "_calcular_perfil_relativo_idade"])
        sequencia_processamento.append(
            f"Etapa 6: Perfil independente {target_age} ano(s) carregado (direção={direcao_etaria}, cpu={perfil_cpu_info['id']}, threads={info_threads_cpu['threads_configuradas']})"
        )

        params_prop_cfg = (cfg_motores.get("proporcoes_corporais") or {}).get("parametros", {})
        opcoes_executor = dict(opcoes)
        opcoes_executor["perfil_cpu"] = perfil_cpu_info["id"]
        opcoes_executor["max_lado_trabalho_px"] = perfil_cpu_info["max_lado_trabalho_px"]
        opcoes_executor["tamanho_bloco_px"] = perfil_cpu_info["tamanho_bloco_px"]
        opcoes_executor["num_threads_cpu"] = perfil_cpu_info["num_threads_cpu"]
        opcoes_executor["liberar_buffers_intermediarios"] = perfil_cpu_info["liberar_buffers_intermediarios"]
        opcoes_executor.setdefault("proteger_fundo", params_prop_cfg.get("proteger_fundo", 0.85))
        opcoes_executor.setdefault("proteger_roupas", params_prop_cfg.get("proteger_roupas", 0.35))
        opcoes_executor.setdefault(
            "preservacao_continuidade_juntas",
            params_prop_cfg.get("preservacao_continuidade_juntas", 0.78),
        )
        if source_age is not None and source_age == target_age and "intensidade_global" not in opcoes_executor:
            opcoes_executor["intensidade_global"] = 0.0
        intensidade_efetiva = float(opcoes_executor.get("intensidade_global", 1.0))

        mascaras_originais_lista = [dict(m) for m in (masks or []) if isinstance(m, dict)]
        joints_originais_lista = [dict(j) for j in (joints or []) if isinstance(j, dict)]

        # Redimensionamento adaptativo inteligente de trabalho para proteger RAM em CPU Android
        (
            foto_trabalho,
            w_trab,
            h_trab,
            orig_w,
            orig_h,
            escala_trabalho,
            foi_redimensionada_trabalho,
        ) = redimensionar_trabalho_adaptativo(photo, perfil_cpu_info["max_lado_trabalho_px"])
        funcoes_executadas.append("redimensionar_trabalho_adaptativo")
        buffers_liberados_total = 0
        if foi_redimensionada_trabalho:
            sequencia_processamento.append(
                f"Otimização CPU ({perfil_cpu_info['id']}): resolução de trabalho ajustada de {orig_w}x{orig_h} para {w_trab}x{h_trab}"
            )

        # Integração com Seleção Corporal (cache por hash_foto ou contorno enviado via options)
        body_sel_info: Optional[Dict[str, Any]] = None
        mascara_body_sel_2d: Optional[List[List[float]]] = None
        reutilizou_cache_selecao = False
        raw_body_sel = opcoes.get("body_selection")
        hash_foto_opt = opcoes.get("hash_foto") or (
            raw_body_sel.get("hash_foto") if isinstance(raw_body_sel, dict) else None
        )
        if isinstance(raw_body_sel, dict) and raw_body_sel.get("contorno_poligono"):
            body_sel_info = dict(raw_body_sel)
        elif isinstance(hash_foto_opt, str) and hash_foto_opt.strip():
            try:
                from app.body_mask_manager import carregar_selecao_foto

                carregada_sel = carregar_selecao_foto(hash_foto_opt.strip())
                sel_cache = carregada_sel.get("selecao") if isinstance(carregada_sel, dict) else None
                if (
                    isinstance(carregada_sel, dict)
                    and carregada_sel.get("encontrado")
                    and isinstance(sel_cache, dict)
                    and sel_cache.get("contorno_poligono")
                ):
                    body_sel_info = sel_cache
                    reutilizou_cache_selecao = True
                    arquivos_executados.append("app/body_mask_manager.py")
                    funcoes_executadas.append("carregar_selecao_foto")
            except Exception:
                pass

        if body_sel_info and isinstance(body_sel_info.get("contorno_poligono"), list) and len(body_sel_info["contorno_poligono"]) >= 3:
            from app.body_mask_manager import rasterizar_poligono_para_mascara

            contorno_sel = body_sel_info["contorno_poligono"]
            suav_sel = max(0, min(12, int(body_sel_info.get("suavizacao_borda_px", 3))))
            mascara_body_sel_2d = rasterizar_poligono_para_mascara(
                contorno_sel,
                w_trab,
                h_trab,
                suavizacao_borda_px=suav_sel,
            )
            if "app/body_mask_manager.py" not in arquivos_executados:
                arquivos_executados.append("app/body_mask_manager.py")
            if "rasterizar_poligono_para_mascara" not in funcoes_executadas:
                funcoes_executadas.append("rasterizar_poligono_para_mascara")

            if not joints_originais_lista and isinstance(body_sel_info.get("articulacoes"), list):
                joints_originais_lista = [
                    {
                        **dict(j),
                        "excluido": bool(j.get("excluido", False) or (j.get("visivel", True) is False)),
                    }
                    for j in body_sel_info["articulacoes"]
                    if isinstance(j, dict)
                ]

            tem_masc_ativa = any(m.get("ativa", False) and not m.get("bloqueada", False) for m in mascaras_originais_lista)
            if not tem_masc_ativa:
                xs_sel = [float(p[0]) for p in contorno_sel]
                ys_sel = [float(p[1]) for p in contorno_sel]
                min_x, max_x = min(xs_sel), max(xs_sel)
                min_y, max_y = min(ys_sel), max(ys_sel)
                step_sel = max(1, len(contorno_sel) // 24)
                mascaras_originais_lista.append(
                    {
                        "id_regiao": "mascara_corporal",
                        "nome_exibicao": "Máscara corporal selecionada",
                        "camada": "corporal",
                        "lado": "centro",
                        "grupo_parametro": "tronco",
                        "ativa": True,
                        "bloqueada": False,
                        "visivel": True,
                        "origem": "selecao_corporal",
                        "centro_x": round((min_x + max_x) * 0.5, 4),
                        "centro_y": round((min_y + max_y) * 0.5, 4),
                        "raio_x": round(max(0.08, (max_x - min_x) * 0.5), 4),
                        "raio_y": round(max(0.12, (max_y - min_y) * 0.5), 4),
                        "tracos": [
                            {"x": float(p[0]), "y": float(p[1]), "r": 22, "tipo": "adicionar"}
                            for p in contorno_sel[::step_sel]
                        ],
                        "margem_px": 6,
                        "suavizacao_borda": 0.65,
                        "tolerancia": 0.05,
                        "area_protecao": 0.25,
                        "intensidade": 1.0,
                        "limite_deformacao": 0.25,
                    }
                )
            sequencia_processamento.append(
                f"Seleção corporal aplicada ({len(contorno_sel)} vértices, suavização={suav_sel}px, cache={reutilizou_cache_selecao})"
            )

        # Detecção anatômica local offline (MediaPipe Holistic) antes das transformações
        analise_mediapipe: Optional[Dict[str, Any]] = None
        w_ent, h_ent = w_trab, h_trab
        deve_rodar_mp_inicio = (not reutilizou_cache_selecao) and (
            bool(opcoes.get("detectar_mediapipe", False))
            or (
                opcoes.get("detectar_mediapipe") is not False
                and min(w_ent, h_ent) >= 120
                and TEM_MEDIAPIPE
                and cfg_motores["segmentacao"]["habilitado"]
            )
        )
        if deve_rodar_mp_inicio and TEM_MEDIAPIPE:
            arquivo_atual = "engine/vision_mediapipe.py"
            funcao_atual = "detectar_anatomia_local"
            analise_mediapipe = detectar_anatomia_local(foto_trabalho, incluir_segmentacao_corporal=True)
            arquivos_executados.append("engine/vision_mediapipe.py")
            funcoes_executadas.append("detectar_anatomia_local")
            if analise_mediapipe.get("detectado"):
                sequencia_processamento.append(
                    f"Etapa 3: MediaPipe Holistic offline ({analise_mediapipe.get('enquadramento')}) "
                    f"detectou {analise_mediapipe.get('pessoas_detectadas_count', 1)} pessoa(s), "
                    f"{len(analise_mediapipe.get('articulacoes_sugeridas', {}))}/19 articulações, "
                    f"FaceMesh={analise_mediapipe.get('face_landmarks_count', 0)} pts, "
                    f"Mãos={analise_mediapipe.get('maos_detectadas', 0)}, postura={analise_mediapipe.get('subpostura_detalhada', analise_mediapipe.get('postura_sugerida'))}"
                )

        # Alimentação automática do motor quando nenhuma máscara/articulação manual foi enviada
        mascaras_originais_lista, joints_efetivos, usou_auto_mascaras, usou_auto_joints = _construir_mascaras_e_articulacoes_mediapipe(
            analise_mediapipe,
            mascaras_originais_lista,
            joints_originais_lista,
            forcar_auto_mascaras=bool(opcoes.get("auto_mascaras_mediapipe", False)),
        )
        funcoes_executadas.append("_construir_mascaras_e_articulacoes_mediapipe")
        if usou_auto_mascaras or usou_auto_joints:
            sequencia_processamento.append(
                f"Etapa 4: Alimentação automática do motor via MediaPipe "
                f"(auto_mascaras={usou_auto_mascaras}, auto_articulacoes={usou_auto_joints}, total_mascaras={len(mascaras_originais_lista)})"
            )
            if analise_mediapipe and analise_mediapipe.get("postura_sugerida") and "postura" not in opcoes:
                postura = str(analise_mediapipe.get("postura_sugerida"))

        # Guarda de segurança: não executar transformações dependentes de pontos obrigatórios ausentes
        regioes_ausentes_mp = {
            str(r.get("id_regiao")): str(r.get("motivo", "Região não identificada automaticamente."))
            for r in (analise_mediapipe.get("regioes_nao_identificadas", []) if analise_mediapipe else [])
            if isinstance(r, dict) and r.get("id_regiao")
        }
        regioes_bloqueadas_por_ausencia: List[str] = []
        mascaras_para_execucao: List[Dict[str, Any]] = []
        avisos_ausencia: List[str] = []
        for m in mascaras_originais_lista:
            m_copia = dict(m)
            rid = str(m_copia.get("id_regiao", ""))
            eh_manual = str(m_copia.get("origem", "")).lower() == "manual"
            if (
                analise_mediapipe is not None
                and analise_mediapipe.get("detectado")
                and m_copia.get("ativa", False)
                and not m_copia.get("bloqueada", False)
                and not eh_manual
                and not opcoes.get("forcar_regioes_ausentes", False)
                and rid in regioes_ausentes_mp
            ):
                m_copia["ativa"] = False
                regioes_bloqueadas_por_ausencia.append(rid)
                motivo_aus = regioes_ausentes_mp[rid]
                msg_aus = f"Transformação ignorada em '{rid}' por ausência de pontos anatômicos obrigatórios: {motivo_aus}"
                if msg_aus not in limitacoes_informacao:
                    limitacoes_informacao.append(msg_aus)
                if msg_aus not in avisos_ausencia:
                    avisos_ausencia.append(msg_aus)
            mascaras_para_execucao.append(m_copia)

        if (
            postura == "costas"
            or (
                analise_mediapipe is not None
                and analise_mediapipe.get("detectado")
                and analise_mediapipe.get("postura_sugerida") == "costas"
                and not any(str(m.get("origem", "")).lower() == "manual" and m.get("camada") == "facial" for m in mascaras_originais_lista)
            )
        ):
            for m_copia in mascaras_para_execucao:
                if m_copia.get("ativa", False) and not m_copia.get("bloqueada", False) and (
                    m_copia.get("camada") == "facial" or m_copia.get("id_regiao") == "rosto"
                ):
                    m_copia["ativa"] = False
                    rid = str(m_copia.get("id_regiao", ""))
                    if rid not in regioes_bloqueadas_por_ausencia:
                        regioes_bloqueadas_por_ausencia.append(rid)
                        msg_costas = f"Região facial '{rid}' ignorada automaticamente porque a pessoa está de costas."
                        limitacoes_informacao.append(msg_costas)
                        avisos_ausencia.append(msg_costas)

        # ETAPA 7 (núcleo geométrico base): engine/age_model.py
        etapa_atual = "7_ajustes_geometricos_base"
        arquivo_atual = "engine/age_model.py"
        funcao_atual = "AgeModelExecutor.executar_transformacao_geometrica"
        arquivos_executados.append("engine/age_model.py")

        if body_sel_info and isinstance(body_sel_info.get("contorno_poligono"), list):
            base_mp = dict(analise_mediapipe) if isinstance(analise_mediapipe, dict) else {}
            base_mp["contorno_pessoa"] = body_sel_info["contorno_poligono"]
            opcoes_executor["analise_mediapipe"] = base_mp
        elif analise_mediapipe is not None and "analise_mediapipe" not in opcoes_executor:
            opcoes_executor["analise_mediapipe"] = analise_mediapipe

        executor = AgeModelExecutor()
        resultado_execucao = executor.executar_transformacao_geometrica(
            imagem_entrada=foto_trabalho,
            parametros_idade=perfil_execucao,
            mascaras=mascaras_para_execucao,
            articulacoes=joints_efetivos,
            opcoes=opcoes_executor,
            callback_progresso=callback_progresso,
        )
        arquivos_executados.append("engine/body_proportions.py")
        funcoes_executadas.extend(
            [
                "AgeModelExecutor.executar_transformacao_geometrica",
                "extrair_segmentos_osseos_corporais",
                "construir_mapa_isolamento_fundo_corporal",
            ]
        )
        sequencia_processamento.extend(resultado_execucao["operacoes_executadas"])
        motores_executados.append("age_model_geometrico")

        imagem_trabalho = resultado_execucao["imagem_saida"]
        if mascara_body_sel_2d is not None:
            if TEM_NUMPY:
                import numpy as _np_bs  # type: ignore

                arr_orig_bs = _np_bs.asarray(foto_trabalho, dtype=_np_bs.float32)
                arr_edit_bs = _np_bs.asarray(imagem_trabalho, dtype=_np_bs.float32)
                alpha_bs = _np_bs.asarray(mascara_body_sel_2d, dtype=_np_bs.float32)[:, :, None]
                imagem_trabalho = _np_bs.clip(
                    _np_bs.rint(arr_orig_bs * (1.0 - alpha_bs) + arr_edit_bs * alpha_bs),
                    0,
                    255,
                ).astype(_np_bs.uint8)
            elif isinstance(imagem_trabalho, list) and isinstance(foto_trabalho, list):
                for yy_bs in range(min(len(imagem_trabalho), len(mascara_body_sel_2d))):
                    for xx_bs in range(min(len(imagem_trabalho[yy_bs]), len(mascara_body_sel_2d[yy_bs]))):
                        a_bs = mascara_body_sel_2d[yy_bs][xx_bs]
                        if a_bs <= 0.0:
                            imagem_trabalho[yy_bs][xx_bs] = tuple(foto_trabalho[yy_bs][xx_bs])
                        elif a_bs < 1.0:
                            po = foto_trabalho[yy_bs][xx_bs]
                            pe = imagem_trabalho[yy_bs][xx_bs]
                            imagem_trabalho[yy_bs][xx_bs] = (
                                int(round(po[0] * (1.0 - a_bs) + pe[0] * a_bs)),
                                int(round(po[1] * (1.0 - a_bs) + pe[1] * a_bs)),
                                int(round(po[2] * (1.0 - a_bs) + pe[2] * a_bs)),
                            )
        operacoes_avancadas: List[str] = list(resultado_execucao["operacoes_executadas"])
        avisos_gerais: List[str] = list(resultado_execucao["avisos_restricoes"]) + avisos_ausencia
        redimensionamentos = list(resultado_execucao["redimensionamentos"])
        resumo_corporal_exec: Optional[Dict[str, Any]] = resultado_execucao.get("corporal_articulado_resumo")
        integridade_malha_exec: Optional[Dict[str, Any]] = resultado_execucao.get("integridade_malha_base")
        otimizacao_cpu_info = dict(resultado_execucao.get("otimizacao_cpu") or {})
        otimizacao_cpu_info["foi_redimensionada_trabalho"] = foi_redimensionada_trabalho
        otimizacao_cpu_info["escala_trabalho"] = escala_trabalho
        otimizacao_cpu_info["resolucao_original"] = [orig_w, orig_h]
        otimizacao_cpu_info["resolucao_trabalho"] = [w_trab, h_trab]
        interpolacoes_execucao = list(resultado_execucao["interpolacoes"])
        del resultado_execucao
        if perfil_cpu_info.get("liberar_buffers_intermediarios", True):
            buffers_liberados_total += liberar_buffers_cpu(True)["objetos_coletados"]
            funcoes_executadas.append("liberar_buffers_cpu")

        # Executar camadas avançadas em CPU quando há máscaras ativas e intensidade > 0
        mascaras_lista = mascaras_para_execucao
        tem_mascara_editavel = any(m.get("ativa", False) and not m.get("bloqueada", False) for m in mascaras_lista)
        avaliacao_qualidade: Optional[Dict[str, Any]] = None
        resumo_facial_exec: Optional[Dict[str, Any]] = None
        resumo_pele_exec: Optional[Dict[str, Any]] = None
        resumo_cabelo_exec: Optional[Dict[str, Any]] = None
        resumo_detalhes_exec: Optional[Dict[str, Any]] = None

        if tem_mascara_editavel and intensidade_efetiva > 0.0:
            etapa_atual = "3_4_5_segmentacao_e_mapas"
            arquivo_atual = "engine/segmentation.py"
            if TEM_NUMPY:
                import numpy as _np  # type: ignore

                grade_float, largura, altura = converter_imagem_para_array_float(imagem_trabalho)
                grade_original_ref, _, _ = converter_imagem_para_array_float(foto_trabalho)
                mapa_editavel_geral, mapa_protecao = construir_mapa_peso_mascaras(
                    mascaras_lista, largura, altura, retornar_numpy=True
                )
            else:
                _np = None  # type: ignore
                grade_float, largura, altura = converter_imagem_para_grade_float(imagem_trabalho)
                grade_original_ref, _, _ = converter_imagem_para_grade_float(foto_trabalho)
                mapa_editavel_geral, mapa_protecao = construir_mapa_peso_mascaras(mascaras_lista, largura, altura)
            arquivos_executados.append("engine/segmentation.py")

            seg_facial: Dict[str, Any] = {"tem_regiao_facial": False}
            seg_cabelo: Dict[str, Any] = {"tem_cabelo": False}
            if cfg_motores["segmentacao"]["habilitado"]:
                arquivo_atual = "engine/segmentation.py"
                funcao_atual = "segmentar_subregioes_faciais"
                seg_facial = segmentar_subregioes_faciais(
                    mascaras_lista,
                    joints_efetivos,
                    largura,
                    altura,
                    retornar_numpy=TEM_NUMPY,
                    pontos_mediapipe=analise_mediapipe,
                )
                seg_cabelo = detectar_regioes_capilares(
                    grade_float, largura, altura, mascaras_lista, retornar_numpy=TEM_NUMPY
                )
                funcoes_executadas.extend(["segmentar_subregioes_faciais", "detectar_regioes_capilares"])
                motores_executados.append("segmentacao")
                sequencia_processamento.append(
                    f"Etapas 3-5: Segmentação concluída (facial={seg_facial['tem_regiao_facial']}, cabelo={seg_cabelo['tem_cabelo']})"
                )

            perfil_motores = perfil.get("motores", {})

            # ETAPA 8: Reconstrução de detalhes (verificando suficiência de informação)
            if cfg_motores["reconstrucao_detalhes"]["habilitado"]:
                etapa_atual = "8_reconstrucao_detalhes"
                arquivo_atual = "engine/detail_reconstruction.py"
                funcao_atual = "executar_reconstrucao_detalhes"
                params_det = _mesclar_params_modulo(perfil_motores, cfg_motores, "reconstrucao_detalhes")
                res_det = executar_reconstrucao_detalhes(
                    grade_float, largura, altura, mascaras_lista, mapa_protecao, params_det, intensidade_efetiva
                )
                grade_float = res_det["grade_saida"]
                limitacoes_informacao.extend(res_det.get("limitacoes_registradas", []))
                operacoes_avancadas.extend(res_det.get("operacoes", []))
                if "engine/detail_reconstruction.py" not in arquivos_executados:
                    arquivos_executados.append("engine/detail_reconstruction.py")
                funcoes_executadas.extend(["executar_reconstrucao_detalhes", "aplicar_realce_multiescala_conservador"])
                resumo_detalhes_exec = {
                    "executado": bool(res_det.get("executado")),
                    "regioes_reconstruidas": res_det.get("regioes_reconstruidas", []),
                    "escalas_aplicadas": res_det.get("escalas_aplicadas", []),
                    "limitacoes_count": len(res_det.get("limitacoes_registradas", [])),
                    "tempo_ms": float(res_det.get("tempo_ms", 0.0)),
                }
                if res_det.get("executado"):
                    motores_executados.append("reconstrucao_detalhes")
                sequencia_processamento.append("Etapa 8: Auditoria anti-alucinação e reconstrução multiescala de detalhes")

            # ETAPA 9: Tratamento de pele (cobrindo rosto, pescoço e áreas corporais mascaradas com filtro YCbCr)
            if cfg_motores["reconstrucao_pele"]["habilitado"]:
                etapa_atual = "9_tratamento_pele"
                arquivo_atual = "engine/skin_reconstruction.py"
                funcao_atual = "executar_reconstrucao_pele"
                params_pele = _mesclar_params_modulo(perfil_motores, cfg_motores, "reconstrucao_pele")
                pele_tex_perfil = perfil_motores.get("pele_textura", {})
                if isinstance(pele_tex_perfil, dict):
                    params_pele.setdefault("equalizacao_iluminacao", pele_tex_perfil.get("uniformidade_corpo_rosto", 0.38))
                    if "elasticidade_cutanea" in pele_tex_perfil and "suavizacao_bilateral" in params_pele:
                        params_pele["suavizacao_bilateral"] = round(
                            0.7 * float(params_pele["suavizacao_bilateral"])
                            + 0.3 * float(pele_tex_perfil["elasticidade_cutanea"]),
                            4,
                        )
                params_pele["direcao_etaria"] = direcao_etaria

                if seg_facial.get("tem_regiao_facial"):
                    mapa_f = seg_facial["mapa_facial"]
                    mapa_cab_bloq = seg_cabelo.get("mapa_cabelo") if seg_cabelo.get("tem_cabelo") else None
                    if TEM_NUMPY and _np is not None:
                        mapa_pele_alvo = _np.maximum(mapa_f, mapa_editavel_geral * 0.88)
                        if mapa_cab_bloq is not None:
                            mapa_pele_alvo = mapa_pele_alvo * (1.0 - mapa_cab_bloq)
                    else:
                        mapa_pele_alvo = [
                            [
                                max(mapa_f[yy][xx], mapa_editavel_geral[yy][xx] * 0.88)
                                * (1.0 - (mapa_cab_bloq[yy][xx] if mapa_cab_bloq else 0.0))
                                for xx in range(largura)
                            ]
                            for yy in range(altura)
                        ]
                else:
                    mapa_pele_alvo = mapa_editavel_geral

                res_pele = executar_reconstrucao_pele(
                    grade_float,
                    largura,
                    altura,
                    mapa_pele_alvo,
                    mapa_protecao,
                    params_pele,
                    intensidade_efetiva,
                    mapa_facial=seg_facial.get("mapa_facial") if seg_facial.get("tem_regiao_facial") else None,
                )
                grade_float = res_pele["grade_saida"]
                operacoes_avancadas.extend(res_pele.get("operacoes", []))
                arquivos_executados.append("engine/skin_reconstruction.py")
                funcoes_executadas.extend(["executar_reconstrucao_pele", "equalizar_macro_iluminacao_rosto_corpo"])
                resumo_pele_exec = {
                    "executado": bool(res_pele.get("executado")),
                    "pixels_processados": int(res_pele.get("pixels_processados", 0)),
                    "harmonizacao_macro_px": int(res_pele.get("harmonizacao_macro_px", 0)),
                    "poros_preservados": bool(res_pele.get("poros_preservados", True)),
                    "tempo_ms": float(res_pele.get("tempo_ms", 0.0)),
                }
                if res_pele.get("executado"):
                    motores_executados.append("reconstrucao_pele")
                sequencia_processamento.append("Etapa 9: Tratamento multiescala de pele (Lab/YCbCr macro + poros)")

            # ETAPA 10: Processamento facial bidirecional (Rejuvenescimento ou Envelhecimento em 3 escalas + marcos IDW)
            if cfg_motores["rejuvenescimento_facial"]["habilitado"] and seg_facial.get("tem_regiao_facial"):
                etapa_atual = "10_rejuvenescimento_facial"
                arquivo_atual = "engine/facial_rejuvenation.py"
                funcao_atual = "executar_rejuvenescimento_facial"
                params_rejuv = _mesclar_params_modulo(perfil_motores, cfg_motores, "rejuvenescimento_facial")
                rugas_perfil = perfil_motores.get("rugas_expressao", {})
                if isinstance(rugas_perfil, dict):
                    params_rejuv.setdefault("suavizacao_testa_olhos", rugas_perfil.get("suavizacao_testa_olhos", 0.5))
                    params_rejuv.setdefault("atenuacao_sulco_nasolabial", rugas_perfil.get("atenuacao_sulco_nasolabial", 0.5))
                    params_rejuv.setdefault("suavizacao_pescoco_colo", rugas_perfil.get("suavizacao_pescoco_colo", 0.5))
                    params_rejuv.setdefault("vincos_testa_glabela", rugas_perfil.get("vincos_testa_glabela", 0.35))
                    params_rejuv.setdefault("pes_de_galinha_intensidade", rugas_perfil.get("pes_de_galinha_intensidade", 0.32))
                    params_rejuv.setdefault("sulco_nasolabial_envelhecimento", rugas_perfil.get("sulco_nasolabial_envelhecimento", 0.38))
                params_rejuv["direcao_etaria"] = direcao_etaria
                if source_age is not None and source_age != target_age:
                    params_rejuv["fator_delta_etario"] = round(max(0.45, min(1.25, 0.55 + abs(target_age - source_age) / 36.0)), 4)
                else:
                    params_rejuv["fator_delta_etario"] = 1.0

                res_rejuv = executar_rejuvenescimento_facial(
                    grade_float, largura, altura, seg_facial, mapa_protecao, params_rejuv, intensidade_efetiva
                )
                grade_float = res_rejuv["grade_saida"]
                operacoes_avancadas.extend(res_rejuv.get("operacoes", []))
                arquivos_executados.append("engine/facial_rejuvenation.py")
                funcoes_executadas.append("executar_rejuvenescimento_facial")
                if "extrair_zonas_e_ancoras_faciais" not in funcoes_executadas:
                    funcoes_executadas.append("extrair_zonas_e_ancoras_faciais")
                resumo_facial_exec = {
                    "executado": bool(res_rejuv.get("executado")),
                    "direcao_etaria": direcao_etaria,
                    "fonte_ancoras": res_rejuv.get("fonte_ancoras", seg_facial.get("fonte_ancoras", "estimativa_proporcional_rosto")),
                    "zonas_processadas": res_rejuv.get("zonas_processadas", []),
                    "pixels_processados": int(res_rejuv.get("pixels_processados", 0)),
                    "pixels_deformados": int(res_rejuv.get("pixels_deformados", 0)),
                    "tempo_ms": float(res_rejuv.get("tempo_ms", 0.0)),
                }
                if res_rejuv.get("executado"):
                    motores_executados.append("rejuvenescimento_facial")
                sequencia_processamento.append(
                    f"Etapa 10: Processamento facial em 3 escalas + marcos IDW ({direcao_etaria}, ancoras={resumo_facial_exec['fonte_ancoras']})"
                )

            # ETAPA 11: Processamento capilar
            if cfg_motores["cabelo"]["habilitado"] and seg_cabelo.get("tem_cabelo"):
                etapa_atual = "11_processamento_capilar"
                arquivo_atual = "engine/hair_engine.py"
                funcao_atual = "executar_motor_cabelo"
                params_cab = _mesclar_params_modulo(perfil_motores, cfg_motores, "cabelo")
                params_cab["direcao_etaria"] = direcao_etaria
                res_cab = executar_motor_cabelo(
                    grade_float, largura, altura, seg_cabelo, mapa_protecao, params_cab, intensidade_efetiva
                )
                grade_float = res_cab["grade_saida"]
                operacoes_avancadas.extend(res_cab.get("operacoes", []))
                arquivos_executados.append("engine/hair_engine.py")
                funcoes_executadas.extend(["executar_motor_cabelo", "calcular_orientacao_fios_tensor", "realcar_fios_direcional"])
                resumo_cabelo_exec = {
                    "executado": bool(res_cab.get("executado")),
                    "pixels_processados": int(res_cab.get("pixels_processados", 0)),
                    "coerencia_direcional_media": float(res_cab.get("coerencia_direcional_media", 0.0)),
                    "angulo_dominante_graus": float(res_cab.get("angulo_dominante_graus", 0.0)),
                    "tempo_ms": float(res_cab.get("tempo_ms", 0.0)),
                }
                if res_cab.get("executado"):
                    motores_executados.append("cabelo")
                sequencia_processamento.append(f"Etapa 11: Processamento capilar direcional ({direcao_etaria}) preservando reflexos")
                if perfil_cpu_info.get("liberar_buffers_intermediarios", True):
                    buffers_liberados_total += liberar_buffers_cpu(True)["objetos_coletados"]

            # ETAPA 12: Motor expandido de proporções corporais
            if cfg_motores["proporcoes_corporais"]["habilitado"] and not opcoes.get("pular_proporcoes_extra"):
                etapa_atual = "12_proporcoes_corporais"
                arquivo_atual = "engine/body_proportions.py"
                funcao_atual = "executar_motor_proporcoes_corporais"
                params_prop = cfg_motores["proporcoes_corporais"].get("parametros", {})
                chaves_ajuste_fator = ("ajuste_tronco", "ajuste_ombros", "ajuste_membros", "ajuste_quadris")
                # Só aplica delta extra se usuário configurou fator de ajuste diferente de 1.0 (evita deformar 2 vezes)
                tem_ajuste_extra = any(abs(float(params_prop.get(k, 1.0)) - 1.0) > 0.005 for k in chaves_ajuste_fator)
                if tem_ajuste_extra:
                    res_prop = executar_motor_proporcoes_corporais(
                        grade_float,
                        largura,
                        altura,
                        mascaras_lista,
                        joints_efetivos,
                        perfil_execucao,
                        mapa_protecao,
                        params_prop,
                        intensidade_efetiva,
                        postura,
                        pontos_mediapipe=analise_mediapipe,
                    )
                    grade_float = res_prop["grade_saida"]
                    operacoes_avancadas.extend(res_prop.get("operacoes", []))
                    avisos_gerais.extend(res_prop.get("avisos_postura", []))
                    if "engine/body_proportions.py" not in arquivos_executados:
                        arquivos_executados.append("engine/body_proportions.py")
                    funcoes_executadas.append("executar_motor_proporcoes_corporais")
                    if res_prop.get("executado"):
                        motores_executados.append("proporcoes_corporais")
                        if isinstance(resumo_corporal_exec, dict):
                            resumo_corporal_exec["proporcoes_extra_executado"] = True
                            if res_prop.get("ossos_utilizados"):
                                resumo_corporal_exec["ossos_ativos"] = res_prop["ossos_utilizados"]
                    sequencia_processamento.append("Etapa 12: Ajustes finos de proporções corporais articuladas por ossos")

            # Opcional honesto: ponte de IA local (só roda se usuário ativou E existir runtime + pesos reais)
            if cfg_motores["ia_local"]["habilitado"]:
                res_ia = executar_inferencia_ia_local_se_disponivel(imagem_trabalho)
                arquivos_executados.append("engine/local_ai_bridge.py")
                funcoes_executadas.append("executar_inferencia_ia_local_se_disponivel")
                if res_ia.get("executou"):
                    imagem_trabalho = res_ia["imagem_saida"]
                    grade_float, _, _ = converter_imagem_para_grade_float(imagem_trabalho)
                    motores_executados.append("ia_local")
                    operacoes_avancadas.append(res_ia["motivo"])
                else:
                    avisos_gerais.append(f"IA Local: {res_ia['motivo']}")

            # ETAPA 13 e 14: Composição final, correção de transições, proteção estrita e auditoria de qualidade
            etapa_atual = "13_14_composicao_e_protecao"
            if TEM_NUMPY and _np is not None:
                bloq_ou_fora = (mapa_protecao >= 0.99) | (mapa_editavel_geral <= 0.001)
                if mascara_body_sel_2d is not None:
                    alpha_fin = _np.asarray(mascara_body_sel_2d, dtype=_np.float32)[:, :, None]
                    grade_float = (grade_original_ref * (1.0 - alpha_fin) + grade_float * alpha_fin).astype(_np.float32)
                    bloq_ou_fora = bloq_ou_fora | (alpha_fin[:, :, 0] <= 0.0)
                grade_float = _np.where(bloq_ou_fora[:, :, None], grade_original_ref, grade_float).astype(_np.float32)
            else:
                for y in range(altura):
                    for x in range(largura):
                        alpha_fin_py = mascara_body_sel_2d[y][x] if mascara_body_sel_2d is not None else 1.0
                        if mapa_protecao[y][x] >= 0.99 or mapa_editavel_geral[y][x] <= 0.001 or alpha_fin_py <= 0.0:
                            grade_float[y][x] = [
                                grade_original_ref[y][x][0],
                                grade_original_ref[y][x][1],
                                grade_original_ref[y][x][2],
                            ]
                        elif alpha_fin_py < 1.0:
                            grade_float[y][x] = [
                                grade_original_ref[y][x][0] * (1.0 - alpha_fin_py) + grade_float[y][x][0] * alpha_fin_py,
                                grade_original_ref[y][x][1] * (1.0 - alpha_fin_py) + grade_float[y][x][1] * alpha_fin_py,
                                grade_original_ref[y][x][2] * (1.0 - alpha_fin_py) + grade_float[y][x][2] * alpha_fin_py,
                            ]

            arquivo_atual = "engine/quality_evaluator.py"
            funcao_atual = "avaliar_qualidade_transformacao"
            _, pico_bytes_parcial = tracemalloc.get_traced_memory()
            avaliacao_qualidade = avaliar_qualidade_transformacao(
                grade_original=grade_original_ref,
                grade_final=grade_float,
                largura=largura,
                altura=altura,
                mapa_editavel=mapa_editavel_geral,
                mapa_protecao=mapa_protecao,
                mapa_facial=seg_facial.get("mapa_facial") if seg_facial.get("tem_regiao_facial") else None,
                mapa_expressao=seg_facial.get("mapa_protecao_expressao") if seg_facial.get("tem_regiao_facial") else None,
                regioes_ajustadas=[r.get("regiao", "") for r in redimensionamentos],
                tempo_ms=(time.perf_counter() - inicio_total) * 1000.0,
                pico_memoria_kb=pico_bytes_parcial / 1024.0,
                analise_mediapipe=analise_mediapipe,
                segmentacao_facial=seg_facial,
                segmentacao_cabelo=seg_cabelo,
                resumo_corporal=resumo_corporal_exec,
                resumo_facial=resumo_facial_exec,
                articulacoes=joints_efetivos,
                integridade_malha_base=integridade_malha_exec,
            )
            arquivos_executados.append("engine/quality_evaluator.py")
            funcoes_executadas.extend(["avaliar_qualidade_transformacao", "avaliar_integridade_malha_jacobiano"])

            imagem_trabalho = converter_grade_float_para_saida(grade_float, foto_trabalho)
            sequencia_processamento.append("Etapas 13-14: Composição final, proteção estrita e avaliação automática em 4 dimensões")
            if perfil_cpu_info.get("liberar_buffers_intermediarios", True):
                del grade_float, grade_original_ref
                buffers_liberados_total += liberar_buffers_cpu(True)["objetos_coletados"]

        if avaliacao_qualidade is None:
            if TEM_NUMPY:
                grade_orig_fb, largura_fb, altura_fb = converter_imagem_para_array_float(foto_trabalho)
                grade_fin_fb, _, _ = converter_imagem_para_array_float(imagem_trabalho)
                mapa_ed_fb, mapa_pr_fb = construir_mapa_peso_mascaras(
                    mascaras_lista, largura_fb, altura_fb, retornar_numpy=True
                )
            else:
                grade_orig_fb, largura_fb, altura_fb = converter_imagem_para_grade_float(foto_trabalho)
                grade_fin_fb, _, _ = converter_imagem_para_grade_float(imagem_trabalho)
                mapa_ed_fb, mapa_pr_fb = construir_mapa_peso_mascaras(mascaras_lista, largura_fb, altura_fb)
            _, pico_bytes_fb = tracemalloc.get_traced_memory()
            avaliacao_qualidade = avaliar_qualidade_transformacao(
                grade_original=grade_orig_fb,
                grade_final=grade_fin_fb,
                largura=largura_fb,
                altura=altura_fb,
                mapa_editavel=mapa_ed_fb,
                mapa_protecao=mapa_pr_fb,
                regioes_ajustadas=[r.get("regiao", "") for r in redimensionamentos],
                tempo_ms=(time.perf_counter() - inicio_total) * 1000.0,
                pico_memoria_kb=pico_bytes_fb / 1024.0,
                analise_mediapipe=analise_mediapipe,
                resumo_corporal=resumo_corporal_exec,
                articulacoes=joints_efetivos,
                integridade_malha_base=integridade_malha_exec,
            )
            arquivos_executados.append("engine/quality_evaluator.py")
            funcoes_executadas.extend(["avaliar_qualidade_transformacao", "avaliar_integridade_malha_jacobiano"])

        # ETAPA 15: Relatório técnico final com memória real medida
        etapa_atual = "15_relatorio_final"
        _, pico_bytes = tracemalloc.get_traced_memory()
        if tracemalloc_iniciado_aqui:
            tracemalloc.stop()

        tempo_total_ms = round((time.perf_counter() - inicio_total) * 1000.0, 2)
        if avaliacao_qualidade is not None:
            avaliacao_qualidade["tempo_ms"] = tempo_total_ms
            avaliacao_qualidade["pico_memoria_kb"] = round(pico_bytes / 1024.0, 2)

        versoes = _coletar_versoes_bibliotecas()
        sequencia_processamento.append("Etapa 15: Consolidação do relatório técnico completo")

        relatorio_tecnico = {
            "versao_motor": VERSAO_MOTOR,
            "bibliotecas_utilizadas": [nome for nome, ver in versoes.items() if ver != "nao_instalada"],
            "versoes_efetivas": versoes,
            "arquivos_executados": arquivos_executados,
            "funcoes_executadas": funcoes_executadas,
            "motores_executados": motores_executados,
            "mascaras_utilizadas": [m.get("id_regiao") for m in mascaras_lista if m.get("ativa", True)],
            "articulacoes_utilizadas": [j.get("id_ponto") for j in joints_efetivos if not j.get("excluido", False)],
            "idade_referencia": source_age,
            "idade_selecionada": target_age,
            "direcao_etaria": direcao_etaria,
            "parametros_aplicados": perfil.get("regioes", {}),
            "parametros_relativos_calculados": perfil_execucao.get("regioes", {}),
            "parametros_motores_aplicados": perfil.get("motores", {}),
            "operacoes_geometricas_realizadas": operacoes_avancadas,
            "redimensionamentos_realizados": redimensionamentos,
            "interpolacoes_realizadas": interpolacoes_execucao,
            "avisos_restricoes": avisos_gerais,
            "limitacoes_informacao": limitacoes_informacao,
            "sequencia_processamento": sequencia_processamento,
            "resolucao_original": [orig_w, orig_h],
            "resolucao_final": [w_trab, h_trab],
            "tempo_processamento_ms": tempo_total_ms,
            "pico_memoria_kb": round(pico_bytes / 1024.0, 2),
            "perfil_cpu_aplicado": perfil_cpu_info,
            "otimizacao_cpu": {
                **otimizacao_cpu_info,
                "buffers_liberados_total": int(otimizacao_cpu_info.get("buffers_liberados_objetos", 0)) + buffers_liberados_total,
            },
            "restricoes_ativas": [r["id"] for r in RESTRICOES_MOTOR],
            "avaliacao_qualidade": avaliacao_qualidade,
            "transformacao_facial_resumo": resumo_facial_exec,
            "transformacao_corporal_resumo": resumo_corporal_exec,
            "pele_multiescala_resumo": resumo_pele_exec,
            "cabelo_direcional_resumo": resumo_cabelo_exec,
            "detalhes_multiescala_resumo": resumo_detalhes_exec,
            "matriz_capacidades": MATRIZ_ESTADO_CAPACIDADES,
            "body_selection_resumo": (
                {
                    "ativa": True,
                    "hash_foto": hash_foto_opt,
                    "reutilizou_cache": reutilizou_cache_selecao,
                    "pontos_contorno": len(body_sel_info.get("contorno_poligono", [])),
                    "suavizacao_borda_px": int(body_sel_info.get("suavizacao_borda_px", 3)),
                    "origem": body_sel_info.get("origem", "selecao_corporal"),
                }
                if body_sel_info is not None
                else None
            ),
            "mediapipe_resumo": (
                {
                    "detectado": analise_mediapipe.get("detectado", False),
                    "metodo_principal": analise_mediapipe.get("metodo_principal", "mediapipe_holistic"),
                    "modelos_utilizados": analise_mediapipe.get("modelos_utilizados", []),
                    "pessoas_detectadas_count": analise_mediapipe.get("pessoas_detectadas_count", 0),
                    "pose_detectada": analise_mediapipe.get("pose_detectada", False),
                    "confianca_media": analise_mediapipe.get("confianca_media", 0.0),
                    "face_landmarks_count": analise_mediapipe.get("face_landmarks_count", 0),
                    "maos_detectadas": analise_mediapipe.get("maos_detectadas", 0),
                    "dedos_landmarks_count": analise_mediapipe.get("dedos_landmarks_count", 0),
                    "postura_sugerida": analise_mediapipe.get("postura_sugerida"),
                    "subpostura_detalhada": analise_mediapipe.get("subpostura_detalhada"),
                    "enquadramento": analise_mediapipe.get("enquadramento", "indefinido"),
                    "articulacoes_identificadas_count": len(analise_mediapipe.get("articulacoes_sugeridas", {})),
                    "articulacoes_nao_identificadas": analise_mediapipe.get("articulacoes_nao_identificadas", []),
                    "regioes_identificadas_count": len(analise_mediapipe.get("mascaras_sugeridas", {})),
                    "regioes_nao_identificadas": analise_mediapipe.get("regioes_nao_identificadas", []),
                    "regioes_ignoradas_por_ausencia": regioes_bloqueadas_por_ausencia,
                    "camadas_resumo": analise_mediapipe.get("camadas_resumo", {}),
                    "alimentacao_automatica_motor": usou_auto_mascaras or usou_auto_joints,
                    "contorno_pontos_count": len(analise_mediapipe.get("contorno_pessoa", [])),
                    "esqueleto_conexoes_count": len(analise_mediapipe.get("esqueleto_conexoes", [])),
                    "tempo_ms": analise_mediapipe.get("tempo_ms", 0.0),
                }
                if analise_mediapipe is not None
                else None
            ),
        }

        relatorio_erro = {
            "ocorreu_erro": False,
            "mensagem": "Processamento concluído sem erros detectados.",
        }

        return {
            "sucesso": True,
            "imagem": imagem_trabalho,
            "relatorio_tecnico": relatorio_tecnico,
            "relatorio_erro": relatorio_erro,
        }

    except Exception as erro:
        if tracemalloc_iniciado_aqui and tracemalloc.is_tracing():
            tracemalloc.stop()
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
                "versao_motor": VERSAO_MOTOR,
                "arquivos_executados": arquivos_executados,
                "funcoes_executadas": funcoes_executadas,
                "motores_executados": motores_executados,
                "sequencia_processamento": sequencia_processamento,
                "tempo_processamento_ms": round((time.perf_counter() - inicio_total) * 1000.0, 2),
            },
            "relatorio_erro": relatorio_erro,
        }
