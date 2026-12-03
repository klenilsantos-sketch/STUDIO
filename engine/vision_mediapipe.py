# ==============================================================================
# Nome do arquivo: vision_mediapipe.py
# Caminho: /engine/vision_mediapipe.py
# Finalidade: Integração local e 100% offline do MediaPipe (Holistic como opção
#             principal, complementado por Pose, FaceMesh, Hands e
#             SelfieSegmentation + diagnóstico dos módulos Tasks Vision) para
#             identificação anatômica automática do corpo inteiro, rosto, mãos,
#             contorno corporal, esqueleto e cálculo de máscaras regionais com
#             indicadores de confiança e tratamento honesto de regiões ausentes.
# O que ele controla:
#   - Diagnóstico local do pacote MediaPipe, Tasks Vision e modelos .tflite embutidos
#   - Detecção automática em passo único via MediaPipe Holistic (model_complexity=1)
#   - Fallbacks locais (FaceMesh em recorte, Hands, SelfieSegmentation) sem rede
#   - Mapeamento dos 19 pontos anatômicos oficiais sem inventar pontos ausentes
#   - Extração do contorno corporal (OpenCV), esqueleto e 478 marcos faciais
#   - Cálculo geométrico de máscaras segmentadas independentes por largura real
# Quais partes do aplicativo utilizam esse arquivo:
#   - app/bridge_cli.py (detecção automática ao importar foto e análise prévia)
#   - engine/age_engine.py (etapa de visão computacional e validação de pontos)
#   - engine/segmentation.py (sub-regiões faciais orientadas por marcos reais)
#   - app/library_manager.py, app/customization_center.py
# Bibliotecas utilizadas: mediapipe, cv2, numpy, PIL (quando disponíveis).
# ==============================================================================

import importlib.util
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from models.anatomical_definitions import ARTICULACOES_ANATOMICAS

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
    import mediapipe as mp  # type: ignore

    TEM_MEDIAPIPE = True
except ImportError:
    mp = None  # type: ignore
    TEM_MEDIAPIPE = False


LIMIAR_CONFIANCA_POSE = 0.35
LIMIAR_ENQUADRAMENTO_MIN = -0.02
LIMIAR_ENQUADRAMENTO_MAX = 1.02
MAX_DIM_ANALISE_MOBILE = 960

# Grupos de índices da malha facial MediaPipe (468/478 marcos)
FACEMESH_OLHOS: List[int] = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
]
FACEMESH_OLHO_ESQ_POLILINHA: List[int] = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398, 362]
FACEMESH_OLHO_DIR_POLILINHA: List[int] = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33]
FACEMESH_SOBRANCELHAS: List[int] = [
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
    300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
]
FACEMESH_SOBR_ESQ_POLILINHA: List[int] = [276, 283, 282, 295, 285, 336, 296, 334, 293, 300]
FACEMESH_SOBR_DIR_POLILINHA: List[int] = [46, 53, 52, 65, 55, 107, 66, 105, 63, 70]
FACEMESH_NARIZ: List[int] = [1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 98, 115, 168, 195, 197, 220, 275, 278, 294, 327, 344, 440]
FACEMESH_NARIZ_POLILINHA: List[int] = [168, 6, 197, 195, 5, 4, 1, 2, 98, 327]
FACEMESH_LABIOS: List[int] = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
]
FACEMESH_LABIOS_POLILINHA: List[int] = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]
FACEMESH_CONTORNO: List[int] = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10,
]
FACEMESH_TESTA: List[int] = [10, 338, 297, 332, 284, 109, 67, 103, 54, 21, 151, 9, 8]
FACEMESH_QUEIXO_MANDIBULA: List[int] = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 58]
FACEMESH_BOCHECHAS: List[int] = [50, 101, 118, 119, 123, 147, 187, 205, 206, 207, 280, 330, 347, 348, 352, 376, 411, 425, 426, 427]

# Conexões anatômicas do esqueleto usando exclusivamente os 19 IDs oficiais
ESQUELETO_CONEXOES_OFICIAIS: List[Tuple[str, str]] = [
    ("centro_cabeca", "base_cabeca"),
    ("base_cabeca", "pescoco"),
    ("pescoco", "ombro_esquerdo"),
    ("pescoco", "ombro_direito"),
    ("ombro_esquerdo", "ombro_direito"),
    ("ombro_esquerdo", "cotovelo_esquerdo"),
    ("cotovelo_esquerdo", "punho_esquerdo"),
    ("ombro_direito", "cotovelo_direito"),
    ("cotovelo_direito", "punho_direito"),
    ("pescoco", "centro_torax"),
    ("centro_torax", "centro_tronco"),
    ("centro_tronco", "regiao_abdominal"),
    ("regiao_abdominal", "pelve"),
    ("ombro_esquerdo", "quadril_esquerdo"),
    ("ombro_direito", "quadril_direito"),
    ("pelve", "quadril_esquerdo"),
    ("pelve", "quadril_direito"),
    ("quadril_esquerdo", "quadril_direito"),
    ("quadril_esquerdo", "joelho_esquerdo"),
    ("joelho_esquerdo", "tornozelo_esquerdo"),
    ("quadril_direito", "joelho_direito"),
    ("joelho_direito", "tornozelo_direito"),
]

NOMES_ARTICULACOES_OFICIAIS: Dict[str, str] = {
    art.id_ponto: art.nome_exibicao for art in ARTICULACOES_ANATOMICAS
}


def _clamp01(valor: float) -> float:
    """
    1. O que é essa função: Limitador simples para coordenadas normalizadas entre 0.0 e 1.0.
    2. Para que serve: Evitar coordenadas fora das bordas da fotografia ao montar caixas e traços.
    3. O que ela faz na imagem: Não toca nos pixels; apenas restringe números escalares.
    4. Quando é executada: Durante cálculos geométricos de pontos e máscaras.
    5. Quais dados recebe: valor (float).
    6. Quais dados devolve: float no intervalo [0.0, 1.0].
    7. Quais bibliotecas utiliza: Python padrão.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Limite superior e inferior de normalização [0, 1].
    10. Quais restrições possui: Aceita apenas valores finitos convertíveis para float.
    11. O que pode acontecer se for modificada: Coordenadas fora de [0, 1] geram traços fora do canvas.
    """
    return max(0.0, min(1.0, float(valor)))


def _ponto_no_enquadramento(x: float, y: float) -> bool:
    """
    1. O que é essa função: Verificador se uma coordenada normalizada pertence à área visível da fotografia.
    2. Para que serve: Impedir que previsões extrapoladas do Pose fora da foto (ex.: y=1.35) sejam aceitas como reais.
    3. O que ela faz na imagem: Não altera pixels; avalia coordenadas (x, y).
    4. Quando é executada: Ao filtrar os 33 marcos do MediaPipe Holistic/Pose.
    5. Quais dados recebe: x (float), y (float).
    6. Quais dados devolve: bool indicando se está dentro da margem aceitável da imagem.
    7. Quais bibliotecas utiliza: math e constantes de enquadramento.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: LIMIAR_ENQUADRAMENTO_MIN e LIMIAR_ENQUADRAMENTO_MAX.
    10. Quais restrições possui: Rejeita NaN, Inf e pontos fora de [-0.02, 1.02].
    11. O que pode acontecer se for modificada: Aceitar pontos fora do quadro inventa joelhos/pés em fotos de busto.
    """
    if math.isnan(x) or math.isnan(y) or math.isinf(x) or math.isinf(y):
        return False
    return LIMIAR_ENQUADRAMENTO_MIN <= x <= LIMIAR_ENQUADRAMENTO_MAX and LIMIAR_ENQUADRAMENTO_MIN <= y <= LIMIAR_ENQUADRAMENTO_MAX


def diagnosticar_mediapipe_local() -> Dict[str, Any]:
    """
    1. O que é essa função: Inspetor técnico local dos componentes MediaPipe (Holistic, Pose, Face, Hands, Segmenter) e modelos .tflite embutidos.
    2. Para que serve: Verificar sem acesso à internet quais APIs e pesos offline estão disponíveis no ambiente Python/Android.
    3. O que ela faz na imagem: Não analisa imagem; apenas inspeciona os diretórios e módulos instalados.
    4. Quando é executada: Na tela de Configurações, testes unitários e cabeçalho da análise anatômica.
    5. Quais dados recebe: Nenhum argumento.
    6. Quais dados devolve: Dicionário com versão, status Holistic/Tasks Vision, catálogo de modelos .tflite (nome, tamanho KB, licença Apache 2.0, finalidade) e notas Android.
    7. Quais bibliotecas utiliza: importlib.util, os e mediapipe (quando instalado).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Flags locais e inventário de arquivos .tflite dentro do pacote.
    10. Quais restrições possui: 100% offline; jamais baixa arquivos nem simula modelos ausentes.
    11. O que pode acontecer se for modificada: Pode reportar disponibilidade incorreta para o usuário.
    """
    tem_mp = TEM_MEDIAPIPE and mp is not None
    versao = getattr(mp, "__version__", None) if tem_mp else None
    modelos_detalhados: List[Dict[str, Any]] = []
    tem_holistic_solution = False
    tasks_vision_disponiveis: List[str] = []

    if tem_mp and mp is not None:
        tem_holistic_solution = hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic")
        if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
            for cls_nome in [
                "HolisticLandmarker",
                "PoseLandmarker",
                "FaceLandmarker",
                "HandLandmarker",
                "ImageSegmenter",
            ]:
                if hasattr(mp.tasks.vision, cls_nome):
                    tasks_vision_disponiveis.append(cls_nome)

        pasta_mp = os.path.dirname(mp.__file__)
        pasta_modulos = os.path.join(pasta_mp, "modules")
        finalidades_modelos = {
            "holistic_landmark": "Orquestração Holistic (recorte fino de mão e grafo CPU)",
            "pose_detection": "Detecção inicial da pessoa e caixa corporal",
            "pose_landmark": "33 pontos anatômicos e máscara de pose corporal",
            "face_detection": "Localização do rosto em curto e médio alcance",
            "face_landmark": "Malha facial de 468/478 pontos (olhos, nariz, boca, contorno)",
            "iris_landmark": "Refinamento ocular e íris (pontos 468..477)",
            "palm_detection": "Detecção local das palmas das mãos",
            "hand_landmark": "21 marcos por mão e dedos",
            "selfie_segmentation": "Separação pessoa vs fundo (máscara corporal)",
        }
        if os.path.isdir(pasta_modulos):
            for raiz_dir, _, arquivos in os.walk(pasta_modulos):
                for arq in sorted(arquivos):
                    if arq.endswith(".tflite"):
                        caminho_abs = os.path.join(raiz_dir, arq)
                        rel = os.path.relpath(caminho_abs, pasta_mp).replace("\\", "/")
                        submodulo = rel.split("/")[1] if "/" in rel else "geral"
                        modelos_detalhados.append(
                            {
                                "arquivo": rel,
                                "tamanho_kb": round(os.path.getsize(caminho_abs) / 1024.0, 1),
                                "licenca": "Apache 2.0 (Google MediaPipe embutido)",
                                "finalidade": finalidades_modelos.get(submodulo, "Inferência local MediaPipe"),
                            }
                        )

    tem_tflite_android = (
        importlib.util.find_spec("tflite_runtime") is not None
        or importlib.util.find_spec("ai_edge_litert") is not None
    )

    return {
        "mediapipe_disponivel": tem_mp,
        "versao": versao,
        "modo_offline": True,
        "holistic_solution_ativo": tem_holistic_solution,
        "tasks_vision_classes": tasks_vision_disponiveis,
        "tasks_bundle_local_necessario": True,
        "nota_tasks_vs_solutions": (
            "As classes Tasks Vision (HolisticLandmarker, PoseLandmarker, FaceLandmarker, HandLandmarker, ImageSegmenter) "
            "estão presentes na API Python, porém exigem pacotes externos .task quando acionadas. Para operação 100% "
            "offline sem downloads em tempo de execução, este módulo usa os grafos nativos Holistic/Pose/FaceMesh/Hands/"
            "SelfieSegmentation (model_complexity=1) com os arquivos .tflite já embutidos localmente no pacote."
        ),
        "modelos_tflite_embutidos_count": len(modelos_detalhados),
        "modelos_tflite_embutidos": [m["arquivo"] for m in modelos_detalhados],
        "modelos_tflite_detalhados": modelos_detalhados,
        "tamanho_total_modelos_mb": round(sum(m["tamanho_kb"] for m in modelos_detalhados) / 1024.0, 2),
        "tflite_runtime_instalado": tem_tflite_android,
        "compatibilidade_android": (
            "No ambiente Python CPU (Linux/desktop), MediaPipe Holistic + Pose + FaceMesh + Hands + SelfieSegmentation "
            "executa 100% offline com modelos .tflite já incluídos. No APK Android via Buildozer/python-for-android, "
            "o wheel PyPI de mediapipe não compila diretamente no p4a; utiliza-se AAR nativo MediaPipe Android via pyjnius "
            "ou tflite-runtime/ai-edge-litert com modelos .tflite em models/local_ai/."
        ),
    }


def _converter_para_rgb_uint8(imagem: Any) -> Optional[Any]:
    """
    1. O que é essa função: Conversor seguro de entrada (PIL, NumPy, caminho ou lista RGB) para matriz uint8 (H, W, 3).
    2. Para que serve: Padronizar a entrada para o MediaPipe e OpenCV preservando orientação EXIF.
    3. O que ela faz na imagem: Converte para array NumPy uint8 RGB [0..255] mantendo proporções originais.
    4. Quando é executada: No início de detectar_anatomia_local.
    5. Quais dados recebe: imagem (np.ndarray, PIL.Image, lista 2D RGB ou caminho str).
    6. Quais dados devolve: np.ndarray (H, W, 3) uint8 ou None se NumPy ausente / inválido.
    7. Quais bibliotecas utiliza: numpy, PIL, cv2 (opcionais).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Correção EXIF e formato RGB uint8.
    10. Quais restrições possui: Retorna None se NumPy não estiver instalado.
    11. O que pode acontecer se for modificada: Enviar BGR ao MediaPipe piora fortemente a detecção facial e de pele.
    """
    if not TEM_NUMPY or np is None or imagem is None:
        return None

    if isinstance(imagem, str) and os.path.isfile(imagem):
        try:
            from PIL import Image, ImageOps  # type: ignore

            with Image.open(imagem) as img_pil:
                img_pil = ImageOps.exif_transpose(img_pil).convert("RGB")
                return np.array(img_pil, dtype=np.uint8)
        except Exception:
            if TEM_OPENCV and cv2 is not None:
                bgr = cv2.imread(imagem)
                if bgr is not None:
                    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return None

    if hasattr(imagem, "mode") and hasattr(imagem, "size"):
        try:
            from PIL import ImageOps  # type: ignore

            img_corr = ImageOps.exif_transpose(imagem).convert("RGB")
            return np.array(img_corr, dtype=np.uint8)
        except Exception:
            return np.array(imagem.convert("RGB"), dtype=np.uint8)

    if hasattr(imagem, "shape"):
        arr = np.asarray(imagem)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[:, :, :3]
        return np.clip(arr, 0, 255).astype(np.uint8)

    if isinstance(imagem, list) and len(imagem) > 0 and isinstance(imagem[0], list):
        return np.clip(np.asarray(imagem, dtype=np.float32), 0, 255).astype(np.uint8)

    return None


def _redimensionar_para_analise(rgb: Any, max_dim: int = MAX_DIM_ANALISE_MOBILE) -> Tuple[Any, int, int, int, int]:
    """
    1. O que é essa função: Limitador de resolução para análise anatômica em CPU mobile sem perda de coordenadas normalizadas.
    2. Para que serve: Evitar estouro de memória RAM ou travamentos no Android ao processar fotos grandes (ex.: 12 MP).
    3. O que ela faz na imagem: Cria cópia reduzida proporcionalmente se max(largura, altura) > max_dim; não altera a foto original.
    4. Quando é executada: No início de detectar_anatomia_local antes de acionar MediaPipe.
    5. Quais dados recebe: rgb (np.ndarray HxWx3 uint8) e max_dim (int).
    6. Quais dados devolve: (rgb_analise, largura_orig, altura_orig, largura_ana, altura_ana).
    7. Quais bibliotecas utiliza: numpy e cv2 (quando disponível).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: MAX_DIM_ANALISE_MOBILE (960 px).
    10. Quais restrições possui: Garante array contíguo uint8 para MediaPipe.
    11. O que pode acontecer se for modificada: Sem limite de resolução, fotos 4K podem causar encerramento por falta de memória no Android.
    """
    altura_orig, largura_orig = int(rgb.shape[0]), int(rgb.shape[1])
    maior = max(largura_orig, altura_orig)
    if maior <= max_dim or maior <= 0:
        return np.ascontiguousarray(rgb, dtype=np.uint8), largura_orig, altura_orig, largura_orig, altura_orig

    escala = float(max_dim) / float(maior)
    largura_ana = max(64, int(round(largura_orig * escala)))
    altura_ana = max(64, int(round(altura_orig * escala)))
    if TEM_OPENCV and cv2 is not None:
        reduzida = cv2.resize(rgb, (largura_ana, altura_ana), interpolation=cv2.INTER_AREA)
    else:
        ys = np.linspace(0, altura_orig - 1, altura_ana).astype(np.int32)
        xs = np.linspace(0, largura_orig - 1, largura_ana).astype(np.int32)
        reduzida = rgb[np.ix_(ys, xs)]
    return np.ascontiguousarray(reduzida, dtype=np.uint8), largura_orig, altura_orig, largura_ana, altura_ana


def _detectar_multiplas_pessoas(rgb_ana: Any) -> Tuple[int, List[Dict[str, Any]], List[str]]:
    """
    1. O que é essa função: Detector local de múltiplas pessoas na fotografia usando FaceDetection + Pose em recortes individuais.
    2. Para que serve: Identificar cada pessoa presente na imagem sem depender de API externa, localizando sujeito principal e demais pessoas.
    3. O que ela faz na imagem: Somente leitura da imagem reduzida; calcula caixas corporais individuais por recorte.
    4. Quando é executada: Durante detectar_anatomia_local antes da extração detalhada da pessoa principal.
    5. Quais dados recebe: rgb_ana (np.ndarray HxWx3 uint8).
    6. Quais dados devolve: (total_pessoas, lista_pessoas, modelos_acionados).
    7. Quais bibliotecas utiliza: mediapipe (FaceDetection e Pose), numpy.
    8. Quais outras funções chama: _clamp01.
    9. Quais parâmetros controla: Confiança mínima 0.45 em FaceDetection (model_selection=1).
    10. Quais restrições possui: Pessoas totalmente de costas não aparecem em FaceDetection (nesse caso o fluxo principal Holistic identifica a pessoa).
    11. O que pode acontecer se for modificada: Desativar reduz o suporte a fotos com duas ou mais pessoas.
    """
    if not TEM_MEDIAPIPE or mp is None or rgb_ana is None:
        return 0, [], []
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_detection"):
        return 0, [], []

    altura, largura = int(rgb_ana.shape[0]), int(rgb_ana.shape[1])
    modelos_acionados: List[str] = ["face_detection_full_range_sparse.tflite"]
    caixas_rosto: List[Dict[str, float]] = []

    try:
        with mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=0.45,
        ) as fd:
            res_fd = fd.process(rgb_ana)
            if res_fd.detections:
                for det in res_fd.detections:
                    bb = det.location_data.relative_bounding_box
                    score = float(det.score[0]) if det.score else 0.5
                    caixas_rosto.append(
                        {
                            "x": _clamp01(float(bb.xmin)),
                            "y": _clamp01(float(bb.ymin)),
                            "w": max(0.03, min(1.0, float(bb.width))),
                            "h": max(0.03, min(1.0, float(bb.height))),
                            "confianca": round(score, 3),
                        }
                    )
    except Exception:
        return 0, [], []

    if len(caixas_rosto) <= 1:
        return len(caixas_rosto), [], modelos_acionados

    if not hasattr(mp.solutions, "pose"):
        return len(caixas_rosto), [], modelos_acionados

    caixas_rosto.sort(key=lambda b: b["w"] * b["h"], reverse=True)
    pessoas: List[Dict[str, Any]] = []
    modelos_acionados.extend(["pose_detection.tflite", "pose_landmark_full.tflite"])

    try:
        with mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=LIMIAR_CONFIANCA_POSE,
        ) as pose_roi:
            for idx, rb in enumerate(caixas_rosto[:6]):
                cx_r = rb["x"] + rb["w"] * 0.5
                margem_lat = max(0.18, rb["w"] * 2.4)
                x0 = max(0, int(math.floor((cx_r - margem_lat) * largura)))
                x1 = min(largura, int(math.ceil((cx_r + margem_lat) * largura)))
                y0 = max(0, int(math.floor((rb["y"] - rb["h"] * 0.6) * altura)))
                y1 = altura
                if x1 - x0 < 32 or y1 - y0 < 32:
                    continue
                crop = np.ascontiguousarray(rgb_ana[y0:y1, x0:x1])
                cw, ch = max(1, x1 - x0), max(1, y1 - y0)
                res_p = pose_roi.process(crop)
                pts_vis = 0
                xs_c: List[float] = []
                ys_c: List[float] = []
                if res_p.pose_landmarks:
                    for lm in res_p.pose_landmarks.landmark:
                        if float(getattr(lm, "visibility", 0.0)) >= LIMIAR_CONFIANCA_POSE:
                            px = _clamp01((x0 + float(lm.x) * cw) / float(largura))
                            py = _clamp01((y0 + float(lm.y) * ch) / float(altura))
                            xs_c.append(px)
                            ys_c.append(py)
                            pts_vis += 1
                caixa_corpo = (
                    {
                        "x_min": round(min(xs_c), 4),
                        "y_min": round(min(ys_c), 4),
                        "x_max": round(max(xs_c), 4),
                        "y_max": round(max(ys_c), 4),
                    }
                    if xs_c
                    else {
                        "x_min": round(rb["x"], 4),
                        "y_min": round(rb["y"], 4),
                        "x_max": round(_clamp01(rb["x"] + rb["w"]), 4),
                        "y_max": round(_clamp01(rb["y"] + rb["h"]), 4),
                    }
                )
                pessoas.append(
                    {
                        "indice": idx + 1,
                        "principal": idx == 0,
                        "confianca": rb["confianca"],
                        "marcos_pose_visiveis": pts_vis,
                        "caixa_rosto": rb,
                        "caixa_corpo": caixa_corpo,
                    }
                )
    except Exception:
        return len(caixas_rosto), pessoas, modelos_acionados

    return len(pessoas) if pessoas else len(caixas_rosto), pessoas, modelos_acionados


def _caixa_para_mascara(
    pontos: List[Tuple[float, float]],
    margem_rel_x: float = 0.02,
    margem_rel_y: float = 0.02,
    confianca: float = 1.0,
    origem: str = "mediapipe",
    status: str = "identificada",
    motivo_status: str = "",
) -> Dict[str, Any]:
    """
    1. O que é essa função: Gerador de caixa delimitadora e traço base de máscara a partir de pontos 2D reais.
    2. Para que serve: Converter nuvens de marcos (rosto, olhos, mãos, pés, músculos) no formato de máscara do motor.
    3. O que ela faz na imagem: Não altera pixels; gera centro, raios, status de identificação e traços proporcionais à resolução de referência (540px).
    4. Quando é executada: Durante a criação automática das máscaras regionais.
    5. Quais dados recebe: pontos [(x, y), ...], margens relativas, confianca, origem, status e motivo_status.
    6. Quais dados devolve: Dicionário com centro_x, centro_y, raio_x, raio_y, confianca, origem, status, motivo_status e tracos.
    7. Quais bibliotecas utiliza: Python padrão.
    8. Quais outras funções chama: _clamp01.
    9. Quais parâmetros controla: Raios mínimos (0.022) e escala de pincel para cobertura fiel da região.
    10. Quais restrições possui: Só deve ser chamada quando existem pontos válidos identificados.
    11. O que pode acontecer se for modificada: Raios minúsculos deixam a região subsegmentada; raios gigantes invadem vizinhos.
    """
    if not pontos:
        return {
            "centro_x": 0.5,
            "centro_y": 0.5,
            "raio_x": 0.06,
            "raio_y": 0.06,
            "confianca": 0.0,
            "origem": origem,
            "status": "indisponivel",
            "motivo_status": motivo_status or "Sem pontos válidos identificados.",
            "tracos": [],
        }

    xs = [p[0] for p in pontos]
    ys = [p[1] for p in pontos]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    cx = _clamp01((min_x + max_x) * 0.5)
    cy = _clamp01((min_y + max_y) * 0.5)
    rx = max(0.022, min(0.48, (max_x - min_x) * 0.5 + margem_rel_x))
    ry = max(0.022, min(0.48, (max_y - min_y) * 0.5 + margem_rel_y))

    tracos: List[Dict[str, Any]] = []
    if rx > ry * 1.45:
        r_px = max(7.0, min(64.0, ry * 540.0))
        for t in (-0.52, 0.0, 0.52):
            tracos.append({"x": round(_clamp01(cx + t * rx), 4), "y": round(cy, 4), "r": round(r_px, 1), "tipo": "adicionar"})
    elif ry > rx * 1.45:
        r_px = max(7.0, min(64.0, rx * 540.0))
        for t in (-0.52, 0.0, 0.52):
            tracos.append({"x": round(cx, 4), "y": round(_clamp01(cy + t * ry), 4), "r": round(r_px, 1), "tipo": "adicionar"})
    else:
        r_px = max(8.0, min(64.0, max(rx, ry) * 540.0))
        tracos.append({"x": round(cx, 4), "y": round(cy, 4), "r": round(r_px, 1), "tipo": "adicionar"})

    return {
        "centro_x": round(cx, 4),
        "centro_y": round(cy, 4),
        "raio_x": round(rx, 4),
        "raio_y": round(ry, 4),
        "confianca": round(confianca, 3),
        "origem": origem,
        "status": status,
        "motivo_status": motivo_status,
        "tracos": tracos,
    }


def _estimar_largura_segmento(
    seg_bin: Optional[Any],
    ax: float,
    ay: float,
    bx: float,
    by: float,
    largura: int,
    altura: int,
    raio_fallback_norm: float,
) -> float:
    """
    1. O que é essa função: Medidor da espessura anatômica real de um membro/segmento usando a máscara de segmentação corporal.
    2. Para que serve: Evitar confundir pontos articulares com a largura completa de braços, antebraços, coxas e pernas.
    3. O que ela faz na imagem: Não altera pixels; amostra pixels da máscara binária perpendicularmente ao osso (A -> B).
    4. Quando é executada: Durante a criação automática de regiões intermediárias entre articulações.
    5. Quais dados recebe: seg_bin (np.ndarray bool/uint8 ou None), pontos (ax, ay)-(bx, by), dimensões e fallback.
    6. Quais dados devolve: Raio normalizado estimado em [0.018, 0.22].
    7. Quais bibliotecas utiliza: math e numpy (quando seg_bin disponível).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Amostragem transversal ao eixo do membro para localizar os limites da pele/roupa.
    10. Quais restrições possui: Usa raio_fallback_norm proporcional se a máscara de segmentação estiver indisponível.
    11. O que pode acontecer se for modificada: Raios muito grandes invadem o fundo; muito pequenos cortam parte do membro.
    """
    if seg_bin is None or not TEM_NUMPY or np is None:
        return max(0.02, min(0.18, raio_fallback_norm))

    dx = (bx - ax) * largura
    dy = (by - ay) * altura
    comp = math.hypot(dx, dy)
    if comp < 6.0:
        return max(0.02, min(0.18, raio_fallback_norm))

    nx_vec = -dy / comp
    ny_vec = dx / comp
    max_scan = int(max(12, min(largura * 0.22, comp * 0.75)))
    larguras_medidas: List[float] = []

    for frac in (0.3, 0.5, 0.7):
        px = (ax + (bx - ax) * frac) * largura
        py = (ay + (by - ay) * frac) * altura
        pos_steps = 0
        neg_steps = 0
        for s in range(1, max_scan):
            sx = int(round(px + nx_vec * s))
            sy = int(round(py + ny_vec * s))
            if not (0 <= sx < largura and 0 <= sy < altura) or not seg_bin[sy, sx]:
                break
            pos_steps = s
        for s in range(1, max_scan):
            sx = int(round(px - nx_vec * s))
            sy = int(round(py - ny_vec * s))
            if not (0 <= sx < largura and 0 <= sy < altura) or not seg_bin[sy, sx]:
                break
            neg_steps = s
        meia_larg = (pos_steps + neg_steps) * 0.5
        if meia_larg >= 3.0:
            larguras_medidas.append(meia_larg / max(1.0, float(largura)))

    if not larguras_medidas:
        return max(0.02, min(0.18, raio_fallback_norm))

    mediana = sorted(larguras_medidas)[len(larguras_medidas) // 2]
    # Combinação conservadora entre medição da silhueta e proporção anatômica para evitar invadir o tronco
    combinado = 0.6 * mediana + 0.4 * raio_fallback_norm
    return max(0.02, min(0.16, combinado))


def _criar_mascara_segmento(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    largura: int,
    altura: int,
    seg_bin: Optional[Any],
    raio_fallback_norm: float,
    confianca: float,
    num_passos: int = 5,
    origem: str = "mediapipe_segmento",
    status: str = "identificada",
    motivo_status: str = "",
) -> Dict[str, Any]:
    """
    1. O que é essa função: Construtor de máscara anatômica contínua ao longo de um segmento entre duas articulações (ex.: ombro->cotovelo).
    2. Para que serve: Delimitar automaticamente braços, antebraços, coxas, pernas, músculos e pés respeitando a inclinação real da pose.
    3. O que ela faz na imagem: Não edita pixels; cria uma série de traços circulares alinhados ao eixo anatômico.
    4. Quando é executada: Após validar os dois extremos articulares do segmento.
    5. Quais dados recebe: coordenadas A e B, dimensões, máscara de segmentação, raio fallback, confiança, passos, status e motivo.
    6. Quais dados devolve: Dicionário completo da região com centro, raios, confiança, origem, status e lista de traços.
    7. Quais bibliotecas utiliza: math e _estimar_largura_segmento.
    8. Quais outras funções chama: _estimar_largura_segmento, _clamp01.
    9. Quais parâmetros controla: Densidade de traços ao longo do membro e raio em pixels normalizados para 540px.
    10. Quais restrições possui: Limita raio do pincel entre 7px e 64px no padrão do editor.
    11. O que pode acontecer se for modificada: Reduzir num_passos deixa lacunas entre o ombro e o cotovelo.
    """
    raio_norm = _estimar_largura_segmento(seg_bin, ax, ay, bx, by, largura, altura, raio_fallback_norm)
    r_px = max(7.0, min(64.0, raio_norm * 540.0))

    tracos: List[Dict[str, Any]] = []
    passos = max(3, num_passos)
    for idx in range(passos):
        t = idx / float(passos - 1)
        tx = _clamp01(ax + (bx - ax) * t)
        ty = _clamp01(ay + (by - ay) * t)
        tracos.append({"x": round(tx, 4), "y": round(ty, 4), "r": round(r_px, 1), "tipo": "adicionar"})

    cx = _clamp01((ax + bx) * 0.5)
    cy = _clamp01((ay + by) * 0.5)
    rx = max(raio_norm, abs(bx - ax) * 0.5 + raio_norm * 0.7)
    ry = max(raio_norm, abs(by - ay) * 0.5 + raio_norm * 0.7)
    return {
        "centro_x": round(cx, 4),
        "centro_y": round(cy, 4),
        "raio_x": round(min(0.48, rx), 4),
        "raio_y": round(min(0.48, ry), 4),
        "confianca": round(confianca, 3),
        "origem": origem,
        "status": status,
        "motivo_status": motivo_status,
        "tracos": tracos,
    }


def _extrair_contorno_e_silhueta(
    seg_mask: Any,
    largura: int,
    altura: int,
) -> Tuple[List[List[float]], Optional[Dict[str, Any]], Optional[Any]]:
    """
    1. O que é essa função: Extrator do contorno externo da pessoa e gerador automático da máscara corporal (separação pessoa vs fundo).
    2. Para que serve: Separar automaticamente o corpo inteiro do fundo e fornecer o polígono de contorno para visualização.
    3. O que ela faz na imagem: Não modifica a foto; binariza a máscara de segmentação e extrai contorno e grade de traços.
    4. Quando é executada: Sempre que MediaPipe Holistic ou SelfieSegmentation retorna segmentation_mask.
    5. Quais dados recebe: seg_mask (array float HxW), largura e altura.
    6. Quais dados devolve: Tupla (contorno_normalizado, mascara_corporal_dict, seg_binaria_bool).
    7. Quais bibliotecas utiliza: numpy e cv2 (quando disponível).
    8. Quais outras funções chama: _clamp01.
    9. Quais parâmetros controla: Limiar de segmentação 0.45 e subamostragem do contorno para até 96 pontos.
    10. Quais restrições possui: Ignora máscaras pequenas (< 25 pixels) para evitar ruído de fundo.
    11. O que pode acontecer se for modificada: Limiar muito alto corta bordas do cabelo/mãos; muito baixo inclui sombras do fundo.
    """
    if seg_mask is None or not TEM_NUMPY or np is None:
        return [], None, None

    seg_bin = seg_mask > 0.45
    ys_m, xs_m = np.where(seg_bin)
    if len(xs_m) < 25:
        return [], None, None

    contorno_norm: List[List[float]] = []
    if TEM_OPENCV and cv2 is not None:
        bin_u8 = (seg_bin.astype(np.uint8)) * 255
        kernel = np.ones((3, 3), np.uint8)
        bin_u8 = cv2.morphologyEx(bin_u8, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(bin_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            maior = max(contours, key=cv2.contourArea)
            peri = cv2.arcLength(maior, True)
            aprox = cv2.approxPolyDP(maior, max(1.5, 0.004 * peri), True)
            pts_raw = aprox.reshape(-1, 2)
            passo = max(1, len(pts_raw) // 96)
            for px, py in pts_raw[::passo]:
                contorno_norm.append([round(_clamp01(px / float(largura)), 4), round(_clamp01(py / float(altura)), 4)])

    min_x, max_x = float(xs_m.min()) / largura, float(xs_m.max()) / largura
    min_y, max_y = float(ys_m.min()) / altura, float(ys_m.max()) / altura
    cx = _clamp01((min_x + max_x) * 0.5)
    cy = _clamp01((min_y + max_y) * 0.5)
    rx = max(0.04, min(0.49, (max_x - min_x) * 0.5 + 0.01))
    ry = max(0.04, min(0.49, (max_y - min_y) * 0.5 + 0.01))

    # Amostra uma grade esparsa somente dentro dos pixels realmente pertencentes à pessoa (separa do fundo)
    tracos_corpo: List[Dict[str, Any]] = []
    linhas_grade = 11
    colunas_grade = 7
    raio_celula_px = max(14.0, min(58.0, ((max_x - min_x) / float(colunas_grade)) * 540.0 * 0.95))
    for iy in range(linhas_grade):
        fy = min_y + (max_y - min_y) * (iy + 0.5) / float(linhas_grade)
        py = min(altura - 1, max(0, int(fy * altura)))
        for ix in range(colunas_grade):
            fx = min_x + (max_x - min_x) * (ix + 0.5) / float(colunas_grade)
            px = min(largura - 1, max(0, int(fx * largura)))
            if seg_bin[py, px]:
                tracos_corpo.append({"x": round(fx, 4), "y": round(fy, 4), "r": round(raio_celula_px, 1), "tipo": "adicionar"})

    if not tracos_corpo:
        tracos_corpo.append({"x": round(cx, 4), "y": round(cy, 4), "r": 42.0, "tipo": "adicionar"})

    cobertura = float(len(xs_m)) / float(max(1, largura * altura))
    mascara_corporal = {
        "centro_x": round(cx, 4),
        "centro_y": round(cy, 4),
        "raio_x": round(rx, 4),
        "raio_y": round(ry, 4),
        "confianca": round(min(0.99, 0.72 + min(0.27, cobertura)), 3),
        "origem": "mediapipe_segmenter",
        "status": "identificada",
        "motivo_status": "Silhueta corporal segmentada automaticamente do fundo.",
        "tracos": tracos_corpo,
    }
    return contorno_norm, mascara_corporal, seg_bin


def _angulo_tres_pontos_graus(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    """
    1. O que é essa função: Calculador do ângulo geométrico interno no vértice B entre segmentos B->A e B->C.
    2. Para que serve: Auxiliar a classificação postural (ex.: flexão dos joelhos na posição sentada/agachada).
    3. O que ela faz na imagem: Não toca nos pixels; opera apenas sobre coordenadas 2D normalizadas.
    4. Quando é executada: Durante a inferência postural após validar quadris, joelhos e tornozelos.
    5. Quais dados recebe: Tuplas (x, y) para pontos a, b, c.
    6. Quais dados devolve: Ângulo em graus no intervalo [0.0, 180.0].
    7. Quais bibliotecas utiliza: math.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Produto escalar e norma euclidiana protegida contra divisão por zero.
    10. Quais restrições possui: Retorna 180.0 se um dos vetores tiver comprimento nulo.
    11. O que pode acontecer se for modificada: Alterar o cálculo distorce a detecção de postura sentada vs em pé.
    """
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


def _gerar_regioes_musculares_externas(
    postura: str,
    subpostura_detalhada: str,
    largura: int,
    altura: int,
    seg_bin: Optional[Any],
    omb_e: Optional[Tuple[float, float, float]],
    omb_d: Optional[Tuple[float, float, float]],
    cot_e: Optional[Tuple[float, float, float]],
    cot_d: Optional[Tuple[float, float, float]],
    pun_e: Optional[Tuple[float, float, float]],
    pun_d: Optional[Tuple[float, float, float]],
    quad_e: Optional[Tuple[float, float, float]],
    quad_d: Optional[Tuple[float, float, float]],
    joe_e: Optional[Tuple[float, float, float]],
    joe_d: Optional[Tuple[float, float, float]],
    tor_e: Optional[Tuple[float, float, float]],
    tor_d: Optional[Tuple[float, float, float]],
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """
    1. O que é essa função: Gerador automático das 21 regiões musculares externas visíveis com base em Pose, segmentação e postura.
    2. Para que serve: Criar automaticamente máscaras musculares (peitoral, abdômen, costas, ombros, bíceps, tríceps, antebraços, quadris, glútea externa, coxas, joelhos, panturrilhas e pernas) sem desenho manual.
    3. O que ela faz na imagem: Não edita pixels; delimita caixas/traços a partir das articulações reais e espessura da silhueta, distinguindo regiões identificadas, estimadas e indisponíveis.
    4. Quando é executada: Dentro de detectar_anatomia_local após a classificação postural e extração do esqueleto.
    5. Quais dados recebe: postura, subpostura_detalhada, largura, altura, seg_bin e pontos articulares (ombros, cotovelos, punhos, quadris, joelhos, tornozelos).
    6. Quais dados devolve: Tupla (mascaras_musculares, regioes_musculares_ausentes).
    7. Quais bibliotecas utiliza: _caixa_para_mascara, _criar_mascara_segmento, _clamp01.
    8. Quais outras funções chama: _caixa_para_mascara, _criar_mascara_segmento.
    9. Quais parâmetros controla: Regras de visibilidade anterior/posterior/lateral para nunca inventar costas de frente nem peitoral de costas.
    10. Quais restrições possui: Jamais cria regiões íntimas explícitas; apenas anatomia muscular externa de edição.
    11. O que pode acontecer se for modificada: Misturar vistas anteriores e posteriores gera máscaras musculares enganosas.
    """
    musc: Dict[str, Dict[str, Any]] = {}
    ausentes: List[Dict[str, Any]] = []

    eh_costas = postura == "costas"
    eh_frente_estrita = postura in ("frente", "sentada", "agachada")
    eh_lateral_ou_obliqua = postura in ("perfil", "tres_quartos", "bracos_levantados", "deitada")
    ve_anterior = not eh_costas
    ve_posterior = eh_costas or postura in ("perfil", "tres_quartos")

    def add_aus(rid: str, nome: str, motivo: str) -> None:
        ausentes.append({"id_regiao": rid, "nome": nome, "confianca": 0.0, "motivo": motivo})

    # Tronco (peitoral, abdômen sup/inf, lateral, dorsal sup/inf, lombar)
    tem_tronco = bool(omb_e and omb_d and quad_e and quad_d)
    tem_tronco_parcial = bool((omb_e or omb_d) and (quad_e or quad_d))
    if tem_tronco and omb_e and omb_d and quad_e and quad_d:
        conf_tr = round(min(omb_e[2], omb_d[2], quad_e[2], quad_d[2]) * 0.94, 3)
        om_x = (omb_e[0] + omb_d[0]) * 0.5
        om_y = (omb_e[1] + omb_d[1]) * 0.5
        qm_x = (quad_e[0] + quad_d[0]) * 0.5
        qm_y = (quad_e[1] + quad_d[1]) * 0.5
        larg_sup = max(0.05, abs(omb_e[0] - omb_d[0]) * 0.36)
        larg_inf = max(0.045, abs(quad_e[0] - quad_d[0]) * 0.42)

        def faixa(frac0: float, frac1: float, half_w: float) -> List[Tuple[float, float]]:
            cx0 = om_x + (qm_x - om_x) * frac0
            cy0 = om_y + (qm_y - om_y) * frac0
            cx1 = om_x + (qm_x - om_x) * frac1
            cy1 = om_y + (qm_y - om_y) * frac1
            return [
                (_clamp01(cx0 - half_w), _clamp01(cy0)),
                (_clamp01(cx0 + half_w), _clamp01(cy0)),
                (_clamp01(cx1 - half_w), _clamp01(cy1)),
                (_clamp01(cx1 + half_w), _clamp01(cy1)),
            ]

        if ve_anterior:
            st_ant = "estimada" if postura == "perfil" else "identificada"
            musc["peitoral_externa"] = _caixa_para_mascara(faixa(0.06, 0.36, larg_sup), 0.015, 0.012, conf_tr, "mediapipe_pose_muscular", st_ant, "Delimitada pela linha dos ombros ao tórax superior.")
            musc["abdominal_superior"] = _caixa_para_mascara(faixa(0.38, 0.66, (larg_sup + larg_inf) * 0.46), 0.012, 0.01, round(conf_tr * 0.96, 3), "mediapipe_pose_muscular", st_ant, "Delimitada entre região torácica média e linha umbilical.")
            musc["abdominal_inferior"] = _caixa_para_mascara(faixa(0.68, 0.96, larg_inf), 0.012, 0.01, round(conf_tr * 0.95, 3), "mediapipe_pose_muscular", st_ant, "Delimitada entre abdômen médio e linha pélvica.")
        else:
            add_aus("peitoral_externa", "Região peitoral externa", "Pessoa de costas; região anterior do tórax não está visível.")
            add_aus("abdominal_superior", "Região abdominal superior", "Pessoa de costas; abdômen anterior não está visível.")
            add_aus("abdominal_inferior", "Região abdominal inferior", "Pessoa de costas; abdômen inferior não está visível.")

        if ve_posterior:
            st_post = "identificada" if eh_costas else "parcialmente_visivel"
            musc["dorsal_superior"] = _caixa_para_mascara(faixa(0.05, 0.42, larg_sup), 0.016, 0.012, conf_tr, "mediapipe_pose_muscular", st_post, "Costas superiores entre ombros e escápulas.")
            musc["dorsal_inferior"] = _caixa_para_mascara(faixa(0.42, 0.72, (larg_sup + larg_inf) * 0.46), 0.014, 0.01, round(conf_tr * 0.95, 3), "mediapipe_pose_muscular", st_post, "Região dorsal média das costas.")
            musc["lombar"] = _caixa_para_mascara(faixa(0.72, 0.96, larg_inf), 0.014, 0.01, round(conf_tr * 0.94, 3), "mediapipe_pose_muscular", st_post, "Região lombar acima dos quadris.")
        else:
            add_aus("dorsal_superior", "Região dorsal superior", "Vista frontal/sentada; região posterior das costas oculta.")
            add_aus("dorsal_inferior", "Região dorsal inferior", "Vista frontal/sentada; região dorsal inferior oculta.")
            add_aus("lombar", "Região lombar", "Vista frontal/sentada; região lombar oculta.")

        # Lateral do tronco (flancos visíveis em todas as vistas de tronco)
        lat_pts: List[Tuple[float, float]] = []
        if omb_e and quad_e:
            lat_pts.extend([(omb_e[0], omb_e[1]), (quad_e[0], quad_e[1])])
        if omb_d and quad_d:
            lat_pts.extend([(omb_d[0], omb_d[1]), (quad_d[0], quad_d[1])])
        musc["lateral_tronco"] = _caixa_para_mascara(lat_pts, 0.018, 0.012, round(conf_tr * 0.92, 3), "mediapipe_pose_muscular", "estimada", "Flancos laterais entre axilas e cristas ilíacas.")
    elif tem_tronco_parcial:
        add_aus("peitoral_externa", "Região peitoral externa", "Apenas um lado do tronco visível com confiança mínima.")
        add_aus("abdominal_superior", "Região abdominal superior", "Tronco parcialmente ocluído ou enquadrado.")
        add_aus("abdominal_inferior", "Região abdominal inferior", "Tronco parcialmente ocluído ou enquadrado.")
        add_aus("dorsal_superior", "Região dorsal superior", "Tronco parcialmente visível.")
        add_aus("dorsal_inferior", "Região dorsal inferior", "Tronco parcialmente visível.")
        add_aus("lombar", "Região lombar", "Tronco parcialmente visível.")
        o_ref = omb_e or omb_d
        q_ref = quad_e or quad_d
        if o_ref and q_ref:
            musc["lateral_tronco"] = _criar_mascara_segmento(o_ref[0], o_ref[1], q_ref[0], q_ref[1], largura, altura, seg_bin, 0.055, round(min(o_ref[2], q_ref[2]) * 0.85, 3), 4, "mediapipe_pose_muscular", "parcialmente_visivel", "Lado visível do tronco.")
    else:
        for rid_t, nome_t in [
            ("peitoral_externa", "Região peitoral externa"),
            ("abdominal_superior", "Região abdominal superior"),
            ("abdominal_inferior", "Região abdominal inferior"),
            ("lateral_tronco", "Região lateral do tronco"),
            ("dorsal_superior", "Região dorsal superior"),
            ("dorsal_inferior", "Região dorsal inferior"),
            ("lombar", "Região lombar"),
        ]:
            add_aus(rid_t, nome_t, "Tronco ausente ou fora do enquadramento.")

    # Ombros musculares (deltoides)
    pts_omb = [p for p in (omb_e, omb_d) if p is not None]
    if pts_omb:
        st_omb = "identificada" if len(pts_omb) == 2 else "parcialmente_visivel"
        musc["regiao_ombros"] = _caixa_para_mascara([(p[0], p[1]) for p in pts_omb], 0.042, 0.036, min(p[2] for p in pts_omb), "mediapipe_pose_muscular", st_omb, "Região deltoide sobre os ombros detectados.")
    else:
        add_aus("regiao_ombros", "Região dos ombros", "Ombros não detectados no enquadramento.")

    # Braços musculares: bíceps (anterior/lateral), tríceps (posterior/lateral) e antebraços
    seg_b_e = (omb_e, cot_e) if (omb_e and cot_e) else None
    seg_b_d = (omb_d, cot_d) if (omb_d and cot_d) else None
    bracos_vis = [s for s in (seg_b_e, seg_b_d) if s is not None]

    def _combinar_segmentos(segs: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]], rid: str, raio_fb: float, st: str, mot: str) -> None:
        tracos_all: List[Dict[str, Any]] = []
        pts_all: List[Tuple[float, float]] = []
        confs: List[float] = []
        for p_a, p_b in segs:
            m_seg = _criar_mascara_segmento(p_a[0], p_a[1], p_b[0], p_b[1], largura, altura, seg_bin, raio_fb, min(p_a[2], p_b[2]), 4, "mediapipe_pose_muscular", st, mot)
            tracos_all.extend(m_seg["tracos"])
            pts_all.extend([(p_a[0], p_a[1]), (p_b[0], p_b[1])])
            confs.append(min(p_a[2], p_b[2]))
        caixa = _caixa_para_mascara(pts_all, 0.025, 0.025, min(confs), "mediapipe_pose_muscular", st, mot)
        caixa["tracos"] = tracos_all
        musc[rid] = caixa

    if bracos_vis:
        st_br = "identificada" if len(bracos_vis) == 2 else "parcialmente_visivel"
        if ve_anterior:
            _combinar_segmentos(bracos_vis, "regiao_biceps", 0.036, st_br, "Face anterior dos braços entre ombros e cotovelos.")
        else:
            add_aus("regiao_biceps", "Região dos bíceps", "Pessoa de costas; face anterior dos bíceps não visível.")

        if ve_posterior or postura == "bracos_levantados":
            _combinar_segmentos(bracos_vis, "regiao_triceps", 0.036, st_br if eh_costas else "estimada", "Face posterior dos braços entre ombros e cotovelos.")
        else:
            add_aus("regiao_triceps", "Região dos tríceps", "Vista estritamente frontal; face posterior dos tríceps oculta.")
    else:
        add_aus("regiao_biceps", "Região dos bíceps", "Braços não detectados no enquadramento.")
        add_aus("regiao_triceps", "Região dos tríceps", "Braços não detectados no enquadramento.")

    seg_ab_e = (cot_e, pun_e) if (cot_e and pun_e) else None
    seg_ab_d = (cot_d, pun_d) if (cot_d and pun_d) else None
    antebracos_vis = [s for s in (seg_ab_e, seg_ab_d) if s is not None]
    if antebracos_vis:
        _combinar_segmentos(antebracos_vis, "regiao_antebracos", 0.030, "identificada" if len(antebracos_vis) == 2 else "parcialmente_visivel", "Antebraços entre cotovelos e punhos.")
    else:
        add_aus("regiao_antebracos", "Região dos antebraços", "Cotovelos ou punhos ocultos/fora do quadro.")

    # Quadris e Região glútea externa (nunca inventada de frente; separada em esquerda/direita)
    pts_q = [p for p in (quad_e, quad_d) if p is not None]
    if pts_q:
        musc["regiao_quadris"] = _caixa_para_mascara([(p[0], p[1]) for p in pts_q], 0.045, 0.04, min(p[2] for p in pts_q), "mediapipe_pose_muscular", "identificada" if len(pts_q) == 2 else "parcialmente_visivel", "Faixa lateral dos quadris.")
    else:
        add_aus("regiao_quadris", "Região dos quadris", "Quadris fora do enquadramento.")

    if ve_posterior:
        lado_e_vis = eh_costas or postura == "tres_quartos" or subpostura_detalhada == "perfil_esquerdo"
        lado_d_vis = eh_costas or postura == "tres_quartos" or subpostura_detalhada == "perfil_direito"
        if quad_e and joe_e and lado_e_vis:
            ge_pt = (quad_e[0], _clamp01(quad_e[1] + (joe_e[1] - quad_e[1]) * 0.18))
            musc["glutea_externa_esquerda"] = _caixa_para_mascara([(quad_e[0], quad_e[1]), ge_pt], 0.038, 0.036, round(min(quad_e[2], joe_e[2]) * 0.92, 3), "mediapipe_pose_muscular", "identificada" if eh_costas else "parcialmente_visivel", "Contorno glúteo externo esquerdo.")
        else:
            add_aus("glutea_externa_esquerda", "Região glútea externa esquerda", "Lado esquerdo posterior oculto ou fora do quadro.")

        if quad_d and joe_d and lado_d_vis:
            gd_pt = (quad_d[0], _clamp01(quad_d[1] + (joe_d[1] - quad_d[1]) * 0.18))
            musc["glutea_externa_direita"] = _caixa_para_mascara([(quad_d[0], quad_d[1]), gd_pt], 0.038, 0.036, round(min(quad_d[2], joe_d[2]) * 0.92, 3), "mediapipe_pose_muscular", "identificada" if eh_costas else "parcialmente_visivel", "Contorno glúteo externo direito.")
        else:
            add_aus("glutea_externa_direita", "Região glútea externa direita", "Lado direito posterior oculto ou fora do quadro.")
    else:
        add_aus("glutea_externa_esquerda", "Região glútea externa esquerda", "Vista frontal/sentada; região posterior glútea não está visível.")
        add_aus("glutea_externa_direita", "Região glútea externa direita", "Vista frontal/sentada; região posterior glútea não está visível.")

    # Coxas e Joelhos musculares
    seg_c_e = (quad_e, joe_e) if (quad_e and joe_e) else None
    seg_c_d = (quad_d, joe_d) if (quad_d and joe_d) else None
    coxas_vis = [s for s in (seg_c_e, seg_c_d) if s is not None]
    if coxas_vis:
        st_cx = "identificada" if len(coxas_vis) == 2 else "parcialmente_visivel"
        _combinar_segmentos(coxas_vis, "coxas_laterais", 0.052, st_cx, "Face lateral externa das coxas.")
        if ve_anterior:
            _combinar_segmentos(coxas_vis, "coxas_anteriores", 0.050, st_cx, "Face anterior das coxas entre quadril e joelho.")
        else:
            add_aus("coxas_anteriores", "Região das coxas anteriores", "Pessoa de costas; face anterior das coxas oculta.")
        if ve_posterior:
            _combinar_segmentos(coxas_vis, "coxas_posteriores", 0.050, st_cx if eh_costas else "estimada", "Face posterior das coxas.")
        else:
            add_aus("coxas_posteriores", "Região das coxas posteriores", "Vista frontal/sentada; face posterior das coxas oculta.")
    else:
        add_aus("coxas_anteriores", "Região das coxas anteriores", "Quadris ou joelhos ausentes no enquadramento.")
        add_aus("coxas_posteriores", "Região das coxas posteriores", "Quadris ou joelhos ausentes no enquadramento.")
        add_aus("coxas_laterais", "Região das coxas laterais", "Quadris ou joelhos ausentes no enquadramento.")

    pts_j = [p for p in (joe_e, joe_d) if p is not None]
    if pts_j:
        musc["regiao_joelhos"] = _caixa_para_mascara([(p[0], p[1]) for p in pts_j], 0.036, 0.034, min(p[2] for p in pts_j), "mediapipe_pose_muscular", "identificada" if len(pts_j) == 2 else "parcialmente_visivel", "Região articular e muscular dos joelhos.")
    else:
        add_aus("regiao_joelhos", "Região dos joelhos", "Joelhos fora do quadro ou ocultos.")

    # Pernas e Panturrilhas musculares
    seg_p_e = (joe_e, tor_e) if (joe_e and tor_e) else None
    seg_p_d = (joe_d, tor_d) if (joe_d and tor_d) else None
    pernas_vis = [s for s in (seg_p_e, seg_p_d) if s is not None]
    if pernas_vis:
        st_pr = "identificada" if len(pernas_vis) == 2 else "parcialmente_visivel"
        if ve_anterior:
            _combinar_segmentos(pernas_vis, "pernas_anteriores", 0.038, st_pr, "Face anterior das pernas entre joelho e tornozelo.")
        else:
            add_aus("pernas_anteriores", "Região das pernas anteriores", "Pessoa de costas; tíbia/região anterior oculta.")
        if ve_posterior or eh_lateral_ou_obliqua:
            _combinar_segmentos(pernas_vis, "regiao_panturrilhas", 0.042, st_pr if eh_costas else "estimada", "Região muscular das panturrilhas.")
            _combinar_segmentos(pernas_vis, "pernas_posteriores", 0.038, st_pr if eh_costas else "estimada", "Face posterior das pernas.")
        else:
            add_aus("regiao_panturrilhas", "Região das panturrilhas", "Vista estritamente frontal; volume posterior das panturrilhas oculto.")
            add_aus("pernas_posteriores", "Região das pernas posteriores", "Vista estritamente frontal; face posterior das pernas oculta.")
    else:
        add_aus("pernas_anteriores", "Região das pernas anteriores", "Joelhos ou tornozelos fora do quadro ou ocultos.")
        add_aus("regiao_panturrilhas", "Região das panturrilhas", "Joelhos ou tornozelos fora do quadro ou ocultos.")
        add_aus("pernas_posteriores", "Região das pernas posteriores", "Joelhos ou tornozelos fora do quadro ou ocultos.")

    if eh_frente_estrita and not ve_posterior:
        pass

    return musc, ausentes


def extrair_ancoras_478_norm(
    face_lms_norm: List[Tuple[float, float]],
    articulacoes_sugeridas: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Extrator de âncoras anatômicas normalizadas a partir da malha facial de 468/478 marcos do MediaPipe FaceMesh.
    2. Para que serve: Mapear pontos-chave reais de testa, glabela, olhos, olheiras, pés de galinha, nariz, zigomático, sulco nasolabial, lábios, mandíbula, queixo e pescoço para o motor facial.
    3. O que ela faz na imagem: Não altera pixels; apenas calcula coordenadas médias [0..1] de grupos reais de índices da malha FaceMesh e estima extensão submentual conservadora quando pescoço não veio no Pose.
    4. Quando é executada: Dentro de detectar_anatomia_local e quando segmentar_subregioes_faciais recebe pontos faciais completos.
    5. Quais dados recebe: face_lms_norm (lista de tuplas (x, y) normalizadas) e articulacoes_sugeridas opcional.
    6. Quais dados devolve: Dicionário com ancoras_fixas_identidade, ancoras_zonas_faciais, segmentos_nasolabiais e eixo_facial_norm.
    7. Quais bibliotecas utiliza: math e typing (Python padrão, 100% offline).
    8. Quais outras funções chama: _clamp01.
    9. Quais parâmetros controla: Mapeamento dos índices anatômicos da malha FaceMesh 468/478 e proporção submentual.
    10. Quais restrições possui: Exige pelo menos 468 marcos válidos; nunca inventa pontos se a malha estiver vazia.
    11. O que pode acontecer se for modificada: Índices incorretos deslocam a proteção de olhos/nariz/boca ou distorcem o sulco nasolabial.
    """
    n_pts = len(face_lms_norm)
    if n_pts < 468:
        return {}

    def _pt(idx: int) -> Tuple[float, float]:
        p = face_lms_norm[idx]
        return _clamp01(float(p[0])), _clamp01(float(p[1]))

    def _media(indices: List[int]) -> Tuple[float, float]:
        validos = [_pt(i) for i in indices if 0 <= i < n_pts]
        if not validos:
            return (0.5, 0.5)
        sx = sum(p[0] for p in validos) / len(validos)
        sy = sum(p[1] for p in validos) / len(validos)
        return (_clamp01(sx), _clamp01(sy))

    olho_dir_centro = _pt(468) if n_pts >= 478 else _media([33, 133, 159, 145])
    olho_esq_centro = _pt(473) if n_pts >= 478 else _media([362, 263, 386, 374])
    nariz_ponte = _media([168, 6, 197, 195])
    nariz_ponta = _media([1, 4, 5])
    boca_centro = _media([13, 14, 0, 17])
    boca_canto_dir = _pt(61)
    boca_canto_esq = _pt(291)

    testa_topo = _pt(10)
    testa_centro = _media([151, 10, 9, 108, 337])
    glabela = _media([9, 8, 107, 336])
    testa_dir = _media([103, 67, 105])
    testa_esq = _media([332, 297, 334])

    olheira_dir = _media([119, 118, 101, 229])
    olheira_esq = _media([348, 347, 330, 449])
    pe_galinha_dir = _media([33, 226, 124, 156])
    pe_galinha_esq = _media([263, 446, 353, 383])

    zigomatico_dir = _media([116, 123, 50, 187])
    zigomatico_esq = _media([345, 352, 280, 411])

    nasolabial_dir_topo = _media([98, 203])
    nasolabial_dir_meio = _media([206, 216])
    nasolabial_dir_base = _media([212, 57, 61])
    nasolabial_esq_topo = _media([327, 423])
    nasolabial_esq_meio = _media([426, 436])
    nasolabial_esq_base = _media([432, 287, 291])

    mandibula_dir = _media([172, 136, 150, 58])
    mandibula_esq = _media([397, 365, 379, 288])
    queixo = _media([152, 148, 377])

    dist_vertical = max(0.04, math.hypot(queixo[0] - testa_topo[0], queixo[1] - testa_topo[1]))
    largura_zig = max(0.04, math.hypot(zigomatico_esq[0] - zigomatico_dir[0], zigomatico_esq[1] - zigomatico_dir[1]))

    pesc_art = articulacoes_sugeridas.get("pescoco") if isinstance(articulacoes_sugeridas, dict) else None
    if isinstance(pesc_art, dict) and "x" in pesc_art and "y" in pesc_art:
        pescoco_anc = (_clamp01(float(pesc_art["x"])), _clamp01(float(pesc_art["y"])))
    else:
        ux = (queixo[0] - testa_topo[0]) / dist_vertical
        uy = (queixo[1] - testa_topo[1]) / dist_vertical
        pescoco_anc = (_clamp01(queixo[0] + ux * dist_vertical * 0.28), _clamp01(queixo[1] + uy * dist_vertical * 0.28))

    return {
        "total_marcos_utilizados": n_pts,
        "tem_iris_478": n_pts >= 478,
        "largura_zigomatica_norm": round(largura_zig, 4),
        "altura_facial_norm": round(dist_vertical, 4),
        "ancoras_fixas_identidade": {
            "olho_direito": [round(olho_dir_centro[0], 4), round(olho_dir_centro[1], 4)],
            "olho_esquerdo": [round(olho_esq_centro[0], 4), round(olho_esq_centro[1], 4)],
            "nariz_ponte": [round(nariz_ponte[0], 4), round(nariz_ponte[1], 4)],
            "nariz_ponta": [round(nariz_ponta[0], 4), round(nariz_ponta[1], 4)],
            "boca_centro": [round(boca_centro[0], 4), round(boca_centro[1], 4)],
            "boca_canto_direito": [round(boca_canto_dir[0], 4), round(boca_canto_dir[1], 4)],
            "boca_canto_esquerdo": [round(boca_canto_esq[0], 4), round(boca_canto_esq[1], 4)],
            "testa_topo": [round(testa_topo[0], 4), round(testa_topo[1], 4)],
        },
        "ancoras_zonas_faciais": {
            "testa_centro": [round(testa_centro[0], 4), round(testa_centro[1], 4)],
            "testa_direita": [round(testa_dir[0], 4), round(testa_dir[1], 4)],
            "testa_esquerda": [round(testa_esq[0], 4), round(testa_esq[1], 4)],
            "glabela": [round(glabela[0], 4), round(glabela[1], 4)],
            "olheira_direita": [round(olheira_dir[0], 4), round(olheira_dir[1], 4)],
            "olheira_esquerda": [round(olheira_esq[0], 4), round(olheira_esq[1], 4)],
            "pe_galinha_direito": [round(pe_galinha_dir[0], 4), round(pe_galinha_dir[1], 4)],
            "pe_galinha_esquerdo": [round(pe_galinha_esq[0], 4), round(pe_galinha_esq[1], 4)],
            "zigomatico_direito": [round(zigomatico_dir[0], 4), round(zigomatico_dir[1], 4)],
            "zigomatico_esquerdo": [round(zigomatico_esq[0], 4), round(zigomatico_esq[1], 4)],
            "mandibula_direita": [round(mandibula_dir[0], 4), round(mandibula_dir[1], 4)],
            "mandibula_esquerda": [round(mandibula_esq[0], 4), round(mandibula_esq[1], 4)],
            "queixo": [round(queixo[0], 4), round(queixo[1], 4)],
            "pescoco": [round(pescoco_anc[0], 4), round(pescoco_anc[1], 4)],
        },
        "segmentos_nasolabiais": {
            "direito": [
                [round(nasolabial_dir_topo[0], 4), round(nasolabial_dir_topo[1], 4)],
                [round(nasolabial_dir_meio[0], 4), round(nasolabial_dir_meio[1], 4)],
                [round(nasolabial_dir_base[0], 4), round(nasolabial_dir_base[1], 4)],
            ],
            "esquerdo": [
                [round(nasolabial_esq_topo[0], 4), round(nasolabial_esq_topo[1], 4)],
                [round(nasolabial_esq_meio[0], 4), round(nasolabial_esq_meio[1], 4)],
                [round(nasolabial_esq_base[0], 4), round(nasolabial_esq_base[1], 4)],
            ],
        },
    }


def detectar_anatomia_local(
    imagem: Any,
    incluir_segmentacao_corporal: bool = True,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Sistema completo de identificação anatômica automática offline via MediaPipe Holistic (principal) e detectores complementares.
    2. Para que serve: Detectar automaticamente todas as pessoas, corpo inteiro, cabeça/pescoço, ombros, braços, antebraços, cotovelos, punhos, mãos/dedos, tórax/tronco, quadris, coxas, joelhos, pernas, tornozelos/pés, 21 regiões musculares externas, rosto, 478 pontos faciais, contorno e máscara corporal em 4 camadas.
    3. O que ela faz na imagem: Somente leitura da fotografia (com redução segura para memória mobile CPU em fotos grandes); nunca inventa coordenadas ausentes e calcula regiões intermediárias com base na segmentação real.
    4. Quando é executada: Automaticamente ao importar ou selecionar qualquer fotografia no Estúdio e em generate_age_image.
    5. Quais dados recebe: imagem (PIL.Image, np.ndarray, lista RGB ou caminho) e incluir_segmentacao_corporal (bool).
    6. Quais dados devolve: Dicionário completo com articulacoes_sugeridas (19 IDs), articulacoes_nao_identificadas, mascaras_sugeridas (com status e 4 camadas), regioes_nao_identificadas, esqueleto_conexoes, contorno_pessoa, pontos_faciais, pessoas_identificadas, modelos_utilizados, postura_sugerida, subpostura_detalhada, enquadramento e indicadores de confiança.
    7. Quais bibliotecas utiliza: mediapipe (Holistic, FaceDetection, Pose, FaceMesh, Hands, SelfieSegmentation), cv2, numpy, PIL, math, time.
    8. Quais outras funções chama: _converter_para_rgb_uint8, _redimensionar_para_analise, _detectar_multiplas_pessoas, _ponto_no_enquadramento, _extrair_contorno_e_silhueta, _criar_mascara_segmento, _caixa_para_mascara, _gerar_regioes_musculares_externas, _angulo_tres_pontos_graus, diagnosticar_mediapipe_local.
    9. Quais parâmetros controla: LIMIAR_CONFIANCA_POSE (0.35), MAX_DIM_ANALISE_MOBILE (960px), model_complexity=1 (modelos offline embutidos), refine_face_landmarks=True.
    10. Quais restrições possui: 100% offline sem download em tempo de execução; marca regiões ocultas ou cortadas como não identificadas sem inventar coordenadas nem partes íntimas.
    11. O que pode acontecer se for modificada: Quebrar a validação de enquadramento ou mudar os IDs interrompe a sincronia com age_engine.py e age_model.py.
    """
    inicio = time.perf_counter()
    diag = diagnosticar_mediapipe_local()
    rgb = _converter_para_rgb_uint8(imagem)

    if rgb is None:
        return {
            "detectado": False,
            "mediapipe_ativo": False,
            "metodo_principal": "indisponivel",
            "motivo": "NumPy não disponível ou fotografia inválida para análise anatômica.",
            "diagnostico": diag,
            "articulacoes_sugeridas": {},
            "articulacoes_nao_identificadas": [],
            "mascaras_sugeridas": {},
            "regioes_nao_identificadas": [],
            "esqueleto_conexoes": [],
            "contorno_pessoa": [],
            "pontos_faciais": {},
            "maos_detectadas": 0,
            "pose_detectada": False,
            "face_landmarks_count": 0,
            "postura_sugerida": "frente",
            "enquadramento": "indefinido",
            "confianca_media": 0.0,
            "tempo_ms": 0.0,
        }

    rgb_ana, largura_orig, altura_orig, largura, altura = _redimensionar_para_analise(rgb, MAX_DIM_ANALISE_MOBILE)

    if not TEM_MEDIAPIPE or mp is None:
        return {
            "detectado": False,
            "mediapipe_ativo": False,
            "metodo_principal": "mediapipe_ausente",
            "motivo": "MediaPipe não está instalado neste ambiente; utilize pintura manual ou modelo .tflite em models/local_ai/.",
            "diagnostico": diag,
            "resolucao": [largura_orig, altura_orig],
            "resolucao_analise": [largura, altura],
            "pessoas_detectadas_count": 0,
            "pessoas_identificadas": [],
            "modelos_utilizados": [],
            "articulacoes_sugeridas": {},
            "articulacoes_nao_identificadas": [],
            "mascaras_sugeridas": {},
            "regioes_nao_identificadas": [],
            "esqueleto_conexoes": [],
            "contorno_pessoa": [],
            "pontos_faciais": {},
            "camadas_resumo": {},
            "maos_detectadas": 0,
            "pose_detectada": False,
            "face_landmarks_count": 0,
            "postura_sugerida": "frente",
            "subpostura_detalhada": "frente",
            "enquadramento": "indefinido",
            "confianca_media": 0.0,
            "tempo_ms": round((time.perf_counter() - inicio) * 1000.0, 2),
        }

    # 0. Identificação de múltiplas pessoas (FaceDetection + Pose em recortes quando há > 1 rosto)
    pessoas_rosto_count, pessoas_identificadas, modelos_multi = _detectar_multiplas_pessoas(rgb_ana)
    modelos_utilizados: List[str] = list(dict.fromkeys(modelos_multi))

    # 1. Execução principal via MediaPipe Solutions (com try/except para 0.10.33 Tasks-only)
    pose_lms_raw = None
    face_lms_raw = None
    left_hand_raw = None
    right_hand_raw = None
    seg_mask_raw = None
    metodo_principal = "mediapipe_holistic"
    tem_solutions = hasattr(mp, "solutions")

    if tem_solutions and hasattr(mp.solutions, "holistic"):
        try:
            with mp.solutions.holistic.Holistic(
                static_image_mode=True,
                model_complexity=1,
                enable_segmentation=incluir_segmentacao_corporal,
                refine_face_landmarks=True,
                min_detection_confidence=LIMIAR_CONFIANCA_POSE,
            ) as holistic:
                res_h = holistic.process(rgb_ana)
                pose_lms_raw = res_h.pose_landmarks
                face_lms_raw = res_h.face_landmarks
                left_hand_raw = res_h.left_hand_landmarks
                right_hand_raw = res_h.right_hand_landmarks
                seg_mask_raw = getattr(res_h, "segmentation_mask", None)
                modelos_utilizados.extend(["pose_detection.tflite", "pose_landmark_full.tflite", "hand_recrop.tflite"])
                if face_lms_raw is not None:
                    modelos_utilizados.extend(["face_detection_short_range.tflite", "face_landmark_with_attention.tflite", "iris_landmark.tflite"])
                if left_hand_raw is not None or right_hand_raw is not None:
                    modelos_utilizados.extend(["palm_detection_full.tflite", "hand_landmark_full.tflite", "handedness.tflite"])
                if incluir_segmentacao_corporal and seg_mask_raw is not None:
                    modelos_utilizados.append("selfie_segmentation.tflite")
        except Exception:
            metodo_principal = "mediapipe_tasks_ou_fallback"
    else:
        # MediaPipe 0.10.33 pode não possuir mp.solutions; tentar Tasks locais em models/local_ai/ sem baixar nada
        metodo_principal = "mediapipe_tasks_local"
        try:
            if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
                pasta_local_ai = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "models",
                    "local_ai",
                )
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_ana)
                for nome_task in ("pose_landmarker_heavy.task", "pose_landmarker_full.task", "pose_landmarker_lite.task", "pose_landmarker.task"):
                    arq_task = os.path.join(pasta_local_ai, nome_task)
                    if os.path.isfile(arq_task) and hasattr(mp.tasks.vision, "PoseLandmarker"):
                        opts = mp.tasks.vision.PoseLandmarkerOptions(
                            base_options=mp.tasks.BaseOptions(model_asset_path=arq_task),
                            output_segmentation_masks=incluir_segmentacao_corporal,
                        )
                        with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as pl:
                            res_t = pl.detect(mp_img)
                            if getattr(res_t, "pose_landmarks", None):
                                class _ProxyLms:
                                    def __init__(self, lms: Any) -> None:
                                        self.landmark = lms
                                pose_lms_raw = _ProxyLms(res_t.pose_landmarks[0])
                                modelos_utilizados.append(nome_task)
                            if getattr(res_t, "segmentation_masks", None):
                                seg_mask_raw = res_t.segmentation_masks[0].numpy_view()
                        break
                for nome_seg in ("selfie_segmenter.tflite", "selfie_multiclass_256x256.tflite"):
                    arq_seg = os.path.join(pasta_local_ai, nome_seg)
                    if seg_mask_raw is None and incluir_segmentacao_corporal and os.path.isfile(arq_seg) and hasattr(mp.tasks.vision, "ImageSegmenter"):
                        opts_s = mp.tasks.vision.ImageSegmenterOptions(
                            base_options=mp.tasks.BaseOptions(model_asset_path=arq_seg),
                            output_confidence_masks=True,
                        )
                        with mp.tasks.vision.ImageSegmenter.create_from_options(opts_s) as seg_t:
                            res_st = seg_t.segment(mp_img)
                            confs = getattr(res_st, "confidence_masks", None)
                            if confs:
                                seg_mask_raw = 1.0 - confs[0].numpy_view() if len(confs) > 1 else confs[0].numpy_view()
                                modelos_utilizados.append(nome_seg)
                        break
        except Exception:
            pass

    # Fallback complementar: caso Holistic não encontre face em close-up extremo ou recorte de busto
    if pose_lms_raw is None and face_lms_raw is None and tem_solutions and hasattr(mp.solutions, "face_mesh"):
        try:
            with mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=LIMIAR_CONFIANCA_POSE,
            ) as face_mesh:
                res_f = face_mesh.process(rgb_ana)
                if res_f.multi_face_landmarks:
                    face_lms_raw = res_f.multi_face_landmarks[0]
                    metodo_principal = "mediapipe_face_mesh_complementar"
                    modelos_utilizados.extend(["face_detection_short_range.tflite", "face_landmark_with_attention.tflite"])
        except Exception:
            pass

    if pose_lms_raw is None and left_hand_raw is None and right_hand_raw is None and tem_solutions and hasattr(mp.solutions, "hands"):
        try:
            with mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=2,
                min_detection_confidence=LIMIAR_CONFIANCA_POSE,
            ) as hands:
                res_m = hands.process(rgb_ana)
                if res_m.multi_hand_landmarks:
                    modelos_utilizados.extend(["palm_detection_full.tflite", "hand_landmark_full.tflite", "handedness.tflite"])
                    for idx, hl in enumerate(res_m.multi_hand_landmarks):
                        lbl = ""
                        if res_m.multi_handedness and idx < len(res_m.multi_handedness):
                            lbl = res_m.multi_handedness[idx].classification[0].label.lower()
                        if "left" in lbl and left_hand_raw is None:
                            left_hand_raw = hl
                        elif right_hand_raw is None:
                            right_hand_raw = hl
        except Exception:
            pass

    if incluir_segmentacao_corporal and seg_mask_raw is None and tem_solutions and hasattr(mp.solutions, "selfie_segmentation"):
        try:
            with mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as selfie_seg:
                res_s = selfie_seg.process(rgb_ana)
                if getattr(res_s, "segmentation_mask", None) is not None:
                    seg_mask_raw = res_s.segmentation_mask
                    modelos_utilizados.append("selfie_segmentation.tflite")
        except Exception:
            pass

    # 2. Contorno da pessoa e máscara corporal (separação do fundo)
    contorno_pessoa, mascara_corporal, seg_bin = _extrair_contorno_e_silhueta(seg_mask_raw, largura, altura)

    articulacoes_sugeridas: Dict[str, Dict[str, Any]] = {}
    articulacoes_nao_identificadas: List[Dict[str, Any]] = []
    mascaras_sugeridas: Dict[str, Dict[str, Any]] = {}
    regioes_nao_identificadas: List[Dict[str, Any]] = []
    pontos_faciais: Dict[str, Any] = {}
    esqueleto_conexoes: List[Dict[str, Any]] = []

    if mascara_corporal is not None:
        mascaras_sugeridas["mascara_corporal"] = mascara_corporal
    else:
        regioes_nao_identificadas.append(
            {
                "id_regiao": "mascara_corporal",
                "nome": "Contorno / corpo inteiro",
                "confianca": 0.0,
                "motivo": "Segmentação não distinguiu silhueta humana do fundo com confiança mínima.",
            }
        )

    pose_detectada = False
    pose_visibilidade_media = 0.0
    postura_sugerida = "frente"
    subpostura_detalhada = "frente"
    enquadramento = "indefinido"
    observacoes_postura: List[str] = []

    def _registrar_articulacao(jid: str, pt_xy: Optional[Tuple[float, float]], conf: float, motivo_falha: str) -> None:
        if pt_xy is not None and conf >= LIMIAR_CONFIANCA_POSE:
            articulacoes_sugeridas[jid] = {
                "x": round(_clamp01(pt_xy[0]), 4),
                "y": round(_clamp01(pt_xy[1]), 4),
                "confianca": round(conf, 3),
                "identificado": True,
            }
        else:
            articulacoes_nao_identificadas.append(
                {
                    "id_ponto": jid,
                    "nome_exibicao": NOMES_ARTICULACOES_OFICIAIS.get(jid, jid),
                    "confianca": round(max(0.0, conf), 3),
                    "motivo": motivo_falha,
                }
            )

    def _registrar_regiao_ausente(rid: str, nome: str, conf: float, motivo: str) -> None:
        regioes_nao_identificadas.append(
            {
                "id_regiao": rid,
                "nome": nome,
                "confianca": round(max(0.0, conf), 3),
                "motivo": motivo,
            }
        )

    # 3. Extração dos 33 marcos do Pose com checagem rigorosa de enquadramento + visibilidade
    pose_pts: Dict[int, Tuple[float, float, float, bool]] = {}
    if pose_lms_raw is not None:
        pose_detectada = True
        lms = pose_lms_raw.landmark

        for idx, lm in enumerate(lms):
            vis = float(getattr(lm, "visibility", 0.5))
            in_frame = _ponto_no_enquadramento(float(lm.x), float(lm.y))
            ok = in_frame and vis >= LIMIAR_CONFIANCA_POSE
            pose_pts[idx] = (_clamp01(float(lm.x)), _clamp01(float(lm.y)), vis, ok)

        vis_validas = [v[2] for v in pose_pts.values() if v[3]]
        pose_visibilidade_media = round(sum(vis_validas) / max(1, len(vis_validas)), 3) if vis_validas else 0.0

        def ok_pt(idx: int) -> Optional[Tuple[float, float, float]]:
            item = pose_pts.get(idx)
            if item and item[3]:
                return item[0], item[1], item[2]
            return None

        def motivo_pt(idx: int, nome_area: str) -> str:
            item = pose_pts.get(idx)
            if item is None:
                return f"{nome_area} não detectado(a) pelo Pose."
            lm_raw = lms[idx]
            if not _ponto_no_enquadramento(float(lm_raw.x), float(lm_raw.y)):
                return f"{nome_area} fora do enquadramento da fotografia."
            return f"{nome_area} oculto(a) ou com baixa confiança ({item[2]:.2f} < {LIMIAR_CONFIANCA_POSE:.2f})."

        # Cabeça (nariz 0, olhos 2/5, orelhas 7/8, boca 9/10)
        marcos_cabeca = [ok_pt(i) for i in (0, 2, 5, 7, 8) if ok_pt(i) is not None]
        if marcos_cabeca:
            cx_cab = sum(p[0] for p in marcos_cabeca) / len(marcos_cabeca)
            cy_cab = sum(p[1] for p in marcos_cabeca) / len(marcos_cabeca)
            conf_cab = sum(p[2] for p in marcos_cabeca) / len(marcos_cabeca)
            _registrar_articulacao("centro_cabeca", (cx_cab, cy_cab), conf_cab, "")
        else:
            _registrar_articulacao("centro_cabeca", None, 0.0, "Cabeça fora do quadro ou sem marcos visíveis.")

        omb_e = ok_pt(11)
        omb_d = ok_pt(12)
        cot_e = ok_pt(13)
        cot_d = ok_pt(14)
        pun_e = ok_pt(15)
        pun_d = ok_pt(16)
        quad_e = ok_pt(23)
        quad_d = ok_pt(24)
        joe_e = ok_pt(25)
        joe_d = ok_pt(26)
        tor_e = ok_pt(27)
        tor_d = ok_pt(28)
        cal_e = ok_pt(29)
        cal_d = ok_pt(30)
        pe_e = ok_pt(31)
        pe_d = ok_pt(32)

        # Ombros
        _registrar_articulacao("ombro_esquerdo", (omb_e[0], omb_e[1]) if omb_e else None, omb_e[2] if omb_e else pose_pts[11][2], motivo_pt(11, "Ombro esquerdo"))
        _registrar_articulacao("ombro_direito", (omb_d[0], omb_d[1]) if omb_d else None, omb_d[2] if omb_d else pose_pts[12][2], motivo_pt(12, "Ombro direito"))

        # Pescoço e Base da cabeça (sem inventar se não houver cabeça ou ombros)
        ombros_mid: Optional[Tuple[float, float, float]] = None
        if omb_e and omb_d:
            ombros_mid = ((omb_e[0] + omb_d[0]) * 0.5, (omb_e[1] + omb_d[1]) * 0.5, min(omb_e[2], omb_d[2]))
        elif omb_e:
            ombros_mid = omb_e
        elif omb_d:
            ombros_mid = omb_d

        boca_e = ok_pt(9)
        boca_d = ok_pt(10)
        if ombros_mid and marcos_cabeca:
            cab_ref = articulacoes_sugeridas["centro_cabeca"]
            px_pesc = ombros_mid[0] * 0.72 + cab_ref["x"] * 0.28
            py_pesc = ombros_mid[1] * 0.72 + cab_ref["y"] * 0.28
            conf_pesc = min(ombros_mid[2], cab_ref["confianca"])
            _registrar_articulacao("pescoco", (px_pesc, py_pesc), conf_pesc, "")

            if boca_e and boca_d:
                bx = (boca_e[0] + boca_d[0]) * 0.5 * 0.65 + px_pesc * 0.35
                by = (boca_e[1] + boca_d[1]) * 0.5 * 0.65 + py_pesc * 0.35
                _registrar_articulacao("base_cabeca", (bx, by), min(conf_pesc, boca_e[2], boca_d[2]), "")
            else:
                bx = cab_ref["x"] * 0.45 + px_pesc * 0.55
                by = cab_ref["y"] * 0.45 + py_pesc * 0.55
                _registrar_articulacao("base_cabeca", (bx, by), conf_pesc, "")
        else:
            _registrar_articulacao("pescoco", None, 0.0, "Pescoço requer referência de cabeça e ombros.")
            _registrar_articulacao("base_cabeca", None, 0.0, "Base da cabeça requer marcos da cabeça e pescoço.")

        # Braços e pernas articulares
        _registrar_articulacao("cotovelo_esquerdo", (cot_e[0], cot_e[1]) if cot_e else None, cot_e[2] if cot_e else pose_pts[13][2], motivo_pt(13, "Cotovelo esquerdo"))
        _registrar_articulacao("cotovelo_direito", (cot_d[0], cot_d[1]) if cot_d else None, cot_d[2] if cot_d else pose_pts[14][2], motivo_pt(14, "Cotovelo direito"))
        _registrar_articulacao("punho_esquerdo", (pun_e[0], pun_e[1]) if pun_e else None, pun_e[2] if pun_e else pose_pts[15][2], motivo_pt(15, "Punho esquerdo"))
        _registrar_articulacao("punho_direito", (pun_d[0], pun_d[1]) if pun_d else None, pun_d[2] if pun_d else pose_pts[16][2], motivo_pt(16, "Punho direito"))

        _registrar_articulacao("quadril_esquerdo", (quad_e[0], quad_e[1]) if quad_e else None, quad_e[2] if quad_e else pose_pts[23][2], motivo_pt(23, "Quadril esquerdo"))
        _registrar_articulacao("quadril_direito", (quad_d[0], quad_d[1]) if quad_d else None, quad_d[2] if quad_d else pose_pts[24][2], motivo_pt(24, "Quadril direito"))
        _registrar_articulacao("joelho_esquerdo", (joe_e[0], joe_e[1]) if joe_e else None, joe_e[2] if joe_e else pose_pts[25][2], motivo_pt(25, "Joelho esquerdo"))
        _registrar_articulacao("joelho_direito", (joe_d[0], joe_d[1]) if joe_d else None, joe_d[2] if joe_d else pose_pts[26][2], motivo_pt(26, "Joelho direito"))
        _registrar_articulacao("tornozelo_esquerdo", (tor_e[0], tor_e[1]) if tor_e else None, tor_e[2] if tor_e else pose_pts[27][2], motivo_pt(27, "Tornozelo / Pé esquerdo"))
        _registrar_articulacao("tornozelo_direito", (tor_d[0], tor_d[1]) if tor_d else None, tor_d[2] if tor_d else pose_pts[28][2], motivo_pt(28, "Tornozelo / Pé direito"))

        # Tronco intermediário (tórax, centro_tronco, abdômen, pelve)
        quadris_mid: Optional[Tuple[float, float, float]] = None
        if quad_e and quad_d:
            quadris_mid = ((quad_e[0] + quad_d[0]) * 0.5, (quad_e[1] + quad_d[1]) * 0.5, min(quad_e[2], quad_d[2]))
        elif quad_e:
            quadris_mid = quad_e
        elif quad_d:
            quadris_mid = quad_d

        if ombros_mid and quadris_mid:
            conf_tr = min(ombros_mid[2], quadris_mid[2])
            _registrar_articulacao("centro_torax", (ombros_mid[0] * 0.76 + quadris_mid[0] * 0.24, ombros_mid[1] * 0.76 + quadris_mid[1] * 0.24), conf_tr, "")
            _registrar_articulacao("centro_tronco", (ombros_mid[0] * 0.50 + quadris_mid[0] * 0.50, ombros_mid[1] * 0.50 + quadris_mid[1] * 0.50), conf_tr, "")
            _registrar_articulacao("regiao_abdominal", (ombros_mid[0] * 0.24 + quadris_mid[0] * 0.76, ombros_mid[1] * 0.24 + quadris_mid[1] * 0.76), conf_tr, "")
            _registrar_articulacao("pelve", (quadris_mid[0], quadris_mid[1]), quadris_mid[2], "")
        else:
            for id_tr, nome_tr in [
                ("centro_torax", "Centro do tórax"),
                ("centro_tronco", "Centro do tronco"),
                ("regiao_abdominal", "Região abdominal"),
                ("pelve", "Pelve"),
            ]:
                _registrar_articulacao(id_tr, None, 0.0, f"{nome_tr} não identificado (ombros ou quadris ausentes no quadro).")

        # 4. Classificação postural e enquadramento baseados na geometria real do Pose
        tem_inferiores = (joe_e is not None or joe_d is not None) and (tor_e is not None or tor_d is not None)
        enquadramento = "corpo_inteiro" if (marcos_cabeca and ombros_mid and quadris_mid and tem_inferiores) else "enquadramento_parcial"

        # Verifica orientação frente vs costas (ombros invertidos no eixo X + nariz atrás das orelhas no eixo Z e sem rosto frontal)
        nariz_item = pose_pts.get(0)
        nariz_vis = float(nariz_item[2]) if nariz_item else 0.0
        nariz_z = float(lms[0].z)
        orelha_e_z = float(lms[7].z)
        orelha_d_z = float(lms[8].z)
        nariz_atras_das_orelhas = nariz_z > ((orelha_e_z + orelha_d_z) * 0.5 + 0.05)
        costas_pelos_ombros = bool(omb_e and omb_d and omb_e[0] < omb_d[0] - 0.04)
        dz_ombros = abs(float(lms[11].z) - float(lms[12].z)) if (omb_e and omb_d) else 0.0

        if ombros_mid and quadris_mid:
            dx_tronco = quadris_mid[0] - ombros_mid[0]
            dy_tronco = quadris_mid[1] - ombros_mid[1]
            ang_inclinacao = abs(math.degrees(math.atan2(abs(dx_tronco), max(1e-4, abs(dy_tronco)))))
            altura_tronco = max(0.04, math.hypot(dx_tronco, dy_tronco))
            larg_ombros = abs(omb_e[0] - omb_d[0]) if (omb_e and omb_d) else 0.0
            razao_largura = larg_ombros / altura_tronco

            # Verifica flexão de joelho/quadril para postura sentada
            ang_joelho_e = _angulo_tres_pontos_graus((quad_e[0], quad_e[1]), (joe_e[0], joe_e[1]), (tor_e[0], tor_e[1])) if (quad_e and joe_e and tor_e) else 180.0
            ang_joelho_d = _angulo_tres_pontos_graus((quad_d[0], quad_d[1]), (joe_d[0], joe_d[1]), (tor_d[0], tor_d[1])) if (quad_d and joe_d and tor_d) else 180.0
            coxa_curta = False
            if quad_e and joe_e:
                if abs(joe_e[1] - quad_e[1]) < altura_tronco * 0.45:
                    coxa_curta = True
            if quad_d and joe_d:
                if abs(joe_d[1] - quad_d[1]) < altura_tronco * 0.45:
                    coxa_curta = True

            if ang_inclinacao > 52.0:
                postura_sugerida = "deitada"
                subpostura_detalhada = "deitada"
                observacoes_postura.append(f"Eixo do tronco inclinado em {ang_inclinacao:.0f}°.")
            elif (pun_e and omb_e and pun_e[1] < omb_e[1] - 0.04) and (pun_d and omb_d and pun_d[1] < omb_d[1] - 0.04):
                postura_sugerida = "bracos_levantados"
                subpostura_detalhada = "bracos_levantados"
            elif face_lms_raw is None and costas_pelos_ombros and (nariz_atras_das_orelhas or nariz_vis < 0.75):
                postura_sugerida = "costas"
                subpostura_detalhada = "costas"
                observacoes_postura.append("Pessoa orientada de costas para a câmera; regiões faciais anteriores não aplicáveis.")
            elif min(ang_joelho_e, ang_joelho_d) < 138.0 or coxa_curta:
                postura_sugerida = "sentada"
                subpostura_detalhada = "sentada"
                observacoes_postura.append("Flexão de quadril/joelho compatível com pessoa sentada.")
            elif razao_largura < 0.36:
                postura_sugerida = "perfil"
                subpostura_detalhada = "perfil_esquerdo" if float(lms[11].z) < float(lms[12].z) else "perfil_direito"
                observacoes_postura.append(
                    "Perfil anatômico esquerdo voltado para a câmera."
                    if subpostura_detalhada == "perfil_esquerdo"
                    else "Perfil anatômico direito voltado para a câmera."
                )
            elif razao_largura < 0.56 or dz_ombros > 0.25:
                postura_sugerida = "tres_quartos"
                subpostura_detalhada = "tres_quartos"
            else:
                postura_sugerida = "frente"
                subpostura_detalhada = "frente"

            if 20.0 <= ang_inclinacao <= 52.0:
                observacoes_postura.append(f"Tronco inclinado ({ang_inclinacao:.0f}°).")
        elif face_lms_raw is None and costas_pelos_ombros and (nariz_atras_das_orelhas or nariz_vis < 0.75):
            postura_sugerida = "costas"
            subpostura_detalhada = "costas"
            observacoes_postura.append("Pessoa orientada de costas para a câmera; regiões faciais anteriores não aplicáveis.")

        # 5. Criação automática das máscaras regionais do corpo e membros usando segmentos + segmentação real
        if ombros_mid and marcos_cabeca:
            cab_c = articulacoes_sugeridas["centro_cabeca"]
            pesc_c = articulacoes_sugeridas["pescoco"]
            larg_cab_ref = max(0.055, abs(omb_e[0] - omb_d[0]) * 0.42 if (omb_e and omb_d) else 0.09)
            alt_cab_ref = max(0.075, abs(pesc_c["y"] - cab_c["y"]) * 1.45)
            mascaras_sugeridas["cabeca"] = _caixa_para_mascara(
                [(cab_c["x"] - larg_cab_ref * 0.5, cab_c["y"] - alt_cab_ref * 0.55),
                 (cab_c["x"] + larg_cab_ref * 0.5, pesc_c["y"])],
                margem_rel_x=0.015, margem_rel_y=0.015, confianca=cab_c["confianca"], origem="mediapipe_pose",
            )
            mascaras_sugeridas["cranio"] = _caixa_para_mascara(
                [(cab_c["x"] - larg_cab_ref * 0.45, cab_c["y"] - alt_cab_ref * 0.65),
                 (cab_c["x"] + larg_cab_ref * 0.45, cab_c["y"] + alt_cab_ref * 0.1)],
                margem_rel_x=0.01, margem_rel_y=0.01, confianca=cab_c["confianca"], origem="mediapipe_pose",
            )
            base_c = articulacoes_sugeridas.get("base_cabeca", cab_c)
            mascaras_sugeridas["pescoco"] = _criar_mascara_segmento(
                base_c["x"], base_c["y"], pesc_c["x"], pesc_c["y"],
                largura, altura, seg_bin, larg_cab_ref * 0.45, pesc_c["confianca"], num_passos=3,
            )

        # Tronco, tórax, abdômen, pelve e quadris
        if omb_e and omb_d and quad_e and quad_d:
            conf_tr = min(omb_e[2], omb_d[2], quad_e[2], quad_d[2])
            mascaras_sugeridas["tronco"] = _caixa_para_mascara(
                [(omb_e[0], omb_e[1]), (omb_d[0], omb_d[1]), (quad_e[0], quad_e[1]), (quad_d[0], quad_d[1])],
                margem_rel_x=0.02, margem_rel_y=0.015, confianca=conf_tr, origem="mediapipe_pose",
            )
            tor_mid_y = (omb_e[1] + omb_d[1]) * 0.5 * 0.7 + (quad_e[1] + quad_d[1]) * 0.5 * 0.3
            abd_mid_y = (omb_e[1] + omb_d[1]) * 0.5 * 0.3 + (quad_e[1] + quad_d[1]) * 0.5 * 0.7
            mascaras_sugeridas["regiao_toracica"] = _caixa_para_mascara(
                [(omb_e[0], omb_e[1]), (omb_d[0], omb_d[1]),
                 ((omb_e[0] + quad_e[0]) * 0.5, tor_mid_y), ((omb_d[0] + quad_d[0]) * 0.5, tor_mid_y)],
                margem_rel_x=0.015, margem_rel_y=0.01, confianca=conf_tr, origem="mediapipe_pose",
            )
            mascaras_sugeridas["regiao_abdominal"] = _caixa_para_mascara(
                [((omb_e[0] + quad_e[0]) * 0.5, abd_mid_y - 0.03), ((omb_d[0] + quad_d[0]) * 0.5, abd_mid_y - 0.03),
                 (quad_e[0], quad_e[1]), (quad_d[0], quad_d[1])],
                margem_rel_x=0.015, margem_rel_y=0.01, confianca=conf_tr, origem="mediapipe_pose",
            )
            mascaras_sugeridas["pelve"] = _caixa_para_mascara(
                [(quad_e[0], quad_e[1]), (quad_d[0], quad_d[1])],
                margem_rel_x=0.035, margem_rel_y=0.035, confianca=min(quad_e[2], quad_d[2]), origem="mediapipe_pose",
            )
        else:
            _registrar_regiao_ausente("tronco", "Tronco completo", 0.0, "Ombros ou quadris insuficientes no enquadramento.")

        if omb_e:
            mascaras_sugeridas["ombro_esquerdo"] = _caixa_para_mascara([(omb_e[0], omb_e[1])], 0.04, 0.035, omb_e[2], "mediapipe_pose")
        if omb_d:
            mascaras_sugeridas["ombro_direito"] = _caixa_para_mascara([(omb_d[0], omb_d[1])], 0.04, 0.035, omb_d[2], "mediapipe_pose")
        if quad_e:
            mascaras_sugeridas["quadril_esquerdo"] = _caixa_para_mascara([(quad_e[0], quad_e[1])], 0.045, 0.04, quad_e[2], "mediapipe_pose")
        if quad_d:
            mascaras_sugeridas["quadril_direito"] = _caixa_para_mascara([(quad_d[0], quad_d[1])], 0.045, 0.04, quad_d[2], "mediapipe_pose")

        # Membros superiores (ombro -> cotovelo = braço; cotovelo -> punho = antebraço)
        if omb_e and cot_e:
            mascaras_sugeridas["braco_esquerdo"] = _criar_mascara_segmento(omb_e[0], omb_e[1], cot_e[0], cot_e[1], largura, altura, seg_bin, 0.036, min(omb_e[2], cot_e[2]))
            mascaras_sugeridas["cotovelo_esquerdo"] = _caixa_para_mascara([(cot_e[0], cot_e[1])], 0.025, 0.025, cot_e[2], "mediapipe_pose")
        else:
            _registrar_regiao_ausente("braco_esquerdo", "Braço esquerdo", 0.0, "Ombro ou cotovelo esquerdo não identificado.")

        if omb_d and cot_d:
            mascaras_sugeridas["braco_direito"] = _criar_mascara_segmento(omb_d[0], omb_d[1], cot_d[0], cot_d[1], largura, altura, seg_bin, 0.036, min(omb_d[2], cot_d[2]))
            mascaras_sugeridas["cotovelo_direito"] = _caixa_para_mascara([(cot_d[0], cot_d[1])], 0.025, 0.025, cot_d[2], "mediapipe_pose")
        else:
            _registrar_regiao_ausente("braco_direito", "Braço direito", 0.0, "Ombro ou cotovelo direito não identificado.")

        if cot_e and pun_e:
            mascaras_sugeridas["antebraco_esquerdo"] = _criar_mascara_segmento(cot_e[0], cot_e[1], pun_e[0], pun_e[1], largura, altura, seg_bin, 0.030, min(cot_e[2], pun_e[2]))
            mascaras_sugeridas["punho_esquerdo"] = _caixa_para_mascara([(pun_e[0], pun_e[1])], 0.022, 0.022, pun_e[2], "mediapipe_pose")
        else:
            _registrar_regiao_ausente("antebraco_esquerdo", "Antebraço esquerdo", 0.0, "Cotovelo ou punho esquerdo não identificado.")

        if cot_d and pun_d:
            mascaras_sugeridas["antebraco_direito"] = _criar_mascara_segmento(cot_d[0], cot_d[1], pun_d[0], pun_d[1], largura, altura, seg_bin, 0.030, min(cot_d[2], pun_d[2]))
            mascaras_sugeridas["punho_direito"] = _caixa_para_mascara([(pun_d[0], pun_d[1])], 0.022, 0.022, pun_d[2], "mediapipe_pose")
        else:
            _registrar_regiao_ausente("antebraco_direito", "Antebraço direito", 0.0, "Cotovelo ou punho direito não identificado.")

        # Membros inferiores (quadril -> joelho = coxa; joelho -> tornozelo = perna; tornozelo -> ponta pé = pé)
        if quad_e and joe_e:
            mascaras_sugeridas["coxa_esquerda"] = _criar_mascara_segmento(quad_e[0], quad_e[1], joe_e[0], joe_e[1], largura, altura, seg_bin, 0.052, min(quad_e[2], joe_e[2]))
            mascaras_sugeridas["joelho_esquerdo"] = _caixa_para_mascara([(joe_e[0], joe_e[1])], 0.032, 0.032, joe_e[2], "mediapipe_pose")
        else:
            _registrar_regiao_ausente("coxa_esquerda", "Coxa esquerda", 0.0, "Quadril ou joelho esquerdo não identificado na fotografia.")

        if quad_d and joe_d:
            mascaras_sugeridas["coxa_direita"] = _criar_mascara_segmento(quad_d[0], quad_d[1], joe_d[0], joe_d[1], largura, altura, seg_bin, 0.052, min(quad_d[2], joe_d[2]))
            mascaras_sugeridas["joelho_direito"] = _caixa_para_mascara([(joe_d[0], joe_d[1])], 0.032, 0.032, joe_d[2], "mediapipe_pose")
        else:
            _registrar_regiao_ausente("coxa_direita", "Coxa direita", 0.0, "Quadril ou joelho direito não identificado na fotografia.")

        if joe_e and tor_e:
            mascaras_sugeridas["perna_esquerda"] = _criar_mascara_segmento(joe_e[0], joe_e[1], tor_e[0], tor_e[1], largura, altura, seg_bin, 0.038, min(joe_e[2], tor_e[2]))
            mascaras_sugeridas["tornozelo_esquerdo"] = _caixa_para_mascara([(tor_e[0], tor_e[1])], 0.025, 0.025, tor_e[2], "mediapipe_pose")
        else:
            _registrar_regiao_ausente("perna_esquerda", "Perna esquerda", 0.0, "Joelho ou tornozelo esquerdo fora do enquadramento ou oculto.")

        if joe_d and tor_d:
            mascaras_sugeridas["perna_direita"] = _criar_mascara_segmento(joe_d[0], joe_d[1], tor_d[0], tor_d[1], largura, altura, seg_bin, 0.038, min(joe_d[2], tor_d[2]))
            mascaras_sugeridas["tornozelo_direito"] = _caixa_para_mascara([(tor_d[0], tor_d[1])], 0.025, 0.025, tor_d[2], "mediapipe_pose")
        else:
            _registrar_regiao_ausente("perna_direita", "Perna direita", 0.0, "Joelho ou tornozelo direito fora do enquadramento ou oculto.")

        pts_pe_e = [p[:2] for p in (tor_e, cal_e, pe_e) if p is not None]
        if len(pts_pe_e) >= 2:
            conf_pe_e = min(p[2] for p in (tor_e, cal_e, pe_e) if p is not None)
            mascaras_sugeridas["pe_esquerdo"] = _caixa_para_mascara(pts_pe_e, 0.02, 0.018, conf_pe_e, "mediapipe_pose")
        else:
            _registrar_regiao_ausente("pe_esquerdo", "Pé esquerdo", 0.0, "Pé esquerdo fora do quadro ou oculto.")

        pts_pe_d = [p[:2] for p in (tor_d, cal_d, pe_d) if p is not None]
        if len(pts_pe_d) >= 2:
            conf_pe_d = min(p[2] for p in (tor_d, cal_d, pe_d) if p is not None)
            mascaras_sugeridas["pe_direito"] = _caixa_para_mascara(pts_pe_d, 0.02, 0.018, conf_pe_d, "mediapipe_pose")
        else:
            _registrar_regiao_ausente("pe_direito", "Pé direito", 0.0, "Pé direito fora do quadro ou oculto.")

        # Conexões do esqueleto somente entre articulações identificadas
        for de_id, para_id in ESQUELETO_CONEXOES_OFICIAIS:
            if de_id in articulacoes_sugeridas and para_id in articulacoes_sugeridas:
                c_min = min(articulacoes_sugeridas[de_id]["confianca"], articulacoes_sugeridas[para_id]["confianca"])
                esqueleto_conexoes.append({"de": de_id, "para": para_id, "confianca": round(c_min, 3)})

        # 5b. Geração automática das 21 regiões musculares externas visíveis (sem inventar lados/vistas ocultas)
        mascaras_musculares, musculos_ausentes = _gerar_regioes_musculares_externas(
            postura_sugerida,
            subpostura_detalhada,
            largura,
            altura,
            seg_bin,
            omb_e,
            omb_d,
            cot_e,
            cot_d,
            pun_e,
            pun_d,
            quad_e,
            quad_d,
            joe_e,
            joe_d,
            tor_e,
            tor_d,
        )
        mascaras_sugeridas.update(mascaras_musculares)
        regioes_nao_identificadas.extend(musculos_ausentes)

        # Cabelo estimado em vista posterior (costas) usando cabeça/crânio + silhueta superior
        if postura_sugerida == "costas" and "cabeca" in mascaras_sugeridas:
            cab_box = mascaras_sugeridas["cabeca"]
            mascaras_sugeridas["cabelo_contorno"] = _caixa_para_mascara(
                [
                    (_clamp01(cab_box["centro_x"] - cab_box["raio_x"]), _clamp01(cab_box["centro_y"] - cab_box["raio_y"])),
                    (_clamp01(cab_box["centro_x"] + cab_box["raio_x"]), _clamp01(cab_box["centro_y"] + cab_box["raio_y"] * 0.4)),
                ],
                0.018, 0.018, round(cab_box["confianca"] * 0.85, 3), "estimativa_cabeca_posterior", "estimada", "Região capilar posterior estimada pelo contorno superior da cabeça."
            )
            mascaras_sugeridas["cabelo_volume_topo"] = _caixa_para_mascara(
                [
                    (_clamp01(cab_box["centro_x"] - cab_box["raio_x"] * 0.8), _clamp01(cab_box["centro_y"] - cab_box["raio_y"])),
                    (_clamp01(cab_box["centro_x"] + cab_box["raio_x"] * 0.8), _clamp01(cab_box["centro_y"] - cab_box["raio_y"] * 0.15)),
                ],
                0.012, 0.012, round(cab_box["confianca"] * 0.8, 3), "estimativa_cabeca_posterior", "estimada", "Topo capilar posterior."
            )
            mascaras_sugeridas["cabelo_fios_laterais"] = _caixa_para_mascara(
                [
                    (_clamp01(cab_box["centro_x"] - cab_box["raio_x"]), _clamp01(cab_box["centro_y"] - cab_box["raio_y"] * 0.2)),
                    (_clamp01(cab_box["centro_x"] + cab_box["raio_x"]), _clamp01(cab_box["centro_y"] + cab_box["raio_y"] * 0.6)),
                ],
                0.015, 0.015, round(cab_box["confianca"] * 0.78, 3), "estimativa_cabeca_posterior", "estimada", "Lateral capilar posterior."
            )

        # Orelhas via pontos 7 e 8 do Pose quando visíveis
        pts_orelhas = [(pose_pts[i][0], pose_pts[i][1]) for i in (7, 8) if i in pose_pts and pose_pts[i][3]]
        if pts_orelhas:
            conf_or = min(pose_pts[i][2] for i in (7, 8) if i in pose_pts and pose_pts[i][3])
            mascaras_sugeridas["orelhas"] = _caixa_para_mascara(
                pts_orelhas, 0.018, 0.022, round(conf_or * 0.9, 3), "mediapipe_pose",
                "identificada" if len(pts_orelhas) == 2 else "parcialmente_visivel",
                "Orelha(s) detectada(s) pelos marcos laterais da cabeça no Pose."
            )
    else:
        from models.anatomical_definitions import REGIOES_MUSCULARES_EXTERNAS as _REG_MUSC
        for rm in _REG_MUSC:
            _registrar_regiao_ausente(rm.id_regiao, rm.nome_exibicao, 0.0, "Corpo/pose não detectado no enquadramento.")

    # 6. Malha Facial (478 marcos do Holistic ou recorte automático da cabeça)
    face_lms_norm: List[Tuple[float, float]] = []
    if face_lms_raw is not None:
        face_lms_norm = [(_clamp01(float(lm.x)), _clamp01(float(lm.y))) for lm in face_lms_raw.landmark]
    elif pose_lms_raw is not None and postura_sugerida != "costas" and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        # Recorte automático da cabeça apenas quando o rosto aparenta estar voltado para a câmera e visível
        pts_head = [pose_pts[i] for i in range(11) if i in pose_pts and pose_pts[i][3]]
        if len(pts_head) >= 3:
            xs_h = [p[0] * largura for p in pts_head]
            ys_h = [p[1] * altura for p in pts_head]
            h_cx, h_cy = sum(xs_h) / len(xs_h), sum(ys_h) / len(ys_h)
            span = max(max(xs_h) - min(xs_h), max(ys_h) - min(ys_h), 40.0) * 2.3
            x0, y0 = max(0, int(math.floor(h_cx - span))), max(0, int(math.floor(h_cy - span)))
            x1, y1 = min(largura, int(math.ceil(h_cx + span))), min(altura, int(math.ceil(h_cy + span)))
            if x1 - x0 >= 32 and y1 - y0 >= 32:
                crop_rgb = np.ascontiguousarray(rgb_ana[y0:y1, x0:x1])
                crop_w, crop_h = max(1, x1 - x0), max(1, y1 - y0)
                try:
                    with mp.solutions.face_mesh.FaceMesh(
                        static_image_mode=True,
                        max_num_faces=1,
                        refine_landmarks=True,
                        min_detection_confidence=LIMIAR_CONFIANCA_POSE,
                    ) as face_mesh:
                        res_crop = face_mesh.process(crop_rgb)
                        if res_crop.multi_face_landmarks:
                            modelos_utilizados.extend(["face_detection_short_range.tflite", "face_landmark_with_attention.tflite", "iris_landmark.tflite"])
                            face_lms_norm = [
                                (
                                    _clamp01((x0 + float(lm.x) * crop_w) / largura),
                                    _clamp01((y0 + float(lm.y) * crop_h) / altura),
                                )
                                for lm in res_crop.multi_face_landmarks[0].landmark
                            ]
                except Exception:
                    pass

    face_landmarks_count = len(face_lms_norm)
    if face_lms_norm:
        def pts_face(indices: List[int]) -> List[Tuple[float, float]]:
            return [face_lms_norm[i] for i in indices if i < len(face_lms_norm)]

        olhos_pts = pts_face(FACEMESH_OLHOS)
        sobr_pts = pts_face(FACEMESH_SOBRANCELHAS)
        nariz_pts = pts_face(FACEMESH_NARIZ)
        labios_pts = pts_face(FACEMESH_LABIOS)
        contorno_pts = pts_face(FACEMESH_CONTORNO)
        testa_pts = pts_face(FACEMESH_TESTA)
        queixo_pts = pts_face(FACEMESH_QUEIXO_MANDIBULA)
        boch_pts = pts_face(FACEMESH_BOCHECHAS)

        conf_face = 0.92 if face_landmarks_count >= 468 else 0.78
        rosto_box = _caixa_para_mascara(contorno_pts, 0.015, 0.02, conf_face, "mediapipe_face_mesh")
        mascaras_sugeridas["rosto"] = rosto_box
        mascaras_sugeridas["pele_rosto"] = rosto_box
        mascaras_sugeridas["contorno_facial"] = _caixa_para_mascara(contorno_pts, 0.02, 0.025, conf_face, "mediapipe_face_mesh")
        mascaras_sugeridas["regiao_olhos"] = _caixa_para_mascara(olhos_pts, 0.015, 0.015, conf_face, "mediapipe_face_mesh")
        mascaras_sugeridas["sobrancelhas"] = _caixa_para_mascara(sobr_pts, 0.015, 0.012, conf_face, "mediapipe_face_mesh")
        mascaras_sugeridas["nariz"] = _caixa_para_mascara(nariz_pts, 0.012, 0.015, conf_face, "mediapipe_face_mesh")
        mascaras_sugeridas["labios"] = _caixa_para_mascara(labios_pts, 0.012, 0.012, conf_face, "mediapipe_face_mesh")
        mascaras_sugeridas["testa"] = _caixa_para_mascara(testa_pts, 0.02, 0.018, conf_face, "mediapipe_face_mesh")
        mascaras_sugeridas["queixo_mandibula"] = _caixa_para_mascara(queixo_pts, 0.018, 0.015, conf_face, "mediapipe_face_mesh")
        if boch_pts:
            mascaras_sugeridas["bochechas"] = _caixa_para_mascara(boch_pts, 0.015, 0.015, conf_face, "mediapipe_face_mesh")

        # Atualiza 'base_cabeca' e 'centro_cabeca' com precisão milimétrica do FaceMesh quando disponível
        if 152 < len(face_lms_norm):
            queixo_pt = face_lms_norm[152]
            _registrar_articulacao("base_cabeca", queixo_pt, conf_face, "")
        if "centro_cabeca" not in articulacoes_sugeridas:
            _registrar_articulacao("centro_cabeca", (rosto_box["centro_x"], rosto_box["centro_y"]), conf_face, "")

        # Cabelo acima da testa dentro da segmentação corporal quando disponível
        topo_testa_y = min(p[1] for p in contorno_pts)
        cabelo_pts = [
            (_clamp01(rosto_box["centro_x"] - rosto_box["raio_x"] * 0.9), _clamp01(topo_testa_y - rosto_box["raio_y"] * 0.55)),
            (_clamp01(rosto_box["centro_x"] + rosto_box["raio_x"] * 0.9), _clamp01(topo_testa_y + rosto_box["raio_y"] * 0.10)),
        ]
        mascaras_sugeridas["cabelo_contorno"] = _caixa_para_mascara(
            cabelo_pts, 0.02, 0.018, round(conf_face * 0.85, 3), "estimativa_topo_facial", "estimada", "Região capilar superior estimada acima da linha da testa."
        )
        mascaras_sugeridas["cabelo_volume_topo"] = _caixa_para_mascara(
            [
                (_clamp01(rosto_box["centro_x"] - rosto_box["raio_x"] * 0.78), _clamp01(topo_testa_y - rosto_box["raio_y"] * 0.58)),
                (_clamp01(rosto_box["centro_x"] + rosto_box["raio_x"] * 0.78), _clamp01(topo_testa_y - rosto_box["raio_y"] * 0.05)),
            ],
            0.015, 0.012, round(conf_face * 0.82, 3), "estimativa_topo_facial", "estimada", "Volume superior do cabelo estimado sobre a testa."
        )
        mascaras_sugeridas["cabelo_fios_laterais"] = _caixa_para_mascara(
            [
                (_clamp01(rosto_box["centro_x"] - rosto_box["raio_x"] * 1.15), _clamp01(topo_testa_y)),
                (_clamp01(rosto_box["centro_x"] + rosto_box["raio_x"] * 1.15), _clamp01(rosto_box["centro_y"] + rosto_box["raio_y"] * 0.45)),
            ],
            0.015, 0.015, round(conf_face * 0.76, 3), "estimativa_topo_facial", "estimada", "Fios laterais estimados nas margens do contorno facial."
        )

        if "cabeca" not in mascaras_sugeridas:
            mascaras_sugeridas["cabeca"] = _caixa_para_mascara(
                [(rosto_box["centro_x"] - rosto_box["raio_x"], topo_testa_y - rosto_box["raio_y"] * 0.45),
                 (rosto_box["centro_x"] + rosto_box["raio_x"], rosto_box["centro_y"] + rosto_box["raio_y"])],
                0.02, 0.02, conf_face, "mediapipe_face_mesh",
            )

        ancoras_478 = extrair_ancoras_478_norm(face_lms_norm, articulacoes_sugeridas)
        pontos_faciais = {
            "total_marcos": face_landmarks_count,
            "confianca": conf_face,
            "centro_rosto_norm": [rosto_box["centro_x"], rosto_box["centro_y"]],
            "raios_rosto_norm": [rosto_box["raio_x"], rosto_box["raio_y"]],
            "olhos": olhos_pts,
            "sobrancelhas": sobr_pts,
            "nariz": nariz_pts,
            "labios": labios_pts,
            "contorno": contorno_pts,
            "ancoras_faciais_norm": ancoras_478,
            "malha_polilinhas": {
                "contorno": [[round(p[0], 4), round(p[1], 4)] for p in pts_face(FACEMESH_CONTORNO)],
                "olho_esquerdo": [[round(p[0], 4), round(p[1], 4)] for p in pts_face(FACEMESH_OLHO_ESQ_POLILINHA)],
                "olho_direito": [[round(p[0], 4), round(p[1], 4)] for p in pts_face(FACEMESH_OLHO_DIR_POLILINHA)],
                "sobrancelha_esquerda": [[round(p[0], 4), round(p[1], 4)] for p in pts_face(FACEMESH_SOBR_ESQ_POLILINHA)],
                "sobrancelha_direita": [[round(p[0], 4), round(p[1], 4)] for p in pts_face(FACEMESH_SOBR_DIR_POLILINHA)],
                "nariz": [[round(p[0], 4), round(p[1], 4)] for p in pts_face(FACEMESH_NARIZ_POLILINHA)],
                "labios": [[round(p[0], 4), round(p[1], 4)] for p in pts_face(FACEMESH_LABIOS_POLILINHA)],
            },
        }
    else:
        motivo_rosto = (
            "Pessoa identificada de costas; rosto e marcos faciais não estão visíveis."
            if postura_sugerida == "costas"
            else "Rosto oculto, fora do quadro ou sem confiança suficiente para malha facial."
        )
        for rid_f, nome_f in [
            ("rosto", "Rosto"),
            ("pele_rosto", "Pele geral do rosto"),
            ("contorno_facial", "Contorno facial e transição"),
            ("testa", "Testa"),
            ("regiao_olhos", "Região dos olhos e olheiras"),
            ("sobrancelhas", "Sobrancelhas"),
            ("nariz", "Nariz"),
            ("bochechas", "Bochechas e sulco nasolabial"),
            ("labios", "Lábios"),
            ("queixo_mandibula", "Queixo e mandíbula"),
        ]:
            _registrar_regiao_ausente(rid_f, nome_f, 0.0, motivo_rosto)

    # 7. Mãos e dedos (21 marcos por mão)
    maos_detectadas = 0
    dedos_total = 0
    for chave_mao, hand_raw in [("mao_esquerda", left_hand_raw), ("mao_direita", right_hand_raw)]:
        if hand_raw is not None:
            pts_h = [(_clamp01(float(lm.x)), _clamp01(float(lm.y))) for lm in hand_raw.landmark]
            if pts_h:
                maos_detectadas += 1
                dedos_total += len(pts_h)
                mascaras_sugeridas[chave_mao] = _caixa_para_mascara(pts_h, 0.015, 0.015, 0.90, "mediapipe_hand_landmark", "identificada", "Mão e dedos detectados pelo HandLandmarker.")
        elif chave_mao not in mascaras_sugeridas:
            # Tenta aproximação conservadora via marcos da mão do Pose (17, 19, 21 ou 18, 20, 22) apenas se visíveis
            idx_pose_mao = (15, 17, 19, 21) if chave_mao == "mao_esquerda" else (16, 18, 20, 22)
            pts_pm = [(pose_pts[i][0], pose_pts[i][1]) for i in idx_pose_mao if i in pose_pts and pose_pts[i][3]]
            if len(pts_pm) >= 2:
                conf_pm = sum(pose_pts[i][2] for i in idx_pose_mao if i in pose_pts and pose_pts[i][3]) / len(pts_pm)
                mascaras_sugeridas[chave_mao] = _caixa_para_mascara(pts_pm, 0.02, 0.02, round(conf_pm * 0.8, 3), "mediapipe_pose_mao", "parcialmente_visivel", "Mão aproximada pelos pontos extremos do Pose (dedos individuais indisponíveis).")
            else:
                _registrar_regiao_ausente(
                    chave_mao,
                    "Mão esquerda" if chave_mao == "mao_esquerda" else "Mão direita",
                    0.0,
                    "Mão e dedos não identificados (ocultos ou fora do quadro).",
                )

    confs_ativas = [v["confianca"] for v in articulacoes_sugeridas.values() if "confianca" in v]
    confianca_media = round(sum(confs_ativas) / max(1, len(confs_ativas)), 3) if confs_ativas else (0.78 if face_landmarks_count > 0 else 0.0)
    detectado = pose_detectada or face_landmarks_count > 0 or maos_detectadas > 0 or (mascara_corporal is not None)
    pessoas_detectadas_count = max(pessoas_rosto_count, 1 if detectado else 0)
    if detectado and not pessoas_identificadas:
        pessoas_identificadas = [
            {
                "indice": 1,
                "principal": True,
                "confianca": confianca_media,
                "marcos_pose_visiveis": len(articulacoes_sugeridas),
                "postura": subpostura_detalhada,
                "enquadramento": enquadramento,
            }
        ]

    modelos_unicos = list(dict.fromkeys(modelos_utilizados))
    from models.anatomical_definitions import MAPA_REGIOES_POR_ID as _MAPA_REG
    camadas_resumo = {
        "camada_1_esqueleto_e_membros": [
            rid for rid in mascaras_sugeridas
            if rid in _MAPA_REG and _MAPA_REG[rid].camada == "esqueleto"
        ],
        "camada_2_articulacoes": list(articulacoes_sugeridas.keys()),
        "camada_3_regioes_musculares_e_corporais": [
            rid for rid in mascaras_sugeridas
            if rid in _MAPA_REG and _MAPA_REG[rid].camada in ("muscular", "facial", "cabelo")
        ],
        "camada_4_silhueta_corporal": ["mascara_corporal"] if "mascara_corporal" in mascaras_sugeridas else [],
    }

    tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)

    motivo_resumo = (
        f"Identificação automática via {metodo_principal} concluída em {tempo_ms} ms: "
        f"{pessoas_detectadas_count} pessoa(s), {len(articulacoes_sugeridas)}/{len(ARTICULACOES_ANATOMICAS)} articulações, "
        f"{len(camadas_resumo['camada_3_regioes_musculares_e_corporais'])} regiões musculares/faciais/cabelo, "
        f"FaceMesh={face_landmarks_count} pts, Mãos={maos_detectadas} ({dedos_total} marcos), "
        f"{len(mascaras_sugeridas)} máscaras geradas, postura={subpostura_detalhada} ({enquadramento})."
        if detectado
        else "Nenhuma pessoa, rosto ou mão detectada com confiança mínima na fotografia."
    )
    if observacoes_postura:
        motivo_resumo += " " + " ".join(observacoes_postura)

    return {
        "detectado": detectado,
        "mediapipe_ativo": True,
        "metodo_principal": metodo_principal,
        "modelos_utilizados": modelos_unicos,
        "resolucao": [largura_orig, altura_orig],
        "resolucao_analise": [largura, altura],
        "pessoas_detectadas_count": pessoas_detectadas_count,
        "pessoas_identificadas": pessoas_identificadas,
        "pose_detectada": pose_detectada,
        "pose_visibilidade_media": pose_visibilidade_media,
        "confianca_media": confianca_media,
        "face_landmarks_count": face_landmarks_count,
        "maos_detectadas": maos_detectadas,
        "dedos_landmarks_count": dedos_total,
        "postura_sugerida": postura_sugerida,
        "subpostura_detalhada": subpostura_detalhada,
        "enquadramento": enquadramento,
        "observacoes_postura": observacoes_postura,
        "articulacoes_sugeridas": articulacoes_sugeridas,
        "articulacoes_nao_identificadas": articulacoes_nao_identificadas,
        "mascaras_sugeridas": mascaras_sugeridas,
        "regioes_nao_identificadas": regioes_nao_identificadas,
        "camadas_resumo": camadas_resumo,
        "esqueleto_conexoes": esqueleto_conexoes,
        "contorno_pessoa": contorno_pessoa,
        "pontos_faciais": pontos_faciais,
        "diagnostico": diag,
        "tempo_ms": tempo_ms,
        "motivo": motivo_resumo,
    }
