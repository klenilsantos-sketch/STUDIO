# ==============================================================================
# Nome do arquivo: skeleton_fusion.py
# Caminho: /engine/skeleton_fusion.py
# Finalidade: Fusão de esqueletos locais (MediaPipe Holistic/Pose/Tasks +
#             MoveNet SinglePose Thunder TFLite), detecção automática de vista
#             de costas (inversão anatômica esquerdo <-> direito), geração de
#             segmentos ósseos oficiais e atribuição pixel -> osso/parte do
#             corpo (Camadas F e G do pipeline de seleção corporal).
# O que ele controla:
#   - Execução local opcional de MoveNet Thunder (.tflite) na CPU
#   - Execução protegida de MediaPipe Holistic/Pose/FaceMesh/Hands (try/except)
#   - Fusão ponderada de juntas equivalentes (limiar 6% da largura dos ombros)
#   - Ocultação automática de juntas com confiança < 0.5 ou fora do quadro
#   - Troca automática esquerdo/direito na postura de costas
#   - Atribuição pixel -> osso (distância perpendicular 0.6 * largura) +
#     cabeça/cabelo + mãos/pés (1.2 * último osso) + mapas de peso suaves
# Quais partes utilizam:
#   - engine/body_selection.py (Camadas F e G)
#   - app/bridge_cli.py (ação detectar_esqueleto_fusao)
# Bibliotecas utilizadas:
#   - importlib.util, math, os, typing (biblioteca padrão Python)
#   - numpy, cv2, mediapipe, tflite_runtime / ai_edge_litert (opcionais)
# ==============================================================================

import importlib.util
import math
import os
from typing import Any, Dict, List, Optional, Tuple

from engine.body_proportions import MAPA_OSSOS_CORPORAIS_OFICIAIS
from engine.segmentation import _dist_ponto_segmento_2d
from engine.vision_mediapipe import (
    _estimar_largura_segmento,
    detectar_anatomia_local,
)
from models.anatomical_definitions import ARTICULACOES_ANATOMICAS

MAPA_ARTICULACOES_POR_ID = {a.id_ponto: a for a in ARTICULACOES_ANATOMICAS}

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

TEM_TFLITE = (
    importlib.util.find_spec("tflite_runtime") is not None
    or importlib.util.find_spec("ai_edge_litert") is not None
)

# Mapeamento dos 17 pontos do MoveNet SinglePose Thunder para IDs oficiais
MAPA_MOVENET_INDICES: Dict[int, str] = {
    0: "centro_cabeca",
    5: "ombro_esquerdo",
    6: "ombro_direito",
    7: "cotovelo_esquerdo",
    8: "cotovelo_direito",
    9: "punho_esquerdo",
    10: "punho_direito",
    11: "quadril_esquerdo",
    12: "quadril_direito",
    13: "joelho_esquerdo",
    14: "joelho_direito",
    15: "tornozelo_esquerdo",
    16: "tornozelo_direito",
}

PARES_INVERSAO_COSTAS: Tuple[Tuple[str, str], ...] = (
    ("ombro_esquerdo", "ombro_direito"),
    ("cotovelo_esquerdo", "cotovelo_direito"),
    ("punho_esquerdo", "punho_direito"),
    ("quadril_esquerdo", "quadril_direito"),
    ("joelho_esquerdo", "joelho_direito"),
    ("tornozelo_esquerdo", "tornozelo_direito"),
)


def _clamp01(v: float) -> float:
    """
    1. O que é essa função: Limitador numérico simples para o intervalo normalizado [0.0, 1.0].
    2. Para que serve: Evitar coordenadas fora dos limites válidos da fotografia após fusões ou ajustes.
    3. O que ela faz na imagem: Não toca nos pixels; limita escalar float entre 0.0 e 1.0.
    4. Quando é executada: Durante normalização de juntas e caixas anatômicas.
    5. Quais dados recebe: Valor numérico float.
    6. Quais dados devolve: Float limitado entre 0.0 e 1.0.
    7. Quais bibliotecas utiliza: Nenhuma.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Limites inferior 0.0 e superior 1.0.
    10. Quais restrições possui: Assume espaço normalizado de imagem.
    11. O que pode acontecer se for modificada: Coordenadas fora da faixa geram artefatos nos ossos.
    """
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else float(v))


def _junta_no_quadro(x: float, y: float) -> bool:
    """
    1. O que é essa função: Verificador se uma coordenada normalizada pertence ao quadro útil da fotografia.
    2. Para que serve: Identificar juntas cortadas fora da imagem na Camada F.
    3. O que ela faz na imagem: Não toca nos pixels; verifica se x e y estão no intervalo [0.0, 1.0].
    4. Quando é executada: Durante filtragem de visibilidade de juntas na fusão de esqueletos.
    5. Quais dados recebe: Coordenadas x e y normalizadas.
    6. Quais dados devolve: Booleano True se dentro do quadro, False se fora.
    7. Quais bibliotecas utiliza: math.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Fronteiras [0.0..1.0].
    10. Quais restrições possui: Rejeita NaN e infinito.
    11. O que pode acontecer se for modificada: Juntas fora da foto distorcem comprimentos de membros.
    """
    if math.isnan(x) or math.isnan(y) or math.isinf(x) or math.isinf(y):
        return False
    return 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0


def executar_pose_movenet_tflite(
    imagem_rgb: Any,
    raiz_projeto: Optional[str] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor offline do detector MoveNet SinglePose Thunder (.tflite) na CPU local.
    2. Para que serve: Fornecer 17 pontos corporais independentes para fusão de alta robustez com MediaPipe Pose.
    3. O que ela faz na imagem: Não modifica a foto; redimensiona cópia para 256x256, executa TFLite local se peso e runtime existirem e mapeia para os IDs oficiais.
    4. Quando é executada: Na Camada F em perfis equilibrado_cpu / alta_fidelidade_cpu quando movenet_singlepose_thunder.tflite existe.
    5. Quais dados recebe: imagem_rgb (HxWx3) e raiz_projeto opcional.
    6. Quais dados devolve: Dicionário com 'executou', 'juntas', 'bruto_17' e 'motivo'.
    7. Quais bibliotecas utiliza: os, typing, numpy, cv2, tflite_runtime / ai_edge_litert (opcionais).
    8. Quais outras funções chama: _junta_no_quadro, _clamp01.
    9. Quais parâmetros controla: Caminho models/local_ai/movenet_singlepose_thunder.tflite.
    10. Quais restrições possui: Nunca baixa modelos nem simula detecção quando arquivo ou runtime TFLite estão ausentes.
    11. O que pode acontecer se for modificada: Simular keypoints falsos comprometeria a fusão de esqueletos.
    """
    raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    caminho = os.path.join(raiz, "models", "local_ai", "movenet_singlepose_thunder.tflite")
    if not os.path.isfile(caminho):
        return {
            "executou": False,
            "juntas": {},
            "bruto_17": [],
            "motivo": "Peso local movenet_singlepose_thunder.tflite ausente em models/local_ai/.",
        }

    if not TEM_TFLITE or not TEM_NUMPY or np is None:
        return {
            "executou": False,
            "juntas": {},
            "bruto_17": [],
            "motivo": "Runtime TFLite ou NumPy ausente para executar MoveNet Thunder.",
        }

    try:
        if importlib.util.find_spec("tflite_runtime") is not None:
            from tflite_runtime.interpreter import Interpreter  # type: ignore
        else:
            from ai_edge_litert.interpreter import Interpreter  # type: ignore

        interp = Interpreter(model_path=caminho)
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]
        shape_in = in_det["shape"]
        h_in = int(shape_in[1]) if len(shape_in) >= 3 else 256
        w_in = int(shape_in[2]) if len(shape_in) >= 3 else 256

        arr = np.asarray(imagem_rgb, dtype=np.uint8)
        if TEM_OPENCV and cv2 is not None:
            amostra = cv2.resize(arr[:, :, :3], (w_in, h_in), interpolation=cv2.INTER_AREA)
        else:
            ys = np.linspace(0, arr.shape[0] - 1, h_in).astype(np.int32)
            xs = np.linspace(0, arr.shape[1] - 1, w_in).astype(np.int32)
            amostra = arr[np.ix_(ys, xs), :3]

        dtype_in = in_det.get("dtype", np.uint8)
        tensor = amostra.astype(dtype_in)[None, ...]
        interp.set_tensor(in_det["index"], tensor)
        interp.invoke()
        saida = np.asarray(interp.get_tensor(out_det["index"]), dtype=np.float32)
        kps = saida[0, 0] if saida.ndim == 4 else saida.reshape(-1, 3)

        juntas: Dict[str, Dict[str, Any]] = {}
        bruto: List[Dict[str, Any]] = []
        for idx in range(min(17, int(kps.shape[0]))):
            y_val = float(kps[idx, 0])
            x_val = float(kps[idx, 1])
            score = float(kps[idx, 2])
            bruto.append({"indice": idx, "x": x_val, "y": y_val, "confianca": score})
            jid = MAPA_MOVENET_INDICES.get(idx)
            if jid:
                juntas[jid] = {
                    "x": _clamp01(x_val),
                    "y": _clamp01(y_val),
                    "confianca": round(max(0.0, min(1.0, score)), 4),
                    "no_quadro": _junta_no_quadro(x_val, y_val),
                    "origem": "movenet_thunder",
                }

        # Deriva juntas centrais oficiais quando ombros e quadris existem
        if "ombro_esquerdo" in juntas and "ombro_direito" in juntas:
            oe, od = juntas["ombro_esquerdo"], juntas["ombro_direito"]
            conf_o = min(oe["confianca"], od["confianca"])
            juntas["pescoco"] = {
                "x": _clamp01((oe["x"] + od["x"]) * 0.5),
                "y": _clamp01((oe["y"] + od["y"]) * 0.5 - 0.02),
                "confianca": round(conf_o, 4),
                "no_quadro": True,
                "origem": "movenet_thunder",
            }
            if "centro_cabeca" in juntas:
                cc = juntas["centro_cabeca"]
                juntas["base_cabeca"] = {
                    "x": _clamp01((cc["x"] + juntas["pescoco"]["x"]) * 0.5),
                    "y": _clamp01((cc["y"] + juntas["pescoco"]["y"]) * 0.5),
                    "confianca": round(min(cc["confianca"], conf_o), 4),
                    "no_quadro": True,
                    "origem": "movenet_thunder",
                }
        if "quadril_esquerdo" in juntas and "quadril_direito" in juntas:
            qe, qd = juntas["quadril_esquerdo"], juntas["quadril_direito"]
            juntas["pelve"] = {
                "x": _clamp01((qe["x"] + qd["x"]) * 0.5),
                "y": _clamp01((qe["y"] + qd["y"]) * 0.5),
                "confianca": round(min(qe["confianca"], qd["confianca"]), 4),
                "no_quadro": True,
                "origem": "movenet_thunder",
            }
            if "pescoco" in juntas:
                ps = juntas["pescoco"]
                pv = juntas["pelve"]
                c_tr = min(ps["confianca"], pv["confianca"])
                juntas["centro_torax"] = {
                    "x": _clamp01(ps["x"] * 0.72 + pv["x"] * 0.28),
                    "y": _clamp01(ps["y"] * 0.72 + pv["y"] * 0.28),
                    "confianca": round(c_tr, 4),
                    "no_quadro": True,
                    "origem": "movenet_thunder",
                }
                juntas["centro_tronco"] = {
                    "x": _clamp01((ps["x"] + pv["x"]) * 0.5),
                    "y": _clamp01((ps["y"] + pv["y"]) * 0.5),
                    "confianca": round(c_tr, 4),
                    "no_quadro": True,
                    "origem": "movenet_thunder",
                }
                juntas["regiao_abdominal"] = {
                    "x": _clamp01(ps["x"] * 0.28 + pv["x"] * 0.72),
                    "y": _clamp01(ps["y"] * 0.28 + pv["y"] * 0.72),
                    "confianca": round(c_tr, 4),
                    "no_quadro": True,
                    "origem": "movenet_thunder",
                }

        return {
            "executou": True,
            "juntas": juntas,
            "bruto_17": bruto,
            "motivo": "MoveNet SinglePose Thunder executado localmente em CPU.",
        }
    except Exception as erro:
        return {
            "executou": False,
            "juntas": {},
            "bruto_17": [],
            "motivo": f"Falha ao executar MoveNet Thunder: {erro}",
        }


def detectar_vista_costas(
    juntas_mapa: Dict[str, Dict[str, Any]],
    postura_dica: Optional[str] = None,
) -> bool:
    """
    1. O que é essa função: Detector de orientação dorsal ('costas') para corrigir inversão anatômica esquerdo/direito.
    2. Para que serve: Evitar que braço esquerdo e direito fiquem trocados quando a fotografia mostra a pessoa de costas.
    3. O que ela faz na imagem: Não toca nos pixels; compara posição X dos ombros/quadris ou orientação declarada/detectada pelo MediaPipe.
    4. Quando é executada: Na Camada F imediatamente após a fusão inicial de juntas.
    5. Quais dados recebe: juntas_mapa (dict por id_ponto) e postura_dica opcional.
    6. Quais dados devolve: Booleano True se pessoa estiver de costas, False caso contrário.
    7. Quais bibliotecas utiliza: typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Limiar geométrico entre ombro_esquerdo.x e ombro_direito.x.
    10. Quais restrições possui: Na posição anatômica de frente voltada à câmera, ombro esquerdo fica à direita na tela (x maior); de costas fica à esquerda (x menor).
    11. O que pode acontecer se for modificada: Lados esquerdo e direito ficam espelhados em fotos de costas.
    """
    if postura_dica and str(postura_dica).strip().lower() == "costas":
        return True

    oe = juntas_mapa.get("ombro_esquerdo")
    od = juntas_mapa.get("ombro_direito")
    if oe and od and oe.get("visivel", True) and od.get("visivel", True):
        # Na foto frontal padrão, ombro esquerdo anatômico está à direita da imagem (x_esquerdo > x_direito).
        # Se estiver significativamente à esquerda (x_esquerdo < x_direito - 0.03), trata-se de vista de costas (ou inversão lateral).
        if float(oe["x"]) < float(od["x"]) - 0.03:
            return True

    return False


def fundir_juntas_esqueleto(
    juntas_mediapipe: Dict[str, Dict[str, Any]],
    juntas_movenet: Dict[str, Dict[str, Any]],
    postura_dica: Optional[str] = None,
    limiar_confianca: float = 0.5,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Fundidor matemático de esqueletos equivalentes entre MediaPipe Pose/Holistic e MoveNet Thunder.
    2. Para que serve: Reduzir ruído de junta única combinando predições concordantes e sinalizando divergências com baixa_confianca.
    3. O que ela faz na imagem: Não altera pixels; calcula largura dos ombros, funde pares próximos (< 0.06 * ombros) por média ponderada ou elege o mais confiável.
    4. Quando é executada: Camada F após rodar os detectores disponíveis.
    5. Quais dados recebe: juntas_mediapipe, juntas_movenet, postura_dica opcional e limiar_confianca (0.5).
    6. Quais dados devolve: Dicionário com 'juntas_lista', 'juntas_mapa', 'vista_costas', 'largura_ombros' e 'juntas_divergentes'.
    7. Quais bibliotecas utiliza: math, typing.
    8. Quais outras funções chama: detectar_vista_costas, _junta_no_quadro, _clamp01.
    9. Quais parâmetros controla: Limiar 6% da largura dos ombros e corte de visibilidade (conf < 0.5 ou fora do quadro).
    10. Quais restrições possui: Juntas invisíveis recebem visivel=False e excluido=True para jamais deformar ossos ligados a elas.
    11. O que pode acontecer se for modificada: Juntas de baixa confiança invisíveis poderiam puxar membros inteiros para bordas da imagem.
    """
    mp_map = juntas_mediapipe or {}
    mn_map = juntas_movenet or {}

    # Estima largura dos ombros para normalizar limiar de divergência (6%)
    oe_ref = mp_map.get("ombro_esquerdo") or mn_map.get("ombro_esquerdo")
    od_ref = mp_map.get("ombro_direito") or mn_map.get("ombro_direito")
    if oe_ref and od_ref:
        largura_ombros = max(0.08, math.hypot(float(oe_ref["x"]) - float(od_ref["x"]), float(oe_ref["y"]) - float(od_ref["y"])))
    else:
        largura_ombros = 0.22

    limiar_dist = 0.06 * largura_ombros
    todos_ids = list(dict.fromkeys(list(MAPA_ARTICULACOES_POR_ID.keys()) + list(mp_map.keys()) + list(mn_map.keys())))

    juntas_mapa: Dict[str, Dict[str, Any]] = {}
    juntas_divergentes: List[str] = []

    for jid in todos_ids:
        a = mp_map.get(jid)
        b = mn_map.get(jid)
        if a is None and b is None:
            continue

        baixa_conf = False
        if a is not None and b is not None:
            ax, ay, ac = float(a.get("x", 0.5)), float(a.get("y", 0.5)), float(a.get("confianca", 0.0))
            bx, by, bc = float(b.get("x", 0.5)), float(b.get("y", 0.5)), float(b.get("confianca", 0.0))
            dist = math.hypot(ax - bx, ay - by)
            if dist <= limiar_dist:
                soma_c = max(1e-5, ac + bc)
                fx = (ax * ac + bx * bc) / soma_c
                fy = (ay * ac + by * bc) / soma_c
                fc = (ac + bc) * 0.5
                origem = "fusao_mediapipe_movenet"
            else:
                if ac >= bc:
                    fx, fy, fc = ax, ay, ac
                    origem = str(a.get("origem", "mediapipe"))
                else:
                    fx, fy, fc = bx, by, bc
                    origem = str(b.get("origem", "movenet_thunder"))
                baixa_conf = True
                juntas_divergentes.append(jid)
        else:
            ref = a if a is not None else b
            assert ref is not None
            fx = float(ref.get("x", 0.5))
            fy = float(ref.get("y", 0.5))
            fc = float(ref.get("confianca", 0.0))
            origem = str(ref.get("origem", "mediapipe" if a is not None else "movenet_thunder"))

        no_quadro = _junta_no_quadro(fx, fy) and bool((a or b or {}).get("no_quadro", True))
        visivel = (fc >= float(limiar_confianca)) and no_quadro
        if fc < float(limiar_confianca):
            baixa_conf = True

        definicao = MAPA_ARTICULACOES_POR_ID.get(jid)
        juntas_mapa[jid] = {
            "id_ponto": jid,
            "nome_exibicao": definicao.nome_exibicao if definicao else jid,
            "lado": definicao.lado if definicao else "centro",
            "regiao_associada": definicao.regiao_associada if definicao else jid,
            "x": round(_clamp01(fx), 4),
            "y": round(_clamp01(fy), 4),
            "confianca": round(max(0.0, min(1.0, fc)), 4),
            "visivel": visivel,
            "excluido": not visivel,
            "bloqueado": False,
            "baixa_confianca": baixa_conf,
            "origem": origem,
        }

    # Verifica se está de costas e realiza troca esquerdo <-> direito quando necessário
    eh_costas = detectar_vista_costas(juntas_mapa, postura_dica=postura_dica)
    if eh_costas:
        for id_e, id_d in PARES_INVERSAO_COSTAS:
            je = juntas_mapa.get(id_e)
            jd = juntas_mapa.get(id_d)
            if je and jd:
                # Troca apenas quando a ordem na imagem ainda não estiver corrigida (x_e < x_d implica lados invertidos em relação ao padrão do sistema)
                # Em nosso sistema, se a pessoa está de costas e x_e < x_d, o braço esquerdo anatômico do usuário está realmente à esquerda da foto,
                # porém se o detector rotulou como frontal (x_e > x_d), invertendo garante que esquerda/direita acompanhem a postura dorsal.
                if float(je["x"]) > float(jd["x"]):
                    for campo in ("x", "y", "confianca", "visivel", "excluido", "baixa_confianca", "origem"):
                        je[campo], jd[campo] = jd[campo], je[campo]

    # Recalcula largura final dos ombros pós-correção
    oe_f = juntas_mapa.get("ombro_esquerdo")
    od_f = juntas_mapa.get("ombro_direito")
    if oe_f and od_f:
        largura_ombros = max(0.08, math.hypot(float(oe_f["x"]) - float(od_f["x"]), float(oe_f["y"]) - float(od_f["y"])))

    juntas_lista = list(juntas_mapa.values())
    return {
        "juntas_lista": juntas_lista,
        "juntas_mapa": juntas_mapa,
        "vista_costas": eh_costas,
        "largura_ombros": round(largura_ombros, 4),
        "juntas_divergentes": juntas_divergentes,
    }


def _derivar_ossos_oficiais_ativos(juntas_mapa: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    1. O que é essa função: Construtor dos segmentos ósseos ativos a partir de MAPA_OSSOS_CORPORAIS_OFICIAIS e juntas visíveis.
    2. Para que serve: Definir os eixos reais [A, B] usados tanto no editor visual quanto na atribuição pixel->osso da Camada G.
    3. O que ela faz na imagem: Não toca nos pixels; gera cada segmento apenas quando ambas as juntas A e B estão visíveis (visivel=True).
    4. Quando é executada: Ao final da Camada F e antes da Camada G.
    5. Quais dados recebe: juntas_mapa indexado por id_ponto.
    6. Quais dados devolve: Lista de ossos ativos com id_regiao, junta_a, junta_b, coords normalizadas e comprimento_norm.
    7. Quais bibliotecas utiliza: math, typing e engine.body_proportions.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Conexões oficiais de MAPA_OSSOS_CORPORAIS_OFICIAIS.
    10. Quais restrições possui: Ossos ligados a junta com visivel=False ou excluido=True são omitidos da lista.
    11. O que pode acontecer se for modificada: Desalinhar os ossos quebra a proporção local dos membros.
    """
    ossos: List[Dict[str, Any]] = []
    for regiao_id, spec in MAPA_OSSOS_CORPORAIS_OFICIAIS.items():
        ja_id = str(spec["junta_a"])
        jb_id = str(spec["junta_b"])
        ja = juntas_mapa.get(ja_id)
        jb = juntas_mapa.get(jb_id)
        if not ja or not jb:
            continue
        if not ja.get("visivel", True) or ja.get("excluido", False):
            continue
        if not jb.get("visivel", True) or jb.get("excluido", False):
            continue
        comp = math.hypot(float(jb["x"]) - float(ja["x"]), float(jb["y"]) - float(ja["y"]))
        ossos.append(
            {
                "id_regiao": regiao_id,
                "junta_a": ja_id,
                "junta_b": jb_id,
                "ax": float(ja["x"]),
                "ay": float(ja["y"]),
                "bx": float(jb["x"]),
                "by": float(jb["y"]),
                "comprimento_norm": round(comp, 4),
            }
        )
    return ossos


def _juntas_fallback_silhueta(mascara_corporal: Any) -> Dict[str, Dict[str, Any]]:
    """
    1. O que é essa função: Estimador geométrico honesto de âncoras corporais quando nenhum modelo neural de pose executou.
    2. Para que serve: Evitar falha total em dispositivos sem MediaPipe nem MoveNet, gerando eixos básicos da silhueta marcados como baixa confiança.
    3. O que ela faz na imagem: Não toca nos pixels RGB; calcula caixa delimitadora da silhueta e estima centros proporcionais.
    4. Quando é executada: Apenas como fallback na Camada F quando MediaPipe Pose e MoveNet falham ou estão ausentes.
    5. Quais dados recebe: mascara_corporal (2D [0..1]).
    6. Quais dados devolve: Mapa de juntas com origem='fallback_silhueta' e confiança <= 0.55.
    7. Quais bibliotecas utiliza: numpy (opcional), typing.
    8. Quais outras funções chama: _clamp01.
    9. Quais parâmetros controla: Proporções canônicas dentro da caixa envolvente da silhueta.
    10. Quais restrições possui: Nunca afirma ser resultado de MediaPipe ou MoveNet.
    11. O que pode acontecer se for modificada: Sem este fallback, Camada G não teria ossos quando rodam apenas OpenCV/NumPy.
    """
    if mascara_corporal is None:
        return {}

    if TEM_NUMPY and np is not None and hasattr(mascara_corporal, "shape"):
        arr = np.asarray(mascara_corporal, dtype=np.float32)
        ys, xs = np.where(arr >= 0.5)
        if len(xs) == 0:
            return {}
        h, w = int(arr.shape[0]), int(arr.shape[1])
        x_min = float(np.min(xs)) / max(1.0, float(w - 1))
        x_max = float(np.max(xs)) / max(1.0, float(w - 1))
        y_min = float(np.min(ys)) / max(1.0, float(h - 1))
        y_max = float(np.max(ys)) / max(1.0, float(h - 1))
    elif isinstance(mascara_corporal, list) and len(mascara_corporal) > 0:
        h = len(mascara_corporal)
        w = len(mascara_corporal[0]) if h > 0 else 1
        xs_l: List[int] = []
        ys_l: List[int] = []
        for y in range(h):
            for x in range(w):
                if float(mascara_corporal[y][x]) >= 0.5:
                    xs_l.append(x)
                    ys_l.append(y)
        if not xs_l:
            return {}
        x_min = min(xs_l) / max(1.0, float(w - 1))
        x_max = max(xs_l) / max(1.0, float(w - 1))
        y_min = min(ys_l) / max(1.0, float(h - 1))
        y_max = max(ys_l) / max(1.0, float(h - 1))
    else:
        return {}

    cx = (x_min + x_max) * 0.5
    bw = max(0.12, x_max - x_min)
    bh = max(0.20, y_max - y_min)

    def _pt(jid: str, rx: float, ry: float, conf: float = 0.52) -> Dict[str, Any]:
        return {
            "x": _clamp01(cx + rx * bw),
            "y": _clamp01(y_min + ry * bh),
            "confianca": conf,
            "no_quadro": True,
            "origem": "fallback_silhueta",
        }

    return {
        "centro_cabeca": _pt("centro_cabeca", 0.0, 0.08),
        "base_cabeca": _pt("base_cabeca", 0.0, 0.14),
        "pescoco": _pt("pescoco", 0.0, 0.19),
        "ombro_esquerdo": _pt("ombro_esquerdo", 0.24, 0.23),
        "ombro_direito": _pt("ombro_direito", -0.24, 0.23),
        "cotovelo_esquerdo": _pt("cotovelo_esquerdo", 0.30, 0.38),
        "cotovelo_direito": _pt("cotovelo_direito", -0.30, 0.38),
        "punho_esquerdo": _pt("punho_esquerdo", 0.33, 0.52),
        "punho_direito": _pt("punho_direito", -0.33, 0.52),
        "centro_torax": _pt("centro_torax", 0.0, 0.29),
        "centro_tronco": _pt("centro_tronco", 0.0, 0.37),
        "regiao_abdominal": _pt("regiao_abdominal", 0.0, 0.45),
        "pelve": _pt("pelve", 0.0, 0.52),
        "quadril_esquerdo": _pt("quadril_esquerdo", 0.14, 0.53),
        "quadril_direito": _pt("quadril_direito", -0.14, 0.53),
        "joelho_esquerdo": _pt("joelho_esquerdo", 0.12, 0.74),
        "joelho_direito": _pt("joelho_direito", -0.12, 0.74),
        "tornozelo_esquerdo": _pt("tornozelo_esquerdo", 0.12, 0.94),
        "tornozelo_direito": _pt("tornozelo_direito", -0.12, 0.94),
    }


def executar_camada_f_esqueleto(
    imagem_rgb: Any,
    mascara_corporal: Any = None,
    perfil_cpu_id: str = "equilibrado_cpu",
    postura_dica: Optional[str] = None,
    raiz_projeto: Optional[str] = None,
    analise_mediapipe_existente: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Orquestrador da Camada F que executa MediaPipe + MoveNet (quando disponíveis), funde juntas e gera ossos oficiais.
    2. Para que serve: Produzir esqueleto completo unificado com detecção de vista de costas, mãos, malha facial e ossos ativos.
    3. O que ela faz na imagem: Não altera os pixels da foto; coleta juntas de MediaPipe e MoveNet, funde pares equivalentes e filtra pontos invisíveis.
    4. Quando é executada: Camada F de selecionar_corpo_automatico e no endpoint POST /api/body-selection/skeleton.
    5. Quais dados recebe: imagem_rgb, mascara_corporal opcional, perfil_cpu_id, postura_dica, raiz_projeto e analise_mediapipe_existente.
    6. Quais dados devolve: Dicionário completo com juntas, ossos ativos, pontos faciais, mãos, postura e registro honesto de execução.
    7. Quais bibliotecas utiliza: typing, engine.vision_mediapipe, engine.body_proportions.
    8. Quais outras funções chama: detectar_anatomia_local, executar_pose_movenet_tflite, fundir_juntas_esqueleto, _derivar_ossos_oficiais_ativos, _juntas_fallback_silhueta.
    9. Quais parâmetros controla: Pulo de MoveNet no perfil rapido_cpu e limiar de confiança 0.5.
    10. Quais restrições possui: Nunca trava se mp.solutions faltar nem finge execução de MoveNet sem arquivo .tflite.
    11. O que pode acontecer se for modificada: Quebrar a propagação de visivel=False ativa deformação em membros ocultos.
    """
    ana_mp = analise_mediapipe_existente
    if ana_mp is None:
        try:
            ana_mp = detectar_anatomia_local(imagem_rgb, incluir_segmentacao_corporal=False)
        except Exception as erro_mp:
            ana_mp = {"detectado": False, "mediapipe_ativo": False, "motivo": str(erro_mp)}

    juntas_mp: Dict[str, Dict[str, Any]] = {}
    for jid, dados in (ana_mp.get("articulacoes_sugeridas") or {}).items():
        if isinstance(dados, dict) and "x" in dados and "y" in dados:
            juntas_mp[str(jid)] = {
                "x": float(dados["x"]),
                "y": float(dados["y"]),
                "confianca": float(dados.get("confianca", 0.0)),
                "no_quadro": _junta_no_quadro(float(dados["x"]), float(dados["y"])),
                "origem": str(ana_mp.get("metodo_principal", "mediapipe")),
            }

    if perfil_cpu_id == "rapido_cpu":
        res_mn = {
            "executou": False,
            "juntas": {},
            "bruto_17": [],
            "motivo": "MoveNet Thunder pulado no perfil rapido_cpu para economizar CPU/RAM.",
        }
    else:
        res_mn = executar_pose_movenet_tflite(imagem_rgb, raiz_projeto=raiz_projeto)

    usou_fallback_silhueta = False
    postura_efetiva = postura_dica or ana_mp.get("postura_sugerida")
    if not juntas_mp and not res_mn.get("juntas"):
        juntas_fb = _juntas_fallback_silhueta(mascara_corporal)
        if juntas_fb:
            juntas_mp = juntas_fb
            usou_fallback_silhueta = True

    fusao = fundir_juntas_esqueleto(
        juntas_mediapipe=juntas_mp,
        juntas_movenet=res_mn.get("juntas") or {},
        postura_dica=postura_efetiva,
        limiar_confianca=0.5,
    )
    ossos_ativos = _derivar_ossos_oficiais_ativos(fusao["juntas_mapa"])

    pontos_faciais = ana_mp.get("pontos_faciais") or {}
    maos_detectadas = int(ana_mp.get("maos_detectadas", 0) or 0)

    return {
        "juntas": fusao["juntas_lista"],
        "juntas_mapa": fusao["juntas_mapa"],
        "ossos_ativos": ossos_ativos,
        "vista_costas": fusao["vista_costas"],
        "largura_ombros": fusao["largura_ombros"],
        "juntas_divergentes": fusao["juntas_divergentes"],
        "pontos_faciais": pontos_faciais,
        "maos_detectadas": maos_detectadas,
        "postura_sugerida": "costas" if fusao["vista_costas"] else str(postura_efetiva or "frente"),
        "executou_mediapipe": bool(ana_mp.get("pose_detectada") or ana_mp.get("mediapipe_ativo") and len(ana_mp.get("articulacoes_sugeridas") or {}) > 0),
        "executou_movenet": bool(res_mn.get("executou")),
        "usou_fallback_silhueta": usou_fallback_silhueta,
        "motivo_mediapipe": str(ana_mp.get("motivo", "MediaPipe Holistic/Pose executado.")),
        "motivo_movenet": str(res_mn.get("motivo", "")),
    }


def atribuir_pixels_a_ossos(
    mascara_corporal: Any,
    juntas: Any,
    largura: int,
    altura: int,
    mapa_classes_b2: Any = None,
    pontos_faciais_478: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor da Camada G que atribui cada pixel do corpo ao osso ou extremidade anatômica correspondente.
    2. Para que serve: Gerar mapas de peso suaves por região corporal compatíveis com construir_mapa_peso_mascaras para deformações precisas sem invadir membros vizinhos.
    3. O que ela faz na imagem: Não altera os pixels RGB; calcula distância perpendicular de cada pixel ativo ao segmento [A,B], atribui cabeça/cabelo e mãos/pés, e suaviza bordas com filtro Gaussiano 5 px.
    4. Quando é executada: Camada G de selecionar_corpo_automatico e após edição manual de juntas/partes.
    5. Quais dados recebe: mascara_corporal [0..1], juntas (lista ou mapa), largura, altura, mapa_classes_b2 opcional e pontos_faciais_478 opcionais.
    6. Quais dados devolve: Dicionário com 'mapas_partes' ({id_regiao: matriz [0..1]}), 'partes_resumo', 'ossos_ativos', 'total_pixels_corpo' e 'metodo'.
    7. Quais bibliotecas utiliza: math, typing, numpy (opcional), cv2 (opcional), engine.segmentation, engine.vision_mediapipe.
    8. Quais outras funções chama: _dist_ponto_segmento_2d, _estimar_largura_segmento, _derivar_ossos_oficiais_ativos.
    9. Quais parâmetros controla: Limite 0.6 * largura estimada do membro, extensão 1.2 * último osso para mãos/pés e suavização Gaussiana 5 px.
    10. Quais restrições possui: Nunca atribui pixels fora da máscara corporal final (peso zero no fundo).
    11. O que pode acontecer se for modificada: Misturar braço com tronco faz alongar o braço puxar a camisa ou tórax.
    """
    w = max(1, int(largura))
    h = max(1, int(altura))

    # Normaliza juntas para dicionário por id_ponto respeitando visivel/excluido
    juntas_mapa: Dict[str, Dict[str, Any]] = {}
    if isinstance(juntas, dict):
        for k, v in juntas.items():
            if isinstance(v, dict):
                juntas_mapa[str(k)] = dict(v)
    elif isinstance(juntas, list):
        for j in juntas:
            if isinstance(j, dict) and j.get("id_ponto"):
                juntas_mapa[str(j["id_ponto"])] = dict(j)

    ossos_ativos = _derivar_ossos_oficiais_ativos(juntas_mapa)

    # Lista de regiões principais para atribuição exclusiva por pixel
    regioes_segmentos: List[Tuple[str, str, str, float]] = [
        ("cabeca", "base_cabeca", "centro_cabeca", 0.14),
        ("pescoco", "pescoco", "base_cabeca", 0.08),
        ("tronco", "centro_torax", "pelve", 0.22),
        ("braco_esquerdo", "ombro_esquerdo", "cotovelo_esquerdo", 0.075),
        ("braco_direito", "ombro_direito", "cotovelo_direito", 0.075),
        ("antebraco_esquerdo", "cotovelo_esquerdo", "punho_esquerdo", 0.065),
        ("antebraco_direito", "cotovelo_direito", "punho_direito", 0.065),
        ("coxa_esquerda", "quadril_esquerdo", "joelho_esquerdo", 0.11),
        ("coxa_direita", "quadril_direito", "joelho_direito", 0.11),
        ("perna_esquerda", "joelho_esquerdo", "tornozelo_esquerdo", 0.085),
        ("perna_direita", "joelho_direito", "tornozelo_direito", 0.085),
    ]

    segmentos_ativos: List[Dict[str, Any]] = []
    for rid, ja_id, jb_id, larg_padrao in regioes_segmentos:
        ja = juntas_mapa.get(ja_id)
        jb = juntas_mapa.get(jb_id)
        if not ja or not jb:
            continue
        if not ja.get("visivel", True) or ja.get("excluido", False):
            continue
        if not jb.get("visivel", True) or jb.get("excluido", False):
            continue
        ax, ay = float(ja["x"]) * w, float(ja["y"]) * h
        bx, by = float(jb["x"]) * w, float(jb["y"]) * h
        larg_px = max(6.0, larg_padrao * min(w, h))
        if mascara_corporal is not None and TEM_NUMPY and np is not None and hasattr(mascara_corporal, "shape"):
            try:
                est = _estimar_largura_segmento(
                    (float(ja["x"]), float(ja["y"])),
                    (float(jb["x"]), float(jb["y"])),
                    (mascara_corporal >= 0.5).astype(np.uint8),
                    w,
                    h,
                    largura_fallback=larg_padrao,
                )
                larg_px = max(6.0, float(est) * min(w, h))
            except Exception:
                pass
        segmentos_ativos.append(
            {
                "id_regiao": rid,
                "ax": ax,
                "ay": ay,
                "bx": bx,
                "by": by,
                "raio_max": max(6.0, 0.6 * larg_px),
                "comprimento": max(4.0, math.hypot(bx - ax, by - ay)),
            }
        )

    # Regiões extremas: mãos e pés até 1.2 * comprimento do último osso
    extremidades: List[Tuple[str, str, str]] = [
        ("mao_esquerda", "cotovelo_esquerdo", "punho_esquerdo"),
        ("mao_direita", "cotovelo_direito", "punho_direito"),
        ("pe_esquerdo", "joelho_esquerdo", "tornozelo_esquerdo"),
        ("pe_direito", "joelho_direito", "tornozelo_direito"),
    ]
    extremidades_ativas: List[Dict[str, Any]] = []
    for rid_ext, j_ant_id, j_ponta_id in extremidades:
        ja = juntas_mapa.get(j_ant_id)
        jb = juntas_mapa.get(j_ponta_id)
        if not ja or not jb:
            continue
        if not ja.get("visivel", True) or ja.get("excluido", False):
            continue
        if not jb.get("visivel", True) or jb.get("excluido", False):
            continue
        ax, ay = float(ja["x"]) * w, float(ja["y"]) * h
        bx, by = float(jb["x"]) * w, float(jb["y"]) * h
        comp = max(6.0, math.hypot(bx - ax, by - ay))
        ux, uy = (bx - ax) / comp, (by - ay) / comp
        extremidades_ativas.append(
            {
                "id_regiao": rid_ext,
                "px": bx,
                "py": by,
                "ux": ux,
                "uy": uy,
                "alcance_max": 1.2 * comp,
            }
        )

    # Caminho vetorizado rápido em NumPy
    if TEM_NUMPY and np is not None:
        mask_arr = np.asarray(mascara_corporal, dtype=np.float32)
        if mask_arr.ndim > 2:
            mask_arr = mask_arr[:, :, 0]
        if mask_arr.shape != (h, w):
            if TEM_OPENCV and cv2 is not None:
                mask_arr = cv2.resize(mask_arr, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                ys = np.linspace(0, mask_arr.shape[0] - 1, h).astype(np.int32)
                xs = np.linspace(0, mask_arr.shape[1] - 1, w).astype(np.int32)
                mask_arr = mask_arr[np.ix_(ys, xs)]

        fg = mask_arr >= 0.5
        total_fg = int(np.sum(fg))
        if total_fg == 0 or not segmentos_ativos:
            return {
                "mapas_partes": {"mascara_corporal": np.clip(mask_arr, 0.0, 1.0)},
                "partes_resumo": {},
                "ossos_ativos": ossos_ativos,
                "total_pixels_corpo": total_fg,
                "metodo": "sem_ossos_ativos",
            }

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rotulos = np.full((h, w), -1, dtype=np.int32)
        melhor_dist = np.full((h, w), 1e9, dtype=np.float32)
        nomes_regioes: List[str] = [s["id_regiao"] for s in segmentos_ativos]

        for idx, seg in enumerate(segmentos_ativos):
            ax, ay, bx, by = seg["ax"], seg["ay"], seg["bx"], seg["by"]
            abx, aby = bx - ax, by - ay
            ab2 = max(1e-5, abx * abx + aby * aby)
            t = np.clip(((xx - ax) * abx + (yy - ay) * aby) / ab2, 0.0, 1.0)
            px_p = ax + t * abx
            py_p = ay + t * aby
            dist = np.hypot(xx - px_p, yy - py_p)
            dist_norm = dist / max(1.0, seg["raio_max"])
            elegivel = fg & (dist <= seg["raio_max"] * 1.65) & (dist_norm < melhor_dist)
            melhor_dist[elegivel] = dist_norm[elegivel]
            rotulos[elegivel] = idx

        # Atribui extremidades (mãos e pés) além do punho/tornozelo
        for ext in extremidades_ativas:
            idx_ext = len(nomes_regioes)
            nomes_regioes.append(ext["id_regiao"])
            dx = xx - ext["px"]
            dy = yy - ext["py"]
            proj = dx * ext["ux"] + dy * ext["uy"]
            dist_p = np.hypot(dx, dy)
            eleg_ext = fg & (proj >= -4.0) & (dist_p <= ext["alcance_max"])
            rotulos[eleg_ext] = idx_ext

        # Refino de cabeça com contorno facial 478 + classe cabelo (B2 classe 1)
        if "cabeca" in nomes_regioes:
            idx_cab = nomes_regioes.index("cabeca")
            if pontos_faciais_478 and len(pontos_faciais_478) >= 10:
                xs_f = [float(p[0]) * w for p in pontos_faciais_478]
                ys_f = [float(p[1]) * h for p in pontos_faciais_478]
                fx0, fx1 = min(xs_f), max(xs_f)
                fy0, fy1 = min(ys_f), max(ys_f)
                fh = max(8.0, fy1 - fy0)
                fy0_exp = fy0 - 0.20 * fh
                in_face = fg & (xx >= fx0 - 0.1 * fh) & (xx <= fx1 + 0.1 * fh) & (yy >= fy0_exp) & (yy <= fy1 + 0.05 * fh)
                rotulos[in_face] = idx_cab
            if mapa_classes_b2 is not None:
                cls_arr = np.asarray(mapa_classes_b2)
                if cls_arr.shape != (h, w):
                    if TEM_OPENCV and cv2 is not None:
                        cls_arr = cv2.resize(cls_arr.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
                    else:
                        ys_c = np.linspace(0, cls_arr.shape[0] - 1, h).astype(np.int32)
                        xs_c = np.linspace(0, cls_arr.shape[1] - 1, w).astype(np.int32)
                        cls_arr = cls_arr[np.ix_(ys_c, xs_c)]
                if "cabelo" not in nomes_regioes:
                    idx_hair = len(nomes_regioes)
                    nomes_regioes.append("cabelo")
                else:
                    idx_hair = nomes_regioes.index("cabelo")
                rotulos[fg & (cls_arr == 1)] = idx_hair

        # Pixels residuais dentro da máscara vão para a região mais próxima (sem limite rígido)
        faltando = fg & (rotulos < 0)
        if np.any(faltando):
            for idx, seg in enumerate(segmentos_ativos):
                ax, ay, bx, by = seg["ax"], seg["ay"], seg["bx"], seg["by"]
                abx, aby = bx - ax, by - ay
                ab2 = max(1e-5, abx * abx + aby * aby)
                t = np.clip(((xx - ax) * abx + (yy - ay) * aby) / ab2, 0.0, 1.0)
                dist = np.hypot(xx - (ax + t * abx), yy - (ay + t * aby))
                melhor_res = faltando & (dist < melhor_dist)
                melhor_dist[melhor_res] = dist[melhor_res]
                rotulos[melhor_res] = idx

        mapas_partes: Dict[str, Any] = {}
        partes_resumo: Dict[str, Any] = {}
        for idx, rid in enumerate(nomes_regioes):
            bin_reg = (rotulos == idx).astype(np.float32)
            cnt = int(np.sum(bin_reg > 0.5))
            if cnt == 0:
                continue
            if TEM_OPENCV and cv2 is not None:
                suave = cv2.GaussianBlur(bin_reg, (5, 5), 0) * np.clip(mask_arr, 0.0, 1.0)
            else:
                suave = bin_reg * np.clip(mask_arr, 0.0, 1.0)
            mapas_partes[rid] = np.clip(suave, 0.0, 1.0).astype(np.float32)
            ys_r, xs_r = np.where(bin_reg > 0.5)
            partes_resumo[rid] = {
                "area_px": cnt,
                "fracao_corpo": round(cnt / max(1, total_fg), 4),
                "caixa_norm": {
                    "x_min": round(float(np.min(xs_r)) / max(1.0, float(w - 1)), 4),
                    "y_min": round(float(np.min(ys_r)) / max(1.0, float(h - 1)), 4),
                    "x_max": round(float(np.max(xs_r)) / max(1.0, float(w - 1)), 4),
                    "y_max": round(float(np.max(ys_r)) / max(1.0, float(h - 1)), 4),
                },
            }

        return {
            "mapas_partes": mapas_partes,
            "partes_resumo": partes_resumo,
            "ossos_ativos": ossos_ativos,
            "total_pixels_corpo": total_fg,
            "metodo": "numpy_distancia_perpendicular_gauss5",
        }

    # Fallback Python puro (quando NumPy está ausente)
    mask_l = mascara_corporal if isinstance(mascara_corporal, list) else [[0.0]]
    mh = len(mask_l)
    mw = len(mask_l[0]) if mh > 0 else 1
    rotulos_p: List[List[int]] = [[-1] * mw for _ in range(mh)]
    contagens: Dict[str, int] = {}
    caixas: Dict[str, List[int]] = {}
    total_fg_p = 0

    for y in range(mh):
        for x in range(mw):
            if float(mask_l[y][x]) < 0.5:
                continue
            total_fg_p += 1
            px_s = x * (w / max(1, mw))
            py_s = y * (h / max(1, mh))
            melhor_i = -1
            melhor_val = 1e9
            for idx, seg in enumerate(segmentos_ativos):
                d = _dist_ponto_segmento_2d(px_s, py_s, seg["ax"], seg["ay"], seg["bx"], seg["by"])
                d_norm = d / max(1.0, seg["raio_max"])
                if d_norm < melhor_val:
                    melhor_val = d_norm
                    melhor_i = idx
            if melhor_i >= 0:
                rotulos_p[y][x] = melhor_i
                rid = segmentos_ativos[melhor_i]["id_regiao"]
                contagens[rid] = contagens.get(rid, 0) + 1
                bx_c = caixas.get(rid)
                if bx_c is None:
                    caixas[rid] = [x, y, x, y]
                else:
                    bx_c[0] = min(bx_c[0], x)
                    bx_c[1] = min(bx_c[1], y)
                    bx_c[2] = max(bx_c[2], x)
                    bx_c[3] = max(bx_c[3], y)

    mapas_p: Dict[str, List[List[float]]] = {}
    resumo_p: Dict[str, Any] = {}
    for idx, seg in enumerate(segmentos_ativos):
        rid = seg["id_regiao"]
        cnt = contagens.get(rid, 0)
        if cnt == 0:
            continue
        mapas_p[rid] = [[1.0 if rotulos_p[y][x] == idx else 0.0 for x in range(mw)] for y in range(mh)]
        b_c = caixas[rid]
        resumo_p[rid] = {
            "area_px": cnt,
            "fracao_corpo": round(cnt / max(1, total_fg_p), 4),
            "caixa_norm": {
                "x_min": round(b_c[0] / max(1.0, float(mw - 1)), 4),
                "y_min": round(b_c[1] / max(1.0, float(mh - 1)), 4),
                "x_max": round(b_c[2] / max(1.0, float(mw - 1)), 4),
                "y_max": round(b_c[3] / max(1.0, float(mh - 1)), 4),
            },
        }

    return {
        "mapas_partes": mapas_p,
        "partes_resumo": resumo_p,
        "ossos_ativos": ossos_ativos,
        "total_pixels_corpo": total_fg_p,
        "metodo": "python_puro_distancia_perpendicular",
    }
