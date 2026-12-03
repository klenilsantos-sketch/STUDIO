# ==============================================================================
# Nome do arquivo: body_proportions.py
# Caminho: /engine/body_proportions.py
# Finalidade: Motor de Proporções Corporais articulado por ossos do STUDIO ANDROID CPU.
#             Executa ajustes proporcionais independentes e coerentes em tronco,
#             ombros, braços, antebraços, mãos, pelve, quadris, coxas, joelhos,
#             pernas, tornozelos e pés no sistema de coordenadas local de cada
#             segmento ósseo (Junta A -> Junta B), isolando fundo/cenário e
#             suavizando transições entre articulações vizinhas.
# O que ele controla:
#   - Mapeamento oficial de segmentos ósseos (Junta A -> Junta B)
#   - Sistema de coordenadas local alinhado ao osso (eixo longitudinal + transversal)
#   - Isolamento pessoa vs fundo (contorno MediaPipe + borda cromática local)
#   - Continuidade multi-articular e proteção de roupas rígidas
#   - Limites de deformação de segurança centralizados e áreas bloqueadas
# Quais partes utilizam: engine/age_engine.py, engine/age_model.py, Central, Testes.
# Quais arquivos chama: engine/age_model.py, engine/segmentation.py, models/anatomical_definitions.py.
# Bibliotecas utilizadas: math, time, typing, numpy, opencv (cv2), scipy.
# ==============================================================================

import math
import time
from typing import Any, Dict, List, Optional, Tuple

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
    from scipy import ndimage as sp_ndimage  # type: ignore
    TEM_SCIPY = True
except ImportError:
    sp_ndimage = None  # type: ignore
    TEM_SCIPY = False

from engine.age_model import (
    aplicar_restricoes_de_seguranca,
    calcular_peso_protecao_pixel,
    validar_e_filtrar_articulacoes,
)
from engine.segmentation import clamp_valor, construir_mapa_mascara_unica
from models.anatomical_definitions import MAPA_REGIOES_POR_ID


GRUPOS_CORPORAIS_PROPORCAO = {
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
    "tornozelos",
    "pes",
}

# Mapeamento literal puro (compatível com ast.literal_eval) de regiões corporais
# para seus segmentos ósseos anatômicos (Junta A -> Junta B) e eixo padrão.
MAPA_OSSOS_CORPORAIS_OFICIAIS: Dict[str, Dict[str, Any]] = {
    "cabeca": {"junta_a": "base_cabeca", "junta_b": "centro_cabeca", "eixo_padrao": [0.0, -1.0], "ancora": "medio"},
    "cranio": {"junta_a": "base_cabeca", "junta_b": "centro_cabeca", "eixo_padrao": [0.0, -1.0], "ancora": "b"},
    "pescoco": {"junta_a": "pescoco", "junta_b": "base_cabeca", "eixo_padrao": [0.0, -1.0], "ancora": "medio"},
    "ombro_esquerdo": {"junta_a": "pescoco", "junta_b": "ombro_esquerdo", "eixo_padrao": [1.0, 0.25], "ancora": "b"},
    "ombro_direito": {"junta_a": "pescoco", "junta_b": "ombro_direito", "eixo_padrao": [-1.0, 0.25], "ancora": "b"},
    "regiao_ombros": {"junta_a": "ombro_direito", "junta_b": "ombro_esquerdo", "eixo_padrao": [1.0, 0.0], "ancora": "medio"},
    "tronco": {"junta_a": "centro_torax", "junta_b": "pelve", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "mascara_corporal": {"junta_a": "centro_cabeca", "junta_b": "pelve", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "regiao_toracica": {"junta_a": "pescoco", "junta_b": "centro_tronco", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "peitoral_externa": {"junta_a": "pescoco", "junta_b": "centro_tronco", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "regiao_abdominal": {"junta_a": "centro_tronco", "junta_b": "pelve", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "abdominal_superior": {"junta_a": "centro_torax", "junta_b": "regiao_abdominal", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "abdominal_inferior": {"junta_a": "regiao_abdominal", "junta_b": "pelve", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "lateral_tronco": {"junta_a": "centro_torax", "junta_b": "pelve", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "dorsal_superior": {"junta_a": "pescoco", "junta_b": "centro_tronco", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "dorsal_inferior": {"junta_a": "centro_tronco", "junta_b": "pelve", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "lombar": {"junta_a": "regiao_abdominal", "junta_b": "pelve", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "pelve": {"junta_a": "quadril_direito", "junta_b": "quadril_esquerdo", "eixo_padrao": [1.0, 0.0], "ancora": "medio"},
    "quadril_esquerdo": {"junta_a": "pelve", "junta_b": "quadril_esquerdo", "eixo_padrao": [1.0, 0.1], "ancora": "b"},
    "quadril_direito": {"junta_a": "pelve", "junta_b": "quadril_direito", "eixo_padrao": [-1.0, 0.1], "ancora": "b"},
    "regiao_quadris": {"junta_a": "quadril_direito", "junta_b": "quadril_esquerdo", "eixo_padrao": [1.0, 0.0], "ancora": "medio"},
    "glutea_externa_esquerda": {"junta_a": "quadril_esquerdo", "junta_b": "joelho_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "a"},
    "glutea_externa_direita": {"junta_a": "quadril_direito", "junta_b": "joelho_direito", "eixo_padrao": [0.0, 1.0], "ancora": "a"},
    "braco_esquerdo": {"junta_a": "ombro_esquerdo", "junta_b": "cotovelo_esquerdo", "eixo_padrao": [0.2, 1.0], "ancora": "medio"},
    "braco_direito": {"junta_a": "ombro_direito", "junta_b": "cotovelo_direito", "eixo_padrao": [-0.2, 1.0], "ancora": "medio"},
    "regiao_biceps": {"junta_a": "ombro_esquerdo", "junta_b": "cotovelo_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "regiao_triceps": {"junta_a": "ombro_direito", "junta_b": "cotovelo_direito", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "cotovelo_esquerdo": {"junta_a": "ombro_esquerdo", "junta_b": "cotovelo_esquerdo", "eixo_padrao": [0.2, 1.0], "ancora": "b"},
    "cotovelo_direito": {"junta_a": "ombro_direito", "junta_b": "cotovelo_direito", "eixo_padrao": [-0.2, 1.0], "ancora": "b"},
    "antebraco_esquerdo": {"junta_a": "cotovelo_esquerdo", "junta_b": "punho_esquerdo", "eixo_padrao": [0.1, 1.0], "ancora": "medio"},
    "antebraco_direito": {"junta_a": "cotovelo_direito", "junta_b": "punho_direito", "eixo_padrao": [-0.1, 1.0], "ancora": "medio"},
    "regiao_antebracos": {"junta_a": "cotovelo_esquerdo", "junta_b": "punho_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "punho_esquerdo": {"junta_a": "cotovelo_esquerdo", "junta_b": "punho_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "b"},
    "punho_direito": {"junta_a": "cotovelo_direito", "junta_b": "punho_direito", "eixo_padrao": [0.0, 1.0], "ancora": "b"},
    "mao_esquerda": {"junta_a": "cotovelo_esquerdo", "junta_b": "punho_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "b"},
    "mao_direita": {"junta_a": "cotovelo_direito", "junta_b": "punho_direito", "eixo_padrao": [0.0, 1.0], "ancora": "b"},
    "coxa_esquerda": {"junta_a": "quadril_esquerdo", "junta_b": "joelho_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "coxa_direita": {"junta_a": "quadril_direito", "junta_b": "joelho_direito", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "coxas_anteriores": {"junta_a": "quadril_esquerdo", "junta_b": "joelho_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "coxas_posteriores": {"junta_a": "quadril_esquerdo", "junta_b": "joelho_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "coxas_laterais": {"junta_a": "quadril_esquerdo", "junta_b": "joelho_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "joelho_esquerdo": {"junta_a": "quadril_esquerdo", "junta_b": "joelho_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "b"},
    "joelho_direito": {"junta_a": "quadril_direito", "junta_b": "joelho_direito", "eixo_padrao": [0.0, 1.0], "ancora": "b"},
    "regiao_joelhos": {"junta_a": "quadril_esquerdo", "junta_b": "joelho_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "b"},
    "perna_esquerda": {"junta_a": "joelho_esquerdo", "junta_b": "tornozelo_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "perna_direita": {"junta_a": "joelho_direito", "junta_b": "tornozelo_direito", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "pernas_anteriores": {"junta_a": "joelho_esquerdo", "junta_b": "tornozelo_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "pernas_posteriores": {"junta_a": "joelho_esquerdo", "junta_b": "tornozelo_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "regiao_panturrilhas": {"junta_a": "joelho_esquerdo", "junta_b": "tornozelo_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "medio"},
    "tornozelo_esquerdo": {"junta_a": "joelho_esquerdo", "junta_b": "tornozelo_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "b"},
    "tornozelo_direito": {"junta_a": "joelho_direito", "junta_b": "tornozelo_direito", "eixo_padrao": [0.0, 1.0], "ancora": "b"},
    "pe_esquerdo": {"junta_a": "joelho_esquerdo", "junta_b": "tornozelo_esquerdo", "eixo_padrao": [0.0, 1.0], "ancora": "b"},
    "pe_direito": {"junta_a": "joelho_direito", "junta_b": "tornozelo_direito", "eixo_padrao": [0.0, 1.0], "ancora": "b"},
}


def extrair_segmentos_osseos_corporais(
    articulacoes: List[Dict[str, Any]],
    mascaras: List[Dict[str, Any]],
    largura: int,
    altura: int,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Construtor do referencial anatômico local (Junta A -> Junta B) para cada segmento corporal.
    2. Para que serve: Permitir que braços levantados, pernas flexionadas ou posturas inclinadas sejam escalados na direção real do osso (espessura perpendicular ao osso e comprimento ao longo do osso).
    3. O que ela faz na imagem: Não altera pixels; calcula centro da âncora, comprimento ósseo em pixels, eixo unitário longitudinal (ux, uy) e eixo transversal (vx, vy) para cada região mascarada.
    4. Quando é executada: Antes do remapeamento geométrico em AgeModelExecutor e em executar_motor_proporcoes_corporais.
    5. Quais dados recebe: articulacoes (lista), mascaras (lista), largura e altura da imagem de trabalho.
    6. Quais dados devolve: Dicionário com 'segmentos_por_regiao', 'ossos_ativos', 'total_ossos_reais' e 'fonte_esqueleto'.
    7. Quais bibliotecas utiliza: math e typing (biblioteca padrão Python) + engine.age_model.
    8. Quais outras funções chama: validar_e_filtrar_articulacoes.
    9. Quais parâmetros controla: Vetores ortonormais (u, v), junta_a, junta_b e comprimento do segmento em pixels.
    10. Quais restrições possui: Ignora articulações marcadas com excluido=True; garante sempre base ortonormal unitária mesmo se um ponto faltar.
    11. O que pode acontecer se for modificada: Vetores não unitários ou eixos trocados deformam membros em diagonal.
    """
    mapa_art = validar_e_filtrar_articulacoes(articulacoes)
    segmentos: Dict[str, Dict[str, Any]] = {}
    ossos_ativos: List[Dict[str, Any]] = []
    total_reais = 0

    for masc in mascaras:
        if not isinstance(masc, dict):
            continue
        rid = str(masc.get("id_regiao", ""))
        if not rid:
            continue

        spec = MAPA_OSSOS_CORPORAIS_OFICIAIS.get(rid)
        cx_fb = float(masc.get("centro_x", 0.5)) * largura
        cy_fb = float(masc.get("centro_y", 0.5)) * altura
        for art in mapa_art.values():
            if art.get("regiao_associada") == rid:
                cx_fb = float(art.get("x", 0.5)) * largura
                cy_fb = float(art.get("y", 0.5)) * altura
                break

        eixo_fb = (spec.get("eixo_padrao", [0.0, 1.0]) if spec else [0.0, 1.0])
        fb_norm = max(1e-5, math.hypot(float(eixo_fb[0]), float(eixo_fb[1])))
        ux_fb = float(eixo_fb[0]) / fb_norm
        uy_fb = float(eixo_fb[1]) / fb_norm

        ja_id = str(spec["junta_a"]) if spec else ""
        jb_id = str(spec["junta_b"]) if spec else ""
        ja = mapa_art.get(ja_id) if ja_id else None
        jb = mapa_art.get(jb_id) if jb_id else None
        ancora_modo = str(spec.get("ancora", "medio")) if spec else "medio"

        tem_osso_real = False
        if ja is not None and jb is not None:
            ax_px = float(ja["x"]) * largura
            ay_px = float(ja["y"]) * altura
            bx_px = float(jb["x"]) * largura
            by_px = float(jb["y"]) * altura
            dx = bx_px - ax_px
            dy = by_px - ay_px
            comp = math.hypot(dx, dy)
            if comp >= 4.0:
                tem_osso_real = True
                total_reais += 1
                ux = dx / comp
                uy = dy / comp
                if ancora_modo == "a":
                    cx, cy = ax_px, ay_px
                elif ancora_modo == "b":
                    cx, cy = bx_px, by_px
                else:
                    cx, cy = (ax_px + bx_px) * 0.5, (ay_px + by_px) * 0.5
            else:
                ax_px, ay_px = cx_fb, cy_fb
                bx_px, by_px = cx_fb + ux_fb * 16.0, cy_fb + uy_fb * 16.0
                comp = max(12.0, float(masc.get("raio_y", 0.14)) * altura * 1.4)
                ux, uy = ux_fb, uy_fb
                cx, cy = cx_fb, cy_fb
        else:
            p_unica = jb if (ancora_modo == "b" and jb is not None) else (ja or jb)
            if p_unica is not None:
                cx = float(p_unica["x"]) * largura
                cy = float(p_unica["y"]) * altura
            else:
                cx, cy = cx_fb, cy_fb
            comp = max(14.0, float(masc.get("raio_y", 0.14)) * altura * 1.5)
            ux, uy = ux_fb, uy_fb
            ax_px, ay_px = cx - ux * comp * 0.5, cy - uy * comp * 0.5
            bx_px, by_px = cx + ux * comp * 0.5, cy + uy * comp * 0.5

        # Convenção consistente: quando osso aponta para baixo (ux=0, uy=1), v = (1, 0) é largura horizontal
        vx = uy
        vy = -ux
        angulo_graus = round(math.degrees(math.atan2(uy, ux)), 2)

        seg_info = {
            "id_regiao": rid,
            "junta_a": ja_id or None,
            "junta_b": jb_id or None,
            "ax": ax_px,
            "ay": ay_px,
            "bx": bx_px,
            "by": by_px,
            "cx": cx,
            "cy": cy,
            "ux": ux,
            "uy": uy,
            "vx": vx,
            "vy": vy,
            "comprimento_px": round(comp, 2),
            "angulo_graus": angulo_graus,
            "tem_osso_real": tem_osso_real,
        }
        segmentos[rid] = seg_info
        if masc.get("ativa", False) and not masc.get("bloqueada", False) and tem_osso_real:
            ossos_ativos.append(
                {
                    "regiao": rid,
                    "osso": f"{ja_id} -> {jb_id}",
                    "angulo_graus": angulo_graus,
                    "comprimento_px": round(comp, 1),
                }
            )

    return {
        "segmentos_por_regiao": segmentos,
        "ossos_ativos": ossos_ativos,
        "total_ossos_reais": total_reais,
        "fonte_esqueleto": "articulacoes_reais" if total_reais > 0 else "fallback_centro_mascara",
    }


def _ponto_no_poligono(x: float, y: float, poly_px: List[Tuple[float, float]]) -> bool:
    dentro = False
    n = len(poly_px)
    if n < 3:
        return True
    j = n - 1
    for i in range(n):
        xi, yi = poly_px[i]
        xj, yj = poly_px[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) if abs(yj - yi) > 1e-6 else 1e-6) + xi):
            dentro = not dentro
        j = i
    return dentro


def construir_mapa_isolamento_fundo_corporal(
    grade: Any,
    largura: int,
    altura: int,
    mascaras_editaveis: List[Dict[str, Any]],
    pontos_mediapipe: Optional[Dict[str, Any]] = None,
    peso_protecao_fundo: float = 0.85,
    peso_protecao_roupas: float = 0.35,
    retornar_numpy: bool = False,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Construtor do mapa contínuo de isolamento pessoa vs fundo e roupas para deformações corporais.
    2. Para que serve: Evitar que alongamentos ou afinamentos em braços, pernas e tronco puxem objetos do cenário/fundo atrás dos membros ou rasguem detalhes rígidos de vestimenta.
    3. O que ela faz na imagem: Combina contorno da silhueta corporal (quando MediaPipe disponível) e análise cromática núcleo vs borda externa das máscaras ativas para atenuar deslocamentos sobre o fundo.
    4. Quando é executada: Antes de aplicar deformações articuladas em AgeModelExecutor e executar_motor_proporcoes_corporais.
    5. Quais dados recebe: grade RGB, largura, altura, mascaras_editaveis, pontos_mediapipe opcional, peso_protecao_fundo, peso_protecao_roupas e retornar_numpy.
    6. Quais dados devolve: Dicionário com 'mapa_isolamento' [0..1], 'usou_contorno_pessoa', 'pixels_fundo_protegidos' e 'protecao_fundo_ativa'.
    7. Quais bibliotecas utiliza: math, typing, numpy e cv2 (quando disponíveis).
    8. Quais outras funções chama: clamp_valor, construir_mapa_mascara_unica, _ponto_no_poligono.
    9. Quais parâmetros controla: peso_protecao_fundo (0..1) e peso_protecao_roupas (0..1).
    10. Quais restrições possui: Nunca bloqueia o núcleo interno válido de um membro pintado; atenua prioritariamente a franja externa de fundo distinta da cor do membro e pixels fora da silhueta.
    11. O que pode acontecer se for modificada: Reduzir demais o peso bloqueia a transformação legítima; zerar a proteção permite deformar paredes/fundos ao redor de braços e pernas.
    """
    prot_fundo = clamp_valor(float(peso_protecao_fundo), 0.0, 1.0)
    prot_roupa = clamp_valor(float(peso_protecao_roupas), 0.0, 1.0)

    contorno_norm = (pontos_mediapipe or {}).get("contorno_pessoa") if isinstance(pontos_mediapipe, dict) else None
    usou_contorno = isinstance(contorno_norm, list) and len(contorno_norm) >= 3

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32)[:, :, :3]
        mapa_iso = np.ones((altura, largura), dtype=np.float32)

        if usou_contorno and contorno_norm is not None:
            pts_px = np.array(
                [[int(round(float(pt[0]) * largura)), int(round(float(pt[1]) * altura))] for pt in contorno_norm],
                dtype=np.int32,
            )
            silhueta = np.zeros((altura, largura), dtype=np.float32)
            if TEM_OPENCV and cv2 is not None:
                cv2.fillPoly(silhueta, [pts_px], 1.0)
                raio_k = max(3, int(round(min(largura, altura) * 0.015)) | 1)
                silhueta = cv2.GaussianBlur(cv2.dilate(silhueta, np.ones((3, 3), np.uint8)), (raio_k, raio_k), 0)
            else:
                poly_list = [(float(pt[0]) * largura, float(pt[1]) * altura) for pt in contorno_norm]
                xs_p = [p[0] for p in poly_list]
                ys_p = [p[1] for p in poly_list]
                x0_p = max(0, int(math.floor(min(xs_p))))
                x1_p = min(largura - 1, int(math.ceil(max(xs_p))))
                y0_p = max(0, int(math.floor(min(ys_p))))
                y1_p = min(altura - 1, int(math.ceil(max(ys_p))))
                for yy in range(y0_p, y1_p + 1):
                    for xx in range(x0_p, x1_p + 1):
                        if _ponto_no_poligono(float(xx), float(yy), poly_list):
                            silhueta[yy, xx] = 1.0
            mapa_iso = np.clip((1.0 - prot_fundo) + prot_fundo * silhueta, 0.05, 1.0).astype(np.float32)

        if prot_fundo > 0.05 and mascaras_editaveis:
            for masc in mascaras_editaveis:
                if not masc.get("ativa", False) or masc.get("bloqueada", False):
                    continue
                m_2d = construir_mapa_mascara_unica(masc, largura, altura, retornar_numpy=True)
                core = m_2d >= 0.65
                fringe = (m_2d > 0.02) & (m_2d < 0.65)
                if np.any(core) and np.any(fringe):
                    cor_core = np.median(arr[core], axis=0)
                    dist_core = np.linalg.norm(arr - cor_core[None, None, :], axis=2)
                    # Borda externa onde pixel diverge fortemente do núcleo do membro -> provável fundo
                    fator_borda = np.clip((dist_core - 38.0) / 52.0, 0.0, 1.0)
                    atenuacao = np.where(fringe, 1.0 - prot_fundo * fator_borda * 0.92, 1.0).astype(np.float32)
                    mapa_iso = np.minimum(mapa_iso, atenuacao)

        if prot_roupa > 0.05 and altura >= 3 and largura >= 3:
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
            nao_pele = ((cb < 74.0) | (cb > 133.0) | (cr < 129.0) | (cr > 179.0)).astype(np.float32)
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            grad = np.zeros_like(luma)
            grad[1:-1, 1:-1] = np.hypot(luma[1:-1, 2:] - luma[1:-1, :-2], luma[2:, 1:-1] - luma[:-2, 1:-1])
            rigidez_borda = np.clip((grad - 34.0) / 70.0, 0.0, 1.0) * nao_pele
            mapa_iso = np.clip(mapa_iso * (1.0 - 0.38 * prot_roupa * rigidez_borda), 0.15, 1.0).astype(np.float32)

        px_prot = int(np.sum(mapa_iso < 0.70))
        return {
            "mapa_isolamento": mapa_iso if retornar_numpy else mapa_iso.tolist(),
            "usou_contorno_pessoa": usou_contorno,
            "pixels_fundo_protegidos": px_prot,
            "protecao_fundo_ativa": prot_fundo > 0.05,
        }

    # Caminho Python puro (stdlib)
    mapa_py = [[1.0 for _ in range(largura)] for _ in range(altura)]
    if usou_contorno and contorno_norm is not None:
        poly_px = [(float(pt[0]) * largura, float(pt[1]) * altura) for pt in contorno_norm]
        for y in range(altura):
            for x in range(largura):
                sil = 1.0 if _ponto_no_poligono(float(x), float(y), poly_px) else 0.0
                mapa_py[y][x] = clamp_valor((1.0 - prot_fundo) + prot_fundo * sil, 0.05, 1.0)

    if prot_fundo > 0.05 and mascaras_editaveis:
        for masc in mascaras_editaveis:
            if not masc.get("ativa", False) or masc.get("bloqueada", False):
                continue
            m_2d = construir_mapa_mascara_unica(masc, largura, altura)
            soma_r = soma_g = soma_b = 0.0
            n_core = 0
            for y in range(altura):
                for x in range(largura):
                    if m_2d[y][x] >= 0.65:
                        px = grade[y][x]
                        soma_r += float(px[0])
                        soma_g += float(px[1])
                        soma_b += float(px[2])
                        n_core += 1
            if n_core == 0:
                continue
            cr_med, cg_med, cb_med = soma_r / n_core, soma_g / n_core, soma_b / n_core
            for y in range(altura):
                for x in range(largura):
                    mv = m_2d[y][x]
                    if 0.02 < mv < 0.65:
                        px = grade[y][x]
                        dist = math.sqrt((float(px[0]) - cr_med) ** 2 + (float(px[1]) - cg_med) ** 2 + (float(px[2]) - cb_med) ** 2)
                        fator_borda = clamp_valor((dist - 38.0) / 52.0, 0.0, 1.0)
                        atenuacao = 1.0 - prot_fundo * fator_borda * 0.92
                        if atenuacao < mapa_py[y][x]:
                            mapa_py[y][x] = atenuacao

    if prot_roupa > 0.05 and altura >= 3 and largura >= 3:
        for y in range(1, altura - 1):
            for x in range(1, largura - 1):
                r, g, b = float(grade[y][x][0]), float(grade[y][x][1]), float(grade[y][x][2])
                cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
                cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
                if cb < 74.0 or cb > 133.0 or cr < 129.0 or cr > 179.0:
                    l_esq = 0.299 * grade[y][x - 1][0] + 0.587 * grade[y][x - 1][1] + 0.114 * grade[y][x - 1][2]
                    l_dir = 0.299 * grade[y][x + 1][0] + 0.587 * grade[y][x + 1][1] + 0.114 * grade[y][x + 1][2]
                    l_cim = 0.299 * grade[y - 1][x][0] + 0.587 * grade[y - 1][x][1] + 0.114 * grade[y - 1][x][2]
                    l_bai = 0.299 * grade[y + 1][x][0] + 0.587 * grade[y + 1][x][1] + 0.114 * grade[y + 1][x][2]
                    grad = math.hypot(l_dir - l_esq, l_bai - l_cim)
                    if grad > 34.0:
                        rigidez = clamp_valor((grad - 34.0) / 70.0, 0.0, 1.0)
                        mapa_py[y][x] = clamp_valor(mapa_py[y][x] * (1.0 - 0.38 * prot_roupa * rigidez), 0.15, 1.0)

    px_prot = sum(1 for linha in mapa_py for v in linha if v < 0.70)
    return {
        "mapa_isolamento": mapa_py,
        "usou_contorno_pessoa": usou_contorno,
        "pixels_fundo_protegidos": px_prot,
        "protecao_fundo_ativa": prot_fundo > 0.05,
    }


def executar_motor_proporcoes_corporais(
    grade: Any,
    largura: int,
    altura: int,
    mascaras: List[Dict[str, Any]],
    articulacoes: List[Dict[str, Any]],
    parametros_idade: Dict[str, Any],
    mapa_protecao: Any,
    params_proporcoes: Dict[str, Any],
    intensidade_global: float = 1.0,
    postura: str = "frente",
    pontos_mediapipe: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor expandido de proporções corporais articuladas pelos segmentos ósseos (Junta A -> Junta B) com isolamento de fundo e continuidade articular.
    2. Para que serve: Ajustar tronco, ombros, braços, antebraços, mãos, pelve, quadris, coxas, joelhos, pernas, tornozelos e pés alinhados à orientação real do corpo/membro.
    3. O que ela faz na imagem: Projeta cada pixel no sistema local do osso (u longitudinal, v transversal), aplica escalas com suavização nas extremidades articulares, normaliza sobreposições vizinhas e isola pixels de fundo.
    4. Quando é executada: Etapa 12 do pipeline integrado dentro de generate_age_image e nos testes do motor corporal.
    5. Quais dados recebe: grade RGB float, largura, altura, mascaras, articulacoes, parametros_idade, mapa_protecao, params_proporcoes, intensidade_global, postura e pontos_mediapipe opcional.
    6. Quais dados devolve: Dicionário com 'grade_saida', 'executado', 'regioes_ajustadas', 'ossos_utilizados', 'avisos_postura', 'protecao_fundo_ativa', 'tempo_ms' e 'operacoes'.
    7. Quais bibliotecas utiliza: math, time, typing, numpy, opencv, scipy, engine.age_model, engine.segmentation, models.anatomical_definitions.
    8. Quais outras funções chama: extrair_segmentos_osseos_corporais, construir_mapa_isolamento_fundo_corporal, construir_mapa_mascara_unica, aplicar_restricoes_de_seguranca, calcular_peso_protecao_pixel.
    9. Quais parâmetros controla: ajuste_tronco, ajuste_ombros, ajuste_membros, ajuste_quadris, proteger_fundo, proteger_roupas e preservacao_continuidade_juntas.
    10. Quais restrições possui: Regiões não visíveis na postura informada geram aviso técnico; jamais altera regiões bloqueadas ou arrasta fundo externo.
    11. O que pode acontecer se for modificada: Sem projeção ao longo do osso ou normalização de pesos, braços levantados/dobrados deformam no eixo errado ou criam degraus nas juntas.
    """
    inicio = time.perf_counter()
    operacoes: List[str] = []
    avisos: List[str] = []
    regioes_ajustadas: List[Dict[str, Any]] = []

    regioes_perfil = parametros_idade.get("regioes", {})
    info_ossos = extrair_segmentos_osseos_corporais(articulacoes, mascaras, largura, altura)
    segmentos_por_regiao = info_ossos["segmentos_por_regiao"]

    fator_tronco_extra = clamp_valor(float(params_proporcoes.get("ajuste_tronco", 1.0)), 0.85, 1.15)
    fator_ombros_extra = clamp_valor(float(params_proporcoes.get("ajuste_ombros", 1.0)), 0.85, 1.15)
    fator_membros_extra = clamp_valor(float(params_proporcoes.get("ajuste_membros", 1.0)), 0.85, 1.15)
    fator_quadris_extra = clamp_valor(float(params_proporcoes.get("ajuste_quadris", 1.0)), 0.85, 1.15)
    proteger_fundo = clamp_valor(float(params_proporcoes.get("proteger_fundo", 0.85)), 0.0, 1.0)
    proteger_roupas = clamp_valor(float(params_proporcoes.get("proteger_roupas", 0.35)), 0.0, 1.0)
    continuidade_juntas = clamp_valor(float(params_proporcoes.get("preservacao_continuidade_juntas", 0.78)), 0.0, 1.0)

    transformacoes: List[Dict[str, Any]] = []
    mascaras_elegiveis: List[Dict[str, Any]] = []

    for masc in mascaras:
        if not isinstance(masc, dict):
            continue
        if not masc.get("ativa", False) or masc.get("bloqueada", False):
            continue
        rid = str(masc.get("id_regiao", ""))
        definicao = MAPA_REGIOES_POR_ID.get(rid)
        grupo = definicao.grupo_parametro if definicao else str(masc.get("grupo_parametro", ""))
        if grupo not in GRUPOS_CORPORAIS_PROPORCAO and rid != "mascara_corporal":
            continue

        tracos = masc.get("tracos") or []
        if definicao and definicao.visivel_em_posturas and postura not in definicao.visivel_em_posturas:
            if not tracos:
                avisos.append(
                    f"Região corporal '{definicao.nome_exibicao}' não é visível na postura '{postura}' e não possui traços manuais; ignorada com segurança."
                )
                continue
            avisos.append(
                f"Região '{definicao.nome_exibicao}' fora da lista típica de '{postura}', mantida apenas nos traços pintados pelo usuário."
            )

        params_grupo = regioes_perfil.get(grupo, {})
        if not params_grupo:
            continue

        seg_osso = segmentos_por_regiao.get(rid) or {
            "cx": float(masc.get("centro_x", 0.5)) * largura,
            "cy": float(masc.get("centro_y", 0.5)) * altura,
            "ux": 0.0,
            "uy": 1.0,
            "vx": 1.0,
            "vy": 0.0,
            "comprimento_px": max(14.0, float(masc.get("raio_y", 0.14)) * altura * 1.5),
            "angulo_graus": 90.0,
            "junta_a": None,
            "junta_b": None,
            "tem_osso_real": False,
        }

        mult_x = 1.0
        mult_y = 1.0
        if grupo in ("tronco", "pelve"):
            mult_x = fator_tronco_extra
            mult_y = fator_tronco_extra
        elif grupo == "ombros":
            mult_x = fator_ombros_extra
        elif grupo in ("quadris",):
            mult_x = fator_quadris_extra
        elif grupo in ("bracos", "antebracos", "maos", "coxas", "joelhos", "pernas", "tornozelos", "pes"):
            mult_y = fator_membros_extra

        sx, sy, dy_seg, av_reg = aplicar_restricoes_de_seguranca(
            float(params_grupo.get("largura", 1.0)) * mult_x,
            float(params_grupo.get("altura", 1.0)) * mult_y,
            float(params_grupo.get("deslocamento_y", 0.0)),
            float(masc.get("limite_deformacao", params_grupo.get("limite_deformacao", 0.24))),
            intensidade_global * float(masc.get("intensidade", 0.85)),
        )
        avisos.extend(av_reg)

        if abs(sx - 1.0) <= 0.002 and abs(sy - 1.0) <= 0.002 and abs(dy_seg) <= 0.001:
            continue

        mascaras_elegiveis.append(masc)
        transformacoes.append(
            {
                "id_regiao": rid,
                "grupo": grupo,
                "cx": float(seg_osso["cx"]),
                "cy": float(seg_osso["cy"]),
                "ux": float(seg_osso["ux"]),
                "uy": float(seg_osso["uy"]),
                "vx": float(seg_osso["vx"]),
                "vy": float(seg_osso["vy"]),
                "comprimento_px": max(8.0, float(seg_osso["comprimento_px"])),
                "tem_osso_real": bool(seg_osso["tem_osso_real"]),
                "escala_x": sx,
                "escala_y": sy,
                "desloc_u": dy_seg * altura,
                "tolerancia": float(masc.get("tolerancia", 0.05)),
                "suavizacao": float(masc.get("suavizacao_borda", 0.6)),
                "mapa": construir_mapa_mascara_unica(masc, largura, altura, retornar_numpy=TEM_NUMPY),
            }
        )
        regioes_ajustadas.append(
            {
                "regiao": rid,
                "grupo": grupo,
                "escala_x": round(sx, 4),
                "escala_y": round(sy, 4),
                "centro_px": [round(float(seg_osso["cx"]), 1), round(float(seg_osso["cy"]), 1)],
                "osso": [seg_osso.get("junta_a"), seg_osso.get("junta_b")],
                "angulo_graus": seg_osso.get("angulo_graus", 90.0),
            }
        )

    if not transformacoes:
        return {
            "grade_saida": grade,
            "executado": False,
            "regioes_ajustadas": [],
            "ossos_utilizados": info_ossos["ossos_ativos"],
            "avisos_postura": avisos,
            "protecao_fundo_ativa": proteger_fundo > 0.05,
            "tempo_ms": round((time.perf_counter() - inicio) * 1000.0, 2),
            "operacoes": ["Motor de proporções corporais: nenhum delta corporal ativo a aplicar."],
        }

    iso_res = construir_mapa_isolamento_fundo_corporal(
        grade,
        largura,
        altura,
        mascaras_elegiveis,
        pontos_mediapipe=pontos_mediapipe,
        peso_protecao_fundo=proteger_fundo,
        peso_protecao_roupas=proteger_roupas,
        retornar_numpy=TEM_NUMPY,
    )
    mapa_iso = iso_res["mapa_isolamento"]

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32)
        m_prot = np.asarray(mapa_protecao, dtype=np.float32)
        m_iso = np.asarray(mapa_iso, dtype=np.float32)
        grid_y, grid_x = np.meshgrid(
            np.arange(altura, dtype=np.float32),
            np.arange(largura, dtype=np.float32),
            indexing="ij",
        )
        desloc_x = np.zeros((altura, largura), dtype=np.float32)
        desloc_y = np.zeros((altura, largura), dtype=np.float32)
        peso_soma = np.zeros((altura, largura), dtype=np.float32)

        desbloq = m_prot < 0.99
        for tr in transformacoes:
            raw = np.asarray(tr["mapa"], dtype=np.float32)
            tol = tr["tolerancia"]
            suav = tr["suavizacao"]
            norm = np.clip((raw - tol) / max(1e-5, 1.0 - tol), 0.0, 1.0)
            herm = norm * norm * (3.0 - 2.0 * norm)
            curva = (1.0 - suav) * norm + suav * herm
            peso = np.where((raw > tol) & desbloq, curva * (1.0 - m_prot) * m_iso, 0.0).astype(np.float32)

            dx_c = grid_x - tr["cx"]
            dy_c = grid_y - tr["cy"]
            proj_v = dx_c * tr["vx"] + dy_c * tr["vy"]
            proj_u = dx_c * tr["ux"] + dy_c * tr["uy"]

            if tr["tem_osso_real"] and continuidade_juntas > 0.01:
                meio_osso = max(6.0, tr["comprimento_px"] * 0.55)
                dist_norm_cap = np.clip(np.abs(proj_u) / meio_osso, 0.0, 1.25)
                taper = np.clip(1.0 - 0.35 * continuidade_juntas * (dist_norm_cap ** 2), 0.55, 1.0).astype(np.float32)
                peso = peso * taper

            alvo_v = proj_v / tr["escala_x"]
            alvo_u = (proj_u - tr["desloc_u"]) / tr["escala_y"]
            alvo_x = tr["cx"] + alvo_v * tr["vx"] + alvo_u * tr["ux"]
            alvo_y = tr["cy"] + alvo_v * tr["vy"] + alvo_u * tr["uy"]

            desloc_x += peso * (alvo_x - grid_x)
            desloc_y += peso * (alvo_y - grid_y)
            peso_soma += peso

        fator_norm = np.where(peso_soma > 1.0, 1.0 / np.maximum(1.0, peso_soma), 1.0).astype(np.float32)
        desloc_x = desloc_x * fator_norm
        desloc_y = desloc_y * fator_norm

        if TEM_SCIPY and sp_ndimage is not None and len(transformacoes) > 1:
            desloc_x = sp_ndimage.gaussian_filter(desloc_x, sigma=0.8) * np.where(desbloq, 1.0, 0.0)
            desloc_y = sp_ndimage.gaussian_filter(desloc_y, sigma=0.8) * np.where(desbloq, 1.0, 0.0)

        mover = (peso_soma > 0.002) & desbloq
        pixels_movidos = int(np.sum(mover))
        map_x = np.clip(grid_x + desloc_x, 0.0, float(largura - 1)).astype(np.float32)
        map_y = np.clip(grid_y + desloc_y, 0.0, float(altura - 1)).astype(np.float32)

        if TEM_OPENCV and cv2 is not None:
            remapeada = cv2.remap(arr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        elif TEM_SCIPY and sp_ndimage is not None:
            remapeada = np.stack(
                [sp_ndimage.map_coordinates(arr[:, :, c], [map_y, map_x], order=1, mode="nearest") for c in range(3)],
                axis=2,
            ).astype(np.float32)
        else:
            x0 = np.floor(map_x).astype(np.int32)
            y0 = np.floor(map_y).astype(np.int32)
            x1 = np.minimum(largura - 1, x0 + 1)
            y1 = np.minimum(altura - 1, y0 + 1)
            fx = (map_x - x0)[:, :, None]
            fy = (map_y - y0)[:, :, None]
            remapeada = (
                (1 - fx) * (1 - fy) * arr[y0, x0]
                + fx * (1 - fy) * arr[y0, x1]
                + (1 - fx) * fy * arr[y1, x0]
                + fx * fy * arr[y1, x1]
            ).astype(np.float32)

        saida_np = np.where(mover[:, :, None], np.clip(remapeada, 0.0, 255.0), arr).astype(np.float32)
        saida_np = np.where(m_prot[:, :, None] >= 0.99, arr, saida_np).astype(np.float32)
        grade_saida: Any = saida_np if isinstance(grade, np.ndarray) else saida_np.tolist()
        if isinstance(grade, list):
            for y in range(altura):
                for x in range(largura):
                    if float(m_prot[y, x]) >= 0.99:
                        grade_saida[y][x] = grade[y][x]

        operacoes.append(
            f"Deformação corporal articulada por ossos ({info_ossos['fonte_esqueleto']}, fundo_protegido={iso_res['protecao_fundo_ativa']}) em {len(transformacoes)} região(ões) ({pixels_movidos} px)"
        )
        return {
            "grade_saida": grade_saida,
            "executado": pixels_movidos > 0,
            "regioes_ajustadas": regioes_ajustadas,
            "ossos_utilizados": info_ossos["ossos_ativos"],
            "avisos_postura": avisos,
            "protecao_fundo_ativa": iso_res["protecao_fundo_ativa"],
            "pixels_fundo_protegidos": iso_res["pixels_fundo_protegidos"],
            "tempo_ms": round((time.perf_counter() - inicio) * 1000.0, 2),
            "operacoes": operacoes,
        }

    # Caminho Python puro (stdlib) com projeção ortonormal por osso e normalização multi-articular
    saida = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    pixels_movidos = 0

    for y in range(altura):
        for x in range(largura):
            prot = mapa_protecao[y][x]
            if prot >= 0.99:
                continue

            iso = mapa_iso[y][x]
            desloc_x_acc = 0.0
            desloc_y_acc = 0.0
            peso_soma = 0.0

            for tr in transformacoes:
                raw = tr["mapa"][y][x]
                if raw <= 0.01:
                    continue
                peso = calcular_peso_protecao_pixel(raw, prot, tr["tolerancia"], tr["suavizacao"]) * iso
                if peso <= 0.002:
                    continue

                dx_c = float(x) - tr["cx"]
                dy_c = float(y) - tr["cy"]
                proj_v = dx_c * tr["vx"] + dy_c * tr["vy"]
                proj_u = dx_c * tr["ux"] + dy_c * tr["uy"]

                if tr["tem_osso_real"] and continuidade_juntas > 0.01:
                    meio_osso = max(6.0, tr["comprimento_px"] * 0.55)
                    dist_norm_cap = clamp_valor(abs(proj_u) / meio_osso, 0.0, 1.25)
                    taper = clamp_valor(1.0 - 0.35 * continuidade_juntas * (dist_norm_cap ** 2), 0.55, 1.0)
                    peso *= taper

                alvo_v = proj_v / tr["escala_x"]
                alvo_u = (proj_u - tr["desloc_u"]) / tr["escala_y"]
                alvo_x = tr["cx"] + alvo_v * tr["vx"] + alvo_u * tr["ux"]
                alvo_y = tr["cy"] + alvo_v * tr["vy"] + alvo_u * tr["uy"]

                desloc_x_acc += peso * (alvo_x - x)
                desloc_y_acc += peso * (alvo_y - y)
                peso_soma += peso

            if peso_soma <= 0.002:
                continue

            if peso_soma > 1.0:
                desloc_x_acc /= peso_soma
                desloc_y_acc /= peso_soma

            sx_c = clamp_valor(float(x) + desloc_x_acc, 0.0, float(largura - 1))
            sy_c = clamp_valor(float(y) + desloc_y_acc, 0.0, float(altura - 1))
            x0 = int(math.floor(sx_c))
            y0 = int(math.floor(sy_c))
            x1 = min(largura - 1, x0 + 1)
            y1 = min(altura - 1, y0 + 1)
            fx = sx_c - x0
            fy = sy_c - y0

            for c in range(3):
                v00 = grade[y0][x0][c]
                v10 = grade[y0][x1][c]
                v01 = grade[y1][x0][c]
                v11 = grade[y1][x1][c]
                saida[y][x][c] = clamp_valor(
                    (1 - fx) * (1 - fy) * v00
                    + fx * (1 - fy) * v10
                    + (1 - fx) * fy * v01
                    + fx * fy * v11,
                    0.0,
                    255.0,
                )
            pixels_movidos += 1

    operacoes.append(
        f"Deformação corporal articulada por ossos ({info_ossos['fonte_esqueleto']}, fundo_protegido={iso_res['protecao_fundo_ativa']}) em {len(transformacoes)} região(ões) ({pixels_movidos} px)"
    )
    tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
    return {
        "grade_saida": saida,
        "executado": pixels_movidos > 0,
        "regioes_ajustadas": regioes_ajustadas,
        "ossos_utilizados": info_ossos["ossos_ativos"],
        "avisos_postura": avisos,
        "protecao_fundo_ativa": iso_res["protecao_fundo_ativa"],
        "pixels_fundo_protegidos": iso_res["pixels_fundo_protegidos"],
        "tempo_ms": tempo_ms,
        "operacoes": operacoes,
    }
