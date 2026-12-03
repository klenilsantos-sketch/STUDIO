# ==============================================================================
# Nome do arquivo: body_proportions.py
# Caminho: /engine/body_proportions.py
# Finalidade: Motor de Proporções Corporais expandido do STUDIO ANDROID CPU.
#             Executa ajustes proporcionais independentes e coerentes em tronco,
#             ombros, braços, antebraços, mãos, quadris, pelve, coxas, joelhos,
#             pernas, pés e proporção global (OpenCV cv2.remap + SciPy/NumPy),
#             respeitando postura declarada, articulações ativas e áreas bloqueadas.
# O que ele controla:
#   - Interpretação de visibilidade por postura corporal
#   - Ajuste coordenado de escala X/Y e alongamento proporcional entre juntas
#   - Limites de deformação de segurança centralizados
#   - Proteção rigorosa de regiões bloqueadas e fora da máscara
# Quais partes utilizam: engine/age_engine.py, Central de Personalização, Testes.
# Quais arquivos chama: engine/age_model.py, engine/segmentation.py, models/anatomical_definitions.py.
# Bibliotecas utilizadas: math, time, typing, numpy, opencv (cv2), scipy.
# ==============================================================================

import math
import time
from typing import Any, Dict, List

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
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor expandido de proporções corporais ancorado nas articulações e máscaras corporais.
    2. Para que serve: Ajustar tronco, ombros, braços, antebraços, mãos, pelve, quadris, coxas, joelhos, pernas e pés conforme idade e parâmetros.
    3. O que ela faz na imagem: Aplica remapeamento bilinear inverso por região visível (cv2.remap / SciPy / NumPy), combinando fator do perfil de idade e fator global.
    4. Quando é executada: Etapa 7 e 12 do pipeline integrado dentro de generate_age_image.
    5. Quais dados recebe: grade RGB float, largura, altura, mascaras, articulacoes, parametros_idade, mapa_protecao, params_proporcoes, intensidade_global e postura.
    6. Quais dados devolve: Dicionário com 'grade_saida', 'executado', 'regioes_ajustadas', 'avisos_postura', 'tempo_ms' e 'operacoes'.
    7. Quais bibliotecas utiliza: math, time, typing, numpy, opencv, scipy, engine.age_model, engine.segmentation, models.anatomical_definitions.
    8. Quais outras funções chama: validar_e_filtrar_articulacoes, construir_mapa_mascara_unica, aplicar_restricoes_de_seguranca, calcular_peso_protecao_pixel.
    9. Quais parâmetros controla: fator_tronco, fator_ombros, fator_membros, fator_quadris e respeito estrito à postura declarada.
    10. Quais restrições possui: Regiões não visíveis na postura informada geram aviso técnico e não são presumidas como visíveis automaticamente sem máscara pintada.
    11. O que pode acontecer se for modificada: Sem respeitar as articulações ou postura, alonga partes ocultas ou desconecta membros.
    """
    inicio = time.perf_counter()
    operacoes: List[str] = []
    avisos: List[str] = []
    regioes_ajustadas: List[Dict[str, Any]] = []

    regioes_perfil = parametros_idade.get("regioes", {})
    mapa_art = validar_e_filtrar_articulacoes(articulacoes)

    fator_tronco_extra = clamp_valor(float(params_proporcoes.get("ajuste_tronco", 1.0)), 0.85, 1.15)
    fator_ombros_extra = clamp_valor(float(params_proporcoes.get("ajuste_ombros", 1.0)), 0.85, 1.15)
    fator_membros_extra = clamp_valor(float(params_proporcoes.get("ajuste_membros", 1.0)), 0.85, 1.15)
    fator_quadris_extra = clamp_valor(float(params_proporcoes.get("ajuste_quadris", 1.0)), 0.85, 1.15)

    transformacoes: List[Dict[str, Any]] = []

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

        cx = float(masc.get("centro_x", 0.5)) * largura
        cy = float(masc.get("centro_y", 0.5)) * altura
        for art in mapa_art.values():
            if art.get("regiao_associada") == rid:
                cx = float(art.get("x", 0.5)) * largura
                cy = float(art.get("y", 0.5)) * altura
                break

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

        transformacoes.append(
            {
                "id_regiao": rid,
                "grupo": grupo,
                "cx": cx,
                "cy": cy,
                "escala_x": sx,
                "escala_y": sy,
                "desloc_y": dy_seg * altura,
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
                "centro_px": [round(cx, 1), round(cy, 1)],
            }
        )

    if not transformacoes:
        return {
            "grade_saida": grade,
            "executado": False,
            "regioes_ajustadas": [],
            "avisos_postura": avisos,
            "tempo_ms": round((time.perf_counter() - inicio) * 1000.0, 2),
            "operacoes": ["Motor de proporções corporais: nenhum delta corporal ativo a aplicar."],
        }

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32)
        m_prot = np.asarray(mapa_protecao, dtype=np.float32)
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
            peso = np.where((raw > tol) & desbloq, curva * (1.0 - m_prot), 0.0).astype(np.float32)
            alvo_x = tr["cx"] + (grid_x - tr["cx"]) / tr["escala_x"]
            alvo_y = tr["cy"] + (grid_y - tr["cy"] - tr["desloc_y"]) / tr["escala_y"]
            desloc_x += peso * (alvo_x - grid_x)
            desloc_y += peso * (alvo_y - grid_y)
            peso_soma += peso

        if TEM_SCIPY and sp_ndimage is not None and len(transformacoes) > 1:
            desloc_x = sp_ndimage.gaussian_filter(desloc_x, sigma=0.75) * np.where(desbloq, 1.0, 0.0)
            desloc_y = sp_ndimage.gaussian_filter(desloc_y, sigma=0.75) * np.where(desbloq, 1.0, 0.0)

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
            f"Ajuste proporcional corporal coordenado em {len(transformacoes)} região(ões) ({pixels_movidos} px)"
        )
        return {
            "grade_saida": grade_saida,
            "executado": pixels_movidos > 0,
            "regioes_ajustadas": regioes_ajustadas,
            "avisos_postura": avisos,
            "tempo_ms": round((time.perf_counter() - inicio) * 1000.0, 2),
            "operacoes": operacoes,
        }

    saida = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    pixels_movidos = 0

    for y in range(altura):
        for x in range(largura):
            prot = mapa_protecao[y][x]
            if prot >= 0.99:
                continue

            src_x = float(x)
            src_y = float(y)
            peso_soma = 0.0
            for tr in transformacoes:
                raw = tr["mapa"][y][x]
                if raw <= 0.01:
                    continue
                peso = calcular_peso_protecao_pixel(raw, prot, tr["tolerancia"], tr["suavizacao"])
                if peso <= 0.002:
                    continue
                alvo_x = tr["cx"] + (x - tr["cx"]) / tr["escala_x"]
                alvo_y = tr["cy"] + (y - tr["cy"] - tr["desloc_y"]) / tr["escala_y"]
                src_x += peso * (alvo_x - x)
                src_y += peso * (alvo_y - y)
                peso_soma += peso

            if peso_soma <= 0.002:
                continue

            sx_c = clamp_valor(src_x, 0.0, float(largura - 1))
            sy_c = clamp_valor(src_y, 0.0, float(altura - 1))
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
        f"Ajuste proporcional corporal coordenado em {len(transformacoes)} região(ões) ({pixels_movidos} px)"
    )
    tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
    return {
        "grade_saida": saida,
        "executado": pixels_movidos > 0,
        "regioes_ajustadas": regioes_ajustadas,
        "avisos_postura": avisos,
        "tempo_ms": tempo_ms,
        "operacoes": operacoes,
    }
