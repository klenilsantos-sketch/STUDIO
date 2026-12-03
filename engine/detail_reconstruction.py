# ==============================================================================
# Nome do arquivo: detail_reconstruction.py
# Caminho: /engine/detail_reconstruction.py
# Finalidade: Motor de Reconstrução de Detalhes em CPU local para o STUDIO ANDROID CPU.
#             Atua de forma direcionada em regiões de alta relevância visual
#             (olhos, sobrancelhas, nariz, lábios, orelhas, contorno facial,
#             mãos, pés, detalhes finos da pele e áreas de transição), melhorando
#             definição e contraste local APENAS quando há informação real nos
#             pixels (scikit-image unsharp_mask / CLAHE suave + coring anti-ruído).
#             Caso a região tenha resolução ou contraste insuficientes, recusa
#             inventar detalhes e registra a limitação honestamente.
# O que ele controla:
#   - Verificação obrigatória de informação suficiente antes de editar
#   - Realce de nitidez seletiva com proteção contra ruído (limiar adaptativo)
#   - Contraste micro-local conservador para olhos, sobrancelhas, lábios e mãos
#   - Suavização fina de bordas de transição entre regiões editadas e originais
# Quais partes utilizam: engine/age_engine.py, Central de Personalização, Testes.
# Quais arquivos chama: engine/segmentation.py.
# Bibliotecas utilizadas: math, time, typing, numpy, scikit-image.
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
    from skimage import exposure as sk_exposure  # type: ignore
    from skimage import filters as sk_filters  # type: ignore
    TEM_SKIMAGE = True
except ImportError:
    sk_exposure = None  # type: ignore
    sk_filters = None  # type: ignore
    TEM_SKIMAGE = False

from engine.segmentation import (
    clamp_valor,
    construir_mapa_mascara_unica,
    verificar_informacao_suficiente,
)


REGIOES_ELEGIVEIS_DETALHES = {
    "regiao_olhos",
    "sobrancelhas",
    "nariz",
    "labios",
    "orelhas",
    "contorno_facial",
    "mao_esquerda",
    "mao_direita",
    "pe_esquerdo",
    "pe_direito",
    "pele_rosto",
    "rosto",
}


def executar_reconstrucao_detalhes(
    grade: Any,
    largura: int,
    altura: int,
    mascaras: List[Dict[str, Any]],
    mapa_protecao: Any,
    params_detalhes: Dict[str, Any],
    intensidade_global: float = 1.0,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Controlador completo do Motor de Reconstrução de Detalhes em CPU local.
    2. Para que serve: Recuperar definição e clareza em olhos, sobrancelhas, nariz, lábios, orelhas, mãos, pés e transições sem criar alucinações.
    3. O que ela faz na imagem:
       a) Para cada máscara de detalhe ativa, mede área útil em pixels e variância real.
       b) Se a informação for insuficiente, recusa processar aquela região e registra aviso honesto.
       c) Quando válida, aplica realce de micro-bordas (scikit-image unsharp_mask / CLAHE leve + coring anti-ruído) e correção de transição.
    4. Quando é executada: Etapa 8 (e refinamento de transição na etapa 14) do pipeline integrado.
    5. Quais dados recebe: grade RGB float, largura, altura, mascaras, mapa_protecao, params_detalhes e intensidade_global.
    6. Quais dados devolve: Dicionário com 'grade_saida', 'executado', 'regioes_reconstruidas', 'limitacoes_registradas', 'tempo_ms' e 'operacoes'.
    7. Quais bibliotecas utiliza: math, time, typing, numpy, scikit-image e engine.segmentation.
    8. Quais outras funções chama: verificar_informacao_suficiente, construir_mapa_mascara_unica, clamp_valor.
    9. Quais parâmetros controla: nitidez_olhos_labios, contraste_microdetalhes, suavizacao_transicoes, lado_minimo_px, contraste_minimo_std.
    10. Quais restrições possui: Regra rigorosa de não invenção — não gera detalhes onde não existe sinal mínimo na foto.
    11. O que pode acontecer se for modificada: Reduzir limiar de contraste amplifica ruído JPEG/granulação em fotos escuras.
    """
    inicio = time.perf_counter()
    operacoes: List[str] = []
    limitacoes: List[str] = []
    regioes_processadas: List[str] = []

    nitidez = clamp_valor(float(params_detalhes.get("nitidez_olhos_labios", 0.45)) * intensidade_global, 0.0, 1.0)
    contraste_local = clamp_valor(float(params_detalhes.get("contraste_microdetalhes", 0.35)) * intensidade_global, 0.0, 1.0)
    suav_transicoes = clamp_valor(float(params_detalhes.get("suavizacao_transicoes", 0.40)), 0.0, 1.0)
    lado_min = max(4, int(params_detalhes.get("lado_minimo_px", 6)))
    contraste_min = max(1.0, float(params_detalhes.get("contraste_minimo_std", 3.5)))

    if nitidez <= 0.005 and contraste_local <= 0.005:
        return {
            "grade_saida": grade,
            "executado": False,
            "regioes_reconstruidas": [],
            "limitacoes_registradas": [],
            "tempo_ms": 0.0,
            "operacoes": ["Motor de reconstrução de detalhes em modo neutro (intensidade = 0)."],
        }

    if TEM_NUMPY and np is not None and altura >= 3 and largura >= 3:
        arr_orig = np.asarray(grade, dtype=np.float32)
        saida_np = arr_orig.copy()
        m_prot = np.asarray(mapa_protecao, dtype=np.float32)
        pixels_alterados = 0

        for masc in mascaras:
            if not isinstance(masc, dict):
                continue
            if not masc.get("ativa", False) or masc.get("bloqueada", False):
                continue
            rid = str(masc.get("id_regiao", ""))
            if rid not in REGIOES_ELEGIVEIS_DETALHES and masc.get("camada") != "facial":
                continue

            cx = float(masc.get("centro_x", 0.5)) * largura
            cy = float(masc.get("centro_y", 0.5)) * altura
            rx = max(2.0, float(masc.get("raio_x", 0.08)) * largura)
            ry = max(2.0, float(masc.get("raio_y", 0.08)) * altura)

            x0 = max(1, int(math.floor(cx - rx)))
            x1 = min(largura - 2, int(math.ceil(cx + rx)))
            y0 = max(1, int(math.floor(cy - ry)))
            y1 = min(altura - 2, int(math.ceil(cy + ry)))

            diag_info = verificar_informacao_suficiente(
                arr_orig,
                largura,
                altura,
                x0,
                y0,
                x1,
                y1,
                lado_minimo_px=lado_min,
                contraste_minimo_std=contraste_min,
            )
            if not diag_info["suficiente"]:
                limitacoes.append(f"Região '{rid}' não reconstruída: {diag_info['motivo']}")
                continue

            mapa_m = construir_mapa_mascara_unica(masc, largura, altura, retornar_numpy=True)
            regioes_processadas.append(rid)

            # Recorte seguro com margem de 1 px para vizinhança
            patch = arr_orig[y0 - 1 : y1 + 2, x0 - 1 : x1 + 2]
            med = 0.25 * (
                patch[:-2, 1:-1] + patch[2:, 1:-1] + patch[1:-1, :-2] + patch[1:-1, 2:]
            )
            centro = patch[1:-1, 1:-1]
            det = centro - med
            mag = np.sum(np.abs(det), axis=2)

            ganho_base = nitidez * 0.55 + contraste_local * 0.25
            ganho = np.where(mag < 4.5, 0.0, ganho_base).astype(np.float32)

            sub_w = mapa_m[y0 : y1 + 1, x0 : x1 + 1]
            sub_prot = m_prot[y0 : y1 + 1, x0 : x1 + 1]
            ativo = (sub_w > 0.01) & (sub_prot < 0.99)
            n_sub = int(np.sum(ativo))
            if n_sub == 0:
                continue

            # Refinamento conservador via scikit-image unsharp_mask quando patch é grande o bastante
            sub_alvo = centro + det * ganho[:, :, None]
            if TEM_SKIMAGE and sk_filters is not None and (y1 - y0 + 1) >= 8 and (x1 - x0 + 1) >= 8:
                unsharp = (
                    sk_filters.unsharp_mask(
                        np.clip(centro / 255.0, 0.0, 1.0),
                        radius=1.1,
                        amount=float(ganho_base * 0.85),
                        channel_axis=-1,
                    ).astype(np.float32)
                    * 255.0
                )
                sub_alvo = np.where((mag >= 4.5)[:, :, None], 0.5 * sub_alvo + 0.5 * unsharp, centro)

            # Nas bordas da máscara (sub_w < 0.45), privilegia transição suave em vez de nitidez
            suav_b = suav_transicoes * (1.0 - np.clip(sub_w / 0.45, 0.0, 1.0)) * 0.35
            borda_rgb = centro + suav_b[:, :, None] * (med - centro)
            nr_rgb = np.where((sub_w < 0.45)[:, :, None], borda_rgb, sub_alvo)

            peso = np.clip(sub_w * (1.0 - sub_prot), 0.0, 1.0)[:, :, None]
            mist = np.clip(centro + peso * (nr_rgb - centro), 0.0, 255.0)
            saida_np[y0 : y1 + 1, x0 : x1 + 1] = np.where(
                ativo[:, :, None],
                mist,
                saida_np[y0 : y1 + 1, x0 : x1 + 1],
            )
            pixels_alterados += n_sub

        # Proteção absoluta em áreas bloqueadas
        saida_np = np.where(m_prot[:, :, None] >= 0.99, arr_orig, saida_np).astype(np.float32)
        grade_saida: Any = saida_np if isinstance(grade, np.ndarray) else saida_np.tolist()
        if isinstance(grade, list):
            for y in range(altura):
                for x in range(largura):
                    if float(m_prot[y, x]) >= 0.99:
                        grade_saida[y][x] = grade[y][x]

        if regioes_processadas:
            operacoes.append(
                f"Reconstrução de detalhes baseada em pixels reais em {len(regioes_processadas)} região(ões) "
                f"({', '.join(regioes_processadas)})"
            )
        elif limitacoes:
            operacoes.append("Nenhuma região de detalhe alterada por insuficiência de informação real nos pixels.")
        else:
            operacoes.append("Nenhuma máscara elegível de detalhes (olhos, lábios, nariz, mãos, pés) ativa.")

        return {
            "grade_saida": grade_saida,
            "executado": pixels_alterados > 0,
            "regioes_reconstruidas": regioes_processadas,
            "limitacoes_registradas": limitacoes,
            "tempo_ms": round((time.perf_counter() - inicio) * 1000.0, 2),
            "operacoes": operacoes,
        }

    saida = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    pixels_alterados = 0

    for masc in mascaras:
        if not isinstance(masc, dict):
            continue
        if not masc.get("ativa", False) or masc.get("bloqueada", False):
            continue
        rid = str(masc.get("id_regiao", ""))
        if rid not in REGIOES_ELEGIVEIS_DETALHES and masc.get("camada") != "facial":
            continue

        cx = float(masc.get("centro_x", 0.5)) * largura
        cy = float(masc.get("centro_y", 0.5)) * altura
        rx = max(2.0, float(masc.get("raio_x", 0.08)) * largura)
        ry = max(2.0, float(masc.get("raio_y", 0.08)) * altura)

        x0 = max(1, int(math.floor(cx - rx)))
        x1 = min(largura - 2, int(math.ceil(cx + rx)))
        y0 = max(1, int(math.floor(cy - ry)))
        y1 = min(altura - 2, int(math.ceil(cy + ry)))

        diag_info = verificar_informacao_suficiente(
            grade,
            largura,
            altura,
            x0,
            y0,
            x1,
            y1,
            lado_minimo_px=lado_min,
            contraste_minimo_std=contraste_min,
        )
        if not diag_info["suficiente"]:
            limitacoes.append(f"Região '{rid}' não reconstruída: {diag_info['motivo']}")
            continue

        mapa_m = construir_mapa_mascara_unica(masc, largura, altura)
        regioes_processadas.append(rid)

        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                w_m = mapa_m[y][x]
                if w_m <= 0.01 or mapa_protecao[y][x] >= 0.99:
                    continue
                peso = clamp_valor(w_m * (1.0 - mapa_protecao[y][x]), 0.0, 1.0)
                r, g, b = grade[y][x]

                med_r = 0.25 * (grade[y - 1][x][0] + grade[y + 1][x][0] + grade[y][x - 1][0] + grade[y][x + 1][0])
                med_g = 0.25 * (grade[y - 1][x][1] + grade[y + 1][x][1] + grade[y][x - 1][1] + grade[y][x + 1][1])
                med_b = 0.25 * (grade[y - 1][x][2] + grade[y + 1][x][2] + grade[y][x - 1][2] + grade[y][x + 1][2])

                det_r = r - med_r
                det_g = g - med_g
                det_b = b - med_b
                mag = abs(det_r) + abs(det_g) + abs(det_b)

                if mag < 4.5:
                    ganho = 0.0
                else:
                    ganho = nitidez * 0.55 + contraste_local * 0.25

                if w_m < 0.45:
                    ganho *= w_m / 0.45
                    suav_b = suav_transicoes * (1.0 - w_m / 0.45) * 0.35
                    nr = r + suav_b * (med_r - r)
                    ng = g + suav_b * (med_g - g)
                    nb = b + suav_b * (med_b - b)
                else:
                    nr = r + det_r * ganho
                    ng = g + det_g * ganho
                    nb = b + det_b * ganho

                saida[y][x][0] = clamp_valor(r + peso * (nr - r), 0.0, 255.0)
                saida[y][x][1] = clamp_valor(g + peso * (ng - g), 0.0, 255.0)
                saida[y][x][2] = clamp_valor(b + peso * (nb - b), 0.0, 255.0)
                pixels_alterados += 1

    if regioes_processadas:
        operacoes.append(
            f"Reconstrução de detalhes baseada em pixels reais em {len(regioes_processadas)} região(ões) "
            f"({', '.join(regioes_processadas)})"
        )
    elif limitacoes:
        operacoes.append("Nenhuma região de detalhe alterada por insuficiência de informação real nos pixels.")
    else:
        operacoes.append("Nenhuma máscara elegível de detalhes (olhos, lábios, nariz, mãos, pés) ativa.")

    tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
    return {
        "grade_saida": saida,
        "executado": pixels_alterados > 0,
        "regioes_reconstruidas": regioes_processadas,
        "limitacoes_registradas": limitacoes,
        "tempo_ms": tempo_ms,
        "operacoes": operacoes,
    }
