# ==============================================================================
# Nome do arquivo: detail_reconstruction.py
# Caminho: /engine/detail_reconstruction.py
# Finalidade: Motor de Reconstrução Multiescala de Detalhes em CPU local para o
#             STUDIO ANDROID CPU. Atua de forma direcionada em regiões de alta
#             relevância visual (olhos, sobrancelhas, nariz, lábios, orelhas,
#             contorno facial, mãos, pés e transições), separando banda fina
#             (micro-bordas 3x3) e banda média (contraste local 5x5) com coring
#             anti-ruído APENAS quando há informação real nos pixels.
#             Caso a região tenha resolução ou contraste insuficientes, recusa
#             inventar detalhes e registra a limitação honestamente.
# O que ele controla:
#   - Verificação obrigatória de informação suficiente antes de editar
#   - Separação multiescala (micro-bordas 3x3 + contraste local médio 5x5)
#   - Coring adaptativo para não amplificar granulação/ruído de sensor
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


def aplicar_realce_multiescala_conservador(
    grade: Any,
    largura: int,
    altura: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    mapa_m: Any,
    mapa_protecao: Any,
    nitidez: float,
    contraste_local: float,
    suav_transicoes: float,
) -> int:
    """
    1. O que é essa função: Aplicador multiescala de detalhes finos (3x3) e médios (5x5) com coring anti-ruído sobre recorte validado.
    2. Para que serve: Recuperar definição de cílios, íris, lábios e dedos usando apenas o sinal real presente nos pixels da região.
    3. O que ela faz na imagem: Atualiza in-place os pixels elegíveis do recorte [x0..x1, y0..y1] combinando banda fina anti-ruído, banda média moderada e transição suave de borda.
    4. Quando é executada: Dentro de executar_reconstrucao_detalhes somente após aprovação de verificar_informacao_suficiente.
    5. Quais dados recebe: grade RGB float, largura, altura, coordenadas do recorte, mapa_m, mapa_protecao, nitidez, contraste_local e suav_transicoes.
    6. Quais dados devolve: Quantidade inteira de pixels alterados dentro do recorte.
    7. Quais bibliotecas utiliza: typing, numpy e scikit-image quando disponível.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: Limiar de coring (4.2 na banda fina, 6.0 na média) e atenuação nas bordas (< 0.45).
    10. Quais restrições possui: Nunca altera pixels protegidos (mapa_protecao >= 0.99) nem cria halos fora da máscara.
    11. O que pode acontecer se for modificada: Reduzir limiar de coring amplifica ruído JPEG/ISO nas sombras.
    """
    pixels_alterados = 0
    nitidez_base = nitidez * 0.52
    contraste_base = contraste_local * 0.24

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32)
        m_m = np.asarray(mapa_m, dtype=np.float32)
        m_prot = np.asarray(mapa_protecao, dtype=np.float32)

        sub_w = m_m[y0 : y1 + 1, x0 : x1 + 1]
        sub_prot = m_prot[y0 : y1 + 1, x0 : x1 + 1]
        ativo = (sub_w > 0.01) & (sub_prot < 0.99)
        n_sub = int(np.sum(ativo))
        if n_sub == 0:
            return 0

        centro = arr[y0 : y1 + 1, x0 : x1 + 1]
        patch1 = arr[y0 - 1 : y1 + 2, x0 - 1 : x1 + 2]
        med_fina = 0.25 * (
            patch1[:-2, 1:-1] + patch1[2:, 1:-1] + patch1[1:-1, :-2] + patch1[1:-1, 2:]
        )
        det_fino = centro - med_fina
        mag_fino = np.sum(np.abs(det_fino), axis=2)

        # Banda média 5x5 usando borda segura
        h_sub, w_sub = centro.shape[:2]
        pad2 = np.pad(arr, ((2, 2), (2, 2), (0, 0)), mode="edge")
        acc_5 = np.zeros_like(centro)
        for dy in range(5):
            for dx in range(5):
                acc_5 += pad2[y0 + dy : y0 + dy + h_sub, x0 + dx : x0 + dx + w_sub]
        med_5 = acc_5 / 25.0
        det_medio = med_fina - med_5
        mag_medio = np.sum(np.abs(det_medio), axis=2)

        ganho_f = np.where(mag_fino >= 4.2, nitidez_base, 0.0).astype(np.float32)
        ganho_m = np.where(mag_medio >= 6.0, contraste_base, 0.0).astype(np.float32)
        sub_alvo = centro + det_fino * ganho_f[:, :, None] + np.clip(det_medio, -22.0, 22.0) * ganho_m[:, :, None]

        if TEM_SKIMAGE and sk_filters is not None and h_sub >= 8 and w_sub >= 8:
            unsharp = (
                sk_filters.unsharp_mask(
                    np.clip(centro / 255.0, 0.0, 1.0),
                    radius=1.1,
                    amount=float(nitidez_base * 0.85),
                    channel_axis=-1,
                ).astype(np.float32)
                * 255.0
            )
            sub_alvo = np.where((mag_fino >= 4.2)[:, :, None], 0.65 * sub_alvo + 0.35 * unsharp, centro)

        suav_b = suav_transicoes * (1.0 - np.clip(sub_w / 0.45, 0.0, 1.0)) * 0.35
        borda_rgb = centro + suav_b[:, :, None] * (med_fina - centro)
        nr_rgb = np.where((sub_w < 0.45)[:, :, None], borda_rgb, sub_alvo)

        peso = np.clip(sub_w * (1.0 - sub_prot), 0.0, 1.0)[:, :, None]
        mist = np.clip(centro + peso * (nr_rgb - centro), 0.0, 255.0)
        arr[y0 : y1 + 1, x0 : x1 + 1] = np.where(ativo[:, :, None], mist, centro)
        return n_sub

    copia = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            w_m = float(mapa_m[y][x])
            if w_m <= 0.01 or float(mapa_protecao[y][x]) >= 0.99:
                continue
            peso = clamp_valor(w_m * (1.0 - float(mapa_protecao[y][x])), 0.0, 1.0)
            r, g, b = copia[y][x]

            med_r = 0.25 * (copia[y - 1][x][0] + copia[y + 1][x][0] + copia[y][x - 1][0] + copia[y][x + 1][0])
            med_g = 0.25 * (copia[y - 1][x][1] + copia[y + 1][x][1] + copia[y][x - 1][1] + copia[y][x + 1][1])
            med_b = 0.25 * (copia[y - 1][x][2] + copia[y + 1][x][2] + copia[y][x - 1][2] + copia[y][x + 1][2])

            s5_r = s5_g = s5_b = 0.0
            for dy in range(-2, 3):
                yy = max(0, min(altura - 1, y + dy))
                for dx in range(-2, 3):
                    xx = max(0, min(largura - 1, x + dx))
                    s5_r += copia[yy][xx][0]
                    s5_g += copia[yy][xx][1]
                    s5_b += copia[yy][xx][2]
            m5_r = s5_r / 25.0
            m5_g = s5_g / 25.0
            m5_b = s5_b / 25.0

            det_f_r, det_f_g, det_f_b = r - med_r, g - med_g, b - med_b
            det_m_r = clamp_valor(med_r - m5_r, -22.0, 22.0)
            det_m_g = clamp_valor(med_g - m5_g, -22.0, 22.0)
            det_m_b = clamp_valor(med_b - m5_b, -22.0, 22.0)

            mag_f = abs(det_f_r) + abs(det_f_g) + abs(det_f_b)
            mag_m = abs(det_m_r) + abs(det_m_g) + abs(det_m_b)

            ganho_f = nitidez_base if mag_f >= 4.2 else 0.0
            ganho_m = contraste_base if mag_m >= 6.0 else 0.0

            if w_m < 0.45:
                suav_b = suav_transicoes * (1.0 - w_m / 0.45) * 0.35
                nr = r + suav_b * (med_r - r)
                ng = g + suav_b * (med_g - g)
                nb = b + suav_b * (med_b - b)
            else:
                nr = r + det_f_r * ganho_f + det_m_r * ganho_m
                ng = g + det_f_g * ganho_f + det_m_g * ganho_m
                nb = b + det_f_b * ganho_f + det_m_b * ganho_m

            grade[y][x][0] = clamp_valor(r + peso * (nr - r), 0.0, 255.0)
            grade[y][x][1] = clamp_valor(g + peso * (ng - g), 0.0, 255.0)
            grade[y][x][2] = clamp_valor(b + peso * (nb - b), 0.0, 255.0)
            pixels_alterados += 1

    return pixels_alterados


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
    1. O que é essa função: Controlador completo do Motor de Reconstrução Multiescala de Detalhes em CPU local.
    2. Para que serve: Recuperar definição e clareza em olhos, sobrancelhas, nariz, lábios, orelhas, mãos, pés e transições sem criar alucinações.
    3. O que ela faz na imagem:
       a) Para cada máscara de detalhe ativa, mede área útil em pixels e variância real.
       b) Se a informação for insuficiente, recusa processar aquela região e registra aviso honesto.
       c) Quando válida, aplica realce multiescala (micro-bordas 3x3 + contraste médio 5x5 + coring anti-ruído) e correção de transição.
    4. Quando é executada: Etapa 8 do pipeline integrado.
    5. Quais dados recebe: grade RGB float, largura, altura, mascaras, mapa_protecao, params_detalhes e intensidade_global.
    6. Quais dados devolve: Dicionário com 'grade_saida', 'executado', 'regioes_reconstruidas', 'limitacoes_registradas', 'escalas_aplicadas', 'tempo_ms' e 'operacoes'.
    7. Quais bibliotecas utiliza: math, time, typing, numpy, scikit-image e engine.segmentation.
    8. Quais outras funções chama: verificar_informacao_suficiente, construir_mapa_mascara_unica, aplicar_realce_multiescala_conservador, clamp_valor.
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
    escalas_aplicadas = ["micro_bordas_3x3", "contraste_medio_5x5"]

    if nitidez <= 0.005 and contraste_local <= 0.005:
        return {
            "grade_saida": grade,
            "executado": False,
            "regioes_reconstruidas": [],
            "limitacoes_registradas": [],
            "escalas_aplicadas": [],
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
            n_sub = aplicar_realce_multiescala_conservador(
                saida_np,
                largura,
                altura,
                x0,
                y0,
                x1,
                y1,
                mapa_m,
                m_prot,
                nitidez,
                contraste_local,
                suav_transicoes,
            )
            if n_sub > 0:
                regioes_processadas.append(rid)
                pixels_alterados += n_sub

        saida_np = np.where(m_prot[:, :, None] >= 0.99, arr_orig, saida_np).astype(np.float32)
        grade_saida: Any = saida_np if isinstance(grade, np.ndarray) else saida_np.tolist()
        if isinstance(grade, list):
            for y in range(altura):
                for x in range(largura):
                    if float(m_prot[y, x]) >= 0.99:
                        grade_saida[y][x] = grade[y][x]

        if regioes_processadas:
            operacoes.append(
                f"Reconstrução multiescala baseada em pixels reais em {len(regioes_processadas)} região(ões) "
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
            "escalas_aplicadas": escalas_aplicadas if pixels_alterados > 0 else [],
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
        n_sub = aplicar_realce_multiescala_conservador(
            saida,
            largura,
            altura,
            x0,
            y0,
            x1,
            y1,
            mapa_m,
            mapa_protecao,
            nitidez,
            contraste_local,
            suav_transicoes,
        )
        if n_sub > 0:
            regioes_processadas.append(rid)
            pixels_alterados += n_sub

    if regioes_processadas:
        operacoes.append(
            f"Reconstrução multiescala baseada em pixels reais em {len(regioes_processadas)} região(ões) "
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
        "escalas_aplicadas": escalas_aplicadas if pixels_alterados > 0 else [],
        "tempo_ms": tempo_ms,
        "operacoes": operacoes,
    }
