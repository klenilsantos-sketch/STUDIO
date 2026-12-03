# ==============================================================================
# Nome do arquivo: facial_rejuvenation.py
# Caminho: /engine/facial_rejuvenation.py
# Finalidade: Motor completo de Rejuvenescimento e Envelhecimento Facial em CPU local (offline).
#             Implementa separação de frequências em duas escalas (OpenCV/SciPy/NumPy),
#             atenuação ou realce direcional de rugas e linhas de expressão na testa,
#             bochechas, queixo, mandíbula e região periorbital, além de ajuste sutil
#             do contorno facial via cv2.remap sem apagar identidade nem expressão.
# O que ele controla:
#   - Separação de frequências (preserva poros e detalhes naturais)
#   - Redução ou acentuação controlada de rugas e sulcos reais de expressão
#   - Correção suave de manchas/desníveis de iluminação facial
#   - Ajuste radial conservador de contorno de bochechas/mandíbula
#   - Preservação de olhos, sobrancelhas e expressão labial
# Quais partes utilizam: engine/age_engine.py, Central de Personalização, Testes.
# Quais arquivos chama: engine/segmentation.py.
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

from engine.segmentation import (
    calcular_mapa_rugas_e_sulcos,
    clamp_valor,
    gerar_mapa_pele_ycbcr,
)


def separar_frequencias_faciais(
    grade: Any,
    largura: int,
    altura: int,
    raio_base: int = 2,
) -> Any:
    """
    1. O que é essa função: Calculador de camada de baixa frequência facial (tom e iluminação) em duas vias (OpenCV/SciPy ou separável).
    2. Para que serve: Separar cor/iluminação/sulcos largos da micro-textura fina (poros = pixel original menos baixa frequência).
    3. O que ela faz na imagem: Não altera diretamente a foto; retorna matriz de baixa frequência usada na recomposição natural.
    4. Quando é executada: No início de executar_rejuvenescimento_facial dentro da máscara facial ativa.
    5. Quais dados recebe: grade RGB float, largura, altura e raio_base de suavização.
    6. Quais dados devolve: Matriz altura x largura x 3 com a camada de baixa frequência.
    7. Quais bibliotecas utiliza: math, typing, numpy, opencv (cv2) e scipy quando disponíveis.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: raio_base espacial.
    10. Quais restrições possui: Raio limitado a 1..6 px para manter desempenho em CPU móvel e não misturar bordas distantes.
    11. O que pode acontecer se for modificada: Raio muito pequeno não remove rugas; raio gigante cria halo ao redor do rosto.
    """
    r = max(1, min(6, int(raio_base)))

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32)
        if TEM_OPENCV and cv2 is not None:
            k = 2 * r + 1
            baixa_np = cv2.GaussianBlur(arr, (k, k), sigmaX=max(0.8, r * 0.58), borderType=cv2.BORDER_REPLICATE)
        elif TEM_SCIPY and sp_ndimage is not None:
            baixa_np = sp_ndimage.gaussian_filter(arr, sigma=(r * 0.58, r * 0.58, 0.0), mode="nearest").astype(np.float32)
        else:
            pad_h = np.pad(arr, ((0, 0), (r, r), (0, 0)), mode="edge")
            interm = np.zeros_like(arr)
            pesos_x = [float(r + 1 - abs(dx)) for dx in range(-r, r + 1)]
            soma_wx = sum(pesos_x)
            for idx, dx in enumerate(range(-r, r + 1)):
                interm += pad_h[:, r + dx : r + dx + largura, :] * pesos_x[idx]
            interm /= soma_wx
            pad_v = np.pad(interm, ((r, r), (0, 0), (0, 0)), mode="edge")
            baixa_np = np.zeros_like(arr)
            for idx, dy in enumerate(range(-r, r + 1)):
                baixa_np += pad_v[r + dy : r + dy + altura, :, :] * pesos_x[idx]
            baixa_np /= soma_wx
        return baixa_np if isinstance(grade, np.ndarray) else baixa_np.tolist()

    interm_py = [[[0.0, 0.0, 0.0] for _ in range(largura)] for _ in range(altura)]
    for y in range(altura):
        linha = grade[y]
        for x in range(largura):
            soma_r = soma_g = soma_b = soma_w = 0.0
            x_ini = max(0, x - r)
            x_fim = min(largura - 1, x + r)
            for xx in range(x_ini, x_fim + 1):
                w = float(r + 1 - abs(xx - x))
                px = linha[xx]
                soma_r += px[0] * w
                soma_g += px[1] * w
                soma_b += px[2] * w
                soma_w += w
            interm_py[y][x][0] = soma_r / soma_w
            interm_py[y][x][1] = soma_g / soma_w
            interm_py[y][x][2] = soma_b / soma_w

    baixa_py = [[[0.0, 0.0, 0.0] for _ in range(largura)] for _ in range(altura)]
    for y in range(altura):
        y_ini = max(0, y - r)
        y_fim = min(altura - 1, y + r)
        for x in range(largura):
            soma_r = soma_g = soma_b = soma_w = 0.0
            for yy in range(y_ini, y_fim + 1):
                w = float(r + 1 - abs(yy - y))
                px = interm_py[yy][x]
                soma_r += px[0] * w
                soma_g += px[1] * w
                soma_b += px[2] * w
                soma_w += w
            baixa_py[y][x][0] = soma_r / soma_w
            baixa_py[y][x][1] = soma_g / soma_w
            baixa_py[y][x][2] = soma_b / soma_w

    return baixa_py


def executar_rejuvenescimento_facial(
    grade: Any,
    largura: int,
    altura: int,
    segmentacao_facial: Dict[str, Any],
    mapa_protecao: Any,
    params_rejuv: Dict[str, Any],
    intensidade_global: float = 1.0,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor principal do Rejuvenescimento e Envelhecimento Facial em CPU local.
    2. Para que serve: Reduzir rugas, atenuar olheiras/sulcos e suavizar contorno facial preservando poros e identidade (ou acentuar vincos reais ao avançar a idade).
    3. O que ela faz na imagem:
       a) Identifica pele facial (YCbCr) e sulcos/rugas dentro da máscara facial ativa.
       b) Aplica separação de frequências em duas escalas preservando a micro-textura natural dos poros.
       c) Protege núcleo dos olhos, sobrancelhas e lábios conforme 'preservacao_expressao'.
       d) Aplica leve levantamento/ajuste radial de bochecha e mandíbula via cv2.remap na região inferior do rosto.
    4. Quando é executada: Etapa 10 do pipeline integrado, somente quando há máscara facial ativa e o módulo está habilitado.
    5. Quais dados recebe: grade RGB float, largura, altura, segmentacao_facial, mapa_protecao, params_rejuv, intensidade_global.
    6. Quais dados devolve: Dicionário com 'grade_saida', 'executado', 'pixels_processados', 'tempo_ms' e 'operacoes'.
    7. Quais bibliotecas utiliza: math, time, typing, numpy, opencv, scipy e engine.segmentation.
    8. Quais outras funções chama: gerar_mapa_pele_ycbcr, calcular_mapa_rugas_e_sulcos, separar_frequencias_faciais, clamp_valor.
    9. Quais parâmetros controla: reducao_rugas, preservacao_poros, correcao_manchas, ajuste_contorno, preservacao_expressao.
    10. Quais restrições possui: Nunca altera pixels fora da máscara facial nem dentro de áreas bloqueadas; nunca inventa feições.
    11. O que pode acontecer se for modificada: Reduzir preservacao_poros ou preservacao_expressao cria visual artificial ou borra olhos.
    """
    inicio = time.perf_counter()
    operacoes: List[str] = []

    if not segmentacao_facial.get("tem_regiao_facial", False):
        return {
            "grade_saida": grade,
            "executado": False,
            "pixels_processados": 0,
            "tempo_ms": 0.0,
            "operacoes": ["Rejuvenescimento facial ignorado: nenhuma máscara facial ativa pintada."],
        }

    mapa_facial = segmentacao_facial["mapa_facial"]
    mapa_prot_expr = segmentacao_facial["mapa_protecao_expressao"]
    direcao_etaria = str(params_rejuv.get("direcao_etaria", "rejuvenescimento"))
    reducao_rugas = clamp_valor(float(params_rejuv.get("reducao_rugas", 0.55)) * intensidade_global, 0.0, 1.0)
    preserv_poros = clamp_valor(float(params_rejuv.get("preservacao_poros", 0.78)), 0.15, 1.0)
    correcao_manchas = clamp_valor(float(params_rejuv.get("correcao_manchas", 0.45)) * intensidade_global, 0.0, 1.0)
    ajuste_contorno = clamp_valor(float(params_rejuv.get("ajuste_contorno", 0.25)) * intensidade_global, 0.0, 0.6)
    preserv_expressao = clamp_valor(float(params_rejuv.get("preservacao_expressao", 0.85)), 0.0, 1.0)
    acentuacao_vincos = clamp_valor(
        float(params_rejuv.get("acentuacao_vincos_envelhecimento", 0.32)) * intensidade_global,
        0.0,
        0.85,
    )
    prof_sulco_env = clamp_valor(
        float(params_rejuv.get("profundidade_sulco_envelhecimento", 0.28)) * intensidade_global,
        0.0,
        0.85,
    )
    suav_testa = clamp_valor(float(params_rejuv.get("suavizacao_testa_olhos", reducao_rugas)), 0.0, 1.0)
    suav_nasolabial = clamp_valor(float(params_rejuv.get("atenuacao_sulco_nasolabial", reducao_rugas)), 0.0, 1.0)

    nada_rejuv = (
        direcao_etaria == "rejuvenescimento"
        and reducao_rugas <= 0.005
        and correcao_manchas <= 0.005
        and ajuste_contorno <= 0.005
    )
    nada_env = (
        direcao_etaria == "envelhecimento"
        and acentuacao_vincos <= 0.005
        and prof_sulco_env <= 0.005
    )
    if direcao_etaria == "neutra" or nada_rejuv or nada_env:
        return {
            "grade_saida": grade,
            "executado": False,
            "pixels_processados": 0,
            "tempo_ms": 0.0,
            "operacoes": [f"Processamento facial em modo neutro (direção={direcao_etaria})."],
        }

    cx_rosto, cy_rosto = segmentacao_facial.get("centro_rosto_px", (largura * 0.5, altura * 0.3))
    rx_rosto, ry_rosto = segmentacao_facial.get("raios_rosto_px", (largura * 0.15, altura * 0.18))

    if TEM_NUMPY and np is not None:
        arr_orig = np.asarray(grade, dtype=np.float32)
        m_facial = np.asarray(mapa_facial, dtype=np.float32)
        m_expr = np.asarray(mapa_prot_expr, dtype=np.float32)
        m_prot = np.asarray(mapa_protecao, dtype=np.float32)

        mapa_pele = gerar_mapa_pele_ycbcr(arr_orig, largura, altura, m_facial, retornar_numpy=True)
        mapa_rugas = calcular_mapa_rugas_e_sulcos(arr_orig, largura, altura, m_facial, retornar_numpy=True)
        raio_fino = max(1, min(2, int(round(min(largura, altura) * 0.004)) + 1))
        raio_medio = max(raio_fino + 1, min(6, int(round(min(largura, altura) * 0.012)) + 2))
        baixa_fina = np.asarray(separar_frequencias_faciais(arr_orig, largura, altura, raio_base=raio_fino), dtype=np.float32)
        baixa_media = np.asarray(separar_frequencias_faciais(arr_orig, largura, altura, raio_base=raio_medio), dtype=np.float32)

        prot_expr = m_expr * preserv_expressao
        peso_pele = np.maximum(0.25 * m_facial, mapa_pele)
        peso_efetivo = np.clip(peso_pele * (1.0 - m_prot) * (1.0 - prot_expr), 0.0, 1.0)
        ativo = (m_facial > 0.01) & (m_prot < 0.99) & (peso_efetivo > 0.01)
        pixels_processados = int(np.sum(ativo))

        alta = arr_orig - baixa_fina
        if direcao_etaria == "envelhecimento":
            ganho_poro = 0.25 + acentuacao_vincos * 0.55
            escurec = mapa_rugas * prof_sulco_env * 16.0
            novo = baixa_fina + (baixa_fina - baixa_media) * (0.12 * acentuacao_vincos) + alta * ganho_poro
            novo[:, :, 0] -= escurec * 0.95
            novo[:, :, 1] -= escurec
            novo[:, :, 2] -= escurec * 1.05
        else:
            ys = np.arange(altura, dtype=np.float32)[:, None]
            fator_zona = np.where(ys < cy_rosto + 0.05 * ry_rosto, suav_testa, suav_nasolabial)
            reducao_efetiva = np.clip(0.70 * reducao_rugas + 0.30 * fator_zona, 0.0, 1.0)
            fator_nivel = np.clip(correcao_manchas * 0.42 + reducao_efetiva * mapa_rugas * 0.76, 0.0, 0.86)[:, :, None]
            base = baixa_fina + (baixa_media - baixa_fina) * fator_nivel
            tex_fator = (preserv_poros * (1.0 - 0.28 * mapa_rugas * reducao_efetiva))[:, :, None]
            novo = base + alta * tex_fator

            sulco_mask = (mapa_rugas > 0.05) & (reducao_efetiva > 0.01)
            ganho_sulco = np.where(sulco_mask, mapa_rugas * reducao_efetiva * 14.0, 0.0)
            novo[:, :, 0] += ganho_sulco
            novo[:, :, 1] += ganho_sulco * 0.96
            novo[:, :, 2] += ganho_sulco * 0.88

        saida_np = np.where(
            ativo[:, :, None],
            np.clip(arr_orig + peso_efetivo[:, :, None] * (novo - arr_orig), 0.0, 255.0),
            arr_orig,
        ).astype(np.float32)

        operacoes.append(
            f"Separação em duas escalas ({direcao_etaria}, poros={preserv_poros:.2f}) em {pixels_processados} px"
        )

        # Passo B: Ajuste sutil de contorno facial via cv2.remap / NumPy
        if ajuste_contorno > 0.02:
            sinal_contorno = 1.0 if direcao_etaria != "envelhecimento" else -0.45
            grid_y, grid_x = np.meshgrid(
                np.arange(altura, dtype=np.float32),
                np.arange(largura, dtype=np.float32),
                indexing="ij",
            )
            dx = (grid_x - cx_rosto) / max(1.0, rx_rosto)
            dy = (grid_y - cy_rosto) / max(1.0, ry_rosto)
            r2 = dx * dx + dy * dy
            elegivel_c = (
                (grid_y >= cy_rosto - ry_rosto * 0.1)
                & (m_facial > 0.02)
                & (m_prot < 0.99)
                & (m_expr <= 0.4)
                & (r2 < 1.0)
            )
            peso_borda = np.where(
                elegivel_c,
                np.clip(m_facial * (1.0 - m_prot) * (1.0 - r2) * np.abs(dx), 0.0, 1.0),
                0.0,
            )
            fator_lift = ajuste_contorno * 0.065 * peso_borda * sinal_contorno
            map_x = np.clip(grid_x + (grid_x - cx_rosto) * fator_lift, 0.0, float(largura - 1)).astype(np.float32)
            map_y = np.clip(grid_y + ry_rosto * fator_lift * 0.45, 0.0, float(altura - 1)).astype(np.float32)

            if TEM_OPENCV and cv2 is not None:
                remapeada = cv2.remap(saida_np, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            elif TEM_SCIPY and sp_ndimage is not None:
                remapeada = np.stack(
                    [
                        sp_ndimage.map_coordinates(saida_np[:, :, c], [map_y, map_x], order=1, mode="nearest")
                        for c in range(3)
                    ],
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
                    (1 - fx) * (1 - fy) * saida_np[y0, x0]
                    + fx * (1 - fy) * saida_np[y0, x1]
                    + (1 - fx) * fy * saida_np[y1, x0]
                    + fx * fy * saida_np[y1, x1]
                ).astype(np.float32)

            saida_np = np.where(elegivel_c[:, :, None], remapeada, saida_np).astype(np.float32)
            operacoes.append(f"Ajuste suave de contorno facial/mandíbula ({direcao_etaria}, fator={ajuste_contorno:.2f})")

        # Proteção absoluta nas áreas bloqueadas
        saida_np = np.where(m_prot[:, :, None] >= 0.99, arr_orig, saida_np).astype(np.float32)
        grade_saida: Any = saida_np if isinstance(grade, np.ndarray) else saida_np.tolist()
        if isinstance(grade, list):
            for y in range(altura):
                for x in range(largura):
                    if float(m_prot[y, x]) >= 0.99:
                        grade_saida[y][x] = grade[y][x]

        return {
            "grade_saida": grade_saida,
            "executado": pixels_processados > 0,
            "pixels_processados": pixels_processados,
            "tempo_ms": round((time.perf_counter() - inicio) * 1000.0, 2),
            "operacoes": operacoes,
        }

    mapa_pele = gerar_mapa_pele_ycbcr(grade, largura, altura, mapa_facial)
    mapa_rugas = calcular_mapa_rugas_e_sulcos(grade, largura, altura, mapa_facial)
    raio_fino = max(1, min(2, int(round(min(largura, altura) * 0.004)) + 1))
    raio_medio = max(raio_fino + 1, min(6, int(round(min(largura, altura) * 0.012)) + 2))
    baixa_fina = separar_frequencias_faciais(grade, largura, altura, raio_base=raio_fino)
    baixa_media = separar_frequencias_faciais(grade, largura, altura, raio_base=raio_medio)

    saida = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    pixels_processados = 0

    for y in range(altura):
        na_testa_ou_olhos = y < cy_rosto + 0.05 * ry_rosto
        fator_zona = suav_testa if na_testa_ou_olhos else suav_nasolabial
        for x in range(largura):
            peso_masc = mapa_facial[y][x]
            if peso_masc <= 0.01:
                continue
            prot_bloq = mapa_protecao[y][x]
            if prot_bloq >= 0.99:
                continue

            prot_expr = mapa_prot_expr[y][x] * preserv_expressao
            peso_pele = max(0.25 * peso_masc, mapa_pele[y][x])
            peso_efetivo = clamp_valor(peso_pele * (1.0 - prot_bloq) * (1.0 - prot_expr), 0.0, 1.0)
            if peso_efetivo <= 0.01:
                continue

            orig_r, orig_g, orig_b = grade[y][x]
            fine_r, fine_g, fine_b = baixa_fina[y][x]
            med_r, med_g, med_b = baixa_media[y][x]

            alta_r = orig_r - fine_r
            alta_g = orig_g - fine_g
            alta_b = orig_b - fine_b
            ruga = mapa_rugas[y][x]

            if direcao_etaria == "envelhecimento":
                ganho_poro = 0.25 + acentuacao_vincos * 0.55
                escurec = ruga * prof_sulco_env * 16.0
                novo_r = fine_r + (fine_r - med_r) * (0.12 * acentuacao_vincos) + alta_r * ganho_poro - escurec * 0.95
                novo_g = fine_g + (fine_g - med_g) * (0.12 * acentuacao_vincos) + alta_g * ganho_poro - escurec
                novo_b = fine_b + (fine_b - med_b) * (0.12 * acentuacao_vincos) + alta_b * ganho_poro - escurec * 1.05
            else:
                reducao_efetiva = clamp_valor(0.70 * reducao_rugas + 0.30 * fator_zona, 0.0, 1.0)
                fator_nivelamento = clamp_valor(
                    correcao_manchas * 0.42 + reducao_efetiva * ruga * 0.76,
                    0.0,
                    0.86,
                )

                base_r = fine_r + (med_r - fine_r) * fator_nivelamento
                base_g = fine_g + (med_g - fine_g) * fator_nivelamento
                base_b = fine_b + (med_b - fine_b) * fator_nivelamento

                textura_fator = preserv_poros * (1.0 - 0.28 * ruga * reducao_efetiva)
                novo_r = base_r + alta_r * textura_fator
                novo_g = base_g + alta_g * textura_fator
                novo_b = base_b + alta_b * textura_fator

                if ruga > 0.05 and reducao_efetiva > 0.01:
                    ganho_sulco = ruga * reducao_efetiva * 14.0
                    novo_r += ganho_sulco
                    novo_g += ganho_sulco * 0.96
                    novo_b += ganho_sulco * 0.88

            saida[y][x][0] = clamp_valor(orig_r + peso_efetivo * (novo_r - orig_r), 0.0, 255.0)
            saida[y][x][1] = clamp_valor(orig_g + peso_efetivo * (novo_g - orig_g), 0.0, 255.0)
            saida[y][x][2] = clamp_valor(orig_b + peso_efetivo * (novo_b - orig_b), 0.0, 255.0)
            pixels_processados += 1

    operacoes.append(
        f"Separação em duas escalas ({direcao_etaria}, poros={preserv_poros:.2f}) em {pixels_processados} px"
    )

    if ajuste_contorno > 0.02:
        buffer_c = [[[px[0], px[1], px[2]] for px in linha] for linha in saida]
        sinal_contorno = 1.0 if direcao_etaria != "envelhecimento" else -0.45
        for y in range(altura):
            if y < cy_rosto - ry_rosto * 0.1:
                continue
            for x in range(largura):
                w_m = mapa_facial[y][x]
                if w_m <= 0.02 or mapa_protecao[y][x] >= 0.99:
                    continue
                if mapa_prot_expr[y][x] > 0.4:
                    continue
                dx = (x - cx_rosto) / max(1.0, rx_rosto)
                dy = (y - cy_rosto) / max(1.0, ry_rosto)
                r2 = dx * dx + dy * dy
                if r2 >= 1.0:
                    continue
                peso_borda = clamp_valor(w_m * (1.0 - mapa_protecao[y][x]) * (1.0 - r2) * abs(dx), 0.0, 1.0)
                fator_lift = ajuste_contorno * 0.065 * peso_borda * sinal_contorno
                src_x = clamp_valor(x + (x - cx_rosto) * fator_lift, 0.0, float(largura - 1))
                src_y = clamp_valor(y + ry_rosto * fator_lift * 0.45, 0.0, float(altura - 1))
                x0 = int(math.floor(src_x))
                y0 = int(math.floor(src_y))
                x1 = min(largura - 1, x0 + 1)
                y1 = min(altura - 1, y0 + 1)
                fx = src_x - x0
                fy = src_y - y0
                for c in range(3):
                    v00 = buffer_c[y0][x0][c]
                    v10 = buffer_c[y0][x1][c]
                    v01 = buffer_c[y1][x0][c]
                    v11 = buffer_c[y1][x1][c]
                    saida[y][x][c] = (
                        (1 - fx) * (1 - fy) * v00
                        + fx * (1 - fy) * v10
                        + (1 - fx) * fy * v01
                        + fx * fy * v11
                    )
        operacoes.append(f"Ajuste suave de contorno facial/mandíbula ({direcao_etaria}, fator={ajuste_contorno:.2f})")

    tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
    return {
        "grade_saida": saida,
        "executado": pixels_processados > 0,
        "pixels_processados": pixels_processados,
        "tempo_ms": tempo_ms,
        "operacoes": operacoes,
    }
