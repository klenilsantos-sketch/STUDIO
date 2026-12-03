# ==============================================================================
# Nome do arquivo: facial_rejuvenation.py
# Caminho: /engine/facial_rejuvenation.py
# Finalidade: Motor completo de Rejuvenescimento Facial em CPU local (offline).
#             Implementa separação de frequências (baixa frequência tonal + alta
#             frequência de micro-textura/poros), atenuação direcional de rugas
#             e linhas de expressão na testa, bochechas, queixo, mandíbula e
#             região periorbital, além de ajuste sutil do contorno facial sem
#             apagar a identidade nem a expressão da pessoa.
# O que ele controla:
#   - Separação de frequências (preserva poros e detalhes naturais)
#   - Redução controlada de rugas e sulcos de expressão
#   - Correção suave de manchas/desníveis de iluminação facial
#   - Ajuste radial conservador de contorno de bochechas/mandíbula
#   - Preservação de olhos, sobrancelhas e expressão labial
# Quais partes utilizam: engine/age_engine.py, Central de Personalização, Testes.
# Quais arquivos chama: engine/segmentation.py.
# Bibliotecas utilizadas: math, time, typing.
# ==============================================================================

import math
import time
from typing import Any, Dict, List

from engine.segmentation import (
    calcular_mapa_rugas_e_sulcos,
    clamp_valor,
    gerar_mapa_pele_ycbcr,
)


def separar_frequencias_faciais(
    grade: List[List[List[float]]],
    largura: int,
    altura: int,
    raio_base: int = 2,
) -> List[List[List[float]]]:
    """
    1. O que é essa função: Calculador de camada de baixa frequência facial (tom e iluminação) por média ponderada separável.
    2. Para que serve: Separar cor/iluminação/sulcos largos da micro-textura fina (poros = pixel original menos baixa frequência).
    3. O que ela faz na imagem: Não altera diretamente a foto; retorna matriz de baixa frequência usada na recomposição natural.
    4. Quando é executada: No início de executar_rejuvenescimento_facial dentro da máscara facial ativa.
    5. Quais dados recebe: grade RGB float, largura, altura e raio_base de suavização.
    6. Quais dados devolve: Matriz altura x largura x 3 com a camada de baixa frequência.
    7. Quais bibliotecas utiliza: math, typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: raio_base espacial.
    10. Quais restrições possui: Raio limitado a 1..6 px para manter desempenho em CPU móvel e não misturar bordas distantes.
    11. O que pode acontecer se for modificada: Raio muito pequeno não remove rugas; raio gigante cria halo ao redor do rosto.
    """
    r = max(1, min(6, int(raio_base)))
    # Passo horizontal separável com peso piramidal suave
    interm = [[[0.0, 0.0, 0.0] for _ in range(largura)] for _ in range(altura)]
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
            interm[y][x][0] = soma_r / soma_w
            interm[y][x][1] = soma_g / soma_w
            interm[y][x][2] = soma_b / soma_w

    baixa = [[[0.0, 0.0, 0.0] for _ in range(largura)] for _ in range(altura)]
    for y in range(altura):
        y_ini = max(0, y - r)
        y_fim = min(altura - 1, y + r)
        for x in range(largura):
            soma_r = soma_g = soma_b = soma_w = 0.0
            for yy in range(y_ini, y_fim + 1):
                w = float(r + 1 - abs(yy - y))
                px = interm[yy][x]
                soma_r += px[0] * w
                soma_g += px[1] * w
                soma_b += px[2] * w
                soma_w += w
            baixa[y][x][0] = soma_r / soma_w
            baixa[y][x][1] = soma_g / soma_w
            baixa[y][x][2] = soma_b / soma_w

    return baixa


def executar_rejuvenescimento_facial(
    grade: List[List[List[float]]],
    largura: int,
    altura: int,
    segmentacao_facial: Dict[str, Any],
    mapa_protecao: List[List[float]],
    params_rejuv: Dict[str, Any],
    intensidade_global: float = 1.0,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor principal do Rejuvenescimento Facial em CPU local.
    2. Para que serve: Reduzir rugas, atenuar olheiras/sulcos e suavizar contorno facial preservando poros e identidade.
    3. O que ela faz na imagem:
       a) Identifica pele facial (YCbCr) e sulcos/rugas dentro da máscara facial ativa.
       b) Aplica separação de frequências preservando a micro-textura natural dos poros.
       c) Protege núcleo dos olhos, sobrancelhas e lábios conforme 'preservacao_expressao'.
       d) Aplica leve levantamento/ajuste radial de bochecha e mandíbula na região inferior do rosto.
    4. Quando é executada: Etapa 10 do pipeline integrado, somente quando há máscara facial ativa e o módulo está habilitado.
    5. Quais dados recebe: grade RGB float, largura, altura, segmentacao_facial, mapa_protecao, params_rejuv, intensidade_global.
    6. Quais dados devolve: Dicionário com 'grade_saida', 'executado', 'pixels_processados', 'tempo_ms' e 'operacoes'.
    7. Quais bibliotecas utiliza: math, time, typing e engine.segmentation.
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

    mapa_pele = gerar_mapa_pele_ycbcr(grade, largura, altura, mapa_facial)
    mapa_rugas = calcular_mapa_rugas_e_sulcos(grade, largura, altura, mapa_facial)
    raio_fino = max(1, min(2, int(round(min(largura, altura) * 0.004)) + 1))
    raio_medio = max(raio_fino + 1, min(6, int(round(min(largura, altura) * 0.012)) + 2))
    baixa_fina = separar_frequencias_faciais(grade, largura, altura, raio_base=raio_fino)
    baixa_media = separar_frequencias_faciais(grade, largura, altura, raio_base=raio_medio)

    saida = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    pixels_processados = 0

    cx_rosto, cy_rosto = segmentacao_facial.get("centro_rosto_px", (largura * 0.5, altura * 0.3))
    rx_rosto, ry_rosto = segmentacao_facial.get("raios_rosto_px", (largura * 0.15, altura * 0.18))

    # Passo A: Separação em duas escalas (micro-poros vs sulcos médios) + direção etária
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

            # Camada de micro-poros naturais (escala fina)
            alta_r = orig_r - fine_r
            alta_g = orig_g - fine_g
            alta_b = orig_b - fine_b
            ruga = mapa_rugas[y][x]

            if direcao_etaria == "envelhecimento":
                # Envelhecimento realista sobre estrutura existente: aprofunda suavemente vincos reais e micro-relevo dérmico
                ganho_poro = 0.25 + acentuacao_vincos * 0.55
                escurec = ruga * prof_sulco_env * 16.0
                # Leve redução de homogeneidade na zona inferior e realce sutil de linhas existentes
                novo_r = fine_r + (fine_r - med_r) * (0.12 * acentuacao_vincos) + alta_r * ganho_poro - escurec * 0.95
                novo_g = fine_g + (fine_g - med_g) * (0.12 * acentuacao_vincos) + alta_g * ganho_poro - escurec
                novo_b = fine_b + (fine_b - med_b) * (0.12 * acentuacao_vincos) + alta_b * ganho_poro - escurec * 1.05
            else:
                # Rejuvenescimento: nivela sulcos médios mantendo poros finos e clareando sombras de rugas/olheiras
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

    # Passo B: Ajuste sutil e protegido do contorno facial (elevação no rejuvenescimento; relaxamento sutil ao envelhecer)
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
