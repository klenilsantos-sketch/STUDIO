# ==============================================================================
# Nome do arquivo: hair_engine.py
# Caminho: /engine/hair_engine.py
# Finalidade: Motor de Cabelo em CPU local para o STUDIO ANDROID CPU.
#             Detecta contorno/energia capilar, ajusta volume e silhueta dentro
#             das máscaras de cabelo, modifica tonalidade/cor (inclusive redução
#             de fios brancos preservando brilho natural especular), melhora a
#             definição dos fios por filtro passa-alta direcional e suaviza
#             pequenas falhas de contorno.
# O que ele controla:
#   - Ajuste seguro de volume capilar sem distorcer o rosto
#   - Modificação tonal/pigmentação com preservação de reflexos luminosos
#   - Aprimoramento de textura e definição de fios
#   - Preenchimento leve de falhas internas no contorno capilar
# Quais partes utilizam: engine/age_engine.py, Central de Personalização, Testes.
# Quais arquivos chama: engine/segmentation.py.
# Bibliotecas utilizadas: math, time, typing.
# ==============================================================================

import math
import time
from typing import Any, Dict, List

from engine.segmentation import clamp_valor


def ajustar_volume_capilar(
    grade: List[List[List[float]]],
    largura: int,
    altura: int,
    segmentacao_cabelo: Dict[str, Any],
    mapa_protecao: List[List[float]],
    ajuste_volume: float,
) -> List[List[List[float]]]:
    """
    1. O que é essa função: Deformador radial suave de volume exclusivamente dentro das máscaras capilares.
    2. Para que serve: Aumentar ou conter ligeiramente o volume do cabelo conforme perfil/idade ou ajuste do usuário.
    3. O que ela faz na imagem: Remapeia coordenadas inversas bilinearmente a partir do centro da massa capilar protegendo áreas bloqueadas.
    4. Quando é executada: Primeiro passo de executar_motor_cabelo quando ajuste_volume != 0.
    5. Quais dados recebe: grade RGB float, largura, altura, segmentacao_cabelo, mapa_protecao e ajuste_volume (-0.30..+0.30).
    6. Quais dados devolve: Matriz RGB float com volume ajustado.
    7. Quais bibliotecas utiliza: math, typing.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: Fator ajuste_volume limitado por segurança a [-0.25, +0.25].
    10. Quais restrições possui: Nunca deforma pixels fora de mapa_cabelo ou com mapa_protecao >= 0.99.
    11. O que pode acontecer se for modificada: Sem o teto de 0.25 pode puxar orelhas ou testa junto com o cabelo.
    """
    fator = clamp_valor(ajuste_volume, -0.25, 0.25)
    if abs(fator) <= 0.005:
        return grade

    mapa_cabelo = segmentacao_cabelo["mapa_cabelo"]
    mascaras_cap = segmentacao_cabelo.get("mascaras_capilares", [])
    if not mascaras_cap:
        return grade

    cx = sum(float(m.get("centro_x", 0.5)) * largura for m in mascaras_cap) / len(mascaras_cap)
    cy = sum(float(m.get("centro_y", 0.2)) * altura for m in mascaras_cap) / len(mascaras_cap)

    saida = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    escala = 1.0 + fator

    for y in range(altura):
        for x in range(largura):
            w_c = mapa_cabelo[y][x]
            if w_c <= 0.01 or mapa_protecao[y][x] >= 0.99:
                continue
            peso = clamp_valor(w_c * (1.0 - mapa_protecao[y][x]), 0.0, 1.0)
            src_x = clamp_valor(x + peso * ((cx + (x - cx) / escala) - x), 0.0, float(largura - 1))
            src_y = clamp_valor(y + peso * ((cy + (y - cy) / escala) - y), 0.0, float(altura - 1))

            x0 = int(math.floor(src_x))
            y0 = int(math.floor(src_y))
            x1 = min(largura - 1, x0 + 1)
            y1 = min(altura - 1, y0 + 1)
            fx = src_x - x0
            fy = src_y - y0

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

    return saida


def executar_motor_cabelo(
    grade: List[List[List[float]]],
    largura: int,
    altura: int,
    segmentacao_cabelo: Dict[str, Any],
    mapa_protecao: List[List[float]],
    params_cabelo: Dict[str, Any],
    intensidade_global: float = 1.0,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Controlador completo do Motor de Cabelo em CPU local.
    2. Para que serve: Tratar contorno, volume, tonalidade/pigmentação, fios grisalhos e nitidez dos fios capilares.
    3. O que ela faz na imagem:
       a) Ajusta volume dentro da máscara capilar respeitando áreas protegidas.
       b) Modifica cor/redução de fios brancos preservando brilho especular para não artificializar.
       c) Aplica realce direcional nos fios conforme energia de borda local.
       d) Preenche micro-falhas isoladas de contorno próximas à borda da máscara.
    4. Quando é executada: Etapa 11 do pipeline integrado quando há máscaras capilares ativas.
    5. Quais dados recebe: grade RGB float, largura, altura, segmentacao_cabelo, mapa_protecao, params_cabelo, intensidade_global.
    6. Quais dados devolve: Dicionário com 'grade_saida', 'executado', 'pixels_processados', 'tempo_ms' e 'operacoes'.
    7. Quais bibliotecas utiliza: time, typing e engine.segmentation.
    8. Quais outras funções chama: ajustar_volume_capilar, clamp_valor.
    9. Quais parâmetros controla: ajuste_volume, intensidade_cor, reducao_fios_brancos, tom_alvo_rgb, definicao_fios, correcao_contorno.
    10. Quais restrições possui: Só atua dentro das máscaras capilares pintadas; preserva identidade e reflexos luminosos reais.
    11. O que pode acontecer se for modificada: Tingir sem preservar brilho especular deixa os fios com aparência de tinta chapada.
    """
    inicio = time.perf_counter()
    operacoes: List[str] = []

    if not segmentacao_cabelo.get("tem_cabelo", False):
        return {
            "grade_saida": grade,
            "executado": False,
            "pixels_processados": 0,
            "tempo_ms": 0.0,
            "operacoes": ["Motor de cabelo ignorado: nenhuma máscara capilar ativa pintada."],
        }

    mapa_cabelo = segmentacao_cabelo["mapa_cabelo"]
    mapa_brilho = segmentacao_cabelo["mapa_brilho_especular"]
    mapa_energia = segmentacao_cabelo["mapa_energia_fios"]

    direcao_etaria = str(params_cabelo.get("direcao_etaria", "rejuvenescimento"))
    ajuste_vol = clamp_valor(float(params_cabelo.get("ajuste_volume", 0.05)) * intensidade_global, -0.25, 0.25)
    intens_cor = clamp_valor(float(params_cabelo.get("intensidade_cor", 0.35)) * intensidade_global, 0.0, 1.0)
    reducao_brancos = clamp_valor(float(params_cabelo.get("reducao_fios_brancos", 0.45)) * intensidade_global, 0.0, 1.0)
    prateamento = clamp_valor(float(params_cabelo.get("prateamento_progressivo", 0.0)) * intensidade_global, 0.0, 0.85)
    def_fios = clamp_valor(float(params_cabelo.get("definicao_fios", 0.45)) * intensidade_global, 0.0, 1.0)
    corr_contorno = clamp_valor(float(params_cabelo.get("correcao_contorno", 0.35)) * intensidade_global, 0.0, 1.0)
    tom_alvo = params_cabelo.get("tom_alvo_rgb", [58, 42, 32])
    alvo_r, alvo_g, alvo_b = float(tom_alvo[0]), float(tom_alvo[1]), float(tom_alvo[2])

    trabalho = ajustar_volume_capilar(grade, largura, altura, segmentacao_cabelo, mapa_protecao, ajuste_vol)
    if abs(ajuste_vol) > 0.005:
        operacoes.append(f"Ajuste seguro de volume capilar (fator={ajuste_vol:+.2f})")

    saida = [[[px[0], px[1], px[2]] for px in linha] for linha in trabalho]
    pixels_processados = 0

    for y in range(1, altura - 1):
        for x in range(1, largura - 1):
            w_c = mapa_cabelo[y][x]
            if w_c <= 0.01 or mapa_protecao[y][x] >= 0.99:
                continue
            peso = clamp_valor(w_c * (1.0 - mapa_protecao[y][x]), 0.0, 1.0)
            r, g, b = trabalho[y][x]
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            brilho_spec = mapa_brilho[y][x]

            if direcao_etaria == "envelhecimento" and prateamento > 0.02:
                # Prateamento seletivo ponderado pela textura dos fios preservando brilho especular
                fator_prata = clamp_valor(
                    prateamento * (0.45 + 0.55 * mapa_energia[y][x]) * (1.0 - 0.65 * brilho_spec),
                    0.0,
                    0.78,
                )
                luma_gris = clamp_valor(luma * (1.0 + 0.32 * prateamento) + 18.0 * prateamento, 0.0, 232.0)
                nr = r + fator_prata * (luma_gris - r)
                ng = g + fator_prata * (luma_gris - g)
                nb = b + fator_prata * (luma_gris * 0.99 - b)
            else:
                # 1. Ajuste tonal e redução de fios brancos/acinzentados (baixa saturação + alta luminância)
                max_c = max(r, g, b)
                min_c = min(r, g, b)
                saturacao = (max_c - min_c) / max(1.0, max_c)
                eh_grisalho = clamp_valor((1.0 - saturacao * 2.5) * clamp_valor((luma - 100.0) / 80.0, 0.0, 1.0), 0.0, 1.0)

                fator_cor = clamp_valor(
                    (intens_cor * 0.45 + reducao_brancos * eh_grisalho * 0.65) * (1.0 - 0.72 * brilho_spec),
                    0.0,
                    0.78,
                )

                # Preserva variação luminosa relativa dos fios ao aplicar tom alvo
                escala_luma_alvo = max(0.35, min(1.8, luma / max(20.0, 0.299 * alvo_r + 0.587 * alvo_g + 0.114 * alvo_b)))
                cor_pig_r = alvo_r * escala_luma_alvo
                cor_pig_g = alvo_g * escala_luma_alvo
                cor_pig_b = alvo_b * escala_luma_alvo

                nr = r + fator_cor * (cor_pig_r - r)
                ng = g + fator_cor * (cor_pig_g - g)
                nb = b + fator_cor * (cor_pig_b - b)

            # 2. Definição de fios via filtro passa-alta local ponderado pela energia direcional
            if def_fios > 0.02:
                med_r = 0.25 * (trabalho[y - 1][x][0] + trabalho[y + 1][x][0] + trabalho[y][x - 1][0] + trabalho[y][x + 1][0])
                med_g = 0.25 * (trabalho[y - 1][x][1] + trabalho[y + 1][x][1] + trabalho[y][x - 1][1] + trabalho[y][x + 1][1])
                med_b = 0.25 * (trabalho[y - 1][x][2] + trabalho[y + 1][x][2] + trabalho[y][x - 1][2] + trabalho[y][x + 1][2])
                ganho_fio = def_fios * (0.35 + 0.65 * mapa_energia[y][x]) * 0.48
                nr += (r - med_r) * ganho_fio
                ng += (g - med_g) * ganho_fio
                nb += (b - med_b) * ganho_fio

            # 3. Correção suave de micro-falhas na borda interna do contorno capilar
            if corr_contorno > 0.02 and w_c < 0.7:
                viz_r = 0.5 * (trabalho[y][x - 1][0] + trabalho[y][x + 1][0])
                viz_g = 0.5 * (trabalho[y][x - 1][1] + trabalho[y][x + 1][1])
                viz_b = 0.5 * (trabalho[y][x - 1][2] + trabalho[y][x + 1][2])
                mix_borda = corr_contorno * 0.25
                nr = nr + mix_borda * (viz_r - nr)
                ng = ng + mix_borda * (viz_g - ng)
                nb = nb + mix_borda * (viz_b - nb)

            saida[y][x][0] = clamp_valor(r + peso * (nr - r), 0.0, 255.0)
            saida[y][x][1] = clamp_valor(g + peso * (ng - g), 0.0, 255.0)
            saida[y][x][2] = clamp_valor(b + peso * (nb - b), 0.0, 255.0)
            pixels_processados += 1

    operacoes.append(
        f"Processamento capilar ({direcao_etaria}: tonalidade + fios + contorno) em {pixels_processados} px preservando reflexos"
    )

    tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
    return {
        "grade_saida": saida,
        "executado": pixels_processados > 0,
        "pixels_processados": pixels_processados,
        "tempo_ms": tempo_ms,
        "operacoes": operacoes,
    }
