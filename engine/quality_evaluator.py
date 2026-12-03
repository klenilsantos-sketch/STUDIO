# ==============================================================================
# Nome do arquivo: quality_evaluator.py
# Caminho: /engine/quality_evaluator.py
# Finalidade: Avaliador automático e objetivo da qualidade visual produzida
#             pelo motor em CPU local para todas as idades (1 a 60 anos).
#             Compara diretamente os pixels antes e depois da transformação para
#             medir preservação real de poros, identidade estrutural, suavidade
#             nas bordas das máscaras, consistência de iluminação e garantia
#             absoluta de que regiões bloqueadas não sofreram alteração.
# O que ele controla:
#   - Métrica de preservação de poros/micro-textura (anti-plastificação)
#   - Métrica de preservação da identidade e expressão em áreas faciais
#   - Métrica de suavidade de transição nas bordas das máscaras
#   - Métrica de consistência de iluminação entre pele facial e corporal
#   - Auditoria pixel a pixel de invariância nas regiões bloqueadas
# Quais partes utilizam: engine/age_engine.py, Relatórios, tests/test_studio_cpu.py.
# Bibliotecas utilizadas: math, typing.
# ==============================================================================

import math
from typing import Any, Dict, List, Optional


def _luma(px: List[float]) -> float:
    """
    1. O que é essa função: Conversor simples de pixel RGB para luminância perceptual (Rec. 601).
    2. Para que serve: Calcular brilho local para métricas de textura, borda e estrutura sem alocar matrizes extras.
    3. O que ela faz na imagem: Não altera pixels; retorna float entre 0 e 255.
    4. Quando é executada: Durante todas as medições estatísticas de avaliar_qualidade_transformacao.
    5. Quais dados recebe: Lista ou tupla [R, G, B].
    6. Quais dados devolve: Luminância escalar em float.
    7. Quais bibliotecas utiliza: Nenhuma (aritmética nativa).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Coeficientes padrão 0.299 / 0.587 / 0.114.
    10. Quais restrições possui: Espera pelo menos 3 canais numéricos no pixel.
    11. O que pode acontecer se for modificada: Altera levemente a sensibilidade das métricas de contraste.
    """
    return 0.299 * float(px[0]) + 0.587 * float(px[1]) + 0.114 * float(px[2])


def avaliar_qualidade_transformacao(
    grade_original: List[List[List[float]]],
    grade_final: List[List[List[float]]],
    largura: int,
    altura: int,
    mapa_editavel: List[List[float]],
    mapa_protecao: List[List[float]],
    mapa_facial: Optional[List[List[float]]] = None,
    mapa_expressao: Optional[List[List[float]]] = None,
    regioes_ajustadas: Optional[List[str]] = None,
    tempo_ms: float = 0.0,
    pico_memoria_kb: float = 0.0,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Auditor matemático real da qualidade da imagem gerada em CPU local.
    2. Para que serve: Medir objetivamente se a transformação preservou poros, identidade, iluminação e bordas naturais sem violar bloqueios.
    3. O que ela faz na imagem: Não altera pixels; lê grade_original e grade_final para produzir métricas e observações honestas.
    4. Quando é executada: Ao final de generate_age_image (Etapa 14/15) antes de montar o relatório técnico.
    5. Quais dados recebe: grade_original, grade_final, largura, altura, mapas editável/proteção/facial/expressão, regiões e desempenho.
    6. Quais dados devolve: Dicionário com pontuações (0..1 e 0..100), contagem de pixels bloqueados alterados e observações honestas.
    7. Quais bibliotecas utiliza: math, typing.
    8. Quais outras funções chama: _luma.
    9. Quais parâmetros controla: Limiares de classificação ('alta_qualidade_cpu', 'boa_com_ressalvas', 'revisao_recomendada').
    10. Quais restrições possui: Nunca mascara perda de textura ou halo nas bordas; reporta exatamente o que mediu nos pixels.
    11. O que pode acontecer se for modificada: Reduzir rigor das fórmulas pode esconder aspecto plastificado ou desvios em bloqueios.
    """
    pixels_bloqueados_alterados = 0
    pixels_editados_considerados = 0

    # 1. Variância local de alta frequência (Laplaciano 3x3) antes e depois dentro de área editável
    lap_orig_soma = 0.0
    lap_final_soma = 0.0
    cont_textura = 0

    # 2. Correlação estrutural e baixa frequência na região facial/identidade
    soma_xo = 0.0
    soma_xf = 0.0
    soma_xo2 = 0.0
    soma_xf2 = 0.0
    soma_xoxf = 0.0
    cont_ident = 0

    # 3. Gradiente na faixa de transição da máscara (0.05 < w < 0.60) vs interior
    grad_borda_soma = 0.0
    cont_borda = 0
    grad_interior_soma = 0.0
    cont_interior = 0

    # 4. Consistência regional de iluminação na área editável (desvio de blocos locais)
    lumas_orig: List[float] = []
    lumas_final: List[float] = []

    for y in range(altura):
        for x in range(largura):
            prot = mapa_protecao[y][x]
            edit = mapa_editavel[y][x]

            if prot >= 0.99:
                p_o = grade_original[y][x]
                p_f = grade_final[y][x]
                if (
                    abs(float(p_o[0]) - float(p_f[0])) > 0.5
                    or abs(float(p_o[1]) - float(p_f[1])) > 0.5
                    or abs(float(p_o[2]) - float(p_f[2])) > 0.5
                ):
                    pixels_bloqueados_alterados += 1
                continue

            if edit > 0.05:
                pixels_editados_considerados += 1

            if 1 <= x < largura - 1 and 1 <= y < altura - 1 and edit > 0.15:
                lo_c = _luma(grade_original[y][x])
                lf_c = _luma(grade_final[y][x])

                lap_o = abs(
                    4.0 * lo_c
                    - _luma(grade_original[y - 1][x])
                    - _luma(grade_original[y + 1][x])
                    - _luma(grade_original[y][x - 1])
                    - _luma(grade_original[y][x + 1])
                )
                lap_f = abs(
                    4.0 * lf_c
                    - _luma(grade_final[y - 1][x])
                    - _luma(grade_final[y + 1][x])
                    - _luma(grade_final[y][x - 1])
                    - _luma(grade_final[y][x + 1])
                )
                lap_orig_soma += lap_o
                lap_final_soma += lap_f
                cont_textura += 1

                lumas_orig.append(lo_c)
                lumas_final.append(lf_c)

                grad_f = 0.5 * (
                    abs(lf_c - _luma(grade_final[y][x - 1]))
                    + abs(lf_c - _luma(grade_final[y - 1][x]))
                )
                if 0.05 < edit < 0.60:
                    grad_borda_soma += grad_f
                    cont_borda += 1
                elif edit >= 0.60:
                    grad_interior_soma += grad_f
                    cont_interior += 1

            # Região prioritária para preservação de identidade (rosto / expressão)
            peso_face = mapa_facial[y][x] if mapa_facial is not None else edit
            peso_expr = mapa_expressao[y][x] if mapa_expressao is not None else 0.0
            if prot < 0.99 and (peso_face > 0.20 or peso_expr > 0.20):
                lo = _luma(grade_original[y][x])
                lf = _luma(grade_final[y][x])
                soma_xo += lo
                soma_xf += lf
                soma_xo2 += lo * lo
                soma_xf2 += lf * lf
                soma_xoxf += lo * lf
                cont_ident += 1

    # Cálculo da preservação de poros/micro-textura
    if cont_textura > 0 and lap_orig_soma > 1e-3:
        razao_lap = lap_final_soma / lap_orig_soma
        # Penaliza apenas se houve apagamento forte (<0.55) ou super-sharpen artificial (>1.85)
        if razao_lap <= 1.0:
            preservacao_poros = max(0.0, min(1.0, razao_lap))
        else:
            preservacao_poros = max(0.25, min(1.0, 1.0 - (razao_lap - 1.15) * 0.65))
    else:
        preservacao_poros = 1.0 if pixels_editados_considerados == 0 else 0.85

    # Cálculo da preservação estrutural da identidade (correlação de Pearson normalizada)
    preservacao_identidade = 1.0
    if cont_ident >= 4:
        mu_o = soma_xo / cont_ident
        mu_f = soma_xf / cont_ident
        var_o = max(0.0, soma_xo2 / cont_ident - mu_o * mu_o)
        var_f = max(0.0, soma_xf2 / cont_ident - mu_f * mu_f)
        cov = (soma_xoxf / cont_ident) - mu_o * mu_f
        denom = math.sqrt(var_o * var_f)
        if denom > 1e-4:
            corr = max(-1.0, min(1.0, cov / denom))
            preservacao_identidade = max(0.0, min(1.0, 0.5 + 0.5 * corr))
        else:
            diff_med = abs(mu_o - mu_f)
            preservacao_identidade = max(0.0, min(1.0, 1.0 - diff_med / 128.0))

    # Cálculo da suavidade de transição nas bordas de máscara
    if cont_borda > 0 and cont_interior > 0:
        g_borda = grad_borda_soma / cont_borda
        g_int = max(1.0, grad_interior_soma / cont_interior)
        salto = max(0.0, (g_borda - g_int) / (g_int + 12.0))
        suavidade_transicoes = max(0.0, min(1.0, 1.0 - salto * 0.75))
    else:
        suavidade_transicoes = 1.0

    # Consistência de iluminação na área editada
    if len(lumas_orig) >= 4:
        mo = sum(lumas_orig) / len(lumas_orig)
        mf = sum(lumas_final) / len(lumas_final)
        vo = math.sqrt(sum((v - mo) ** 2 for v in lumas_orig) / len(lumas_orig))
        vf = math.sqrt(sum((v - mf) ** 2 for v in lumas_final) / len(lumas_final))
        desvio_delta = abs(vf - vo) / max(12.0, vo + 12.0)
        shift_medio = abs(mf - mo) / 140.0
        consistencia_iluminacao = max(0.0, min(1.0, 1.0 - 0.55 * desvio_delta - 0.45 * shift_medio))
    else:
        consistencia_iluminacao = 1.0

    invariancia_bloqueadas = pixels_bloqueados_alterados == 0
    nota_base = (
        preservacao_poros * 0.30
        + preservacao_identidade * 0.32
        + suavidade_transicoes * 0.20
        + consistencia_iluminacao * 0.18
    ) * 100.0
    if not invariancia_bloqueadas:
        nota_base = min(nota_base, 35.0)
    pontuacao_geral = round(max(0.0, min(100.0, nota_base)), 1)

    if not invariancia_bloqueadas:
        classificacao = "revisao_recomendada"
    elif pontuacao_geral >= 78.0:
        classificacao = "alta_qualidade_cpu"
    elif pontuacao_geral >= 58.0:
        classificacao = "boa_com_ressalvas"
    else:
        classificacao = "revisao_recomendada"

    observacoes: List[str] = []
    if invariancia_bloqueadas:
        observacoes.append("Áreas bloqueadas permaneceram 100% intactas (0 pixels violados).")
    else:
        observacoes.append(
            f"ALERTA: {pixels_bloqueados_alterados} pixel(s) em área bloqueada sofreram alteração indevida."
        )

    if preservacao_poros < 0.55:
        observacoes.append(
            f"Micro-textura/poros reduzida ({preservacao_poros:.2f}); considere elevar 'preservacao_poros' ou 'preservacao_textura'."
        )
    else:
        observacoes.append(f"Poros e micro-textura natural preservados (índice {preservacao_poros:.2f}).")

    if suavidade_transicoes < 0.70:
        observacoes.append(
            f"Gradiente elevado nas bordas de máscara ({suavidade_transicoes:.2f}); aumente 'margem_px' ou 'suavizacao_borda'."
        )

    if regioes_ajustadas:
        observacoes.append(f"Regiões corporais/faciais processadas: {len(regioes_ajustadas)}.")

    return {
        "pontuacao_geral": pontuacao_geral,
        "classificacao": classificacao,
        "preservacao_textura_poros": round(preservacao_poros, 4),
        "preservacao_identidade_estrutural": round(preservacao_identidade, 4),
        "suavidade_transicoes": round(suavidade_transicoes, 4),
        "consistencia_iluminacao": round(consistencia_iluminacao, 4),
        "pixels_bloqueados_alterados": pixels_bloqueados_alterados,
        "invariancia_areas_bloqueadas": invariancia_bloqueadas,
        "pixels_editados_avaliados": pixels_editados_considerados,
        "tempo_ms": round(float(tempo_ms), 2),
        "pico_memoria_kb": round(float(pico_memoria_kb), 2),
        "observacoes_honestas": observacoes,
    }
