# ==============================================================================
# Nome do arquivo: quality_evaluator.py
# Caminho: /engine/quality_evaluator.py
# Finalidade: Avaliador automático e objetivo da qualidade visual produzida
#             pelo motor em CPU local para todas as idades (1 a 60 anos).
#             Compara diretamente os pixels antes e depois da transformação para
#             medir preservação real de poros, identidade estrutural (incluindo
#             SSIM via scikit-image quando disponível), suavidade nas bordas das
#             máscaras, consistência de iluminação e garantia absoluta de que
#             regiões bloqueadas não sofreram alteração.
# O que ele controla:
#   - Métrica de preservação de poros/micro-textura (anti-plastificação)
#   - Métrica de preservação da identidade e expressão em áreas faciais
#   - Métrica de suavidade de transição nas bordas das máscaras
#   - Métrica de consistência de iluminação entre pele facial e corporal
#   - Auditoria pixel a pixel de invariância nas regiões bloqueadas
# Quais partes utilizam: engine/age_engine.py, Relatórios, tests/test_studio_cpu.py.
# Bibliotecas utilizadas: math, typing, numpy, scikit-image (SSIM).
# ==============================================================================

import math
from typing import Any, Dict, List, Optional

try:
    import numpy as np  # type: ignore
    TEM_NUMPY = True
except ImportError:
    np = None  # type: ignore
    TEM_NUMPY = False

try:
    from skimage.metrics import structural_similarity as sk_ssim  # type: ignore
    TEM_SKIMAGE = True
except ImportError:
    sk_ssim = None  # type: ignore
    TEM_SKIMAGE = False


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
    grade_original: Any,
    grade_final: Any,
    largura: int,
    altura: int,
    mapa_editavel: Any,
    mapa_protecao: Any,
    mapa_facial: Optional[Any] = None,
    mapa_expressao: Optional[Any] = None,
    regioes_ajustadas: Optional[List[str]] = None,
    tempo_ms: float = 0.0,
    pico_memoria_kb: float = 0.0,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Auditor matemático real da qualidade da imagem gerada em CPU local.
    2. Para que serve: Medir objetivamente se a transformação preservou poros, identidade (com SSIM via scikit-image), iluminação e bordas naturais sem violar bloqueios.
    3. O que ela faz na imagem: Não altera pixels; lê grade_original e grade_final para produzir métricas e observações honestas.
    4. Quando é executada: Ao final de generate_age_image (Etapa 14/15) antes de montar o relatório técnico.
    5. Quais dados recebe: grade_original, grade_final, largura, altura, mapas editável/proteção/facial/expressão, regiões e desempenho.
    6. Quais dados devolve: Dicionário com pontuações (0..1 e 0..100), índice SSIM quando aplicável, contagem de pixels bloqueados alterados e observações honestas.
    7. Quais bibliotecas utiliza: math, typing, numpy e scikit-image (structural_similarity) quando disponíveis.
    8. Quais outras funções chama: _luma.
    9. Quais parâmetros controla: Limiares de classificação ('alta_qualidade_cpu', 'boa_com_ressalvas', 'revisao_recomendada').
    10. Quais restrições possui: Nunca mascara perda de textura ou halo nas bordas; reporta exatamente o que mediu nos pixels.
    11. O que pode acontecer se for modificada: Reduzir rigor das fórmulas pode esconder aspecto plastificado ou desvios em bloqueios.
    """
    ssim_global: Optional[float] = None

    if TEM_NUMPY and np is not None and altura >= 3 and largura >= 3:
        orig_np = np.asarray(grade_original, dtype=np.float32)
        fin_np = np.asarray(grade_final, dtype=np.float32)
        edit_np = np.asarray(mapa_editavel, dtype=np.float32)
        prot_np = np.asarray(mapa_protecao, dtype=np.float32)

        bloq_mask = prot_np >= 0.99
        diff_bloq = np.max(np.abs(orig_np - fin_np), axis=2) > 0.5
        pixels_bloqueados_alterados = int(np.sum(bloq_mask & diff_bloq))
        pixels_editados_considerados = int(np.sum((~bloq_mask) & (edit_np > 0.05)))

        lo = 0.299 * orig_np[:, :, 0] + 0.587 * orig_np[:, :, 1] + 0.114 * orig_np[:, :, 2]
        lf = 0.299 * fin_np[:, :, 0] + 0.587 * fin_np[:, :, 1] + 0.114 * fin_np[:, :, 2]

        tex_mask = (~bloq_mask[1:-1, 1:-1]) & (edit_np[1:-1, 1:-1] > 0.15)
        cont_textura = int(np.sum(tex_mask))
        if cont_textura > 0:
            lap_o = np.abs(
                4.0 * lo[1:-1, 1:-1]
                - lo[:-2, 1:-1]
                - lo[2:, 1:-1]
                - lo[1:-1, :-2]
                - lo[1:-1, 2:]
            )
            lap_f = np.abs(
                4.0 * lf[1:-1, 1:-1]
                - lf[:-2, 1:-1]
                - lf[2:, 1:-1]
                - lf[1:-1, :-2]
                - lf[1:-1, 2:]
            )
            lap_orig_soma = float(np.sum(lap_o[tex_mask]))
            lap_final_soma = float(np.sum(lap_f[tex_mask]))
        else:
            lap_orig_soma = 0.0
            lap_final_soma = 0.0

        if cont_textura > 0 and lap_orig_soma > 1e-3:
            razao_lap = lap_final_soma / lap_orig_soma
            if razao_lap <= 1.0:
                preservacao_poros = max(0.0, min(1.0, razao_lap))
            else:
                preservacao_poros = max(0.25, min(1.0, 1.0 - (razao_lap - 1.15) * 0.65))
        else:
            preservacao_poros = 1.0 if pixels_editados_considerados == 0 else 0.85

        # Identidade estrutural
        peso_face = np.asarray(mapa_facial, dtype=np.float32) if mapa_facial is not None else edit_np
        peso_expr = np.asarray(mapa_expressao, dtype=np.float32) if mapa_expressao is not None else np.zeros_like(edit_np)
        ident_mask = (~bloq_mask) & ((peso_face > 0.20) | (peso_expr > 0.20))
        cont_ident = int(np.sum(ident_mask))
        preservacao_identidade = 1.0
        if cont_ident >= 4:
            xo = lo[ident_mask]
            xf = lf[ident_mask]
            mu_o = float(np.mean(xo))
            mu_f = float(np.mean(xf))
            var_o = float(np.var(xo))
            var_f = float(np.var(xf))
            denom = math.sqrt(max(0.0, var_o * var_f))
            if denom > 1e-4:
                cov = float(np.mean((xo - mu_o) * (xf - mu_f)))
                corr = max(-1.0, min(1.0, cov / denom))
                preservacao_identidade = max(0.0, min(1.0, 0.5 + 0.5 * corr))
            else:
                preservacao_identidade = max(0.0, min(1.0, 1.0 - abs(mu_o - mu_f) / 128.0))

        if TEM_SKIMAGE and sk_ssim is not None and min(altura, largura) >= 7:
            ssim_global = float(sk_ssim(lo, lf, data_range=255.0))
            preservacao_identidade = max(0.0, min(1.0, 0.75 * preservacao_identidade + 0.25 * max(0.0, ssim_global)))

        # Gradiente na faixa de transição vs interior
        grad_f = 0.5 * (
            np.abs(lf[1:-1, 1:-1] - lf[1:-1, :-2])
            + np.abs(lf[1:-1, 1:-1] - lf[:-2, 1:-1])
        )
        borda_mask = tex_mask & (edit_np[1:-1, 1:-1] > 0.05) & (edit_np[1:-1, 1:-1] < 0.60)
        int_mask = tex_mask & (edit_np[1:-1, 1:-1] >= 0.60)
        cont_borda = int(np.sum(borda_mask))
        cont_interior = int(np.sum(int_mask))
        if cont_borda > 0 and cont_interior > 0:
            g_borda = float(np.mean(grad_f[borda_mask]))
            g_int = max(1.0, float(np.mean(grad_f[int_mask])))
            salto = max(0.0, (g_borda - g_int) / (g_int + 12.0))
            suavidade_transicoes = max(0.0, min(1.0, 1.0 - salto * 0.75))
        else:
            suavidade_transicoes = 1.0

        # Consistência de iluminação
        if cont_textura >= 4:
            lo_t = lo[1:-1, 1:-1][tex_mask]
            lf_t = lf[1:-1, 1:-1][tex_mask]
            mo = float(np.mean(lo_t))
            mf = float(np.mean(lf_t))
            vo = float(np.std(lo_t))
            vf = float(np.std(lf_t))
            desvio_delta = abs(vf - vo) / max(12.0, vo + 12.0)
            shift_medio = abs(mf - mo) / 140.0
            consistencia_iluminacao = max(0.0, min(1.0, 1.0 - 0.55 * desvio_delta - 0.45 * shift_medio))
        else:
            consistencia_iluminacao = 1.0
    else:
        pixels_bloqueados_alterados = 0
        pixels_editados_considerados = 0
        lap_orig_soma = 0.0
        lap_final_soma = 0.0
        cont_textura = 0
        soma_xo = 0.0
        soma_xf = 0.0
        soma_xo2 = 0.0
        soma_xf2 = 0.0
        soma_xoxf = 0.0
        cont_ident = 0
        grad_borda_soma = 0.0
        cont_borda = 0
        grad_interior_soma = 0.0
        cont_interior = 0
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

        if cont_textura > 0 and lap_orig_soma > 1e-3:
            razao_lap = lap_final_soma / lap_orig_soma
            if razao_lap <= 1.0:
                preservacao_poros = max(0.0, min(1.0, razao_lap))
            else:
                preservacao_poros = max(0.25, min(1.0, 1.0 - (razao_lap - 1.15) * 0.65))
        else:
            preservacao_poros = 1.0 if pixels_editados_considerados == 0 else 0.85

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

        if cont_borda > 0 and cont_interior > 0:
            g_borda = grad_borda_soma / cont_borda
            g_int = max(1.0, grad_interior_soma / cont_interior)
            salto = max(0.0, (g_borda - g_int) / (g_int + 12.0))
            suavidade_transicoes = max(0.0, min(1.0, 1.0 - salto * 0.75))
        else:
            suavidade_transicoes = 1.0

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

    if ssim_global is not None:
        observacoes.append(f"Similaridade estrutural SSIM (scikit-image): {ssim_global:.4f}.")

    if suavidade_transicoes < 0.70:
        observacoes.append(
            f"Gradiente elevado nas bordas de máscara ({suavidade_transicoes:.2f}); aumente 'margem_px' ou 'suavizacao_borda'."
        )

    if regioes_ajustadas:
        observacoes.append(f"Regiões corporais/faciais processadas: {len(regioes_ajustadas)}.")

    resultado: Dict[str, Any] = {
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
    if ssim_global is not None:
        resultado["ssim_estrutural"] = round(ssim_global, 4)
    return resultado
