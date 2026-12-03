# ==============================================================================
# Nome do arquivo: quality_evaluator.py
# Caminho: /engine/quality_evaluator.py
# Finalidade: Avaliador automático e objetivo da qualidade visual produzida
#             pelo motor em CPU local para todas as idades (1 a 60 anos).
#             Separa 4 dimensões independentes (confianca_deteccao,
#             qualidade_segmentacao, qualidade_transformacao e
#             preservacao_identidade), detecta dobras/inversão da malha por
#             determinante Jacobiano negativo, verifica continuidade de contornos
#             e consistência articular, audita vazamentos fora da máscara e
#             garante invariância absoluta em áreas bloqueadas.
# O que ele controla:
#   - 4 dimensões independentes de qualidade (0..100) + alerta explícito
#   - Integridade da malha (determinante Jacobiano para detectar dobras)
#   - Continuidade de contornos, consistência articular e vazamento fora da máscara
#   - Preservação de poros/micro-textura, identidade/SSIM e iluminação
#   - Auditoria pixel a pixel de invariância nas regiões bloqueadas
# Quais partes utilizam: engine/age_engine.py, app/reports_manager.py, Testes.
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


def avaliar_integridade_malha_jacobiano(
    campo_dx: Optional[Any] = None,
    campo_dy: Optional[Any] = None,
    largura: int = 0,
    altura: int = 0,
    mapa_protecao: Optional[Any] = None,
    integridade_base: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Auditor matemático de integridade geométrica da malha de deformação pelo determinante Jacobiano 2D.
    2. Para que serve: Detectar dobras, inversões ou colapsos topológicos causados por deslocamentos excessivos ou conflitantes entre regiões vizinhas.
    3. O que ela faz na imagem: Não altera pixels; calcula det(J) = (1 + d(dx)/dx)*(1 + d(dy)/dy) - (d(dx)/dy)*(d(dy)/dx) ou consolida a contagem medida durante o remapeamento em blocos.
    4. Quando é executada: Dentro de avaliar_qualidade_transformacao ou em testes diretos de integridade geométrica.
    5. Quais dados recebe: campo_dx, campo_dy (opcionais), largura, altura, mapa_protecao e integridade_base opcional do executor.
    6. Quais dados devolve: Dicionário com 'dobras_jacobiano_negativo', 'jacobiano_minimo', 'taxa_dobras', 'integridade_malha_nota' e 'metodo'.
    7. Quais bibliotecas utiliza: math, typing e numpy quando disponível.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Limite det(J) <= 0.0 para sinalizar inversão ou dobra de malha.
    10. Quais restrições possui: Ignora pixels com mapa_protecao >= 0.99 que não sofrem deformação.
    11. O que pode acontecer se for modificada: Pode deixar passar dobras/serrilhados graves gerados por escalas mal combinadas.
    """
    if campo_dx is not None and campo_dy is not None and altura >= 3 and largura >= 3:
        if TEM_NUMPY and np is not None:
            dx = np.asarray(campo_dx, dtype=np.float32)
            dy = np.asarray(campo_dy, dtype=np.float32)
            jxx = 1.0 + 0.5 * (dx[1:-1, 2:] - dx[1:-1, :-2])
            jxy = 0.5 * (dx[2:, 1:-1] - dx[:-2, 1:-1])
            jyx = 0.5 * (dy[1:-1, 2:] - dy[1:-1, :-2])
            jyy = 1.0 + 0.5 * (dy[2:, 1:-1] - dy[:-2, 1:-1])
            det = jxx * jyy - jxy * jyx

            if mapa_protecao is not None:
                prot = np.asarray(mapa_protecao, dtype=np.float32)[1:-1, 1:-1]
                valido = prot < 0.99
            else:
                valido = np.ones_like(det, dtype=bool)

            total_val = max(1, int(np.sum(valido)))
            dobras = int(np.sum(valido & (det <= 0.0)))
            j_min = float(np.min(det[valido])) if int(np.sum(valido)) > 0 else 1.0
        else:
            dobras = 0
            total_val = 0
            j_min = 1.0
            for y in range(1, altura - 1):
                for x in range(1, largura - 1):
                    if mapa_protecao is not None and float(mapa_protecao[y][x]) >= 0.99:
                        continue
                    jxx = 1.0 + 0.5 * (float(campo_dx[y][x + 1]) - float(campo_dx[y][x - 1]))
                    jxy = 0.5 * (float(campo_dx[y + 1][x]) - float(campo_dx[y - 1][x]))
                    jyx = 0.5 * (float(campo_dy[y][x + 1]) - float(campo_dy[y][x - 1]))
                    jyy = 1.0 + 0.5 * (float(campo_dy[y + 1][x]) - float(campo_dy[y - 1][x]))
                    det = jxx * jyy - jxy * jyx
                    total_val += 1
                    if det < j_min:
                        j_min = det
                    if det <= 0.0:
                        dobras += 1
            total_val = max(1, total_val)

        taxa = dobras / float(total_val)
        nota = max(0.0, min(1.0, 1.0 - min(1.0, taxa * 25.0) - (0.25 if j_min <= 0.0 else 0.0)))
        return {
            "dobras_jacobiano_negativo": dobras,
            "jacobiano_minimo": round(j_min, 4),
            "taxa_dobras": round(taxa, 6),
            "integridade_malha_nota": round(nota, 4),
            "metodo": "campo_vetorial_direto",
        }

    if isinstance(integridade_base, dict):
        dobras = int(integridade_base.get("dobras_jacobiano_negativo", 0))
        j_min = float(integridade_base.get("jacobiano_minimo", 1.0))
        total_val = max(1, int(integridade_base.get("pixels_avaliados", max(1, largura * altura))))
        taxa = dobras / float(total_val)
        nota = max(0.0, min(1.0, 1.0 - min(1.0, taxa * 25.0) - (0.25 if j_min <= 0.0 else 0.0)))
        return {
            "dobras_jacobiano_negativo": dobras,
            "jacobiano_minimo": round(j_min, 4),
            "taxa_dobras": round(taxa, 6),
            "integridade_malha_nota": round(nota, 4),
            "metodo": "jacobiano_em_blocos",
        }

    return {
        "dobras_jacobiano_negativo": 0,
        "jacobiano_minimo": 1.0,
        "taxa_dobras": 0.0,
        "integridade_malha_nota": 1.0,
        "metodo": "sem_deformacao_registrada",
    }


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
    analise_mediapipe: Optional[Dict[str, Any]] = None,
    segmentacao_facial: Optional[Dict[str, Any]] = None,
    segmentacao_cabelo: Optional[Dict[str, Any]] = None,
    resumo_corporal: Optional[Dict[str, Any]] = None,
    resumo_facial: Optional[Dict[str, Any]] = None,
    articulacoes: Optional[List[Dict[str, Any]]] = None,
    campo_dx: Optional[Any] = None,
    campo_dy: Optional[Any] = None,
    integridade_malha_base: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Auditor matemático completo da qualidade da imagem gerada em CPU local em 4 dimensões independentes.
    2. Para que serve: Medir separadamente confiança de detecção, qualidade de segmentação, qualidade da transformação (malha/Jacobiano/contornos/juntas/iluminação) e preservação de identidade/poros/bloqueios, emitindo alerta se a qualidade ficar baixa.
    3. O que ela faz na imagem: Não altera pixels; analisa grade_original, grade_final, mapas de peso/proteção, campo de malha e metadados anatômicos reais para gerar notas e alertas honestos.
    4. Quando é executada: Ao final de generate_age_image (Etapa 14/15) antes de montar o relatório técnico.
    5. Quais dados recebe: grade_original, grade_final, dimensões, mapas editável/proteção/facial/expressão, resumos anatômicos e opcionais de detecção/Jacobiano.
    6. Quais dados devolve: Dicionário com pontuacao_geral, pontuacao_dimensoes (4 notas 0..100), integridade_malha, alerta_qualidade_baixa, motivos_alerta_qualidade e métricas detalhadas.
    7. Quais bibliotecas utiliza: math, typing, numpy e scikit-image (structural_similarity) quando disponíveis.
    8. Quais outras funções chama: _luma, avaliar_integridade_malha_jacobiano.
    9. Quais parâmetros controla: Limiares de qualidade, detecção de vazamento fora de máscara e detecção de dobras de malha.
    10. Quais restrições possui: Nunca mascara perda de textura, vazamentos externos, baixa confiança de detecção ou dobras na malha.
    11. O que pode acontecer se for modificada: Reduzir rigor das dimensões pode ocultar deformações com inversão ou falhas de máscara.
    """
    ssim_global: Optional[float] = None
    vazamento_fora_mascara_px = 0
    continuidade_contornos = 1.0
    consistencia_articular = 1.0

    if TEM_NUMPY and np is not None and altura >= 3 and largura >= 3:
        orig_np = np.asarray(grade_original, dtype=np.float32)
        fin_np = np.asarray(grade_final, dtype=np.float32)
        edit_np = np.asarray(mapa_editavel, dtype=np.float32)
        prot_np = np.asarray(mapa_protecao, dtype=np.float32)

        bloq_mask = prot_np >= 0.99
        diff_max = np.max(np.abs(orig_np - fin_np), axis=2)
        pixels_bloqueados_alterados = int(np.sum(bloq_mask & (diff_max > 0.5)))
        fora_mask = (~bloq_mask) & (edit_np <= 0.001)
        vazamento_fora_mascara_px = int(np.sum(fora_mask & (diff_max > 1.5)))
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

        grad_f = 0.5 * (
            np.abs(lf[1:-1, 1:-1] - lf[1:-1, :-2])
            + np.abs(lf[1:-1, 1:-1] - lf[:-2, 1:-1])
        )
        grad_o = 0.5 * (
            np.abs(lo[1:-1, 1:-1] - lo[1:-1, :-2])
            + np.abs(lo[1:-1, 1:-1] - lo[:-2, 1:-1])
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

            g_borda_o = float(np.mean(grad_o[borda_mask]))
            excesso_contorno = max(0.0, (g_borda - g_borda_o) / max(8.0, g_borda_o + 10.0))
            continuidade_contornos = max(0.0, min(1.0, 1.0 - excesso_contorno * 0.65))
        else:
            suavidade_transicoes = 1.0
            continuidade_contornos = 1.0

        # Consistência articular ao redor das articulações ativas
        if articulacoes:
            saltos_j: List[float] = []
            for j in articulacoes:
                if not isinstance(j, dict) or j.get("excluido", False):
                    continue
                jx = int(round(float(j.get("x", 0.5)) * (largura - 1)))
                jy = int(round(float(j.get("y", 0.5)) * (altura - 1)))
                if 1 <= jx < largura - 1 and 1 <= jy < altura - 1:
                    g_loc_o = float(grad_o[jy - 1, jx - 1])
                    g_loc_f = float(grad_f[jy - 1, jx - 1])
                    saltos_j.append(max(0.0, (g_loc_f - g_loc_o) / max(10.0, g_loc_o + 14.0)))
            if saltos_j:
                consistencia_articular = max(0.0, min(1.0, 1.0 - (sum(saltos_j) / len(saltos_j)) * 0.7))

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
        grad_borda_orig_soma = 0.0
        cont_borda = 0
        grad_interior_soma = 0.0
        cont_interior = 0
        lumas_orig: List[float] = []
        lumas_final: List[float] = []

        for y in range(altura):
            for x in range(largura):
                prot = mapa_protecao[y][x]
                edit = mapa_editavel[y][x]
                p_o = grade_original[y][x]
                p_f = grade_final[y][x]
                diff_px = max(
                    abs(float(p_o[0]) - float(p_f[0])),
                    abs(float(p_o[1]) - float(p_f[1])),
                    abs(float(p_o[2]) - float(p_f[2])),
                )

                if prot >= 0.99:
                    if diff_px > 0.5:
                        pixels_bloqueados_alterados += 1
                    continue

                if edit <= 0.001:
                    if diff_px > 1.5:
                        vazamento_fora_mascara_px += 1
                    continue

                if edit > 0.05:
                    pixels_editados_considerados += 1

                if 1 <= x < largura - 1 and 1 <= y < altura - 1 and edit > 0.15:
                    lo_c = _luma(p_o)
                    lf_c = _luma(p_f)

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
                    grad_o = 0.5 * (
                        abs(lo_c - _luma(grade_original[y][x - 1]))
                        + abs(lo_c - _luma(grade_original[y - 1][x]))
                    )
                    if 0.05 < edit < 0.60:
                        grad_borda_soma += grad_f
                        grad_borda_orig_soma += grad_o
                        cont_borda += 1
                    elif edit >= 0.60:
                        grad_interior_soma += grad_f
                        cont_interior += 1

                peso_face = mapa_facial[y][x] if mapa_facial is not None else edit
                peso_expr = mapa_expressao[y][x] if mapa_expressao is not None else 0.0
                if prot < 0.99 and (peso_face > 0.20 or peso_expr > 0.20):
                    lo = _luma(p_o)
                    lf = _luma(p_f)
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
            g_borda_o = grad_borda_orig_soma / cont_borda
            g_int = max(1.0, grad_interior_soma / cont_interior)
            salto = max(0.0, (g_borda - g_int) / (g_int + 12.0))
            suavidade_transicoes = max(0.0, min(1.0, 1.0 - salto * 0.75))
            excesso_cont = max(0.0, (g_borda - g_borda_o) / max(8.0, g_borda_o + 10.0))
            continuidade_contornos = max(0.0, min(1.0, 1.0 - excesso_cont * 0.65))
        else:
            suavidade_transicoes = 1.0
            continuidade_contornos = 1.0

        if articulacoes and altura >= 3 and largura >= 3:
            saltos_j = []
            for j in articulacoes:
                if not isinstance(j, dict) or j.get("excluido", False):
                    continue
                jx = int(round(float(j.get("x", 0.5)) * (largura - 1)))
                jy = int(round(float(j.get("y", 0.5)) * (altura - 1)))
                if 1 <= jx < largura - 1 and 1 <= jy < altura - 1:
                    g_o = 0.5 * (
                        abs(_luma(grade_original[jy][jx]) - _luma(grade_original[jy][jx - 1]))
                        + abs(_luma(grade_original[jy][jx]) - _luma(grade_original[jy - 1][jx]))
                    )
                    g_f = 0.5 * (
                        abs(_luma(grade_final[jy][jx]) - _luma(grade_final[jy][jx - 1]))
                        + abs(_luma(grade_final[jy][jx]) - _luma(grade_final[jy - 1][jx]))
                    )
                    saltos_j.append(max(0.0, (g_f - g_o) / max(10.0, g_o + 14.0)))
            if saltos_j:
                consistencia_articular = max(0.0, min(1.0, 1.0 - (sum(saltos_j) / len(saltos_j)) * 0.7))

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

    # Integridade geométrica da malha (Jacobiano)
    malha_info = avaliar_integridade_malha_jacobiano(
        campo_dx=campo_dx,
        campo_dy=campo_dy,
        largura=largura,
        altura=altura,
        mapa_protecao=mapa_protecao,
        integridade_base=integridade_malha_base,
    )
    dobras_malha = int(malha_info.get("dobras_jacobiano_negativo", 0))
    nota_malha = float(malha_info.get("integridade_malha_nota", 1.0))

    invariancia_bloqueadas = pixels_bloqueados_alterados == 0
    total_px = max(1, int(largura) * int(altura))
    taxa_vazamento = vazamento_fora_mascara_px / float(total_px)

    # 1) Confiança de Detecção (0..100)
    if isinstance(analise_mediapipe, dict):
        if analise_mediapipe.get("detectado"):
            conf_mp = float(analise_mediapipe.get("confianca_media", 0.0))
            n_juntas = len(analise_mediapipe.get("articulacoes_sugeridas") or {})
            n_face = int(analise_mediapipe.get("face_landmarks_count", 0))
            fator_cobertura = min(1.0, (n_juntas / 12.0) * 0.5 + (1.0 if n_face >= 100 else 0.4) * 0.5)
            dim_deteccao = round(max(0.0, min(100.0, (0.72 * conf_mp + 0.28 * fator_cobertura) * 100.0)), 1)
            origem_det = "mediapipe_local"
        else:
            conf_mp = float(analise_mediapipe.get("confianca_media", 0.0))
            dim_deteccao = round(max(5.0, min(45.0, conf_mp * 100.0)), 1)
            origem_det = "mediapipe_nao_detectado"
    else:
        tem_face = bool(segmentacao_facial and segmentacao_facial.get("tem_regiao_facial"))
        tem_cab = bool(segmentacao_cabelo and segmentacao_cabelo.get("tem_cabelo"))
        tem_juntas = bool(articulacoes and len(articulacoes) > 0)
        base_manual = 70.0 + (6.0 if tem_face else 0.0) + (4.0 if tem_cab else 0.0) + (6.0 if tem_juntas else 0.0)
        if pixels_editados_considerados == 0 and not regioes_ajustadas:
            base_manual = 75.0
        dim_deteccao = round(min(88.0, base_manual), 1)
        origem_det = "mascaras_manuais_sem_mediapipe"

    # 2) Qualidade de Segmentação (0..100)
    penal_vaz = min(0.75, taxa_vazamento * 18.0)
    fator_prot_seg = 1.0 if invariancia_bloqueadas else 0.25
    cobertura_seg = 0.90
    if isinstance(resumo_corporal, dict) and resumo_corporal.get("protecao_fundo_ativa"):
        cobertura_seg += 0.06
    if isinstance(segmentacao_facial, dict) and segmentacao_facial.get("tem_regiao_facial"):
        cobertura_seg += 0.04
    cobertura_seg = min(1.0, cobertura_seg)
    nota_seg = max(0.0, min(1.0, cobertura_seg * fator_prot_seg * (1.0 - penal_vaz) * (0.45 + 0.55 * suavidade_transicoes)))
    dim_segmentacao = round(nota_seg * 100.0, 1)

    # 3) Qualidade da Transformação (0..100)
    nota_transf = (
        suavidade_transicoes * 0.25
        + consistencia_iluminacao * 0.23
        + nota_malha * 0.26
        + continuidade_contornos * 0.14
        + consistencia_articular * 0.12
    )
    if dobras_malha > 0:
        nota_transf = min(nota_transf, 0.45)
    dim_transformacao = round(max(0.0, min(100.0, nota_transf * 100.0)), 1)

    # 4) Preservação de Identidade (0..100)
    nota_ident = preservacao_identidade * 0.58 + preservacao_poros * 0.42
    if not invariancia_bloqueadas:
        nota_ident = min(nota_ident, 0.30)
    dim_identidade = round(max(0.0, min(100.0, nota_ident * 100.0)), 1)

    nota_base = (
        preservacao_poros * 0.24
        + preservacao_identidade * 0.28
        + suavidade_transicoes * 0.16
        + consistencia_iluminacao * 0.14
        + nota_malha * 0.10
        + continuidade_contornos * 0.08
    ) * 100.0
    if not invariancia_bloqueadas:
        nota_base = min(nota_base, 35.0)
    if dobras_malha > 0:
        nota_base = min(nota_base, 54.0)
    if taxa_vazamento > 0.03:
        nota_base = min(nota_base, 56.0)
    pontuacao_geral = round(max(0.0, min(100.0, nota_base)), 1)

    motivos_alerta: List[str] = []
    if not invariancia_bloqueadas:
        motivos_alerta.append(f"Violação de áreas bloqueadas ({pixels_bloqueados_alterados} px alterados).")
    if dobras_malha > 0:
        motivos_alerta.append(f"Dobra ou inversão geométrica detectada na malha ({dobras_malha} ponto(s) com Jacobiano <= 0).")
    if vazamento_fora_mascara_px > max(12, int(0.015 * total_px)):
        motivos_alerta.append(f"Alteração fora das máscaras editáveis detectada em {vazamento_fora_mascara_px} px.")
    if dim_deteccao < 50.0:
        motivos_alerta.append(f"Confiança de detecção anatômica baixa ({dim_deteccao}/100).")
    if dim_segmentacao < 55.0:
        motivos_alerta.append(f"Qualidade de segmentação/isolamento baixa ({dim_segmentacao}/100).")
    if dim_transformacao < 55.0:
        motivos_alerta.append(f"Qualidade geométrica/tonal da transformação abaixo do limiar ({dim_transformacao}/100).")
    if dim_identidade < 55.0:
        motivos_alerta.append(f"Preservação de identidade/poros abaixo do limiar ({dim_identidade}/100).")
    if pontuacao_geral < 60.0 and not motivos_alerta:
        motivos_alerta.append(f"Pontuação geral abaixo do padrão mínimo ({pontuacao_geral}/100).")

    alerta_qualidade_baixa = len(motivos_alerta) > 0

    if not invariancia_bloqueadas or dobras_malha > 0 or alerta_qualidade_baixa:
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

    if dobras_malha == 0:
        observacoes.append(f"Integridade da malha preservada (Jacobiano mínimo={malha_info['jacobiano_minimo']}, 0 dobras).")
    else:
        observacoes.append(
            f"ALERTA DE MALHA: {dobras_malha} dobra(s)/inversão(ões) com determinante Jacobiano negativo (mín={malha_info['jacobiano_minimo']})."
        )

    if vazamento_fora_mascara_px == 0:
        observacoes.append("Isolamento externo respeitado (0 pixels alterados fora das máscaras editáveis).")
    else:
        observacoes.append(
            f"Diferença fora das máscaras editáveis: {vazamento_fora_mascara_px} px ({round(taxa_vazamento * 100.0, 2)}%)."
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
        "pontuacao_dimensoes": {
            "confianca_deteccao": dim_deteccao,
            "qualidade_segmentacao": dim_segmentacao,
            "qualidade_transformacao": dim_transformacao,
            "preservacao_identidade": dim_identidade,
            "origem_deteccao": origem_det,
        },
        "integridade_malha": {
            "dobras_jacobiano_negativo": dobras_malha,
            "jacobiano_minimo": malha_info["jacobiano_minimo"],
            "integridade_malha_nota": malha_info["integridade_malha_nota"],
            "continuidade_contornos": round(continuidade_contornos, 4),
            "consistencia_articular": round(consistencia_articular, 4),
            "vazamento_fora_mascara_px": vazamento_fora_mascara_px,
            "metodo_jacobiano": malha_info["metodo"],
        },
        "alerta_qualidade_baixa": alerta_qualidade_baixa,
        "motivos_alerta_qualidade": motivos_alerta,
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
