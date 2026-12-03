# ==============================================================================
# Nome do arquivo: skin_reconstruction.py
# Caminho: /engine/skin_reconstruction.py
# Finalidade: Motor completo de Reconstrução e Tratamento da Pele em CPU local.
#             Analisa textura da pele, reduz manchas e vermelhidão em YCbCr,
#             aplica filtro bilateral preservador de poros (evitando aparência
#             plastificada), reconstrói pequenas imperfeições locais por anel de
#             vizinhança e suaviza transições entre pele editada e área original.
# O que ele controla:
#   - Filtro bilateral guiado por variância para não apagar poros
#   - Uniformização cromática YCbCr (manchas e tons irregulares)
#   - Inpainting local leve para pequenas imperfeições isoladas
#   - Fusão suave nas bordas de máscara
# Quais partes utilizam: engine/age_engine.py, Central de Personalização, Testes.
# Quais arquivos chama: engine/segmentation.py.
# Bibliotecas utilizadas: math, time, typing.
# ==============================================================================

import math
import time
from typing import Any, Dict, List

from engine.segmentation import clamp_valor, gerar_mapa_pele_ycbcr


def filtro_bilateral_preservando_poros(
    grade: List[List[List[float]]],
    largura: int,
    altura: int,
    mapa_atuacao: List[List[float]],
    forca_suavizacao: float,
    preservacao_textura: float,
) -> List[List[List[float]]]:
    """
    1. O que é essa função: Filtro bilateral espacial+tonal adaptado em CPU para tratar pele mantendo poros visíveis.
    2. Para que serve: Suavizar variações médias de mancha sem destruir bordas de olhos, nariz nem a micro-granulação natural.
    3. O que ela faz na imagem: Pondera pixels vizinhos pela proximidade geométrica e pela semelhança de brilho/cor, reinjetando alta textura.
    4. Quando é executada: No tratamento principal de skin_reconstruction.py.
    5. Quais dados recebe: grade RGB float, largura, altura, mapa_atuacao, forca_suavizacao e preservacao_textura.
    6. Quais dados devolve: Nova matriz RGB float suavizada somente dentro de mapa_atuacao.
    7. Quais bibliotecas utiliza: math, typing.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: sigma tonal adaptativo conforme preservacao_textura.
    10. Quais restrições possui: Raio fixo 2 px (janela 5x5) para manter memória baixa e tempo aceitável na CPU móvel.
    11. O que pode acontecer se for modificada: Aumentar demais o sigma tonal cria aspecto de boneco de plástico.
    """
    saida = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    sigma_cor = max(8.0, 28.0 * (1.15 - 0.55 * preservacao_textura))
    inv_2sigma2 = 1.0 / (2.0 * sigma_cor * sigma_cor)

    for y in range(altura):
        for x in range(largura):
            peso_m = mapa_atuacao[y][x]
            if peso_m <= 0.01:
                continue
            cr, cg, cb = grade[y][x]
            soma_r = soma_g = soma_b = soma_w = 0.0

            y_ini = max(0, y - 2)
            y_fim = min(altura - 1, y + 2)
            x_ini = max(0, x - 2)
            x_fim = min(largura - 1, x + 2)

            for yy in range(y_ini, y_fim + 1):
                dy2 = (yy - y) * (yy - y)
                for xx in range(x_ini, x_fim + 1):
                    dx2 = (xx - x) * (xx - x)
                    w_espacial = math.exp(-(dx2 + dy2) / 4.5)
                    nr, ng, nb = grade[yy][xx]
                    diff2 = ((nr - cr) ** 2 + (ng - cg) ** 2 + (nb - cb) ** 2) / 3.0
                    w_tonal = math.exp(-diff2 * inv_2sigma2)
                    w = w_espacial * w_tonal
                    soma_r += nr * w
                    soma_g += ng * w
                    soma_b += nb * w
                    soma_w += w

            filt_r = soma_r / max(1e-6, soma_w)
            filt_g = soma_g / max(1e-6, soma_w)
            filt_b = soma_b / max(1e-6, soma_w)

            # Preserva micro-textura (poros): mantém fração da diferença de alta frequência original
            mix = clamp_valor(forca_suavizacao * peso_m * (1.0 - 0.35 * preservacao_textura), 0.0, 0.85)
            saida[y][x][0] = clamp_valor(cr + mix * (filt_r - cr), 0.0, 255.0)
            saida[y][x][1] = clamp_valor(cg + mix * (filt_g - cg), 0.0, 255.0)
            saida[y][x][2] = clamp_valor(cb + mix * (filt_b - cb), 0.0, 255.0)

    return saida


def uniformizar_tonalidade_ycbcr(
    grade: List[List[List[float]]],
    largura: int,
    altura: int,
    mapa_atuacao: List[List[float]],
    forca_uniformizacao: float,
) -> int:
    """
    1. O que é essa função: Uniformizador cromático YCbCr local para atenuar manchas avermelhadas/amarronzadas da pele.
    2. Para que serve: Corrigir irregularidades de pigmentação preservando o brilho natural da pele.
    3. O que ela faz na imagem: Modifica diretamente os pixels em 'grade' aproximando Cb e Cr da média suave local mantendo Y.
    4. Quando é executada: Após o filtro bilateral dentro de executar_reconstrucao_pele.
    5. Quais dados recebe: grade RGB float, largura, altura, mapa_atuacao e forca_uniformizacao (0..1).
    6. Quais dados devolve: Quantidade inteira de pixels com tonalidade ajustada.
    7. Quais bibliotecas utiliza: typing.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: Desvio cromático máximo corrigido por ciclo.
    10. Quais restrições possui: Nunca zera completamente a variação cromática natural (limite máximo de mistura 0.65).
    11. O que pode acontecer se for modificada: Mistura acima de 0.85 pode apagar sardas naturais ou rubor saudável.
    """
    if forca_uniformizacao <= 0.01:
        return 0

    fator = clamp_valor(forca_uniformizacao * 0.65, 0.0, 0.65)
    copia = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    ajustados = 0

    for y in range(1, altura - 1):
        for x in range(1, largura - 1):
            w = mapa_atuacao[y][x]
            if w <= 0.02:
                continue
            r, g, b = copia[y][x]
            y_c = 0.299 * r + 0.587 * g + 0.114 * b
            cb_c = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
            cr_c = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0

            soma_cb = soma_cr = cont = 0.0
            for yy in range(max(0, y - 2), min(altura, y + 3)):
                for xx in range(max(0, x - 2), min(largura, x + 3)):
                    if mapa_atuacao[yy][xx] <= 0.01:
                        continue
                    nr, ng, nb = copia[yy][xx]
                    soma_cb += -0.168736 * nr - 0.331264 * ng + 0.5 * nb + 128.0
                    soma_cr += 0.5 * nr - 0.418688 * ng - 0.081312 * nb + 128.0
                    cont += 1.0

            if cont < 3.0:
                continue

            cb_novo = cb_c + (soma_cb / cont - cb_c) * fator * w
            cr_novo = cr_c + (soma_cr / cont - cr_c) * fator * w

            # Conversão inversa YCbCr -> RGB preservando luminância y_c
            cb_d = cb_novo - 128.0
            cr_d = cr_novo - 128.0
            grade[y][x][0] = clamp_valor(y_c + 1.402 * cr_d, 0.0, 255.0)
            grade[y][x][1] = clamp_valor(y_c - 0.344136 * cb_d - 0.714136 * cr_d, 0.0, 255.0)
            grade[y][x][2] = clamp_valor(y_c + 1.772 * cb_d, 0.0, 255.0)
            ajustados += 1

    return ajustados


def reconstruir_pequenas_manchas_locais(
    grade: List[List[List[float]]],
    largura: int,
    altura: int,
    mapa_atuacao: List[List[float]],
    intensidade_reparo: float,
) -> int:
    """
    1. O que é essa função: Reparador pontual de pequenas imperfeições isoladas (manchas, pontinhos escuros ou falhas) por anel de vizinhança.
    2. Para que serve: Reconstruir pequenos defeitos da pele usando apenas os pixels sadios imediatamente ao redor.
    3. O que ela faz na imagem: Detecta picos locais isolados acima do limiar e interpola suavemente com a mediana aproximada da borda externa 5x5.
    4. Quando é executada: Antes ou durante o polimento de pele em skin_reconstruction.py.
    5. Quais dados recebe: grade RGB float, largura, altura, mapa_atuacao e intensidade_reparo (0..1).
    6. Quais dados devolve: Quantidade de pixels de pequenas regiões reparados.
    7. Quais bibliotecas utiliza: typing.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: Limiar de anomalia local de luminância.
    10. Quais restrições possui: Só repara pontos pequenos isolados; áreas grandes danificadas não são inventadas.
    11. O que pode acontecer se for modificada: Limiar muito baixo pode remover pintas reais características da pessoa.
    """
    if intensidade_reparo <= 0.01:
        return 0

    copia = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    reparados = 0
    forca = clamp_valor(intensidade_reparo, 0.0, 0.9)

    for y in range(2, altura - 2):
        for x in range(2, largura - 2):
            w = mapa_atuacao[y][x]
            if w <= 0.05:
                continue
            r, g, b = copia[y][x]
            luma_c = 0.299 * r + 0.587 * g + 0.114 * b

            # Anel externo de raio 2 px para não contaminar a amostra pelo próprio pontinho
            anel_r = anel_g = anel_b = cont = 0.0
            for yy in (y - 2, y + 2):
                for xx in range(x - 2, x + 3):
                    nr, ng, nb = copia[yy][xx]
                    anel_r += nr
                    anel_g += ng
                    anel_b += nb
                    cont += 1.0
            for yy in range(y - 1, y + 2):
                for xx in (x - 2, x + 2):
                    nr, ng, nb = copia[yy][xx]
                    anel_r += nr
                    anel_g += ng
                    anel_b += nb
                    cont += 1.0

            med_r = anel_r / cont
            med_g = anel_g / cont
            med_b = anel_b / cont
            luma_med = 0.299 * med_r + 0.587 * med_g + 0.114 * med_b

            # Detecta pequenas manchas isoladas (escuras ou hiper-avermelhadas)
            diff = abs(luma_c - luma_med)
            if diff > 14.0 and diff < 65.0:
                mist = clamp_valor(forca * w * 0.75, 0.0, 0.85)
                grade[y][x][0] = clamp_valor(r + mist * (med_r - r), 0.0, 255.0)
                grade[y][x][1] = clamp_valor(g + mist * (med_g - g), 0.0, 255.0)
                grade[y][x][2] = clamp_valor(b + mist * (med_b - b), 0.0, 255.0)
                reparados += 1

    return reparados


def equalizar_iluminacao_pele(
    grade: List[List[List[float]]],
    largura: int,
    altura: int,
    mapa_atuacao: List[List[float]],
    forca_equalizacao: float,
) -> int:
    """
    1. O que é essa função: Harmonizador de luminância local para reduzir manchas de sombra e desníveis de exposição entre pele do rosto e do corpo.
    2. Para que serve: Deixar o tom de iluminação da pele coerente entre pescoço, rosto, colo, braços e pernas sem lavar luzes nem sombras naturais.
    3. O que ela faz na imagem: Ajusta suavemente a luminância (canal Y) em direção à média sutil dos pixels vizinhos de pele dentro de mapa_atuacao.
    4. Quando é executada: Após uniformizar_tonalidade_ycbcr em executar_reconstrucao_pele.
    5. Quais dados recebe: grade RGB float, largura, altura, mapa_atuacao e forca_equalizacao (0..1).
    6. Quais dados devolve: Quantidade de pixels de pele com iluminação equalizada.
    7. Quais bibliotecas utiliza: typing e clamp_valor.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: Limite máximo de correção de brilho (0.35).
    10. Quais restrições possui: Nunca satura brancos (>255) nem apaga contornos anatômicos fortes.
    11. O que pode acontecer se for modificada: Mistura alta pode deixar a fotografia plana e sem volume 3D.
    """
    if forca_equalizacao <= 0.02:
        return 0
    fator = clamp_valor(forca_equalizacao * 0.35, 0.0, 0.35)
    copia = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    ajustados = 0
    for y in range(2, altura - 2):
        for x in range(2, largura - 2):
            w = mapa_atuacao[y][x]
            if w <= 0.05:
                continue
            r, g, b = copia[y][x]
            luma_c = 0.299 * r + 0.587 * g + 0.114 * b
            soma_l = cont = 0.0
            for yy in range(y - 2, y + 3, 2):
                for xx in range(x - 2, x + 3, 2):
                    if mapa_atuacao[yy][xx] <= 0.05:
                        continue
                    nr, ng, nb = copia[yy][xx]
                    soma_l += 0.299 * nr + 0.587 * ng + 0.114 * nb
                    cont += 1.0
            if cont < 3.0:
                continue
            luma_med = soma_l / cont
            delta_l = (luma_med - luma_c) * fator * w
            if abs(delta_l) > 0.25:
                grade[y][x][0] = clamp_valor(r + delta_l, 0.0, 255.0)
                grade[y][x][1] = clamp_valor(g + delta_l, 0.0, 255.0)
                grade[y][x][2] = clamp_valor(b + delta_l, 0.0, 255.0)
                ajustados += 1
    return ajustados


def suavizar_transicao_bordas(
    grade_original: List[List[List[float]]],
    grade_processada: List[List[List[float]]],
    largura: int,
    altura: int,
    mapa_atuacao: List[List[float]],
    mapa_protecao: List[List[float]],
) -> int:
    """
    1. O que é essa função: Suavizador explícito da faixa de transição nas bordas das máscaras de pele.
    2. Para que serve: Evitar linhas de recorte ou halos artificiais entre regiões de pele editadas e áreas originais/roupas.
    3. O que ela faz na imagem: Interpola suavemente pixels na faixa intermediária da máscara (0.02 < w < 0.65) respeitando áreas bloqueadas.
    4. Quando é executada: Ao final de executar_reconstrucao_pele.
    5. Quais dados recebe: grade_original, grade_processada, largura, altura, mapa_atuacao e mapa_protecao.
    6. Quais dados devolve: Quantidade de pixels de borda suavizados.
    7. Quais bibliotecas utiliza: typing e clamp_valor.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: Faixa de transição (0.02 a 0.65).
    10. Quais restrições possui: Nunca altera pixels onde mapa_protecao >= 0.99.
    11. O que pode acontecer se for modificada: Sem esta etapa, edições intensas de cor deixam degrau visível na margem da máscara.
    """
    suavizados = 0
    for y in range(1, altura - 1):
        for x in range(1, largura - 1):
            if mapa_protecao[y][x] >= 0.99:
                continue
            w = mapa_atuacao[y][x]
            if 0.02 < w < 0.65:
                f_borda = clamp_valor(w / 0.65, 0.0, 1.0)
                f_suave = f_borda * f_borda * (3.0 - 2.0 * f_borda)
                for c in range(3):
                    orig = grade_original[y][x][c]
                    proc = grade_processada[y][x][c]
                    grade_processada[y][x][c] = clamp_valor(orig + f_suave * (proc - orig), 0.0, 255.0)
                suavizados += 1
    return suavizados


def executar_reconstrucao_pele(
    grade: List[List[List[float]]],
    largura: int,
    altura: int,
    mapa_mascaras_pele: List[List[float]],
    mapa_protecao: List[List[float]],
    params_pele: Dict[str, Any],
    intensidade_global: float = 1.0,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Controlador completo do Motor de Reconstrução e Tratamento de Pele em CPU.
    2. Para que serve: Reduzir imperfeições, uniformizar tons, equalizar iluminação facial/corporal, reparar pontos e suavizar bordas sem aspecto plástico.
    3. O que ela faz na imagem: Combina detector YCbCr, filtro bilateral preservador de poros, inpainting por anel, uniformização cromática, equalização luminosa e suavização de transição.
    4. Quando é executada: Etapa 9 do pipeline integrado quando há máscaras corporais/faciais/pele ativas.
    5. Quais dados recebe: grade RGB float, largura, altura, mapa_mascaras_pele, mapa_protecao, params_pele, intensidade_global.
    6. Quais dados devolve: Dicionário com 'grade_saida', 'executado', 'pixels_processados', 'tempo_ms' e 'operacoes'.
    7. Quais bibliotecas utiliza: time, typing e engine.segmentation.
    8. Quais outras funções chama: gerar_mapa_pele_ycbcr, filtro_bilateral_preservando_poros, uniformizar_tonalidade_ycbcr, reconstruir_pequenas_manchas_locais, equalizar_iluminacao_pele, suavizar_transicao_bordas.
    9. Quais parâmetros controla: uniformizacao_tom, suavizacao_bilateral, reducao_manchas, preservacao_textura, equalizacao_iluminacao.
    10. Quais restrições possui: Protege pixels bloqueados (mapa_protecao >= 0.99) e corrige transição nas bordas da máscara.
    11. O que pode acontecer se for modificada: Pode comprometer detalhes de roupa ou cabelo se ignorar o mapa YCbCr.
    """
    inicio = time.perf_counter()
    operacoes: List[str] = []

    uniformizacao = clamp_valor(float(params_pele.get("uniformizacao_tom", 0.50)) * intensidade_global, 0.0, 1.0)
    suav_bilateral = clamp_valor(float(params_pele.get("suavizacao_bilateral", 0.45)) * intensidade_global, 0.0, 1.0)
    reducao_manchas = clamp_valor(float(params_pele.get("reducao_manchas", 0.50)) * intensidade_global, 0.0, 1.0)
    preserv_textura = clamp_valor(float(params_pele.get("preservacao_textura", 0.80)), 0.1, 1.0)
    eq_iluminacao = clamp_valor(float(params_pele.get("equalizacao_iluminacao", 0.35)) * intensidade_global, 0.0, 1.0)

    if uniformizacao <= 0.005 and suav_bilateral <= 0.005 and reducao_manchas <= 0.005 and eq_iluminacao <= 0.005:
        return {
            "grade_saida": grade,
            "executado": False,
            "pixels_processados": 0,
            "tempo_ms": 0.0,
            "operacoes": ["Reconstrução de pele em modo neutro (intensidade efetiva = 0)."],
        }

    mapa_ycbcr = gerar_mapa_pele_ycbcr(grade, largura, altura, mapa_mascaras_pele)
    mapa_atuacao = [[0.0 for _ in range(largura)] for _ in range(altura)]
    pixels_candidatos = 0

    for y in range(altura):
        for x in range(largura):
            w_m = mapa_mascaras_pele[y][x]
            if w_m <= 0.01 or mapa_protecao[y][x] >= 0.99:
                continue
            peso_pele = max(0.20 * w_m, mapa_ycbcr[y][x])
            w_final = clamp_valor(peso_pele * (1.0 - mapa_protecao[y][x]), 0.0, 1.0)
            if w_final > 0.02:
                mapa_atuacao[y][x] = w_final
                pixels_candidatos += 1

    if pixels_candidatos == 0:
        return {
            "grade_saida": grade,
            "executado": False,
            "pixels_processados": 0,
            "tempo_ms": round((time.perf_counter() - inicio) * 1000.0, 2),
            "operacoes": ["Nenhum pixel dentro das máscaras editáveis de pele encontrado."],
        }

    processada = filtro_bilateral_preservando_poros(
        grade, largura, altura, mapa_atuacao, suav_bilateral, preserv_textura
    )
    operacoes.append(f"Filtro bilateral preservador de poros em {pixels_candidatos} px")

    reparados = reconstruir_pequenas_manchas_locais(
        processada, largura, altura, mapa_atuacao, reducao_manchas
    )
    if reparados > 0:
        operacoes.append(f"Reconstrução local por anel de vizinhança em {reparados} ponto(s)")

    uniformizados = uniformizar_tonalidade_ycbcr(
        processada, largura, altura, mapa_atuacao, uniformizacao
    )
    if uniformizados > 0:
        operacoes.append(f"Uniformização cromática YCbCr aplicada em {uniformizados} px")

    equalizados = equalizar_iluminacao_pele(
        processada, largura, altura, mapa_atuacao, eq_iluminacao
    )
    if equalizados > 0:
        operacoes.append(f"Equalização de iluminação facial/corporal em {equalizados} px")

    suav_bordas = suavizar_transicao_bordas(
        grade, processada, largura, altura, mapa_atuacao, mapa_protecao
    )
    if suav_bordas > 0:
        operacoes.append(f"Suavização de transição na borda da máscara ({suav_bordas} px)")

    tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
    return {
        "grade_saida": processada,
        "executado": True,
        "pixels_processados": pixels_candidatos,
        "tempo_ms": tempo_ms,
        "operacoes": operacoes,
    }
