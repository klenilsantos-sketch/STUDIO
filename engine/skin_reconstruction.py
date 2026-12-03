# ==============================================================================
# Nome do arquivo: skin_reconstruction.py
# Caminho: /engine/skin_reconstruction.py
# Finalidade: Motor completo de Reconstrução e Tratamento da Pele em CPU local.
#             Analisa textura da pele, reduz manchas e vermelhidão em YCbCr,
#             aplica filtro bilateral preservador de poros (OpenCV / scikit-image),
#             repara pequenas imperfeições locais (anel de vizinhança + OpenCV inpaint),
#             harmoniza tonalidade e iluminação em macro-escala (Lab/YCbCr) entre
#             rosto, pescoço e corpo mantendo micro-poros intactos, e suaviza
#             transições entre pele editada e área original respeitando bloqueios.
# O que ele controla:
#   - Filtro bilateral guiado por variância para não apagar poros
#   - Uniformização cromática YCbCr (manchas e tons irregulares)
#   - Harmonização macro-escala Lab/YCbCr entre rosto, pescoço e corpo
#   - Inpainting local leve para pequenas imperfeições isoladas
#   - Fusão suave nas bordas de máscara
# Quais partes utilizam: engine/age_engine.py, Central de Personalização, Testes.
# Quais arquivos chama: engine/segmentation.py.
# Bibliotecas utilizadas: math, time, typing, numpy, opencv (cv2), scipy, scikit-image.
# ==============================================================================

import math
import time
from typing import Any, Dict, List, Optional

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

try:
    from skimage import restoration as sk_restoration  # type: ignore
    TEM_SKIMAGE = True
except ImportError:
    sk_restoration = None  # type: ignore
    TEM_SKIMAGE = False

from engine.segmentation import clamp_valor, gerar_mapa_pele_ycbcr


def _aplicar_em_destino(destino: Any, novo_arr: Any) -> None:
    """
    1. O que é essa função: Auxiliar interno para atualizar in-place matriz NumPy ou grade de listas Python.
    2. Para que serve: Manter compatibilidade tanto com execução vetorizada em alta resolução quanto com testes em listas puras.
    3. O que ela faz na imagem: Copia valores RGB atualizados para o objeto de destino sem realocar o chamador.
    4. Quando é executada: Ao final das rotinas in-place de reconstrução de pele.
    5. Quais dados recebe: destino (ndarray ou lista) e novo_arr (ndarray float32).
    6. Quais dados devolve: None (alteração in-place).
    7. Quais bibliotecas utiliza: numpy e typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Sincronização de buffer RGB.
    10. Quais restrições possui: Espera dimensões compatíveis entre destino e novo_arr.
    11. O que pode acontecer se for modificada: Pode impedir que testes diretos nas funções vejam os pixels atualizados.
    """
    if TEM_NUMPY and np is not None and isinstance(destino, np.ndarray):
        destino[:] = novo_arr
        return
    lista = novo_arr.tolist()
    for y in range(len(destino)):
        destino[y] = lista[y]


def _suavizar_canal_separavel_python(
    canal: List[List[float]],
    mascara_valida: List[List[float]],
    largura: int,
    altura: int,
    raio: int,
) -> List[List[float]]:
    """
    1. O que é essa função: Filtro de média separável 1D+1D ponderado por máscara para ambiente Python puro.
    2. Para que serve: Calcular banda macro-espacial em O(W*H) sem alocação pesada nem laços quadráticos por raio.
    3. O que ela faz na imagem: Não altera a foto; gera mapa macro-suavizado do canal considerando apenas pixels de pele válidos.
    4. Quando é executada: Durante equalizar_macro_iluminacao_rosto_corpo quando NumPy/OpenCV não estão disponíveis.
    5. Quais dados recebe: canal 2D float, mascara_valida 2D (0/1), largura, altura e raio inteiro.
    6. Quais dados devolve: Matriz 2D suavizada na escala macro.
    7. Quais bibliotecas utiliza: typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Raio espacial da banda macro.
    10. Quais restrições possui: Evita divisão por zero onde não há pixels válidos na janela.
    11. O que pode acontecer se for modificada: Pode degradar desempenho no fallback sem NumPy ou criar vazamento de cor fora da pele.
    """
    r = max(1, int(raio))
    temp_v = [[0.0] * largura for _ in range(altura)]
    temp_w = [[0.0] * largura for _ in range(altura)]

    # Passo horizontal usando soma prefixada O(W) por linha
    for y in range(altura):
        linha_c = canal[y]
        linha_m = mascara_valida[y]
        pref_v = [0.0] * (largura + 1)
        pref_w = [0.0] * (largura + 1)
        for x in range(largura):
            w = linha_m[x]
            pref_v[x + 1] = pref_v[x] + linha_c[x] * w
            pref_w[x + 1] = pref_w[x] + w
        for x in range(largura):
            x0 = max(0, x - r)
            x1 = min(largura - 1, x + r) + 1
            temp_v[y][x] = pref_v[x1] - pref_v[x0]
            temp_w[y][x] = pref_w[x1] - pref_w[x0]

    # Passo vertical usando soma prefixada O(H) por coluna
    saida = [[0.0] * largura for _ in range(altura)]
    for x in range(largura):
        pref_v = [0.0] * (altura + 1)
        pref_w = [0.0] * (altura + 1)
        for y in range(altura):
            pref_v[y + 1] = pref_v[y] + temp_v[y][x]
            pref_w[y + 1] = pref_w[y] + temp_w[y][x]
        for y in range(altura):
            y0 = max(0, y - r)
            y1 = min(altura - 1, y + r) + 1
            sw = pref_w[y1] - pref_w[y0]
            saida[y][x] = (pref_v[y1] - pref_v[y0]) / sw if sw > 1e-5 else canal[y][x]

    return saida


def filtro_bilateral_preservando_poros(
    grade: Any,
    largura: int,
    altura: int,
    mapa_atuacao: Any,
    forca_suavizacao: float,
    preservacao_textura: float,
) -> Any:
    """
    1. O que é essa função: Filtro bilateral espacial+tonal adaptado em CPU para tratar pele mantendo poros visíveis.
    2. Para que serve: Suavizar variações médias de mancha sem destruir bordas de olhos, nariz nem a micro-granulação natural.
    3. O que ela faz na imagem: Pondera pixels vizinhos pela proximidade geométrica e semelhança tonal (OpenCV/scikit-image/NumPy), reinjetando textura fina.
    4. Quando é executada: No tratamento principal de skin_reconstruction.py.
    5. Quais dados recebe: grade RGB float, largura, altura, mapa_atuacao, forca_suavizacao e preservacao_textura.
    6. Quais dados devolve: Nova matriz RGB float suavizada somente dentro de mapa_atuacao.
    7. Quais bibliotecas utiliza: math, typing, numpy, opencv (cv2) e scikit-image quando disponíveis.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: sigma tonal adaptativo conforme preservacao_textura.
    10. Quais restrições possui: Raio contido para preservar micro-textura e desempenho em CPU móvel.
    11. O que pode acontecer se for modificada: Aumentar demais o sigma tonal cria aspecto de boneco de plástico.
    """
    sigma_cor = max(8.0, 28.0 * (1.15 - 0.55 * preservacao_textura))

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32)
        atuacao = np.asarray(mapa_atuacao, dtype=np.float32)

        if TEM_OPENCV and cv2 is not None:
            filtrada = cv2.bilateralFilter(
                np.clip(arr, 0.0, 255.0).astype(np.float32),
                d=5,
                sigmaColor=float(sigma_cor),
                sigmaSpace=2.2,
            )
        elif TEM_SKIMAGE and sk_restoration is not None:
            filtrada = (
                sk_restoration.denoise_bilateral(
                    np.clip(arr / 255.0, 0.0, 1.0),
                    win_size=5,
                    sigma_color=float(sigma_cor / 255.0),
                    sigma_spatial=1.5,
                    channel_axis=-1,
                ).astype(np.float32)
                * 255.0
            )
        else:
            pad = np.pad(arr, ((2, 2), (2, 2), (0, 0)), mode="edge")
            inv_2sigma2 = 1.0 / (2.0 * sigma_cor * sigma_cor)
            acc = np.zeros_like(arr)
            acc_w = np.zeros((altura, largura), dtype=np.float32)
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    w_esp = math.exp(-(dx * dx + dy * dy) / 4.5)
                    viz = pad[2 + dy : 2 + dy + altura, 2 + dx : 2 + dx + largura]
                    diff2 = np.mean((viz - arr) ** 2, axis=2)
                    w = (w_esp * np.exp(-diff2 * inv_2sigma2)).astype(np.float32)
                    acc += viz * w[:, :, None]
                    acc_w += w
            filtrada = acc / np.maximum(1e-6, acc_w)[:, :, None]

        mix = np.clip(forca_suavizacao * atuacao * (1.0 - 0.35 * preservacao_textura), 0.0, 0.85)
        mix = np.where(atuacao > 0.01, mix, 0.0)[:, :, None]
        saida_np = np.clip(arr + mix * (filtrada - arr), 0.0, 255.0).astype(np.float32)
        return saida_np if isinstance(grade, np.ndarray) else saida_np.tolist()

    saida = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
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

            mix = clamp_valor(forca_suavizacao * peso_m * (1.0 - 0.35 * preservacao_textura), 0.0, 0.85)
            saida[y][x][0] = clamp_valor(cr + mix * (filt_r - cr), 0.0, 255.0)
            saida[y][x][1] = clamp_valor(cg + mix * (filt_g - cg), 0.0, 255.0)
            saida[y][x][2] = clamp_valor(cb + mix * (filt_b - cb), 0.0, 255.0)

    return saida


def uniformizar_tonalidade_ycbcr(
    grade: Any,
    largura: int,
    altura: int,
    mapa_atuacao: Any,
    forca_uniformizacao: float,
) -> int:
    """
    1. O que é essa função: Uniformizador cromático YCbCr local para atenuar manchas avermelhadas/amarronzadas da pele.
    2. Para que serve: Corrigir irregularidades de pigmentação preservando o brilho natural da pele.
    3. O que ela faz na imagem: Modifica diretamente os pixels em 'grade' aproximando Cb e Cr da média suave local mantendo Y.
    4. Quando é executada: Após o filtro bilateral dentro de executar_reconstrucao_pele.
    5. Quais dados recebe: grade RGB float, largura, altura, mapa_atuacao e forca_uniformizacao (0..1).
    6. Quais dados devolve: Quantidade inteira de pixels com tonalidade ajustada.
    7. Quais bibliotecas utiliza: typing, numpy, opencv (cv2) e scipy quando disponíveis.
    8. Quais outras funções chama: clamp_valor, _aplicar_em_destino.
    9. Quais parâmetros controla: Desvio cromático máximo corrigido por ciclo.
    10. Quais restrições possui: Nunca zera completamente a variação cromática natural (limite máximo de mistura 0.65).
    11. O que pode acontecer se for modificada: Mistura acima de 0.85 pode apagar sardas naturais ou rubor saudável.
    """
    if forca_uniformizacao <= 0.01 or altura < 3 or largura < 3:
        return 0

    fator = clamp_valor(forca_uniformizacao * 0.65, 0.0, 0.65)

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32).copy()
        atuacao = np.asarray(mapa_atuacao, dtype=np.float32)

        r = arr[:, :, 0]
        g = arr[:, :, 1]
        b = arr[:, :, 2]
        y_c = 0.299 * r + 0.587 * g + 0.114 * b
        cb_c = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
        cr_c = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0

        valido = (atuacao > 0.01).astype(np.float32)
        if TEM_OPENCV and cv2 is not None:
            cont = cv2.boxFilter(valido, ddepth=-1, ksize=(5, 5), normalize=False)
            soma_cb = cv2.boxFilter(cb_c * valido, ddepth=-1, ksize=(5, 5), normalize=False)
            soma_cr = cv2.boxFilter(cr_c * valido, ddepth=-1, ksize=(5, 5), normalize=False)
        elif TEM_SCIPY and sp_ndimage is not None:
            cont = sp_ndimage.uniform_filter(valido, size=5, mode="nearest") * 25.0
            soma_cb = sp_ndimage.uniform_filter(cb_c * valido, size=5, mode="nearest") * 25.0
            soma_cr = sp_ndimage.uniform_filter(cr_c * valido, size=5, mode="nearest") * 25.0
        else:
            pad_v = np.pad(valido, 2, mode="edge")
            pad_cb = np.pad(cb_c * valido, 2, mode="edge")
            pad_cr = np.pad(cr_c * valido, 2, mode="edge")
            cont = np.zeros_like(valido)
            soma_cb = np.zeros_like(cb_c)
            soma_cr = np.zeros_like(cr_c)
            for dy in range(5):
                for dx in range(5):
                    cont += pad_v[dy : dy + altura, dx : dx + largura]
                    soma_cb += pad_cb[dy : dy + altura, dx : dx + largura]
                    soma_cr += pad_cr[dy : dy + altura, dx : dx + largura]

        mascara_aj = np.zeros((altura, largura), dtype=bool)
        mascara_aj[1:-1, 1:-1] = (atuacao[1:-1, 1:-1] > 0.02) & (cont[1:-1, 1:-1] >= 3.0)
        ajustados = int(np.sum(mascara_aj))
        if ajustados == 0:
            return 0

        cont_seg = np.maximum(cont, 1.0)
        cb_novo = cb_c + (soma_cb / cont_seg - cb_c) * fator * atuacao
        cr_novo = cr_c + (soma_cr / cont_seg - cr_c) * fator * atuacao
        cb_d = cb_novo - 128.0
        cr_d = cr_novo - 128.0

        novo_r = np.clip(y_c + 1.402 * cr_d, 0.0, 255.0)
        novo_g = np.clip(y_c - 0.344136 * cb_d - 0.714136 * cr_d, 0.0, 255.0)
        novo_b = np.clip(y_c + 1.772 * cb_d, 0.0, 255.0)
        novo_rgb = np.stack([novo_r, novo_g, novo_b], axis=2).astype(np.float32)

        saida_np = np.where(mascara_aj[:, :, None], novo_rgb, arr).astype(np.float32)
        _aplicar_em_destino(grade, saida_np)
        return ajustados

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

            cb_d = cb_novo - 128.0
            cr_d = cr_novo - 128.0
            grade[y][x][0] = clamp_valor(y_c + 1.402 * cr_d, 0.0, 255.0)
            grade[y][x][1] = clamp_valor(y_c - 0.344136 * cb_d - 0.714136 * cr_d, 0.0, 255.0)
            grade[y][x][2] = clamp_valor(y_c + 1.772 * cb_d, 0.0, 255.0)
            ajustados += 1

    return ajustados


def reconstruir_pequenas_manchas_locais(
    grade: Any,
    largura: int,
    altura: int,
    mapa_atuacao: Any,
    intensidade_reparo: float,
) -> int:
    """
    1. O que é essa função: Reparador pontual de pequenas imperfeições isoladas (manchas, pontinhos escuros ou falhas) por anel 5x5 + OpenCV inpaint.
    2. Para que serve: Reconstruir pequenos defeitos da pele usando apenas os pixels sadios imediatamente ao redor.
    3. O que ela faz na imagem: Detecta picos locais isolados acima do limiar e interpola suavemente com a borda externa 5x5 (reforçada por cv2.inpaint TELEA quando disponível).
    4. Quando é executada: Antes ou durante o polimento de pele em skin_reconstruction.py.
    5. Quais dados recebe: grade RGB float, largura, altura, mapa_atuacao e intensidade_reparo (0..1).
    6. Quais dados devolve: Quantidade de pixels de pequenas regiões reparados.
    7. Quais bibliotecas utiliza: typing, numpy e opencv (cv2) quando disponíveis.
    8. Quais outras funções chama: clamp_valor, _aplicar_em_destino.
    9. Quais parâmetros controla: Limiar de anomalia local de luminância.
    10. Quais restrições possui: Só repara pontos pequenos isolados; áreas grandes danificadas não são inventadas.
    11. O que pode acontecer se for modificada: Limiar muito baixo pode remover pintas reais características da pessoa.
    """
    if intensidade_reparo <= 0.01 or altura < 5 or largura < 5:
        return 0

    forca = clamp_valor(intensidade_reparo, 0.0, 0.9)

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32).copy()
        atuacao = np.asarray(mapa_atuacao, dtype=np.float32)

        kernel_anel = np.array(
            [
                [1, 1, 1, 1, 1],
                [1, 0, 0, 0, 1],
                [1, 0, 0, 0, 1],
                [1, 0, 0, 0, 1],
                [1, 1, 1, 1, 1],
            ],
            dtype=np.float32,
        ) / 16.0

        if TEM_OPENCV and cv2 is not None:
            med_rgb = cv2.filter2D(arr, -1, kernel_anel, borderType=cv2.BORDER_REPLICATE)
        else:
            pad = np.pad(arr, ((2, 2), (2, 2), (0, 0)), mode="edge")
            med_rgb = np.zeros_like(arr)
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    if abs(dy) == 2 or abs(dx) == 2:
                        med_rgb += pad[2 + dy : 2 + dy + altura, 2 + dx : 2 + dx + largura]
            med_rgb /= 16.0

        luma_c = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        luma_med = 0.299 * med_rgb[:, :, 0] + 0.587 * med_rgb[:, :, 1] + 0.114 * med_rgb[:, :, 2]
        diff = np.abs(luma_c - luma_med)

        mascara_pts = np.zeros((altura, largura), dtype=bool)
        mascara_pts[2:-2, 2:-2] = (atuacao[2:-2, 2:-2] > 0.05) & (diff[2:-2, 2:-2] > 14.0) & (diff[2:-2, 2:-2] < 65.0)
        reparados = int(np.sum(mascara_pts))
        if reparados == 0:
            return 0

        alvo_rgb = med_rgb
        if TEM_OPENCV and cv2 is not None and reparados <= int(0.12 * largura * altura):
            mask_u8 = mascara_pts.astype(np.uint8) * 255
            inp_rgb = cv2.inpaint(
                np.clip(arr, 0, 255).astype(np.uint8),
                mask_u8,
                3,
                cv2.INPAINT_TELEA,
            ).astype(np.float32)
            alvo_rgb = 0.55 * med_rgb + 0.45 * inp_rgb

        mist = np.clip(forca * atuacao * 0.75, 0.0, 0.85)[:, :, None]
        reparado_rgb = np.clip(arr + mist * (alvo_rgb - arr), 0.0, 255.0)
        saida_np = np.where(mascara_pts[:, :, None], reparado_rgb, arr).astype(np.float32)
        _aplicar_em_destino(grade, saida_np)
        return reparados

    copia = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    reparados = 0

    for y in range(2, altura - 2):
        for x in range(2, largura - 2):
            w = mapa_atuacao[y][x]
            if w <= 0.05:
                continue
            r, g, b = copia[y][x]
            luma_c = 0.299 * r + 0.587 * g + 0.114 * b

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

            diff = abs(luma_c - luma_med)
            if 14.0 < diff < 65.0:
                mist = clamp_valor(forca * w * 0.75, 0.0, 0.85)
                grade[y][x][0] = clamp_valor(r + mist * (med_r - r), 0.0, 255.0)
                grade[y][x][1] = clamp_valor(g + mist * (med_g - g), 0.0, 255.0)
                grade[y][x][2] = clamp_valor(b + mist * (med_b - b), 0.0, 255.0)
                reparados += 1

    return reparados


def equalizar_iluminacao_pele(
    grade: Any,
    largura: int,
    altura: int,
    mapa_atuacao: Any,
    forca_equalizacao: float,
) -> int:
    """
    1. O que é essa função: Harmonizador de luminância local para reduzir manchas de sombra e desníveis de exposição entre pele do rosto e do corpo.
    2. Para que serve: Deixar o tom de iluminação da pele coerente entre pescoço, rosto, colo, braços e pernas sem lavar luzes nem sombras naturais.
    3. O que ela faz na imagem: Ajusta suavemente a luminância (canal Y) em direção à média sutil dos pixels vizinhos de pele dentro de mapa_atuacao.
    4. Quando é executada: Após uniformizar_tonalidade_ycbcr em executar_reconstrucao_pele.
    5. Quais dados recebe: grade RGB float, largura, altura, mapa_atuacao e forca_equalizacao (0..1).
    6. Quais dados devolve: Quantidade de pixels de pele com iluminação equalizada.
    7. Quais bibliotecas utiliza: typing, numpy, opencv e scipy quando disponíveis.
    8. Quais outras funções chama: clamp_valor, _aplicar_em_destino.
    9. Quais parâmetros controla: Limite máximo de correção de brilho (0.35).
    10. Quais restrições possui: Nunca satura brancos (>255) nem apaga contornos anatômicos fortes.
    11. O que pode acontecer se for modificada: Mistura alta pode deixar a fotografia plana e sem volume 3D.
    """
    if forca_equalizacao <= 0.02 or altura < 5 or largura < 5:
        return 0
    fator = clamp_valor(forca_equalizacao * 0.35, 0.0, 0.35)

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32).copy()
        atuacao = np.asarray(mapa_atuacao, dtype=np.float32)
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        valido = (atuacao > 0.05).astype(np.float32)

        if TEM_OPENCV and cv2 is not None:
            cont = cv2.boxFilter(valido, ddepth=-1, ksize=(5, 5), normalize=False)
            soma_l = cv2.boxFilter(luma * valido, ddepth=-1, ksize=(5, 5), normalize=False)
        elif TEM_SCIPY and sp_ndimage is not None:
            cont = sp_ndimage.uniform_filter(valido, size=5, mode="nearest") * 25.0
            soma_l = sp_ndimage.uniform_filter(luma * valido, size=5, mode="nearest") * 25.0
        else:
            pad_v = np.pad(valido, 2, mode="edge")
            pad_l = np.pad(luma * valido, 2, mode="edge")
            cont = np.zeros_like(valido)
            soma_l = np.zeros_like(luma)
            for dy in range(0, 5, 2):
                for dx in range(0, 5, 2):
                    cont += pad_v[dy : dy + altura, dx : dx + largura]
                    soma_l += pad_l[dy : dy + altura, dx : dx + largura]

        luma_med = soma_l / np.maximum(cont, 1.0)
        delta_l = (luma_med - luma) * fator * atuacao
        mascara_eq = np.zeros((altura, largura), dtype=bool)
        mascara_eq[2:-2, 2:-2] = (
            (atuacao[2:-2, 2:-2] > 0.05)
            & (cont[2:-2, 2:-2] >= 3.0)
            & (np.abs(delta_l[2:-2, 2:-2]) > 0.25)
        )
        ajustados = int(np.sum(mascara_eq))
        if ajustados == 0:
            return 0

        saida_np = np.where(
            mascara_eq[:, :, None],
            np.clip(arr + delta_l[:, :, None], 0.0, 255.0),
            arr,
        ).astype(np.float32)
        _aplicar_em_destino(grade, saida_np)
        return ajustados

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


def equalizar_macro_iluminacao_rosto_corpo(
    grade: Any,
    largura: int,
    altura: int,
    mapa_atuacao: Any,
    mapa_protecao: Any,
    forca_harmonizacao: float = 0.45,
    mapa_facial: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Harmonizador multiescala em macro-escala (Lab/YCbCr) entre rosto, pescoço e corpo preservando micro-poros.
    2. Para que serve: Corrigir desníveis amplos de exposição ou temperatura de cor entre pele do rosto e pele corporal sem apagar textura fina.
    3. O que ela faz na imagem: Separa a banda macro-espacial (raio proporcional ao tamanho da foto) em Lab/YCbCr e desloca apenas a banda macro em direção coerente, mantendo intactos os detalhes de alta frequência (poros = pixel - macro).
    4. Quando é executada: Na Etapa 9 (executar_reconstrucao_pele) logo após a equalização local de luminância.
    5. Quais dados recebe: grade RGB float, largura, altura, mapa_atuacao, mapa_protecao, forca_harmonizacao e mapa_facial opcional.
    6. Quais dados devolve: Dicionário com 'pixels_harmonizados', 'raio_macro_px', 'espaco_cor', 'desvio_luminancia_antes', 'desvio_luminancia_depois' e 'poros_preservados'.
    7. Quais bibliotecas utiliza: math, typing, numpy, opencv (cv2 COLOR_RGB2LAB quando disponível) e scipy.
    8. Quais outras funções chama: clamp_valor, _aplicar_em_destino, _suavizar_canal_separavel_python.
    9. Quais parâmetros controla: Limite máximo de deslocamento macro de luminância (+/-18) e crominância (+/-12) para manter identidade.
    10. Quais restrições possui: Nunca altera pixels protegidos (mapa_protecao >= 0.99) nem soma desvio que destrua volume anatômico.
    11. O que pode acontecer se for modificada: Aplicar mudança em banda de alta frequência apagaria poros naturais da pele.
    """
    if forca_harmonizacao <= 0.02 or altura < 8 or largura < 8:
        return {
            "pixels_harmonizados": 0,
            "raio_macro_px": 0,
            "espaco_cor": "inativo",
            "desvio_luminancia_antes": 0.0,
            "desvio_luminancia_depois": 0.0,
            "poros_preservados": True,
        }

    raio_macro = max(4, min(26, int(round(min(largura, altura) * 0.14))))
    ksize = raio_macro * 2 + 1
    fator_l = clamp_valor(forca_harmonizacao * 0.34, 0.0, 0.34)
    fator_c = clamp_valor(forca_harmonizacao * 0.42, 0.0, 0.42)

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32).copy()
        atuacao = np.asarray(mapa_atuacao, dtype=np.float32)
        prot = np.asarray(mapa_protecao, dtype=np.float32)
        ativo = (atuacao > 0.05) & (prot < 0.99)
        n_ativo = int(np.sum(ativo))
        if n_ativo < 4:
            return {
                "pixels_harmonizados": 0,
                "raio_macro_px": raio_macro,
                "espaco_cor": "ycbcr_numpy",
                "desvio_luminancia_antes": 0.0,
                "desvio_luminancia_depois": 0.0,
                "poros_preservados": True,
            }

        peso_valido = np.where(ativo, atuacao, 0.0).astype(np.float32)
        if TEM_OPENCV and cv2 is not None:
            espaco = "lab_opencv"
            lab = cv2.cvtColor(np.clip(arr, 0.0, 255.0).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
            c0, c1, c2 = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
            denom = np.maximum(1e-4, cv2.boxFilter(peso_valido, ddepth=-1, ksize=(ksize, ksize), normalize=False))
            m0 = cv2.boxFilter(c0 * peso_valido, ddepth=-1, ksize=(ksize, ksize), normalize=False) / denom
            m1 = cv2.boxFilter(c1 * peso_valido, ddepth=-1, ksize=(ksize, ksize), normalize=False) / denom
            m2 = cv2.boxFilter(c2 * peso_valido, ddepth=-1, ksize=(ksize, ksize), normalize=False) / denom
        else:
            espaco = "ycbcr_scipy" if (TEM_SCIPY and sp_ndimage is not None) else "ycbcr_numpy"
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            c0 = 0.299 * r + 0.587 * g + 0.114 * b
            c1 = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
            c2 = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
            if TEM_SCIPY and sp_ndimage is not None:
                sigma_m = max(1.5, raio_macro * 0.55)
                denom = np.maximum(1e-4, sp_ndimage.gaussian_filter(peso_valido, sigma=sigma_m, mode="nearest"))
                m0 = sp_ndimage.gaussian_filter(c0 * peso_valido, sigma=sigma_m, mode="nearest") / denom
                m1 = sp_ndimage.gaussian_filter(c1 * peso_valido, sigma=sigma_m, mode="nearest") / denom
                m2 = sp_ndimage.gaussian_filter(c2 * peso_valido, sigma=sigma_m, mode="nearest") / denom
            else:
                # Filtro separável rápido em NumPy com soma cumulativa
                m_mask = peso_valido
                denom = np.maximum(1e-4, np.sum(m_mask))
                # Média local em janela reduzida + média regional para capturar macro sem custo quadrático
                pad_v = np.pad(m_mask, 3, mode="edge")
                pad_0 = np.pad(c0 * m_mask, 3, mode="edge")
                pad_1 = np.pad(c1 * m_mask, 3, mode="edge")
                pad_2 = np.pad(c2 * m_mask, 3, mode="edge")
                acc_w = np.zeros_like(m_mask)
                acc_0 = np.zeros_like(c0)
                acc_1 = np.zeros_like(c1)
                acc_2 = np.zeros_like(c2)
                for dy in range(0, 7, 2):
                    for dx in range(0, 7, 2):
                        acc_w += pad_v[dy : dy + altura, dx : dx + largura]
                        acc_0 += pad_0[dy : dy + altura, dx : dx + largura]
                        acc_1 += pad_1[dy : dy + altura, dx : dx + largura]
                        acc_2 += pad_2[dy : dy + altura, dx : dx + largura]
                acc_w = np.maximum(1e-4, acc_w)
                m0 = acc_0 / acc_w
                m1 = acc_1 / acc_w
                m2 = acc_2 / acc_w

        # Referência âncora de pele (prioriza pele facial se informada para harmonizar pescoço e corpo)
        ref_mask = ativo
        if mapa_facial is not None:
            mf = np.asarray(mapa_facial, dtype=np.float32)
            cand_face = ativo & (mf > 0.25)
            if int(np.sum(cand_face)) >= 6:
                ref_mask = cand_face

        w_ref = peso_valido[ref_mask]
        soma_w_ref = float(np.maximum(1e-5, np.sum(w_ref)))
        ref0 = float(np.sum(c0[ref_mask] * w_ref) / soma_w_ref)
        ref1 = float(np.sum(c1[ref_mask] * w_ref) / soma_w_ref)
        ref2 = float(np.sum(c2[ref_mask] * w_ref) / soma_w_ref)

        alvo0 = 0.62 * m0 + 0.38 * ref0
        alvo1 = 0.55 * m1 + 0.45 * ref1
        alvo2 = 0.55 * m2 + 0.45 * ref2

        # Preserva micro-textura (alta frequência = c - m): soma apenas delta macro suave limitado
        if espaco == "lab_opencv":
            d0 = np.clip((alvo0 - m0) * fator_l * atuacao, -10.0, 10.0)
            d1 = np.clip((alvo1 - m1) * fator_c * atuacao, -8.0, 8.0)
            d2 = np.clip((alvo2 - m2) * fator_c * atuacao, -8.0, 8.0)
            lab_novo = lab.copy()
            lab_novo[:, :, 0] = np.clip(c0 + d0, 0.0, 100.0)
            lab_novo[:, :, 1] = np.clip(c1 + d1, -127.0, 127.0)
            lab_novo[:, :, 2] = np.clip(c2 + d2, -127.0, 127.0)
            novo_rgb = np.clip(cv2.cvtColor(lab_novo, cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0).astype(np.float32)
            desvio_antes = float(np.std(c0[ativo]))
            desvio_depois = float(np.std(lab_novo[:, :, 0][ativo]))
        else:
            d0 = np.clip((alvo0 - m0) * fator_l * atuacao, -18.0, 18.0)
            d1 = np.clip((alvo1 - m1) * fator_c * atuacao, -12.0, 12.0)
            d2 = np.clip((alvo2 - m2) * fator_c * atuacao, -12.0, 12.0)
            y_novo = np.clip(c0 + d0, 0.0, 255.0)
            cb_d = np.clip(c1 + d1, 0.0, 255.0) - 128.0
            cr_d = np.clip(c2 + d2, 0.0, 255.0) - 128.0
            nr = np.clip(y_novo + 1.402 * cr_d, 0.0, 255.0)
            ng = np.clip(y_novo - 0.344136 * cb_d - 0.714136 * cr_d, 0.0, 255.0)
            nb = np.clip(y_novo + 1.772 * cb_d, 0.0, 255.0)
            novo_rgb = np.stack([nr, ng, nb], axis=2).astype(np.float32)
            desvio_antes = float(np.std(c0[ativo]))
            desvio_depois = float(np.std(y_novo[ativo]))

        alterado = ativo & (np.max(np.abs(novo_rgb - arr), axis=2) > 0.12)
        n_ajust = int(np.sum(alterado))
        if n_ajust == 0:
            return {
                "pixels_harmonizados": 0,
                "raio_macro_px": raio_macro,
                "espaco_cor": espaco,
                "desvio_luminancia_antes": round(desvio_antes, 3),
                "desvio_luminancia_depois": round(desvio_depois, 3),
                "poros_preservados": True,
            }

        saida_np = np.where(ativo[:, :, None], novo_rgb, arr).astype(np.float32)
        _aplicar_em_destino(grade, saida_np)
        return {
            "pixels_harmonizados": n_ajust,
            "raio_macro_px": raio_macro,
            "espaco_cor": espaco,
            "desvio_luminancia_antes": round(desvio_antes, 3),
            "desvio_luminancia_depois": round(desvio_depois, 3),
            "poros_preservados": True,
        }

    # Caminho Python puro com média separável O(W*H) em YCbCr
    y_grid = [[0.0] * largura for _ in range(altura)]
    cb_grid = [[0.0] * largura for _ in range(altura)]
    cr_grid = [[0.0] * largura for _ in range(altura)]
    mask_val = [[0.0] * largura for _ in range(altura)]

    pontos_ativos: List[tuple] = []
    soma_y_ref = soma_cb_ref = soma_cr_ref = soma_w_ref = 0.0
    soma_y_face = soma_cb_face = soma_cr_face = soma_w_face = 0.0
    cont_face = 0

    for yy in range(altura):
        for xx in range(largura):
            r, g, b = grade[yy][xx]
            yc = 0.299 * float(r) + 0.587 * float(g) + 0.114 * float(b)
            cbc = -0.168736 * float(r) - 0.331264 * float(g) + 0.5 * float(b) + 128.0
            crc = 0.5 * float(r) - 0.418688 * float(g) - 0.081312 * float(b) + 128.0
            y_grid[yy][xx] = yc
            cb_grid[yy][xx] = cbc
            cr_grid[yy][xx] = crc

            w_at = float(mapa_atuacao[yy][xx])
            if w_at > 0.05 and float(mapa_protecao[yy][xx]) < 0.99:
                mask_val[yy][xx] = w_at
                pontos_ativos.append((yy, xx, w_at))
                soma_y_ref += yc * w_at
                soma_cb_ref += cbc * w_at
                soma_cr_ref += crc * w_at
                soma_w_ref += w_at
                if mapa_facial is not None and float(mapa_facial[yy][xx]) > 0.25:
                    soma_y_face += yc * w_at
                    soma_cb_face += cbc * w_at
                    soma_cr_face += crc * w_at
                    soma_w_face += w_at
                    cont_face += 1

    if len(pontos_ativos) < 4:
        return {
            "pixels_harmonizados": 0,
            "raio_macro_px": raio_macro,
            "espaco_cor": "ycbcr_python_puro",
            "desvio_luminancia_antes": 0.0,
            "desvio_luminancia_depois": 0.0,
            "poros_preservados": True,
        }

    m_y = _suavizar_canal_separavel_python(y_grid, mask_val, largura, altura, raio_macro)
    m_cb = _suavizar_canal_separavel_python(cb_grid, mask_val, largura, altura, raio_macro)
    m_cr = _suavizar_canal_separavel_python(cr_grid, mask_val, largura, altura, raio_macro)

    if cont_face >= 6 and soma_w_face > 1e-5:
        ref_y = soma_y_face / soma_w_face
        ref_cb = soma_cb_face / soma_w_face
        ref_cr = soma_cr_face / soma_w_face
    else:
        denom_ref = max(1e-5, soma_w_ref)
        ref_y = soma_y_ref / denom_ref
        ref_cb = soma_cb_ref / denom_ref
        ref_cr = soma_cr_ref / denom_ref

    lumas_antes: List[float] = []
    lumas_depois: List[float] = []
    ajustados = 0

    for yy, xx, w_at in pontos_ativos:
        yc = y_grid[yy][xx]
        cbc = cb_grid[yy][xx]
        crc = cr_grid[yy][xx]
        lumas_antes.append(yc)

        alvo_y = 0.62 * m_y[yy][xx] + 0.38 * ref_y
        alvo_cb = 0.55 * m_cb[yy][xx] + 0.45 * ref_cb
        alvo_cr = 0.55 * m_cr[yy][xx] + 0.45 * ref_cr

        dy = clamp_valor((alvo_y - m_y[yy][xx]) * fator_l * w_at, -18.0, 18.0)
        dcb = clamp_valor((alvo_cb - m_cb[yy][xx]) * fator_c * w_at, -12.0, 12.0)
        dcr = clamp_valor((alvo_cr - m_cr[yy][xx]) * fator_c * w_at, -12.0, 12.0)

        y_novo = clamp_valor(yc + dy, 0.0, 255.0)
        cb_d = clamp_valor(cbc + dcb, 0.0, 255.0) - 128.0
        cr_d = clamp_valor(crc + dcr, 0.0, 255.0) - 128.0
        lumas_depois.append(y_novo)

        nr = clamp_valor(y_novo + 1.402 * cr_d, 0.0, 255.0)
        ng = clamp_valor(y_novo - 0.344136 * cb_d - 0.714136 * cr_d, 0.0, 255.0)
        nb = clamp_valor(y_novo + 1.772 * cb_d, 0.0, 255.0)

        px_orig = grade[yy][xx]
        if (
            abs(nr - float(px_orig[0])) > 0.12
            or abs(ng - float(px_orig[1])) > 0.12
            or abs(nb - float(px_orig[2])) > 0.12
        ):
            ajustados += 1
        grade[yy][xx][0] = nr
        grade[yy][xx][1] = ng
        grade[yy][xx][2] = nb

    mu_a = sum(lumas_antes) / len(lumas_antes)
    mu_d = sum(lumas_depois) / len(lumas_depois)
    std_a = math.sqrt(sum((v - mu_a) ** 2 for v in lumas_antes) / len(lumas_antes))
    std_d = math.sqrt(sum((v - mu_d) ** 2 for v in lumas_depois) / len(lumas_depois))

    return {
        "pixels_harmonizados": ajustados,
        "raio_macro_px": raio_macro,
        "espaco_cor": "ycbcr_python_puro",
        "desvio_luminancia_antes": round(std_a, 3),
        "desvio_luminancia_depois": round(std_d, 3),
        "poros_preservados": True,
    }


def suavizar_transicao_bordas(
    grade_original: Any,
    grade_processada: Any,
    largura: int,
    altura: int,
    mapa_atuacao: Any,
    mapa_protecao: Any,
) -> int:
    """
    1. O que é essa função: Suavizador explícito da faixa de transição nas bordas das máscaras de pele.
    2. Para que serve: Evitar linhas de recorte ou halos artificiais entre regiões de pele editadas e áreas originais/roupas.
    3. O que ela faz na imagem: Interpola suavemente pixels na faixa intermediária da máscara (0.02 < w < 0.65) respeitando áreas bloqueadas.
    4. Quando é executada: Ao final de executar_reconstrucao_pele.
    5. Quais dados recebe: grade_original, grade_processada, largura, altura, mapa_atuacao e mapa_protecao.
    6. Quais dados devolve: Quantidade de pixels de borda suavizados.
    7. Quais bibliotecas utiliza: typing, numpy e scipy quando disponíveis.
    8. Quais outras funções chama: clamp_valor, _aplicar_em_destino.
    9. Quais parâmetros controla: Faixa de transição (0.02 a 0.65).
    10. Quais restrições possui: Nunca altera pixels onde mapa_protecao >= 0.99.
    11. O que pode acontecer se for modificada: Sem esta etapa, edições intensas de cor deixam degrau visível na margem da máscara.
    """
    if altura < 3 or largura < 3:
        return 0

    if TEM_NUMPY and np is not None:
        orig_np = np.asarray(grade_original, dtype=np.float32)
        proc_np = np.asarray(grade_processada, dtype=np.float32).copy()
        atuacao = np.asarray(mapa_atuacao, dtype=np.float32)
        prot = np.asarray(mapa_protecao, dtype=np.float32)

        mascara_borda = np.zeros((altura, largura), dtype=bool)
        mascara_borda[1:-1, 1:-1] = (
            (prot[1:-1, 1:-1] < 0.99)
            & (atuacao[1:-1, 1:-1] > 0.02)
            & (atuacao[1:-1, 1:-1] < 0.65)
        )
        suavizados = int(np.sum(mascara_borda))
        if suavizados == 0:
            return 0

        f_borda = np.clip(atuacao / 0.65, 0.0, 1.0)
        if TEM_SCIPY and sp_ndimage is not None:
            f_borda = sp_ndimage.gaussian_filter(f_borda, sigma=0.7)
        f_suave = (f_borda * f_borda * (3.0 - 2.0 * f_borda))[:, :, None]
        mist = np.clip(orig_np + f_suave * (proc_np - orig_np), 0.0, 255.0)
        saida_np = np.where(mascara_borda[:, :, None], mist, proc_np).astype(np.float32)
        _aplicar_em_destino(grade_processada, saida_np)
        return suavizados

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
    grade: Any,
    largura: int,
    altura: int,
    mapa_mascaras_pele: Any,
    mapa_protecao: Any,
    params_pele: Dict[str, Any],
    intensidade_global: float = 1.0,
    mapa_facial: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Controlador completo do Motor de Reconstrução e Tratamento de Pele multiescala em CPU.
    2. Para que serve: Reduzir imperfeições, uniformizar tons, harmonizar iluminação em macro-escala (rosto/pescoço/corpo), reparar pontos e suavizar bordas sem aspecto plástico.
    3. O que ela faz na imagem: Combina detector YCbCr, filtro bilateral preservador de poros, inpainting local, uniformização cromática, equalização local e macro-escala Lab/YCbCr e suavização de transição.
    4. Quando é executada: Etapa 9 do pipeline integrado quando há máscaras corporais/faciais/pele ativas.
    5. Quais dados recebe: grade RGB float, largura, altura, mapa_mascaras_pele, mapa_protecao, params_pele, intensidade_global e mapa_facial opcional.
    6. Quais dados devolve: Dicionário com 'grade_saida', 'executado', 'pixels_processados', 'harmonizacao_macro_px', 'poros_preservados', 'tempo_ms' e 'operacoes'.
    7. Quais bibliotecas utiliza: time, typing, numpy, opencv, scipy, scikit-image e engine.segmentation.
    8. Quais outras funções chama: gerar_mapa_pele_ycbcr, filtro_bilateral_preservando_poros, uniformizar_tonalidade_ycbcr, reconstruir_pequenas_manchas_locais, equalizar_iluminacao_pele, equalizar_macro_iluminacao_rosto_corpo, suavizar_transicao_bordas.
    9. Quais parâmetros controla: uniformizacao_tom, suavizacao_bilateral, reducao_manchas, preservacao_textura, equalizacao_iluminacao, harmonizacao_macro_tom.
    10. Quais restrições possui: Protege pixels bloqueados (mapa_protecao >= 0.99), mantém micro-poros intactos e corrige transição nas bordas da máscara.
    11. O que pode acontecer se for modificada: Pode comprometer detalhes de roupa ou cabelo se ignorar o mapa YCbCr.
    """
    inicio = time.perf_counter()
    operacoes: List[str] = []

    uniformizacao = clamp_valor(float(params_pele.get("uniformizacao_tom", 0.50)) * intensidade_global, 0.0, 1.0)
    suav_bilateral = clamp_valor(float(params_pele.get("suavizacao_bilateral", 0.45)) * intensidade_global, 0.0, 1.0)
    reducao_manchas = clamp_valor(float(params_pele.get("reducao_manchas", 0.50)) * intensidade_global, 0.0, 1.0)
    preserv_textura = clamp_valor(float(params_pele.get("preservacao_textura", 0.80)), 0.1, 1.0)
    eq_iluminacao = clamp_valor(float(params_pele.get("equalizacao_iluminacao", 0.35)) * intensidade_global, 0.0, 1.0)
    harm_macro = clamp_valor(
        float(params_pele.get("harmonizacao_macro_tom", max(uniformizacao * 0.85, eq_iluminacao))) * intensidade_global,
        0.0,
        1.0,
    )

    if (
        uniformizacao <= 0.005
        and suav_bilateral <= 0.005
        and reducao_manchas <= 0.005
        and eq_iluminacao <= 0.005
        and harm_macro <= 0.005
    ):
        return {
            "grade_saida": grade,
            "executado": False,
            "pixels_processados": 0,
            "harmonizacao_macro_px": 0,
            "poros_preservados": True,
            "tempo_ms": 0.0,
            "operacoes": ["Reconstrução de pele em modo neutro (intensidade efetiva = 0)."],
        }

    if TEM_NUMPY and np is not None:
        arr_orig = np.asarray(grade, dtype=np.float32)
        m_pele = np.asarray(mapa_mascaras_pele, dtype=np.float32)
        m_prot = np.asarray(mapa_protecao, dtype=np.float32)
        mapa_ycbcr = gerar_mapa_pele_ycbcr(arr_orig, largura, altura, m_pele, retornar_numpy=True)
        peso_pele = np.maximum(0.20 * m_pele, mapa_ycbcr)
        w_final = np.clip(peso_pele * (1.0 - m_prot), 0.0, 1.0)
        ativo = (m_pele > 0.01) & (m_prot < 0.99) & (w_final > 0.02)
        mapa_atuacao_np = np.where(ativo, w_final, 0.0).astype(np.float32)
        pixels_candidatos = int(np.sum(ativo))

        if pixels_candidatos == 0:
            return {
                "grade_saida": grade,
                "executado": False,
                "pixels_processados": 0,
                "harmonizacao_macro_px": 0,
                "poros_preservados": True,
                "tempo_ms": round((time.perf_counter() - inicio) * 1000.0, 2),
                "operacoes": ["Nenhum pixel dentro das máscaras editáveis de pele encontrado."],
            }

        processada_np = filtro_bilateral_preservando_poros(
            arr_orig, largura, altura, mapa_atuacao_np, suav_bilateral, preserv_textura
        )
        operacoes.append(f"Filtro bilateral preservador de poros em {pixels_candidatos} px")

        reparados = reconstruir_pequenas_manchas_locais(
            processada_np, largura, altura, mapa_atuacao_np, reducao_manchas
        )
        if reparados > 0:
            operacoes.append(f"Reconstrução local (anel + inpaint) em {reparados} ponto(s)")

        uniformizados = uniformizar_tonalidade_ycbcr(
            processada_np, largura, altura, mapa_atuacao_np, uniformizacao
        )
        if uniformizados > 0:
            operacoes.append(f"Uniformização cromática YCbCr aplicada em {uniformizados} px")

        equalizados = equalizar_iluminacao_pele(
            processada_np, largura, altura, mapa_atuacao_np, eq_iluminacao
        )
        if equalizados > 0:
            operacoes.append(f"Equalização local de iluminação em {equalizados} px")

        macro_res = equalizar_macro_iluminacao_rosto_corpo(
            processada_np,
            largura,
            altura,
            mapa_atuacao_np,
            m_prot,
            harm_macro,
            mapa_facial=mapa_facial,
        )
        macro_px = int(macro_res.get("pixels_harmonizados", 0))
        if macro_px > 0:
            operacoes.append(
                f"Harmonização macro-escala ({macro_res.get('espaco_cor', 'lab_ycbcr')}, "
                f"raio={macro_res.get('raio_macro_px', 0)}px) rosto↔pescoço↔corpo em {macro_px} px mantendo poros"
            )

        suav_bordas = suavizar_transicao_bordas(
            arr_orig, processada_np, largura, altura, mapa_atuacao_np, m_prot
        )
        if suav_bordas > 0:
            operacoes.append(f"Suavização de transição na borda da máscara ({suav_bordas} px)")

        processada_np = np.where(m_prot[:, :, None] >= 0.99, arr_orig, processada_np).astype(np.float32)
        grade_saida: Any = processada_np if isinstance(grade, np.ndarray) else processada_np.tolist()
        if isinstance(grade, list):
            for y in range(altura):
                for x in range(largura):
                    if float(m_prot[y, x]) >= 0.99:
                        grade_saida[y][x] = grade[y][x]

        return {
            "grade_saida": grade_saida,
            "executado": True,
            "pixels_processados": pixels_candidatos,
            "harmonizacao_macro_px": macro_px,
            "poros_preservados": bool(macro_res.get("poros_preservados", True)),
            "tempo_ms": round((time.perf_counter() - inicio) * 1000.0, 2),
            "operacoes": operacoes,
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
            "harmonizacao_macro_px": 0,
            "poros_preservados": True,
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
        operacoes.append(f"Equalização local de iluminação em {equalizados} px")

    macro_res = equalizar_macro_iluminacao_rosto_corpo(
        processada,
        largura,
        altura,
        mapa_atuacao,
        mapa_protecao,
        harm_macro,
        mapa_facial=mapa_facial,
    )
    macro_px = int(macro_res.get("pixels_harmonizados", 0))
    if macro_px > 0:
        operacoes.append(
            f"Harmonização macro-escala ({macro_res.get('espaco_cor', 'ycbcr')}, "
            f"raio={macro_res.get('raio_macro_px', 0)}px) rosto↔pescoço↔corpo em {macro_px} px mantendo poros"
        )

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
        "harmonizacao_macro_px": macro_px,
        "poros_preservados": bool(macro_res.get("poros_preservados", True)),
        "tempo_ms": tempo_ms,
        "operacoes": operacoes,
    }
