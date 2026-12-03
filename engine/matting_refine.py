# ==============================================================================
# Nome do arquivo: matting_refine.py
# Caminho: /engine/matting_refine.py
# Finalidade: Refinamento local de bordas de silhueta corporal em CPU offline,
#             incluindo geração de trimap, GrabCut com inicialização por máscara,
#             refinamento fino de alfa (PyMatting / Guided Filter / Bilateral),
#             suporte opcional ao modelo humano U2Net/Silueta (rembg/ONNX CPU) e
#             refinamento interativo por pincel ("é corpo" / "é fundo").
# O que ele controla:
#   - Construção de trimap (primeiro plano certo, fundo certo, região incerta)
#   - Execução de GrabCut com máscara e fallback CPU puro quando OpenCV falta
#   - Refinamento alfa fino de cabelo e bordas (PyMatting -> ximgproc -> Bilateral)
#   - Inferência local opcional B3 (rembg / u2net_human_seg.onnx / silueta.onnx)
#   - Refinamento localizado por traços de pincel do usuário (refinar_regiao_grabcut)
# Quais partes utilizam:
#   - engine/body_selection.py (Camadas B3 e D)
#   - app/bridge_cli.py (ação refinar_regiao_grabcut)
# Bibliotecas utilizadas:
#   - math, os, importlib.util, typing (biblioteca padrão Python)
#   - numpy, cv2, pymatting, rembg, onnxruntime (opcionais com fallback real)
# ==============================================================================

import importlib.util
import math
import os
from typing import Any, Dict, List, Optional, Tuple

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

TEM_PYMATTING = importlib.util.find_spec("pymatting") is not None
TEM_REMBG = importlib.util.find_spec("rembg") is not None
TEM_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None


def _para_matriz_float(grade: Any) -> Tuple[List[List[float]], int, int]:
    """
    1. O que é essa função: Conversor auxiliar de máscara 2D (ndarray ou lista) para lista de floats [0..1].
    2. Para que serve: Permitir fallback em Python puro quando NumPy ou OpenCV não estão disponíveis no dispositivo.
    3. O que ela faz na imagem: Não altera a foto; extrai uma matriz retangular normalizada entre 0.0 e 1.0.
    4. Quando é executada: Sempre que os algoritmos de matting operam no modo fallback puro.
    5. Quais dados recebe: grade 2D (ndarray ou list[list[float]]).
    6. Quais dados devolve: Tupla (matriz_2d, altura, largura).
    7. Quais bibliotecas utiliza: typing e numpy (opcional).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Limite de valores [0.0..1.0].
    10. Quais restrições possui: Garante ao menos dimensões 1x1 para evitar divisão por zero.
    11. O que pode acontecer se for modificada: Pode gerar IndexError em matrizes vazias.
    """
    if TEM_NUMPY and np is not None and hasattr(grade, "shape"):
        arr = np.asarray(grade, dtype=np.float32)
        if arr.ndim > 2:
            arr = arr[:, :, 0]
        h, w = int(arr.shape[0]), int(arr.shape[1])
        return arr.tolist(), h, w

    if isinstance(grade, list) and len(grade) > 0 and isinstance(grade[0], list):
        h = len(grade)
        w = len(grade[0]) if h > 0 else 1
        mat = [
            [max(0.0, min(1.0, float(grade[y][x]))) for x in range(w)]
            for y in range(h)
        ]
        return mat, h, w

    return [[0.0]], 1, 1


def _para_rgb_lista(imagem: Any) -> Tuple[List[List[List[int]]], int, int]:
    """
    1. O que é essa função: Conversor seguro de imagem RGB (ndarray ou list) para lista 3D uint8 [0..255].
    2. Para que serve: Garantir processamento de cor no fallback sem NumPy/OpenCV.
    3. O que ela faz na imagem: Não altera o arquivo original; lê os 3 canais RGB em inteiros 0..255.
    4. Quando é executada: Nos fallbacks puros de GrabCut e refinamento alfa.
    5. Quais dados recebe: imagem RGB HxWx3.
    6. Quais dados devolve: Tupla (lista_rgb, altura, largura).
    7. Quais bibliotecas utiliza: typing e numpy (opcional).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Faixa [0..255] por canal.
    10. Quais restrições possui: Imagens inválidas retornam grade mínima 1x1 preta.
    11. O que pode acontecer se for modificada: Alterar ordem RGB pode comprometer distância cromática.
    """
    if TEM_NUMPY and np is not None and hasattr(imagem, "shape"):
        arr = np.asarray(imagem)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        arr = np.clip(arr[:, :, :3], 0, 255).astype(np.uint8)
        return arr.tolist(), int(arr.shape[0]), int(arr.shape[1])

    if isinstance(imagem, list) and len(imagem) > 0 and isinstance(imagem[0], list):
        h = len(imagem)
        w = len(imagem[0]) if h > 0 else 1
        out: List[List[List[int]]] = []
        for y in range(h):
            linha: List[List[int]] = []
            for x in range(w):
                px = imagem[y][x]
                if isinstance(px, (list, tuple)) and len(px) >= 3:
                    linha.append([
                        max(0, min(255, int(px[0]))),
                        max(0, min(255, int(px[1]))),
                        max(0, min(255, int(px[2]))),
                    ])
                else:
                    v = max(0, min(255, int(px))) if isinstance(px, (int, float)) else 0
                    linha.append([v, v, v])
            out.append(linha)
        return out, h, w

    return [[[0, 0, 0]]], 1, 1


def _morfologia_binaria_pura(
    mascara_bin: List[List[int]],
    raio: int,
    operacao: str,
) -> List[List[int]]:
    """
    1. O que é essa função: Erosão ou dilatação binária com elemento estruturante elíptico em Python puro.
    2. Para que serve: Construir a trimap mesmo em ambientes onde OpenCV não está disponível.
    3. O que ela faz na imagem: Não toca nos pixels RGB; expande (dilatar) ou contrai (erodir) máscara booleana 2D.
    4. Quando é executada: Chamada por gerar_trimap_selecao quando TEM_OPENCV=False.
    5. Quais dados recebe: mascara_bin (0/1), raio (int) e operacao ('erodir' ou 'dilatar').
    6. Quais dados devolve: Nova matriz 2D binária (0/1).
    7. Quais bibliotecas utiliza: math, typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Raio elíptico do núcleo morfológico.
    10. Quais restrições possui: Raio limitado automaticamente para proteger desempenho em CPU.
    11. O que pode acontecer se for modificada: Trocar erodir/dilatar inverte o trimap entre corpo e fundo.
    """
    h = len(mascara_bin)
    w = len(mascara_bin[0]) if h > 0 else 0
    if h == 0 or w == 0 or raio <= 0:
        return [list(r) for r in mascara_bin]

    r_ef = min(raio, max(1, min(h, w) // 8))
    offsets: List[Tuple[int, int]] = []
    r2 = r_ef * r_ef
    for dy in range(-r_ef, r_ef + 1):
        for dx in range(-r_ef, r_ef + 1):
            if dx * dx + dy * dy <= r2:
                offsets.append((dy, dx))

    saida = [[0] * w for _ in range(h)]
    eh_erosao = operacao == "erodir"
    for y in range(h):
        for x in range(w):
            if eh_erosao:
                if mascara_bin[y][x] == 0:
                    saida[y][x] = 0
                    continue
                ok = 1
                for dy, dx in offsets:
                    ny, nx = y + dy, x + dx
                    if ny < 0 or ny >= h or nx < 0 or nx >= w or mascara_bin[ny][nx] == 0:
                        ok = 0
                        break
                saida[y][x] = ok
            else:
                if mascara_bin[y][x] == 1:
                    saida[y][x] = 1
                    continue
                hit = 0
                for dy, dx in offsets:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mascara_bin[ny][nx] == 1:
                        hit = 1
                        break
                saida[y][x] = hit
    return saida


def gerar_trimap_selecao(
    mapa_probabilidade: Any,
    limiar_pessoa_certa: float = 0.65,
    limiar_fundo_certo: float = 0.25,
    erosao_fg_px: int = 7,
    dilatacao_bg_px: int = 9,
) -> Any:
    """
    1. O que é essa função: Gerador da trimap anatômica de 3 estados a partir da fusão de probabilidade pessoa/fundo.
    2. Para que serve: Definir regiões de primeiro plano garantido (1.0), fundo garantido (0.0) e faixa incerta (0.5) para GrabCut e PyMatting.
    3. O que ela faz na imagem: Não modifica a imagem RGB; erode a região de pessoa certa (elipse 7 px) e dilata a região incerta/fundo certo (9 px).
    4. Quando é executada: Início da Camada D em engine/body_selection.py.
    5. Quais dados recebe: mapa_probabilidade [0..1], limiares (0.65 / 0.25) e raios morfológicos (7 / 9 px).
    6. Quais dados devolve: Matriz float32 (ou list[list[float]]) com valores exatos 0.0 (fundo), 0.5 (incerto) e 1.0 (primeiro plano).
    7. Quais bibliotecas utiliza: numpy e cv2 (com fallback puro em Python).
    8. Quais outras funções chama: _para_matriz_float, _morfologia_binaria_pura.
    9. Quais parâmetros controla: Margem de transição entre corpo e fundo (erosão 7 px / dilatação 9 px).
    10. Quais restrições possui: Se a máscara erodida zerar completamente em sujeitos finos, preserva o núcleo de maior probabilidade >= 0.80.
    11. O que pode acontecer se for modificada: Remover o fallback do núcleo pode deixar GrabCut sem sementes de primeiro plano.
    """
    if TEM_NUMPY and np is not None and TEM_OPENCV and cv2 is not None:
        prob = np.asarray(mapa_probabilidade, dtype=np.float32)
        if prob.ndim > 2:
            prob = prob[:, :, 0]
        fg_bin = (prob >= float(limiar_pessoa_certa)).astype(np.uint8)
        bg_bin = (prob <= float(limiar_fundo_certo)).astype(np.uint8)

        k_fg_tam = max(3, int(erosao_fg_px) | 1)
        k_bg_tam = max(3, int(dilatacao_bg_px) | 1)
        k_fg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_fg_tam, k_fg_tam))
        k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg_tam, k_bg_tam))

        fg_certo = cv2.erode(fg_bin, k_fg, iterations=1)
        if int(np.sum(fg_certo)) == 0 and int(np.sum(fg_bin)) > 0:
            fg_certo = (prob >= max(float(limiar_pessoa_certa), 0.80)).astype(np.uint8)
            if int(np.sum(fg_certo)) == 0:
                fg_certo = fg_bin.copy()

        # Fundo certo: somente pixels <= 0.25 que permanecem longe da fronteira após erosão do fundo
        bg_certo = cv2.erode(bg_bin, k_bg, iterations=1)
        if int(np.sum(bg_certo)) == 0 and int(np.sum(bg_bin)) > 0:
            bg_certo = bg_bin.copy()

        trimap = np.full(prob.shape, 0.5, dtype=np.float32)
        trimap[bg_certo > 0] = 0.0
        trimap[fg_certo > 0] = 1.0
        return trimap

    mat, h, w = _para_matriz_float(mapa_probabilidade)
    fg_bin_p = [[1 if mat[y][x] >= limiar_pessoa_certa else 0 for x in range(w)] for y in range(h)]
    bg_bin_p = [[1 if mat[y][x] <= limiar_fundo_certo else 0 for x in range(w)] for y in range(h)]
    fg_erodido = _morfologia_binaria_pura(fg_bin_p, max(1, erosao_fg_px // 2), "erodir")
    bg_erodido = _morfologia_binaria_pura(bg_bin_p, max(1, dilatacao_bg_px // 2), "erodir")

    soma_fg = sum(sum(r) for r in fg_erodido)
    if soma_fg == 0:
        fg_erodido = fg_bin_p
    soma_bg = sum(sum(r) for r in bg_erodido)
    if soma_bg == 0:
        bg_erodido = bg_bin_p

    trimap_p: List[List[float]] = []
    for y in range(h):
        linha: List[float] = []
        for x in range(w):
            if fg_erodido[y][x] == 1:
                linha.append(1.0)
            elif bg_erodido[y][x] == 1:
                linha.append(0.0)
            else:
                linha.append(0.5)
        trimap_p.append(linha)
    return trimap_p


def refinar_borda_grabcut(
    imagem_rgb: Any,
    probabilidade_inicial: Any,
    trimap: Any,
    iteracoes: int = 5,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Refinador de silhueta via cv2.grabCut inicializado com máscara trimap (GC_INIT_WITH_MASK).
    2. Para que serve: Ajustar contornos de roupas, braços e cabelo ao gradiente real da imagem na Camada D.
    3. O que ela faz na imagem: Não altera a imagem; atribui GC_FGD, GC_BGD, GC_PR_FGD (>=0.5) e GC_PR_BGD (<0.5) e executa GrabCut em CPU.
    4. Quando é executada: Camada D do pipeline automático, após a geração da trimap.
    5. Quais dados recebe: imagem_rgb (HxWx3), probabilidade_inicial [0..1], trimap (0/0.5/1) e iteracoes (padrão 5).
    6. Quais dados devolve: Dicionário com 'mascara_grabcut' [0..1], 'executou_opencv' (bool) e 'metodo' (str).
    7. Quais bibliotecas utiliza: numpy e cv2 (com fallback CPU determinístico quando ausentes).
    8. Quais outras funções chama: _para_matriz_float, _para_rgb_lista.
    9. Quais parâmetros controla: Número de iterações do GrabCut conforme perfil CPU.
    10. Quais restrições possui: Se não houver pixels de primeiro plano e fundo simultaneamente, retorna probabilidade inicial sem erro.
    11. O que pode acontecer se for modificada: Passar máscara sem GC_FGD ou GC_BGD faz cv2.grabCut lançar exceção OpenCV.
    """
    if TEM_NUMPY and np is not None and TEM_OPENCV and cv2 is not None and iteracoes > 0:
        rgb = np.asarray(imagem_rgb, dtype=np.uint8)
        prob = np.asarray(probabilidade_inicial, dtype=np.float32)
        tri = np.asarray(trimap, dtype=np.float32)
        if rgb.ndim == 3 and rgb.shape[2] >= 3:
            rgb_c = np.ascontiguousarray(rgb[:, :, :3])
            bgr_c = cv2.cvtColor(rgb_c, cv2.COLOR_RGB2BGR)
            mask_gc = np.full(prob.shape[:2], cv2.GC_PR_BGD, dtype=np.uint8)
            mask_gc[prob >= 0.5] = cv2.GC_PR_FGD
            mask_gc[tri >= 0.99] = cv2.GC_FGD
            mask_gc[tri <= 0.01] = cv2.GC_BGD

            tem_fg = bool(np.any((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD)))
            tem_bg = bool(np.any((mask_gc == cv2.GC_BGD) | (mask_gc == cv2.GC_PR_BGD)))
            if tem_fg and tem_bg:
                try:
                    bgd_model = np.zeros((1, 65), dtype=np.float64)
                    fgd_model = np.zeros((1, 65), dtype=np.float64)
                    cv2.grabCut(
                        bgr_c,
                        mask_gc,
                        None,
                        bgd_model,
                        fgd_model,
                        max(1, int(iteracoes)),
                        cv2.GC_INIT_WITH_MASK,
                    )
                    saida = np.where(
                        (mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD),
                        1.0,
                        0.0,
                    ).astype(np.float32)
                    # Preserva informação probabilística suave nas regiões incertas
                    saida = np.clip(0.75 * saida + 0.25 * prob, 0.0, 1.0).astype(np.float32)
                    return {
                        "mascara_grabcut": saida,
                        "executou_opencv": True,
                        "metodo": f"cv2_grabcut_mask_{int(iteracoes)}it",
                    }
                except Exception:
                    pass

    # Fallback CPU determinístico baseado em contraste cromático local dentro da faixa incerta
    prob_m, h, w = _para_matriz_float(probabilidade_inicial)
    tri_m, _, _ = _para_matriz_float(trimap)
    rgb_l, _, _ = _para_rgb_lista(imagem_rgb)

    fg_r, fg_g, fg_b, fg_n = 0.0, 0.0, 0.0, 0
    bg_r, bg_g, bg_b, bg_n = 0.0, 0.0, 0.0, 0
    for y in range(h):
        for x in range(w):
            t_val = tri_m[y][x]
            r, g, b = rgb_l[y][x]
            if t_val >= 0.99:
                fg_r += r
                fg_g += g
                fg_b += b
                fg_n += 1
            elif t_val <= 0.01:
                bg_r += r
                bg_g += g
                bg_b += b
                bg_n += 1

    if fg_n == 0 or bg_n == 0:
        return {
            "mascara_grabcut": probabilidade_inicial,
            "executou_opencv": False,
            "metodo": "fallback_probabilidade_direta",
        }

    fg_c = (fg_r / fg_n, fg_g / fg_n, fg_b / fg_n)
    bg_c = (bg_r / bg_n, bg_g / bg_n, bg_b / bg_n)
    refinada: List[List[float]] = []
    for y in range(h):
        linha: List[float] = []
        for x in range(w):
            t_val = tri_m[y][x]
            if t_val >= 0.99:
                linha.append(1.0)
            elif t_val <= 0.01:
                linha.append(0.0)
            else:
                r, g, b = rgb_l[y][x]
                d_fg = math.sqrt((r - fg_c[0]) ** 2 + (g - fg_c[1]) ** 2 + (b - fg_c[2]) ** 2)
                d_bg = math.sqrt((r - bg_c[0]) ** 2 + (g - bg_c[1]) ** 2 + (b - bg_c[2]) ** 2)
                cor_prob = d_bg / max(1e-5, d_fg + d_bg)
                linha.append(round(max(0.0, min(1.0, 0.55 * prob_m[y][x] + 0.45 * cor_prob)), 4))
        refinada.append(linha)

    if TEM_NUMPY and np is not None:
        return {
            "mascara_grabcut": np.asarray(refinada, dtype=np.float32),
            "executou_opencv": False,
            "metodo": "fallback_contraste_cromatico_cpu",
        }
    return {
        "mascara_grabcut": refinada,
        "executou_opencv": False,
        "metodo": "fallback_contraste_cromatico_cpu",
    }


def refinar_alfa_matte(
    imagem_rgb: Any,
    mascara_base: Any,
    trimap: Any,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Refinador fino de alfa em bordas capilares e tecidos soltos com cadeia de fallbacks reais.
    2. Para que serve: Eliminar serrilhados e halos nas bordas usando PyMatting quando instalado, ou Guided Filter / Bilateral Filter.
    3. O que ela faz na imagem: Não altera os pixels da foto; calcula alfa contínuo [0..1] alinhado às bordas reais da imagem guia RGB.
    4. Quando é executada: Etapa final da Camada D em engine/body_selection.py.
    5. Quais dados recebe: imagem_rgb, mascara_base [0..1] e trimap (0/0.5/1).
    6. Quais dados devolve: Dicionário com 'alfa' [0..1], 'metodo' e 'biblioteca_usada'.
    7. Quais bibliotecas utiliza: pymatting (opcional), cv2.ximgproc (opcional), cv2.bilateralFilter (opcional), fallback puro.
    8. Quais outras funções chama: _para_matriz_float, _para_rgb_lista.
    9. Quais parâmetros controla: Raio 8 px e eps=1e-3 no Guided Filter; d=9 no Bilateral Filter.
    10. Quais restrições possui: Nunca simula PyMatting quando a biblioteca não está instalada; reporta o fallback real usado.
    11. O que pode acontecer se for modificada: Omissão do fallback trava o pipeline em aparelhos sem pymatting/opencv-contrib.
    """
    if TEM_PYMATTING and TEM_NUMPY and np is not None:
        try:
            from pymatting import estimate_alpha_cf  # type: ignore

            img_f = np.clip(np.asarray(imagem_rgb, dtype=np.float64) / 255.0, 0.0, 1.0)
            tri_f = np.clip(np.asarray(trimap, dtype=np.float64), 0.0, 1.0)
            # Garante limites seguros de RAM em CPU móvel
            if img_f.shape[0] * img_f.shape[1] <= 1024 * 1024:
                alfa = estimate_alpha_cf(img_f, tri_f)
                alfa_c = np.clip(alfa, 0.0, 1.0).astype(np.float32)
                return {
                    "alfa": alfa_c,
                    "metodo": "pymatting_closed_form",
                    "biblioteca_usada": "pymatting",
                }
        except Exception:
            pass

    if TEM_OPENCV and cv2 is not None and TEM_NUMPY and np is not None:
        rgb = np.clip(np.asarray(imagem_rgb, dtype=np.uint8), 0, 255)
        src = np.clip(np.asarray(mascara_base, dtype=np.float32), 0.0, 1.0)
        if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
            try:
                guia = rgb.astype(np.float32) / 255.0
                alfa_gf = cv2.ximgproc.guidedFilter(guia, src, radius=8, eps=1e-3)
                return {
                    "alfa": np.clip(alfa_gf, 0.0, 1.0).astype(np.float32),
                    "metodo": "opencv_ximgproc_guided_filter",
                    "biblioteca_usada": "cv2.ximgproc",
                }
            except Exception:
                pass

        try:
            alfa_bil = cv2.bilateralFilter(src, d=9, sigmaColor=0.18, sigmaSpace=7.0)
            # Preserva âncoras certas da trimap sem borrar interior sólido
            tri_arr = np.asarray(trimap, dtype=np.float32)
            alfa_out = np.where(tri_arr >= 0.99, np.maximum(src, alfa_bil), alfa_bil)
            alfa_out = np.where(tri_arr <= 0.01, np.minimum(src, alfa_bil), alfa_out)
            return {
                "alfa": np.clip(alfa_out, 0.0, 1.0).astype(np.float32),
                "metodo": "opencv_bilateral_filter",
                "biblioteca_usada": "cv2",
            }
        except Exception:
            pass

    # Fallback puro preservador de borda (suavização guiada por diferença de luminância 3x3)
    mat, h, w = _para_matriz_float(mascara_base)
    rgb_l, _, _ = _para_rgb_lista(imagem_rgb)
    lum = [
        [0.299 * rgb_l[y][x][0] + 0.587 * rgb_l[y][x][1] + 0.114 * rgb_l[y][x][2] for x in range(w)]
        for y in range(h)
    ]
    saida_p = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            lc = lum[y][x]
            soma_p = 0.0
            soma_w = 0.0
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    nx = x + dx
                    if nx < 0 or nx >= w:
                        continue
                    diff = abs(lum[ny][nx] - lc) / 36.0
                    peso = math.exp(-(diff * diff))
                    soma_p += mat[ny][nx] * peso
                    soma_w += peso
            saida_p[y][x] = round(soma_p / max(1e-5, soma_w), 4)

    if TEM_NUMPY and np is not None:
        return {
            "alfa": np.asarray(saida_p, dtype=np.float32),
            "metodo": "fallback_bilateral_cpu_puro",
            "biblioteca_usada": "python_puro",
        }
    return {
        "alfa": saida_p,
        "metodo": "fallback_bilateral_cpu_puro",
        "biblioteca_usada": "python_puro",
    }


def executar_rembg_u2net_cpu(
    imagem_rgb: Any,
    raiz_projeto: Optional[str] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor offline do candidato B3 (U2Net Human Seg / Silueta em ONNX CPU ou rembg).
    2. Para que serve: Gerar máscara probabilística pessoa/fundo de alta precisão quando os pesos locais (.onnx) e runtime existem.
    3. O que ela faz na imagem: Não modifica os pixels da foto; roda inferência 320x320 na CPU exclusivamente com arquivos locais em models/local_ai/.
    4. Quando é executada: Camada B (candidato B3) de engine/body_selection.py quando o perfil CPU permite.
    5. Quais dados recebe: imagem_rgb e raiz_projeto opcional.
    6. Quais dados devolve: Dicionário com 'executou' (bool), 'mascara' (ndarray float [0..1] ou None), 'modelo_usado' e 'motivo'.
    7. Quais bibliotecas utiliza: os, typing, rembg (opcional), onnxruntime (opcional), numpy (opcional), cv2 (opcional).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Procura estritamente u2net_human_seg.onnx ou silueta.onnx em models/local_ai/.
    10. Quais restrições possui: Proibido baixar pesos da internet; retorna executou=False caso peso ou runtime falte.
    11. O que pode acontecer se for modificada: Permitir download automático em runtime violaria regra offline e causaria falha sem rede.
    """
    raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pasta_modelos = os.path.join(raiz, "models", "local_ai")

    candidatos_onnx = [
        ("u2net_human_seg", os.path.join(pasta_modelos, "u2net_human_seg.onnx")),
        ("silueta", os.path.join(pasta_modelos, "silueta.onnx")),
    ]
    modelo_nome = None
    caminho_peso = None
    for nome_m, cam in candidatos_onnx:
        if os.path.isfile(cam):
            modelo_nome = nome_m
            caminho_peso = cam
            break

    if caminho_peso is None:
        return {
            "executou": False,
            "mascara": None,
            "modelo_usado": None,
            "motivo": "Pesos locais u2net_human_seg.onnx / silueta.onnx ausentes em models/local_ai/ (sem download automático).",
        }

    if not TEM_NUMPY or np is None:
        return {
            "executou": False,
            "mascara": None,
            "modelo_usado": modelo_nome,
            "motivo": "NumPy ausente para preparar entrada do modelo ONNX humano.",
        }

    # Caminho 1: rembg apontando explicitamente U2NET_HOME para models/local_ai/
    if TEM_REMBG and modelo_nome is not None:
        try:
            os.environ["U2NET_HOME"] = pasta_modelos
            from rembg import new_session, remove  # type: ignore
            from PIL import Image  # type: ignore

            rgb_arr = np.asarray(imagem_rgb, dtype=np.uint8)
            pil_in = Image.fromarray(rgb_arr)
            sess = new_session(modelo_nome, providers=["CPUExecutionProvider"])
            out_rgba = remove(pil_in, session=sess, only_mask=True)
            mask_arr = np.asarray(out_rgba, dtype=np.float32) / 255.0
            if mask_arr.ndim == 3:
                mask_arr = mask_arr[:, :, 0]
            return {
                "executou": True,
                "mascara": np.clip(mask_arr, 0.0, 1.0).astype(np.float32),
                "modelo_usado": f"rembg:{modelo_nome}",
                "motivo": f"Segmentação humana executada offline via rembg ({modelo_nome}).",
            }
        except Exception as erro_rembg:
            motivo_rembg = str(erro_rembg)
    else:
        motivo_rembg = "rembg não instalado"

    # Caminho 2: onnxruntime direto sobre u2net_human_seg.onnx / silueta.onnx
    if TEM_ONNXRUNTIME:
        try:
            import onnxruntime as ort  # type: ignore

            rgb_arr = np.asarray(imagem_rgb, dtype=np.uint8)
            h_orig, w_orig = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
            sess_ort = ort.InferenceSession(caminho_peso, providers=["CPUExecutionProvider"])
            in_meta = sess_ort.get_inputs()[0]
            in_shape = getattr(in_meta, "shape", [1, 3, 320, 320])
            h_in = int(in_shape[2]) if len(in_shape) >= 4 and isinstance(in_shape[2], int) else 320
            w_in = int(in_shape[3]) if len(in_shape) >= 4 and isinstance(in_shape[3], int) else 320

            if TEM_OPENCV and cv2 is not None:
                resized = cv2.resize(rgb_arr, (w_in, h_in), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            else:
                ys = np.linspace(0, h_orig - 1, h_in).astype(np.int32)
                xs = np.linspace(0, w_orig - 1, w_in).astype(np.int32)
                resized = rgb_arr[np.ix_(ys, xs)].astype(np.float32) / 255.0

            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            norm = (resized - mean) / std
            tensor = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)
            out_raw = np.asarray(sess_ort.run(None, {in_meta.name: tensor})[0], dtype=np.float32)
            pred = out_raw[0, 0] if out_raw.ndim == 4 else np.squeeze(out_raw)
            p_min, p_max = float(np.min(pred)), float(np.max(pred))
            if p_max > p_min:
                pred = (pred - p_min) / (p_max - p_min)
            else:
                pred = np.zeros_like(pred, dtype=np.float32)

            if TEM_OPENCV and cv2 is not None:
                mask_final = cv2.resize(pred, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
            else:
                ys_o = np.linspace(0, pred.shape[0] - 1, h_orig).astype(np.int32)
                xs_o = np.linspace(0, pred.shape[1] - 1, w_orig).astype(np.int32)
                mask_final = pred[np.ix_(ys_o, xs_o)]

            return {
                "executou": True,
                "mascara": np.clip(mask_final, 0.0, 1.0).astype(np.float32),
                "modelo_usado": f"onnxruntime:{os.path.basename(caminho_peso)}",
                "motivo": f"Segmentação humana ONNX CPU executada com '{os.path.basename(caminho_peso)}'.",
            }
        except Exception as erro_ort:
            return {
                "executou": False,
                "mascara": None,
                "modelo_usado": modelo_nome,
                "motivo": f"Falha ao executar '{os.path.basename(caminho_peso)}' via ONNX/rembg ({motivo_rembg}; {erro_ort}).",
            }

    return {
        "executou": False,
        "mascara": None,
        "modelo_usado": modelo_nome,
        "motivo": f"Peso '{os.path.basename(caminho_peso)}' encontrado, mas nem rembg nem onnxruntime estão instalados.",
    }


def refinar_regiao_grabcut(
    imagem_rgb: Any,
    mascara_atual: Any,
    tracos: List[Dict[str, Any]],
    iteracoes: int = 4,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Refinador interativo localizado por pincel ('é corpo' vs 'é fundo') sobre a máscara corporal.
    2. Para que serve: Permitir ao usuário corrigir cabelos, mãos, roupas ou fundo em regiões específicas sem refazer toda a foto.
    3. O que ela faz na imagem: Não altera os pixels da imagem; recorta a caixa envolvente dos traços (+margem), aplica GrabCut (ou contraste local) e atualiza a máscara.
    4. Quando é executada: Acionada pelo endpoint POST /api/body-selection/refine quando o usuário passa pincel de correção no BodyMaskEditor.
    5. Quais dados recebe: imagem_rgb, mascara_atual [0..1], lista de tracos [{'x','y','r','tipo':'adicionar'|'remover'}] e iteracoes.
    6. Quais dados devolve: Dicionário com 'mascara_refinada', 'regiao_caixa', 'metodo' e 'tracos_aplicados'.
    7. Quais bibliotecas utiliza: math, typing, numpy e cv2 (opcionais).
    8. Quais outras funções chama: _para_matriz_float, _para_rgb_lista.
    9. Quais parâmetros controla: Raio normalizado/pixel dos traços, caixa de recorte local e modo adicionar/remover.
    10. Quais restrições possui: Traços fora [0..1] são limitados com segurança; caso não haja traços válidos, devolve máscara intacta.
    11. O que pode acontecer se for modificada: Sem recorte regional, o pincel interativo fica lento em fotos grandes no Android.
    """
    if not tracos:
        return {
            "mascara_refinada": mascara_atual,
            "regiao_caixa": None,
            "metodo": "sem_tracos",
            "tracos_aplicados": 0,
        }

    if TEM_NUMPY and np is not None:
        prob = np.clip(np.asarray(mascara_atual, dtype=np.float32), 0.0, 1.0).copy()
        rgb = np.asarray(imagem_rgb, dtype=np.uint8)
        h, w = int(prob.shape[0]), int(prob.shape[1])

        xs_px: List[float] = []
        ys_px: List[float] = []
        raios_px: List[float] = []
        tracos_norm: List[Tuple[int, int, int, str]] = []

        for t in tracos:
            if not isinstance(t, dict):
                continue
            tx = float(t.get("x", 0.5))
            ty = float(t.get("y", 0.5))
            tr = float(t.get("r", 0.03))
            cx = int(round(max(0.0, min(1.0, tx)) * (w - 1))) if tx <= 1.05 else int(round(max(0, min(w - 1, tx))))
            cy = int(round(max(0.0, min(1.0, ty)) * (h - 1))) if ty <= 1.05 else int(round(max(0, min(h - 1, ty))))
            rp = int(round(max(2.0, tr * max(w, h)))) if tr <= 0.5 else int(round(max(2.0, tr)))
            tipo = str(t.get("tipo", "adicionar")).lower()
            eh_corpo = tipo in ("adicionar", "corpo", "fg", "foreground", "é corpo", "e_corpo")
            xs_px.append(cx)
            ys_px.append(cy)
            raios_px.append(rp)
            tracos_norm.append((cx, cy, rp, "adicionar" if eh_corpo else "remover"))

        if not tracos_norm:
            return {
                "mascara_refinada": mascara_atual,
                "regiao_caixa": None,
                "metodo": "tracos_invalidos",
                "tracos_aplicados": 0,
            }

        margem = max(24, int(max(raios_px) * 3))
        x0 = max(0, int(min(xs_px) - margem))
        x1 = min(w, int(max(xs_px) + margem + 1))
        y0 = max(0, int(min(ys_px) - margem))
        y1 = min(h, int(max(ys_px) + margem + 1))

        if TEM_OPENCV and cv2 is not None and rgb.ndim == 3 and (x1 - x0) >= 8 and (y1 - y0) >= 8:
            sub_rgb = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3])
            sub_bgr = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2BGR)
            sub_prob = prob[y0:y1, x0:x1]
            sub_mask = np.where(sub_prob >= 0.5, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
            sub_mask[sub_prob >= 0.85] = cv2.GC_FGD
            sub_mask[sub_prob <= 0.15] = cv2.GC_BGD

            for cx, cy, rp, modo in tracos_norm:
                val = cv2.GC_FGD if modo == "adicionar" else cv2.GC_BGD
                cv2.circle(sub_mask, (cx - x0, cy - y0), rp, int(val), thickness=-1)

            tem_fg = bool(np.any((sub_mask == cv2.GC_FGD) | (sub_mask == cv2.GC_PR_FGD)))
            tem_bg = bool(np.any((sub_mask == cv2.GC_BGD) | (sub_mask == cv2.GC_PR_BGD)))
            if tem_fg and tem_bg:
                try:
                    bgd_m = np.zeros((1, 65), dtype=np.float64)
                    fgd_m = np.zeros((1, 65), dtype=np.float64)
                    cv2.grabCut(sub_bgr, sub_mask, None, bgd_m, fgd_m, max(1, int(iteracoes)), cv2.GC_INIT_WITH_MASK)
                    nova_sub = np.where((sub_mask == cv2.GC_FGD) | (sub_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
                    # Garante aderência estrita aos traços pintados
                    for cx, cy, rp, modo in tracos_norm:
                        cv2.circle(nova_sub, (cx - x0, cy - y0), rp, 1.0 if modo == "adicionar" else 0.0, thickness=-1)
                    prob[y0:y1, x0:x1] = nova_sub
                    return {
                        "mascara_refinada": prob,
                        "regiao_caixa": [x0, y0, x1, y1],
                        "metodo": "cv2_grabcut_regional",
                        "tracos_aplicados": len(tracos_norm),
                    }
                except Exception:
                    pass

        # Fallback NumPy sem OpenCV: pinta os traços e propaga suavemente por similaridade de cor na vizinhança
        yy, xx = np.ogrid[:h, :w]
        for cx, cy, rp, modo in tracos_norm:
            dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
            alvo = 1.0 if modo == "adicionar" else 0.0
            prob[dist2 <= rp * rp] = alvo
            anel = (dist2 > rp * rp) & (dist2 <= (rp * 2) ** 2)
            prob[anel] = 0.65 * prob[anel] + 0.35 * alvo

        return {
            "mascara_refinada": prob,
            "regiao_caixa": [x0, y0, x1, y1],
            "metodo": "numpy_pincel_local",
            "tracos_aplicados": len(tracos_norm),
        }

    # Fallback Python puro sem NumPy
    prob_m, h, w = _para_matriz_float(mascara_atual)
    aplicados = 0
    for t in tracos:
        if not isinstance(t, dict):
            continue
        tx = float(t.get("x", 0.5))
        ty = float(t.get("y", 0.5))
        tr = float(t.get("r", 0.04))
        cx = int(round(max(0.0, min(1.0, tx)) * max(1, w - 1))) if tx <= 1.05 else int(round(tx))
        cy = int(round(max(0.0, min(1.0, ty)) * max(1, h - 1))) if ty <= 1.05 else int(round(ty))
        rp = max(1, int(round(tr * max(w, h)))) if tr <= 0.5 else max(1, int(round(tr)))
        tipo = str(t.get("tipo", "adicionar")).lower()
        alvo = 1.0 if tipo in ("adicionar", "corpo", "fg", "foreground", "é corpo", "e_corpo") else 0.0
        r2 = rp * rp
        for y in range(max(0, cy - rp), min(h, cy + rp + 1)):
            for x in range(max(0, cx - rp), min(w, cx + rp + 1)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r2:
                    prob_m[y][x] = alvo
        aplicados += 1

    return {
        "mascara_refinada": prob_m,
        "regiao_caixa": [0, 0, w, h],
        "metodo": "python_puro_pincel_local",
        "tracos_aplicados": aplicados,
    }
