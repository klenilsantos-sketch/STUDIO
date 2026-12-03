# ==============================================================================
# Nome do arquivo: segmentation.py
# Caminho: /engine/segmentation.py
# Finalidade: Motor de segmentação e análise regional em CPU local (offline).
#             Analisa pele (espaço YCbCr via OpenCV/NumPy), gradientes de
#             textura/rugas (OpenCV Sobel + scikit-image), fios/contornos
#             capilares, sub-regiões faciais (com apoio opcional de coordenadas
#             MediaPipe) e suficiência de informação visual antes da
#             reconstrução de detalhes.
# O que ele controla:
#   - Mapas de influência por máscara pintada e proteção de áreas bloqueadas
#   - Detecção probabilística de pele em YCbCr (sem simulação nem IA falsa)
#   - Mapa direcional de sulcos/rugas e variação de micro-textura
#   - Divisão de sub-regiões faciais (testa, olhos, bochechas, queixo/mandíbula)
#   - Mapa de fios/contorno capilar
#   - Auditoria de informação mínima para impedir invenção de detalhes inexistentes
# Quais partes utilizam: engine/age_engine.py, facial_rejuvenation.py,
#                        skin_reconstruction.py, hair_engine.py, detail_reconstruction.py.
# Bibliotecas utilizadas: math, typing, numpy, opencv (cv2), scikit-image, PIL.
# ==============================================================================

import math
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

try:
    from skimage import filters as sk_filters  # type: ignore
    TEM_SKIMAGE = True
except ImportError:
    sk_filters = None  # type: ignore
    TEM_SKIMAGE = False


def clamp_valor(valor: float, minimo: float, maximo: float) -> float:
    """
    1. O que é essa função: Limitador numérico simples entre mínimo e máximo.
    2. Para que serve: Evitar estouros de faixa em pesos (0..1) e canais RGB (0..255).
    3. O que ela faz na imagem: Não altera pixels diretamente; protege cálculos matemáticos.
    4. Quando é executada: Durante geração de mapas de máscara, YCbCr e blends.
    5. Quais dados recebe: valor (float), minimo (float), maximo (float).
    6. Quais dados devolve: float limitado ao intervalo [minimo, maximo].
    7. Quais bibliotecas utiliza: Python padrão.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Faixa numérica segura.
    10. Quais restrições possui: Exige minimo <= maximo.
    11. O que pode acontecer se for modificada: Pode causar valores RGB negativos ou acima de 255.
    """
    return max(minimo, min(maximo, float(valor)))


def converter_imagem_para_array_float(imagem: Any) -> Tuple[Any, int, int]:
    """
    1. O que é essa função: Conversor vetorizado de fotografia para matriz NumPy float32 (H, W, 3) RGB.
    2. Para que serve: Permitir processamento rápido em alta resolução com OpenCV, SciPy e scikit-image sem duplicar dados em listas Python.
    3. O que ela faz na imagem: Lê os canais R, G, B [0..255] como np.ndarray float32 contíguo.
    4. Quando é executada: No pipeline principal quando NumPy está instalado para evitar gargalo em fotos 1080p+.
    5. Quais dados recebe: objeto PIL.Image, numpy.ndarray (H, W, 3) ou grade lista 2D RGB.
    6. Quais dados devolve: Tupla (array_float32_rgb, largura, altura).
    7. Quais bibliotecas utiliza: numpy (e PIL quando a entrada é PIL.Image).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Tipo float32 RGB contíguo.
    10. Quais restrições possui: Exige NumPy instalado; caso contrário usar converter_imagem_para_grade_float.
    11. O que pode acontecer se for modificada: Pode trocar canais RGB/BGR ou causar erro de dimensões.
    """
    if not TEM_NUMPY or np is None:
        raise RuntimeError("NumPy não disponível para conversão matricial.")
    if imagem is None:
        raise ValueError("Imagem nula enviada para conversão matricial.")

    if hasattr(imagem, "mode") and hasattr(imagem, "size"):
        rgb = imagem.convert("RGB")
        largura, altura = rgb.size
        arr = np.asarray(rgb, dtype=np.float32).copy()
        return arr, int(largura), int(altura)

    if hasattr(imagem, "shape"):
        arr = np.asarray(imagem, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError("Matriz NumPy sem 3 canais RGB.")
        return np.ascontiguousarray(arr[:, :, :3], dtype=np.float32), int(arr.shape[1]), int(arr.shape[0])

    if isinstance(imagem, list) and len(imagem) > 0 and isinstance(imagem[0], list) and len(imagem[0]) > 0:
        arr = np.asarray(imagem, dtype=np.float32)
        return np.ascontiguousarray(arr[:, :, :3], dtype=np.float32), int(arr.shape[1]), int(arr.shape[0])

    raise ValueError("Formato de imagem não suportado pelo conversor matricial.")


def converter_imagem_para_grade_float(
    imagem: Any,
) -> Tuple[List[List[List[float]]], int, int]:
    """
    1. O que é essa função: Conversor universal de fotografia para grade 2D RGB em ponto flutuante.
    2. Para que serve: Permitir que todos os motores processem imagens em Python puro ou vindas de PIL/NumPy.
    3. O que ela faz na imagem: Lê os canais R, G, B [0..255] em matriz altura x largura x 3.
    4. Quando é executada: No início da etapa de análise e segmentação ou nos testes unitários com listas.
    5. Quais dados recebe: Grade 2D RGB, objeto PIL.Image ou numpy.ndarray (H, W, 3).
    6. Quais dados devolve: Tupla (grade_float, largura, altura).
    7. Quais bibliotecas utiliza: typing (e PIL/numpy apenas para leitura se fornecidos).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Representação interna uniforme dos pixels.
    10. Quais restrições possui: Levanta ValueError se a matriz estiver vazia ou sem 3 canais.
    11. O que pode acontecer se for modificada: Pode trocar ordem RGB ou quebrar compatibilidade com testes sem NumPy.
    """
    if imagem is None:
        raise ValueError("Imagem nula enviada para segmentação.")

    if hasattr(imagem, "mode") and hasattr(imagem, "size"):
        rgb = imagem.convert("RGB")
        largura, altura = rgb.size
        if TEM_NUMPY and np is not None:
            return np.asarray(rgb, dtype=np.float32).tolist(), largura, altura
        bruto = list(rgb.getdata())
        grade = [
            [[float(bruto[y * largura + x][0]), float(bruto[y * largura + x][1]), float(bruto[y * largura + x][2])]
             for x in range(largura)]
            for y in range(altura)
        ]
        return grade, largura, altura

    if hasattr(imagem, "shape"):
        altura = int(imagem.shape[0])
        largura = int(imagem.shape[1])
        if TEM_NUMPY and np is not None:
            return np.asarray(imagem[:, :, :3], dtype=np.float32).tolist(), largura, altura
        grade = [
            [[float(imagem[y][x][0]), float(imagem[y][x][1]), float(imagem[y][x][2])]
             for x in range(largura)]
            for y in range(altura)
        ]
        return grade, largura, altura

    if isinstance(imagem, list) and len(imagem) > 0 and isinstance(imagem[0], list) and len(imagem[0]) > 0:
        altura = len(imagem)
        largura = len(imagem[0])
        grade = [
            [[float(px[0]), float(px[1]), float(px[2])] for px in linha]
            for linha in imagem
        ]
        return grade, largura, altura

    raise ValueError("Formato de imagem não suportado pelo módulo de segmentação.")


def converter_grade_float_para_saida(
    grade: Any,
    referencia_original: Any,
) -> Any:
    """
    1. O que é essa função: Conversor de retorno da grade/matriz RGB flutuante para o formato original da foto.
    2. Para que serve: Entregar exatamente o tipo esperado pelo chamador (PIL.Image, NumPy uint8 ou lista de tuplas).
    3. O que ela faz na imagem: Arredonda e limita cada canal ao intervalo inteiro [0, 255].
    4. Quando é executada: Ao final das etapas avançadas do pipeline antes da entrega.
    5. Quais dados recebe: grade RGB float (lista ou ndarray) e objeto referencia_original para detectar tipo.
    6. Quais dados devolve: Imagem final no tipo compatível com a entrada.
    7. Quais bibliotecas utiliza: PIL/numpy se disponíveis.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Saturação RGB segura [0..255].
    10. Quais restrições possui: Nunca produz canais fora de 0..255.
    11. O que pode acontecer se for modificada: Pode devolver floats ou tipo incompatível com a UI/testes.
    """
    if TEM_NUMPY and np is not None and isinstance(grade, np.ndarray):
        arr_u8 = np.clip(np.rint(grade), 0, 255).astype(np.uint8)
        if hasattr(referencia_original, "mode") and hasattr(referencia_original, "size"):
            from PIL import Image  # type: ignore

            return Image.fromarray(arr_u8, mode="RGB")
        if hasattr(referencia_original, "shape"):
            return arr_u8
        return [[tuple(int(c) for c in px) for px in linha] for linha in arr_u8.tolist()]

    altura = len(grade)
    largura = len(grade[0]) if altura > 0 else 0
    if TEM_NUMPY and np is not None:
        arr_u8 = np.clip(np.rint(np.asarray(grade, dtype=np.float32)), 0, 255).astype(np.uint8)
        if hasattr(referencia_original, "mode") and hasattr(referencia_original, "size"):
            from PIL import Image  # type: ignore

            return Image.fromarray(arr_u8, mode="RGB")
        if hasattr(referencia_original, "shape"):
            return arr_u8
        return [[tuple(int(c) for c in px) for px in linha] for linha in arr_u8.tolist()]

    grade_int = [
        [
            (
                max(0, min(255, int(round(px[0])))),
                max(0, min(255, int(round(px[1])))),
                max(0, min(255, int(round(px[2])))),
            )
            for px in linha
        ]
        for linha in grade
    ]

    if hasattr(referencia_original, "mode") and hasattr(referencia_original, "size"):
        from PIL import Image  # type: ignore

        saida = Image.new("RGB", (largura, altura))
        achatada = [px for linha in grade_int for px in linha]
        saida.putdata(achatada)
        return saida

    return grade_int


def construir_mapa_peso_mascaras(
    mascaras: List[Dict[str, Any]],
    largura: int,
    altura: int,
    retornar_numpy: bool = False,
) -> Tuple[Any, Any]:
    """
    1. O que é essa função: Construtor unificado de mapas 2D de influência de máscaras e bloqueios.
    2. Para que serve: Traduzir a lista de máscaras (elipses + traços + margens) para matrizes 0..1 por pixel.
    3. O que ela faz na imagem: Não modifica pixels; gera a matriz de pesos editáveis e a matriz de proteção.
    4. Quando é executada: Na etapa 4 do pipeline antes de qualquer filtro avançado.
    5. Quais dados recebe: Lista de dicionários de máscara, largura, altura e retornar_numpy opcional.
    6. Quais dados devolve: Tupla (mapa_editavel_por_camada_geral, mapa_protecao_bloqueio).
    7. Quais bibliotecas utiliza: math, typing e numpy quando disponível.
    8. Quais outras funções chama: construir_mapa_mascara_unica.
    9. Quais parâmetros controla: centro_x, centro_y, raio_x, raio_y, margem_px, bloqueada, suavizacao_borda.
    10. Quais restrições possui: Áreas bloqueadas atingem proteção até 1.0 e zeram edições.
    11. O que pode acontecer se for modificada: Erros aqui permitem vazar filtros para fora das máscaras.
    """
    if TEM_NUMPY and np is not None:
        mapa_protecao = np.zeros((altura, largura), dtype=np.float32)
        mapa_editavel = np.zeros((altura, largura), dtype=np.float32)
        for masc in mascaras:
            if not isinstance(masc, dict):
                continue
            eh_bloq = bool(masc.get("bloqueada", False))
            eh_ativa = bool(masc.get("ativa", True))
            if not eh_bloq and not eh_ativa:
                continue
            peso_m = construir_mapa_mascara_unica(masc, largura, altura, retornar_numpy=True)
            if eh_bloq:
                np.maximum(mapa_protecao, peso_m, out=mapa_protecao)
            else:
                np.maximum(mapa_editavel, peso_m, out=mapa_editavel)
        if retornar_numpy:
            return mapa_editavel, mapa_protecao
        return mapa_editavel.tolist(), mapa_protecao.tolist()

    mapa_protecao_py = [[0.0 for _ in range(largura)] for _ in range(altura)]
    mapa_editavel_py = [[0.0 for _ in range(largura)] for _ in range(altura)]

    for masc in mascaras:
        if not isinstance(masc, dict):
            continue
        eh_bloq = bool(masc.get("bloqueada", False))
        eh_ativa = bool(masc.get("ativa", True))
        if not eh_bloq and not eh_ativa:
            continue
        peso_m = construir_mapa_mascara_unica(masc, largura, altura)
        alvo = mapa_protecao_py if eh_bloq else mapa_editavel_py
        for y in range(altura):
            linha_m = peso_m[y]
            linha_alvo = alvo[y]
            for x in range(largura):
                if linha_m[x] > linha_alvo[x]:
                    linha_alvo[x] = linha_m[x]

    return mapa_editavel_py, mapa_protecao_py


def construir_mapa_mascara_unica(
    masc: Dict[str, Any],
    largura: int,
    altura: int,
    retornar_numpy: bool = False,
) -> Any:
    """
    1. O que é essa função: Gerador da matriz 2D (0.0 a 1.0) de uma única máscara anatômica.
    2. Para que serve: Avaliar exatamente onde o usuário pintou (traços ou elipse da região) com borda suave Hermite.
    3. O que ela faz na imagem: Apenas calcula pesos espaciais 0..1 respeitando tolerância e margem.
    4. Quando é executada: Ao isolar máscaras faciais, de pele, cabelo ou bloqueio.
    5. Quais dados recebe: Dicionário de uma máscara, largura, altura e retornar_numpy opcional.
    6. Quais dados devolve: Matriz altura x largura (lista ou ndarray) com valores float [0.0, 1.0].
    7. Quais bibliotecas utiliza: math, typing e numpy quando disponível.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: tracos, centro_x/y, raio_x/y, margem_px, tolerancia, suavizacao_borda.
    10. Quais restrições possui: Se a máscara tiver lista 'tracos' preenchida, respeita os traços pintados; senão usa centro/raios.
    11. O que pode acontecer se for modificada: Bordas duras podem gerar degrau visível ao misturar efeitos.
    """
    margem = max(2.0, float(masc.get("margem_px", 8.0)))
    tol = clamp_valor(float(masc.get("tolerancia", 0.05)), 0.0, 0.8)
    suav = clamp_valor(float(masc.get("suavizacao_borda", 0.6)), 0.0, 1.0)
    tracos = masc.get("tracos") or []

    if TEM_NUMPY and np is not None:
        mapa_np = np.zeros((altura, largura), dtype=np.float32)
        if isinstance(tracos, list) and len(tracos) > 0:
            escala_canvas = max(0.05, largura / 540.0)
            for traco in tracos:
                cx = float(traco.get("x", 0.5)) * largura
                cy = float(traco.get("y", 0.5)) * altura
                r_base = max(2.0, float(traco.get("r", 24.0)) * escala_canvas)
                r_total = r_base + margem
                min_x = max(0, int(math.floor(cx - r_total)))
                max_x = min(largura - 1, int(math.ceil(cx + r_total)))
                min_y = max(0, int(math.floor(cy - r_total)))
                max_y = min(altura - 1, int(math.ceil(cy + r_total)))
                if max_x < min_x or max_y < min_y:
                    continue
                ys = np.arange(min_y, max_y + 1, dtype=np.float32)[:, None] - cy
                xs = np.arange(min_x, max_x + 1, dtype=np.float32)[None, :] - cx
                dist = np.hypot(xs, ys)
                bruto = np.where(
                    dist <= r_base,
                    1.0,
                    np.where(dist < r_total, np.maximum(0.0, 1.0 - (dist - r_base) / max(1e-5, margem)), 0.0),
                ).astype(np.float32)
                sub = mapa_np[min_y : max_y + 1, min_x : max_x + 1]
                np.maximum(sub, bruto, out=sub)
        else:
            cx = float(masc.get("centro_x", 0.5)) * largura
            cy = float(masc.get("centro_y", 0.5)) * altura
            rx = max(3.0, float(masc.get("raio_x", 0.14)) * largura + margem)
            ry = max(3.0, float(masc.get("raio_y", 0.14)) * altura + margem)
            min_x = max(0, int(math.floor(cx - rx)))
            max_x = min(largura - 1, int(math.ceil(cx + rx)))
            min_y = max(0, int(math.floor(cy - ry)))
            max_y = min(altura - 1, int(math.ceil(cy + ry)))
            if max_x >= min_x and max_y >= min_y:
                dy_n = (np.arange(min_y, max_y + 1, dtype=np.float32)[:, None] - cy) / max(1.0, ry)
                dx_n = (np.arange(min_x, max_x + 1, dtype=np.float32)[None, :] - cx) / max(1.0, rx)
                d2 = dx_n * dx_n + dy_n * dy_n
                bruto = np.where(d2 < 1.0, 1.0 - d2, 0.0).astype(np.float32)
                sub = mapa_np[min_y : max_y + 1, min_x : max_x + 1]
                np.maximum(sub, bruto, out=sub)

        if tol > 0.0 or suav > 0.0:
            norm = np.clip((mapa_np - tol) / max(1e-5, 1.0 - tol), 0.0, 1.0)
            hermite = norm * norm * (3.0 - 2.0 * norm)
            suavizada = (1.0 - suav) * norm + suav * hermite
            mapa_np = np.where(mapa_np <= tol, 0.0, suavizada).astype(np.float32)

        return mapa_np if retornar_numpy else mapa_np.tolist()

    mapa = [[0.0 for _ in range(largura)] for _ in range(altura)]
    if isinstance(tracos, list) and len(tracos) > 0:
        escala_canvas = max(0.05, largura / 540.0)
        for traco in tracos:
            cx = float(traco.get("x", 0.5)) * largura
            cy = float(traco.get("y", 0.5)) * altura
            r_base = max(2.0, float(traco.get("r", 24.0)) * escala_canvas)
            r_total = r_base + margem
            min_x = max(0, int(math.floor(cx - r_total)))
            max_x = min(largura - 1, int(math.ceil(cx + r_total)))
            min_y = max(0, int(math.floor(cy - r_total)))
            max_y = min(altura - 1, int(math.ceil(cy + r_total)))
            for y in range(min_y, max_y + 1):
                dy = y - cy
                for x in range(min_x, max_x + 1):
                    dist = math.hypot(x - cx, dy)
                    if dist < r_total:
                        bruto = 1.0 if dist <= r_base else max(0.0, 1.0 - (dist - r_base) / max(1e-5, margem))
                        if bruto > mapa[y][x]:
                            mapa[y][x] = bruto
    else:
        cx = float(masc.get("centro_x", 0.5)) * largura
        cy = float(masc.get("centro_y", 0.5)) * altura
        rx = max(3.0, float(masc.get("raio_x", 0.14)) * largura + margem)
        ry = max(3.0, float(masc.get("raio_y", 0.14)) * altura + margem)
        min_x = max(0, int(math.floor(cx - rx)))
        max_x = min(largura - 1, int(math.ceil(cx + rx)))
        min_y = max(0, int(math.floor(cy - ry)))
        max_y = min(altura - 1, int(math.ceil(cy + ry)))
        for y in range(min_y, max_y + 1):
            dy_n = (y - cy) / max(1.0, ry)
            for x in range(min_x, max_x + 1):
                dx_n = (x - cx) / max(1.0, rx)
                d2 = dx_n * dx_n + dy_n * dy_n
                if d2 < 1.0:
                    bruto = 1.0 - d2
                    if bruto > mapa[y][x]:
                        mapa[y][x] = bruto

    if tol > 0.0 or suav > 0.0:
        for y in range(altura):
            linha = mapa[y]
            for x in range(largura):
                v = linha[x]
                if v <= tol:
                    linha[x] = 0.0
                else:
                    norm = clamp_valor((v - tol) / max(1e-5, 1.0 - tol), 0.0, 1.0)
                    hermite = norm * norm * (3.0 - 2.0 * norm)
                    linha[x] = (1.0 - suav) * norm + suav * hermite

    return mapa


def gerar_mapa_pele_ycbcr(
    grade: Any,
    largura: int,
    altura: int,
    mascara_influencia: Optional[Any] = None,
    retornar_numpy: bool = False,
) -> Any:
    """
    1. O que é essa função: Detector matemático de probabilidade de pele humana no espaço de cores YCbCr.
    2. Para que serve: Diferenciar pixels de pele dos pixels de roupa, olhos ou fundo dentro de uma máscara.
    3. O que ela faz na imagem: Converte RGB -> YCbCr (via OpenCV/NumPy quando disponíveis) e calcula pertinência suave às faixas cromáticas de pele.
    4. Quando é executada: Antes dos motores de tratamento de pele e rejuvenescimento facial.
    5. Quais dados recebe: grade RGB float, largura, altura, mascara_influencia opcional e retornar_numpy opcional.
    6. Quais dados devolve: Matriz 2D [0.0..1.0] indicando probabilidade cromática de pele em cada pixel.
    7. Quais bibliotecas utiliza: math, typing, numpy e opencv (cv2) quando disponíveis.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: Limites cromáticos padrão Cb (77..130) e Cr (132..176) com transição suave.
    10. Quais restrições possui: Iluminação colorida extrema pode reduzir a pontuação cromática; por isso combina-se sempre com a máscara do usuário.
    11. O que pode acontecer se for modificada: Faixas muito amplas afetam roupas bege/marrom; faixas muito estreitas excluem peles muito claras ou muito escuras.
    """
    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32)
        if TEM_OPENCV and cv2 is not None:
            arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
            ycrcb = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
            y_luma = ycrcb[:, :, 0]
            cr = ycrcb[:, :, 1]
            cb = ycrcb[:, :, 2]
        else:
            r = arr[:, :, 0]
            g = arr[:, :, 1]
            b = arr[:, :, 2]
            y_luma = 0.299 * r + 0.587 * g + 0.114 * b
            cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b

        dist_cb = np.where((cb >= 77.0) & (cb <= 130.0), 0.0, np.minimum(np.abs(cb - 77.0), np.abs(cb - 130.0)))
        dist_cr = np.where((cr >= 132.0) & (cr <= 176.0), 0.0, np.minimum(np.abs(cr - 132.0), np.abs(cr - 176.0)))
        luma_ok = np.where(y_luma >= 28.0, 1.0, np.clip(y_luma / 28.0, 0.0, 1.0))
        score_croma = np.exp(-(dist_cb * dist_cb) / 140.0 - (dist_cr * dist_cr) / 140.0)
        mapa_np = np.clip(score_croma * luma_ok, 0.0, 1.0).astype(np.float32)

        if mascara_influencia is not None:
            masc_np = np.asarray(mascara_influencia, dtype=np.float32)
            mapa_np = np.where(masc_np > 0.01, np.clip(mapa_np * masc_np, 0.0, 1.0), 0.0).astype(np.float32)

        return mapa_np if (retornar_numpy or isinstance(grade, np.ndarray)) else mapa_np.tolist()

    mapa_pele = [[0.0 for _ in range(largura)] for _ in range(altura)]
    for y in range(altura):
        linha_rgb = grade[y]
        linha_masc = mascara_influencia[y] if mascara_influencia is not None else None
        for x in range(largura):
            if linha_masc is not None and linha_masc[x] <= 0.01:
                continue
            r, g, b = linha_rgb[x]
            y_luma = 0.299 * r + 0.587 * g + 0.114 * b
            cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b

            dist_cb = 0.0 if 77.0 <= cb <= 130.0 else min(abs(cb - 77.0), abs(cb - 130.0))
            dist_cr = 0.0 if 132.0 <= cr <= 176.0 else min(abs(cr - 132.0), abs(cr - 176.0))
            luma_ok = 1.0 if y_luma >= 28.0 else clamp_valor(y_luma / 28.0, 0.0, 1.0)

            score_croma = math.exp(-(dist_cb * dist_cb) / 140.0 - (dist_cr * dist_cr) / 140.0)
            peso_masc = linha_masc[x] if linha_masc is not None else 1.0
            mapa_pele[y][x] = clamp_valor(score_croma * luma_ok * peso_masc, 0.0, 1.0)

    return mapa_pele


def calcular_mapa_rugas_e_sulcos(
    grade: Any,
    largura: int,
    altura: int,
    mascara_influencia: Optional[Any] = None,
    retornar_numpy: bool = False,
) -> Any:
    """
    1. O que é essa função: Detector direcional em CPU de rugas, vincos e linhas de expressão.
    2. Para que serve: Localizar sulcos escuros lineares (testa, olheiras, sulco nasolabial) sem apagar poros finos.
    3. O que ela faz na imagem: Analisa luminância com resposta direcional de vale e borda (NumPy + OpenCV/scikit-image Sobel).
    4. Quando é executada: Pelo módulo facial_rejuvenation.py dentro das áreas de pele/rosto ativas.
    5. Quais dados recebe: grade RGB float, largura, altura, mascara_influencia opcional e retornar_numpy opcional.
    6. Quais dados devolve: Matriz 2D [0.0..1.0] de intensidade estimada de ruga/sulco por pixel.
    7. Quais bibliotecas utiliza: math, typing, numpy, opencv (cv2) e scikit-image (skimage.filters) quando disponíveis.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: Limiar de depressão de luminância e resposta direcional horizontal/diagonal.
    10. Quais restrições possui: Não distingue semanticamente uma ruga de uma sobrancelha ou cílio; depende do mapa de pele e proteção dos olhos.
    11. O que pode acontecer se for modificada: Pode atenuar demais traços expressivos ou perder eficácia em rugas profundas.
    """
    if TEM_NUMPY and np is not None and altura >= 3 and largura >= 3:
        arr = np.asarray(grade, dtype=np.float32)
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        pad = np.pad(luma, 2, mode="edge")
        c = pad[2 : 2 + altura, 2 : 2 + largura]
        vale_h = 0.5 * (pad[0:altura, 2 : 2 + largura] + pad[4 : 4 + altura, 2 : 2 + largura]) - c
        vale_v = 0.5 * (pad[2 : 2 + altura, 0:largura] + pad[2 : 2 + altura, 4 : 4 + largura]) - c
        vale_d1 = 0.5 * (pad[0:altura, 0:largura] + pad[4 : 4 + altura, 4 : 4 + largura]) - c
        vale_d2 = 0.5 * (pad[0:altura, 4 : 4 + largura] + pad[4 : 4 + altura, 0:largura]) - c
        depressao = np.maximum(np.maximum(vale_h, vale_v), np.maximum(vale_d1, vale_d2))

        if TEM_SKIMAGE and sk_filters is not None:
            grad_sk = sk_filters.sobel(np.clip(luma / 255.0, 0.0, 1.0)).astype(np.float32) * 45.0
            depressao = np.where(depressao > 1.5, 0.85 * depressao + 0.15 * grad_sk, depressao)
        elif TEM_OPENCV and cv2 is not None:
            gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
            grad_cv = np.hypot(gx, gy) * 0.08
            depressao = np.where(depressao > 1.5, 0.85 * depressao + 0.15 * grad_cv, depressao)

        intensidade = np.where(depressao > 2.5, np.clip((depressao - 2.5) / 24.0, 0.0, 1.0), 0.0).astype(np.float32)
        # Mantém borda externa zerada como na implementação original
        intensidade[0, :] = 0.0
        intensidade[-1, :] = 0.0
        intensidade[:, 0] = 0.0
        intensidade[:, -1] = 0.0

        if mascara_influencia is not None:
            masc_np = np.asarray(mascara_influencia, dtype=np.float32)
            intensidade = np.where(masc_np > 0.02, intensidade * masc_np, 0.0).astype(np.float32)

        return intensidade if (retornar_numpy or isinstance(grade, np.ndarray)) else intensidade.tolist()

    luma = [
        [0.299 * grade[y][x][0] + 0.587 * grade[y][x][1] + 0.114 * grade[y][x][2] for x in range(largura)]
        for y in range(altura)
    ]
    mapa_rugas = [[0.0 for _ in range(largura)] for _ in range(altura)]

    for y in range(1, altura - 1):
        for x in range(1, largura - 1):
            if mascara_influencia is not None and mascara_influencia[y][x] <= 0.02:
                continue
            c = luma[y][x]
            ym2 = max(0, y - 2)
            yp2 = min(altura - 1, y + 2)
            xm2 = max(0, x - 2)
            xp2 = min(largura - 1, x + 2)

            vale_h = 0.5 * (luma[ym2][x] + luma[yp2][x]) - c
            vale_v = 0.5 * (luma[y][xm2] + luma[y][xp2]) - c
            vale_d1 = 0.5 * (luma[ym2][xm2] + luma[yp2][xp2]) - c
            vale_d2 = 0.5 * (luma[ym2][xp2] + luma[yp2][xm2]) - c

            depressao = max(vale_h, vale_v, vale_d1, vale_d2)
            if depressao > 2.5:
                intensidade = clamp_valor((depressao - 2.5) / 24.0, 0.0, 1.0)
                fator_m = mascara_influencia[y][x] if mascara_influencia is not None else 1.0
                mapa_rugas[y][x] = intensidade * fator_m

    return mapa_rugas


def segmentar_subregioes_faciais(
    mascaras: List[Dict[str, Any]],
    articulacoes: List[Dict[str, Any]],
    largura: int,
    altura: int,
    retornar_numpy: bool = False,
    pontos_mediapipe: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Identificador geométrico das sub-regiões do rosto a partir das máscaras, articulações e coordenadas opcionais MediaPipe.
    2. Para que serve: Mapear testa, região dos olhos, bochechas, nariz, lábios, queixo/mandíbula e contorno facial com proteção ocular/labial.
    3. O que ela faz na imagem: Calcula caixas proporcionais e pesos sem alterar nenhum pixel.
    4. Quando é executada: Na etapa 3 e etapa 10 antes do rejuvenescimento facial.
    5. Quais dados recebe: Lista de máscaras, articulações, dimensões, flag retornar_numpy e pontos_mediapipe opcional.
    6. Quais dados devolve: Dicionário com áreas localizadas, pesos combinados de máscara facial e zonas de proteção ocular.
    7. Quais bibliotecas utiliza: typing e numpy quando disponível.
    8. Quais outras funções chama: construir_mapa_mascara_unica, clamp_valor.
    9. Quais parâmetros controla: Sub-regiões faciais explícitas (testa, olhos, sobrancelhas, bochechas, queixo_mandibula).
    10. Quais restrições possui: Só ativa processamento nas áreas cobertas por máscaras ativas não bloqueadas.
    11. O que pode acontecer se for modificada: Pode deslocar a zona de proteção ocular e borrar olhos ou sobrancelhas.
    """
    ids_faciais = {
        "rosto",
        "cabeca",
        "testa",
        "regiao_olhos",
        "sobrancelhas",
        "nariz",
        "bochechas",
        "labios",
        "queixo_mandibula",
        "orelhas",
        "contorno_facial",
        "pele_rosto",
    }

    mascaras_encontradas: Dict[str, Dict[str, Any]] = {}

    if TEM_NUMPY and np is not None:
        mapa_facial_np = np.zeros((altura, largura), dtype=np.float32)
        mapa_prot_np = np.zeros((altura, largura), dtype=np.float32)
        for masc in mascaras:
            rid = str(masc.get("id_regiao", ""))
            if not masc.get("ativa", False) or masc.get("bloqueada", False):
                continue
            if rid in ids_faciais or masc.get("camada") == "facial":
                mascaras_encontradas[rid] = masc
                m_2d = construir_mapa_mascara_unica(masc, largura, altura, retornar_numpy=True)
                np.maximum(mapa_facial_np, m_2d, out=mapa_facial_np)
                if rid in ("regiao_olhos", "sobrancelhas", "labios"):
                    np.maximum(mapa_prot_np, m_2d, out=mapa_prot_np)
        # Se MediaPipe detectou sub-regiões oculares/labiais reais, reforça proteção de expressão
        if pontos_mediapipe and pontos_mediapipe.get("face_landmarks_count", 0) > 0:
            sug_mp = pontos_mediapipe.get("mascaras_sugeridas") or {}
            if isinstance(sug_mp, dict):
                for chave_expr in ("regiao_olhos", "sobrancelhas", "labios"):
                    caixa_expr = sug_mp.get(chave_expr)
                    if isinstance(caixa_expr, dict):
                        m_prot = construir_mapa_mascara_unica(caixa_expr, largura, altura, retornar_numpy=True)
                        np.maximum(mapa_prot_np, m_prot * 0.85, out=mapa_prot_np)
        mapa_facial_geral: Any = mapa_facial_np if retornar_numpy else mapa_facial_np.tolist()
        mapa_protecao_olhos_boca: Any = mapa_prot_np if retornar_numpy else mapa_prot_np.tolist()
    else:
        mapa_facial_geral = [[0.0 for _ in range(largura)] for _ in range(altura)]
        mapa_protecao_olhos_boca = [[0.0 for _ in range(largura)] for _ in range(altura)]
        for masc in mascaras:
            rid = str(masc.get("id_regiao", ""))
            if not masc.get("ativa", False) or masc.get("bloqueada", False):
                continue
            if rid in ids_faciais or masc.get("camada") == "facial":
                mascaras_encontradas[rid] = masc
                m_2d = construir_mapa_mascara_unica(masc, largura, altura)
                eh_zona_expressao = rid in ("regiao_olhos", "sobrancelhas", "labios")
                for y in range(altura):
                    for x in range(largura):
                        if m_2d[y][x] > mapa_facial_geral[y][x]:
                            mapa_facial_geral[y][x] = m_2d[y][x]
                        if eh_zona_expressao and m_2d[y][x] > mapa_protecao_olhos_boca[y][x]:
                            mapa_protecao_olhos_boca[y][x] = m_2d[y][x]

    cx_rosto = 0.5
    cy_rosto = 0.25
    rx_rosto = 0.16
    ry_rosto = 0.18
    for chave in ("rosto", "pele_rosto", "contorno_facial", "cabeca"):
        if chave in mascaras_encontradas:
            m = mascaras_encontradas[chave]
            cx_rosto = float(m.get("centro_x", cx_rosto))
            cy_rosto = float(m.get("centro_y", cy_rosto))
            rx_rosto = max(0.06, float(m.get("raio_x", rx_rosto)))
            ry_rosto = max(0.06, float(m.get("raio_y", ry_rosto)))
            break
    else:
        if pontos_mediapipe and pontos_mediapipe.get("face_landmarks_count", 0) > 0:
            caixa_r = (pontos_mediapipe.get("mascaras_sugeridas") or {}).get("rosto")
            if isinstance(caixa_r, dict):
                cx_rosto = float(caixa_r.get("centro_x", cx_rosto))
                cy_rosto = float(caixa_r.get("centro_y", cy_rosto))
                rx_rosto = max(0.06, float(caixa_r.get("raio_x", rx_rosto)))
                ry_rosto = max(0.06, float(caixa_r.get("raio_y", ry_rosto)))
        else:
            for art in articulacoes:
                if not art.get("excluido", False) and art.get("id_ponto") in ("centro_cabeca", "base_cabeca"):
                    cx_rosto = float(art.get("x", cx_rosto))
                    cy_rosto = float(art.get("y", cy_rosto))
                    break

    subregioes = {
        "testa": (
            int(clamp_valor((cx_rosto - rx_rosto * 0.75) * largura, 0, largura - 1)),
            int(clamp_valor((cy_rosto - ry_rosto * 0.85) * altura, 0, altura - 1)),
            int(clamp_valor((cx_rosto + rx_rosto * 0.75) * largura, 0, largura - 1)),
            int(clamp_valor((cy_rosto - ry_rosto * 0.25) * altura, 0, altura - 1)),
        ),
        "regiao_olhos": (
            int(clamp_valor((cx_rosto - rx_rosto * 0.75) * largura, 0, largura - 1)),
            int(clamp_valor((cy_rosto - ry_rosto * 0.28) * altura, 0, altura - 1)),
            int(clamp_valor((cx_rosto + rx_rosto * 0.75) * largura, 0, largura - 1)),
            int(clamp_valor((cy_rosto + ry_rosto * 0.08) * altura, 0, altura - 1)),
        ),
        "bochechas": (
            int(clamp_valor((cx_rosto - rx_rosto * 0.85) * largura, 0, largura - 1)),
            int(clamp_valor((cy_rosto + ry_rosto * 0.05) * altura, 0, altura - 1)),
            int(clamp_valor((cx_rosto + rx_rosto * 0.85) * largura, 0, largura - 1)),
            int(clamp_valor((cy_rosto + ry_rosto * 0.55) * altura, 0, altura - 1)),
        ),
        "queixo_mandibula": (
            int(clamp_valor((cx_rosto - rx_rosto * 0.70) * largura, 0, largura - 1)),
            int(clamp_valor((cy_rosto + ry_rosto * 0.48) * altura, 0, altura - 1)),
            int(clamp_valor((cx_rosto + rx_rosto * 0.70) * largura, 0, largura - 1)),
            int(clamp_valor((cy_rosto + ry_rosto * 0.95) * altura, 0, altura - 1)),
        ),
    }

    return {
        "tem_regiao_facial": len(mascaras_encontradas) > 0,
        "regioes_faciais_ativas": sorted(mascaras_encontradas.keys()),
        "mapa_facial": mapa_facial_geral,
        "mapa_protecao_expressao": mapa_protecao_olhos_boca,
        "centro_rosto_px": (cx_rosto * largura, cy_rosto * altura),
        "raios_rosto_px": (rx_rosto * largura, ry_rosto * altura),
        "subregioes_px": subregioes,
        "refinado_por_mediapipe": bool(
            pontos_mediapipe and (pontos_mediapipe.get("face_landmarks_count", 0) > 0 or pontos_mediapipe.get("rosto_detectado"))
        ),
    }


def detectar_regioes_capilares(
    grade: Any,
    largura: int,
    altura: int,
    mascaras: List[Dict[str, Any]],
    retornar_numpy: bool = False,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Analisador de volume, contorno e brilho capilar dentro das máscaras de cabelo.
    2. Para que serve: Preparar o mapa de fios e identificar brilhos naturais que não devem ser pintados de forma artificial.
    3. O que ela faz na imagem: Calcula matrizes de peso capilar e mapa de energia de bordas dos fios (OpenCV Sobel / NumPy).
    4. Quando é executada: Na etapa de segmentação e antes do motor de cabelo (engine/hair_engine.py).
    5. Quais dados recebe: grade RGB float, largura, altura, lista de máscaras e retornar_numpy opcional.
    6. Quais dados devolve: Dicionário com mapa_cabelo, mapa_brilho_especular, mapa_energia_fios e metadados.
    7. Quais bibliotecas utiliza: math, typing, numpy e opencv (cv2) quando disponíveis.
    8. Quais outras funções chama: construir_mapa_mascara_unica, clamp_valor.
    9. Quais parâmetros controla: Camada 'cabelo' e IDs cabelo_contorno/cabelo_volume_topo/cabelo_fios_laterais.
    10. Quais restrições possui: Nunca tenta adivinhar cabelo fora da área pintada pelo usuário quando a foto está cortada ou sem máscara.
    11. O que pode acontecer se for modificada: Sem preservação de brilho especular, o tingimento capilar deixa o cabelo opaco.
    """
    mascaras_capilares: List[Dict[str, Any]] = []

    if TEM_NUMPY and np is not None:
        mapa_cabelo_np = np.zeros((altura, largura), dtype=np.float32)
        mapa_brilho_np = np.zeros((altura, largura), dtype=np.float32)
        mapa_energia_np = np.zeros((altura, largura), dtype=np.float32)

        for masc in mascaras:
            rid = str(masc.get("id_regiao", ""))
            if not masc.get("ativa", False) or masc.get("bloqueada", False):
                continue
            if masc.get("camada") == "cabelo" or rid.startswith("cabelo"):
                mascaras_capilares.append(masc)
                m_2d = construir_mapa_mascara_unica(masc, largura, altura, retornar_numpy=True)
                np.maximum(mapa_cabelo_np, m_2d, out=mapa_cabelo_np)

        usa_np = retornar_numpy or isinstance(grade, np.ndarray)
        if not mascaras_capilares:
            return {
                "tem_cabelo": False,
                "regioes_capilares_ativas": [],
                "mascaras_capilares": [],
                "mapa_cabelo": mapa_cabelo_np if usa_np else mapa_cabelo_np.tolist(),
                "mapa_brilho_especular": mapa_brilho_np if usa_np else mapa_brilho_np.tolist(),
                "mapa_energia_fios": mapa_energia_np if usa_np else mapa_energia_np.tolist(),
            }

        arr = np.asarray(grade, dtype=np.float32)
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        ativo = mapa_cabelo_np > 0.01
        brilho = np.clip((luma - 155.0) / 85.0, 0.0, 1.0)
        mapa_brilho_np = np.where(ativo, brilho, 0.0).astype(np.float32)
        mapa_brilho_np[0, :] = 0.0
        mapa_brilho_np[-1, :] = 0.0
        mapa_brilho_np[:, 0] = 0.0
        mapa_brilho_np[:, -1] = 0.0

        if altura >= 3 and largura >= 3:
            if TEM_OPENCV and cv2 is not None:
                gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3) * 0.25
                gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3) * 0.25
                grad = np.hypot(gx, gy)
            else:
                grad = np.zeros_like(luma)
                grad[1:-1, 1:-1] = np.hypot(
                    luma[1:-1, 2:] - luma[1:-1, :-2],
                    luma[2:, 1:-1] - luma[:-2, 1:-1],
                )
            energia = np.clip(grad / 64.0, 0.0, 1.0) * mapa_cabelo_np
            mapa_energia_np = np.where(ativo, energia, 0.0).astype(np.float32)
            mapa_energia_np[0, :] = 0.0
            mapa_energia_np[-1, :] = 0.0
            mapa_energia_np[:, 0] = 0.0
            mapa_energia_np[:, -1] = 0.0

        return {
            "tem_cabelo": True,
            "regioes_capilares_ativas": [str(m.get("id_regiao")) for m in mascaras_capilares],
            "mascaras_capilares": mascaras_capilares,
            "mapa_cabelo": mapa_cabelo_np if usa_np else mapa_cabelo_np.tolist(),
            "mapa_brilho_especular": mapa_brilho_np if usa_np else mapa_brilho_np.tolist(),
            "mapa_energia_fios": mapa_energia_np if usa_np else mapa_energia_np.tolist(),
        }

    mapa_cabelo = [[0.0 for _ in range(largura)] for _ in range(altura)]
    mapa_brilho = [[0.0 for _ in range(largura)] for _ in range(altura)]
    mapa_energia = [[0.0 for _ in range(largura)] for _ in range(altura)]

    for masc in mascaras:
        rid = str(masc.get("id_regiao", ""))
        if not masc.get("ativa", False) or masc.get("bloqueada", False):
            continue
        if masc.get("camada") == "cabelo" or rid.startswith("cabelo"):
            mascaras_capilares.append(masc)
            m_2d = construir_mapa_mascara_unica(masc, largura, altura)
            for y in range(altura):
                for x in range(largura):
                    if m_2d[y][x] > mapa_cabelo[y][x]:
                        mapa_cabelo[y][x] = m_2d[y][x]

    if not mascaras_capilares:
        return {
            "tem_cabelo": False,
            "regioes_capilares_ativas": [],
            "mascaras_capilares": [],
            "mapa_cabelo": mapa_cabelo,
            "mapa_brilho_especular": mapa_brilho,
            "mapa_energia_fios": mapa_energia,
        }

    for y in range(1, altura - 1):
        for x in range(1, largura - 1):
            w_c = mapa_cabelo[y][x]
            if w_c <= 0.01:
                continue
            r, g, b = grade[y][x]
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            mapa_brilho[y][x] = clamp_valor((luma - 155.0) / 85.0, 0.0, 1.0)
            l_esq = 0.299 * grade[y][x - 1][0] + 0.587 * grade[y][x - 1][1] + 0.114 * grade[y][x - 1][2]
            l_dir = 0.299 * grade[y][x + 1][0] + 0.587 * grade[y][x + 1][1] + 0.114 * grade[y][x + 1][2]
            l_cim = 0.299 * grade[y - 1][x][0] + 0.587 * grade[y - 1][x][1] + 0.114 * grade[y - 1][x][2]
            l_bai = 0.299 * grade[y + 1][x][0] + 0.587 * grade[y + 1][x][1] + 0.114 * grade[y + 1][x][2]
            grad = math.hypot(l_dir - l_esq, l_bai - l_cim)
            mapa_energia[y][x] = clamp_valor(grad / 64.0, 0.0, 1.0) * w_c

    return {
        "tem_cabelo": True,
        "regioes_capilares_ativas": [str(m.get("id_regiao")) for m in mascaras_capilares],
        "mascaras_capilares": mascaras_capilares,
        "mapa_cabelo": mapa_cabelo,
        "mapa_brilho_especular": mapa_brilho,
        "mapa_energia_fios": mapa_energia,
    }


def verificar_informacao_suficiente(
    grade: Any,
    largura: int,
    altura: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    lado_minimo_px: int = 6,
    contraste_minimo_std: float = 3.5,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Auditor rigoroso de suficiência de informação real de pixels antes de reconstruir detalhes.
    2. Para que serve: Garantir que o motor NUNCA invente ou alucine olhos, lábios, dedos ou textura onde a foto é muito pequena ou uniforme.
    3. O que ela faz na imagem: Mede dimensões em pixels e desvio padrão de luminância dentro da caixa analisada usando NumPy quando disponível.
    4. Quando é executada: Obrigatoriamente por engine/detail_reconstruction.py para cada região de detalhe.
    5. Quais dados recebe: grade RGB float, largura, altura, coordenadas da caixa (x0, y0, x1, y1), lado mínimo e contraste mínimo.
    6. Quais dados devolve: Dicionário {'suficiente': bool, 'motivo': str, 'largura_px': int, 'altura_px': int, 'contraste_std': float}.
    7. Quais bibliotecas utiliza: math, typing e numpy quando disponível.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: lado_minimo_px e contraste_minimo_std.
    10. Quais restrições possui: Se suficiente == False, o motor de detalhes deve pular a região e registrar a limitação no relatório.
    11. O que pode acontecer se for modificada: Desativar essa verificação pode forçar nitidez sobre ruído ou borrões sem detalhe real.
    """
    xa = max(0, min(largura - 1, int(x0)))
    xb = max(xa, min(largura - 1, int(x1)))
    ya = max(0, min(altura - 1, int(y0)))
    yb = max(ya, min(altura - 1, int(y1)))

    w_reg = xb - xa + 1
    h_reg = yb - ya + 1
    if w_reg < lado_minimo_px or h_reg < lado_minimo_px:
        return {
            "suficiente": False,
            "motivo": f"Região com resolução insuficiente ({w_reg}x{h_reg}px < mínimo {lado_minimo_px}px) para reconstrução fiel sem inventar detalhes.",
            "largura_px": w_reg,
            "altura_px": h_reg,
            "contraste_std": 0.0,
        }

    if TEM_NUMPY and np is not None:
        sub = np.asarray(grade[ya : yb + 1], dtype=np.float32)[:, xa : xb + 1, :3]
        luma = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
        std = float(np.std(luma))
    else:
        valores_luma: List[float] = []
        for y in range(ya, yb + 1):
            for x in range(xa, xb + 1):
                r, g, b = grade[y][x]
                valores_luma.append(0.299 * r + 0.587 * g + 0.114 * b)
        n = max(1, len(valores_luma))
        media = sum(valores_luma) / n
        variancia = sum((v - media) ** 2 for v in valores_luma) / n
        std = math.sqrt(variancia)

    if std < contraste_minimo_std:
        return {
            "suficiente": False,
            "motivo": f"Contraste local insuficiente (desvio {std:.2f} < {contraste_minimo_std:.2f}); área uniforme ou sem informação recuperável.",
            "largura_px": w_reg,
            "altura_px": h_reg,
            "contraste_std": round(std, 3),
        }

    return {
        "suficiente": True,
        "motivo": "Informação visual suficiente para realce conservador baseado nos pixels reais.",
        "largura_px": w_reg,
        "altura_px": h_reg,
        "contraste_std": round(std, 3),
    }
