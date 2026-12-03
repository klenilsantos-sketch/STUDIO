# ==============================================================================
# Nome do arquivo: facial_rejuvenation.py
# Caminho: /engine/facial_rejuvenation.py
# Finalidade: Motor completo de Rejuvenescimento e Envelhecimento Facial em CPU local (offline),
#             guiado pelos 478 marcos faciais do MediaPipe (Etapa 2).
#             Implementa decomposição fotométrica em 3 escalas (poros finos, sulcos/rugas
#             médios e tônus/sombreamento macro por zona anatômica) e campo contínuo de
#             deformação IDW/RBF ancorado nos marcos de mandíbula, queixo, zigomático e
#             pescoço com travamento estrito de olhos, nariz e lábios para preservar identidade.
# O que ele controla:
#   - Decomposição fotométrica facial em 3 escalas (baixa_fina, baixa_media, baixa_macro)
#   - Modelagem bidirecional (rejuvenescimento e envelhecimento) por zona anatômica:
#     testa/glabela, periorbital (olheiras/pés de galinha), bochechas zigomáticas,
#     sulco nasolabial, mandíbula/queixo e pescoço
#   - Deformação espacial contínua IDW ancorada nos marcos faciais e identidade fixa
#   - Preservação absoluta das áreas bloqueadas e núcleo ocular/nasal/labial
# Quais partes utilizam: engine/age_engine.py, Central de Personalização, Testes.
# Quais arquivos chama: engine/segmentation.py.
# Bibliotecas utilizadas: math, time, typing, numpy, opencv (cv2), scipy.
# ==============================================================================

import math
import time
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
    raio_max: int = 6,
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Any:
    """
    1. O que é essa função: Calculador de camada de baixa frequência facial (tom, sulcos médios ou macro-iluminação) em CPU.
    2. Para que serve: Isolar bandas espaciais distintas para preservar poros naturais e modelar vincos e tônus sem efeito plástico.
    3. O que ela faz na imagem: Não altera a foto original; devolve a matriz suavizada da banda solicitada (OpenCV/SciPy/NumPy ou separável em Python puro).
    4. Quando é executada: Chamada por calcular_decomposicao_fotometrica_3_escalas e diretamente em diagnósticos/testes.
    5. Quais dados recebe: grade RGB float, largura, altura, raio_base, raio_max (padrão 6) e bbox opcional (x0, y0, x1, y1).
    6. Quais dados devolve: Matriz altura x largura x 3 com a camada de baixa frequência.
    7. Quais bibliotecas utiliza: math, typing, numpy, opencv (cv2) e scipy quando disponíveis.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: raio_base espacial limitado ao teto raio_max e região envolvente opcional.
    10. Quais restrições possui: Raio limitado no máximo a 18 px para proteger desempenho e evitar halo em bordas.
    11. O que pode acontecer se for modificada: Raio muito pequeno perde controle sobre olheiras/manchas; raio enorme mistura fundo com rosto.
    """
    teto_r = max(1, min(18, int(raio_max)))
    r = max(1, min(teto_r, int(raio_base)))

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

    bx0, by0, bx1, by1 = (0, 0, largura - 1, altura - 1) if bbox is None else bbox
    bx0 = max(0, min(largura - 1, int(bx0)))
    bx1 = max(bx0, min(largura - 1, int(bx1)))
    by0 = max(0, min(altura - 1, int(by0)))
    by1 = max(by0, min(altura - 1, int(by1)))

    px_x0 = max(0, bx0 - r)
    px_x1 = min(largura - 1, bx1 + r)
    px_y0 = max(0, by0 - r)
    px_y1 = min(altura - 1, by1 + r)

    interm_py = [[[grade[y][x][0], grade[y][x][1], grade[y][x][2]] for x in range(largura)] for y in range(altura)]
    for y in range(px_y0, px_y1 + 1):
        linha = grade[y]
        for x in range(bx0, bx1 + 1):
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

    baixa_py = [[[grade[y][x][0], grade[y][x][1], grade[y][x][2]] for x in range(largura)] for y in range(altura)]
    for y in range(by0, by1 + 1):
        y_ini = max(0, y - r)
        y_fim = min(altura - 1, y + r)
        for x in range(bx0, bx1 + 1):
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


def calcular_decomposicao_fotometrica_3_escalas(
    grade: Any,
    largura: int,
    altura: int,
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Decompositor fotométrico facial em 3 escalas espaciais (alta/poros, média/sulcos e macro/tônus-olheiras).
    2. Para que serve: Permitir edição independente de microtextura de pele, vincos anatômicos (testa, pés de galinha, nasolabial) e sombreamento macro de olheiras, zigomático e mandíbula.
    3. O que ela faz na imagem: Somente leitura da grade; calcula três camadas filtradas proporcionais à resolução da imagem.
    4. Quando é executada: No início de executar_rejuvenescimento_facial dentro da região ativa do rosto.
    5. Quais dados recebe: grade RGB float/ndarray, largura, altura e bbox opcional da área facial.
    6. Quais dados devolve: Dicionário com 'baixa_fina', 'baixa_media', 'baixa_macro' e 'raios'.
    7. Quais bibliotecas utiliza: typing, numpy (quando disponível) e separar_frequencias_faciais.
    8. Quais outras funções chama: separar_frequencias_faciais.
    9. Quais parâmetros controla: Raios proporcionais fino (1..2 px), médio (2..6 px) e macro (4..14 px).
    10. Quais restrições possui: Em listas Python puras respeita bbox para evitar custo excessivo em imagens grandes na CPU móvel.
    11. O que pode acontecer se for modificada: Fundir escalas reduz naturalidade (efeito cera ou ausência de redução real de olheiras).
    """
    min_dim = max(16, min(largura, altura))
    raio_fino = max(1, min(2, int(round(min_dim * 0.004)) + 1))
    raio_medio = max(raio_fino + 1, min(6, int(round(min_dim * 0.014)) + 2))
    raio_macro = max(raio_medio + 2, min(14, int(round(min_dim * 0.032)) + 3))

    baixa_fina = separar_frequencias_faciais(grade, largura, altura, raio_base=raio_fino, raio_max=6, bbox=bbox)
    baixa_media = separar_frequencias_faciais(grade, largura, altura, raio_base=raio_medio, raio_max=8, bbox=bbox)
    baixa_macro = separar_frequencias_faciais(grade, largura, altura, raio_base=raio_macro, raio_max=16, bbox=bbox)

    return {
        "baixa_fina": baixa_fina,
        "baixa_media": baixa_media,
        "baixa_macro": baixa_macro,
        "raios": (raio_fino, raio_medio, raio_macro),
    }


def aplicar_deformacao_facial_por_marcos(
    grade: Any,
    largura: int,
    altura: int,
    segmentacao_facial: Dict[str, Any],
    mapa_protecao: Any,
    params_rejuv: Dict[str, Any],
    intensidade_global: float = 1.0,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Campo contínuo de deformação facial IDW/RBF guiado por âncoras anatômicas dos 478 marcos com travamento de identidade.
    2. Para que serve: Remodelar suavemente contorno de mandíbula/papada, volume zigomático e tensão de pescoço (rejuvenescimento ou envelhecimento) sem distorcer olhos, nariz nem lábios.
    3. O que ela faz na imagem: Calcula deslocamento inverso ponderado por kernel gaussiano de Shepard com âncoras fixas de identidade (delta=0 nos olhos, nariz e boca) e remapeamento bilinear contínuo.
    4. Quando é executada: Após a modelagem fotométrica em 3 escalas dentro de executar_rejuvenescimento_facial.
    5. Quais dados recebe: grade RGB float, largura, altura, segmentacao_facial (com ancoras_px e zonas_mapas), mapa_protecao, params_rejuv e intensidade_global.
    6. Quais dados devolve: Dicionário com 'grade_saida', 'executado', 'pixels_deformados', 'fonte_ancoras' e 'descricao'.
    7. Quais bibliotecas utiliza: math, typing, numpy, opencv (cv2) e scipy (opcional).
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: firmeza_mandibula, volume_zigomatico, firmeza_pescoco, ajuste_contorno e teto máximo seguro anti-dobra (Jacobiano positivo).
    10. Quais restrições possui: Zera deslocamento dentro do núcleo ocular/nasal/labial e preserva 100% intactos os pixels com mapa_protecao >= 0.99.
    11. O que pode acontecer se for modificada: Remover as âncoras fixas ou exceder o limite de deslocamento causa dobras de malha e perda de identidade.
    """
    direcao_etaria = str(params_rejuv.get("direcao_etaria", "rejuvenescimento"))
    if direcao_etaria == "neutra":
        return {
            "grade_saida": grade,
            "executado": False,
            "pixels_deformados": 0,
            "fonte_ancoras": str(segmentacao_facial.get("fonte_ancoras", "inativa")),
            "descricao": "Deformação facial por marcos em modo neutro.",
        }

    ajuste_contorno = clamp_valor(float(params_rejuv.get("ajuste_contorno", 0.25)) * intensidade_global, 0.0, 0.65)
    firmeza_mandibula = clamp_valor(float(params_rejuv.get("firmeza_mandibula", ajuste_contorno * 2.0)) * intensidade_global, 0.0, 1.0)
    volume_zig = clamp_valor(float(params_rejuv.get("volume_zigomatico", 0.16)) * intensidade_global, -0.5, 0.5)
    firmeza_pescoco = clamp_valor(float(params_rejuv.get("firmeza_pescoco", ajuste_contorno * 1.6)) * intensidade_global, 0.0, 1.0)
    preserv_expr = clamp_valor(float(params_rejuv.get("preservacao_expressao", 0.88)), 0.0, 1.0)

    forca_base = max(ajuste_contorno, 0.52 * firmeza_mandibula, abs(volume_zig) * 0.8)
    if forca_base <= 0.015:
        return {
            "grade_saida": grade,
            "executado": False,
            "pixels_deformados": 0,
            "fonte_ancoras": str(segmentacao_facial.get("fonte_ancoras", "inativa")),
            "descricao": "Deformação facial por marcos ignorada (intensidade abaixo do limiar).",
        }

    cx_rosto, cy_rosto = segmentacao_facial.get("centro_rosto_px", (largura * 0.5, altura * 0.3))
    rx_rosto, ry_rosto = segmentacao_facial.get("raios_rosto_px", (largura * 0.15, altura * 0.18))
    rx_s = max(6.0, float(rx_rosto))
    ry_s = max(6.0, float(ry_rosto))

    ancoras_px = segmentacao_facial.get("ancoras_px") or {}
    fixas = dict(ancoras_px.get("fixas_identidade") or {})
    zonas = dict(ancoras_px.get("zonas_faciais") or {})

    if not fixas:
        fixas = {
            "olho_direito": (cx_rosto - 0.32 * rx_s, cy_rosto - 0.14 * ry_s),
            "olho_esquerdo": (cx_rosto + 0.32 * rx_s, cy_rosto - 0.14 * ry_s),
            "nariz_ponte": (cx_rosto, cy_rosto - 0.12 * ry_s),
            "nariz_ponta": (cx_rosto, cy_rosto + 0.10 * ry_s),
            "boca_centro": (cx_rosto, cy_rosto + 0.40 * ry_s),
            "testa_topo": (cx_rosto, cy_rosto - 0.82 * ry_s),
        }
    if not zonas:
        zonas = {
            "zigomatico_direito": (cx_rosto - 0.50 * rx_s, cy_rosto + 0.14 * ry_s),
            "zigomatico_esquerdo": (cx_rosto + 0.50 * rx_s, cy_rosto + 0.14 * ry_s),
            "mandibula_direita": (cx_rosto - 0.52 * rx_s, cy_rosto + 0.58 * ry_s),
            "mandibula_esquerda": (cx_rosto + 0.52 * rx_s, cy_rosto + 0.58 * ry_s),
            "queixo": (cx_rosto, cy_rosto + 0.82 * ry_s),
            "pescoco": (cx_rosto, cy_rosto + 1.18 * ry_s),
        }

    # Monta pontos de controle RBF: (x, y, dx_forward, dy_forward, sigma)
    sinal_dir = 1.0 if direcao_etaria != "envelhecimento" else -0.68
    fator_mand = (firmeza_mandibula if direcao_etaria != "envelhecimento" else max(0.38, ajuste_contorno * 1.6)) * forca_base
    fator_pesc = (firmeza_pescoco if direcao_etaria != "envelhecimento" else max(0.32, ajuste_contorno * 1.4)) * forca_base
    if direcao_etaria == "envelhecimento":
        fator_zig = abs(volume_zig) if abs(volume_zig) > 0.04 else forca_base * 0.35
        sinal_zig = -0.65
    else:
        fator_zig = max(0.08, volume_zig) if volume_zig >= 0 else forca_base * 0.35
        sinal_zig = 1.0

    pontos_controle: List[Tuple[float, float, float, float, float]] = []
    raio_fixo = max(3.0, min(rx_s, ry_s) * 0.25)
    for k_fix, pt_f in fixas.items():
        if isinstance(pt_f, (list, tuple)) and len(pt_f) >= 2:
            pontos_controle.append((float(pt_f[0]), float(pt_f[1]), 0.0, 0.0, raio_fixo))

    raio_zona = max(4.0, min(rx_s, ry_s) * 0.40)

    def _add_movel(chave: str, dx_rel: float, dy_rel: float) -> None:
        pt_z = zonas.get(chave)
        if not isinstance(pt_z, (list, tuple)) or len(pt_z) < 2:
            return
        px, py = float(pt_z[0]), float(pt_z[1])
        lado_sig = 1.0 if px < cx_rosto else -1.0
        dx_f = dx_rel * rx_s * lado_sig
        dy_f = dy_rel * ry_s
        pontos_controle.append((px, py, dx_f, dy_f, raio_zona))

    # Mandíbula / Papada: rejuvenescimento eleva e define contorno; envelhecimento relaxa suavemente
    _add_movel("mandibula_direita", 0.055 * fator_mand * sinal_dir, -0.068 * fator_mand * sinal_dir)
    _add_movel("mandibula_esquerda", 0.055 * fator_mand * sinal_dir, -0.068 * fator_mand * sinal_dir)
    pt_qx = zonas.get("queixo")
    if isinstance(pt_qx, (list, tuple)) and len(pt_qx) >= 2:
        pontos_controle.append((float(pt_qx[0]), float(pt_qx[1]), 0.0, -0.048 * fator_mand * sinal_dir * ry_s, raio_zona))

    pt_ps = zonas.get("pescoco")
    if isinstance(pt_ps, (list, tuple)) and len(pt_ps) >= 2:
        pontos_controle.append((float(pt_ps[0]), float(pt_ps[1]), 0.0, -0.045 * fator_pesc * sinal_dir * ry_s, raio_zona * 1.15))

    # Bochechas zigomáticas: elevação malar sutil no rejuvenescimento; relaxamento sutil no envelhecimento
    _add_movel("zigomatico_direito", -0.030 * fator_zig * sinal_zig, -0.045 * fator_zig * sinal_zig)
    _add_movel("zigomatico_esquerdo", -0.030 * fator_zig * sinal_zig, -0.045 * fator_zig * sinal_zig)

    max_desloc_px = max(1.0, min(5.5, min(rx_s, ry_s) * 0.075))
    mapa_facial = segmentacao_facial["mapa_facial"]
    mapa_nucleo = segmentacao_facial.get("mapa_nucleo_identidade", segmentacao_facial["mapa_protecao_expressao"])
    zonas_mapas = segmentacao_facial.get("zonas_mapas") or {}
    z_pesc = zonas_mapas.get("pescoco")

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32)
        m_fac = np.asarray(mapa_facial, dtype=np.float32)
        m_nuc = np.asarray(mapa_nucleo, dtype=np.float32)
        m_prot = np.asarray(mapa_protecao, dtype=np.float32)
        if z_pesc is not None:
            m_area = np.maximum(m_fac, np.asarray(z_pesc, dtype=np.float32) * 0.85)
        else:
            m_area = m_fac

        trava_id = np.where((m_nuc >= 0.88) & (preserv_expr >= 0.40), 1.0, m_nuc * preserv_expr * 0.92).astype(np.float32)
        peso_livre = np.clip(m_area * (1.0 - m_prot) * (1.0 - trava_id), 0.0, 1.0).astype(np.float32)
        ativo = (m_area > 0.02) & (m_prot < 0.99) & (peso_livre > 0.01)
        if not np.any(ativo):
            return {
                "grade_saida": grade,
                "executado": False,
                "pixels_deformados": 0,
                "fonte_ancoras": str(segmentacao_facial.get("fonte_ancoras", "inativa")),
                "descricao": "Nenhum pixel facial elegível fora do núcleo de identidade.",
            }

        gy, gx = np.meshgrid(
            np.arange(altura, dtype=np.float32),
            np.arange(largura, dtype=np.float32),
            indexing="ij",
        )
        soma_w = np.full((altura, largura), 0.02, dtype=np.float32)
        soma_dx = np.zeros((altura, largura), dtype=np.float32)
        soma_dy = np.zeros((altura, largura), dtype=np.float32)

        for px, py, dx_f, dy_f, sig in pontos_controle:
            d2 = ((gx - px) ** 2 + (gy - py) ** 2) / max(1.0, 2.0 * sig * sig)
            w_k = np.exp(-d2).astype(np.float32)
            soma_w += w_k
            if abs(dx_f) > 1e-6 or abs(dy_f) > 1e-6:
                soma_dx += w_k * dx_f
                soma_dy += w_k * dy_f

        dx_campo = np.clip((soma_dx / soma_w) * peso_livre, -max_desloc_px, max_desloc_px)
        dy_campo = np.clip((soma_dy / soma_w) * peso_livre, -max_desloc_px, max_desloc_px)
        map_x = np.clip(gx - dx_campo, 0.0, float(largura - 1)).astype(np.float32)
        map_y = np.clip(gy - dy_campo, 0.0, float(altura - 1)).astype(np.float32)

        if TEM_OPENCV and cv2 is not None:
            remapeada = cv2.remap(arr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        elif TEM_SCIPY and sp_ndimage is not None:
            remapeada = np.stack(
                [sp_ndimage.map_coordinates(arr[:, :, c], [map_y, map_x], order=1, mode="nearest") for c in range(3)],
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
                (1.0 - fx) * (1.0 - fy) * arr[y0, x0]
                + fx * (1.0 - fy) * arr[y0, x1]
                + (1.0 - fx) * fy * arr[y1, x0]
                + fx * fy * arr[y1, x1]
            ).astype(np.float32)

        bloq = m_prot >= 0.99
        saida_np = np.where((ativo & (~bloq))[:, :, None], np.clip(remapeada, 0.0, 255.0), arr).astype(np.float32)
        px_def = int(np.sum(ativo & (~bloq) & ((np.abs(dx_campo) > 0.02) | (np.abs(dy_campo) > 0.02))))
        saida_final: Any = saida_np if isinstance(grade, np.ndarray) else saida_np.tolist()
        if isinstance(grade, list):
            for y in range(altura):
                for x in range(largura):
                    if float(m_prot[y, x]) >= 0.99:
                        saida_final[y][x] = grade[y][x]
        return {
            "grade_saida": saida_final,
            "executado": px_def > 0,
            "pixels_deformados": px_def,
            "fonte_ancoras": str(segmentacao_facial.get("fonte_ancoras", "estimativa_proporcional_rosto")),
            "descricao": f"Deformação IDW por marcos faciais ({direcao_etaria}, fonte={segmentacao_facial.get('fonte_ancoras')}, {px_def} px)",
        }

    # Caminho Python puro limitado ao retângulo envolvente facial
    bx0 = max(0, int(math.floor(cx_rosto - rx_s * 1.55)))
    bx1 = min(largura - 1, int(math.ceil(cx_rosto + rx_s * 1.55)))
    by0 = max(0, int(math.floor(cy_rosto - ry_s * 1.35)))
    by1 = min(altura - 1, int(math.ceil(cy_rosto + ry_s * 1.80)))

    saida_py = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    px_def = 0

    for y in range(by0, by1 + 1):
        for x in range(bx0, bx1 + 1):
            prot = mapa_protecao[y][x]
            if prot >= 0.99:
                continue
            m_area = mapa_facial[y][x]
            if z_pesc is not None:
                m_area = max(m_area, z_pesc[y][x] * 0.85)
            if m_area <= 0.02:
                continue
            nuc_val = mapa_nucleo[y][x]
            if nuc_val >= 0.88 and preserv_expr >= 0.40:
                continue
            nuc = nuc_val * preserv_expr * 0.92
            peso_livre = clamp_valor(m_area * (1.0 - prot) * (1.0 - nuc), 0.0, 1.0)
            if peso_livre <= 0.01:
                continue

            soma_w = 0.02
            soma_dx = 0.0
            soma_dy = 0.0
            for px_c, py_c, dx_f, dy_f, sig in pontos_controle:
                d2 = ((x - px_c) ** 2 + (y - py_c) ** 2) / max(1.0, 2.0 * sig * sig)
                if d2 < 9.0:
                    w_k = math.exp(-d2)
                    soma_w += w_k
                    if abs(dx_f) > 1e-6 or abs(dy_f) > 1e-6:
                        soma_dx += w_k * dx_f
                        soma_dy += w_k * dy_f

            dx_c = clamp_valor((soma_dx / soma_w) * peso_livre, -max_desloc_px, max_desloc_px)
            dy_c = clamp_valor((soma_dy / soma_w) * peso_livre, -max_desloc_px, max_desloc_px)
            if abs(dx_c) <= 0.02 and abs(dy_c) <= 0.02:
                continue

            src_x = clamp_valor(x - dx_c, 0.0, float(largura - 1))
            src_y = clamp_valor(y - dy_c, 0.0, float(altura - 1))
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
                saida_py[y][x][c] = clamp_valor(
                    (1.0 - fx) * (1.0 - fy) * v00
                    + fx * (1.0 - fy) * v10
                    + (1.0 - fx) * fy * v01
                    + fx * fy * v11,
                    0.0,
                    255.0,
                )
            px_def += 1

    return {
        "grade_saida": saida_py,
        "executado": px_def > 0,
        "pixels_deformados": px_def,
        "fonte_ancoras": str(segmentacao_facial.get("fonte_ancoras", "estimativa_proporcional_rosto")),
        "descricao": f"Deformação IDW por marcos faciais ({direcao_etaria}, fonte={segmentacao_facial.get('fonte_ancoras')}, {px_def} px)",
    }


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
    1. O que é essa função: Executor principal do Motor Facial Bidirecional da Etapa 2 (Rejuvenescimento e Envelhecimento guiados por 478 marcos).
    2. Para que serve: Reduzir ou acentuar rugas e sulcos por sub-região anatômica (testa/glabela, olheiras/periorbital, nasolabial, zigomático, mandíbula/queixo e pescoço), preservando poros naturais e travando olhos/nariz/lábios.
    3. O que ela faz na imagem:
       a) Identifica pele facial (YCbCr) e sulcos/rugas dentro da máscara facial e zonas anatômicas ativas.
       b) Executa decomposição fotométrica em 3 escalas (poros finos, sulcos/rugas médios e macro tônus/sombreamento).
       c) Modela separadamente testa/glabela, região periorbital/olheiras, sulco nasolabial, volume zigomático e pescoço mantendo núcleo ocular/nasal/labial intacto.
       d) Aplica campo contínuo de deformação IDW ancorado nos marcos faciais sem dobrar malha.
    4. Quando é executada: Etapa 10 do pipeline integrado e nos testes do motor facial.
    5. Quais dados recebe: grade RGB float, largura, altura, segmentacao_facial, mapa_protecao, params_rejuv, intensidade_global.
    6. Quais dados devolve: Dicionário com 'grade_saida', 'executado', 'pixels_processados', 'pixels_deformados', 'zonas_processadas', 'fonte_ancoras', 'tempo_ms' e 'operacoes'.
    7. Quais bibliotecas utiliza: math, time, typing, numpy, opencv, scipy e engine.segmentation.
    8. Quais outras funções chama: gerar_mapa_pele_ycbcr, calcular_mapa_rugas_e_sulcos, calcular_decomposicao_fotometrica_3_escalas, aplicar_deformacao_facial_por_marcos, clamp_valor.
    9. Quais parâmetros controla: reducao_rugas, preservacao_poros, correcao_manchas, ajuste_contorno, preservacao_expressao, firmeza_mandibula, volume_zigomatico, suavizacao_olheiras, profundidade_olheiras_envelhecimento, firmeza_pescoco, vincos_testa_glabela, pes_de_galinha_intensidade e sulco_nasolabial_envelhecimento.
    10. Quais restrições possui: Nunca altera pixels fora das máscaras ativas nem dentro de áreas bloqueadas; nunca borra núcleo de olhos, nariz ou boca.
    11. O que pode acontecer se for modificada: Desbalancear as 3 escalas ou as zonas cria efeito plástico ou altera a identidade.
    """
    inicio = time.perf_counter()
    operacoes: List[str] = []

    if not segmentacao_facial.get("tem_regiao_facial", False):
        return {
            "grade_saida": grade,
            "executado": False,
            "pixels_processados": 0,
            "pixels_deformados": 0,
            "zonas_processadas": [],
            "fonte_ancoras": "inativa",
            "tempo_ms": 0.0,
            "operacoes": ["Rejuvenescimento facial ignorado: nenhuma máscara facial ativa pintada."],
        }

    mapa_facial = segmentacao_facial["mapa_facial"]
    mapa_prot_expr = segmentacao_facial["mapa_protecao_expressao"]
    mapa_nucleo = segmentacao_facial.get("mapa_nucleo_identidade", mapa_prot_expr)
    zonas_mapas = segmentacao_facial.get("zonas_mapas") or {}
    fonte_ancoras = str(segmentacao_facial.get("fonte_ancoras", "estimativa_proporcional_rosto"))

    direcao_etaria = str(params_rejuv.get("direcao_etaria", "rejuvenescimento"))
    fator_delta = clamp_valor(float(params_rejuv.get("fator_delta_etario", 1.0)), 0.35, 1.35)
    escala_efetiva = clamp_valor(intensidade_global * fator_delta, 0.0, 1.45)

    reducao_rugas = clamp_valor(float(params_rejuv.get("reducao_rugas", 0.55)) * escala_efetiva, 0.0, 1.0)
    preserv_poros = clamp_valor(float(params_rejuv.get("preservacao_poros", 0.78)), 0.20, 1.0)
    correcao_manchas = clamp_valor(float(params_rejuv.get("correcao_manchas", 0.45)) * escala_efetiva, 0.0, 1.0)
    ajuste_contorno = clamp_valor(float(params_rejuv.get("ajuste_contorno", 0.25)) * escala_efetiva, 0.0, 0.65)
    preserv_expressao = clamp_valor(float(params_rejuv.get("preservacao_expressao", 0.85)), 0.0, 1.0)
    acentuacao_vincos = clamp_valor(
        float(params_rejuv.get("acentuacao_vincos_envelhecimento", 0.32)) * escala_efetiva,
        0.0,
        0.95,
    )
    prof_sulco_env = clamp_valor(
        float(params_rejuv.get("profundidade_sulco_envelhecimento", 0.28)) * escala_efetiva,
        0.0,
        0.95,
    )
    suav_testa = clamp_valor(float(params_rejuv.get("suavizacao_testa_olhos", reducao_rugas)) * fator_delta, 0.0, 1.0)
    suav_nasolabial = clamp_valor(float(params_rejuv.get("atenuacao_sulco_nasolabial", reducao_rugas)) * fator_delta, 0.0, 1.0)
    suav_olheiras = clamp_valor(float(params_rejuv.get("suavizacao_olheiras", reducao_rugas * 0.9)) * fator_delta, 0.0, 1.0)
    prof_olheiras_env = clamp_valor(float(params_rejuv.get("profundidade_olheiras_envelhecimento", prof_sulco_env)) * escala_efetiva, 0.0, 0.95)
    vincos_testa_env = clamp_valor(float(params_rejuv.get("vincos_testa_glabela", acentuacao_vincos)) * escala_efetiva, 0.0, 0.95)
    pes_galinha_env = clamp_valor(float(params_rejuv.get("pes_de_galinha_intensidade", acentuacao_vincos * 0.9)) * escala_efetiva, 0.0, 0.95)
    sulco_naso_env = clamp_valor(float(params_rejuv.get("sulco_nasolabial_envelhecimento", prof_sulco_env * 1.1)) * escala_efetiva, 0.0, 0.95)
    volume_zig = clamp_valor(float(params_rejuv.get("volume_zigomatico", 0.16)) * escala_efetiva, -0.5, 0.5)
    firmeza_mand = clamp_valor(float(params_rejuv.get("firmeza_mandibula", ajuste_contorno * 1.8)) * escala_efetiva, 0.0, 1.0)
    suav_pescoco = clamp_valor(float(params_rejuv.get("suavizacao_pescoco_colo", reducao_rugas * 0.8)) * fator_delta, 0.0, 1.0)

    nada_rejuv = (
        direcao_etaria == "rejuvenescimento"
        and reducao_rugas <= 0.005
        and correcao_manchas <= 0.005
        and ajuste_contorno <= 0.005
        and suav_olheiras <= 0.005
    )
    nada_env = (
        direcao_etaria == "envelhecimento"
        and acentuacao_vincos <= 0.005
        and prof_sulco_env <= 0.005
        and sulco_naso_env <= 0.005
        and ajuste_contorno <= 0.005
    )
    if direcao_etaria == "neutra" or nada_rejuv or nada_env:
        return {
            "grade_saida": grade,
            "executado": False,
            "pixels_processados": 0,
            "pixels_deformados": 0,
            "zonas_processadas": [],
            "fonte_ancoras": fonte_ancoras,
            "tempo_ms": 0.0,
            "operacoes": [f"Processamento facial em modo neutro (direção={direcao_etaria})."],
        }

    cx_rosto, cy_rosto = segmentacao_facial.get("centro_rosto_px", (largura * 0.5, altura * 0.3))
    rx_rosto, ry_rosto = segmentacao_facial.get("raios_rosto_px", (largura * 0.15, altura * 0.18))
    bbox_facial = (
        max(0, int(math.floor(cx_rosto - rx_rosto * 1.60))),
        max(0, int(math.floor(cy_rosto - ry_rosto * 1.40))),
        min(largura - 1, int(math.ceil(cx_rosto + rx_rosto * 1.60))),
        min(altura - 1, int(math.ceil(cy_rosto + ry_rosto * 1.80))),
    )

    zonas_ativas = [k for k in ("testa", "periorbital", "bochechas", "nasolabial", "mandibula_queixo", "pescoco") if k in zonas_mapas]

    if TEM_NUMPY and np is not None:
        arr_orig = np.asarray(grade, dtype=np.float32)
        m_facial = np.asarray(mapa_facial, dtype=np.float32)
        m_nuc = np.asarray(mapa_nucleo, dtype=np.float32)
        m_prot = np.asarray(mapa_protecao, dtype=np.float32)

        def _zona_np(chave: str) -> Any:
            z = zonas_mapas.get(chave)
            return np.asarray(z, dtype=np.float32) if z is not None else np.zeros((altura, largura), dtype=np.float32)

        z_testa = _zona_np("testa")
        z_periorb = _zona_np("periorbital")
        z_boch = _zona_np("bochechas")
        z_naso = _zona_np("nasolabial")
        z_mand = _zona_np("mandibula_queixo")
        z_pesc = _zona_np("pescoco")

        m_area_total = np.maximum(m_facial, z_pesc * 0.85)
        mapa_pele = gerar_mapa_pele_ycbcr(arr_orig, largura, altura, m_area_total, retornar_numpy=True)
        mapa_rugas = calcular_mapa_rugas_e_sulcos(arr_orig, largura, altura, m_area_total, retornar_numpy=True)

        decomp = calcular_decomposicao_fotometrica_3_escalas(arr_orig, largura, altura, bbox=bbox_facial)
        baixa_fina = np.asarray(decomp["baixa_fina"], dtype=np.float32)
        baixa_media = np.asarray(decomp["baixa_media"], dtype=np.float32)
        baixa_macro = np.asarray(decomp["baixa_macro"], dtype=np.float32)
        raios_3 = decomp["raios"]

        prot_expr = np.where((m_nuc >= 0.88) & (preserv_expressao >= 0.40), 1.0, m_nuc * preserv_expressao).astype(np.float32)
        peso_pele = np.maximum(0.25 * m_area_total, mapa_pele)
        peso_efetivo = np.clip(peso_pele * (1.0 - m_prot) * (1.0 - prot_expr), 0.0, 1.0)
        ativo = (m_area_total > 0.01) & (m_prot < 0.99) & (peso_efetivo > 0.01)
        pixels_processados = int(np.sum(ativo))

        alta = arr_orig - baixa_fina
        media = baixa_fina - baixa_media
        macro_delta = baixa_media - baixa_macro

        if direcao_etaria == "envelhecimento":
            fator_zona_env = (
                vincos_testa_env * z_testa
                + pes_galinha_env * z_periorb
                + sulco_naso_env * z_naso
                + acentuacao_vincos * 0.45 * z_mand
            )
            ganho_poro = 1.0 + np.clip(0.28 * acentuacao_vincos + 0.18 * fator_zona_env, 0.0, 0.45)
            novo = (
                baixa_fina
                + media * (0.14 * acentuacao_vincos + 0.22 * fator_zona_env)[:, :, None]
                + alta * ganho_poro[:, :, None]
            )

            # Acentuação anatômica direcional em sulcos reais e olheiras / nasolabial / mandíbula
            sombra_sulco = mapa_rugas * (prof_sulco_env * 14.0 + (sulco_naso_env * z_naso + vincos_testa_env * z_testa) * 9.0)
            sombra_macro = (
                z_periorb * prof_olheiras_env * 8.5
                + z_naso * sulco_naso_env * 9.5
                + z_mand * acentuacao_vincos * 5.0
                - z_boch * max(0.0, -volume_zig) * 4.0
            )
            escurec = np.clip(sombra_sulco + sombra_macro, 0.0, 22.0)
            novo[:, :, 0] -= escurec * 0.92
            novo[:, :, 1] -= escurec * 1.00
            novo[:, :, 2] -= escurec * 1.06
        else:
            fator_zona_juv = np.clip(
                0.55 * reducao_rugas
                + 0.45 * (
                    suav_testa * z_testa
                    + suav_olheiras * z_periorb
                    + suav_nasolabial * z_naso
                    + firmeza_mand * z_mand
                    + suav_pescoco * z_pesc
                ),
                0.0,
                1.0,
            )
            fator_nivel = np.clip(correcao_manchas * 0.40 + fator_zona_juv * mapa_rugas * 0.78, 0.0, 0.88)[:, :, None]
            base = baixa_fina + (baixa_media - baixa_fina) * fator_nivel
            # Correção macro sutil (uniformização de olheiras e manchas macro sem perder volume 3D natural)
            luma_macro_diff = np.maximum(0.0, baixa_macro - baixa_media)
            peso_macro_olheira = np.clip(correcao_manchas * 0.22 + z_periorb * suav_olheiras * 0.42, 0.0, 0.60)[:, :, None]
            base = base + (baixa_macro - baixa_media) * (correcao_manchas * 0.24) + luma_macro_diff * peso_macro_olheira * 0.45

            tex_fator = (preserv_poros * (1.0 - 0.24 * mapa_rugas * fator_zona_juv))[:, :, None]
            novo = base + alta * tex_fator

            sulco_mask = (mapa_rugas > 0.04) & (fator_zona_juv > 0.01)
            ganho_sulco = np.where(
                sulco_mask,
                mapa_rugas * (fator_zona_juv * 13.0 + (z_naso * suav_nasolabial + z_periorb * suav_olheiras) * 6.5),
                0.0,
            )
            luz_zig = z_boch * max(0.0, volume_zig) * 8.5 + z_periorb * suav_olheiras * 4.5
            novo[:, :, 0] += ganho_sulco + luz_zig
            novo[:, :, 1] += ganho_sulco * 0.96 + luz_zig * 0.95
            novo[:, :, 2] += ganho_sulco * 0.88 + luz_zig * 0.88

        saida_np = np.where(
            ativo[:, :, None],
            np.clip(arr_orig + peso_efetivo[:, :, None] * (novo - arr_orig), 0.0, 255.0),
            arr_orig,
        ).astype(np.float32)

        operacoes.append(
            f"Decomposição fotométrica em 3 escalas {raios_3} ({direcao_etaria}, marcos={fonte_ancoras}, poros={preserv_poros:.2f}) em {pixels_processados} px"
        )

        # Passo B: Deformação espacial contínua IDW guiada por marcos com proteção estrita de identidade
        params_warp = dict(params_rejuv)
        params_warp["ajuste_contorno"] = ajuste_contorno / max(1e-4, intensidade_global) if intensidade_global > 1e-4 else ajuste_contorno
        res_warp = aplicar_deformacao_facial_por_marcos(
            saida_np, largura, altura, segmentacao_facial, mapa_protecao, params_warp, intensidade_global=intensidade_global
        )
        saida_np = np.asarray(res_warp["grade_saida"], dtype=np.float32)
        pixels_deformados = int(res_warp.get("pixels_deformados", 0))
        if res_warp.get("executado"):
            operacoes.append(str(res_warp["descricao"]))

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
            "executado": pixels_processados > 0 or pixels_deformados > 0,
            "pixels_processados": pixels_processados,
            "pixels_deformados": pixels_deformados,
            "zonas_processadas": zonas_ativas,
            "fonte_ancoras": fonte_ancoras,
            "tempo_ms": round((time.perf_counter() - inicio) * 1000.0, 2),
            "operacoes": operacoes,
        }

    # Caminho Python puro (100% compatível com stdlib sem NumPy/OpenCV)
    z_testa_py = zonas_mapas.get("testa")
    z_periorb_py = zonas_mapas.get("periorbital")
    z_boch_py = zonas_mapas.get("bochechas")
    z_naso_py = zonas_mapas.get("nasolabial")
    z_mand_py = zonas_mapas.get("mandibula_queixo")
    z_pesc_py = zonas_mapas.get("pescoco")

    if z_pesc_py is not None:
        m_area_py = [
            [max(mapa_facial[y][x], z_pesc_py[y][x] * 0.85) for x in range(largura)]
            for y in range(altura)
        ]
    else:
        m_area_py = mapa_facial

    mapa_pele = gerar_mapa_pele_ycbcr(grade, largura, altura, m_area_py)
    mapa_rugas = calcular_mapa_rugas_e_sulcos(grade, largura, altura, m_area_py)
    decomp = calcular_decomposicao_fotometrica_3_escalas(grade, largura, altura, bbox=bbox_facial)
    baixa_fina = decomp["baixa_fina"]
    baixa_media = decomp["baixa_media"]
    baixa_macro = decomp["baixa_macro"]
    raios_3 = decomp["raios"]

    saida = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    pixels_processados = 0

    for y in range(bbox_facial[1], bbox_facial[3] + 1):
        for x in range(bbox_facial[0], bbox_facial[2] + 1):
            peso_masc = m_area_py[y][x]
            if peso_masc <= 0.01:
                continue
            prot_bloq = mapa_protecao[y][x]
            if prot_bloq >= 0.99:
                continue

            nuc_val = mapa_nucleo[y][x]
            if nuc_val >= 0.88 and preserv_expressao >= 0.40:
                continue
            prot_expr = nuc_val * preserv_expressao
            peso_pele = max(0.25 * peso_masc, mapa_pele[y][x])
            peso_efetivo = clamp_valor(peso_pele * (1.0 - prot_bloq) * (1.0 - prot_expr), 0.0, 1.0)
            if peso_efetivo <= 0.01:
                continue

            wt = z_testa_py[y][x] if z_testa_py is not None else (1.0 if y < cy_rosto - 0.1 * ry_rosto else 0.0)
            wo = z_periorb_py[y][x] if z_periorb_py is not None else 0.0
            wb = z_boch_py[y][x] if z_boch_py is not None else 0.0
            wn = z_naso_py[y][x] if z_naso_py is not None else (1.0 if y >= cy_rosto else 0.0)
            wm = z_mand_py[y][x] if z_mand_py is not None else 0.0
            wp = z_pesc_py[y][x] if z_pesc_py is not None else 0.0

            orig_r, orig_g, orig_b = grade[y][x]
            fine_r, fine_g, fine_b = baixa_fina[y][x]
            med_r, med_g, med_b = baixa_media[y][x]
            mac_r, mac_g, mac_b = baixa_macro[y][x]

            alta_r = orig_r - fine_r
            alta_g = orig_g - fine_g
            alta_b = orig_b - fine_b
            ruga = mapa_rugas[y][x]

            if direcao_etaria == "envelhecimento":
                fator_zona_env = (
                    vincos_testa_env * wt
                    + pes_galinha_env * wo
                    + sulco_naso_env * wn
                    + acentuacao_vincos * 0.45 * wm
                )
                ganho_poro = 1.0 + clamp_valor(0.28 * acentuacao_vincos + 0.18 * fator_zona_env, 0.0, 0.45)
                f_med = 0.14 * acentuacao_vincos + 0.22 * fator_zona_env
                sombra_sulco = ruga * (prof_sulco_env * 14.0 + (sulco_naso_env * wn + vincos_testa_env * wt) * 9.0)
                sombra_macro = (
                    wo * prof_olheiras_env * 8.5
                    + wn * sulco_naso_env * 9.5
                    + wm * acentuacao_vincos * 5.0
                    - wb * max(0.0, -volume_zig) * 4.0
                )
                escurec = clamp_valor(sombra_sulco + sombra_macro, 0.0, 22.0)
                novo_r = fine_r + (fine_r - med_r) * f_med + alta_r * ganho_poro - escurec * 0.92
                novo_g = fine_g + (fine_g - med_g) * f_med + alta_g * ganho_poro - escurec
                novo_b = fine_b + (fine_b - med_b) * f_med + alta_b * ganho_poro - escurec * 1.06
            else:
                fator_zona_juv = clamp_valor(
                    0.55 * reducao_rugas
                    + 0.45 * (suav_testa * wt + suav_olheiras * wo + suav_nasolabial * wn + firmeza_mand * wm + suav_pescoco * wp),
                    0.0,
                    1.0,
                )
                fator_nivelamento = clamp_valor(
                    correcao_manchas * 0.40 + fator_zona_juv * ruga * 0.78,
                    0.0,
                    0.88,
                )
                peso_macro_olh = clamp_valor(correcao_manchas * 0.22 + wo * suav_olheiras * 0.42, 0.0, 0.60)
                f_macro_base = correcao_manchas * 0.24

                base_r = fine_r + (med_r - fine_r) * fator_nivelamento + (mac_r - med_r) * f_macro_base + max(0.0, mac_r - med_r) * peso_macro_olh * 0.45
                base_g = fine_g + (med_g - fine_g) * fator_nivelamento + (mac_g - med_g) * f_macro_base + max(0.0, mac_g - med_g) * peso_macro_olh * 0.45
                base_b = fine_b + (med_b - fine_b) * fator_nivelamento + (mac_b - med_b) * f_macro_base + max(0.0, mac_b - med_b) * peso_macro_olh * 0.45

                textura_fator = preserv_poros * (1.0 - 0.24 * ruga * fator_zona_juv)
                novo_r = base_r + alta_r * textura_fator
                novo_g = base_g + alta_g * textura_fator
                novo_b = base_b + alta_b * textura_fator

                ganho_sulco = 0.0
                if ruga > 0.04 and fator_zona_juv > 0.01:
                    ganho_sulco = ruga * (fator_zona_juv * 13.0 + (wn * suav_nasolabial + wo * suav_olheiras) * 6.5)
                luz_zig = wb * max(0.0, volume_zig) * 8.5 + wo * suav_olheiras * 4.5
                novo_r += ganho_sulco + luz_zig
                novo_g += ganho_sulco * 0.96 + luz_zig * 0.95
                novo_b += ganho_sulco * 0.88 + luz_zig * 0.88

            saida[y][x][0] = clamp_valor(orig_r + peso_efetivo * (novo_r - orig_r), 0.0, 255.0)
            saida[y][x][1] = clamp_valor(orig_g + peso_efetivo * (novo_g - orig_g), 0.0, 255.0)
            saida[y][x][2] = clamp_valor(orig_b + peso_efetivo * (novo_b - orig_b), 0.0, 255.0)
            pixels_processados += 1

    operacoes.append(
        f"Decomposição fotométrica em 3 escalas {raios_3} ({direcao_etaria}, marcos={fonte_ancoras}, poros={preserv_poros:.2f}) em {pixels_processados} px"
    )

    params_warp = dict(params_rejuv)
    params_warp["ajuste_contorno"] = ajuste_contorno / max(1e-4, intensidade_global) if intensidade_global > 1e-4 else ajuste_contorno
    res_warp = aplicar_deformacao_facial_por_marcos(
        saida, largura, altura, segmentacao_facial, mapa_protecao, params_warp, intensidade_global=intensidade_global
    )
    saida = res_warp["grade_saida"]
    pixels_deformados = int(res_warp.get("pixels_deformados", 0))
    if res_warp.get("executado"):
        operacoes.append(str(res_warp["descricao"]))

    tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
    return {
        "grade_saida": saida,
        "executado": pixels_processados > 0 or pixels_deformados > 0,
        "pixels_processados": pixels_processados,
        "pixels_deformados": pixels_deformados,
        "zonas_processadas": zonas_ativas,
        "fonte_ancoras": fonte_ancoras,
        "tempo_ms": tempo_ms,
        "operacoes": operacoes,
    }
