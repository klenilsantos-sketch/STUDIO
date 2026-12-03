# ==============================================================================
# Nome do arquivo: hair_engine.py
# Caminho: /engine/hair_engine.py
# Finalidade: Motor de Cabelo direcional em CPU local para o STUDIO ANDROID CPU.
#             Detecta contorno/energia capilar, calcula o mapa de orientação
#             local dos fios por tensor de estrutura de gradiente (Jxx, Jyy, Jxy),
#             ajusta volume e silhueta dentro das máscaras de cabelo (cv2.remap / NumPy),
#             modifica tonalidade/cor (redução de fios brancos ou prateamento
#             progressivo preservando brilho natural especular), realça definição
#             dos fios ao longo da direção dominante e suaviza falhas de contorno.
# O que ele controla:
#   - Tensor de estrutura local (orientação e coerência direcional dos fios)
#   - Ajuste seguro de volume capilar sem distorcer o rosto
#   - Modificação tonal/pigmentação com preservação de reflexos luminosos
#   - Realce direcional transversal e preenchimento longitudinal de fios
# Quais partes utilizam: engine/age_engine.py, Central de Personalização, Testes.
# Quais arquivos chama: engine/segmentation.py.
# Bibliotecas utilizadas: math, time, typing, numpy, opencv (cv2), scipy.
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

from engine.segmentation import clamp_valor


def calcular_orientacao_fios_tensor(
    grade: Any,
    largura: int,
    altura: int,
    segmentacao_cabelo: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Estimador de orientação e coerência direcional de fios capilares via Tensor de Estrutura 2D.
    2. Para que serve: Mapear em cada pixel a direção real ao longo do fio (tangente ao gradiente) para evitar nitidez granulada ou aspecto pintado.
    3. O que ela faz na imagem: Não altera pixels; calcula gradientes Sobel (Gx, Gy), compõe Jxx/Jyy/Jxy suavizados e extrai vetor unitário (tx, ty) e coerência.
    4. Quando é executada: Dentro de executar_motor_cabelo ou em diagnósticos diretos do módulo capilar.
    5. Quais dados recebe: grade RGB float, largura, altura e segmentacao_cabelo opcional.
    6. Quais dados devolve: Dicionário com 'coerencia_media', 'angulo_dominante_graus', 'pixels_orientados', 'mapa_coerencia', 'mapa_tx' e 'mapa_ty'.
    7. Quais bibliotecas utiliza: math, typing e numpy quando disponível.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: Estabilidade numérica e coerência direcional (0..1).
    10. Quais restrições possui: Requer grade >= 3x3; pixels fora do cabelo recebem coerência reduzida.
    11. O que pode acontecer se for modificada: Inverter gx/gy troca a direção ao longo do fio pela direção perpendicular, borrando os fios.
    """
    mapa_cabelo = (segmentacao_cabelo or {}).get("mapa_cabelo") if isinstance(segmentacao_cabelo, dict) else None

    if altura < 3 or largura < 3:
        return {
            "coerencia_media": 0.0,
            "angulo_dominante_graus": 0.0,
            "pixels_orientados": 0,
            "mapa_coerencia": [[0.0] * largura for _ in range(altura)],
            "mapa_tx": [[1.0] * largura for _ in range(altura)],
            "mapa_ty": [[0.0] * largura for _ in range(altura)],
        }

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32)
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

        gx = np.zeros_like(luma)
        gy = np.zeros_like(luma)
        gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
        gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])

        gxx = gx * gx
        gyy = gy * gy
        gxy = gx * gy

        # Suavização 3x3 do tensor de estrutura
        pad_xx = np.pad(gxx, 1, mode="edge")
        pad_yy = np.pad(gyy, 1, mode="edge")
        pad_xy = np.pad(gxy, 1, mode="edge")
        jxx = np.zeros_like(gxx)
        jyy = np.zeros_like(gyy)
        jxy = np.zeros_like(gxy)
        for dy in range(3):
            for dx in range(3):
                jxx += pad_xx[dy : dy + altura, dx : dx + largura]
                jyy += pad_yy[dy : dy + altura, dx : dx + largura]
                jxy += pad_xy[dy : dy + altura, dx : dx + largura]
        jxx /= 9.0
        jyy /= 9.0
        jxy /= 9.0

        traco = jxx + jyy
        diff = jxx - jyy
        rad_tensor = np.sqrt(np.maximum(0.0, diff * diff + 4.0 * jxy * jxy))
        coerencia = np.where(traco > 4.0, rad_tensor / np.maximum(1e-4, traco + 2.0), 0.0).astype(np.float32)
        coerencia = np.clip(coerencia, 0.0, 1.0)

        # Autovetor menor (direção ao longo do fio = perpendicular ao gradiente dominante)
        theta_grad = 0.5 * np.arctan2(2.0 * jxy, diff)
        theta_fio = theta_grad + (math.pi * 0.5)
        tx = np.cos(theta_fio).astype(np.float32)
        ty = np.sin(theta_fio).astype(np.float32)

        if mapa_cabelo is not None:
            m_cab = np.asarray(mapa_cabelo, dtype=np.float32)
            ativo = (m_cab > 0.05) & (coerencia > 0.08)
        else:
            ativo = coerencia > 0.08

        pixels_orientados = int(np.sum(ativo))
        if pixels_orientados > 0:
            coerencia_media = float(np.mean(coerencia[ativo]))
            ang_dom = float(math.degrees(0.5 * math.atan2(
                float(np.mean(np.sin(2.0 * theta_fio[ativo]))),
                float(np.mean(np.cos(2.0 * theta_fio[ativo]))),
            )))
        else:
            coerencia_media = 0.0
            ang_dom = 0.0

        return {
            "coerencia_media": round(coerencia_media, 4),
            "angulo_dominante_graus": round(ang_dom, 2),
            "pixels_orientados": pixels_orientados,
            "mapa_coerencia": coerencia,
            "mapa_tx": tx,
            "mapa_ty": ty,
        }

    luma = [
        [0.299 * float(grade[y][x][0]) + 0.587 * float(grade[y][x][1]) + 0.114 * float(grade[y][x][2]) for x in range(largura)]
        for y in range(altura)
    ]
    gxx = [[0.0] * largura for _ in range(altura)]
    gyy = [[0.0] * largura for _ in range(altura)]
    gxy = [[0.0] * largura for _ in range(altura)]

    for y in range(1, altura - 1):
        for x in range(1, largura - 1):
            gx = 0.5 * (luma[y][x + 1] - luma[y][x - 1])
            gy = 0.5 * (luma[y + 1][x] - luma[y - 1][x])
            gxx[y][x] = gx * gx
            gyy[y][x] = gy * gy
            gxy[y][x] = gx * gy

    mapa_coerencia = [[0.0] * largura for _ in range(altura)]
    mapa_tx = [[1.0] * largura for _ in range(altura)]
    mapa_ty = [[0.0] * largura for _ in range(altura)]

    soma_coer = 0.0
    soma_cos2 = 0.0
    soma_sin2 = 0.0
    pixels_orientados = 0

    for y in range(1, altura - 1):
        for x in range(1, largura - 1):
            w_cab = float(mapa_cabelo[y][x]) if mapa_cabelo is not None else 1.0
            jxx = jyy = jxy = 0.0
            for yy in (y - 1, y, y + 1):
                for xx in (x - 1, x, x + 1):
                    jxx += gxx[yy][xx]
                    jyy += gyy[yy][xx]
                    jxy += gxy[yy][xx]
            jxx /= 9.0
            jyy /= 9.0
            jxy /= 9.0

            traco = jxx + jyy
            if traco <= 4.0:
                continue
            diff = jxx - jyy
            rad_t = math.sqrt(max(0.0, diff * diff + 4.0 * jxy * jxy))
            coer = clamp_valor(rad_t / max(1e-4, traco + 2.0), 0.0, 1.0)
            theta_fio = 0.5 * math.atan2(2.0 * jxy, diff) + (math.pi * 0.5)
            mapa_coerencia[y][x] = coer
            mapa_tx[y][x] = math.cos(theta_fio)
            mapa_ty[y][x] = math.sin(theta_fio)

            if w_cab > 0.05 and coer > 0.08:
                soma_coer += coer
                soma_cos2 += math.cos(2.0 * theta_fio)
                soma_sin2 += math.sin(2.0 * theta_fio)
                pixels_orientados += 1

    coerencia_media = soma_coer / pixels_orientados if pixels_orientados > 0 else 0.0
    ang_dom = (
        math.degrees(0.5 * math.atan2(soma_sin2 / pixels_orientados, soma_cos2 / pixels_orientados))
        if pixels_orientados > 0
        else 0.0
    )
    return {
        "coerencia_media": round(coerencia_media, 4),
        "angulo_dominante_graus": round(ang_dom, 2),
        "pixels_orientados": pixels_orientados,
        "mapa_coerencia": mapa_coerencia,
        "mapa_tx": mapa_tx,
        "mapa_ty": mapa_ty,
    }


def realcar_fios_direcional(
    grade: Any,
    largura: int,
    altura: int,
    mapa_cabelo: Any,
    mapa_brilho: Any,
    mapa_protecao: Any,
    tensor_fios: Dict[str, Any],
    definicao_fios: float,
    correcao_contorno: float,
) -> Any:
    """
    1. O que é essa função: Realçador direcional anisotrópico de fios guiado pelo tensor de estrutura capilar.
    2. Para que serve: Aumentar nitidez entre fios vizinhos (corte transversal) e fechar micro-falhas ao longo do fio (suavização longitudinal) sem ruído granulado.
    3. O que ela faz na imagem: Amostra vizinhos na direção tangente (tx, ty) e na normal (-ty, tx), reforça micro-contrastes transversais e protege reflexos especulares.
    4. Quando é executada: Dentro de executar_motor_cabelo após ajuste de cor/grisalho.
    5. Quais dados recebe: grade RGB, largura, altura, mapas de cabelo/brilho/proteção, tensor_fios, definicao_fios e correcao_contorno.
    6. Quais dados devolve: Matriz RGB float realçada direcionalmente apenas dentro da máscara de cabelo livre.
    7. Quais bibliotecas utiliza: math, typing e numpy quando disponível.
    8. Quais outras funções chama: clamp_valor.
    9. Quais parâmetros controla: Ganho direcional transversal e suavização longitudinal limitada.
    10. Quais restrições possui: Nunca altera áreas bloqueadas nem estoura reflexos especulares do cabelo.
    11. O que pode acontecer se for modificada: Ganho excessivo gera fios artificiais com halos brancos.
    """
    if altura < 3 or largura < 3 or (definicao_fios <= 0.02 and correcao_contorno <= 0.02):
        return grade

    mapa_coer = tensor_fios.get("mapa_coerencia")
    mapa_tx = tensor_fios.get("mapa_tx")
    mapa_ty = tensor_fios.get("mapa_ty")
    if mapa_coer is None or mapa_tx is None or mapa_ty is None:
        return grade

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32)
        m_cab = np.asarray(mapa_cabelo, dtype=np.float32)
        m_bri = np.asarray(mapa_brilho, dtype=np.float32)
        m_prot = np.asarray(mapa_protecao, dtype=np.float32)
        coer = np.asarray(mapa_coer, dtype=np.float32)
        tx = np.asarray(mapa_tx, dtype=np.float32)
        ty = np.asarray(mapa_ty, dtype=np.float32)

        ativo = np.zeros((altura, largura), dtype=bool)
        ativo[1:-1, 1:-1] = (m_cab[1:-1, 1:-1] > 0.01) & (m_prot[1:-1, 1:-1] < 0.99)
        if not np.any(ativo):
            return grade

        ys, xs = np.meshgrid(np.arange(altura), np.arange(largura), indexing="ij")
        # Passos inteiros arredondados na tangente (ao longo do fio) e normal (corte transversal)
        step_tx = np.rint(tx).astype(np.int32)
        step_ty = np.rint(ty).astype(np.int32)
        step_nx = np.rint(-ty).astype(np.int32)
        step_ny = np.rint(tx).astype(np.int32)

        xp_t = np.clip(xs + step_tx, 0, largura - 1)
        xm_t = np.clip(xs - step_tx, 0, largura - 1)
        yp_t = np.clip(ys + step_ty, 0, altura - 1)
        ym_t = np.clip(ys - step_ty, 0, altura - 1)

        xp_n = np.clip(xs + step_nx, 0, largura - 1)
        xm_n = np.clip(xs - step_nx, 0, largura - 1)
        yp_n = np.clip(ys + step_ny, 0, altura - 1)
        ym_n = np.clip(ys - step_ny, 0, altura - 1)

        along_med = 0.5 * (arr[yp_t, xp_t] + arr[ym_t, xm_t])
        across_med = 0.5 * (arr[yp_n, xp_n] + arr[ym_n, xm_n])

        ganho_trans = np.clip(definicao_fios * (0.30 + 0.70 * coer) * (1.0 - 0.55 * m_bri) * 0.52, 0.0, 0.55)[:, :, None]
        borda_w = np.where(m_cab < 0.72, 1.0, 0.35).astype(np.float32)
        mix_long = np.clip(correcao_contorno * borda_w * (0.25 + 0.55 * coer) * 0.32, 0.0, 0.35)[:, :, None]

        # Suavização sutil ao longo do fio + realce de contraste entre fios vizinhos
        base_fio = arr + mix_long * (along_med - arr)
        realcada = base_fio + ganho_trans * (arr - across_med)

        peso = np.clip(m_cab * (1.0 - m_prot), 0.0, 1.0)[:, :, None]
        saida_np = np.where(ativo[:, :, None], np.clip(arr + peso * (realcada - arr), 0.0, 255.0), arr).astype(np.float32)
        return saida_np if isinstance(grade, np.ndarray) else saida_np.tolist()

    saida = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
    for y in range(1, altura - 1):
        for x in range(1, largura - 1):
            w_c = mapa_cabelo[y][x]
            if w_c <= 0.01 or mapa_protecao[y][x] >= 0.99:
                continue
            peso = clamp_valor(w_c * (1.0 - mapa_protecao[y][x]), 0.0, 1.0)
            coer = float(mapa_coer[y][x])
            tx_v = float(mapa_tx[y][x])
            ty_v = float(mapa_ty[y][x])

            stx = int(round(tx_v))
            sty = int(round(ty_v))
            snx = int(round(-ty_v))
            sny = int(round(tx_v))

            xtp = max(0, min(largura - 1, x + stx))
            ytp = max(0, min(altura - 1, y + sty))
            xtm = max(0, min(largura - 1, x - stx))
            ytm = max(0, min(altura - 1, y - sty))

            xnp = max(0, min(largura - 1, x + snx))
            ynp = max(0, min(altura - 1, y + sny))
            xnm = max(0, min(largura - 1, x - snx))
            ynm = max(0, min(altura - 1, y - sny))

            brilho = float(mapa_brilho[y][x])
            ganho_trans = clamp_valor(definicao_fios * (0.30 + 0.70 * coer) * (1.0 - 0.55 * brilho) * 0.52, 0.0, 0.55)
            borda_w = 1.0 if w_c < 0.72 else 0.35
            mix_long = clamp_valor(correcao_contorno * borda_w * (0.25 + 0.55 * coer) * 0.32, 0.0, 0.35)

            for c in range(3):
                vc = float(grade[y][x][c])
                along = 0.5 * (float(grade[ytp][xtp][c]) + float(grade[ytm][xtm][c]))
                across = 0.5 * (float(grade[ynp][xnp][c]) + float(grade[ynm][xnm][c]))
                base_fio = vc + mix_long * (along - vc)
                realc = base_fio + ganho_trans * (vc - across)
                saida[y][x][c] = clamp_valor(vc + peso * (realc - vc), 0.0, 255.0)
    return saida


def ajustar_volume_capilar(
    grade: Any,
    largura: int,
    altura: int,
    segmentacao_cabelo: Dict[str, Any],
    mapa_protecao: Any,
    ajuste_volume: float,
) -> Any:
    """
    1. O que é essa função: Deformador radial suave de volume exclusivamente dentro das máscaras capilares.
    2. Para que serve: Aumentar ou conter ligeiramente o volume do cabelo conforme perfil/idade ou ajuste do usuário.
    3. O que ela faz na imagem: Remapeia coordenadas inversas (OpenCV cv2.remap / SciPy / NumPy) a partir do centro da massa capilar protegendo áreas bloqueadas.
    4. Quando é executada: Primeiro passo de executar_motor_cabelo quando ajuste_volume != 0.
    5. Quais dados recebe: grade RGB float, largura, altura, segmentacao_cabelo, mapa_protecao e ajuste_volume (-0.30..+0.30).
    6. Quais dados devolve: Matriz RGB float com volume ajustado.
    7. Quais bibliotecas utiliza: math, typing, numpy, opencv (cv2) e scipy quando disponíveis.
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
    escala = 1.0 + fator

    if TEM_NUMPY and np is not None:
        arr = np.asarray(grade, dtype=np.float32)
        m_cab = np.asarray(mapa_cabelo, dtype=np.float32)
        m_prot = np.asarray(mapa_protecao, dtype=np.float32)
        grid_y, grid_x = np.meshgrid(
            np.arange(altura, dtype=np.float32),
            np.arange(largura, dtype=np.float32),
            indexing="ij",
        )
        ativo = (m_cab > 0.01) & (m_prot < 0.99)
        peso = np.where(ativo, np.clip(m_cab * (1.0 - m_prot), 0.0, 1.0), 0.0)
        map_x = np.clip(grid_x + peso * ((cx + (grid_x - cx) / escala) - grid_x), 0.0, float(largura - 1)).astype(np.float32)
        map_y = np.clip(grid_y + peso * ((cy + (grid_y - cy) / escala) - grid_y), 0.0, float(altura - 1)).astype(np.float32)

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
                (1 - fx) * (1 - fy) * arr[y0, x0]
                + fx * (1 - fy) * arr[y0, x1]
                + (1 - fx) * fy * arr[y1, x0]
                + fx * fy * arr[y1, x1]
            ).astype(np.float32)

        saida_np = np.where(ativo[:, :, None], np.clip(remapeada, 0.0, 255.0), arr).astype(np.float32)
        return saida_np if isinstance(grade, np.ndarray) else saida_np.tolist()

    saida = [[[px[0], px[1], px[2]] for px in linha] for linha in grade]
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
    grade: Any,
    largura: int,
    altura: int,
    segmentacao_cabelo: Dict[str, Any],
    mapa_protecao: Any,
    params_cabelo: Dict[str, Any],
    intensidade_global: float = 1.0,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Controlador completo do Motor de Cabelo direcional em CPU local.
    2. Para que serve: Tratar contorno, volume, tonalidade/pigmentação, fios grisalhos e nitidez direcional acompanhando a orientação real dos fios.
    3. O que ela faz na imagem:
       a) Ajusta volume dentro da máscara capilar respeitando áreas protegidas.
       b) Calcula o tensor de orientação e coerência direcional dos fios capilares.
       c) Modifica cor/redução de fios brancos ou prateamento gradual preservando brilho especular natural.
       d) Aplica realce direcional transversal e preenchimento longitudinal de micro-falhas no contorno.
    4. Quando é executada: Etapa 11 do pipeline integrado quando há máscaras capilares ativas.
    5. Quais dados recebe: grade RGB float, largura, altura, segmentacao_cabelo, mapa_protecao, params_cabelo, intensidade_global.
    6. Quais dados devolve: Dicionário com 'grade_saida', 'executado', 'pixels_processados', 'coerencia_direcional_media', 'angulo_dominante_graus', 'tempo_ms' e 'operacoes'.
    7. Quais bibliotecas utiliza: time, typing, numpy, opencv, scipy e engine.segmentation.
    8. Quais outras funções chama: ajustar_volume_capilar, calcular_orientacao_fios_tensor, realcar_fios_direcional, clamp_valor.
    9. Quais parâmetros controla: ajuste_volume, intensidade_cor, reducao_fios_brancos, prateamento_progressivo, tom_alvo_rgb, definicao_fios, correcao_contorno.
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
            "coerencia_direcional_media": 0.0,
            "angulo_dominante_graus": 0.0,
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

    tensor_fios = calcular_orientacao_fios_tensor(trabalho, largura, altura, segmentacao_cabelo)
    coer_media = float(tensor_fios.get("coerencia_media", 0.0))
    ang_dom = float(tensor_fios.get("angulo_dominante_graus", 0.0))

    if TEM_NUMPY and np is not None and altura >= 3 and largura >= 3:
        arr_orig = np.asarray(grade, dtype=np.float32)
        arr_trab = np.asarray(trabalho, dtype=np.float32)
        m_cab = np.asarray(mapa_cabelo, dtype=np.float32)
        m_brilho = np.asarray(mapa_brilho, dtype=np.float32)
        m_energia = np.asarray(mapa_energia, dtype=np.float32)
        m_prot = np.asarray(mapa_protecao, dtype=np.float32)

        ativo = np.zeros((altura, largura), dtype=bool)
        ativo[1:-1, 1:-1] = (m_cab[1:-1, 1:-1] > 0.01) & (m_prot[1:-1, 1:-1] < 0.99)
        pixels_processados = int(np.sum(ativo))

        r = arr_trab[:, :, 0]
        g = arr_trab[:, :, 1]
        b = arr_trab[:, :, 2]
        luma = 0.299 * r + 0.587 * g + 0.114 * b

        if direcao_etaria == "envelhecimento" and prateamento > 0.02:
            # Prateamento progressivo guiado por energia dos fios e preservação de brilho especular
            fator_prata = np.clip(prateamento * (0.42 + 0.58 * m_energia) * (1.0 - 0.65 * m_brilho), 0.0, 0.78)
            luma_gris = np.clip(luma * (1.0 + 0.30 * prateamento) + 16.0 * prateamento, 0.0, 232.0)
            nr = r + fator_prata * (luma_gris - r)
            ng = g + fator_prata * (luma_gris - g)
            nb = b + fator_prata * (luma_gris * 0.99 - b)
        else:
            max_c = np.maximum(np.maximum(r, g), b)
            min_c = np.minimum(np.minimum(r, g), b)
            saturacao = (max_c - min_c) / np.maximum(1.0, max_c)
            eh_grisalho = np.clip((1.0 - saturacao * 2.5) * np.clip((luma - 100.0) / 80.0, 0.0, 1.0), 0.0, 1.0)
            fator_cor = np.clip(
                (intens_cor * 0.45 + reducao_brancos * eh_grisalho * 0.65) * (1.0 - 0.72 * m_brilho),
                0.0,
                0.78,
            )
            luma_alvo = max(20.0, 0.299 * alvo_r + 0.587 * alvo_g + 0.114 * alvo_b)
            escala_luma = np.clip(luma / luma_alvo, 0.35, 1.8)
            nr = r + fator_cor * (alvo_r * escala_luma - r)
            ng = g + fator_cor * (alvo_g * escala_luma - g)
            nb = b + fator_cor * (alvo_b * escala_luma - b)

        novo_cor = np.stack([nr, ng, nb], axis=2).astype(np.float32)
        peso = np.clip(m_cab * (1.0 - m_prot), 0.0, 1.0)[:, :, None]
        blend_cor = np.where(ativo[:, :, None], np.clip(arr_trab + peso * (novo_cor - arr_trab), 0.0, 255.0), arr_trab)

        saida_np = realcar_fios_direcional(
            blend_cor,
            largura,
            altura,
            m_cab,
            m_brilho,
            m_prot,
            tensor_fios,
            def_fios,
            corr_contorno,
        )
        saida_np = np.asarray(saida_np, dtype=np.float32)
        saida_np = np.where(m_prot[:, :, None] >= 0.99, arr_orig, saida_np).astype(np.float32)

        operacoes.append(
            f"Processamento capilar direcional ({direcao_etaria}: tensor ângulo={ang_dom:.1f}°, coerência={coer_media:.2f}) em {pixels_processados} px preservando reflexos"
        )

        grade_saida: Any = saida_np if isinstance(grade, np.ndarray) else saida_np.tolist()
        if isinstance(grade, list):
            for y in range(altura):
                for x in range(largura):
                    if float(m_prot[y, x]) >= 0.99:
                        grade_saida[y][x] = grade[y][x]

        return {
            "grade_saida": grade_saida,
            "executado": pixels_processados > 0,
            "pixels_processados": pixels_processados,
            "coerencia_direcional_media": coer_media,
            "angulo_dominante_graus": ang_dom,
            "tempo_ms": round((time.perf_counter() - inicio) * 1000.0, 2),
            "operacoes": operacoes,
        }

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
                fator_prata = clamp_valor(
                    prateamento * (0.42 + 0.58 * mapa_energia[y][x]) * (1.0 - 0.65 * brilho_spec),
                    0.0,
                    0.78,
                )
                luma_gris = clamp_valor(luma * (1.0 + 0.30 * prateamento) + 16.0 * prateamento, 0.0, 232.0)
                nr = r + fator_prata * (luma_gris - r)
                ng = g + fator_prata * (luma_gris - g)
                nb = b + fator_prata * (luma_gris * 0.99 - b)
            else:
                max_c = max(r, g, b)
                min_c = min(r, g, b)
                saturacao = (max_c - min_c) / max(1.0, max_c)
                eh_grisalho = clamp_valor((1.0 - saturacao * 2.5) * clamp_valor((luma - 100.0) / 80.0, 0.0, 1.0), 0.0, 1.0)

                fator_cor = clamp_valor(
                    (intens_cor * 0.45 + reducao_brancos * eh_grisalho * 0.65) * (1.0 - 0.72 * brilho_spec),
                    0.0,
                    0.78,
                )

                escala_luma_alvo = max(0.35, min(1.8, luma / max(20.0, 0.299 * alvo_r + 0.587 * alvo_g + 0.114 * alvo_b)))
                cor_pig_r = alvo_r * escala_luma_alvo
                cor_pig_g = alvo_g * escala_luma_alvo
                cor_pig_b = alvo_b * escala_luma_alvo

                nr = r + fator_cor * (cor_pig_r - r)
                ng = g + fator_cor * (cor_pig_g - g)
                nb = b + fator_cor * (cor_pig_b - b)

            saida[y][x][0] = clamp_valor(r + peso * (nr - r), 0.0, 255.0)
            saida[y][x][1] = clamp_valor(g + peso * (ng - g), 0.0, 255.0)
            saida[y][x][2] = clamp_valor(b + peso * (nb - b), 0.0, 255.0)
            pixels_processados += 1

    if pixels_processados > 0 and (def_fios > 0.02 or corr_contorno > 0.02):
        saida = realcar_fios_direcional(
            saida,
            largura,
            altura,
            mapa_cabelo,
            mapa_brilho,
            mapa_protecao,
            tensor_fios,
            def_fios,
            corr_contorno,
        )

    operacoes.append(
        f"Processamento capilar direcional ({direcao_etaria}: tensor ângulo={ang_dom:.1f}°, coerência={coer_media:.2f}) em {pixels_processados} px preservando reflexos"
    )

    tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
    return {
        "grade_saida": saida,
        "executado": pixels_processados > 0,
        "pixels_processados": pixels_processados,
        "coerencia_direcional_media": coer_media,
        "angulo_dominante_graus": ang_dom,
        "tempo_ms": tempo_ms,
        "operacoes": operacoes,
    }
