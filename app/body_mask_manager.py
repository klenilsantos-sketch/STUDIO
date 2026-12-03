# ==============================================================================
# Nome do arquivo: body_mask_manager.py
# Caminho: /app/body_mask_manager.py
# Finalidade: Gerenciador da seleção corporal manual por polígono ilimitado,
#             juntas editáveis, pincel de partes, validação geométrica
#             (mínimo 3 pontos, não auto-intersectante, área > 1%),
#             rasterização com suavização de borda (0..12 px), sincronização
#             com GerenciadorMascaras/GerenciadorArticulacoes e persistência por
#             hash SHA-256 da fotografia em storage/body_selections/<hash>.json.
# O que ele controla:
#   - Estado do contorno poligonal (adicionar, inserir, mover, remover, desfazer/refazer)
#   - Validação de polígono (Shapely ou teste de interseção de segmentos 2D)
#   - Rasterização do polígono com feather (0..12 px, padrão 3 px)
#   - Persistência offline por SHA-256 da foto
#   - Sincronização bidirecional com GerenciadorMascaras e GerenciadorArticulacoes
# Quais partes utilizam:
#   - app/bridge_cli.py (salvar_mascara_corpo_manual, carregar_selecao_foto, salvar_juntas_manuais)
#   - engine/age_engine.py (aplicação da máscara final no processamento de idade)
# Bibliotecas utilizadas:
#   - copy, hashlib, importlib.util, json, math, os, re, time, typing
#   - numpy, cv2, shapely (opcionais com fallback real)
# ==============================================================================

import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from engine.skeleton_fusion import _derivar_ossos_oficiais_ativos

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

TEM_SHAPELY = importlib.util.find_spec("shapely") is not None

REGEX_HASH_FOTO = re.compile(r"^[a-fA-F0-9]{16,64}$")


def validar_hash_foto(hash_foto: str) -> str:
    """
    1. O que é essa função: Validador estrito do identificador SHA-256 da fotografia para impedir path traversal.
    2. Para que serve: Garantir que nomes de arquivos em storage/body_selections/ contenham apenas caracteres hexadecimais seguros.
    3. O que ela faz na imagem: Não toca nos pixels; valida e normaliza em minúsculas o hash hexadecimal.
    4. Quando é executada: Antes de qualquer leitura ou gravação em storage/body_selections/<hash>.json.
    5. Quais dados recebe: hash_foto (str).
    6. Quais dados devolve: String hexadecimal minúscula validada.
    7. Quais bibliotecas utiliza: re.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Comprimento (16 a 64) e conjunto [a-fA-F0-9].
    10. Quais restrições possui: Lança ValueError para qualquer caminho relativo, '..' ou caractere inválido.
    11. O que pode acontecer se for modificada: Remover esta validação abriria falha de segurança de escrita arbitrária de arquivos.
    """
    limpo = str(hash_foto or "").strip()
    if not REGEX_HASH_FOTO.match(limpo):
        raise ValueError("Hash da foto inválido: deve conter apenas 16 a 64 dígitos hexadecimais.")
    return limpo.lower()


def calcular_hash_foto(entrada: Any) -> str:
    """
    1. O que é essa função: Calculador determinístico de hash SHA-256 para bytes brutos ou arquivo de fotografia.
    2. Para que serve: Identificar de forma única cada fotografia para salvar e reaproveitar seleções corporais sem reprocessar.
    3. O que ela faz na imagem: Lê apenas os bytes do arquivo/buffer sem alterar a fotografia.
    4. Quando é executada: Ao importar uma foto ou salvar seleção manual.
    5. Quais dados recebe: Caminho de arquivo (str), bytes/bytearray ou objeto com método tobytes/getdata.
    6. Quais dados devolve: String SHA-256 hexadecimal de 64 caracteres.
    7. Quais bibliotecas utiliza: hashlib, os, typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Algoritmo SHA-256 padrão.
    10. Quais restrições possui: 100% offline.
    11. O que pode acontecer se for modificada: Mudar o algoritmo invalidaria seleções já salvas em storage/body_selections/.
    """
    h = hashlib.sha256()
    if isinstance(entrada, (bytes, bytearray)):
        h.update(entrada)
        return h.hexdigest()
    if isinstance(entrada, str) and os.path.isfile(entrada):
        with open(entrada, "rb") as arq:
            while True:
                bloco = arq.read(65536)
                if not bloco:
                    break
                h.update(bloco)
        return h.hexdigest()
    if hasattr(entrada, "tobytes"):
        h.update(entrada.tobytes())
        return h.hexdigest()
    h.update(json.dumps(entrada, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def _orientacao(p: Tuple[float, float], q: Tuple[float, float], r: Tuple[float, float]) -> int:
    """
    1. O que é essa função: Produto vetorial 2D para determinar orientação (colinear, horária ou anti-horária) de três pontos.
    2. Para que serve: Base exata do detector geométrico de auto-interseção de polígonos sem depender do Shapely.
    3. O que ela faz na imagem: Não toca nos pixels; calcula determinante 2D com tolerância numérica 1e-9.
    4. Quando é executada: Dentro de _segmentos_se_cruzam na validação de polígonos.
    5. Quais dados recebe: Três pontos (x, y) normalizados.
    6. Quais dados devolve: 0 (colinear), 1 (horário) ou 2 (anti-horário).
    7. Quais bibliotecas utiliza: typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Tolerância numérica 1e-9.
    10. Quais restrições possui: Somente geometria plana 2D.
    11. O que pode acontecer se for modificada: Tolerância inadequada pode causar falso positivo em vértices próximos.
    """
    val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
    if abs(val) < 1e-9:
        return 0
    return 1 if val > 0 else 2


def _segmentos_se_cruzam(
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    b1: Tuple[float, float],
    b2: Tuple[float, float],
) -> bool:
    """
    1. O que é essa função: Verificador exato de interseção entre dois segmentos fechados 2D [a1, a2] e [b1, b2].
    2. Para que serve: Impedir que o usuário salve polígonos em formato de laço/ampulheta que invalidam o preenchimento da máscara.
    3. O que ela faz na imagem: Não toca nos pixels; testa caixas envolventes e orientações dos extremos.
    4. Quando é executada: Na validação de polígono quando Shapely não está instalado.
    5. Quais dados recebe: Quatro tuplas (x, y) formando dois segmentos.
    6. Quais dados devolve: True se houver cruzamento, False caso contrário.
    7. Quais bibliotecas utiliza: typing.
    8. Quais outras funções chama: _orientacao.
    9. Quais parâmetros controla: Colinearidade e cruzamento estrito.
    10. Quais restrições possui: Arestas adjacentes no polígono não devem ser enviadas juntas pois compartilham vértice.
    11. O que pode acontecer se for modificada: Permitiria polígonos degenerados gerando falhas em fillPoly.
    """
    if max(a1[0], a2[0]) < min(b1[0], b2[0]) - 1e-9 or max(b1[0], b2[0]) < min(a1[0], a2[0]) - 1e-9:
        return False
    if max(a1[1], a2[1]) < min(b1[1], b2[1]) - 1e-9 or max(b1[1], b2[1]) < min(a1[1], a2[1]) - 1e-9:
        return False

    o1 = _orientacao(a1, a2, b1)
    o2 = _orientacao(a1, a2, b2)
    o3 = _orientacao(b1, b2, a1)
    o4 = _orientacao(b1, b2, a2)
    if o1 != o2 and o3 != o4:
        return True

    def _no_seg(p: Tuple[float, float], q: Tuple[float, float], r: Tuple[float, float]) -> bool:
        return min(p[0], r[0]) - 1e-9 <= q[0] <= max(p[0], r[0]) + 1e-9 and min(p[1], r[1]) - 1e-9 <= q[1] <= max(p[1], r[1]) + 1e-9

    if o1 == 0 and _no_seg(a1, b1, a2):
        return True
    if o2 == 0 and _no_seg(a1, b2, a2):
        return True
    if o3 == 0 and _no_seg(b1, a1, b2):
        return True
    if o4 == 0 and _no_seg(b1, a2, b2):
        return True
    return False


def area_poligono_normalizada(poligono: List[List[float]]) -> float:
    """
    1. O que é essa função: Calculador de área relativa [0..1] de polígono fechado pela fórmula do cadarço (Shoelace).
    2. Para que serve: Validar se o contorno corporal cobre mais de 1% (> 0.01) da área da fotografia.
    3. O que ela faz na imagem: Não toca nos pixels; soma áreas trapezoidais dos vértices normalizados.
    4. Quando é executada: Em validar_poligono antes de rasterizar ou salvar.
    5. Quais dados recebe: poligono como lista de pontos [[x, y], ...] em [0..1].
    6. Quais dados devolve: Área normalizada float >= 0.0.
    7. Quais bibliotecas utiliza: typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Área relativa da silhueta no quadro.
    10. Quais restrições possui: Polígonos com menos de 3 pontos possuem área 0.0.
    11. O que pode acontecer se for modificada: Aceitar contornos minúsculos geraria seleções vazias.
    """
    n = len(poligono)
    if n < 3:
        return 0.0
    soma = 0.0
    for i in range(n):
        x1, y1 = float(poligono[i][0]), float(poligono[i][1])
        x2, y2 = float(poligono[(i + 1) % n][0]), float(poligono[(i + 1) % n][1])
        soma += x1 * y2 - x2 * y1
    return abs(soma) * 0.5


def validar_poligono_selecao(poligono: List[List[float]]) -> Dict[str, Any]:
    """
    1. O que é essa função: Validador completo do polígono de contorno manual (mínimo 3 pontos, sem auto-interseção e área > 1%).
    2. Para que serve: Proteger a qualidade da seleção antes de rasterizar ou salvar no banco JSON por foto.
    3. O que ela faz na imagem: Não toca nos pixels; usa Shapely (se disponível) ou teste geométrico exato de cruzamento de arestas + área Shoelace.
    4. Quando é executada: No editor manual de contorno, em salvar_mascara_corpo_manual e antes de rasterizar.
    5. Quais dados recebe: poligono [[x, y], ...].
    6. Quais dados devolve: Dicionário com 'valido', 'motivos', 'area_relativa', 'auto_intersectante', 'total_pontos' e 'metodo_validacao'.
    7. Quais bibliotecas utiliza: typing e shapely (opcional).
    8. Quais outras funções chama: area_poligono_normalizada, _segmentos_se_cruzam.
    9. Quais parâmetros controla: Mínimo de 3 vértices e área mínima > 0.01 (1%).
    10. Quais restrições possui: Jamais aprova polígono auto-intersectante.
    11. O que pode acontecer se for modificada: Permitir contorno inválido corrompe a máscara final e o cálculo de área.
    """
    pts: List[Tuple[float, float]] = []
    for p in (poligono or []):
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            pts.append((max(0.0, min(1.0, float(p[0]))), max(0.0, min(1.0, float(p[1])))))

    motivos: List[str] = []
    n = len(pts)
    if n < 3:
        motivos.append("O contorno precisa ter pelo menos 3 pontos válidos.")
        return {
            "valido": False,
            "motivos": motivos,
            "area_relativa": 0.0,
            "auto_intersectante": False,
            "total_pontos": n,
            "metodo_validacao": "contagem_minima",
        }

    auto_intersectante = False
    metodo = "geometria_2d_exata"
    if TEM_SHAPELY:
        try:
            from shapely.geometry import Polygon  # type: ignore

            poly = Polygon(pts)
            auto_intersectante = not bool(poly.is_valid)
            area_rel = float(poly.area)
            metodo = "shapely_polygon_is_valid"
        except Exception:
            area_rel = area_poligono_normalizada([[p[0], p[1]] for p in pts])
    else:
        area_rel = area_poligono_normalizada([[p[0], p[1]] for p in pts])
        for i in range(n):
            a1 = pts[i]
            a2 = pts[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                b1 = pts[j]
                b2 = pts[(j + 1) % n]
                if _segmentos_se_cruzam(a1, a2, b1, b2):
                    auto_intersectante = True
                    break
            if auto_intersectante:
                break

    if auto_intersectante:
        motivos.append("O contorno possui arestas que se cruzam (auto-interseção). Ajuste os pontos para formar um contorno simples.")
    if area_rel <= 0.01:
        motivos.append(f"A área selecionada ({area_rel * 100.0:.2f}%) é muito pequena; precisa ser maior que 1% da fotografia.")

    return {
        "valido": len(motivos) == 0,
        "motivos": motivos,
        "area_relativa": round(area_rel, 5),
        "auto_intersectante": auto_intersectante,
        "total_pontos": n,
        "metodo_validacao": metodo,
    }


def rasterizar_poligono_para_mascara(
    poligono: List[List[float]],
    largura: int,
    altura: int,
    suavizacao_borda_px: int = 3,
) -> Any:
    """
    1. O que é essa função: Rasterizador de polígono normalizado para máscara float [0..1] com suavização configurável de bordas (0..12 px).
    2. Para que serve: Converter os vértices editados pelo usuário em máscara pixel-a-pixel exata para o motor de idade.
    3. O que ela faz na imagem: Não toca nos pixels RGB; preenche o polígono com cv2.fillPoly (ou scanline Python puro) e aplica desfoque Gaussiano controlado.
    4. Quando é executada: Ao salvar contorno manual ou aplicar seleção no motor engine/age_engine.py.
    5. Quais dados recebe: poligono [[x, y], ...], largura, altura e suavizacao_borda_px (0..12, padrão 3).
    6. Quais dados devolve: Matriz 2D [0..1] com dimensões (altura, largura).
    7. Quais bibliotecas utiliza: math, typing, numpy (opcional), cv2 (opcional).
    8. Quais outras funções chama: validar_poligono_selecao.
    9. Quais parâmetros controla: Largura de suavização de borda (feather) entre 0 e 12 pixels.
    10. Quais restrições possui: Lança ValueError se o polígono for inválido (ex.: < 3 pontos ou auto-intersectante).
    11. O que pode acontecer se for modificada: Sem clamp no feather, bordas excessivamente borradas vazariam para o fundo.
    """
    val = validar_poligono_selecao(poligono)
    if not val["valido"]:
        raise ValueError(" ".join(val["motivos"]))

    w = max(4, int(largura))
    h = max(4, int(altura))
    feather = max(0, min(12, int(suavizacao_borda_px)))

    if TEM_NUMPY and np is not None:
        pts_px = np.array(
            [[int(round(max(0.0, min(1.0, float(p[0]))) * (w - 1))), int(round(max(0.0, min(1.0, float(p[1]))) * (h - 1)))] for p in poligono],
            dtype=np.int32,
        )
        if TEM_OPENCV and cv2 is not None:
            canvas = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(canvas, [pts_px], 255)
            mask = canvas.astype(np.float32) / 255.0
            if feather > 0:
                k = max(3, (feather * 2) + 1)
                mask = cv2.GaussianBlur(mask, (k, k), sigmaX=max(0.5, feather * 0.5))
            return np.clip(mask, 0.0, 1.0).astype(np.float32)

        # Fallback NumPy scanline
        mask_np = np.zeros((h, w), dtype=np.float32)
        pts_list = pts_px.tolist()
        n = len(pts_list)
        for y in range(h):
            xs_inter: List[float] = []
            for i in range(n):
                x1, y1 = pts_list[i]
                x2, y2 = pts_list[(i + 1) % n]
                if (y1 <= y < y2) or (y2 <= y < y1):
                    xs_inter.append(x1 + (y - y1) * (x2 - x1) / float(y2 - y1))
            xs_inter.sort()
            for k in range(0, len(xs_inter) - 1, 2):
                x_ini = max(0, int(math.ceil(xs_inter[k])))
                x_fim = min(w - 1, int(math.floor(xs_inter[k + 1])))
                if x_fim >= x_ini:
                    mask_np[y, x_ini : x_fim + 1] = 1.0
        return mask_np

    # Fallback Python puro (scanline + suavização leve)
    pts_p = [(max(0.0, min(1.0, float(p[0]))) * (w - 1), max(0.0, min(1.0, float(p[1]))) * (h - 1)) for p in poligono]
    n_p = len(pts_p)
    grade = [[0.0] * w for _ in range(h)]
    for y in range(h):
        xs_i: List[float] = []
        for i in range(n_p):
            x1, y1 = pts_p[i]
            x2, y2 = pts_p[(i + 1) % n_p]
            if (y1 <= y < y2) or (y2 <= y < y1):
                xs_i.append(x1 + (y - y1) * (x2 - x1) / float(y2 - y1))
        xs_i.sort()
        for k in range(0, len(xs_i) - 1, 2):
            x0 = max(0, int(math.ceil(xs_i[k])))
            x1 = min(w - 1, int(math.floor(xs_i[k + 1])))
            for x in range(x0, x1 + 1):
                grade[y][x] = 1.0

    if feather <= 0:
        return grade

    r = min(3, max(1, feather // 2))
    suave = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            soma = 0.0
            cnt = 0
            for dy in range(-r, r + 1):
                ny = y + dy
                if 0 <= ny < h:
                    for dx in range(-r, r + 1):
                        nx = x + dx
                        if 0 <= nx < w:
                            soma += grade[ny][nx]
                            cnt += 1
            suave[y][x] = round(soma / float(max(1, cnt)), 4)
    return suave


def salvar_selecao_foto(
    hash_foto: str,
    dados: Dict[str, Any],
    raiz_projeto: Optional[str] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Persistência em disco da seleção corporal completa associada ao hash SHA-256 da fotografia.
    2. Para que serve: Guardar contorno, suavização de borda, juntas e atribuição de partes para reutilização imediata ao reabrir a foto ou mudar a idade.
    3. O que ela faz na imagem: Não modifica a fotografia nem armazena pixels da pessoa; salva apenas geometria e metadados JSON em storage/body_selections/<hash>.json.
    4. Quando é executada: Ao concluir/salvar edição no BodyMaskEditor ou via PUT /api/body-selection/manual.
    5. Quais dados recebe: hash_foto (hex), dados (dicionário da seleção) e raiz_projeto opcional.
    6. Quais dados devolve: Dicionário salvo com caminho relativo seguro e timestamp.
    7. Quais bibliotecas utiliza: json, os, time, typing.
    8. Quais outras funções chama: validar_hash_foto, validar_poligono_selecao.
    9. Quais parâmetros controla: Pasta storage/body_selections/ e validação opcional do polígono.
    10. Quais restrições possui: Bloqueia path traversal via validar_hash_foto e não salva polígono inválido quando informado.
    11. O que pode acontecer se for modificada: Sem persistência por hash, o usuário perderia ajustes manuais ao trocar a idade.
    """
    hash_ok = validar_hash_foto(hash_foto)
    raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pasta = os.path.join(raiz, "storage", "body_selections")
    os.makedirs(pasta, exist_ok=True)
    destino = os.path.join(pasta, f"{hash_ok}.json")

    poligono = dados.get("contorno_poligono")
    if poligono is not None:
        val = validar_poligono_selecao(poligono)
        if not val["valido"]:
            raise ValueError(" ".join(val["motivos"]))

    registro = {
        "hash_foto": hash_ok,
        "atualizado_em": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "resolucao_original": dados.get("resolucao_original"),
        "suavizacao_borda_px": max(0, min(12, int(dados.get("suavizacao_borda_px", 3)))),
        "contorno_poligono": poligono or [],
        "articulacoes": dados.get("articulacoes") or [],
        "ossos_ativos": dados.get("ossos_ativos") or [],
        "vista_costas": bool(dados.get("vista_costas", False)),
        "partes_resumo": dados.get("partes_resumo") or {},
        "partes_tracos": dados.get("partes_tracos") or [],
        "origem": str(dados.get("origem", "manual")),
        "confianca_selecao": float(dados.get("confianca_selecao", 1.0)),
    }

    tmp = destino + ".tmp"
    with open(tmp, "w", encoding="utf-8") as arq:
        json.dump(registro, arq, ensure_ascii=False, indent=2)
    os.replace(tmp, destino)

    return {
        "salvo": True,
        "hash_foto": hash_ok,
        "caminho_relativo": f"storage/body_selections/{hash_ok}.json",
        "selecao": registro,
    }


def carregar_selecao_foto(
    hash_foto: str,
    raiz_projeto: Optional[str] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Leitor de seleção corporal salva anteriormente para uma fotografia identificada por seu hash SHA-256.
    2. Para que serve: Reabrir instantaneamente contorno, juntas e partes sem reexecutar detecção automática.
    3. O que ela faz na imagem: Não toca na foto; lê storage/body_selections/<hash>.json se existir.
    4. Quando é executada: Ao importar uma foto no estúdio (GET /api/body-selection/:hash) ou durante processamento de idade em cache.
    5. Quais dados recebe: hash_foto (hex) e raiz_projeto opcional.
    6. Quais dados devolve: Dicionário com 'encontrado' (bool) e 'selecao' (dict ou None).
    7. Quais bibliotecas utiliza: json, os, typing.
    8. Quais outras funções chama: validar_hash_foto.
    9. Quais parâmetros controla: Pasta storage/body_selections/.
    10. Quais restrições possui: Valida hash antes de acessar disco.
    11. O que pode acontecer se for modificada: Retornar caminho errado impede reaproveitamento automático entre gerações.
    """
    hash_ok = validar_hash_foto(hash_foto)
    raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    alvo = os.path.join(raiz, "storage", "body_selections", f"{hash_ok}.json")
    if not os.path.isfile(alvo):
        return {"encontrado": False, "hash_foto": hash_ok, "selecao": None}

    with open(alvo, "r", encoding="utf-8") as arq:
        dados = json.load(arq)
    return {"encontrado": True, "hash_foto": hash_ok, "selecao": dados}


class GerenciadorSelecaoCorpo:
    """
    Controlador interativo de contorno poligonal (pontos ilimitados), juntas manuais,
    pilha Desfazer/Refazer ilimitada e sincronização com GerenciadorMascaras/GerenciadorArticulacoes.
    """

    def __init__(self, poligono_inicial: Optional[List[List[float]]] = None, suavizacao_borda_px: int = 3) -> None:
        """
        1. O que é essa função: Inicializador do estado de edição manual do contorno e juntas corporais.
        2. Para que serve: Preparar pilhas ilimitadas de desfazer/refazer e geometria inicial carregada da Camada E.
        3. O que ela faz na imagem: Não modifica pixels; armazena vértices normalizados e parâmetro de feather.
        4. Quando é executada: Ao abrir o editor de seleção corporal ou manipular contorno via backend.
        5. Quais dados recebe: poligono_inicial opcional e suavizacao_borda_px (0..12).
        6. Quais dados devolve: Instância configurada de GerenciadorSelecaoCorpo.
        7. Quais bibliotecas utiliza: copy, typing.
        8. Quais outras funções chama: Nenhuma.
        9. Quais parâmetros controla: Lista de pontos, suavização de borda e pilhas de histórico.
        10. Quais restrições possui: Coordenadas são sempre limitadas em [0.0, 1.0].
        11. O que pode acontecer se for modificada: Limitar o número de vértices impediria contornos detalhados.
        """
        self.poligono: List[List[float]] = [
            [max(0.0, min(1.0, float(p[0]))), max(0.0, min(1.0, float(p[1])))]
            for p in (poligono_inicial or [])
            if isinstance(p, (list, tuple)) and len(p) >= 2
        ]
        self.suavizacao_borda_px: int = max(0, min(12, int(suavizacao_borda_px)))
        self.juntas: List[Dict[str, Any]] = []
        self.partes_tracos: List[Dict[str, Any]] = []
        self._pilha_desfazer: List[Dict[str, Any]] = []
        self._pilha_refazer: List[Dict[str, Any]] = []

    def _registrar_snapshot(self) -> None:
        """
        1. O que é essa função: Gravador interno de estado para pilha ilimitada de Desfazer/Refazer.
        2. Para que serve: Permitir reversão segura de qualquer adição, remoção ou movimentação de vértices e juntas.
        3. O que ela faz na imagem: Não toca nos pixels; clona polígono, juntas e traços de partes.
        4. Quando é executada: Antes de cada mutação geométrica no gerenciador.
        5. Quais dados recebe: Nenhum.
        6. Quais dados devolve: Nenhum.
        7. Quais bibliotecas utiliza: copy.
        8. Quais outras funções chama: Nenhuma.
        9. Quais parâmetros controla: Pilhas _pilha_desfazer e _pilha_refazer.
        10. Quais restrições possui: Sem limite artificial de pontos ou passos de desfazer.
        11. O que pode acontecer se for modificada: Esquecer de limpar _pilha_refazer gera histórico inconsistente.
        """
        self._pilha_desfazer.append(
            {
                "poligono": copy.deepcopy(self.poligono),
                "juntas": copy.deepcopy(self.juntas),
                "partes_tracos": copy.deepcopy(self.partes_tracos),
                "suavizacao_borda_px": self.suavizacao_borda_px,
            }
        )
        self._pilha_refazer.clear()

    def adicionar_ponto(self, x: float, y: float) -> List[List[float]]:
        """
        1. O que é essa função: Adicionador de novo vértice ao final do contorno poligonal sem limite máximo de pontos.
        2. Para que serve: Permitir ao usuário traçar manualmente qualquer pessoa ponto a ponto na tela.
        3. O que ela faz na imagem: Não toca nos pixels; acrescenta [x, y] normalizado e salva snapshot de desfazer.
        4. Quando é executada: A cada toque na foto no modo de contorno manual.
        5. Quais dados recebe: Coordenadas x e y normalizadas [0..1].
        6. Quais dados devolve: Lista atualizada do polígono.
        7. Quais bibliotecas utiliza: typing.
        8. Quais outras funções chama: _registrar_snapshot.
        9. Quais parâmetros controla: Lista self.poligono.
        10. Quais restrições possui: Limita x e y no intervalo [0.0, 1.0].
        11. O que pode acontecer se for modificada: Pode quebrar criação de pontos ilimitados.
        """
        self._registrar_snapshot()
        self.poligono.append([round(max(0.0, min(1.0, float(x))), 5), round(max(0.0, min(1.0, float(y))), 5)])
        return copy.deepcopy(self.poligono)

    def inserir_ponto_aresta(self, indice_aresta: int, x: float, y: float) -> List[List[float]]:
        """
        1. O que é essa função: Inserção de vértice intermediário sobre uma aresta existente do polígono.
        2. Para que serve: Permitir refinar curvas de ombros, cintura, mãos e cabelo após contorno inicial.
        3. O que ela faz na imagem: Não toca nos pixels; insere ponto na posição indice_aresta + 1.
        4. Quando é executada: Quando o usuário toca em uma aresta do polígono no editor.
        5. Quais dados recebe: indice_aresta (int), x (float), y (float).
        6. Quais dados devolve: Lista atualizada do polígono.
        7. Quais bibliotecas utiliza: typing.
        8. Quais outras funções chama: _registrar_snapshot.
        9. Quais parâmetros controla: Ordem dos vértices na lista self.poligono.
        10. Quais restrições possui: Índice fora do intervalo adiciona ao final com segurança.
        11. O que pode acontecer se for modificada: Inserir no índice errado cria zigue-zague auto-intersectante.
        """
        self._registrar_snapshot()
        pos = max(0, min(len(self.poligono), int(indice_aresta) + 1))
        self.poligono.insert(pos, [round(max(0.0, min(1.0, float(x))), 5), round(max(0.0, min(1.0, float(y))), 5)])
        return copy.deepcopy(self.poligono)

    def mover_ponto(self, indice: int, novo_x: float, novo_y: float) -> List[List[float]]:
        """
        1. O que é essa função: Reposicionador de vértice existente do contorno poligonal.
        2. Para que serve: Permitir ajuste fino por arraste com lupa de aumento no BodyMaskEditor.
        3. O que ela faz na imagem: Não toca nos pixels; atualiza coordenada do vértice no índice informado.
        4. Quando é executada: Ao soltar um vértice arrastado.
        5. Quais dados recebe: indice (int), novo_x e novo_y normalizados.
        6. Quais dados devolve: Lista atualizada do polígono.
        7. Quais bibliotecas utiliza: typing.
        8. Quais outras funções chama: _registrar_snapshot.
        9. Quais parâmetros controla: Posição [x, y] do vértice selecionado.
        10. Quais restrições possui: Lança IndexError se índice for inválido.
        11. O que pode acontecer se for modificada: Movimento sem snapshot impossibilita Desfazer.
        """
        if indice < 0 or indice >= len(self.poligono):
            raise IndexError(f"Índice de vértice inválido: {indice}")
        self._registrar_snapshot()
        self.poligono[indice] = [round(max(0.0, min(1.0, float(novo_x))), 5), round(max(0.0, min(1.0, float(novo_y))), 5)]
        return copy.deepcopy(self.poligono)

    def remover_ponto(self, indice: int) -> List[List[float]]:
        """
        1. O que é essa função: Removedor de vértice selecionado do contorno poligonal.
        2. Para que serve: Excluir pontos redundantes ou errados durante o ajuste manual.
        3. O que ela faz na imagem: Não toca nos pixels; remove o vértice do polígono mantendo histórico de desfazer.
        4. Quando é executada: Ao clicar em remover ponto selecionado.
        5. Quais dados recebe: indice (int).
        6. Quais dados devolve: Lista atualizada do polígono.
        7. Quais bibliotecas utiliza: typing.
        8. Quais outras funções chama: _registrar_snapshot.
        9. Quais parâmetros controla: Comprimento da lista self.poligono.
        10. Quais restrições possui: Lança IndexError se índice for inválido.
        11. O que pode acontecer se for modificada: Sem snapshot de desfazer, remoção acidental seria permanente.
        """
        if indice < 0 or indice >= len(self.poligono):
            raise IndexError(f"Índice de vértice inválido: {indice}")
        self._registrar_snapshot()
        self.poligono.pop(indice)
        return copy.deepcopy(self.poligono)

    def desfazer(self) -> bool:
        """
        1. O que é essa função: Restaura o estado imediatamente anterior da pilha ilimitada de edição manual.
        2. Para que serve: Permitir corrigir qualquer alteração de polígono, junta ou suavização.
        3. O que ela faz na imagem: Não toca nos pixels; troca o snapshot atual para a pilha de refazer.
        4. Quando é executada: Ao pressionar Desfazer no editor manual.
        5. Quais dados recebe: Nenhum.
        6. Quais dados devolve: True se desfez, False se a pilha estava vazia.
        7. Quais bibliotecas utiliza: copy.
        8. Quais outras funções chama: Nenhuma.
        9. Quais parâmetros controla: _pilha_desfazer e _pilha_refazer.
        10. Quais restrições possui: Preserva histórico completo da sessão.
        11. O que pode acontecer se for modificada: Pode quebrar fluxo de edição não destrutivo.
        """
        if not self._pilha_desfazer:
            return False
        self._pilha_refazer.append(
            {
                "poligono": copy.deepcopy(self.poligono),
                "juntas": copy.deepcopy(self.juntas),
                "partes_tracos": copy.deepcopy(self.partes_tracos),
                "suavizacao_borda_px": self.suavizacao_borda_px,
            }
        )
        ant = self._pilha_desfazer.pop()
        self.poligono = ant["poligono"]
        self.juntas = ant["juntas"]
        self.partes_tracos = ant["partes_tracos"]
        self.suavizacao_borda_px = ant["suavizacao_borda_px"]
        return True

    def refazer(self) -> bool:
        """
        1. O que é essa função: Reaplica um estado previamente desfeito na edição manual do contorno.
        2. Para que serve: Alternar facilmente entre duas versões de ajuste do polígono.
        3. O que ela faz na imagem: Não toca nos pixels; move snapshot de _pilha_refazer de volta para o estado ativo.
        4. Quando é executada: Ao pressionar Refazer no editor manual.
        5. Quais dados recebe: Nenhum.
        6. Quais dados devolve: True se refez, False se não havia estado para refazer.
        7. Quais bibliotecas utiliza: copy.
        8. Quais outras funções chama: Nenhuma.
        9. Quais parâmetros controla: _pilha_desfazer e _pilha_refazer.
        10. Quais restrições possui: Opera de forma simétrica com desfazer().
        11. O que pode acontecer se for modificada: Pode descartar edições válidas ao refazer.
        """
        if not self._pilha_refazer:
            return False
        self._pilha_desfazer.append(
            {
                "poligono": copy.deepcopy(self.poligono),
                "juntas": copy.deepcopy(self.juntas),
                "partes_tracos": copy.deepcopy(self.partes_tracos),
                "suavizacao_borda_px": self.suavizacao_borda_px,
            }
        )
        prox = self._pilha_refazer.pop()
        self.poligono = prox["poligono"]
        self.juntas = prox["juntas"]
        self.partes_tracos = prox["partes_tracos"]
        self.suavizacao_borda_px = prox["suavizacao_borda_px"]
        return True

    def validar(self) -> Dict[str, Any]:
        """
        1. O que é essa função: Atalho de instância que valida o polígono atual usando validar_poligono_selecao.
        2. Para que serve: Verificar prontidão do contorno antes de salvar ou rasterizar.
        3. O que ela faz na imagem: Não toca nos pixels; delega checagem geométrica e de área mínima (> 1%).
        4. Quando é executada: Antes de concluir etapa 1 do editor ou exportar para o motor.
        5. Quais dados recebe: Nenhum.
        6. Quais dados devolve: Dicionário de validação completo.
        7. Quais bibliotecas utiliza: typing.
        8. Quais outras funções chama: validar_poligono_selecao.
        9. Quais parâmetros controla: Validade do contorno self.poligono.
        10. Quais restrições possui: Mesmas restrições de validar_poligono_selecao.
        11. O que pode acontecer se for modificada: Pode deixar passar contornos inválidos para o motor.
        """
        return validar_poligono_selecao(self.poligono)

    def sincronizar_com_gerenciadores(
        self,
        gerenciador_mascaras: Any = None,
        gerenciador_articulacoes: Any = None,
        juntas_atualizadas: Optional[List[Dict[str, Any]]] = None,
        partes_resumo: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        1. O que é essa função: Sincronizador da seleção manual com GerenciadorMascaras e GerenciadorArticulacoes existentes.
        2. Para que serve: Alimentar os módulos oficiais sem substituí-los, preservando exportar_para_motor() e bloqueios existentes.
        3. O que ela faz na imagem: Não toca nos pixels; atualiza mascara_corporal/partes não bloqueadas e juntas visíveis/excluídas.
        4. Quando é executada: Ao concluir edição manual ou carregar seleção salva para a foto.
        5. Quais dados recebe: instâncias opcionais de gerenciador_mascaras e gerenciador_articulacoes, juntas_atualizadas e partes_resumo.
        6. Quais dados devolve: Dicionário com 'mascaras_motor', 'articulacoes_motor' e 'ossos_ativos'.
        7. Quais bibliotecas utiliza: typing, engine.skeleton_fusion.
        8. Quais outras funções chama: validar_poligono_selecao, _derivar_ossos_oficiais_ativos.
        9. Quais parâmetros controla: Visibilidade/exclusão de juntas e ativação da mascara_corporal e caixas de partes.
        10. Quais restrições possui: Jamais sobrescreve máscaras ou articulações com bloqueado=True.
        11. O que pode acontecer se for modificada: Sobrescrever bloqueios ou quebrar exportar_para_motor() afeta todo o motor etário.
        """
        if juntas_atualizadas is not None:
            self.juntas = copy.deepcopy(juntas_atualizadas)

        juntas_mapa: Dict[str, Dict[str, Any]] = {}
        for j in self.juntas:
            if not isinstance(j, dict) or not j.get("id_ponto"):
                continue
            jid = str(j["id_ponto"])
            visivel = bool(j.get("visivel", not j.get("excluido", False)))
            j_norm = {
                **j,
                "visivel": visivel,
                "excluido": not visivel,
            }
            juntas_mapa[jid] = j_norm

            if gerenciador_articulacoes is not None:
                if jid not in gerenciador_articulacoes.pontos:
                    gerenciador_articulacoes.criar_ponto(
                        id_ponto=jid,
                        nome_exibicao=str(j.get("nome_exibicao", jid)),
                        x=float(j.get("x", 0.5)),
                        y=float(j.get("y", 0.5)),
                        lado=str(j.get("lado", "centro")),
                        regiao_associada=str(j.get("regiao_associada", jid)),
                    )
                ponto_atual = gerenciador_articulacoes.pontos[jid]
                if not ponto_atual.bloqueado:
                    if not visivel:
                        gerenciador_articulacoes.excluir_ponto(jid)
                    else:
                        gerenciador_articulacoes.reposicionar_ponto(jid, float(j.get("x", 0.5)), float(j.get("y", 0.5)))

        ossos_ativos = _derivar_ossos_oficiais_ativos(juntas_mapa)

        if gerenciador_mascaras is not None and self.poligono:
            val = self.validar()
            if val["valido"]:
                xs = [float(p[0]) for p in self.poligono]
                ys = [float(p[1]) for p in self.poligono]
                if "mascara_corporal" in gerenciador_mascaras.mascaras:
                    mc = gerenciador_mascaras.mascaras["mascara_corporal"]
                    if not mc.bloqueada:
                        mc.ativa = True
                        mc.concluida = True
                        mc.centro_x = round((min(xs) + max(xs)) * 0.5, 4)
                        mc.centro_y = round((min(ys) + max(ys)) * 0.5, 4)
                        mc.raio_x = round(max(0.04, (max(xs) - min(xs)) * 0.5), 4)
                        mc.raio_y = round(max(0.06, (max(ys) - min(ys)) * 0.5), 4)
                        mc.suavizacao_borda = round(max(0.0, min(1.0, self.suavizacao_borda_px / 12.0)), 3)

                for rid, resumo in (partes_resumo or {}).items():
                    if rid in gerenciador_mascaras.mascaras:
                        m_reg = gerenciador_mascaras.mascaras[rid]
                        if not m_reg.bloqueada and isinstance(resumo, dict) and "caixa_norm" in resumo:
                            cx_n = resumo["caixa_norm"]
                            m_reg.ativa = True
                            m_reg.centro_x = round((float(cx_n["x_min"]) + float(cx_n["x_max"])) * 0.5, 4)
                            m_reg.centro_y = round((float(cx_n["y_min"]) + float(cx_n["y_max"])) * 0.5, 4)
                            m_reg.raio_x = round(max(0.03, (float(cx_n["x_max"]) - float(cx_n["x_min"])) * 0.5), 4)
                            m_reg.raio_y = round(max(0.03, (float(cx_n["y_max"]) - float(cx_n["y_min"])) * 0.5), 4)

        return {
            "mascaras_motor": gerenciador_mascaras.exportar_para_motor() if gerenciador_mascaras is not None else [],
            "articulacoes_motor": gerenciador_articulacoes.exportar_para_motor() if gerenciador_articulacoes is not None else list(juntas_mapa.values()),
            "ossos_ativos": ossos_ativos,
        }
