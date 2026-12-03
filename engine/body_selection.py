# ==============================================================================
# Nome do arquivo: body_selection.py
# Caminho: /engine/body_selection.py
# Finalidade: Orquestrador completo do pipeline automático de seleção corporal
#             offline em CPU (Camadas A a G): pré-processamento EXIF + CLAHE,
#             candidatos pessoa/fundo (B1 MediaPipe, B2 Multiclass TFLite,
#             B3 rembg/U2Net ONNX, B4 fallback geométrico), fusão ponderada,
#             refinamento de borda (GrabCut + PyMatting/GuidedFilter), limpeza
#             morfológica e polígono simplificado, esqueleto unificado (Camada F),
#             atribuição pixel -> osso (Camada G), métricas de confiança e
#             relatório técnico honesto com perfilamento de tempo e RAM.
# O que ele controla:
#   - Estrutura ResultadoSelecao e função selecionar_corpo_automatico
#   - Respeito ao perfil_cpu_android ativo e liberação de buffers entre camadas
#   - Métricas de confiança (coerência juntas, solidez, borda cortada, concordância)
#   - Recusa honesta (< 0.3) e alerta de revisão manual (< 0.6)
# Quais partes utilizam:
#   - app/bridge_cli.py (selecionar_corpo_automatico, testar_selecao_corpo)
#   - app/body_mask_manager.py
#   - engine/age_engine.py (isolamento corporal garantido)
# Bibliotecas utilizadas:
#   - dataclasses, gc, importlib.util, math, os, subprocess, time, tracemalloc, typing
#   - numpy, cv2, PIL, scipy, mediapipe (opcionais com fallback real)
# ==============================================================================

from dataclasses import dataclass, field
import gc
import importlib.util
import math
import os
import subprocess
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Tuple

from engine.age_model import (
    configurar_threads_cpu_android,
    liberar_buffers_cpu,
    obter_perfil_cpu_android,
)
from engine.local_ai_bridge import executar_segmentacao_multiclasse_tflite, inspecionar_capacidade_ia_local
from engine.matting_refine import (
    executar_rembg_u2net_cpu,
    gerar_trimap_selecao,
    refinar_alfa_matte,
    refinar_borda_grabcut,
)
from engine.skeleton_fusion import atribuir_pixels_a_ossos, executar_camada_f_esqueleto
from engine.vision_mediapipe import detectar_anatomia_local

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
    from PIL import Image, ImageOps  # type: ignore
    TEM_PILLOW = True
except ImportError:
    Image = None  # type: ignore
    ImageOps = None  # type: ignore
    TEM_PILLOW = False

try:
    from scipy import ndimage as scipy_ndimage  # type: ignore
    TEM_SCIPY = True
except ImportError:
    scipy_ndimage = None  # type: ignore
    TEM_SCIPY = False


@dataclass
class ResultadoSelecao:
    """
    Resultado completo do pipeline automático de seleção corporal (Camadas A..G).
    """

    sucesso: bool
    recusada: bool
    motivo_recusa: str
    alerta_revisao_manual: bool
    confianca_selecao: float
    metricas_confianca: Dict[str, Any]
    resolucao_original: List[int]
    resolucao_trabalho: List[int]
    mascara_final: Any
    contorno_poligono: List[List[float]]
    contorno_poligono_px: List[List[int]]
    caixa_corpo: Dict[str, Any]
    pessoas_detectadas: int
    pessoa_escolhida_idx: int
    articulacoes: List[Dict[str, Any]]
    ossos_ativos: List[Dict[str, Any]]
    vista_costas: bool
    mapas_partes: Dict[str, Any]
    partes_resumo: Dict[str, Any]
    candidatos: List[Dict[str, Any]] = field(default_factory=list)
    relatorio: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, incluir_matrizes: bool = False) -> Dict[str, Any]:
        """
        1. O que é essa função: Serializador JSON seguro da estrutura ResultadoSelecao.
        2. Para que serve: Enviar o resultado do pipeline via bridge_cli.py e API HTTP sem serializar matrizes pesadas por padrão.
        3. O que ela faz na imagem: Não toca nos pixels; converte campos para tipos JSON nativos.
        4. Quando é executada: Ao responder requisições de seleção corporal automática.
        5. Quais dados recebe: Flag incluir_matrizes (bool).
        6. Quais dados devolve: Dicionário serializável em JSON.
        7. Quais bibliotecas utiliza: typing.
        8. Quais outras funções chama: Nenhuma.
        9. Quais parâmetros controla: Inclusão opcional das matrizes densas.
        10. Quais restrições possui: Matrizes grandes devem ficar em memória Python ou comprimidas quando não solicitadas.
        11. O que pode acontecer se for modificada: Serializar matrizes 4K em JSON pode travar a resposta HTTP.
        """
        dados: Dict[str, Any] = {
            "sucesso": self.sucesso,
            "recusada": self.recusada,
            "motivo_recusa": self.motivo_recusa,
            "alerta_revisao_manual": self.alerta_revisao_manual,
            "confianca_selecao": round(float(self.confianca_selecao), 4),
            "metricas_confianca": self.metricas_confianca,
            "resolucao_original": list(self.resolucao_original),
            "resolucao_trabalho": list(self.resolucao_trabalho),
            "contorno_poligono": self.contorno_poligono,
            "contorno_poligono_px": self.contorno_poligono_px,
            "caixa_corpo": self.caixa_corpo,
            "pessoas_detectadas": int(self.pessoas_detectadas),
            "pessoa_escolhida_idx": int(self.pessoa_escolhida_idx),
            "articulacoes": self.articulacoes,
            "ossos_ativos": self.ossos_ativos,
            "vista_costas": bool(self.vista_costas),
            "partes_resumo": self.partes_resumo,
            "candidatos": self.candidatos,
            "relatorio": self.relatorio,
        }
        if incluir_matrizes:
            dados["mascara_final"] = (
                self.mascara_final.tolist()
                if hasattr(self.mascara_final, "tolist")
                else self.mascara_final
            )
            dados["mapas_partes"] = {
                k: (v.tolist() if hasattr(v, "tolist") else v)
                for k, v in (self.mapas_partes or {}).items()
            }
        return dados


def _abrir_rgb_uint8_original(imagem: Any) -> Tuple[Any, int, int, str]:
    """
    1. O que é essa função: Carregador da Camada A com correção EXIF e conversão para RGB uint8 mantendo a foto original intacta.
    2. Para que serve: Unificar entradas PIL, caminho de arquivo, NumPy ndarray ou lista 3D RGB.
    3. O que ela faz na imagem: Lê e rotaciona conforme EXIF (sem sobrescrever disco); retorna matriz RGB original + largura e altura originais.
    4. Quando é executada: Passo 1 da Camada A em selecionar_corpo_automatico.
    5. Quais dados recebe: imagem (str caminho, PIL.Image, np.ndarray ou lista RGB).
    6. Quais dados devolve: (rgb_original, largura_orig, altura_orig, metodo_leitura).
    7. Quais bibliotecas utiliza: os, subprocess (fallback local sem shell se PIL/cv2 faltarem), PIL, cv2, numpy.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Correção de orientação EXIF e formato RGB 3 canais.
    10. Quais restrições possui: 100% offline; jamais baixa arquivos externos.
    11. O que pode acontecer se for modificada: Ignorar EXIF faz fotos de celular aparecerem rotacionadas 90 graus.
    """
    if isinstance(imagem, str) and os.path.isfile(imagem):
        if TEM_PILLOW and Image is not None and ImageOps is not None:
            with Image.open(imagem) as img_p:
                corr = ImageOps.exif_transpose(img_p).convert("RGB")
                w, h = corr.size
                if TEM_NUMPY and np is not None:
                    return np.array(corr, dtype=np.uint8), w, h, "pillow_exif_transpose"
                px = list(corr.getdata())
                grade = [[list(px[y * w + x][:3]) for x in range(w)] for y in range(h)]
                return grade, w, h, "pillow_exif_lista"

        if TEM_OPENCV and cv2 is not None and TEM_NUMPY and np is not None:
            bgr = cv2.imread(imagem, cv2.IMREAD_COLOR)
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                return rgb, int(rgb.shape[1]), int(rgb.shape[0]), "opencv_imread"

        # Fallback local via ImageMagick 'convert' quando PIL e OpenCV não estão instalados
        try:
            proc_id = subprocess.run(
                ["identify", "-auto-orient", "-format", "%w %h", imagem],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            w_orig, h_orig = 256, 256
            if proc_id.returncode == 0 and proc_id.stdout.strip():
                partes = proc_id.stdout.strip().split()
                if len(partes) >= 2:
                    w_orig = max(1, int(partes[0]))
                    h_orig = max(1, int(partes[1]))

            # Lê em escala reduzida de trabalho quando Python puro opera sem NumPy
            lado_dec = min(max(w_orig, h_orig), 96)
            proc_ppm = subprocess.run(
                ["convert", imagem, "-auto-orient", "-resize", f"{lado_dec}x{lado_dec}", "-depth", "8", "ppm:-"],
                capture_output=True,
                timeout=12,
                check=False,
            )
            if proc_ppm.returncode == 0 and proc_ppm.stdout.startswith(b"P6"):
                dados = proc_ppm.stdout
                idx = 2
                tokens: List[bytes] = []
                while len(tokens) < 3 and idx < len(dados):
                    while idx < len(dados) and dados[idx] in (9, 10, 13, 32):
                        idx += 1
                    if idx < len(dados) and dados[idx] == ord("#"):
                        while idx < len(dados) and dados[idx] != 10:
                            idx += 1
                        continue
                    ini = idx
                    while idx < len(dados) and dados[idx] not in (9, 10, 13, 32):
                        idx += 1
                    tokens.append(dados[ini:idx])
                if len(tokens) == 3:
                    idx += 1  # pula exatamente 1 byte de espaço após maxval
                    w_d, h_d = int(tokens[0]), int(tokens[1])
                    corpo = dados[idx : idx + w_d * h_d * 3]
                    if len(corpo) == w_d * h_d * 3:
                        grade_d: List[List[List[int]]] = []
                        pos = 0
                        for _ in range(h_d):
                            linha: List[List[int]] = []
                            for _ in range(w_d):
                                linha.append([corpo[pos], corpo[pos + 1], corpo[pos + 2]])
                                pos += 3
                            grade_d.append(linha)
                        return grade_d, w_orig, h_orig, "convert_ppm_fallback"
        except Exception:
            pass

    if TEM_PILLOW and hasattr(imagem, "mode") and hasattr(imagem, "size"):
        corr = ImageOps.exif_transpose(imagem).convert("RGB") if ImageOps is not None else imagem.convert("RGB")
        w, h = corr.size
        if TEM_NUMPY and np is not None:
            return np.array(corr, dtype=np.uint8), w, h, "pillow_obj"
        px = list(corr.getdata())
        grade = [[list(px[y * w + x][:3]) for x in range(w)] for y in range(h)]
        return grade, w, h, "pillow_obj_lista"

    if TEM_NUMPY and np is not None and hasattr(imagem, "shape"):
        arr = np.asarray(imagem)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        arr_u8 = np.clip(arr[:, :, :3], 0, 255).astype(np.uint8)
        return arr_u8, int(arr_u8.shape[1]), int(arr_u8.shape[0]), "numpy_array"

    if isinstance(imagem, list) and len(imagem) > 0 and isinstance(imagem[0], list):
        h_l = len(imagem)
        w_l = len(imagem[0]) if h_l > 0 else 1
        return imagem, w_l, h_l, "lista_python"

    raise ValueError("Entrada de imagem inválida ou não suportada na Camada A.")


def _redimensionar_rgb_area(rgb: Any, max_lado: int) -> Tuple[Any, int, int]:
    """
    1. O que é essa função: Redimensionador proporcional da Camada A para o lado máximo de trabalho do perfil CPU usando INTER_AREA.
    2. Para que serve: Limitar memória e tempo em smartphones Android mantendo proporção exata da fotografia.
    3. O que ela faz na imagem: Cria cópia reduzida caso max(w, h) > max_lado; nunca altera a matriz original.
    4. Quando é executada: Passo 2 da Camada A.
    5. Quais dados recebe: rgb (ndarray ou lista) e max_lado (int).
    6. Quais dados devolve: (rgb_trabalho, largura_trab, altura_trab).
    7. Quais bibliotecas utiliza: numpy, cv2, typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: max_lado_trabalho_px vindo do perfil_cpu_android.
    10. Quais restrições possui: Garante largura e altura mínimas de 16 px.
    11. O que pode acontecer se for modificada: Usar vizinho mais próximo na redução gera aliasing nas bordas finas.
    """
    if TEM_NUMPY and np is not None and hasattr(rgb, "shape"):
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        maior = max(w, h)
        if maior <= max_lado or maior <= 0:
            return np.ascontiguousarray(rgb, dtype=np.uint8), w, h
        escala = float(max_lado) / float(maior)
        nw = max(16, int(round(w * escala)))
        nh = max(16, int(round(h * escala)))
        if TEM_OPENCV and cv2 is not None:
            red = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            ys = np.linspace(0, h - 1, nh).astype(np.int32)
            xs = np.linspace(0, w - 1, nw).astype(np.int32)
            red = rgb[np.ix_(ys, xs)]
        return np.ascontiguousarray(red, dtype=np.uint8), nw, nh

    h_l = len(rgb)
    w_l = len(rgb[0]) if h_l > 0 else 1
    maior_l = max(w_l, h_l)
    if maior_l <= max_lado or maior_l <= 0:
        return rgb, w_l, h_l
    escala_l = float(max_lado) / float(maior_l)
    nw_l = max(16, int(round(w_l * escala_l)))
    nh_l = max(16, int(round(h_l * escala_l)))
    grade: List[List[List[int]]] = []
    for y in range(nh_l):
        sy = min(h_l - 1, int(round(y * (h_l - 1) / max(1, nh_l - 1))))
        linha: List[List[int]] = []
        for x in range(nw_l):
            sx = min(w_l - 1, int(round(x * (w_l - 1) / max(1, nw_l - 1))))
            linha.append(list(rgb[sy][sx][:3]))
        grade.append(linha)
    return grade, nw_l, nh_l


def _aplicar_clahe_deteccao(rgb_trabalho: Any) -> Tuple[Any, str]:
    """
    1. O que é essa função: Gerador da cópia com CLAHE no canal L do espaço Lab (clipLimit=2.0, tileGridSize=8x8) apenas para detecção.
    2. Para que serve: Melhorar contraste em fotos escuras ou contra a luz nas Camadas B e F sem alterar a fotografia original.
    3. O que ela faz na imagem: Converte cópia para Lab, equaliza luminância localmente com CLAHE e reconverte para RGB.
    4. Quando é executada: Passo 3 da Camada A.
    5. Quais dados recebe: rgb_trabalho (HxWx3 uint8).
    6. Quais dados devolve: (rgb_clahe, metodo_usado).
    7. Quais bibliotecas utiliza: cv2, numpy (com fallback linear de contraste se OpenCV faltar).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: clipLimit=2.0, tileGridSize=(8,8).
    10. Quais restrições possui: Jamais modifica a foto exibida ou salva no histórico.
    11. O que pode acontecer se for modificada: Aplicar CLAHE na foto final distorceria as cores originais do usuário.
    """
    if TEM_NUMPY and np is not None and TEM_OPENCV and cv2 is not None and hasattr(rgb_trabalho, "shape"):
        lab = cv2.cvtColor(rgb_trabalho, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        lab_eq = cv2.merge((l_eq, a_ch, b_ch))
        rgb_eq = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)
        return np.ascontiguousarray(rgb_eq, dtype=np.uint8), "opencv_lab_clahe_2.0_8x8"

    if TEM_NUMPY and np is not None and hasattr(rgb_trabalho, "shape"):
        arr = rgb_trabalho.astype(np.float32)
        p2, p98 = float(np.percentile(arr, 2)), float(np.percentile(arr, 98))
        if p98 > p2 + 5.0:
            est = np.clip((arr - p2) * (255.0 / (p98 - p2)), 0.0, 255.0).astype(np.uint8)
            return est, "numpy_contraste_adaptativo"
        return rgb_trabalho.copy(), "numpy_copia_direta"

    # Fallback Python puro: estica contraste suavemente na cópia de trabalho
    h = len(rgb_trabalho)
    w = len(rgb_trabalho[0]) if h > 0 else 1
    vmin, vmax = 255.0, 0.0
    for y in range(h):
        for x in range(w):
            r, g, b = rgb_trabalho[y][x]
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            vmin = min(vmin, lum)
            vmax = max(vmax, lum)
    escala = 255.0 / max(10.0, vmax - vmin) if vmax > vmin + 10.0 else 1.0
    copia: List[List[List[int]]] = []
    for y in range(h):
        linha: List[List[int]] = []
        for x in range(w):
            r, g, b = rgb_trabalho[y][x]
            if escala != 1.0:
                linha.append([
                    max(0, min(255, int(round((r - vmin) * escala)))),
                    max(0, min(255, int(round((g - vmin) * escala)))),
                    max(0, min(255, int(round((b - vmin) * escala)))),
                ])
            else:
                linha.append([int(r), int(g), int(b)])
        copia.append(linha)
    return copia, "python_puro_contraste_local"


def _reamostrar_mascara(mascara: Any, w_dest: int, h_dest: int) -> Any:
    """
    1. O que é essa função: Reamostrador 2D de máscara float [0..1] para qualquer resolução alvo.
    2. Para que serve: Alinhar candidatos B1..B4 na Camada C e escalar a máscara final de volta para a resolução original.
    3. O que ela faz na imagem: Não toca nos pixels RGB; interpola matriz de probabilidade/alfa para (h_dest, w_dest).
    4. Quando é executada: Camada C (grade comum) e escala final.
    5. Quais dados recebe: mascara 2D, w_dest e h_dest.
    6. Quais dados devolve: Matriz 2D [0..1] com dimensões (h_dest, w_dest).
    7. Quais bibliotecas utiliza: numpy, cv2, typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Interpolação bilinear e recorte [0..1].
    10. Quais restrições possui: Garante shape exatamente (h_dest, w_dest).
    11. O que pode acontecer se for modificada: Divergência de shapes causa falha na soma ponderada da Camada C.
    """
    if TEM_NUMPY and np is not None:
        arr = np.asarray(mascara, dtype=np.float32)
        if arr.ndim > 2:
            arr = arr[:, :, 0]
        if arr.shape == (h_dest, w_dest):
            return np.clip(arr, 0.0, 1.0).astype(np.float32)
        if TEM_OPENCV and cv2 is not None:
            red = cv2.resize(arr, (w_dest, h_dest), interpolation=cv2.INTER_LINEAR)
            return np.clip(red, 0.0, 1.0).astype(np.float32)
        ys = np.linspace(0, arr.shape[0] - 1, h_dest).astype(np.int32)
        xs = np.linspace(0, arr.shape[1] - 1, w_dest).astype(np.int32)
        return np.clip(arr[np.ix_(ys, xs)], 0.0, 1.0).astype(np.float32)

    h_src = len(mascara)
    w_src = len(mascara[0]) if h_src > 0 else 1
    if h_src == h_dest and w_src == w_dest:
        return mascara
    out: List[List[float]] = []
    for y in range(h_dest):
        sy = min(h_src - 1, int(round(y * (h_src - 1) / max(1, h_dest - 1))))
        linha: List[float] = []
        for x in range(w_dest):
            sx = min(w_src - 1, int(round(x * (w_src - 1) / max(1, w_dest - 1))))
            linha.append(max(0.0, min(1.0, float(mascara[sy][sx]))))
        out.append(linha)
    return out


def _executar_candidato_b1_mediapipe(
    rgb_det: Any,
    ana_mp: Dict[str, Any],
    w_trab: int,
    h_trab: int,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Candidato B1 (MediaPipe SelfieSegmentation / ImageSegmenter) encapsulado em try/except seguro.
    2. Para que serve: Obter máscara contínua pessoa/fundo do MediaPipe mesmo quando mp.solutions não existe (0.10.33).
    3. O que ela faz na imagem: Não modifica a foto; tenta extrair máscara via SelfieSegmentation ou Tasks ImageSegmenter.
    4. Quando é executada: Camada B de selecionar_corpo_automatico.
    5. Quais dados recebe: rgb_det, ana_mp já computada, w_trab e h_trab.
    6. Quais dados devolve: Dicionário do candidato B1 com 'executou', 'mascara' e 'motivo'.
    7. Quais bibliotecas utiliza: mediapipe (opcional), numpy (opcional), os, typing.
    8. Quais outras funções chama: _reamostrar_mascara.
    9. Quais parâmetros controla: Tempo, presença de mp.solutions ou bundle .tflite local.
    10. Quais restrições possui: Nunca trava por AttributeError quando mp.solutions está ausente; nunca baixa arquivos.
    11. O que pode acontecer se for modificada: Sem try/except, MediaPipe 0.10.33 quebraria todo o pipeline.
    """
    if importlib.util.find_spec("mediapipe") is None or not TEM_NUMPY or np is None:
        return {
            "id": "B1",
            "nome": "MediaPipe SelfieSegmentation",
            "peso_base": 0.30,
            "executou": False,
            "mascara": None,
            "motivo": "MediaPipe ou NumPy não instalados neste ambiente.",
        }

    try:
        import mediapipe as mp  # type: ignore

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "selfie_segmentation"):
            with mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as seg:
                res = seg.process(rgb_det)
                raw = getattr(res, "segmentation_mask", None)
                if raw is not None:
                    mask = _reamostrar_mascara(np.asarray(raw, dtype=np.float32), w_trab, h_trab)
                    return {
                        "id": "B1",
                        "nome": "MediaPipe SelfieSegmentation",
                        "peso_base": 0.30,
                        "executou": True,
                        "mascara": mask,
                        "motivo": "Segmentação MediaPipe Solutions executada localmente.",
                    }
        elif hasattr(mp, "tasks") and hasattr(mp.tasks, "vision") and hasattr(mp.tasks.vision, "ImageSegmenter"):
            raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            for nome_t in ("selfie_segmenter.tflite", "selfie_multiclass_256x256.tflite"):
                cam = os.path.join(raiz, "models", "local_ai", nome_t)
                if os.path.isfile(cam):
                    opts = mp.tasks.vision.ImageSegmenterOptions(
                        base_options=mp.tasks.BaseOptions(model_asset_path=cam),
                        output_confidence_masks=True,
                    )
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_det)
                    with mp.tasks.vision.ImageSegmenter.create_from_options(opts) as seg_t:
                        res_t = seg_t.segment(mp_img)
                        confs = getattr(res_t, "confidence_masks", None)
                        if confs:
                            arr = 1.0 - confs[0].numpy_view() if len(confs) > 1 else confs[0].numpy_view()
                            mask = _reamostrar_mascara(arr, w_trab, h_trab)
                            return {
                                "id": "B1",
                                "nome": "MediaPipe Tasks ImageSegmenter",
                                "peso_base": 0.30,
                                "executou": True,
                                "mascara": mask,
                                "motivo": f"Segmentação via Tasks ImageSegmenter ({nome_t}).",
                            }
        return {
            "id": "B1",
            "nome": "MediaPipe SelfieSegmentation",
            "peso_base": 0.30,
            "executou": False,
            "mascara": None,
            "motivo": "MediaPipe instalado sem mp.solutions e sem bundle .tflite local para Tasks.",
        }
    except Exception as erro:
        return {
            "id": "B1",
            "nome": "MediaPipe SelfieSegmentation",
            "peso_base": 0.30,
            "executou": False,
            "mascara": None,
            "motivo": f"MediaPipe B1 indisponível neste ambiente ({erro}).",
        }


def _executar_candidato_b4_fallback(
    rgb_det: Any,
    ana_mp: Dict[str, Any],
    w_trab: int,
    h_trab: int,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Candidato B4 (fallback sem IA) por retângulo anatômico (+15%) ou saliência cromática da borda + GrabCut retangular.
    2. Para que serve: Garantir semente de seleção pessoa/fundo 100% offline mesmo sem MediaPipe, TFLite ou ONNX.
    3. O que ela faz na imagem: Não altera a foto; calcula caixa expandida das juntas/rosto ou distancia cromática ao modelo de fundo das bordas e roda GrabCut (ou limiar adaptativo puro).
    4. Quando é executada: Camada B de selecionar_corpo_automatico.
    5. Quais dados recebe: rgb_det, ana_mp, w_trab e h_trab.
    6. Quais dados devolve: Dicionário do candidato B4 com 'executou'=True, 'mascara' [0..1] e 'motivo'.
    7. Quais bibliotecas utiliza: numpy, cv2, math, typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Expansão +15% ao redor das juntas/rosto ou faixa central 70%x84% no GrabCut.
    10. Quais restrições possui: Nunca afirma ser modelo neural; reporta claramente que é semente geométrica/contraste CPU.
    11. O que pode acontecer se for modificada: Sem B4, fotos em dispositivos sem IA local ficariam sem máscara inicial.
    """
    pts: List[Tuple[float, float]] = []
    for j in (ana_mp.get("articulacoes_sugeridas") or {}).values():
        if isinstance(j, dict) and "x" in j and "y" in j:
            pts.append((float(j["x"]), float(j["y"])))
    rosto = (ana_mp.get("mascaras_sugeridas") or {}).get("rosto")
    if isinstance(rosto, dict):
        cx, cy = float(rosto.get("x", 0.5)), float(rosto.get("y", 0.3))
        rw, rh = float(rosto.get("largura", 0.16)), float(rosto.get("altura", 0.2))
        pts.extend([(cx - rw * 0.5, cy - rh * 0.5), (cx + rw * 0.5, min(0.96, cy + rh * 3.0))])

    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0_n = max(0.02, min(xs) - 0.15)
        x1_n = min(0.98, max(xs) + 0.15)
        y0_n = max(0.02, min(ys) - 0.15)
        y1_n = min(0.98, max(ys) + 0.15)
        motivo_rect = "Retângulo derivado de juntas/rosto expandido em 15%"
    else:
        x0_n, y0_n, x1_n, y1_n = 0.16, 0.06, 0.84, 0.96
        motivo_rect = "Estimativa de saliência central sem juntas + modelo de fundo nas bordas"

    if TEM_NUMPY and np is not None and hasattr(rgb_det, "shape"):
        arr = np.asarray(rgb_det, dtype=np.float32)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        rx = max(1, int(round(x0_n * (w - 1))))
        ry = max(1, int(round(y0_n * (h - 1))))
        rw_px = max(8, min(w - rx - 1, int(round((x1_n - x0_n) * w))))
        rh_px = max(8, min(h - ry - 1, int(round((y1_n - y0_n) * h))))

        # Primeiro calcula modelo cromático das bordas (borda superior/lateral tende a ser fundo)
        borda = np.concatenate([arr[0:max(2, h // 14), :, :].reshape(-1, 3), arr[:, 0:max(2, w // 14), :].reshape(-1, 3), arr[:, max(0, w - max(2, w // 14)):, :].reshape(-1, 3)], axis=0)
        bg_med = np.median(borda, axis=0)
        bg_std = np.maximum(16.0, np.std(borda, axis=0))
        dist_bg = np.sqrt(np.sum(((arr - bg_med) / bg_std) ** 2, axis=-1))

        if TEM_OPENCV and cv2 is not None and rw_px >= 12 and rh_px >= 12:
            try:
                bgr = cv2.cvtColor(np.asarray(rgb_det, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                gc_mask = np.zeros((h, w), dtype=np.uint8)
                bgd_m = np.zeros((1, 65), dtype=np.float64)
                fgd_m = np.zeros((1, 65), dtype=np.float64)
                cv2.grabCut(bgr, gc_mask, (rx, ry, rw_px, rh_px), bgd_m, fgd_m, 3, cv2.GC_INIT_WITH_RECT)
                fg_gc = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
                if float(np.mean(fg_gc)) >= 0.02:
                    return {
                        "id": "B4",
                        "nome": "Fallback Geométrico + GrabCut",
                        "peso_base": 0.15,
                        "executou": True,
                        "mascara": fg_gc,
                        "motivo": f"{motivo_rect} com GrabCut retangular.",
                    }
            except Exception:
                pass

        # Fallback NumPy puro: combina distância cromática do fundo com peso espacial dentro da caixa
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx_n = (x0_n + x1_n) * 0.5
        cy_n = (y0_n + y1_n) * 0.5
        rad_x = max(0.15, (x1_n - x0_n) * 0.55)
        rad_y = max(0.20, (y1_n - y0_n) * 0.55)
        prior_elipse = np.exp(-((((xx / max(1.0, w - 1)) - cx_n) / rad_x) ** 2 + (((yy / max(1.0, h - 1)) - cy_n) / rad_y) ** 2) * 1.4)
        prob_cor = np.clip((dist_bg - 1.2) / 3.2, 0.0, 1.0)
        comb = np.clip(0.65 * prob_cor + 0.35 * prior_elipse, 0.0, 1.0).astype(np.float32)
        return {
            "id": "B4",
            "nome": "Fallback Saliência Cromática NumPy",
            "peso_base": 0.15,
            "executou": True,
            "mascara": comb,
            "motivo": f"{motivo_rect} (contraste contra borda da cena).",
        }

    # Fallback Python puro sem NumPy
    h_l = len(rgb_det)
    w_l = len(rgb_det[0]) if h_l > 0 else 1
    amostras_borda: List[List[int]] = []
    for x in range(w_l):
        amostras_borda.append(rgb_det[0][x])
    for y in range(h_l):
        amostras_borda.append(rgb_det[y][0])
        amostras_borda.append(rgb_det[y][w_l - 1])
    n_b = max(1, len(amostras_borda))
    bg_r = sum(p[0] for p in amostras_borda) / n_b
    bg_g = sum(p[1] for p in amostras_borda) / n_b
    bg_b = sum(p[2] for p in amostras_borda) / n_b

    cx_n = (x0_n + x1_n) * 0.5
    cy_n = (y0_n + y1_n) * 0.5
    rad_x = max(0.16, (x1_n - x0_n) * 0.5)
    rad_y = max(0.22, (y1_n - y0_n) * 0.5)

    grade: List[List[float]] = []
    for y in range(h_l):
        yn = y / max(1.0, float(h_l - 1))
        linha: List[float] = []
        for x in range(w_l):
            xn = x / max(1.0, float(w_l - 1))
            r, g, b = rgb_det[y][x]
            d_cor = math.sqrt((r - bg_r) ** 2 + (g - bg_g) ** 2 + (b - bg_b) ** 2)
            p_cor = max(0.0, min(1.0, (d_cor - 24.0) / 56.0))
            elip = math.exp(-(((xn - cx_n) / rad_x) ** 2 + ((yn - cy_n) / rad_y) ** 2) * 1.1)
            val = 0.62 * p_cor + 0.38 * elip
            # Nas extremas bordas do quadro reduz probabilidade se muito próximo da cor do fundo
            if (x == 0 or y == 0 or x == w_l - 1) and p_cor < 0.35:
                val *= 0.3
            linha.append(round(max(0.0, min(1.0, val)), 4))
        grade.append(linha)

    return {
        "id": "B4",
        "nome": "Fallback Saliência Python Puro",
        "peso_base": 0.15,
        "executou": True,
        "mascara": grade,
        "motivo": f"{motivo_rect} (Python puro CPU).",
    }


def _avaliar_confianca_candidato(mascara: Any) -> Dict[str, Any]:
    """
    1. O que é essa função: Avaliador rápido de qualidade de um candidato da Camada B (cobertura, fragmentação e nota [0..1]).
    2. Para que serve: Ponderar e registrar no relatório a qualidade individual de B1, B2, B3 e B4.
    3. O que ela faz na imagem: Não altera pixels; mede fração de área ativa [0.01..0.95] e estimativa de consistência.
    4. Quando é executada: Ao final da Camada B para cada candidato que executou.
    5. Quais dados recebe: mascara 2D [0..1].
    6. Quais dados devolve: Dicionário com 'cobertura', 'nota_confianca' e 'valida'.
    7. Quais bibliotecas utiliza: numpy (opcional), typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Faixa aceitável de cobertura 0.01 a 0.95.
    10. Quais restrições possui: Candidatos vazios (<1%) ou colados no quadro inteiro (>95%) recebem nota reduzida.
    11. O que pode acontecer se for modificada: Candidato defeituoso pode contaminar a fusão da Camada C.
    """
    if TEM_NUMPY and np is not None and hasattr(mascara, "shape"):
        arr = np.asarray(mascara, dtype=np.float32)
        cob = float(np.mean(arr >= 0.5))
    elif isinstance(mascara, list) and len(mascara) > 0:
        h = len(mascara)
        w = len(mascara[0]) if h > 0 else 1
        ativos = sum(1 for r in mascara for v in r if float(v) >= 0.5)
        cob = ativos / float(max(1, h * w))
    else:
        cob = 0.0

    valida = 0.01 <= cob <= 0.95
    nota = 0.85 if (0.04 <= cob <= 0.80) else (0.55 if valida else 0.15)
    return {
        "cobertura": round(cob, 4),
        "nota_confianca": round(nota, 4),
        "valida": valida,
    }


def _limpar_e_extrair_contorno(
    mascara_alfa: Any,
    centro_tronco_norm: Optional[Tuple[float, float]] = None,
    pessoa_escolhida_idx: int = 0,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor da Camada E que filtra o componente conexo principal, preenche buracos, aplica fechamento morfológico e extrai polígono simplificado.
    2. Para que serve: Transformar a máscara refinada em uma silhueta limpa, contínua e pronta para edição manual por vértices.
    3. O que ela faz na imagem: Não toca nos pixels RGB; mantém componente >= 0.5% da área, preenche furos internos, fecha elipse 5 px, suaviza 3 px e gera polígono approxPolyDP.
    4. Quando é executada: Camada E de selecionar_corpo_automatico.
    5. Quais dados recebe: mascara_alfa [0..1], centro_tronco_norm opcional e pessoa_escolhida_idx.
    6. Quais dados devolve: Dicionário com 'mascara_limpa', 'contorno_norm', 'caixa_norm', 'solidez', 'borda_cortada', 'componentes_relevantes'.
    7. Quais bibliotecas utiliza: math, typing, numpy, cv2, scipy (opcionais com fallback BFS/borda puro).
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Área mínima 0.5%, fechamento elipse 5 px, suavização Gaussiana 3 px, epsilon = 0.002 * perímetro.
    10. Quais restrições possui: Garante no mínimo 3 pontos no contorno poligonal sempre que houver sujeito válido.
    11. O que pode acontecer se for modificada: Sem preenchimento de buracos, roupas escuras ficam com furos no tronco.
    """
    if TEM_NUMPY and np is not None:
        arr = np.clip(np.asarray(mascara_alfa, dtype=np.float32), 0.0, 1.0)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        bin_m = (arr >= 0.5).astype(np.uint8)
        area_min = max(4, int(round(0.005 * h * w)))

        componentes_relevantes = 0
        if TEM_OPENCV and cv2 is not None:
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
            relevantes: List[Tuple[int, int, float]] = []
            for lid in range(1, num_labels):
                area = int(stats[lid, cv2.CC_STAT_AREA])
                if area >= area_min:
                    cx_c = float(centroids[lid][0]) / max(1.0, float(w - 1))
                    cy_c = float(centroids[lid][1]) / max(1.0, float(h - 1))
                    dist_t = (
                        math.hypot(cx_c - centro_tronco_norm[0], cy_c - centro_tronco_norm[1])
                        if centro_tronco_norm is not None
                        else 0.0
                    )
                    relevantes.append((lid, area, dist_t))

            componentes_relevantes = len(relevantes)
            if relevantes:
                if centro_tronco_norm is not None and pessoa_escolhida_idx == 0:
                    relevantes.sort(key=lambda r: (r[2], -r[1]))
                    escolhido = relevantes[0][0]
                else:
                    relevantes.sort(key=lambda r: r[1], reverse=True)
                    idx_clamped = min(len(relevantes) - 1, max(0, int(pessoa_escolhida_idx)))
                    escolhido = relevantes[idx_clamped][0]
                bin_m = (labels == escolhido).astype(np.uint8)

            # Preencher buracos internos (SciPy se existir, senão floodFill pelas bordas)
            if TEM_SCIPY and scipy_ndimage is not None:
                bin_m = scipy_ndimage.binary_fill_holes(bin_m > 0).astype(np.uint8)
            else:
                inv = (1 - bin_m).copy()
                ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
                for sx in (0, w - 1):
                    for sy in (0, h - 1):
                        if inv[sy, sx] == 1:
                            cv2.floodFill(inv, ff_mask, (sx, sy), 2)
                buracos = (inv == 1).astype(np.uint8)
                bin_m = np.clip(bin_m + buracos, 0, 1).astype(np.uint8)

            # Fechamento morfológico elipse 5 px + Gaussiana 3 px + limiar 0.5
            k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            fechado = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, k5)
            suave = cv2.GaussianBlur(fechado.astype(np.float32), (3, 3), 0)
            limpa = (suave >= 0.5).astype(np.float32)

            # Solidez e contorno approxPolyDP
            contours, _ = cv2.findContours((limpa >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contorno_norm: List[List[float]] = []
            solidez = 0.0
            borda_cortada = 0.0
            if contours:
                maior_cnt = max(contours, key=cv2.contourArea)
                area_cnt = float(cv2.contourArea(maior_cnt))
                hull = cv2.convexHull(maior_cnt)
                area_hull = max(1.0, float(cv2.contourArea(hull)))
                solidez = min(1.0, area_cnt / area_hull)
                perim = float(cv2.arcLength(maior_cnt, True))
                eps = max(1.0, 0.002 * perim)
                approx = cv2.approxPolyDP(maior_cnt, eps, True)
                contorno_norm = [
                    [
                        round(float(p[0][0]) / max(1.0, float(w - 1)), 5),
                        round(float(p[0][1]) / max(1.0, float(h - 1)), 5),
                    ]
                    for p in approx
                ]
                pts_brutos = maior_cnt.reshape(-1, 2)
                na_borda = int(np.sum((pts_brutos[:, 0] <= 1) | (pts_brutos[:, 0] >= w - 2) | (pts_brutos[:, 1] <= 1) | (pts_brutos[:, 1] >= h - 2)))
                borda_cortada = na_borda / float(max(1, len(pts_brutos)))

            ys_f, xs_f = np.where(limpa >= 0.5)
            caixa_norm = (
                {
                    "x_min": round(float(np.min(xs_f)) / max(1.0, float(w - 1)), 4),
                    "y_min": round(float(np.min(ys_f)) / max(1.0, float(h - 1)), 4),
                    "x_max": round(float(np.max(xs_f)) / max(1.0, float(w - 1)), 4),
                    "y_max": round(float(np.max(ys_f)) / max(1.0, float(h - 1)), 4),
                }
                if len(xs_f) > 0
                else {"x_min": 0.0, "y_min": 0.0, "x_max": 0.0, "y_max": 0.0}
            )
            return {
                "mascara_limpa": limpa,
                "contorno_norm": contorno_norm,
                "caixa_norm": caixa_norm,
                "solidez": round(solidez, 4),
                "borda_cortada": round(borda_cortada, 4),
                "componentes_relevantes": max(1 if len(xs_f) > 0 else 0, componentes_relevantes),
            }

        # Fallback NumPy sem OpenCV
        if TEM_SCIPY and scipy_ndimage is not None:
            bin_m = scipy_ndimage.binary_fill_holes(bin_m > 0).astype(np.uint8)
        limpa_np = bin_m.astype(np.float32)
        ys_n, xs_n = np.where(limpa_np >= 0.5)
        if len(xs_n) == 0:
            return {
                "mascara_limpa": limpa_np,
                "contorno_norm": [],
                "caixa_norm": {"x_min": 0.0, "y_min": 0.0, "x_max": 0.0, "y_max": 0.0},
                "solidez": 0.0,
                "borda_cortada": 0.0,
                "componentes_relevantes": 0,
            }
        # Contorno radial simples ao redor do centro para garantir polígono fechado e não auto-intersectante
        cx_n = float(np.mean(xs_n))
        cy_n = float(np.mean(ys_n))
        contorno_rad: List[List[float]] = []
        for ang_idx in range(32):
            ang = 2.0 * math.pi * ang_idx / 32.0
            dx_r, dy_r = math.cos(ang), math.sin(ang)
            ult_x, ult_y = cx_n, cy_n
            for passo in range(1, max(w, h)):
                px_r = int(round(cx_n + dx_r * passo))
                py_r = int(round(cy_n + dy_r * passo))
                if px_r < 0 or px_r >= w or py_r < 0 or py_r >= h:
                    break
                if limpa_np[py_r, px_r] >= 0.5:
                    ult_x, ult_y = float(px_r), float(py_r)
            contorno_rad.append([round(ult_x / max(1.0, float(w - 1)), 5), round(ult_y / max(1.0, float(h - 1)), 5)])

        area_pix = float(len(xs_n))
        bbox_area = max(1.0, float((np.max(xs_n) - np.min(xs_n) + 1) * (np.max(ys_n) - np.min(ys_n) + 1)))
        return {
            "mascara_limpa": limpa_np,
            "contorno_norm": contorno_rad,
            "caixa_norm": {
                "x_min": round(float(np.min(xs_n)) / max(1.0, float(w - 1)), 4),
                "y_min": round(float(np.min(ys_n)) / max(1.0, float(h - 1)), 4),
                "x_max": round(float(np.max(xs_n)) / max(1.0, float(w - 1)), 4),
                "y_max": round(float(np.max(ys_n)) / max(1.0, float(h - 1)), 4),
            },
            "solidez": round(min(1.0, area_pix / (bbox_area * 0.85)), 4),
            "borda_cortada": 0.0,
            "componentes_relevantes": 1,
        }

    # Fallback Python puro (BFS maior componente + preenchimento de buracos + contorno radial)
    mat = mascara_alfa if isinstance(mascara_alfa, list) else [[0.0]]
    h_p = len(mat)
    w_p = len(mat[0]) if h_p > 0 else 1
    bin_p = [[1 if float(mat[y][x]) >= 0.5 else 0 for x in range(w_p)] for y in range(h_p)]
    area_min_p = max(2, int(round(0.005 * h_p * w_p)))

    visitado = [[False] * w_p for _ in range(h_p)]
    comps: List[List[Tuple[int, int]]] = []
    for y in range(h_p):
        for x in range(w_p):
            if bin_p[y][x] == 1 and not visitado[y][x]:
                fila = [(x, y)]
                visitado[y][x] = True
                celulas: List[Tuple[int, int]] = []
                idx_f = 0
                while idx_f < len(fila):
                    cx, cy = fila[idx_f]
                    idx_f += 1
                    celulas.append((cx, cy))
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < w_p and 0 <= ny < h_p and not visitado[ny][nx] and bin_p[ny][nx] == 1:
                            visitado[ny][nx] = True
                            fila.append((nx, ny))
                if len(celulas) >= area_min_p:
                    comps.append(celulas)

    limpa_p = [[0.0] * w_p for _ in range(h_p)]
    if comps:
        comps.sort(key=len, reverse=True)
        escolhida = comps[min(len(comps) - 1, max(0, int(pessoa_escolhida_idx)))]
        for cx, cy in escolhida:
            limpa_p[cy][cx] = 1.0

        # Preenche buracos internos por BFS a partir das bordas do quadro
        bg_ext = [[False] * w_p for _ in range(h_p)]
        fila_bg: List[Tuple[int, int]] = []
        for x in range(w_p):
            for y in (0, h_p - 1):
                if limpa_p[y][x] == 0.0 and not bg_ext[y][x]:
                    bg_ext[y][x] = True
                    fila_bg.append((x, y))
        for y in range(h_p):
            for x in (0, w_p - 1):
                if limpa_p[y][x] == 0.0 and not bg_ext[y][x]:
                    bg_ext[y][x] = True
                    fila_bg.append((x, y))
        idx_b = 0
        while idx_b < len(fila_bg):
            bx, by = fila_bg[idx_b]
            idx_b += 1
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = bx + dx, by + dy
                if 0 <= nx < w_p and 0 <= ny < h_p and not bg_ext[ny][nx] and limpa_p[ny][nx] == 0.0:
                    bg_ext[ny][nx] = True
                    fila_bg.append((nx, ny))
        for y in range(h_p):
            for x in range(w_p):
                if not bg_ext[y][x]:
                    limpa_p[y][x] = 1.0

    xs_f_p = [x for y in range(h_p) for x in range(w_p) if limpa_p[y][x] >= 0.5]
    ys_f_p = [y for y in range(h_p) for x in range(w_p) if limpa_p[y][x] >= 0.5]
    if not xs_f_p:
        return {
            "mascara_limpa": limpa_p,
            "contorno_norm": [],
            "caixa_norm": {"x_min": 0.0, "y_min": 0.0, "x_max": 0.0, "y_max": 0.0},
            "solidez": 0.0,
            "borda_cortada": 0.0,
            "componentes_relevantes": 0,
        }

    cx_p = sum(xs_f_p) / float(len(xs_f_p))
    cy_p = sum(ys_f_p) / float(len(ys_f_p))
    contorno_p: List[List[float]] = []
    # Amostragem radial angular (garante polígono simples sem auto-interseção)
    n_raios = 28
    for i in range(n_raios):
        ang = 2.0 * math.pi * i / float(n_raios)
        dx, dy = math.cos(ang), math.sin(ang)
        ux_b, uy_b = cx_p, cy_p
        for passo in range(1, max(w_p, h_p)):
            px = int(round(cx_p + dx * passo))
            py = int(round(cy_p + dy * passo))
            if px < 0 or px >= w_p or py < 0 or py >= h_p:
                break
            if limpa_p[py][px] >= 0.5:
                ux_b, uy_b = float(px), float(py)
        contorno_p.append([round(ux_b / max(1.0, float(w_p - 1)), 5), round(uy_b / max(1.0, float(h_p - 1)), 5)])

    area_p = float(len(xs_f_p))
    bbox_p = max(1.0, float((max(xs_f_p) - min(xs_f_p) + 1) * (max(ys_f_p) - min(ys_f_p) + 1)))
    borda_pts = sum(1 for x, y in zip(xs_f_p, ys_f_p) if x in (0, w_p - 1) or y in (0, h_p - 1))
    perim_est = max(1.0, 2.0 * ((max(xs_f_p) - min(xs_f_p) + 1) + (max(ys_f_p) - min(ys_f_p) + 1)))

    return {
        "mascara_limpa": limpa_p,
        "contorno_norm": contorno_p,
        "caixa_norm": {
            "x_min": round(min(xs_f_p) / max(1.0, float(w_p - 1)), 4),
            "y_min": round(min(ys_f_p) / max(1.0, float(h_p - 1)), 4),
            "x_max": round(max(xs_f_p) / max(1.0, float(w_p - 1)), 4),
            "y_max": round(max(ys_f_p) / max(1.0, float(h_p - 1)), 4),
        },
        "solidez": round(min(1.0, area_p / (bbox_p * 0.85)), 4),
        "borda_cortada": round(min(1.0, borda_pts / perim_est), 4),
        "componentes_relevantes": len(comps),
    }


def _calcular_concordancia_candidatos(candidatos_exec: List[Dict[str, Any]]) -> float:
    """
    1. O que é essa função: Calculador de IoU médio entre pares de candidatos da Camada B efetivamente executados.
    2. Para que serve: Medir acordo real entre algoritmos independentes na composição da confiança da seleção.
    3. O que ela faz na imagem: Não toca nos pixels RGB; computa interseção sobre união (IoU) entre máscaras reamostradas >= 0.5.
    4. Quando é executada: Após a Camada C antes de fechar as métricas da Seção 5.
    5. Quais dados recebe: candidatos_exec (lista com máscaras na grade de trabalho).
    6. Quais dados devolve: IoU médio [0.0..1.0].
    7. Quais bibliotecas utiliza: numpy (opcional), typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Limiar binário 0.5 para comparação IoU.
    10. Quais restrições possui: Se apenas um candidato rodou (ex.: só B4), retorna sua própria nota de consistência (0.72) com transparência no relatório.
    11. O que pode acontecer se for modificada: Retornar 1.0 para candidato único inflacionaria falsamente a confiança.
    """
    if len(candidatos_exec) <= 1:
        if candidatos_exec:
            return float(candidatos_exec[0].get("avaliacao", {}).get("nota_confianca", 0.65))
        return 0.0

    ious: List[float] = []
    for i in range(len(candidatos_exec)):
        for j in range(i + 1, len(candidatos_exec)):
            ma = candidatos_exec[i]["mascara"]
            mb = candidatos_exec[j]["mascara"]
            if TEM_NUMPY and np is not None and hasattr(ma, "shape") and hasattr(mb, "shape"):
                ba = ma >= 0.5
                bb = mb >= 0.5
                inter = float(np.sum(ba & bb))
                uniao = float(np.sum(ba | bb))
                ious.append(inter / max(1.0, uniao))
            elif isinstance(ma, list) and isinstance(mb, list):
                inter = 0
                uniao = 0
                for y in range(min(len(ma), len(mb))):
                    for x in range(min(len(ma[y]), len(mb[y]))):
                        a_on = float(ma[y][x]) >= 0.5
                        b_on = float(mb[y][x]) >= 0.5
                        if a_on and b_on:
                            inter += 1
                        if a_on or b_on:
                            uniao += 1
                ious.append(inter / float(max(1, uniao)))
    return sum(ious) / float(max(1, len(ious)))


def _fundir_candidatos(
    candidatos: Any,
    w_trab: int,
    h_trab: int,
) -> Tuple[Any, float]:
    """
    1. O que é essa função: Fundidor ponderado da Camada C que combina máscaras pessoa/fundo disponíveis na grade comum.
    2. Para que serve: Unificar B3 (0,40), B2 (0,30), B1 (0,30) ou fallback B4 (0,15) renormalizando pesos entre os candidatos disponíveis.
    3. O que ela faz na imagem: Não altera pixels RGB; reamostra cada máscara candidata para (h_trab, w_trab) e calcula média ponderada + concordância IoU.
    4. Quando é executada: Camada C de selecionar_corpo_automatico e em testes diretos de fusão multi-candidato.
    5. Quais dados recebe: candidatos (lista de dicts ou mapa {id: mascara}), w_trab e h_trab.
    6. Quais dados devolve: Tupla (prob_fundida [0..1], concordancia_iou).
    7. Quais bibliotecas utiliza: typing e numpy (opcional).
    8. Quais outras funções chama: _reamostrar_mascara, _avaliar_confianca_candidato, _calcular_concordancia_candidatos.
    9. Quais parâmetros controla: Pesos base oficiais B3=0.40, B2=0.30, B1=0.30, B4=0.15.
    10. Quais restrições possui: Garante saída normalizada [0.0..1.0] mesmo quando apenas 1 candidato executa.
    11. O que pode acontecer se for modificada: Soma de pesos sem renormalizar reduziria toda a máscara abaixo do limiar 0.65.
    """
    pesos_padrao = {"B3": 0.40, "B2": 0.30, "B1": 0.30, "B4": 0.15}
    lista_norm: List[Dict[str, Any]] = []
    if isinstance(candidatos, dict):
        for cid, masc in candidatos.items():
            if masc is None:
                continue
            cid_u = str(cid).upper()
            m_norm = _reamostrar_mascara(masc, w_trab, h_trab)
            lista_norm.append(
                {
                    "id": cid_u,
                    "peso_base": pesos_padrao.get(cid_u, 0.25),
                    "mascara": m_norm,
                    "avaliacao": _avaliar_confianca_candidato(m_norm),
                }
            )
    elif isinstance(candidatos, list):
        for c in candidatos:
            if isinstance(c, dict) and c.get("mascara") is not None:
                m_norm = _reamostrar_mascara(c["mascara"], w_trab, h_trab)
                cid_u = str(c.get("id", "B4")).upper()
                lista_norm.append(
                    {
                        "id": cid_u,
                        "peso_base": float(c.get("peso_base", pesos_padrao.get(cid_u, 0.25))),
                        "mascara": m_norm,
                        "avaliacao": c.get("avaliacao") or _avaliar_confianca_candidato(m_norm),
                    }
                )

    if not lista_norm:
        vazio = (
            np.zeros((h_trab, w_trab), dtype=np.float32)
            if (TEM_NUMPY and np is not None)
            else [[0.0] * w_trab for _ in range(h_trab)]
        )
        return vazio, 0.0

    pesos_tot = sum(float(c["peso_base"]) for c in lista_norm)
    if TEM_NUMPY and np is not None:
        prob_fundida = np.zeros((h_trab, w_trab), dtype=np.float32)
        for c in lista_norm:
            peso_norm = float(c["peso_base"]) / max(1e-5, pesos_tot)
            prob_fundida += peso_norm * _reamostrar_mascara(c["mascara"], w_trab, h_trab)
        prob_fundida = np.clip(prob_fundida, 0.0, 1.0).astype(np.float32)
    else:
        prob_fundida = [[0.0] * w_trab for _ in range(h_trab)]
        for c in lista_norm:
            peso_norm = float(c["peso_base"]) / max(1e-5, pesos_tot)
            m_norm = _reamostrar_mascara(c["mascara"], w_trab, h_trab)
            for y in range(h_trab):
                for x in range(w_trab):
                    prob_fundida[y][x] += peso_norm * float(m_norm[y][x])

    concordancia_b = _calcular_concordancia_candidatos(lista_norm)
    return prob_fundida, concordancia_b


def selecionar_corpo_automatico(
    imagem: Any,
    config: Optional[Dict[str, Any]] = None,
) -> ResultadoSelecao:
    """
    1. O que é essa função: Orquestrador principal do pipeline offline automático de seleção corporal (Camadas A a G).
    2. Para que serve: Isolar a pessoa do fundo com borda refinada, fundir esqueletos e atribuir cada pixel do corpo ao seu osso oficial.
    3. O que ela faz na imagem: Nunca sobrescreve a imagem original; executa Camada A (EXIF+escala+CLAHE), Camada B (B1..B4), Camada C (fusão), Camada D (GrabCut+alfa), Camada E (morfologia+polígono), Camada F (esqueleto) e Camada G (pixel->osso).
    4. Quando é executada: Ao importar nova fotografia no estúdio ou acionar "Refazer automático" no BodyMaskEditor.
    5. Quais dados recebe: imagem (caminho, PIL, ndarray ou lista RGB) e config opcional (perfil_cpu_id, pessoa_escolhida_idx, raiz_projeto, postura_dica).
    6. Quais dados devolve: Objeto ResultadoSelecao com máscara, polígono, juntas, ossos, mapas_partes, confiança e relatório completo.
    7. Quais bibliotecas utiliza: time, tracemalloc, gc, os, typing + módulos locais do engine + opcionais (PIL, cv2, numpy, scipy, mediapipe, pymatting, rembg).
    8. Quais outras funções chama: resolver_perfil_cpu_android, liberar_buffers_cpu, inspecionar_capacidade_ia_local, detectar_anatomia_local, executar_segmentacao_multiclasse_tflite, executar_rembg_u2net_cpu, gerar_trimap_selecao, refinar_borda_grabcut, refinar_alfa_matte, executar_camada_f_esqueleto, atribuir_pixels_a_ossos.
    9. Quais parâmetros controla: Perfil CPU Android (max_lado_trabalho_px, liberação de buffers, iterações GrabCut) e pessoa_escolhida_idx.
    10. Quais restrições possui: 100% offline/CPU; nunca trava se dependências opcionais faltarem; marca alerta <0.6 e recusa <0.3.
    11. O que pode acontecer se for modificada: Pular a ordem das camadas A->G ou liberar buffers tarde causa OOM em celulares básicos.
    """
    cfg = dict(config or {})
    raiz_projeto = cfg.get("raiz_projeto") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    perfil_id = str(cfg.get("perfil_cpu_id") or "equilibrado_cpu")
    perfil = obter_perfil_cpu_android(perfil_id, cfg)
    configurar_threads_cpu_android(int(perfil.get("num_threads_cpu", 4)))
    max_lado = int(cfg.get("max_lado_trabalho_px") or perfil["max_lado_trabalho_px"])
    if not TEM_NUMPY:
        # Em fallback Python puro sem NumPy mantém grade compacta para resposta rápida em CPU
        max_lado = min(max_lado, 64)
    liberar_auto = bool(perfil.get("liberar_buffers_intermediarios", True))
    pessoa_escolhida_idx = int(cfg.get("pessoa_escolhida_idx") or 0)
    postura_dica = cfg.get("postura_dica")

    tempos_ms: Dict[str, float] = {}
    ram_pico_mb: Dict[str, float] = {}
    tracemalloc_ativo_antes = tracemalloc.is_tracing()
    if not tracemalloc_ativo_antes:
        tracemalloc.start()

    def _medir_camada(nome: str, t0: float) -> None:
        tempos_ms[nome] = round((time.perf_counter() - t0) * 1000.0, 2)
        _, pico = tracemalloc.get_traced_memory()
        ram_pico_mb[nome] = round(pico / (1024.0 * 1024.0), 3)

    # ------------------------------------------------------------------
    # CAMADA A: Pré-processamento (EXIF + redimensionamento + CLAHE)
    # ------------------------------------------------------------------
    t_a = time.perf_counter()
    rgb_orig, w_orig, h_orig, metodo_leitura = _abrir_rgb_uint8_original(imagem)
    rgb_trab, w_trab, h_trab = _redimensionar_rgb_area(rgb_orig, max_lado)
    rgb_det, metodo_clahe = _aplicar_clahe_deteccao(rgb_trab)
    _medir_camada("A_preprocessamento", t_a)

    # Diagnóstico honesto de bibliotecas e pesos locais
    diag_ia = inspecionar_capacidade_ia_local(raiz_projeto)
    bibliotecas_presentes = [
        nome
        for nome, ok in (
            ("numpy", TEM_NUMPY),
            ("opencv", TEM_OPENCV),
            ("pillow", TEM_PILLOW),
            ("scipy", TEM_SCIPY),
            ("mediapipe", importlib.util.find_spec("mediapipe") is not None),
            ("pymatting", importlib.util.find_spec("pymatting") is not None),
            ("rembg", importlib.util.find_spec("rembg") is not None),
            ("onnxruntime", bool(diag_ia.get("tem_onnxruntime"))),
            ("tflite", bool(diag_ia.get("tem_tflite"))),
            ("shapely", importlib.util.find_spec("shapely") is not None),
        )
        if ok
    ]
    bibliotecas_ausentes = [
        nome
        for nome in ("numpy", "opencv", "pillow", "scipy", "mediapipe", "pymatting", "rembg", "onnxruntime", "tflite", "shapely")
        if nome not in bibliotecas_presentes
    ]
    fallbacks_usados: List[str] = [f"leitura:{metodo_leitura}", f"contraste:{metodo_clahe}"]

    # Análise base de anatomia MediaPipe (usada em B1/B4 e reaproveitada na Camada F)
    try:
        ana_mp_base = detectar_anatomia_local(rgb_det, incluir_segmentacao_corporal=True)
    except Exception as erro_mp:
        ana_mp_base = {"detectado": False, "mediapipe_ativo": False, "motivo": str(erro_mp)}

    # ------------------------------------------------------------------
    # CAMADA B: Candidatos de máscara pessoa/fundo (B1, B2, B3, B4)
    # ------------------------------------------------------------------
    t_b = time.perf_counter()
    candidatos_meta: List[Dict[str, Any]] = []
    candidatos_exec: List[Dict[str, Any]] = []

    # B1: MediaPipe segmentação
    cand_b1 = _executar_candidato_b1_mediapipe(rgb_det, ana_mp_base, w_trab, h_trab)
    if cand_b1["executou"] and cand_b1["mascara"] is not None:
        cand_b1["avaliacao"] = _avaliar_confianca_candidato(cand_b1["mascara"])
        candidatos_exec.append(cand_b1)
    candidatos_meta.append({k: v for k, v in cand_b1.items() if k != "mascara"})

    # B2: MediaPipe Multiclass (selfie_multiclass_256x256.tflite)
    mapa_classes_b2 = None
    caminho_mc = os.path.join(raiz_projeto, "models", "local_ai", "selfie_multiclass_256x256.tflite")
    if os.path.isfile(caminho_mc):
        res_b2 = executar_segmentacao_multiclasse_tflite(rgb_det, caminho_modelo=caminho_mc, raiz_projeto=raiz_projeto)
    else:
        res_b2 = {
            "executou": False,
            "motivo": "Peso models/local_ai/selfie_multiclass_256x256.tflite ausente.",
            "mapa_classes": None,
        }
    if res_b2.get("executou") and res_b2.get("mapa_classes") is not None and TEM_NUMPY and np is not None:
        cls_mat = np.asarray(res_b2["mapa_classes"], dtype=np.int32)
        mapa_classes_b2 = cls_mat
        mask_b2_raw = (cls_mat >= 1).astype(np.float32)  # classes 1..5 = pessoa
        mask_b2 = _reamostrar_mascara(mask_b2_raw, w_trab, h_trab)
        cand_b2 = {
            "id": "B2",
            "nome": "MediaPipe Multiclass TFLite",
            "peso_base": 0.30,
            "executou": True,
            "mascara": mask_b2,
            "motivo": res_b2.get("motivo", ""),
            "avaliacao": _avaliar_confianca_candidato(mask_b2),
        }
        candidatos_exec.append(cand_b2)
        candidatos_meta.append({k: v for k, v in cand_b2.items() if k != "mascara"})
    else:
        candidatos_meta.append({
            "id": "B2",
            "nome": "MediaPipe Multiclass TFLite",
            "peso_base": 0.30,
            "executou": False,
            "motivo": str(res_b2.get("motivo", "Indisponível.")),
        })

    # B3: rembg / U2Net-human ONNX CPU (pulado em rapido_cpu para economizar RAM/tempo)
    if perfil_id == "rapido_cpu":
        candidatos_meta.append({
            "id": "B3",
            "nome": "rembg / U2Net Human ONNX CPU",
            "peso_base": 0.40,
            "executou": False,
            "motivo": "Pulado no perfil rapido_cpu.",
        })
    else:
        res_b3 = executar_rembg_u2net_cpu(rgb_det, raiz_projeto=raiz_projeto)
        if res_b3.get("executou") and res_b3.get("mascara") is not None:
            mask_b3 = _reamostrar_mascara(res_b3["mascara"], w_trab, h_trab)
            cand_b3 = {
                "id": "B3",
                "nome": str(res_b3.get("modelo_usado") or "rembg / U2Net Human ONNX CPU"),
                "peso_base": 0.40,
                "executou": True,
                "mascara": mask_b3,
                "motivo": res_b3.get("motivo", ""),
                "avaliacao": _avaliar_confianca_candidato(mask_b3),
            }
            candidatos_exec.append(cand_b3)
            candidatos_meta.append({k: v for k, v in cand_b3.items() if k != "mascara"})
        else:
            candidatos_meta.append({
                "id": "B3",
                "nome": "rembg / U2Net Human ONNX CPU",
                "peso_base": 0.40,
                "executou": False,
                "motivo": str(res_b3.get("motivo", "Indisponível.")),
            })

    # B4: Fallback sem IA (sempre roda como garantia offline caso B1..B3 faltem ou falhem)
    cand_b4 = _executar_candidato_b4_fallback(rgb_det, ana_mp_base, w_trab, h_trab)
    cand_b4["avaliacao"] = _avaliar_confianca_candidato(cand_b4["mascara"])
    candidatos_exec.append(cand_b4)
    candidatos_meta.append({k: v for k, v in cand_b4.items() if k != "mascara"})
    if len([c for c in candidatos_exec if c["id"] != "B4"]) == 0:
        fallbacks_usados.append("segmentacao:B4_sem_IA")

    _medir_camada("B_candidatos", t_b)

    # ------------------------------------------------------------------
    # CAMADA C: Fusão ponderada dos candidatos disponíveis
    # ------------------------------------------------------------------
    t_c = time.perf_counter()
    cands_ia = [c for c in candidatos_exec if c["id"] != "B4" and c.get("avaliacao", {}).get("valida", False)]
    cands_fusao = cands_ia if cands_ia else [cand_b4]
    prob_fundida, concordancia_b = _fundir_candidatos(cands_fusao, w_trab, h_trab)
    _medir_camada("C_fusao", t_c)

    if liberar_auto:
        liberar_buffers_cpu(True)

    # ------------------------------------------------------------------
    # CAMADA D: Refinamento de borda (Trimap + GrabCut + PyMatting/Guided)
    # ------------------------------------------------------------------
    t_d = time.perf_counter()
    trimap = gerar_trimap_selecao(prob_fundida, 0.65, 0.25, erosao_fg_px=7, dilatacao_bg_px=9)
    iters_gc = 0 if perfil_id == "rapido_cpu" else (5 if perfil_id == "equilibrado_cpu" else 8)
    res_gc = refinar_borda_grabcut(rgb_trab, prob_fundida, trimap, iteracoes=iters_gc)
    if not res_gc.get("executou_opencv"):
        fallbacks_usados.append(f"grabcut:{res_gc.get('metodo')}")

    res_alfa = refinar_alfa_matte(rgb_trab, res_gc["mascara_grabcut"], trimap)
    if res_alfa.get("biblioteca_usada") != "pymatting":
        fallbacks_usados.append(f"matting:{res_alfa.get('metodo')}")
    _medir_camada("D_refinamento_borda", t_d)

    if liberar_auto:
        del prob_fundida, trimap, res_gc
        liberar_buffers_cpu(True)

    # ------------------------------------------------------------------
    # CAMADA E: Limpeza morfológica e contorno simplificado
    # ------------------------------------------------------------------
    t_e = time.perf_counter()
    centro_tronco_norm = None
    ct_j = (ana_mp_base.get("articulacoes_sugeridas") or {}).get("centro_tronco")
    if isinstance(ct_j, dict) and "x" in ct_j and "y" in ct_j:
        centro_tronco_norm = (float(ct_j["x"]), float(ct_j["y"]))

    res_e = _limpar_e_extrair_contorno(
        res_alfa["alfa"],
        centro_tronco_norm=centro_tronco_norm,
        pessoa_escolhida_idx=pessoa_escolhida_idx,
    )
    mascara_trab = res_e["mascara_limpa"]
    _medir_camada("E_limpeza_contorno", t_e)

    # ------------------------------------------------------------------
    # CAMADA F: Esqueleto unificado (MediaPipe + MoveNet + inversão costas)
    # ------------------------------------------------------------------
    t_f = time.perf_counter()
    res_f = executar_camada_f_esqueleto(
        rgb_det,
        mascara_corporal=mascara_trab,
        perfil_cpu_id=perfil_id,
        postura_dica=postura_dica,
        raiz_projeto=raiz_projeto,
        analise_mediapipe_existente=ana_mp_base,
    )
    if res_f.get("usou_fallback_silhueta"):
        fallbacks_usados.append("esqueleto:fallback_silhueta")
    if not res_f.get("executou_movenet"):
        fallbacks_usados.append("movenet:ausente")
    _medir_camada("F_esqueleto", t_f)

    # ------------------------------------------------------------------
    # CAMADA G: Atribuição pixel -> osso + suavização 5 px
    # ------------------------------------------------------------------
    t_g = time.perf_counter()
    pts_478 = (res_f.get("pontos_faciais") or {}).get("contorno")
    res_g = atribuir_pixels_a_ossos(
        mascara_corporal=mascara_trab,
        juntas=res_f["juntas"],
        largura=w_trab,
        altura=h_trab,
        mapa_classes_b2=mapa_classes_b2,
        pontos_faciais_478=pts_478,
    )
    _medir_camada("G_atribuicao_pixels", t_g)

    if liberar_auto:
        liberar_buffers_cpu(True)

    # ------------------------------------------------------------------
    # SEÇÃO 5: Confiança automática da seleção
    # ------------------------------------------------------------------
    juntas_vis = [j for j in res_f["juntas"] if j.get("visivel", True) and not j.get("excluido", False)]
    dentro = 0
    margem_px = 10
    for j in juntas_vis:
        px = int(round(float(j["x"]) * max(1, w_trab - 1)))
        py = int(round(float(j["y"]) * max(1, h_trab - 1)))
        achou = False
        for dy in range(-margem_px, margem_px + 1, 2):
            ny = py + dy
            if ny < 0 or ny >= h_trab:
                continue
            for dx in range(-margem_px, margem_px + 1, 2):
                nx = px + dx
                if 0 <= nx < w_trab:
                    val = float(mascara_trab[ny, nx]) if (TEM_NUMPY and hasattr(mascara_trab, "shape")) else float(mascara_trab[ny][nx])
                    if val >= 0.5:
                        achou = True
                        break
            if achou:
                break
        if achou:
            dentro += 1

    coerencia_juntas = (dentro / float(len(juntas_vis))) if juntas_vis else (0.55 if res_e["componentes_relevantes"] > 0 else 0.0)
    solidez_bruta = float(res_e["solidez"])
    if solidez_bruta <= 0.0 or solidez_bruta < 0.40 or solidez_bruta > 0.95:
        solidez_norm = max(0.25, solidez_bruta * 0.7) if solidez_bruta > 0.0 else 0.0
    else:
        solidez_norm = solidez_bruta

    borda_cortada = float(res_e["borda_cortada"])
    cobertura = float(_avaliar_confianca_candidato(mascara_trab)["cobertura"])
    confianca_selecao = max(
        0.0,
        min(1.0, 0.35 * coerencia_juntas + 0.25 * solidez_norm + 0.40 * concordancia_b),
    )

    recusada = bool(confianca_selecao < 0.3 or cobertura < 0.01)
    alerta_revisao_manual = bool(confianca_selecao < 0.6 or recusada)
    motivo_recusa = ""
    if recusada:
        motivo_recusa = (
            f"Seleção recusada automaticamente (confiança={confianca_selecao:.2f}, cobertura={cobertura:.3f}). "
            "Use o editor manual para traçar o contorno da pessoa."
        )

    # Escala final para resolução original (ou mantém lista compacta se Python puro em resolução gigante)
    if TEM_NUMPY and np is not None:
        mascara_final = _reamostrar_mascara(mascara_trab, w_orig, h_orig)
        mapas_partes_orig = {
            rid: _reamostrar_mascara(mp_arr, w_orig, h_orig)
            for rid, mp_arr in (res_g.get("mapas_partes") or {}).items()
        }
    elif w_orig * h_orig <= 262144:
        mascara_final = _reamostrar_mascara(mascara_trab, w_orig, h_orig)
        mapas_partes_orig = {
            rid: _reamostrar_mascara(mp_l, w_orig, h_orig)
            for rid, mp_l in (res_g.get("mapas_partes") or {}).items()
        }
    else:
        mascara_final = mascara_trab
        mapas_partes_orig = res_g.get("mapas_partes") or {}

    contorno_px = [
        [int(round(pt[0] * max(1, w_orig - 1))), int(round(pt[1] * max(1, h_orig - 1)))]
        for pt in res_e["contorno_norm"]
    ]
    cn = res_e["caixa_norm"]
    caixa_orig = {
        "x": int(round(cn["x_min"] * max(1, w_orig - 1))),
        "y": int(round(cn["y_min"] * max(1, h_orig - 1))),
        "w": max(1, int(round((cn["x_max"] - cn["x_min"]) * max(1, w_orig - 1)))),
        "h": max(1, int(round((cn["y_max"] - cn["y_min"]) * max(1, h_orig - 1)))),
        "norm": cn,
    }

    metricas_conf = {
        "coerencia_juntas": round(coerencia_juntas, 4),
        "solidez": round(solidez_bruta, 4),
        "solidez_pontuada": round(solidez_norm, 4),
        "borda_cortada": round(borda_cortada, 4),
        "concordancia_candidatos": round(concordancia_b, 4),
        "cobertura_area": round(cobertura, 4),
        "confianca_selecao": round(confianca_selecao, 4),
        "alerta_revisao_manual": alerta_revisao_manual,
        "recusada": recusada,
    }

    candidatos_rodados = [c["id"] for c in candidatos_meta if c.get("executou")]
    candidatos_pulados = [
        {"id": c["id"], "nome": c["nome"], "motivo": c.get("motivo", "")}
        for c in candidatos_meta
        if not c.get("executou")
    ]

    relatorio = {
        "perfil_cpu": perfil,
        "resolucao_original": [w_orig, h_orig],
        "resolucao_trabalho": [w_trab, h_trab],
        "tempos_por_camada_ms": tempos_ms,
        "tempo_total_ms": round(sum(tempos_ms.values()), 2),
        "ram_pico_por_camada_mb": ram_pico_mb,
        "candidatos_rodados": candidatos_rodados,
        "candidatos_pulados": candidatos_pulados,
        "bibliotecas_presentes": bibliotecas_presentes,
        "bibliotecas_ausentes": bibliotecas_ausentes,
        "fallbacks_usados": list(dict.fromkeys(fallbacks_usados)),
        "concordancia_candidatos": round(concordancia_b, 4),
        "metricas_confianca": metricas_conf,
        "esqueleto_diagnostico": {
            "executou_mediapipe": res_f["executou_mediapipe"],
            "executou_movenet": res_f["executou_movenet"],
            "usou_fallback_silhueta": res_f["usou_fallback_silhueta"],
            "vista_costas": res_f["vista_costas"],
            "juntas_divergentes": res_f["juntas_divergentes"],
            "motivo_mediapipe": res_f["motivo_mediapipe"],
            "motivo_movenet": res_f["motivo_movenet"],
        },
        "matting_metodo": res_alfa.get("metodo"),
        "atribuicao_metodo": res_g.get("metodo"),
    }

    if not tracemalloc_ativo_antes:
        tracemalloc.stop()
    gc.collect()

    return ResultadoSelecao(
        sucesso=not recusada,
        recusada=recusada,
        motivo_recusa=motivo_recusa,
        alerta_revisao_manual=alerta_revisao_manual,
        confianca_selecao=round(confianca_selecao, 4),
        metricas_confianca=metricas_conf,
        resolucao_original=[w_orig, h_orig],
        resolucao_trabalho=[w_trab, h_trab],
        mascara_final=mascara_final,
        contorno_poligono=res_e["contorno_norm"],
        contorno_poligono_px=contorno_px,
        caixa_corpo=caixa_orig,
        pessoas_detectadas=max(1 if not recusada else 0, int(res_e["componentes_relevantes"])),
        pessoa_escolhida_idx=pessoa_escolhida_idx,
        articulacoes=res_f["juntas"],
        ossos_ativos=res_f["ossos_ativos"],
        vista_costas=bool(res_f["vista_costas"]),
        mapas_partes=mapas_partes_orig,
        partes_resumo=res_g.get("partes_resumo") or {},
        candidatos=candidatos_meta,
        relatorio=relatorio,
    )
