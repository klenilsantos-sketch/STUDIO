# ==============================================================================
# Nome do arquivo: library_manager.py
# Caminho: /app/library_manager.py
# Finalidade: Consultar e auditar informações reais das bibliotecas Python
#             declaradas em requirements.txt (MediaPipe, OpenCV, scikit-image,
#             SciPy, NumPy, Pillow, Kivy) e runtimes opcionais de IA local
#             (ONNX Runtime, TFLite), detalhando compatibilidade real com
#             Android CPU (ARM64/ARMv7), modelos embutidos vs externos e APK.
# O que ele controla: Diagnóstico de versões instaladas, matriz real de
#                     compatibilidade Android e detecção honesta de limitações.
# Quais partes utilizam: Configurações -> Bibliotecas e MOTORES DE TRANSFORMAÇÃO.
# Bibliotecas utilizadas: importlib.metadata, importlib.util, os, re, sys, typing.
# ==============================================================================

import importlib.metadata
import importlib.util
import os
import re
import sys
from typing import Any, Dict, List, Optional


CATALOGO_CONHECIMENTO_BIBLIOTECAS: Dict[str, Dict[str, Any]] = {
    "kivy": {
        "finalidade": "Interface gráfica multiplataforma com suporte a toque e rotação no Android.",
        "arquivos": ["app/main.py", "app/ui_principal.py"],
        "compatibilidade_android": "Nativa via receita oficial Buildozer/python-for-android.",
        "erros_conhecidos": "Alterar versão do Kivy requer recompilação completa do APK.",
    },
    "pillow": {
        "finalidade": "Abertura (com correção EXIF), conversão RGB, preservação de qualidade e salvamento offline de fotografias.",
        "arquivos": ["engine/age_model.py", "engine/segmentation.py", "engine/vision_mediapipe.py", "app/ui_principal.py"],
        "compatibilidade_android": "Compatível via receita oficial python-for-android (código C de codecs).",
        "erros_conhecidos": "Não instalável via pip comum dentro de APK pronto; vai no buildozer.spec.",
    },
    "numpy": {
        "finalidade": "Processamento matemático de pixels, matrizes de máscaras, grades de coordenadas e filtros vetorizados em CPU.",
        "arquivos": [
            "engine/age_model.py",
            "engine/segmentation.py",
            "engine/vision_mediapipe.py",
            "engine/facial_rejuvenation.py",
            "engine/skin_reconstruction.py",
            "engine/hair_engine.py",
            "engine/body_proportions.py",
            "engine/detail_reconstruction.py",
            "engine/quality_evaluator.py",
        ],
        "compatibilidade_android": "Compatível via receita oficial numpy no python-for-android (ARM64/ARMv7).",
        "erros_conhecidos": "Exige compilação NDK ao gerar APK; possui executor Python puro como fallback de testes.",
    },
    "opencv-python-headless": {
        "finalidade": "Máscaras (cv2.circle), remapeamento geométrico (cv2.remap), YCbCr, Sobel, filtro bilateral e inpainting TELEA.",
        "arquivos": [
            "engine/age_model.py",
            "engine/segmentation.py",
            "engine/facial_rejuvenation.py",
            "engine/skin_reconstruction.py",
            "engine/hair_engine.py",
            "engine/body_proportions.py",
            "engine/vision_mediapipe.py",
        ],
        "compatibilidade_android": "Compatível no Android via receita oficial 'opencv' no buildozer.spec.",
        "erros_conhecidos": "Aumenta o APK em ~25 a 35 MB e exige compilação C++ NDK no Buildozer.",
    },
    "mediapipe": {
        "finalidade": "Detecção local de 478 pontos faciais (FaceMesh), 33 marcos de postura (19 articulações), 21 pontos por mão e segmentação selfie.",
        "arquivos": ["engine/vision_mediapipe.py", "engine/age_engine.py", "engine/segmentation.py"],
        "compatibilidade_android": (
            "No ambiente desktop/Linux Python funciona 100% offline com modelos .tflite já embutidos no pacote. "
            "No APK Android via Buildozer/p4a, o wheel PyPI desktop NÃO compila direto; no Android usa-se tflite-runtime "
            "com os arquivos .tflite locais em models/local_ai/ ou o AAR nativo MediaPipe Android via pyjnius."
        ),
        "erros_conhecidos": "Exige NumPy 1.x na versão 0.10.14 quando combinado com SciPy/scikit-image Debian; não inventa texturas generativas.",
    },
    "scipy": {
        "finalidade": "Suavização gaussiana de campos de deslocamento (ndimage.gaussian_filter) e interpolação spline (map_coordinates).",
        "arquivos": [
            "engine/age_model.py",
            "engine/facial_rejuvenation.py",
            "engine/skin_reconstruction.py",
            "engine/hair_engine.py",
            "engine/body_proportions.py",
        ],
        "compatibilidade_android": (
            "Parcial/difícil no Buildozer padrão por depender de compilação Fortran/BLAS no NDK; "
            "no ambiente Linux/CPU executa diretamente e no Android mínimo o motor alterna automaticamente para OpenCV/NumPy."
        ),
        "erros_conhecidos": "Compilar SciPy no python-for-android exige toolchain C/Fortran específico; fallback NumPy/OpenCV garante execução no APK.",
    },
    "scikit-image": {
        "finalidade": "Realce de detalhes (unsharp_mask), denoising preservador de bordas, Sobel direcional e métrica estrutural SSIM.",
        "arquivos": [
            "engine/segmentation.py",
            "engine/skin_reconstruction.py",
            "engine/detail_reconstruction.py",
            "engine/quality_evaluator.py",
        ],
        "compatibilidade_android": (
            "Parcial no Buildozer padrão (dependências Cython/SciPy); funciona nativamente no ambiente Python CPU e "
            "possui fallback automático em OpenCV/NumPy quando compilado em APK enxuto."
        ),
        "erros_conhecidos": "Não é IA generativa: melhora nitidez/contraste/SSIM apenas sobre pixels reais existentes.",
    },
    "onnxruntime": {
        "finalidade": "Runtime opcional para executar modelos neurais locais compactos (.onnx) em CPU sem internet.",
        "arquivos": ["engine/local_ai_bridge.py"],
        "compatibilidade_android": "Possível em arm64-v8a com wheel/receita específica; adiciona ~18-35 MB ao APK e exige pesos .onnx.",
        "erros_conhecidos": "Não vem compilado por padrão no python-for-android; exige receita customizada e memória RAM >= 3 GB.",
    },
    "tflite-runtime": {
        "finalidade": "Runtime leve opcional para modelos .tflite (ex.: segmentação selfie/cabelo/marcos no Android) em CPU ARM64.",
        "arquivos": ["engine/local_ai_bridge.py", "engine/vision_mediapipe.py"],
        "compatibilidade_android": "Alta compatibilidade ARM64 (~4-8 MB no APK) quando empacotado com receita p4a.",
        "erros_conhecidos": "Requer arquivo .tflite real em models/local_ai/; sem o arquivo de pesos não realiza inferência.",
    },
}


# Matriz honesta de viabilidade para Android CPU (sem servidor externo e sem GPU dedicada obrigatória)
MATRIZ_VIABILIDADE_ANDROID_CPU: List[Dict[str, str]] = [
    {
        "categoria": "Núcleo Matemático + Visão CPU (Pillow + NumPy + OpenCV)",
        "exemplos": "Remap geométrico (cv2.remap), YCbCr, Filtro Bilateral, Inpainting TELEA, Sobel, Separação de Frequências",
        "viabilidade_android_cpu": "Totalmente viável (Receitas oficiais Buildozer p4a)",
        "impacto_apk": "~28 a 45 MB no APK (base Kivy + Pillow + NumPy + OpenCV)",
        "ram_estimada": "45 a 180 MB para fotos até 1080p",
        "observacao": "Executa 100% offline na CPU em ARM64/ARMv7, preservando áreas bloqueadas bit a bit.",
    },
    {
        "categoria": "Análise Científica e Métricas (SciPy + scikit-image)",
        "exemplos": "Spline cúbica (map_coordinates), unsharp_mask, denoise_bilateral, SSIM estrutural",
        "viabilidade_android_cpu": "Ativo no Linux/Desktop; fallback NumPy/OpenCV automático no APK mínimo",
        "impacto_apk": "0 MB no APK base (opcional pesado se compilado via NDK/Fortran)",
        "ram_estimada": "60 a 220 MB",
        "observacao": "Todas as funções possuem alternativa automática em OpenCV/NumPy caso SciPy/skimage não estejam no APK.",
    },
    {
        "categoria": "Detecção Anatômica Local (MediaPipe / TFLite)",
        "exemplos": "FaceMesh 478 pontos, Pose 33 marcos (19 articulações), Mãos 21 pontos, SelfieSegmentation",
        "viabilidade_android_cpu": "Ativo offline no Desktop/Linux; no Android requer tflite-runtime ou MediaPipe AAR",
        "impacto_apk": "+8 a 25 MB no APK (pesos .tflite embutidos)",
        "ram_estimada": "110 a 260 MB em ARM64",
        "observacao": "No pacote desktop do MediaPipe os pesos .tflite já vêm embutidos; nenhuma foto sai do dispositivo.",
    },
    {
        "categoria": "IA Generativa Pesada (Stable Diffusion, SDXL, Flux, ControlNet)",
        "exemplos": "Difusão latente completa em PyTorch",
        "viabilidade_android_cpu": "INVIÁVEL na CPU de smartphone Android",
        "impacto_apk": "+2.5 a 8 GB (incompatível com limite de APK/Play Store)",
        "ram_estimada": "4 a 16 GB de RAM/VRAM contínua",
        "observacao": "OpenCV, Pillow, NumPy, SciPy e scikit-image não são IA generativa e não inventam características ausentes.",
    },
]


class GerenciadorBibliotecas:
    """
    1. O que é essa classe: Auditor real de bibliotecas Python e compatibilidade Android CPU.
    2. Para que serve: Consultar requirements.txt, pacotes instalados e runtimes opcionais de IA local.
    3. Como funciona: Usa importlib.metadata e importlib.util para não inventar versões inexistentes.
    4. Limitações: Não instala bibliotecas em tempo de execução dentro de um APK Android pronto.
    """

    def __init__(self, raiz_projeto: Optional[str] = None) -> None:
        self.raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.caminho_req = os.path.join(self.raiz, "requirements.txt")

    def _verificar_pacote_real(self, nome_pip: str) -> Optional[str]:
        """
        Verifica a versão realmente instalada no Python atual sem simular valores.
        """
        candidatos = [nome_pip]
        if nome_pip == "opencv-python-headless":
            candidatos.extend(["opencv-python", "opencv-contrib-python", "cv2"])
        elif nome_pip == "tflite-runtime":
            candidatos.extend(["tflite_runtime", "ai-edge-litert"])
        elif nome_pip == "scikit-image":
            candidatos.extend(["skimage"])

        for cand in candidatos:
            try:
                return importlib.metadata.version(cand)
            except importlib.metadata.PackageNotFoundError:
                continue

        modulo_map = {
            "pillow": "PIL",
            "opencv-python-headless": "cv2",
            "tflite-runtime": "tflite_runtime",
            "scikit-image": "skimage",
            "scipy": "scipy",
            "mediapipe": "mediapipe",
        }
        mod_name = modulo_map.get(nome_pip, nome_pip.replace("-", "_"))
        if importlib.util.find_spec(mod_name) is not None:
            return "presente_sem_metadados"
        return None

    def consultar_bibliotecas(self) -> Dict[str, Any]:
        """
        Retorna a lista real de bibliotecas declaradas em requirements.txt,
        as 6 bibliotecas locais integradas e matriz de viabilidade no Android CPU.
        """
        lista: List[Dict[str, Any]] = []
        vistos = set()

        if os.path.exists(self.caminho_req):
            with open(self.caminho_req, "r", encoding="utf-8") as arq:
                for linha in arq:
                    limpa = linha.strip()
                    if not limpa or limpa.startswith("#"):
                        continue
                    match = re.match(r"^([A-Za-z0-9_\-]+)\s*(?:==|>=|<=|<|>)\s*([^\s#]+)", limpa)
                    nome = match.group(1).lower() if match else limpa.lower()
                    versao_req = match.group(2) if match else "livre"
                    vistos.add(nome)

                    versao_instalada = self._verificar_pacote_real(nome)
                    estado = "instalada" if versao_instalada else "nao_instalada_neste_ambiente"
                    meta = CATALOGO_CONHECIMENTO_BIBLIOTECAS.get(nome, {})
                    lista.append(
                        {
                            "nome": nome,
                            "versao_especificada": versao_req,
                            "versao_instalada": versao_instalada,
                            "estado": estado,
                            "finalidade": meta.get("finalidade", "Dependência Python configurada no projeto."),
                            "arquivos": meta.get("arquivos", []),
                            "compatibilidade_android": meta.get("compatibilidade_android", "Verificar receita p4a."),
                            "erros_conhecidos": meta.get("erros_conhecidos", "Nenhum erro catalogado."),
                        }
                    )

        for opcional in ("mediapipe", "scipy", "scikit-image", "onnxruntime", "tflite-runtime"):
            if opcional in vistos:
                continue
            versao_inst = self._verificar_pacote_real(opcional)
            meta = CATALOGO_CONHECIMENTO_BIBLIOTECAS[opcional]
            lista.append(
                {
                    "nome": opcional,
                    "versao_especificada": (
                        "ambiente desktop/CPU (Android usa fallback/TFLite)"
                        if opcional in ("mediapipe", "scipy", "scikit-image")
                        else "opcional (desativado no APK base)"
                    ),
                    "versao_instalada": versao_inst,
                    "estado": "instalada" if versao_inst else "opcional_nao_instalada",
                    "finalidade": meta["finalidade"],
                    "arquivos": meta["arquivos"],
                    "compatibilidade_android": meta["compatibilidade_android"],
                    "erros_conhecidos": meta["erros_conhecidos"],
                }
            )

        return {
            "python_versao": sys.version.split()[0],
            "bibliotecas": lista,
            "matriz_android_cpu": MATRIZ_VIABILIDADE_ANDROID_CPU,
            "aviso_android": (
                "No Android, Pillow, NumPy e OpenCV são compilados no APK via buildozer.spec (python-for-android). "
                "MediaPipe, SciPy e scikit-image funcionam 100% offline no Python desktop/CPU; para APK Android, "
                "o motor possui fallback automático OpenCV/NumPy e ponte TFLite local em models/local_ai/."
            ),
        }
