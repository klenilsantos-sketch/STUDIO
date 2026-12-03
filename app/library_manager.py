# ==============================================================================
# Nome do arquivo: library_manager.py
# Caminho: /app/library_manager.py
# Finalidade: Consultar e auditar informações reais das bibliotecas Python
#             declaradas em requirements.txt e de possíveis runtimes locais de IA
#             (ONNX Runtime, TFLite, MediaPipe), detalhando compatibilidade real
#             com Android CPU (ARM64/ARMv7), consumo de memória e tamanho de APK.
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
        "finalidade": "Abertura, conversão RGB, exportação e redimensionamento seguro de imagens.",
        "arquivos": ["engine/age_model.py", "engine/segmentation.py", "app/ui_principal.py"],
        "compatibilidade_android": "Compatível via receita python-for-android (código C de codecs).",
        "erros_conhecidos": "Não instalável via pip comum dentro de APK pronto; vai no buildozer.spec.",
    },
    "numpy": {
        "finalidade": "Aceleração matricial em CPU para separação de frequências, filtro bilateral, mapas YCbCr e malhas.",
        "arquivos": [
            "engine/age_model.py",
            "engine/segmentation.py",
            "engine/facial_rejuvenation.py",
            "engine/skin_reconstruction.py",
            "engine/hair_engine.py",
            "engine/body_proportions.py",
            "engine/detail_reconstruction.py",
        ],
        "compatibilidade_android": "Compatível via receita oficial numpy no python-for-android (ARM64/ARMv7).",
        "erros_conhecidos": "Exige compilação NDK ao gerar APK; possui executor Python puro como fallback de testes.",
    },
    "opencv-python-headless": {
        "finalidade": "Remap rápido (cv2.remap), suavização e operações de gradiente em CPU.",
        "arquivos": ["engine/age_model.py", "engine/body_proportions.py"],
        "compatibilidade_android": "No Android utiliza-se a receita 'opencv' no buildozer.spec.",
        "erros_conhecidos": "Aumenta o APK em ~25 a 35 MB e exige compilação C++ NDK no Buildozer.",
    },
    "onnxruntime": {
        "finalidade": "Runtime opcional para executar modelos neurais locais compactos (.onnx) em CPU sem internet.",
        "arquivos": ["engine/local_ai_bridge.py"],
        "compatibilidade_android": "Possível em arm64-v8a com wheel/receita específica; adiciona ~18-35 MB ao APK e exige pesos .onnx.",
        "erros_conhecidos": "Não vem compilado por padrão no python-for-android; exige receita customizada e memória RAM >= 3 GB.",
    },
    "tflite-runtime": {
        "finalidade": "Runtime leve opcional para modelos .tflite (ex.: segmentação selfie/cabelo) em CPU Android.",
        "arquivos": ["engine/local_ai_bridge.py"],
        "compatibilidade_android": "Alta compatibilidade ARM64 (~4-8 MB no APK) quando empacotado com receita p4a.",
        "erros_conhecidos": "Requer arquivo .tflite real em models/local_ai/; sem o arquivo de pesos não realiza inferência.",
    },
}


# Matriz honesta de viabilidade para Android CPU (sem servidor externo e sem GPU dedicada obrigatória)
MATRIZ_VIABILIDADE_ANDROID_CPU: List[Dict[str, str]] = [
    {
        "categoria": "Processamento Matemático CPU (NumPy/OpenCV/Python)",
        "exemplos": "Separação de Frequências, Filtro Bilateral, YCbCr, Inpainting local, Remap geométrico",
        "viabilidade_android_cpu": "Totalmente viável (Em produção neste app)",
        "impacto_apk": "+0 MB extra (usa base Kivy/NumPy/Pillow/OpenCV)",
        "ram_estimada": "45 a 180 MB para fotos até 1080p",
        "observacao": "Executa 100% offline na CPU, sem inventar pixels falsos e respeitando máscaras e articulações.",
    },
    {
        "categoria": "Segmentação Neural Compacta Local (TFLite / ONNX INT8)",
        "exemplos": "SelfieSegmentation, HairMatting leve, FaceMesh 468 pontos (~2 a 12 MB)",
        "viabilidade_android_cpu": "Viável como módulo opcional (Requer receita p4a + arquivo de modelo)",
        "impacto_apk": "+8 a 30 MB no APK",
        "ram_estimada": "110 a 260 MB em ARM64",
        "observacao": "O arquivo engine/local_ai_bridge.py já está pronto para carregar pesos reais quando fornecidos.",
    },
    {
        "categoria": "Restauração Facial Neural Compacta (ONNX Quantizado)",
        "exemplos": "GFPGAN/CodeFormer quantizados INT8 ou FSRCNN leve",
        "viabilidade_android_cpu": "Viável com restrições em aparelhos intermediários/avançados (ARM64 >= 4 GB RAM)",
        "impacto_apk": "+40 a 120 MB apenas para pesos/runtime",
        "ram_estimada": "350 a 900 MB durante inferência",
        "observacao": "Inferência em CPU móvel leva ~2 a 12 segundos por rosto; inviável em aparelhos antigos 32-bit.",
    },
    {
        "categoria": "IA Generativa Pesada (Stable Diffusion, SDXL, Flux, ControlNet)",
        "exemplos": "Difusão latente completa em PyTorch",
        "viabilidade_android_cpu": "INVIAVEL na CPU de smartphone Android",
        "impacto_apk": "+2.5 a 8 GB (incompatível com limite de APK/Play Store)",
        "ram_estimada": "4 a 16 GB de RAM/VRAM contínua",
        "observacao": "PyTorch + CUDA não operam via Buildozer p4a em CPU móvel; causaria travamento (OOM) imediato.",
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
            candidatos.extend(["opencv-python", "cv2"])
        elif nome_pip == "tflite-runtime":
            candidatos.extend(["tflite_runtime", "ai-edge-litert"])

        for cand in candidatos:
            try:
                return importlib.metadata.version(cand)
            except importlib.metadata.PackageNotFoundError:
                continue

        modulo_map = {
            "pillow": "PIL",
            "opencv-python-headless": "cv2",
            "tflite-runtime": "tflite_runtime",
        }
        mod_name = modulo_map.get(nome_pip, nome_pip.replace("-", "_"))
        if importlib.util.find_spec(mod_name) is not None:
            return "presente_sem_metadados"
        return None

    def consultar_bibliotecas(self) -> Dict[str, Any]:
        """
        Retorna a lista real de bibliotecas declaradas em requirements.txt,
        runtimes opcionais de IA local e matriz de viabilidade no Android CPU.
        """
        lista: List[Dict[str, Any]] = []
        vistos = set()

        if os.path.exists(self.caminho_req):
            with open(self.caminho_req, "r", encoding="utf-8") as arq:
                for linha in arq:
                    limpa = linha.strip()
                    if not limpa or limpa.startswith("#"):
                        continue
                    match = re.match(r"^([A-Za-z0-9_\-]+)\s*==\s*([^\s#]+)", limpa)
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

        # Inclui diagnóstico real dos runtimes opcionais de IA local (ONNX/TFLite)
        for opcional in ("onnxruntime", "tflite-runtime"):
            if opcional in vistos:
                continue
            versao_inst = self._verificar_pacote_real(opcional)
            meta = CATALOGO_CONHECIMENTO_BIBLIOTECAS[opcional]
            lista.append(
                {
                    "nome": opcional,
                    "versao_especificada": "opcional (desativado no APK base)",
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
                "No Android, bibliotecas com código nativo (Pillow, NumPy, OpenCV, Kivy e eventual ONNX/TFLite) "
                "precisam ser incluídas na compilação do APK via buildozer.spec e não podem "
                "ser substituídas por pip comum dentro do aparelho."
            ),
        }
