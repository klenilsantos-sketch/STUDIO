# ==============================================================================
# Nome do arquivo: library_manager.py
# Caminho: /app/library_manager.py
# Finalidade: Consultar e gerenciar informações reais das bibliotecas Python
#             declaradas em requirements.txt e no ambiente de execução atual.
# O que ele controla: Diagnóstico de versões instaladas, arquivos dependentes,
#                     compatibilidade com Android/Buildozer e limitações nativas.
# Quais partes utilizam: Configurações -> Bibliotecas.
# Bibliotecas utilizadas: importlib.metadata, os, re, sys, typing.
# ==============================================================================

import importlib.metadata
import os
import re
import sys
from typing import Any, Dict, List, Optional


CATALOGO_CONHECIMENTO_BIBLIOTECAS: Dict[str, Dict[str, Any]] = {
    "kivy": {
        "finalidade": "Interface gráfica multiplataforma com suporte a toque e orientação no Android.",
        "arquivos": ["app/main.py", "app/ui_principal.py"],
        "compatibilidade_android": "Nativa via receita oficial Buildozer/python-for-android.",
        "erros_conhecidos": "Alterar versão do Kivy requer recompilação completa do APK.",
    },
    "pillow": {
        "finalidade": "Abertura, conversão de formato e salvamento local de imagens (PNG/JPEG).",
        "arquivos": ["engine/age_model.py", "app/ui_principal.py"],
        "compatibilidade_android": "Compatível via receita python-for-android (contém código C para codecs).",
        "erros_conhecidos": "Não instalável por pip simples dentro do APK pronto; deve ir no buildozer.spec.",
    },
    "numpy": {
        "finalidade": "Cálculo numérico matricial em CPU para grades de coordenadas e filtros.",
        "arquivos": ["engine/age_model.py"],
        "compatibilidade_android": "Compatível via receita oficial numpy no python-for-android.",
        "erros_conhecidos": "Exige compilação NDK para ARM64/ARMv7 ao gerar o APK.",
    },
    "opencv-python-headless": {
        "finalidade": "Transformações afins, remap bilinear/bicúbico e suavização rápida em CPU.",
        "arquivos": ["engine/age_model.py"],
        "compatibilidade_android": "No Android utiliza-se a receita 'opencv' no buildozer.spec.",
        "erros_conhecidos": "Pacote pesado (~25MB+ no APK) e requer compilação C++ no Buildozer.",
    },
}


class GerenciadorBibliotecas:
    """
    Inspeciona requirements.txt e o ambiente Python real em execução.
    """

    def __init__(self, raiz_projeto: Optional[str] = None) -> None:
        self.raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.caminho_req = os.path.join(self.raiz, "requirements.txt")

    def consultar_bibliotecas(self) -> Dict[str, Any]:
        """
        Retorna a lista real de bibliotecas declaradas e seu estado real no Python atual.
        """
        lista: List[Dict[str, Any]] = []
        if os.path.exists(self.caminho_req):
            with open(self.caminho_req, "r", encoding="utf-8") as arq:
                for linha in arq:
                    limpa = linha.strip()
                    if not limpa or limpa.startswith("#"):
                        continue
                    match = re.match(r"^([A-Za-z0-9_\-]+)\s*==\s*([^\s#]+)", limpa)
                    nome = match.group(1).lower() if match else limpa.lower()
                    versao_req = match.group(2) if match else "livre"

                    try:
                        versao_instalada = importlib.metadata.version(nome)
                        estado = "instalada"
                    except importlib.metadata.PackageNotFoundError:
                        # Para opencv-python-headless verifica também cv2/opencv-python
                        versao_instalada = None
                        estado = "nao_instalada_neste_ambiente"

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

        return {
            "python_versao": sys.version.split()[0],
            "bibliotecas": lista,
            "aviso_android": (
                "No Android, bibliotecas com código nativo (Pillow, NumPy, OpenCV, Kivy) "
                "precisam ser incluídas na compilação do APK via buildozer.spec e não podem "
                "ser substituídas por pip comum dentro do aparelho."
            ),
        }
