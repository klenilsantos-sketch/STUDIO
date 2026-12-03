# ==============================================================================
# Nome do arquivo: zip_exporter.py
# Caminho: /app/zip_exporter.py
# Finalidade: Gerar a documentação viva consolidada do projeto e exportar o
#             Pacote Completo ZIP com os códigos-fonte reais e atuais do
#             STUDIO ANDROID CPU (sem incluir fotos pessoais, senhas ou tokens).
# O que ele controla: Atualização de docs/CONTEXTO_COMPLETO_PARA_IA.md e
#                     empacotamento seguro em arquivo .zip.
# Quais partes utilizam: Configurações -> Documentação e Contexto do Aplicativo.
# Bibliotecas utilizadas: json, os, time, zipfile, typing.
# ==============================================================================

import json
import os
import time
import zipfile
from typing import List, Optional

from engine.age_model import RESTRICOES_MOTOR


DIRETORIOS_PERMITIDOS_ZIP: List[str] = [
    "app",
    "engine",
    "models",
    "storage",
    "tests",
    "docs",
]

ARQUIVOS_RAIZ_PERMITIDOS_ZIP: List[str] = [
    "requirements.txt",
    "buildozer.spec",
]

# Extensões ou pastas privadas jamais incluídas no pacote ZIP
EXTENSOES_PROIBIDAS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".pyc", ".apk", ".aab"}


def gerar_documento_contexto_atualizado(raiz_projeto: str) -> str:
    """
    Nome e finalidade: gerar_documento_contexto_atualizado — Atualiza o arquivo
    docs/CONTEXTO_COMPLETO_PARA_IA.md com a arquitetura atual, arquivos reais,
    restrições do motor e instruções para outra IA compreender e evoluir o app.
    """
    arquivos_encontrados: List[str] = []
    for pasta in DIRETORIOS_PERMITIDOS_ZIP:
        caminho_pasta = os.path.join(raiz_projeto, pasta)
        if not os.path.isdir(caminho_pasta):
            continue
        for raiz, _, arquivos in os.walk(caminho_pasta):
            if "__pycache__" in raiz or "backups" in raiz:
                continue
            for nome in sorted(arquivos):
                ext = os.path.splitext(nome)[1].lower()
                if ext in EXTENSOES_PROIBIDAS:
                    continue
                rel = os.path.relpath(os.path.join(raiz, nome), raiz_projeto).replace("\\", "/")
                arquivos_encontrados.append(rel)

    for arq_raiz in ARQUIVOS_RAIZ_PERMITIDOS_ZIP:
        if os.path.exists(os.path.join(raiz_projeto, arq_raiz)):
            arquivos_encontrados.append(arq_raiz)

    req_txt = ""
    caminho_req = os.path.join(raiz_projeto, "requirements.txt")
    if os.path.exists(caminho_req):
        with open(caminho_req, "r", encoding="utf-8") as f:
            req_txt = f.read()

    linhas = [
        "# DOCUMENTAÇÃO E CONTEXTO COMPLETO — STUDIO ANDROID CPU (v2.0.0)",
        f"Gerado automaticamente em: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 1. Objetivo do Aplicativo",
        "Aplicativo offline para Android desenvolvido em Python (Kivy, Pillow, NumPy, OpenCV) "
        "com motor avançado de transformação, rejuvenescimento facial, reconstrução de pele, "
        "motor capilar, proporções corporais e reconstrução conservadora de detalhes entre 1 e 60 anos, "
        "executado localmente na CPU do aparelho sem servidores nem APIs em nuvem.",
        "",
        "## 2. Estrutura Real de Pastas e Arquivos",
    ]
    for rel in sorted(arquivos_encontrados):
        linhas.append(f"- `{rel}`")

    linhas.extend(
        [
            "",
            "## 3. Pipeline Integrado em 15 Etapas (`engine/age_engine.py`)",
            "1. Receber fotografia e validar idade de origem/destino (1–60) e direção etária bidirecional.",
            "2. Validar máscaras (corporal, muscular, esqueleto incluindo tornozelos, facial/detalhes, cabelo) e articulações.",
            "3. Carregar perfil independente da idade (1–60), calcular razão proporcional relativa e parâmetros de `storage/engines_config.json`.",
            "4. Verificar informação real disponível nos pixels (anti-alucinação em `engine/segmentation.py`).",
            "5. Construir mapas de proteção estrita das regiões bloqueadas.",
            "6. Executar proporções corporais expandidas e articulações (`engine/body_proportions.py` + `engine/age_model.py`).",
            "7. Executar processamento facial bidirecional em duas escalas (`engine/facial_rejuvenation.py`).",
            "8. Executar reconstrução e equalização luminosa da pele facial/corporal (`engine/skin_reconstruction.py`).",
            "9. Executar motor de cabelo bidirecional (`engine/hair_engine.py`).",
            "10. Executar reconstrução conservadora de detalhes (`engine/detail_reconstruction.py`).",
            "11. Suavizar transições e consultar ponte opcional de IA local (`engine/local_ai_bridge.py`) apenas se runtime e pesos existirem.",
            "12. Preservar áreas bloqueadas e regiões sem máscara com fidelidade absoluta.",
            "13. Avaliar objetivamente a qualidade final (`engine/quality_evaluator.py`) e medir memória (`tracemalloc`).",
            "14. Gerar relatório técnico completo honesto (incluindo matriz de capacidades e qualidade medida).",
            "15. Entregar imagem final processada.",
            "",
            "## 4. Restrições Documentadas do Motor (`engine/age_model.py`)",
        ]
    )
    for r in RESTRICOES_MOTOR:
        linhas.append(f"- **{r['id']}** ({r['titulo']}): {r['o_que_impede']} | Motivo: {r['por_que_existe']}")

    linhas.extend(
        [
            "",
            "## 5. Dependências (`requirements.txt`)",
            "```",
            req_txt.strip(),
            "```",
            "",
            "## 6. Instruções para Testar e Aplicar Alterações",
            "1. Editar qualquer módulo pela Central de Personalização ou configurar módulos em Configurações -> MOTORES DE TRANSFORMAÇÃO.",
            "2. Executar a validação sintática (`ast.parse` + `py_compile`) e os testes unitários (`python3 -m unittest discover -s tests -v`).",
            "3. Criar backup automático antes de aplicar (o sistema faz isso automaticamente).",
            "4. Aplicar a versão aprovada e recarregar o módulo ou reiniciar o aplicativo.",
            "5. Alterações em `requirements.txt`, `buildozer.spec` ou bibliotecas nativas exigem nova compilação do APK.",
            "",
            "## 7. Limitações Conhecidas e Avaliação Honesta de IA Local",
            "- Algoritmos matemáticos locais ajustam proporções, atenuam rugas por separação de frequências, uniformizam pele preservando poros e tratam pigmentação/definição capilar sobre os pixels existentes.",
            "- Regiões sem resolução mínima (lado < 6 px) ou baixo contraste têm a reconstrução de detalhes recusada honestamente sem inventar traços falsos.",
            "- Modelos generativos de difusão/VAE não rodam de forma viável em CPU de celular; `engine/local_ai_bridge.py` suporta apenas modelos compactos ONNX/TFLite quando empacotados e nunca simula IA.",
            "- Nenhuma fotografia pessoal, senha ou token é incluída neste pacote ZIP.",
        ]
    )

    caminho_doc = os.path.join(raiz_projeto, "docs", "CONTEXTO_COMPLETO_PARA_IA.md")
    os.makedirs(os.path.dirname(caminho_doc), exist_ok=True)
    with open(caminho_doc, "w", encoding="utf-8") as arq:
        arq.write("\n".join(linhas))
    return caminho_doc


def gerar_pacote_completo_zip(
    raiz_projeto: Optional[str] = None,
    caminho_saida_zip: Optional[str] = None,
) -> str:
    """
    Nome e finalidade: gerar_pacote_completo_zip — Empacota todos os códigos
    reais e documentação atualizada em um arquivo .zip limpo para download ou
    envio a outra IA.
    """
    raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gerar_documento_contexto_atualizado(raiz)

    if caminho_saida_zip is None:
        caminho_saida_zip = os.path.join(raiz, "storage", "studio_android_cpu_pacote_completo.zip")
    os.makedirs(os.path.dirname(caminho_saida_zip), exist_ok=True)

    with zipfile.ZipFile(caminho_saida_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arq_raiz in ARQUIVOS_RAIZ_PERMITIDOS_ZIP:
            caminho_abs = os.path.join(raiz, arq_raiz)
            if os.path.isfile(caminho_abs):
                zf.write(caminho_abs, arcname=arq_raiz)

        for pasta in DIRETORIOS_PERMITIDOS_ZIP:
            caminho_pasta = os.path.join(raiz, pasta)
            if not os.path.isdir(caminho_pasta):
                continue
            for dir_atual, _, arquivos in os.walk(caminho_pasta):
                if "__pycache__" in dir_atual:
                    continue
                for nome in sorted(arquivos):
                    ext = os.path.splitext(nome)[1].lower()
                    if ext in EXTENSOES_PROIBIDAS or nome.endswith(".zip"):
                        continue
                    caminho_abs = os.path.join(dir_atual, nome)
                    arcname = os.path.relpath(caminho_abs, raiz).replace("\\", "/")
                    zf.write(caminho_abs, arcname=arcname)

    return caminho_saida_zip
