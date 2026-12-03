# ==============================================================================
# Nome do arquivo: customization_center.py
# Caminho: /app/customization_center.py
# Finalidade: Implementar a Central de Personalização e Código-Fonte do
#             STUDIO ANDROID CPU. Permite listar os arquivos reais do projeto,
#             inspecionar funções/dependências via AST, editar separadamente
#             código funcional e código de interface, testar alterações antes
#             de substituir o código em uso e aplicar com backup automático.
# O que ele controla: Catálogo real de arquivos, testes sintáticos/unitários,
#                     fluxo Salvar -> Testar -> Backup -> Aplicar -> Recarregar.
# Quais partes utilizam: Tela de Configurações -> Central de Personalização.
# Quais arquivos chama: app/backup_manager.py.
# Bibliotecas utilizadas: ast, importlib, json, os, py_compile, subprocess, sys, tempfile, typing.
# ==============================================================================

import ast
import difflib
import hashlib
import importlib
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import uuid
from typing import Any, Dict, List, Optional

from app.backup_manager import GerenciadorBackups
from app.function_catalog import CatalogoFuncionalCompleto


COMPONENTES_AFETADOS_MOTOR: List[Dict[str, str]] = [
    {"caminho": "engine/age_engine.py", "papel": "Controlador principal do pipeline em 15 etapas (generate_age_image)"},
    {"caminho": "engine/age_model.py", "papel": "Executor matemático/geométrico pixel a pixel em CPU"},
    {"caminho": "engine/segmentation.py", "papel": "Segmentação YCbCr de pele, rugas, cabelo e verificação anti-alucinação"},
    {"caminho": "engine/vision_mediapipe.py", "papel": "Detecção offline de rosto (478 pts), postura (19 articulações), mãos e segmentação via MediaPipe"},
    {"caminho": "engine/facial_rejuvenation.py", "papel": "Rejuvenescimento facial (separação de frequências, rugas e contorno)"},
    {"caminho": "engine/skin_reconstruction.py", "papel": "Reconstrução da pele (filtro bilateral, YCbCr e pequenas manchas)"},
    {"caminho": "engine/hair_engine.py", "papel": "Motor capilar (volume, contorno, fios brancos e definição preservando brilho)"},
    {"caminho": "engine/body_proportions.py", "papel": "Motor expandido de proporções corporais ancorado em postura e juntas"},
    {"caminho": "engine/detail_reconstruction.py", "papel": "Reconstrução conservadora de detalhes baseada em informação real"},
    {"caminho": "engine/quality_evaluator.py", "papel": "Avaliador automático da qualidade visual (poros, identidade, bordas e bloqueios)"},
    {"caminho": "engine/local_ai_bridge.py", "papel": "Ponte opcional e honesta para modelos locais ONNX/TFLite"},
    {"caminho": "app/engines_manager.py", "papel": "Gerenciador e testador individual dos MOTORES DE TRANSFORMAÇÃO"},
    {"caminho": "app/masks_manager.py", "papel": "Exporta máscaras pintadas (corporal, facial, cabelo, muscular, esqueleto)"},
    {"caminho": "app/joints_manager.py", "papel": "Exporta pontos articulares usados como centros geométricos"},
    {"caminho": "models/age_profiles.json", "papel": "Fornece fatores de regiões e motores independentes (1 a 60 anos)"},
    {"caminho": "app/ui_principal.py", "papel": "Interface Android Kivy que aciona generate_age_image"},
    {"caminho": "app/reports_manager.py", "papel": "Formata relatório técnico, versão do motor e erros"},
    {"caminho": "app/history_manager.py", "papel": "Armazena parâmetros e relatórios das execuções aprovadas"},
]


# Mapeamento real das responsabilidades, pares funcional/interface e natureza de recarga
CATALOGO_ARQUIVOS_PROJETO: List[Dict[str, Any]] = [
    {
        "caminho": "engine/age_engine.py",
        "categoria": "motor",
        "finalidade": "Controlador principal do pipeline em 15 etapas (generate_age_image) e relatórios.",
        "relacionados": ["engine/age_model.py", "engine/segmentation.py", "models/age_profiles.json"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "engine/age_model.py",
        "categoria": "motor",
        "finalidade": "Executor matemático/geométrico base (proporções, malha, interpolação, proteção e 16 restrições).",
        "relacionados": ["engine/age_engine.py", "models/anatomical_definitions.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "engine/segmentation.py",
        "categoria": "motor",
        "finalidade": "Detector YCbCr de pele, mapa direcional de rugas, sub-regiões faciais, cabelo e checagem anti-alucinação.",
        "relacionados": ["engine/age_engine.py", "engine/vision_mediapipe.py", "engine/facial_rejuvenation.py", "engine/skin_reconstruction.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "engine/vision_mediapipe.py",
        "categoria": "motor",
        "finalidade": "Visão computacional offline via MediaPipe (Pose 33 marcos -> 19 articulações, FaceMesh 478 pontos, Mãos e SelfieSegmentation).",
        "relacionados": ["engine/age_engine.py", "engine/segmentation.py", "app/joints_manager.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "engine/facial_rejuvenation.py",
        "categoria": "motor",
        "finalidade": "Rejuvenescimento facial: separação de frequências, redução de rugas, contorno e preservação de poros/olhos.",
        "relacionados": ["engine/age_engine.py", "engine/segmentation.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "engine/skin_reconstruction.py",
        "categoria": "motor",
        "finalidade": "Tratamento e reconstrução da pele: bilateral preservando poros, YCbCr e pequenas manchas locais.",
        "relacionados": ["engine/age_engine.py", "engine/segmentation.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "engine/hair_engine.py",
        "categoria": "motor",
        "finalidade": "Motor de cabelo: volume, contorno, pigmentação/fios brancos com preservação de brilho e nitidez de fios.",
        "relacionados": ["engine/age_engine.py", "engine/segmentation.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "engine/body_proportions.py",
        "categoria": "motor",
        "finalidade": "Motor expandido de proporções corporais com validação de visibilidade por postura e juntas.",
        "relacionados": ["engine/age_engine.py", "engine/age_model.py", "models/anatomical_definitions.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "engine/detail_reconstruction.py",
        "categoria": "motor",
        "finalidade": "Reconstrução de detalhes (olhos, lábios, mãos, pés, transições) recusando invenção sem sinal real.",
        "relacionados": ["engine/age_engine.py", "engine/segmentation.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "engine/local_ai_bridge.py",
        "categoria": "motor",
        "finalidade": "Ponte honesta para modelos locais ONNX/TFLite em CPU (sem simulação nem dependência de nuvem).",
        "relacionados": ["engine/age_engine.py", "app/engines_manager.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "engine/quality_evaluator.py",
        "categoria": "motor",
        "finalidade": "Avaliador automático de qualidade (preservação de poros, identidade, bordas, iluminação e bloqueios).",
        "relacionados": ["engine/age_engine.py", "app/reports_manager.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "app/engines_manager.py",
        "categoria": "funcoes",
        "finalidade": "Gerenciador dos MOTORES DE TRANSFORMAÇÃO: ativação, parâmetros, tracemalloc e testes por módulo.",
        "relacionados": ["storage/engines_config.json", "engine/age_engine.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "app/masks_manager.py",
        "categoria": "funcoes",
        "finalidade": "Lógica completa das 53 máscaras anatômicas, pincéis, margens, proteção e desfazer/refazer.",
        "relacionados": ["app/ui_principal.py", "models/anatomical_definitions.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": "app/ui_principal.py",
    },
    {
        "caminho": "app/joints_manager.py",
        "categoria": "funcoes",
        "finalidade": "Lógica dos 19 pontos de articulação, arraste, precisão e bloqueio.",
        "relacionados": ["app/ui_principal.py", "models/anatomical_definitions.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": "app/ui_principal.py",
    },
    {
        "caminho": "models/age_profiles_generator.py",
        "categoria": "configuracoes",
        "finalidade": "Gerador e restaurador dos 60 perfis independentes de parâmetros por idade (1 a 60 anos).",
        "relacionados": ["models/age_profiles.json", "engine/age_engine.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "models/anatomical_definitions.py",
        "categoria": "configuracoes",
        "finalidade": "Definições oficiais de regiões anatômicas, posturas corporais e pontos articulares.",
        "relacionados": ["app/masks_manager.py", "app/joints_manager.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "app/ui_principal.py",
        "categoria": "interfaces",
        "finalidade": "Interface visual Kivy da tela principal, controles de máscara, articulações e resultado.",
        "relacionados": ["app/main.py", "engine/age_engine.py"],
        "tipo_recarga": "reinicializacao_ui",
        "par_funcional": "app/masks_manager.py",
    },
    {
        "caminho": "app/main.py",
        "categoria": "principal",
        "finalidade": "Inicialização direta do aplicativo Kivy Android com recuperação segura contra falhas.",
        "relacionados": ["app/ui_principal.py", "app/backup_manager.py"],
        "tipo_recarga": "reinicializacao_app",
        "par_interface": None,
    },
    {
        "caminho": "app/reports_manager.py",
        "categoria": "funcoes",
        "finalidade": "Formatação e preparação para cópia dos relatórios de erros e técnicos.",
        "relacionados": ["engine/age_engine.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "app/history_manager.py",
        "categoria": "funcoes",
        "finalidade": "Gerenciamento do histórico técnico de configurações (sem armazenamento de fotos).",
        "relacionados": ["storage/history.json"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "app/customization_center.py",
        "categoria": "funcoes",
        "finalidade": "Central de inspeção, Editor do Motor, testes reais, diff e aplicação com backup.",
        "relacionados": ["app/backup_manager.py", "app/function_catalog.py"],
        "tipo_recarga": "reinicializacao_app",
        "par_interface": None,
    },
    {
        "caminho": "app/function_catalog.py",
        "categoria": "funcoes",
        "finalidade": "Catálogo completo organizado por categorias (A..K) e funções reais auditadas via AST/TS.",
        "relacionados": ["app/customization_center.py", "app/backup_manager.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "app/function_creator.py",
        "categoria": "funcoes",
        "finalidade": "Criação, validação e registro seguro de novas funções em app/plugins/.",
        "relacionados": ["storage/functions_registry.json", "app/backup_manager.py"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "app/backup_manager.py",
        "categoria": "funcoes",
        "finalidade": "Backups versionados por categoria e recuperação automática contra falhas de boot.",
        "relacionados": ["storage/recovery_manifest.json"],
        "tipo_recarga": "reinicializacao_app",
        "par_interface": None,
    },
    {
        "caminho": "app/library_manager.py",
        "categoria": "funcoes",
        "finalidade": "Inspeção de bibliotecas Python, versões e compatibilidade real com Android.",
        "relacionados": ["requirements.txt", "buildozer.spec"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "app/zip_exporter.py",
        "categoria": "funcoes",
        "finalidade": "Exportação do pacote completo ZIP com documentação atualizada e códigos reais.",
        "relacionados": ["docs/ARQUITETURA_E_LIMITACOES.md"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "requirements.txt",
        "categoria": "dependencias",
        "finalidade": "Lista oficial de bibliotecas Python necessárias no Android e desktop.",
        "relacionados": ["buildozer.spec"],
        "tipo_recarga": "requer_recompilacao_apk",
        "par_interface": None,
    },
    {
        "caminho": "buildozer.spec",
        "categoria": "dependencias",
        "finalidade": "Configuração de compilação do APK Android via Buildozer/python-for-android.",
        "relacionados": ["requirements.txt"],
        "tipo_recarga": "requer_recompilacao_apk",
        "par_interface": None,
    },
]


class CentralPersonalizacao:
    """
    Controlador responsável por inspecionar, pesquisar, testar com imagem real de
    demonstração, comparar versões (diff), fazer backup e aplicar alterações no
    Motor de Geração de Imagens e nos demais arquivos-fonte do projeto.
    """

    def __init__(self, raiz_projeto: Optional[str] = None) -> None:
        self.raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.backups = GerenciadorBackups(self.raiz)
        self.dir_versoes_motor = os.path.join(self.raiz, "storage", "engine_versions")
        self.arquivo_versoes_motor = os.path.join(self.raiz, "storage", "engine_versions.json")
        self.dir_baseline_motor = os.path.join(self.raiz, "storage", "engine_baseline")

    def _hash_texto(self, texto: str) -> str:
        return hashlib.sha256(texto.encode("utf-8")).hexdigest()[:12]

    def _ler_arquivo_projeto(self, caminho_rel: str) -> str:
        destino = self.backups._resolver_caminho_seguro(caminho_rel)
        with open(destino, "r", encoding="utf-8") as arq:
            return arq.read()

    def _garantir_baseline_e_historico_motor(self) -> None:
        """
        Preserva uma cópia limpa do motor original documentado em storage/engine_baseline/
        e inicializa storage/engine_versions.json caso ainda não exista.
        """
        os.makedirs(self.dir_baseline_motor, exist_ok=True)
        os.makedirs(self.dir_versoes_motor, exist_ok=True)

        pares = ("engine/age_model.py", "engine/age_engine.py")
        baseline_model = os.path.join(self.dir_baseline_motor, "age_model.py")
        baseline_engine = os.path.join(self.dir_baseline_motor, "age_engine.py")

        if not os.path.exists(baseline_model) or not os.path.exists(baseline_engine):
            if os.path.exists(self.backups._resolver_caminho_seguro(pares[0])):
                shutil.copy2(self.backups._resolver_caminho_seguro(pares[0]), baseline_model)
            if os.path.exists(self.backups._resolver_caminho_seguro(pares[1])):
                shutil.copy2(self.backups._resolver_caminho_seguro(pares[1]), baseline_engine)

        if not os.path.exists(self.arquivo_versoes_motor):
            hashes: Dict[str, str] = {}
            versao_atual = "1.1.0"
            for rel in pares:
                caminho_abs = self.backups._resolver_caminho_seguro(rel)
                if os.path.exists(caminho_abs):
                    conteudo = self._ler_arquivo_projeto(rel)
                    hashes[rel] = self._hash_texto(conteudo)
                    if rel == "engine/age_model.py":
                        m = re.search(r'VERSAO_MOTOR(?:\s*:\s*str)?\s*=\s*["\']([^"\']+)["\']', conteudo)
                        if m:
                            versao_atual = m.group(1)

            versao_id = "eng_v_original"
            pasta_snap = os.path.join(self.dir_versoes_motor, versao_id)
            os.makedirs(pasta_snap, exist_ok=True)
            for rel in pares:
                caminho_abs = self.backups._resolver_caminho_seguro(rel)
                if os.path.exists(caminho_abs):
                    shutil.copy2(caminho_abs, os.path.join(pasta_snap, os.path.basename(rel)))

            inicial = [
                {
                    "id": versao_id,
                    "versao_motor": versao_atual,
                    "titulo": f"Versão original documentada ({versao_atual})",
                    "motivo": "Base inicial completa com as 16 restrições centralizadas e docstrings em 11 pontos",
                    "criado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "backup_id": None,
                    "arquivos_alterados": list(pares),
                    "hashes": hashes,
                    "diferenca_resumo": "Versão inicial preservada.",
                }
            ]
            with open(self.arquivo_versoes_motor, "w", encoding="utf-8") as arq:
                json.dump(inicial, arq, ensure_ascii=False, indent=2)

    def _analisar_ast_python(self, codigo: str) -> Dict[str, Any]:
        """
        Extrai funções, classes e importações diretamente da árvore sintática (AST)
        do arquivo Python real sem executar código arbitrário.
        """
        arvore = ast.parse(codigo)
        funcoes: List[str] = []
        classes: List[str] = []
        dependencias: List[str] = []

        for no in ast.walk(arvore):
            if isinstance(no, ast.FunctionDef):
                funcoes.append(no.name)
            elif isinstance(no, ast.ClassDef):
                classes.append(no.name)
            elif isinstance(no, ast.Import):
                for alias in no.names:
                    dependencias.append(alias.name)
            elif isinstance(no, ast.ImportFrom) and no.module:
                dependencias.append(no.module)

        return {
            "funcoes": sorted(set(funcoes)),
            "classes": sorted(set(classes)),
            "dependencias": sorted(set(dependencias)),
        }

    def _parsear_secoes_docstring(self, doc: str) -> Dict[str, str]:
        """
        Separa itens numerados (1. a 11.) da docstring explicativa em português.
        """
        secoes: Dict[str, str] = {}
        if not doc:
            return secoes
        chave_atual: Optional[str] = None
        for linha in doc.splitlines():
            limpa = linha.strip()
            m = re.match(r"^(\d{1,2})\.\s*(.+)$", limpa)
            if m:
                chave_atual = m.group(1)
                secoes[chave_atual] = m.group(2).strip()
            elif chave_atual and limpa:
                secoes[chave_atual] = f"{secoes[chave_atual]} {limpa}"
        return secoes

    def _extrair_funcoes_detalhadas(self, codigo: str) -> List[Dict[str, Any]]:
        """
        Extrai assinatura, linhas, docstring em 11 pontos e código completo de
        todas as funções de módulo e métodos de classe via AST.
        """
        arvore = ast.parse(codigo)
        linhas = codigo.splitlines()
        resultado: List[Dict[str, Any]] = []

        def adicionar_funcao(no: ast.FunctionDef, classe_pai: Optional[str]) -> None:
            nome_completo = f"{classe_pai}.{no.name}" if classe_pai else no.name
            linha_ini = int(no.lineno)
            linha_fim = int(getattr(no, "end_lineno", no.lineno))
            trecho = "\n".join(linhas[linha_ini - 1 : linha_fim])
            args_txt = ast.unparse(no.args)
            ret_txt = f" -> {ast.unparse(no.returns)}" if no.returns is not None else ""
            assinatura_raw = f"def {no.name}({args_txt}){ret_txt}"
            doc = ast.get_docstring(no) or ""
            resultado.append(
                {
                    "nome": no.name,
                    "nome_completo": nome_completo,
                    "classe_pai": classe_pai,
                    "assinatura": assinatura_raw,
                    "linha_inicio": linha_ini,
                    "linha_fim": linha_fim,
                    "docstring_completa": doc,
                    "secoes_doc": self._parsear_secoes_docstring(doc),
                    "codigo_funcao": trecho,
                }
            )

        for no in arvore.body:
            if isinstance(no, ast.FunctionDef):
                adicionar_funcao(no, None)
            elif isinstance(no, ast.ClassDef):
                for item in no.body:
                    if isinstance(item, ast.FunctionDef):
                        adicionar_funcao(item, no.name)

        return resultado

    def _extrair_atribuicao_ast(self, arvore: ast.Module, nome_alvo: str) -> Any:
        """
        Lê com segurança o valor literal de constantes (VERSAO_MOTOR,
        REGRAS_MOTOR_CONFIG, RESTRICOES_MOTOR) sem executar código do arquivo.
        """
        for no in arvore.body:
            alvo_ok = False
            valor_no: Optional[ast.AST] = None
            if isinstance(no, ast.Assign):
                for tgt in no.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == nome_alvo:
                        alvo_ok = True
                        valor_no = no.value
                        break
            elif isinstance(no, ast.AnnAssign):
                if isinstance(no.target, ast.Name) and no.target.id == nome_alvo:
                    alvo_ok = True
                    valor_no = no.value
            if alvo_ok and valor_no is not None:
                try:
                    return ast.literal_eval(valor_no)
                except Exception:
                    return None
        return None

    def inspecionar_arquivo_detalhado(
        self,
        caminho_rel: str,
        codigo_opcional: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Retorna documentação detalhada em português de qualquer arquivo do projeto,
        incluindo funções, docstrings em 11 pontos, restrições do motor e arquivos afetados.
        """
        codigo = codigo_opcional if codigo_opcional is not None else self._ler_arquivo_projeto(caminho_rel)
        linhas = codigo.splitlines()

        cabecalho: List[str] = []
        for linha in linhas[:60]:
            s = linha.strip()
            if s.startswith("#"):
                texto = s.lstrip("#").strip()
                if texto and not set(texto) <= {"=", "-"}:
                    cabecalho.append(texto)
            elif s:
                break

        meta = next((m for m in CATALOGO_ARQUIVOS_PROJETO if m["caminho"] == caminho_rel), None)
        if caminho_rel in ("engine/age_model.py", "engine/age_engine.py"):
            afetados = COMPONENTES_AFETADOS_MOTOR
        elif meta:
            afetados = [{"caminho": r, "papel": "Módulo relacionado"} for r in meta.get("relacionados", [])]
        else:
            afetados = []

        funcoes_detalhadas: List[Dict[str, Any]] = []
        classes: List[str] = []
        dependencias: List[str] = []
        versao_motor: Optional[str] = None
        restricoes: Optional[List[Dict[str, Any]]] = None
        regras_config: Optional[Dict[str, Any]] = None

        if caminho_rel.endswith(".py"):
            try:
                arvore = ast.parse(codigo)
                analise = self._analisar_ast_python(codigo)
                classes = analise["classes"]
                dependencias = analise["dependencias"]
                funcoes_detalhadas = self._extrair_funcoes_detalhadas(codigo)

                val_ver = self._extrair_atribuicao_ast(arvore, "VERSAO_MOTOR")
                if isinstance(val_ver, str):
                    versao_motor = val_ver
                val_rest = self._extrair_atribuicao_ast(arvore, "RESTRICOES_MOTOR")
                if isinstance(val_rest, list):
                    restricoes = val_rest
                val_cfg = self._extrair_atribuicao_ast(arvore, "REGRAS_MOTOR_CONFIG")
                if isinstance(val_cfg, dict):
                    regras_config = val_cfg
            except SyntaxError:
                pass

        if versao_motor is None and caminho_rel == "engine/age_engine.py":
            try:
                cod_model = self._ler_arquivo_projeto("engine/age_model.py")
                val_ver = self._extrair_atribuicao_ast(ast.parse(cod_model), "VERSAO_MOTOR")
                if isinstance(val_ver, str):
                    versao_motor = val_ver
            except Exception:
                pass

        return {
            "caminho": caminho_rel,
            "linhas": len(linhas),
            "cabecalho_comentarios": cabecalho,
            "versao_motor": versao_motor,
            "funcoes_detalhadas": funcoes_detalhadas,
            "classes": classes,
            "dependencias": dependencias,
            "restricoes": restricoes,
            "regras_config": regras_config,
            "componentes_afetados": afetados,
        }

    def substituir_funcao_codigo(
        self,
        caminho_rel: str,
        nome_funcao_completo: str,
        novo_codigo_funcao: str,
        codigo_base: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Substitui com segurança somente uma função específica dentro de um arquivo Python,
        preservando todo o restante do arquivo sem precisar reescrevê-lo inteiro.
        """
        base = codigo_base if codigo_base is not None else self._ler_arquivo_projeto(caminho_rel)
        try:
            arvore = ast.parse(base)
        except SyntaxError as exc:
            return {"sucesso": False, "erro": f"O arquivo base possui erro de sintaxe na linha {exc.lineno}: {exc.msg}"}

        alvo_node: Optional[ast.FunctionDef] = None
        for no in arvore.body:
            if isinstance(no, ast.FunctionDef) and no.name == nome_funcao_completo:
                alvo_node = no
                break
            if isinstance(no, ast.ClassDef):
                for item in no.body:
                    if isinstance(item, ast.FunctionDef) and f"{no.name}.{item.name}" == nome_funcao_completo:
                        alvo_node = item
                        break
                if alvo_node is not None:
                    break

        if alvo_node is None:
            return {"sucesso": False, "erro": f"Função '{nome_funcao_completo}' não encontrada em {caminho_rel}."}

        dedentado = textwrap.dedent(novo_codigo_funcao).strip("\n")
        try:
            arvore_fn = ast.parse(dedentado)
        except SyntaxError as exc:
            return {"sucesso": False, "erro": f"Erro de sintaxe na função editada (linha {exc.lineno}): {exc.msg}"}

        if not arvore_fn.body or not isinstance(arvore_fn.body[0], ast.FunctionDef):
            return {"sucesso": False, "erro": "O código informado deve começar com uma definição 'def nome(...):'."}

        indent = " " * int(alvo_node.col_offset)
        linhas_novas = [
            f"{indent}{ln}" if ln.strip() else ""
            for ln in dedentado.splitlines()
        ]

        linhas_base = base.splitlines()
        inicio = int(alvo_node.lineno) - 1
        fim = int(getattr(alvo_node, "end_lineno", alvo_node.lineno))
        montado = "\n".join(linhas_base[:inicio] + linhas_novas + linhas_base[fim:])
        if base.endswith("\n") and not montado.endswith("\n"):
            montado += "\n"

        try:
            ast.parse(montado)
        except SyntaxError as exc:
            return {"sucesso": False, "erro": f"Falha ao integrar a função ao arquivo (linha {exc.lineno}): {exc.msg}"}

        return {
            "sucesso": True,
            "nome_funcao": nome_funcao_completo,
            "codigo_atualizado": montado,
        }

    def testar_motor_completo(
        self,
        codigo_age_model: Optional[str] = None,
        codigo_age_engine: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executa um teste REAL e isolado do Motor de Geração de Imagens sobre uma
        imagem sintética de demonstração 32x32 RGB (nunca usa fotos pessoais):
          1. Valida sintaxe e compilação de age_model.py e age_engine.py.
          2. Verifica presença de funções e constantes obrigatórias.
          3. Garante que regras obrigatórias de proteção não foram desativadas.
          4. Testa rejeição de parâmetros inválidos (idade 99 -> ValueError capturado).
          5. Executa transformação geométrica real com máscaras e articulações.
          6. Confirma pixel a pixel que a área bloqueada ficou 100% intacta e a
             área editada sofreu transformação geométrica real.
        """
        cod_model = codigo_age_model if codigo_age_model is not None else self._ler_arquivo_projeto("engine/age_model.py")
        cod_engine = codigo_age_engine if codigo_age_engine is not None else self._ler_arquivo_projeto("engine/age_engine.py")

        checks: List[Dict[str, Any]] = []
        erros: List[str] = []
        avisos: List[str] = []

        # Passo 1: validação sintática rápida antes da cópia isolada
        for nome_arq, conteudo in (("engine/age_model.py", cod_model), ("engine/age_engine.py", cod_engine)):
            try:
                ast.parse(conteudo)
            except SyntaxError as exc:
                erros.append(f"Erro de sintaxe em {nome_arq} linha {exc.lineno}: {exc.msg}")
                checks.append({
                    "id": f"sintaxe_{nome_arq}",
                    "titulo": f"Sintaxe e compilação ({nome_arq})",
                    "aprovado": False,
                    "detalhe": erros[-1],
                })
                return {
                    "aprovado": False,
                    "versao_motor_testada": "indefinida",
                    "mensagem": "Teste reprovado por erro de sintaxe no código do motor.",
                    "checks": checks,
                    "erros": erros,
                    "avisos": avisos,
                }

        checks.append({
            "id": "sintaxe_ok",
            "titulo": "1. Sintaxe Python de engine/age_model.py e engine/age_engine.py",
            "aprovado": True,
            "detalhe": "Árvore sintática AST válida nos dois arquivos do motor.",
        })

        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(os.path.join(self.raiz, "engine"), os.path.join(tmp, "engine"))
            shutil.copytree(os.path.join(self.raiz, "models"), os.path.join(tmp, "models"))
            with open(os.path.join(tmp, "engine", "age_model.py"), "w", encoding="utf-8") as f:
                f.write(cod_model)
            with open(os.path.join(tmp, "engine", "age_engine.py"), "w", encoding="utf-8") as f:
                f.write(cod_engine)

            # Passo 1b: compilar bytecode
            for rel in ("engine/age_model.py", "engine/age_engine.py"):
                try:
                    py_compile.compile(os.path.join(tmp, rel), doraise=True)
                except py_compile.PyCompileError as exc:
                    erros.append(f"Erro ao compilar bytecode de {rel}: {exc.msg}")
                    checks.append({
                        "id": "bytecode",
                        "titulo": "2. Compilação em bytecode Python",
                        "aprovado": False,
                        "detalhe": erros[-1],
                    })
                    return {
                        "aprovado": False,
                        "versao_motor_testada": "indefinida",
                        "mensagem": "Teste reprovado na compilação em bytecode.",
                        "checks": checks,
                        "erros": erros,
                        "avisos": avisos,
                    }

            script_teste = textwrap.dedent(
                """
                import json
                import sys
                sys.path.insert(0, ".")
                from engine import age_model, age_engine

                resultado = {"checks": [], "erros": [], "avisos": [], "versao_motor_testada": getattr(age_model, "VERSAO_MOTOR", "?")}

                # Check A: Símbolos e regras obrigatórias
                obrigatorios_model = [
                    "VERSAO_MOTOR", "REGRAS_MOTOR_CONFIG", "RESTRICOES_MOTOR",
                    "AgeModelExecutor", "aplicar_restricoes_de_seguranca",
                    "calcular_peso_protecao_pixel", "interpolar_bilinear_grade",
                ]
                faltando = [s for s in obrigatorios_model if not hasattr(age_model, s)]
                if not hasattr(age_engine, "generate_age_image"):
                    faltando.append("age_engine.generate_age_image")
                if faltando:
                    resultado["erros"].append(f"Símbolos obrigatórios ausentes: {', '.join(faltando)}")
                    resultado["checks"].append({"id": "simbolos", "titulo": "2. Funções e estrutura obrigatória", "aprovado": False, "detalhe": resultado["erros"][-1]})
                    print(json.dumps(resultado, ensure_ascii=False))
                    sys.exit(0)
                resultado["checks"].append({"id": "simbolos", "titulo": "2. Funções, classes e dependências do motor", "aprovado": True, "detalhe": f"Versão carregada: {age_model.VERSAO_MOTOR}"})

                # Check B: Regras obrigatórias de segurança não podem ser contornadas
                cfg = getattr(age_model, "REGRAS_MOTOR_CONFIG", {})
                protecao_ativa = bool(cfg.get("protecao_obrigatoria_bloqueadas", False))
                peso_bloq = float(age_model.calcular_peso_protecao_pixel(1.0, 1.0, 0.05, 0.6))
                esc_min = float(cfg.get("escala_minima_segura", 0.0))
                if not protecao_ativa or peso_bloq > 0.0001 or esc_min <= 0.2:
                    msg = "Violação de regra obrigatória: proteção de áreas bloqueadas ou escala mínima segura foi desativada."
                    resultado["erros"].append(msg)
                    resultado["checks"].append({"id": "protecao_obrigatoria", "titulo": "3. Regras obrigatórias de proteção e segurança", "aprovado": False, "detalhe": msg})
                else:
                    resultado["checks"].append({"id": "protecao_obrigatoria", "titulo": "3. Regras obrigatórias de proteção e segurança", "aprovado": True, "detalhe": "Proteção contra áreas bloqueadas e escala <= 0 mantida ativa."})

                # Check C: Parâmetros inválidos devem gerar erro controlado (não travar)
                grade_demo = [
                    [((x * 7 + y * 3) % 255, (y * 9 + 15) % 255, (x * 11 + 40) % 255) for x in range(32)]
                    for y in range(32)
                ]
                res_err = age_engine.generate_age_image(grade_demo, None, 99, [], [], {})
                if res_err.get("sucesso") is False and res_err.get("relatorio_erro", {}).get("ocorreu_erro") is True:
                    resultado["checks"].append({"id": "validacao_erro", "titulo": "4. Tratamento de parâmetros inválidos (idade 99)", "aprovado": True, "detalhe": "Erro capturado e estruturado corretamente."})
                else:
                    msg = "Motor aceitou idade inválida 99 ou não gerou relatório de erro estruturado."
                    resultado["erros"].append(msg)
                    resultado["checks"].append({"id": "validacao_erro", "titulo": "4. Tratamento de parâmetros inválidos (idade 99)", "aprovado": False, "detalhe": msg})

                # Check D: Execução real na foto sintética 32x32 com máscara editável + máscara bloqueada + articulação
                mascaras_demo = [
                    {
                        "id_regiao": "tronco",
                        "grupo_parametro": "tronco",
                        "ativa": True,
                        "bloqueada": False,
                        "centro_x": 0.75,
                        "centro_y": 0.50,
                        "raio_x": 0.18,
                        "raio_y": 0.28,
                        "margem_px": 2,
                        "suavizacao_borda": 0.6,
                        "tolerancia": 0.05,
                        "intensidade": 1.0,
                        "limite_deformacao": 0.28,
                    },
                    {
                        "id_regiao": "cabeca",
                        "grupo_parametro": "cabeca",
                        "ativa": True,
                        "bloqueada": True,
                        "centro_x": 0.22,
                        "centro_y": 0.25,
                        "raio_x": 0.15,
                        "raio_y": 0.15,
                        "margem_px": 2,
                    },
                ]
                articulacoes_demo = [
                    {"id_ponto": "centro_tronco", "regiao_associada": "tronco", "x": 0.75, "y": 0.50, "excluido": False},
                ]
                res_ok = age_engine.generate_age_image(
                    photo=grade_demo,
                    source_age=30,
                    target_age=6,
                    masks=mascaras_demo,
                    joints=articulacoes_demo,
                    options={"intensidade_global": 1.0},
                )
                if not res_ok.get("sucesso") or not res_ok.get("imagem"):
                    msg = f"Falha na execução real do motor: {res_ok.get('relatorio_erro', {}).get('causa_identificada', 'erro desconhecido')}"
                    resultado["erros"].append(msg)
                    resultado["checks"].append({"id": "execucao_real", "titulo": "5. Geração real em imagem de demonstração", "aprovado": False, "detalhe": msg})
                else:
                    img_out = res_ok["imagem"]
                    pixels_bloq_alterados = 0
                    for py in range(6, 10):
                        for px in range(5, 9):
                            if tuple(img_out[py][px]) != tuple(grade_demo[py][px]):
                                pixels_bloq_alterados += 1

                    pixels_edit_alterados = 0
                    for py in range(10, 22):
                        for px in range(20, 29):
                            if tuple(img_out[py][px]) != tuple(grade_demo[py][px]):
                                pixels_edit_alterados += 1

                    if pixels_bloq_alterados > 0:
                        msg = f"Região bloqueada sofreu alteração indevida em {pixels_bloq_alterados} pixel(s)."
                        resultado["erros"].append(msg)
                        resultado["checks"].append({"id": "protecao_pixels", "titulo": "5. Preservação absoluta de pixels bloqueados", "aprovado": False, "detalhe": msg})
                    elif pixels_edit_alterados == 0:
                        msg = "Nenhum pixel foi transformado dentro da máscara editável de demonstração."
                        resultado["erros"].append(msg)
                        resultado["checks"].append({"id": "execucao_real", "titulo": "5. Transformação geométrica real de pixels", "aprovado": False, "detalhe": msg})
                    else:
                        tec = res_ok.get("relatorio_tecnico", {})
                        resultado["checks"].append({
                            "id": "execucao_real",
                            "titulo": "5. Transformação real + proteção de pixels na foto demo (32x32)",
                            "aprovado": True,
                            "detalhe": f"{pixels_edit_alterados} pixels transformados na área mascarada; 0 pixels alterados na área bloqueada.",
                        })
                        resultado["metricas_demo"] = {
                            "resolucao": "32x32",
                            "tempo_ms": tec.get("tempo_processamento_ms", 0),
                            "pixels_editados_alterados": pixels_edit_alterados,
                            "pixels_bloqueados_alterados": pixels_bloq_alterados,
                            "redimensionamentos": tec.get("redimensionamentos_realizados", []),
                            "versao_relatorio": tec.get("versao_motor", "?"),
                        }

                print(json.dumps(resultado, ensure_ascii=False))
                """
            )

            proc = subprocess.run(
                [sys.executable, "-c", script_teste],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode != 0:
                msg = proc.stderr.strip() or proc.stdout.strip() or "Falha ao executar sandbox de teste do motor."
                erros.append(msg)
                checks.append({
                    "id": "sandbox_erro",
                    "titulo": "Execução isolada do motor",
                    "aprovado": False,
                    "detalhe": msg,
                })
                return {
                    "aprovado": False,
                    "versao_motor_testada": "erro",
                    "mensagem": "O motor apresentou falha durante o teste isolado.",
                    "checks": checks,
                    "erros": erros,
                    "avisos": avisos,
                }

            dados_sub = json.loads(proc.stdout.strip() or "{}")
            checks.extend(dados_sub.get("checks", []))
            erros.extend(dados_sub.get("erros", []))
            avisos.extend(dados_sub.get("avisos", []))
            aprovado = len(erros) == 0 and all(c.get("aprovado") for c in checks)

            return {
                "aprovado": aprovado,
                "versao_motor_testada": dados_sub.get("versao_motor_testada", "?"),
                "mensagem": (
                    f"Todos os testes reais do motor v{dados_sub.get('versao_motor_testada', '?')} foram aprovados."
                    if aprovado
                    else "O teste real do motor reprovou a alteração. Corrija os itens indicados antes de aplicar."
                ),
                "checks": checks,
                "erros": erros,
                "avisos": avisos,
                "metricas_demo": dados_sub.get("metricas_demo"),
            }

    def comparar_codigos_motor(
        self,
        codigo_anterior: str,
        codigo_novo: str,
        rotulo_anterior: str = "Versão em uso",
        rotulo_novo: str = "Edição atual",
    ) -> Dict[str, Any]:
        """
        Gera comparação linha a linha (unified diff) para revisar mudanças antes de aplicar.
        """
        linhas_a = codigo_anterior.splitlines(keepends=True)
        linhas_b = codigo_novo.splitlines(keepends=True)
        diff = list(
            difflib.unified_diff(
                linhas_a,
                linhas_b,
                fromfile=rotulo_anterior,
                tofile=rotulo_novo,
                n=3,
            )
        )
        adicoes = sum(1 for ln in diff if ln.startswith("+") and not ln.startswith("+++"))
        remocoes = sum(1 for ln in diff if ln.startswith("-") and not ln.startswith("---"))
        return {
            "tem_diferencas": len(diff) > 0,
            "adicoes": adicoes,
            "remocoes": remocoes,
            "diff_texto": "".join(diff) if diff else "Sem diferenças entre as versões comparadas.",
        }

    def listar_versoes_motor(self) -> List[Dict[str, Any]]:
        self._garantir_baseline_e_historico_motor()
        with open(self.arquivo_versoes_motor, "r", encoding="utf-8") as arq:
            dados = json.load(arq)
        return list(reversed(dados)) if isinstance(dados, list) else []

    def aplicar_motor_completo(
        self,
        codigo_age_model: Optional[str] = None,
        codigo_age_engine: Optional[str] = None,
        motivo: str = "Edição via Editor do Motor de Geração",
    ) -> Dict[str, Any]:
        """
        Testa o motor completo em sandbox com imagem demo -> cria backup automático
        da categoria 'motor' -> aplica os arquivos -> registra versão no histórico
        próprio do motor com resumo de diff.
        """
        self._garantir_baseline_e_historico_motor()
        cod_model = codigo_age_model if codigo_age_model is not None else self._ler_arquivo_projeto("engine/age_model.py")
        cod_engine = codigo_age_engine if codigo_age_engine is not None else self._ler_arquivo_projeto("engine/age_engine.py")

        teste = self.testar_motor_completo(cod_model, cod_engine)
        if not teste.get("aprovado"):
            return {
                "aplicado": False,
                "erro": "As alterações no motor falharam no teste real e não foram aplicadas.",
                "detalhes_teste": teste,
            }

        ant_model = self._ler_arquivo_projeto("engine/age_model.py")
        ant_engine = self._ler_arquivo_projeto("engine/age_engine.py")
        diff_m = self.comparar_codigos_motor(ant_model, cod_model, "anterior/age_model.py", "novo/age_model.py")
        diff_e = self.comparar_codigos_motor(ant_engine, cod_engine, "anterior/age_engine.py", "novo/age_engine.py")

        backup = self.backups.criar_backup(
            categoria="motor",
            motivo=motivo,
            arquivos_especificos=["engine/age_model.py", "engine/age_engine.py"],
            origem="automatico",
        )

        with open(self.backups._resolver_caminho_seguro("engine/age_model.py"), "w", encoding="utf-8") as f:
            f.write(cod_model)
        with open(self.backups._resolver_caminho_seguro("engine/age_engine.py"), "w", encoding="utf-8") as f:
            f.write(cod_engine)

        versao_id = f"eng_{time.strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:5]}"
        pasta_snap = os.path.join(self.dir_versoes_motor, versao_id)
        os.makedirs(pasta_snap, exist_ok=True)
        with open(os.path.join(pasta_snap, "age_model.py"), "w", encoding="utf-8") as f:
            f.write(cod_model)
        with open(os.path.join(pasta_snap, "age_engine.py"), "w", encoding="utf-8") as f:
            f.write(cod_engine)

        versao_str = str(teste.get("versao_motor_testada") or "1.1.0")
        resumo_diff = (
            f"age_model.py: +{diff_m['adicoes']}/-{diff_m['remocoes']} linhas | "
            f"age_engine.py: +{diff_e['adicoes']}/-{diff_e['remocoes']} linhas"
        )
        arquivos_alterados = []
        if diff_m["tem_diferencas"]:
            arquivos_alterados.append("engine/age_model.py")
        if diff_e["tem_diferencas"]:
            arquivos_alterados.append("engine/age_engine.py")
        if not arquivos_alterados:
            arquivos_alterados = ["engine/age_model.py", "engine/age_engine.py"]

        with open(self.arquivo_versoes_motor, "r", encoding="utf-8") as arq:
            lista = json.load(arq)
        nova_entrada = {
            "id": versao_id,
            "versao_motor": versao_str,
            "titulo": f"Motor v{versao_str} — {time.strftime('%d/%m %H:%M')}",
            "motivo": motivo,
            "criado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
            "backup_id": backup["id"],
            "arquivos_alterados": arquivos_alterados,
            "hashes": {
                "engine/age_model.py": self._hash_texto(cod_model),
                "engine/age_engine.py": self._hash_texto(cod_engine),
            },
            "diferenca_resumo": resumo_diff,
        }
        lista.append(nova_entrada)
        with open(self.arquivo_versoes_motor, "w", encoding="utf-8") as arq:
            json.dump(lista, arq, ensure_ascii=False, indent=2)

        status_confirmado = self.reiniciar_e_confirmar_motor()
        return {
            "aplicado": True,
            "backup_id": backup["id"],
            "versao_registro": nova_entrada,
            "status_motor": status_confirmado,
            "componentes_afetados": COMPONENTES_AFETADOS_MOTOR,
            "mensagem": f"Motor v{versao_str} testado, salvo com backup {backup['id']} e recarregado com sucesso.",
        }

    def restaurar_versao_motor(self, versao_id: str) -> Dict[str, Any]:
        """
        Restaura qualquer versão anterior salva no histórico do motor (com backup preventivo).
        """
        self._garantir_baseline_e_historico_motor()
        pasta_snap = os.path.join(self.dir_versoes_motor, versao_id)
        if not os.path.isdir(pasta_snap):
            raise FileNotFoundError(f"Snapshot da versão '{versao_id}' não encontrado.")

        snap_model = os.path.join(pasta_snap, "age_model.py")
        snap_engine = os.path.join(pasta_snap, "age_engine.py")
        cod_model = None
        cod_engine = None
        if os.path.exists(snap_model):
            with open(snap_model, "r", encoding="utf-8") as arq:
                cod_model = arq.read()
        if os.path.exists(snap_engine):
            with open(snap_engine, "r", encoding="utf-8") as arq:
                cod_engine = arq.read()

        return self.aplicar_motor_completo(
            codigo_age_model=cod_model,
            codigo_age_engine=cod_engine,
            motivo=f"Restauração da versão salva {versao_id}",
        )

    def restaurar_motor_original(self) -> Dict[str, Any]:
        """
        Restaura integralmente o código original documentado do motor (storage/engine_baseline/).
        """
        self._garantir_baseline_e_historico_motor()
        base_model = os.path.join(self.dir_baseline_motor, "age_model.py")
        base_engine = os.path.join(self.dir_baseline_motor, "age_engine.py")
        with open(base_model, "r", encoding="utf-8") as arq:
            cod_model = arq.read()
        with open(base_engine, "r", encoding="utf-8") as arq:
            cod_engine = arq.read()
        return self.aplicar_motor_completo(
            codigo_age_model=cod_model,
            codigo_age_engine=cod_engine,
            motivo="Restauração completa do código original do Motor de Geração",
        )

    def ler_arquivos_versao_motor(self, versao_id: str) -> Dict[str, str]:
        self._garantir_baseline_e_historico_motor()
        pasta_snap = os.path.join(self.dir_versoes_motor, versao_id)
        if not os.path.isdir(pasta_snap):
            raise FileNotFoundError(f"Versão '{versao_id}' não encontrada.")
        with open(os.path.join(pasta_snap, "age_model.py"), "r", encoding="utf-8") as arq:
            cod_model = arq.read()
        with open(os.path.join(pasta_snap, "age_engine.py"), "r", encoding="utf-8") as arq:
            cod_engine = arq.read()
        return {
            "engine/age_model.py": cod_model,
            "engine/age_engine.py": cod_engine,
        }

    def reiniciar_e_confirmar_motor(self) -> Dict[str, Any]:
        """
        Recarrega o motor em um processo limpo do Python e confirma exatamente qual
        VERSAO_MOTOR e hashes de código estão ativos no disco agora.
        """
        self._garantir_baseline_e_historico_motor()
        script = textwrap.dedent(
            """
            import hashlib, importlib, json, sys
            sys.path.insert(0, ".")
            from engine import age_model, age_engine
            importlib.reload(age_model)
            importlib.reload(age_engine)
            print(json.dumps({
                "versao_ativa": getattr(age_model, "VERSAO_MOTOR", "1.1.0"),
                "funcoes_carregadas": [
                    name for name in dir(age_model) if not name.startswith("_")
                ][:12],
            }, ensure_ascii=False))
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=self.raiz,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or "Falha ao confirmar reinicialização do motor.")
        dados = json.loads(proc.stdout.strip() or "{}")

        cod_model = self._ler_arquivo_projeto("engine/age_model.py")
        cod_engine = self._ler_arquivo_projeto("engine/age_engine.py")
        return {
            "versao_ativa": dados.get("versao_ativa", "1.1.0"),
            "hashes": {
                "engine/age_model.py": self._hash_texto(cod_model),
                "engine/age_engine.py": self._hash_texto(cod_engine),
            },
            "confirmado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
            "componentes_afetados": COMPONENTES_AFETADOS_MOTOR,
            "tem_original": os.path.exists(os.path.join(self.dir_baseline_motor, "age_model.py")),
        }

    def listar_arquivos_reais(self) -> List[Dict[str, Any]]:
        """
        Lista todos os arquivos reais existentes no projeto com suas funções,
        dependências, finalidade e par funcional/interface.
        """
        itens: List[Dict[str, Any]] = []
        for meta in CATALOGO_ARQUIVOS_PROJETO:
            caminho_abs = os.path.join(self.raiz, meta["caminho"])
            if not os.path.exists(caminho_abs):
                continue
            with open(caminho_abs, "r", encoding="utf-8") as arq:
                conteudo = arq.read()

            analise = {"funcoes": [], "classes": [], "dependencias": []}
            if meta["caminho"].endswith(".py"):
                try:
                    analise = self._analisar_ast_python(conteudo)
                except SyntaxError:
                    pass

            itens.append(
                {
                    **meta,
                    "nome": os.path.basename(meta["caminho"]),
                    "tamanho_bytes": len(conteudo.encode("utf-8")),
                    "linhas": len(conteudo.splitlines()),
                    "funcoes": analise["funcoes"],
                    "classes": analise["classes"],
                    "dependencias": analise["dependencias"],
                }
            )
        return itens

    def testar_codigo(self, caminho_rel: str, novo_codigo: str) -> Dict[str, Any]:
        """
        Nome e finalidade: testar_codigo — Valida sintaxe, compilação em bytecode
        e integridade estrutural de uma alteração antes de gravá-la em definitivo.
        """
        erros: List[str] = []
        avisos: List[str] = []

        if caminho_rel.endswith(".py"):
            try:
                ast.parse(novo_codigo)
            except SyntaxError as exc:
                erros.append(f"Erro de sintaxe Python na linha {exc.lineno}: {exc.msg}")
                return {"aprovado": False, "erros": erros, "avisos": avisos}

            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
                tmp.write(novo_codigo)
                caminho_tmp = tmp.name
            try:
                py_compile.compile(caminho_tmp, doraise=True)
            except py_compile.PyCompileError as exc:
                erros.append(f"Falha ao compilar bytecode Python: {exc.msg}")
            finally:
                if os.path.exists(caminho_tmp):
                    os.remove(caminho_tmp)
        elif caminho_rel.endswith(".json"):
            try:
                json.loads(novo_codigo)
            except json.JSONDecodeError as exc:
                erros.append(f"JSON inválido na linha {exc.lineno}: {exc.msg}")

        return {
            "aprovado": len(erros) == 0,
            "erros": erros,
            "avisos": avisos,
            "mensagem": "Teste sintático e de compilação aprovado." if not erros else "Teste reprovado.",
        }

    def aplicar_alteracao(
        self,
        caminho_rel: str,
        novo_codigo: str,
        motivo: str = "Alteração via Central de Personalização",
    ) -> Dict[str, Any]:
        """
        Executa o fluxo completo: Testar -> Backup automático -> Aplicar no disco.
        Se o teste falhar, a versão funcional anterior permanece intocada.
        """
        if caminho_rel in ("engine/age_model.py", "engine/age_engine.py"):
            kwargs = (
                {"codigo_age_model": novo_codigo}
                if caminho_rel == "engine/age_model.py"
                else {"codigo_age_engine": novo_codigo}
            )
            return self.aplicar_motor_completo(motivo=motivo, **kwargs)

        resultado_teste = self.testar_codigo(caminho_rel, novo_codigo)
        if not resultado_teste["aprovado"]:
            return {
                "aplicado": False,
                "erro": "A alteração falhou nos testes e foi recusada para proteger o aplicativo.",
                "detalhes_teste": resultado_teste,
            }

        meta = next((m for m in CATALOGO_ARQUIVOS_PROJETO if m["caminho"] == caminho_rel), None)
        categoria = meta["categoria"] if meta else "funcoes"
        backup = self.backups.criar_backup(
            categoria=categoria,
            motivo=motivo,
            arquivos_especificos=[caminho_rel],
            origem="automatico",
        )

        caminho_abs = self.backups._resolver_caminho_seguro(caminho_rel)
        os.makedirs(os.path.dirname(caminho_abs), exist_ok=True)
        with open(caminho_abs, "w", encoding="utf-8") as arq:
            arq.write(novo_codigo)

        tipo_recarga = meta["tipo_recarga"] if meta else "recarregavel_python"
        return {
            "aplicado": True,
            "backup_id": backup["id"],
            "tipo_recarga": tipo_recarga,
            "mensagem": (
                "Alteração salva, testada e aplicada com sucesso."
                if tipo_recarga != "requer_recompilacao_apk"
                else "Alteração salva. Por envolver dependências/configuração de compilação, será necessária uma nova compilação do APK."
            ),
        }

    def aplicar_codigo_e_interface_juntos(
        self,
        caminho_funcional: str,
        codigo_funcional: str,
        caminho_interface: str,
        codigo_interface: str,
    ) -> Dict[str, Any]:
        """
        Valida AMBOS os códigos (funcional e interface) antes de criar backup e aplicar os dois.
        """
        teste_func = self.testar_codigo(caminho_funcional, codigo_funcional)
        teste_ui = self.testar_codigo(caminho_interface, codigo_interface)

        if not teste_func["aprovado"] or not teste_ui["aprovado"]:
            return {
                "aplicado": False,
                "teste_funcional": teste_func,
                "teste_interface": teste_ui,
                "mensagem": "Ambos os arquivos precisam passar nos testes antes de serem aplicados juntos.",
            }

        backup = self.backups.criar_backup(
            categoria="completo",
            motivo=f"Backup antes de aplicar juntos: {caminho_funcional} + {caminho_interface}",
            arquivos_especificos=[caminho_funcional, caminho_interface],
            origem="automatico",
        )

        for rel, conteudo in ((caminho_funcional, codigo_funcional), (caminho_interface, codigo_interface)):
            destino = self.backups._resolver_caminho_seguro(rel)
            with open(destino, "w", encoding="utf-8") as arq:
                arq.write(conteudo)

        return {
            "aplicado": True,
            "backup_id": backup["id"],
            "mensagem": "Código funcional e interface validados e aplicados juntos com sucesso.",
        }

    def recarregar_modulo_python(self, nome_modulo: str) -> Dict[str, Any]:
        """
        Recarrega em memória um módulo Python já importado quando seguro.
        """
        if nome_modulo in sys.modules:
            importlib.reload(sys.modules[nome_modulo])
            return {"recarregado": True, "modulo": nome_modulo}
        return {"recarregado": False, "modulo": nome_modulo, "motivo": "Módulo ainda não carregado na sessão."}

    def salvar_como_nova_versao_arquivo(
        self,
        caminho_rel: str,
        novo_codigo: str,
        titulo_versao: str = "Nova versão personalizada",
    ) -> Dict[str, Any]:
        """
        Testa sintaxe/compilação, cria backup preventivo e grava uma cópia versionada
        independente em storage/custom_versions/ sem apagar versões anteriores.
        """
        teste = self.testar_codigo(caminho_rel, novo_codigo)
        if not teste.get("aprovado"):
            return {
                "salvo": False,
                "erro": "Código reprovado nos testes de sintaxe/compilação.",
                "detalhes_teste": teste,
            }

        pasta_versoes = os.path.join(self.raiz, "storage", "custom_versions")
        os.makedirs(pasta_versoes, exist_ok=True)
        carimbo = time.strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r"[^a-zA-Z0-9_\-]", "_", os.path.basename(caminho_rel))
        vid = f"ver_{carimbo}_{slug}_{str(uuid.uuid4())[:4]}"
        arquivo_snap = os.path.join(pasta_versoes, f"{vid}.py" if caminho_rel.endswith(".py") else f"{vid}.txt")
        with open(arquivo_snap, "w", encoding="utf-8") as arq:
            arq.write(novo_codigo)

        backup = self.backups.criar_backup(
            categoria="personalizado",
            motivo=f"Salvar como nova versão: {titulo_versao} ({caminho_rel})",
            arquivos_especificos=[caminho_rel],
            origem="usuario",
        )
        return {
            "salvo": True,
            "versao_id": vid,
            "titulo": titulo_versao,
            "arquivo_snapshot": arquivo_snap,
            "backup_id": backup["id"],
            "mensagem": f"Nova versão '{titulo_versao}' salva com segurança ({vid}).",
        }

    def executar_suite_testes(self) -> Dict[str, Any]:
        """
        Executa os testes unitários reais em tests/ usando python3 -m unittest.
        """
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=self.raiz,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return {
            "aprovado": proc.returncode == 0,
            "codigo_saida": proc.returncode,
            "saida": proc.stdout,
            "erros": proc.stderr,
        }

    def listar_catalogo_funcional(self) -> Dict[str, Any]:
        """
        Retorna todas as categorias (A..K) e funções reais do aplicativo para a
        Central de Personalização orientada por finalidade e nome.
        """
        return CatalogoFuncionalCompleto(self.raiz).listar_catalogo_completo()

    def obter_detalhe_funcao_catalogo(self, item_id: str) -> Dict[str, Any]:
        """
        Obtém o arquivo verdadeiro, caminho completo, código real da função,
        código completo do módulo e dependências verificadas no disco.
        """
        return CatalogoFuncionalCompleto(self.raiz).obter_detalhe_funcao(item_id)

    def salvar_funcao_catalogo(
        self,
        item_id: str,
        novo_codigo: str,
        modo: str = "funcao",
        motivo: str = "Edição via Central de Personalização",
    ) -> Dict[str, Any]:
        """
        Valida sintaxe e dependências, cria backup automático e grava o código
        editado/colado diretamente no arquivo real correspondente.
        """
        return CatalogoFuncionalCompleto(self.raiz).salvar_codigo_funcao(
            item_id=item_id,
            novo_codigo=novo_codigo,
            modo=modo,
            motivo=motivo,
        )

    def reiniciar_aplicativo_completo(self) -> Dict[str, Any]:
        """
        Reinicia o carregamento dos módulos Python personalizados em processo
        limpo, confirma dependências e atualiza o manifesto de reinicialização.
        """
        return CatalogoFuncionalCompleto(self.raiz).reiniciar_e_confirmar_aplicativo()

