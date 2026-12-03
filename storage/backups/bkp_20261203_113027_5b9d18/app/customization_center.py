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
import importlib
import json
import os
import py_compile
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

from app.backup_manager import GerenciadorBackups


# Mapeamento real das responsabilidades, pares funcional/interface e natureza de recarga
CATALOGO_ARQUIVOS_PROJETO: List[Dict[str, Any]] = [
    {
        "caminho": "engine/age_engine.py",
        "categoria": "motor",
        "finalidade": "Controlador principal do processamento por idade (generate_age_image) e relatórios.",
        "relacionados": ["engine/age_model.py", "models/age_profiles.json"],
        "tipo_recarga": "recarregavel_python",
        "par_interface": None,
    },
    {
        "caminho": "engine/age_model.py",
        "categoria": "motor",
        "finalidade": "Executor matemático/geométrico (proporções, malha, interpolação, proteção e restrições).",
        "relacionados": ["engine/age_engine.py", "models/anatomical_definitions.py"],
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
        "finalidade": "Central de inspeção, teste e aplicação de alterações nos códigos-fonte reais.",
        "relacionados": ["app/backup_manager.py"],
        "tipo_recarga": "reinicializacao_app",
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
    Controlador responsável por inspecionar, testar, fazer backup e aplicar
    alterações nos arquivos-fonte reais do aplicativo com segurança.
    """

    def __init__(self, raiz_projeto: Optional[str] = None) -> None:
        self.raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.backups = GerenciadorBackups(self.raiz)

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

    def executar_suite_testes(self) -> Dict[str, Any]:
        """
        Executa os testes unitários reais em tests/ usando python3 -m unittest.
        """
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=self.raiz,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return {
            "aprovado": proc.returncode == 0,
            "codigo_saida": proc.returncode,
            "saida": proc.stdout,
            "erros": proc.stderr,
        }
