# ==============================================================================
# Nome do arquivo: function_creator.py
# Caminho: /app/function_creator.py
# Finalidade: Permitir criar, validar, testar e registrar novas funções
#             dentro das configurações do STUDIO ANDROID CPU (área "Criar Nova Função").
# O que ele controla: Geração de módulos isolados em app/plugins/, validação
#                     sintática sem executar código não aprovado e registro
#                     em storage/functions_registry.json.
# Quais partes utilizam: Central de Personalização nas configurações.
# Quais arquivos chama: app/customization_center.py, app/backup_manager.py.
# Bibliotecas utilizadas: json, os, re, time, typing.
# ==============================================================================

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from app.backup_manager import GerenciadorBackups
from app.customization_center import CentralPersonalizacao


class CriadorFuncoes:
    """
    Gerencia a criação segura de novas funções e suas interfaces opcionais.
    """

    def __init__(self, raiz_projeto: Optional[str] = None) -> None:
        self.raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.arquivo_registro = os.path.join(self.raiz, "storage", "functions_registry.json")
        self.central = CentralPersonalizacao(self.raiz)
        self.backups = GerenciadorBackups(self.raiz)
        os.makedirs(os.path.dirname(self.arquivo_registro), exist_ok=True)
        if not os.path.exists(self.arquivo_registro):
            self._salvar_registro([])

    def _carregar_registro(self) -> List[Dict[str, Any]]:
        with open(self.arquivo_registro, "r", encoding="utf-8") as arq:
            dados = json.load(arq)
            return dados if isinstance(dados, list) else []

    def _salvar_registro(self, itens: List[Dict[str, Any]]) -> None:
        with open(self.arquivo_registro, "w", encoding="utf-8") as arq:
            json.dump(itens, arq, ensure_ascii=False, indent=2)

    def _gerar_slug(self, nome: str) -> str:
        slug = re.sub(r"[^a-z0-9_]+", "_", nome.strip().lower()).strip("_")
        if not slug:
            raise ValueError("Informe um nome válido contendo letras ou números para a nova função.")
        return slug

    def listar_funcoes_criadas(self) -> List[Dict[str, Any]]:
        return self._carregar_registro()

    def testar_nova_funcao(
        self,
        nome: str,
        codigo_funcional: str,
        codigo_interface: str = "",
        dependencias: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Valida o código funcional, o código de interface opcional e verifica se
        há dependências incompatíveis com recarga em tempo de execução no Android.
        """
        slug = self._gerar_slug(nome)
        teste_func = self.central.testar_codigo(f"app/plugins/{slug}.py", codigo_funcional)
        teste_ui = (
            self.central.testar_codigo(f"app/plugins/{slug}_ui.py", codigo_interface)
            if codigo_interface.strip()
            else {"aprovado": True, "erros": [], "avisos": []}
        )

        deps_nativas_conhecidas = {"torch", "tensorflow", "mediapipe", "dlib", "scipy"}
        deps = [d.strip().lower() for d in (dependencias or []) if d.strip()]
        requer_apk = any(d in deps_nativas_conhecidas for d in deps)

        return {
            "aprovado": teste_func["aprovado"] and teste_ui["aprovado"],
            "slug": slug,
            "teste_funcional": teste_func,
            "teste_interface": teste_ui,
            "requer_recompilacao_apk": requer_apk,
            "aviso_apk": (
                "Uma ou mais dependências exigem código nativo e só funcionarão após nova compilação do APK."
                if requer_apk
                else "Compatível com carregamento modular em Python."
            ),
        }

    def aplicar_nova_funcao(
        self,
        nome: str,
        descricao: str,
        codigo_funcional: str,
        codigo_interface: str = "",
        area_destino: str = "estudio",
        dependencias: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Cria backup, valida os códigos, grava os arquivos reais em app/plugins/
        e registra a função para que apareça na interface do aplicativo.
        """
        resultado_teste = self.testar_nova_funcao(nome, codigo_funcional, codigo_interface, dependencias)
        if not resultado_teste["aprovado"]:
            return {
                "aplicado": False,
                "erro": "A nova função não passou nos testes sintáticos e não foi aplicada.",
                "detalhes": resultado_teste,
            }

        slug = resultado_teste["slug"]
        caminho_func = f"app/plugins/{slug}.py"
        caminho_ui = f"app/plugins/{slug}_ui.py" if codigo_interface.strip() else None

        backup = self.backups.criar_backup(
            categoria="configuracoes",
            motivo=f"Backup antes de criar nova função '{nome}'",
            origem="automatico",
        )

        abs_func = self.backups._resolver_caminho_seguro(caminho_func)
        os.makedirs(os.path.dirname(abs_func), exist_ok=True)
        with open(abs_func, "w", encoding="utf-8") as arq:
            arq.write(codigo_funcional)

        if caminho_ui:
            abs_ui = self.backups._resolver_caminho_seguro(caminho_ui)
            with open(abs_ui, "w", encoding="utf-8") as arq:
                arq.write(codigo_interface)

        registro = self._carregar_registro()
        registro = [r for r in registro if r.get("slug") != slug]
        novo_item = {
            "slug": slug,
            "nome": nome.strip(),
            "descricao": descricao.strip(),
            "area_destino": area_destino,
            "dependencias": dependencias or [],
            "caminho_funcional": caminho_func,
            "caminho_interface": caminho_ui,
            "requer_recompilacao_apk": resultado_teste["requer_recompilacao_apk"],
            "criado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ativa": True,
        }
        registro.append(novo_item)
        self._salvar_registro(registro)

        return {
            "aplicado": True,
            "backup_id": backup["id"],
            "funcao": novo_item,
            "aviso_apk": resultado_teste["aviso_apk"],
        }
