# ==============================================================================
# Nome do arquivo: history_manager.py
# Caminho: /app/history_manager.py
# Finalidade: Gerenciar o Histórico de Configurações Técnicas do STUDIO ANDROID CPU.
#             IMPORTANTE: Este histórico NÃO armazena fotografias pessoais;
#             ele guarda apenas idades, parâmetros, máscaras, articulações,
#             margens, cores, versões de bibliotecas/código e relatório técnico.
# O que ele controla: Gravação, consulta, criação de novas versões preservando
#                     a original e restauração de configurações anteriores.
# Quais partes do aplicativo utilizam: app/ui_principal.py, tests/test_studio_cpu.py.
# Bibliotecas utilizadas: copy, json, os, time, uuid, typing.
# ==============================================================================

import copy
import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional


class GerenciadorHistorico:
    """
    Controlador do histórico técnico em storage/history.json.
    """

    def __init__(self, caminho_arquivo: Optional[str] = None) -> None:
        if caminho_arquivo is None:
            raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            caminho_arquivo = os.path.join(raiz, "storage", "history.json")
        self.caminho_arquivo = caminho_arquivo
        os.makedirs(os.path.dirname(self.caminho_arquivo), exist_ok=True)
        if not os.path.exists(self.caminho_arquivo):
            self._salvar_lista([])

    def _carregar_lista(self) -> List[Dict[str, Any]]:
        with open(self.caminho_arquivo, "r", encoding="utf-8") as arq:
            dados = json.load(arq)
            return dados if isinstance(dados, list) else []

    def _salvar_lista(self, registros: List[Dict[str, Any]]) -> None:
        with open(self.caminho_arquivo, "w", encoding="utf-8") as arq:
            json.dump(registros, arq, ensure_ascii=False, indent=2)

    def listar_configuracoes(self) -> List[Dict[str, Any]]:
        """
        Retorna todas as configurações técnicas salvas, da mais recente à mais antiga.
        """
        return list(reversed(self._carregar_lista()))

    def salvar_configuracao(
        self,
        titulo: str,
        idade_utilizada: int,
        idade_referencia: Optional[int],
        postura: str,
        parametros: Dict[str, Any],
        mascaras: List[Dict[str, Any]],
        articulacoes: List[Dict[str, Any]],
        opcoes: Dict[str, Any],
        relatorio_tecnico: Dict[str, Any],
        processamento_concluido_com_sucesso: bool,
        versao_origem_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Nome e finalidade: salvar_configuracao — Grava uma nova entrada no
        histórico técnico SOMENTE se o processamento tiver sido concluído com sucesso.

        Restrições: Impede salvar configurações sem execução bem-sucedida e
        nunca inclui bytes de fotografias pessoais.
        """
        if not processamento_concluido_com_sucesso:
            raise ValueError(
                "Somente é permitido salvar uma configuração no histórico após "
                "o processamento correspondente ter sido concluído com sucesso."
            )

        registros = self._carregar_lista()
        versao_numero = 1
        if versao_origem_id:
            relacionadas = [
                r for r in registros
                if r.get("id") == versao_origem_id or r.get("origem_id") == versao_origem_id
            ]
            if relacionadas:
                versao_numero = max(r.get("versao", 1) for r in relacionadas) + 1

        novo_registro = {
            "id": str(uuid.uuid4())[:8],
            "origem_id": versao_origem_id,
            "versao": versao_numero,
            "titulo": titulo.strip() or f"Configuração {idade_utilizada} anos",
            "criado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
            "idade_utilizada": idade_utilizada,
            "idade_referencia": idade_referencia,
            "postura": postura,
            "parametros": copy.deepcopy(parametros),
            "mascaras": copy.deepcopy(mascaras),
            "identificacoes_regioes": [m.get("id_regiao") for m in mascaras],
            "articulacoes": copy.deepcopy(articulacoes),
            "opcoes": copy.deepcopy(opcoes),
            "bibliotecas_versoes": copy.deepcopy(relatorio_tecnico.get("versoes_efetivas", {})),
            "sequencia_operacoes": copy.deepcopy(relatorio_tecnico.get("sequencia_processamento", [])),
            "relatorio_tecnico": copy.deepcopy(relatorio_tecnico),
            "revisao_manual_recomendada": True,
        }

        registros.append(novo_registro)
        self._salvar_lista(registros)
        return novo_registro

    def obter_por_id(self, config_id: str) -> Optional[Dict[str, Any]]:
        """
        Busca uma configuração específica pelo identificador único para reutilização.
        """
        for reg in self._carregar_lista():
            if reg.get("id") == config_id:
                return reg
        return None
