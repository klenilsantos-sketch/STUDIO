# ==============================================================================
# Nome do arquivo: joints_manager.py
# Caminho: /app/joints_manager.py
# Finalidade: Gerenciar a camada independente de pontos anatômicos e
#             articulações sobre a fotografia.
# O que ele controla:
#   - Lista dos 19 pontos anatômicos obrigatórios
#   - Criação, exclusão, reposicionamento manual por arraste, bloqueio e precisão
#   - Pilha de Desfazer/Refazer e exportação das posições para o motor
# Quais partes do aplicativo utilizam esse arquivo:
#   - app/ui_principal.py
#   - engine/age_engine.py
# Quais arquivos ele chama:
#   - models/anatomical_definitions.py
# Bibliotecas utilizadas: copy, dataclasses, json, os, typing.
# ==============================================================================

import copy
from dataclasses import asdict, dataclass
import json
import os
from typing import Any, Dict, List, Optional

from models.anatomical_definitions import ARTICULACOES_ANATOMICAS


@dataclass
class PontoArticulacao:
    """
    Representa um ponto anatômico posicionado manualmente sobre a fotografia.
    As coordenadas (x, y) são normalizadas entre 0.0 e 1.0 para que o giro de
    tela (retrato/paisagem) preserve exatamente o alinhamento com a fotografia.
    """

    id_ponto: str
    nome_exibicao: str
    lado: str
    regiao_associada: str
    x: float
    y: float
    precisao: float = 1.0  # 1.0 = livre, 0.1 = movimento fino/alta precisão
    bloqueado: bool = False
    excluido: bool = False


class GerenciadorArticulacoes:
    """
    Controlador da camada independente de articulações anatômicas.
    """

    def __init__(self) -> None:
        """
        Inicializa os 19 pontos anatômicos obrigatórios com suas guias iniciais,
        prontos para serem reposicionados manualmente pelo usuário.
        """
        self.pontos: Dict[str, PontoArticulacao] = {}
        self.carregar_padroes()
        self._pilha_desfazer: List[Dict[str, Any]] = []
        self._pilha_refazer: List[Dict[str, Any]] = []

    def carregar_padroes(self) -> None:
        """
        Carrega os 19 pontos anatômicos definidos em anatomical_definitions.py.
        """
        self.pontos.clear()
        for art in ARTICULACOES_ANATOMICAS:
            self.pontos[art.id_ponto] = PontoArticulacao(
                id_ponto=art.id_ponto,
                nome_exibicao=art.nome_exibicao,
                lado=art.lado,
                regiao_associada=art.regiao_associada,
                x=art.guia_x_frontal,
                y=art.guia_y_frontal,
            )

    def _salvar_snapshot(self) -> None:
        snapshot = {k: asdict(v) for k, v in self.pontos.items()}
        self._pilha_desfazer.append(snapshot)
        if len(self._pilha_desfazer) > 50:
            self._pilha_desfazer.pop(0)
        self._pilha_refazer.clear()

    def criar_ponto(
        self,
        id_ponto: str,
        nome_exibicao: str,
        x: float,
        y: float,
        lado: str = "centro",
        regiao_associada: str = "tronco",
    ) -> PontoArticulacao:
        """
        Cria um novo ponto anatômico personalizado ou reativa um ponto excluído.
        """
        self._salvar_snapshot()
        ponto = PontoArticulacao(
            id_ponto=id_ponto,
            nome_exibicao=nome_exibicao,
            lado=lado,
            regiao_associada=regiao_associada,
            x=max(0.0, min(1.0, float(x))),
            y=max(0.0, min(1.0, float(y))),
            excluido=False,
        )
        self.pontos[id_ponto] = ponto
        return ponto

    def reposicionar_ponto(self, id_ponto: str, novo_x: float, novo_y: float) -> PontoArticulacao:
        """
        Move um ponto anatômico respeitando seu estado de bloqueio e nível de precisão.
        """
        if id_ponto not in self.pontos:
            raise KeyError(f"Articulação não encontrada: {id_ponto}")
        ponto = self.pontos[id_ponto]
        if ponto.bloqueado:
            raise PermissionError(f"A articulação '{ponto.nome_exibicao}' está bloqueada.")

        self._salvar_snapshot()
        # Aplica amortecimento conforme a precisão configurada (movimento fino)
        fator = max(0.05, min(1.0, ponto.precisao))
        ponto.x = round(max(0.0, min(1.0, ponto.x + (float(novo_x) - ponto.x) * fator)), 4)
        ponto.y = round(max(0.0, min(1.0, ponto.y + (float(novo_y) - ponto.y) * fator)), 4)
        ponto.excluido = False
        return ponto

    def excluir_ponto(self, id_ponto: str) -> None:
        """
        Marca o ponto anatômico como excluído (sem perder sua definição caso desfaça).
        """
        if id_ponto not in self.pontos:
            raise KeyError(f"Articulação não encontrada: {id_ponto}")
        if self.pontos[id_ponto].bloqueado:
            raise PermissionError("Desbloqueie o ponto antes de excluí-lo.")
        self._salvar_snapshot()
        self.pontos[id_ponto].excluido = True

    def alternar_bloqueio(self, id_ponto: str, bloqueado: Optional[bool] = None) -> bool:
        """
        Bloqueia ou desbloqueia uma articulação específica contra arraste acidental.
        """
        if id_ponto not in self.pontos:
            raise KeyError(f"Articulação não encontrada: {id_ponto}")
        self._salvar_snapshot()
        ponto = self.pontos[id_ponto]
        ponto.bloqueado = (not ponto.bloqueado) if bloqueado is None else bool(bloqueado)
        return ponto.bloqueado

    def ajustar_precisao(self, id_ponto: str, precisao: float) -> float:
        """
        Define a sensibilidade de movimento ao arrastar (0.1 = fino, 1.0 = direto).
        """
        if id_ponto not in self.pontos:
            raise KeyError(f"Articulação não encontrada: {id_ponto}")
        self._salvar_snapshot()
        ponto = self.pontos[id_ponto]
        ponto.precisao = round(max(0.1, min(1.0, float(precisao))), 2)
        return ponto.precisao

    def desfazer(self) -> bool:
        if not self._pilha_desfazer:
            return False
        self._pilha_refazer.append({k: asdict(v) for k, v in self.pontos.items()})
        anterior = self._pilha_desfazer.pop()
        self.pontos = {k: PontoArticulacao(**v) for k, v in anterior.items()}
        return True

    def refazer(self) -> bool:
        if not self._pilha_refazer:
            return False
        self._pilha_desfazer.append({k: asdict(v) for k, v in self.pontos.items()})
        proximo = self._pilha_refazer.pop()
        self.pontos = {k: PontoArticulacao(**v) for k, v in proximo.items()}
        return True

    def salvar_posicoes(self, caminho_arquivo: str) -> str:
        """
        Salva somente as posições e propriedades das articulações em JSON.
        """
        os.makedirs(os.path.dirname(caminho_arquivo), exist_ok=True)
        dados = [asdict(p) for p in self.pontos.values()]
        with open(caminho_arquivo, "w", encoding="utf-8") as arq:
            json.dump(dados, arq, ensure_ascii=False, indent=2)
        return caminho_arquivo

    def exportar_para_motor(self) -> List[Dict[str, Any]]:
        """
        Retorna apenas os pontos ativos no formato esperado por generate_age_image.
        """
        return copy.deepcopy([asdict(p) for p in self.pontos.values() if not p.excluido])
