# ==============================================================================
# Nome do arquivo: masks_manager.py
# Caminho: /app/masks_manager.py
# Finalidade: Gerenciar todo o sistema de máscaras anatômicas independentes
#             (32 regiões de esqueleto/membros + 21 regiões musculares externas),
#             posturas corporais, ferramentas de pincel, margens, tolerância,
#             bloqueio de proteção e pilha completa de Desfazer/Refazer.
# O que ele controla: Estado das máscaras, pincéis, contornos, transparência,
#                     deslocamento, limites, proteção e exportação para o motor.
# Quais partes do aplicativo utilizam esse arquivo:
#   - app/ui_principal.py
#   - engine/age_engine.py (recebe o dicionário exportado)
# Quais arquivos ele chama:
#   - models/anatomical_definitions.py
# Quais arquivos dependem dele:
#   - app/ui_principal.py, app/history_manager.py, tests/test_studio_cpu.py
# Bibliotecas utilizadas: copy, dataclasses, typing (biblioteca padrão Python).
# ==============================================================================

import copy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from models.anatomical_definitions import (
    ETAPAS_SEQUENCIA_MASCARAS,
    MAPA_REGIOES_POR_ID,
    MASCARA_CORPORAL_BASE,
    POSTURAS_CORPORAIS,
    TODAS_REGIOES_MASCARA,
    obter_sequencia_mascaras_guiada,
)


@dataclass
class ConfiguracaoMascara:
    """
    Representa uma máscara anatômica individual configurável na fotografia.

    Cada máscara possui cor própria, modo de visualização (colorida ou contorno),
    transparência, intensidade, margens em pixels e proporcionais à resolução,
    suavização, tolerância, área de proteção, limite de deformação e traços de pincel.
    """

    id_regiao: str
    nome_exibicao: str
    camada: str
    cor_rgb: Tuple[int, int, int]
    lado: str
    grupo_parametro: str
    ativa: bool = False
    bloqueada: bool = False
    visivel: bool = True
    modo_visualizacao: str = "colorida"  # 'colorida' | 'contorno' | 'sobreposta'
    transparencia: float = 0.45
    intensidade: float = 0.80
    margem_px: int = 10
    margem_proporcional: float = 0.015
    suavizacao_borda: float = 0.60
    tolerancia: float = 0.05
    area_protecao: float = 0.25
    limite_deformacao: float = 0.22
    centro_x: float = 0.50
    centro_y: float = 0.50
    raio_x: float = 0.12
    raio_y: float = 0.14
    concluida: bool = False
    tracos: List[Dict[str, Any]] = field(default_factory=list)


class GerenciadorMascaras:
    """
    Controlador completo do sistema de máscaras anatômicas.

    Permite alternar postura corporal, selecionar região por camada, pintar
    com pincel de criação/remoção/borracha, reposicionar limites, bloquear
    regiões para proteção e desfazer/refazer alterações com segurança.
    """

    def __init__(self, largura_imagem: int = 1080, altura_imagem: int = 1440) -> None:
        """
        Inicializa todas as 53 regiões anatômicas com configurações individuais
        independentes e configura a postura padrão inicial como 'frente'.
        """
        self.largura_imagem = max(1, int(largura_imagem))
        self.altura_imagem = max(1, int(altura_imagem))
        self.postura_atual: str = "frente"
        self.orientacao_foto: str = "retrato"
        self.ferramenta_atual: str = "pincel_criacao"  # 'pincel_criacao' | 'pincel_remocao' | 'borracha'
        self.tamanho_pincel_px: int = 28
        self.regiao_selecionada: str = "mascara_corporal"
        self.sequencia_guiada_ativa: bool = False
        self.indice_sequencia_guiada: int = 0
        self.indice_etapa_guiada: int = 0
        self.mascaras_finalizadas: bool = False
        self.fila_sequencia_guiada: List[str] = []

        self.mascaras: Dict[str, ConfiguracaoMascara] = {}
        for def_reg in [MASCARA_CORPORAL_BASE] + TODAS_REGIOES_MASCARA:
            self.mascaras[def_reg.id_regiao] = ConfiguracaoMascara(
                id_regiao=def_reg.id_regiao,
                nome_exibicao=def_reg.nome_exibicao,
                camada=def_reg.camada,
                cor_rgb=def_reg.cor_rgb,
                lado=def_reg.lado,
                grupo_parametro=def_reg.grupo_parametro,
            )

        self._pilha_desfazer: List[Dict[str, Any]] = []
        self._pilha_refazer: List[Dict[str, Any]] = []

    def _registrar_estado_desfazer(self) -> None:
        """
        Salva uma cópia segura do estado atual das máscaras antes de qualquer
        modificação para permitir Desfazer e Refazer sem perda de dados.
        """
        snapshot = {k: asdict(v) for k, v in self.mascaras.items()}
        self._pilha_desfazer.append(snapshot)
        if len(self._pilha_desfazer) > 50:
            self._pilha_desfazer.pop(0)
        self._pilha_refazer.clear()

    def definir_postura(self, postura_id: str, orientacao_foto: str = "retrato") -> None:
        """
        Registra a posição corporal e a orientação utilizadas na fotografia.
        Não presume automaticamente que máscaras de outra pessoa se encaixam.
        """
        ids_validos = {p["id"] for p in POSTURAS_CORPORAIS}
        if postura_id not in ids_validos:
            raise ValueError(f"Postura corporal desconhecida: {postura_id}")
        self.postura_atual = postura_id
        self.orientacao_foto = orientacao_foto

    def aplicar_traco_pincel(
        self,
        id_regiao: str,
        x_norm: float,
        y_norm: float,
        modo: Optional[str] = None,
        raio_px: Optional[int] = None,
    ) -> ConfiguracaoMascara:
        """
        Nome e finalidade: aplicar_traco_pincel — Registra um ponto pintado ou
        apagado na máscara da região informada e atualiza seu centro e limites.

        Restrições: Regiões marcadas como bloqueadas não aceitam pintura de
        criação ou remoção até serem desbloqueadas explicitamente.
        """
        if id_regiao not in self.mascaras:
            raise KeyError(f"Região de máscara inexistente: {id_regiao}")

        mascara = self.mascaras[id_regiao]
        if mascara.bloqueada:
            raise PermissionError(
                f"A região '{mascara.nome_exibicao}' está bloqueada para proteção. "
                "Desbloqueie antes de editar."
            )

        self._registrar_estado_desfazer()
        ferramenta = modo or self.ferramenta_atual
        raio = max(2, int(raio_px or self.tamanho_pincel_px))
        x_clamped = max(0.0, min(1.0, float(x_norm)))
        y_clamped = max(0.0, min(1.0, float(y_norm)))

        if ferramenta == "pincel_criacao":
            mascara.ativa = True
            if mascara.concluida:
                mascara.concluida = False
                mascara.transparencia = 0.45
            mascara.tracos.append({"x": x_clamped, "y": y_clamped, "r": raio, "tipo": "adicionar"})
        elif ferramenta in ("pincel_remocao", "borracha"):
            raio_norm = raio / max(1, min(self.largura_imagem, self.altura_imagem))
            mascara.tracos = [
                t for t in mascara.tracos
                if ((t["x"] - x_clamped) ** 2 + (t["y"] - y_clamped) ** 2) > (raio_norm * 1.5) ** 2
            ]
            if not mascara.tracos:
                mascara.ativa = False
        else:
            raise ValueError(f"Ferramenta de máscara inválida: {ferramenta}")

        self._recalcular_limites_regiao(mascara)
        return mascara

    def _recalcular_limites_regiao(self, mascara: ConfiguracaoMascara) -> None:
        """
        Calcula o retângulo envolvente (centro e raios proporcionais) a partir
        dos traços existentes na máscara, incorporando a margem configurada.
        """
        if not mascara.tracos:
            return
        xs = [t["x"] for t in mascara.tracos]
        ys = [t["y"] for t in mascara.tracos]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        mascara.centro_x = round((min_x + max_x) / 2.0, 4)
        mascara.centro_y = round((min_y + max_y) / 2.0, 4)
        # Garante um raio mínimo proporcional ao pincel usado
        raio_medio = sum(t.get("r", 20) for t in mascara.tracos) / len(mascara.tracos)
        pad_x = raio_medio / self.largura_imagem
        pad_y = raio_medio / self.altura_imagem
        mascara.raio_x = round(max(0.05, (max_x - min_x) / 2.0 + pad_x), 4)
        mascara.raio_y = round(max(0.05, (max_y - min_y) / 2.0 + pad_y), 4)

    def reposicionar_regiao(self, id_regiao: str, delta_x: float, delta_y: float) -> ConfiguracaoMascara:
        """
        Desloca todos os traços e o centro da máscara para acompanhar uma nova
        postura (por exemplo, pessoa sentada, agachada ou deitada).
        """
        if id_regiao not in self.mascaras:
            raise KeyError(f"Região de máscara inexistente: {id_regiao}")
        mascara = self.mascaras[id_regiao]
        self._registrar_estado_desfazer()

        for traco in mascara.tracos:
            traco["x"] = max(0.0, min(1.0, traco["x"] + delta_x))
            traco["y"] = max(0.0, min(1.0, traco["y"] + delta_y))

        mascara.centro_x = max(0.0, min(1.0, mascara.centro_x + delta_x))
        mascara.centro_y = max(0.0, min(1.0, mascara.centro_y + delta_y))
        return mascara

    def configurar_protecao_e_margens(
        self,
        id_regiao: str,
        margem_px: Optional[int] = None,
        margem_proporcional: Optional[float] = None,
        intensidade: Optional[float] = None,
        suavizacao_borda: Optional[float] = None,
        tolerancia: Optional[float] = None,
        area_protecao: Optional[float] = None,
        limite_deformacao: Optional[float] = None,
        bloqueada: Optional[bool] = None,
    ) -> ConfiguracaoMascara:
        """
        Atualiza individualmente margens, transição, suavização, tolerância,
        proteção e limite de deformação da região selecionada.
        """
        if id_regiao not in self.mascaras:
            raise KeyError(f"Região de máscara inexistente: {id_regiao}")

        self._registrar_estado_desfazer()
        m = self.mascaras[id_regiao]
        if margem_px is not None:
            m.margem_px = max(0, min(200, int(margem_px)))
        if margem_proporcional is not None:
            m.margem_proporcional = max(0.0, min(0.25, float(margem_proporcional)))
        if intensidade is not None:
            m.intensidade = max(0.0, min(1.0, float(intensidade)))
        if suavizacao_borda is not None:
            m.suavizacao_borda = max(0.0, min(1.0, float(suavizacao_borda)))
        if tolerancia is not None:
            m.tolerancia = max(0.0, min(0.8, float(tolerancia)))
        if area_protecao is not None:
            m.area_protecao = max(0.0, min(1.0, float(area_protecao)))
        if limite_deformacao is not None:
            m.limite_deformacao = max(0.02, min(0.35, float(limite_deformacao)))
        if bloqueada is not None:
            m.bloqueada = bool(bloqueada)
        return m

    def apagar_regiao(self, id_regiao: str) -> None:
        """
        Apaga os traços e desativa somente a região informada.
        """
        if id_regiao not in self.mascaras:
            raise KeyError(f"Região inexistente: {id_regiao}")
        self._registrar_estado_desfazer()
        m = self.mascaras[id_regiao]
        m.tracos.clear()
        m.ativa = False

    def limpar_todas_mascaras(self) -> None:
        """
        Limpa todas as máscaras pintadas (preservando definições e cores).
        """
        self._registrar_estado_desfazer()
        for m in self.mascaras.values():
            m.tracos.clear()
            m.ativa = False
            m.bloqueada = False
            m.concluida = False
            m.transparencia = 0.45

    def desfazer(self) -> bool:
        """
        Restaura o estado imediatamente anterior das máscaras. Retorna True se desfez.
        """
        if not self._pilha_desfazer:
            return False
        atual = {k: asdict(v) for k, v in self.mascaras.items()}
        self._pilha_refazer.append(atual)
        anterior = self._pilha_desfazer.pop()
        self.mascaras = {
            k: ConfiguracaoMascara(**{**v, "cor_rgb": tuple(v["cor_rgb"])})
            for k, v in anterior.items()
        }
        return True

    def refazer(self) -> bool:
        """
        Reaplica um estado desfeito anteriormente. Retorna True se refez.
        """
        if not self._pilha_refazer:
            return False
        atual = {k: asdict(v) for k, v in self.mascaras.items()}
        self._pilha_desfazer.append(atual)
        proximo = self._pilha_refazer.pop()
        self.mascaras = {
            k: ConfiguracaoMascara(**{**v, "cor_rgb": tuple(v["cor_rgb"])})
            for k, v in proximo.items()
        }
        return True

    def exportar_para_motor(self) -> List[Dict[str, Any]]:
        """
        Converte as máscaras ativas e as máscaras bloqueadas para o formato
        exato esperado por engine.age_engine.generate_age_image.
        """
        resultado: List[Dict[str, Any]] = []
        for m in self.mascaras.values():
            if m.ativa or m.bloqueada:
                margem_efetiva = max(
                    float(m.margem_px),
                    float(m.margem_proporcional) * min(self.largura_imagem, self.altura_imagem),
                )
                item = asdict(m)
                item["margem_px"] = round(margem_efetiva, 2)
                item["definicao_oficial"] = MAPA_REGIOES_POR_ID[m.id_regiao].nome_exibicao
                resultado.append(item)
        return copy.deepcopy(resultado)

    def iniciar_sequencia_guiada(self) -> ConfiguracaoMascara:
        """
        Nome e finalidade: iniciar_sequencia_guiada — Inicia o assistente de
        posicionamento em 4 etapas (1. Corpo inteiro, 2. Articulações,
        3. Músculos, 4. Membros e cabeça), começando obrigatoriamente pela
        Máscara Corporal.
        """
        regioes = obter_sequencia_mascaras_guiada(self.postura_atual)
        self.fila_sequencia_guiada = [r.id_regiao for r in regioes]
        self.indice_sequencia_guiada = 0
        self.indice_etapa_guiada = 0
        self.sequencia_guiada_ativa = True
        self.mascaras_finalizadas = False
        self.regiao_selecionada = self.fila_sequencia_guiada[0]
        return self.mascaras[self.regiao_selecionada]

    def obter_etapa_atual_sequencia(self) -> Dict[str, Any]:
        """
        Retorna a etapa macro atual (1..4: corpo_inteiro, articulacoes,
        muscular, esqueleto) junto com a lista de regiões daquela etapa.
        """
        idx = max(0, min(self.indice_etapa_guiada, len(ETAPAS_SEQUENCIA_MASCARAS) - 1))
        etapa = ETAPAS_SEQUENCIA_MASCARAS[idx]
        return {
            "indice_etapa": idx,
            "total_etapas": len(ETAPAS_SEQUENCIA_MASCARAS),
            "etapa_id": etapa["id"],
            "titulo": etapa["titulo"],
            "descricao": etapa["descricao"],
            "ativa": self.sequencia_guiada_ativa,
            "finalizada": self.mascaras_finalizadas,
        }

    def _marcar_etapa_concluida_transparente(self, etapa_id: str, concluida: bool) -> None:
        """
        Torna bem leve e transparente (transparencia=0.88) todas as máscaras da etapa
        concluída para que o usuário veja a fotografia ao fundo sem obstrução.
        """
        for m in self.mascaras.values():
            pertence = (
                (etapa_id == "corpo_inteiro" and m.camada == "corporal")
                or (etapa_id == "muscular" and m.camada == "muscular")
                or (etapa_id == "esqueleto" and m.camada == "esqueleto")
                or (etapa_id == "facial_cabelo" and m.camada in ("facial", "cabelo"))
            )
            if pertence:
                m.concluida = concluida
                m.transparencia = 0.88 if concluida else 0.45

    def concluir_etapa_atual(self) -> Dict[str, Any]:
        """
        Conclui a máscara/etapa atual da sequência, deixa suas máscaras bem
        leves/transparentes para enxergar a foto ao fundo e avança para a próxima etapa.
        """
        etapa_atual_id = ETAPAS_SEQUENCIA_MASCARAS[self.indice_etapa_guiada]["id"]
        self._marcar_etapa_concluida_transparente(etapa_atual_id, True)

        if self.indice_etapa_guiada + 1 < len(ETAPAS_SEQUENCIA_MASCARAS):
            self.indice_etapa_guiada += 1
            etapa_id = ETAPAS_SEQUENCIA_MASCARAS[self.indice_etapa_guiada]["id"]
            self._marcar_etapa_concluida_transparente(etapa_id, False)
            if etapa_id == "corpo_inteiro":
                self.regiao_selecionada = "mascara_corporal"
            elif etapa_id in ("muscular", "esqueleto"):
                candidatas = [
                    r.id_regiao
                    for r in obter_sequencia_mascaras_guiada(self.postura_atual)
                    if r.camada == etapa_id
                ]
                if candidatas:
                    self.regiao_selecionada = candidatas[0]
            elif etapa_id == "facial_cabelo":
                candidatas = [
                    r.id_regiao
                    for r in obter_sequencia_mascaras_guiada(self.postura_atual)
                    if r.camada in ("facial", "cabelo")
                ]
                if candidatas:
                    self.regiao_selecionada = candidatas[0]
        else:
            self.sequencia_guiada_ativa = False
            self.mascaras_finalizadas = True
        return self.obter_etapa_atual_sequencia()

    def voltar_etapa_anterior(self) -> Dict[str, Any]:
        """
        Retorna para a etapa anterior da sequência de 4 etapas e restaura sua opacidade de edição.
        """
        if self.indice_etapa_guiada > 0:
            self.indice_etapa_guiada -= 1
            self.mascaras_finalizadas = False
            self.sequencia_guiada_ativa = True
            etapa_id = ETAPAS_SEQUENCIA_MASCARAS[self.indice_etapa_guiada]["id"]
            self._marcar_etapa_concluida_transparente(etapa_id, False)
        return self.obter_etapa_atual_sequencia()

    def obter_passo_atual_sequencia(self) -> Dict[str, Any]:
        """
        Retorna índice atual, total de máscaras da sequência e a região ativa.
        """
        if not self.fila_sequencia_guiada:
            self.iniciar_sequencia_guiada()
        idx = max(0, min(self.indice_sequencia_guiada, len(self.fila_sequencia_guiada) - 1))
        reg_id = self.fila_sequencia_guiada[idx]
        return {
            "ativa": self.sequencia_guiada_ativa,
            "finalizada": self.mascaras_finalizadas,
            "indice": idx,
            "total": len(self.fila_sequencia_guiada),
            "regiao": self.mascaras[reg_id],
        }

    def avancar_proxima_mascara(self) -> Dict[str, Any]:
        """
        Avança para a próxima máscara da fila; ao passar da última, finaliza
        a etapa de máscaras liberando a seleção de idade e aplicação do filtro.
        """
        if not self.fila_sequencia_guiada:
            self.iniciar_sequencia_guiada()
        if self.indice_sequencia_guiada + 1 < len(self.fila_sequencia_guiada):
            self.indice_sequencia_guiada += 1
            self.regiao_selecionada = self.fila_sequencia_guiada[self.indice_sequencia_guiada]
        else:
            self.sequencia_guiada_ativa = False
            self.mascaras_finalizadas = True
        return self.obter_passo_atual_sequencia()

    def voltar_mascara_anterior(self) -> Dict[str, Any]:
        """
        Retorna uma posição na sequência guiada de máscaras.
        """
        if not self.fila_sequencia_guiada:
            self.iniciar_sequencia_guiada()
        if self.indice_sequencia_guiada > 0:
            self.indice_sequencia_guiada -= 1
            self.regiao_selecionada = self.fila_sequencia_guiada[self.indice_sequencia_guiada]
        return self.obter_passo_atual_sequencia()

    def finalizar_sequencia_guiada(self) -> Dict[str, Any]:
        """
        Encerra a etapa guiada de máscaras e marca que o usuário concluiu o
        posicionamento para poder selecionar a idade e aplicar o filtro.
        """
        self.sequencia_guiada_ativa = False
        self.mascaras_finalizadas = True
        return self.obter_passo_atual_sequencia()

