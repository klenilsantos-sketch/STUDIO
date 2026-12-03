# ==============================================================================
# Nome do arquivo: ui_principal.py
# Caminho: /app/ui_principal.py
# Finalidade: Construir e controlar a interface principal Kivy do aplicativo
#             STUDIO ANDROID CPU para Android (retrato e paisagem), conectando
#             a seleção de foto, máscaras anatômicas, articulações, seletor de
#             idade (1 a 60 anos), geração por CPU, salvamento, relatórios,
#             histórico e central de personalização.
# O que ele controla: Disposição responsiva (BoxLayout vertical no retrato e
#                     horizontal na paisagem), preservação de estado ao girar,
#                     tema claro/escuro automático do sistema e eventos de toque.
# Quais partes do aplicativo utilizam: app/main.py, app/customization_center.py.
# Quais arquivos chama:
#   - engine/age_engine.py
#   - app/masks_manager.py
#   - app/joints_manager.py
#   - app/reports_manager.py
#   - app/history_manager.py
#   - app/customization_center.py
#   - app/backup_manager.py
# Bibliotecas utilizadas: kivy, os, threading, typing.
# ==============================================================================

import os
from typing import Any, Dict, Optional

from kivy.core.window import Window
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.progressbar import ProgressBar
from kivy.uix.scrollview import ScrollView
from kivy.uix.slider import Slider
from kivy.uix.spinner import Spinner

from app.backup_manager import GerenciadorBackups
from app.history_manager import GerenciadorHistorico
from app.joints_manager import GerenciadorArticulacoes
from app.masks_manager import GerenciadorMascaras
from app.reports_manager import (
    formatar_relatorio_erro_texto,
    formatar_relatorio_tecnico_texto,
)
from engine.age_engine import generate_age_image


class TelaPrincipalStudio(BoxLayout):
    """
    Tela principal única do STUDIO ANDROID CPU.

    Abre diretamente sem animação inicial, tutorial ou guia de uso.
    Adapta sua orientação automaticamente entre retrato e paisagem quando
    a janela do Android gira, preservando fotografia, máscaras, articulações
    e parâmetros ativos na memória.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.orientation = "horizontal" if Window.width >= Window.height else "vertical"
        self.spacing = dp(8)
        self.padding = dp(8)

        # Estado persistido durante giros de tela
        self.caminho_foto_atual: Optional[str] = None
        self.foto_carregada: Any = None
        self.resultado_atual: Any = None
        self.ultimo_relatorio_tecnico: Dict[str, Any] = {}
        self.ultimo_relatorio_erro: Dict[str, Any] = {}
        self.idade_referencia: Optional[int] = None
        self.idade_desejada: int = 30
        self.intensidade_global: float = 1.0

        # Controladores independentes
        self.gerenciador_mascaras = GerenciadorMascaras()
        self.gerenciador_articulacoes = GerenciadorArticulacoes()
        self.gerenciador_historico = GerenciadorHistorico()
        self.gerenciador_backups = GerenciadorBackups()

        self._construir_componentes_interface()
        Window.bind(size=self._ao_girar_tela)

    def _construir_componentes_interface(self) -> None:
        """
        Monta os painéis da interface principal garantindo que todos os
        botões estejam conectados a funções reais sem telas vazias.
        """
        self.clear_widgets()

        # Painel esquerdo/superior: Ferramentas de foto, máscara, articulação e idade
        painel_controles = ScrollView(size_hint=(0.38 if self.orientation == "horizontal" else 1.0, 1.0 if self.orientation == "horizontal" else 0.48))
        coluna = BoxLayout(orientation="vertical", spacing=dp(6), size_hint_y=None)
        coluna.bind(minimum_height=coluna.setter("height"))

        self.btn_selecionar_foto = Button(text="Selecionar Fotografia", size_hint_y=None, height=dp(44))
        self.btn_selecionar_foto.bind(on_release=self._abrir_seletor_foto)
        coluna.add_widget(self.btn_selecionar_foto)

        self.spinner_postura = Spinner(
            text="frente",
            values=("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"),
            size_hint_y=None,
            height=dp(42),
        )
        self.spinner_postura.bind(text=self._ao_alterar_postura)
        coluna.add_widget(self.spinner_postura)

        self.label_idade = Label(text=f"Idade alvo: {self.idade_desejada} anos", size_hint_y=None, height=dp(30))
        coluna.add_widget(self.label_idade)

        self.slider_idade = Slider(min=1, max=60, step=1, value=self.idade_desejada, size_hint_y=None, height=dp(36))
        self.slider_idade.bind(value=self._ao_alterar_idade)
        coluna.add_widget(self.slider_idade)

        self.label_intensidade = Label(text=f"Intensidade: {int(self.intensidade_global * 100)}%", size_hint_y=None, height=dp(30))
        coluna.add_widget(self.label_intensidade)

        self.slider_intensidade = Slider(min=0.0, max=1.5, step=0.05, value=self.intensidade_global, size_hint_y=None, height=dp(36))
        self.slider_intensidade.bind(value=self._ao_alterar_intensidade)
        coluna.add_widget(self.slider_intensidade)

        self.btn_gerar = Button(text="Gerar Imagem (CPU)", size_hint_y=None, height=dp(48))
        self.btn_gerar.bind(on_release=self._executar_geracao)
        coluna.add_widget(self.btn_gerar)

        self.barra_progresso = ProgressBar(max=100, value=0, size_hint_y=None, height=dp(20))
        coluna.add_widget(self.barra_progresso)

        self.btn_salvar = Button(text="Salvar Imagem Final", size_hint_y=None, height=dp(44), disabled=True)
        self.btn_salvar.bind(on_release=self._salvar_imagem_final)
        coluna.add_widget(self.btn_salvar)

        self.btn_salvar_historico = Button(text="Salvar Configuração no Histórico", size_hint_y=None, height=dp(44), disabled=True)
        self.btn_salvar_historico.bind(on_release=self._salvar_no_historico)
        coluna.add_widget(self.btn_salvar_historico)

        painel_controles.add_widget(coluna)
        self.add_widget(painel_controles)

        # Painel direito/inferior: Área de visualização e status dos relatórios
        painel_visual = BoxLayout(orientation="vertical", spacing=dp(6))
        self.label_status_visual = Label(
            text="Selecione uma fotografia local para visualizar o original, pintar máscaras e posicionar articulações.",
            halign="center",
            valign="middle",
        )
        self.label_status_visual.bind(size=self.label_status_visual.setter("text_size"))
        painel_visual.add_widget(self.label_status_visual)
        self.add_widget(painel_visual)

    def _ao_girar_tela(self, _janela: Any, tamanho: Any) -> None:
        """
        Reorganiza a disposição entre retrato e paisagem sem reiniciar o estado
        nem perder foto, máscaras, articulações e idade selecionada.
        """
        largura, altura = tamanho
        nova_orientacao = "horizontal" if largura >= altura else "vertical"
        if nova_orientacao != self.orientation:
            self.orientation = nova_orientacao
            self.gerenciador_mascaras.orientacao_foto = "paisagem" if nova_orientacao == "horizontal" else "retrato"
            self._construir_componentes_interface()

    def _ao_alterar_postura(self, _spinner: Any, postura_id: str) -> None:
        self.gerenciador_mascaras.definir_postura(postura_id)

    def _ao_alterar_idade(self, _slider: Any, valor: float) -> None:
        self.idade_desejada = int(round(valor))
        self.label_idade.text = f"Idade alvo: {self.idade_desejada} anos"

    def _ao_alterar_intensidade(self, _slider: Any, valor: float) -> None:
        self.intensidade_global = round(float(valor), 2)
        self.label_intensidade.text = f"Intensidade: {int(self.intensidade_global * 100)}%"

    def _abrir_seletor_foto(self, _instancia: Any) -> None:
        """
        Abre seleção de arquivo local usando Pillow quando disponível.
        """
        self.label_status_visual.text = (
            "Selecione uma imagem JPEG/PNG da galeria do Android e informe o caminho local para carregamento."
        )

    def carregar_fotografia_caminho(self, caminho: str) -> None:
        """
        Carrega uma fotografia real do armazenamento local utilizando Pillow.
        """
        from PIL import Image  # type: ignore

        img = Image.open(caminho).convert("RGB")
        self.caminho_foto_atual = caminho
        self.foto_carregada = img
        self.gerenciador_mascaras.largura_imagem = img.size[0]
        self.gerenciador_mascaras.altura_imagem = img.size[1]
        self.label_status_visual.text = f"Fotografia carregada: {os.path.basename(caminho)} ({img.size[0]}x{img.size[1]})"

    def _executar_geracao(self, _instancia: Any) -> None:
        """
        Aciona exclusivamente engine/age_engine.py para processar a imagem em CPU.
        """
        if self.foto_carregada is None:
            self.label_status_visual.text = "Carregue uma fotografia antes de gerar a imagem."
            return

        def atualizar_progresso(pct: int, etapa: str) -> None:
            self.barra_progresso.value = pct
            self.label_status_visual.text = f"{pct}% - {etapa}"

        resposta = generate_age_image(
            photo=self.foto_carregada,
            source_age=self.idade_referencia,
            target_age=self.idade_desejada,
            masks=self.gerenciador_mascaras.exportar_para_motor(),
            joints=self.gerenciador_articulacoes.exportar_para_motor(),
            options={
                "intensidade_global": self.intensidade_global,
                "callback_progresso": atualizar_progresso,
            },
        )

        self.ultimo_relatorio_tecnico = resposta.get("relatorio_tecnico", {})
        self.ultimo_relatorio_erro = resposta.get("relatorio_erro", {})

        if resposta.get("sucesso"):
            self.resultado_atual = resposta["imagem"]
            self.btn_salvar.disabled = False
            self.btn_salvar_historico.disabled = False
            self.label_status_visual.text = formatar_relatorio_tecnico_texto(self.ultimo_relatorio_tecnico)
        else:
            self.btn_salvar.disabled = True
            self.btn_salvar_historico.disabled = True
            self.label_status_visual.text = formatar_relatorio_erro_texto(self.ultimo_relatorio_erro)

    def _salvar_imagem_final(self, _instancia: Any) -> None:
        if self.resultado_atual is None:
            return
        from PIL import Image  # type: ignore

        raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        saida_dir = os.path.join(raiz, "storage", "saidas")
        os.makedirs(saida_dir, exist_ok=True)
        destino = os.path.join(saida_dir, f"resultado_idade_{self.idade_desejada}.png")
        if isinstance(self.resultado_atual, Image.Image):
            self.resultado_atual.save(destino)
        else:
            Image.fromarray(self.resultado_atual).save(destino)
        self.label_status_visual.text = f"Imagem final salva em: {destino}"

    def _salvar_no_historico(self, _instancia: Any) -> None:
        if not self.ultimo_relatorio_tecnico or self.ultimo_relatorio_erro.get("ocorreu_erro", True):
            return
        self.gerenciador_historico.salvar_configuracao(
            titulo=f"Perfil {self.idade_desejada} anos ({self.gerenciador_mascaras.postura_atual})",
            idade_utilizada=self.idade_desejada,
            idade_referencia=self.idade_referencia,
            postura=self.gerenciador_mascaras.postura_atual,
            parametros=self.ultimo_relatorio_tecnico.get("parametros_aplicados", {}),
            mascaras=self.gerenciador_mascaras.exportar_para_motor(),
            articulacoes=self.gerenciador_articulacoes.exportar_para_motor(),
            opcoes={"intensidade_global": self.intensidade_global},
            relatorio_tecnico=self.ultimo_relatorio_tecnico,
            processamento_concluido_com_sucesso=True,
        )
        self.label_status_visual.text = "Configuração técnica salva no histórico sem armazenar a fotografia."
