# ==============================================================================
# Nome do arquivo: ui_principal.py
# Caminho: /app/ui_principal.py
# Finalidade: Construir e controlar a interface principal Kivy (Home) do
#             STUDIO ANDROID CPU para Android (retrato e paisagem), seguindo o
#             fluxo sequencial na Home:
#               1. Botão para importar uma imagem dos arquivos.
#               2. Opção "Aplicar Máscaras" (passo a passo começando pela
#                  Máscara Corporal onde está o corpo, avançando uma por uma
#                  até finalizar todas as máscaras).
#               3. Seletor de idade (1 a 60 anos) e botão "Aplicar Filtro"
#                  liberado após finalizar as máscaras.
#               4. Exibição da imagem final já pronta na parte de baixo da Home.
# O que ele controla: Disposição responsiva retrato/paisagem, preservação de
#                     estado ao girar a tela, fluxo guiado e ações de salvar.
# Quais partes do aplicativo utilizam: app/main.py, app/customization_center.py.
# Quais arquivos chama:
#   - engine/age_engine.py
#   - app/masks_manager.py
#   - app/joints_manager.py
#   - app/reports_manager.py
#   - app/history_manager.py
#   - app/backup_manager.py
# Bibliotecas utilizadas: kivy, os, typing.
# ==============================================================================

import os
from typing import Any, Dict, Optional

from kivy.core.window import Window
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image as KivyImage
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
    Tela principal única (Home) do STUDIO ANDROID CPU.

    Abre diretamente sem animação inicial ou tutorial. Organiza a Home em
    fluxo claro: Importar imagem -> Aplicar máscaras (uma por uma começando
    pela máscara corporal) -> Selecionar idade e Aplicar filtro -> Visualizar
    a imagem final pronta na parte de baixo da Home.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.orientation = "vertical"
        self.spacing = dp(8)
        self.padding = dp(8)

        # Estado persistido durante giros de tela
        self.caminho_foto_atual: Optional[str] = None
        self.foto_carregada: Any = None
        self.resultado_atual: Any = None
        self.caminho_resultado_salvo: Optional[str] = None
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
        Monta a interface da Home preservando todos os estados e organizando
        a imagem final gerada na parte inferior da tela.
        """
        self.clear_widgets()
        eh_paisagem = Window.width >= Window.height

        scroll_raiz = ScrollView(size_hint=(1, 1))
        conteudo = BoxLayout(orientation="vertical", spacing=dp(10), size_hint_y=None)
        conteudo.bind(minimum_height=conteudo.setter("height"))

        # 1. TOPO DA HOME: BOTÃO IMPORTAR IMAGEM DOS ARQUIVOS
        barra_importacao = BoxLayout(
            orientation="horizontal" if eh_paisagem else "vertical",
            spacing=dp(8),
            size_hint_y=None,
            height=dp(48) if eh_paisagem else dp(96),
        )
        self.btn_importar_foto = Button(
            text="Importar Imagem dos Arquivos",
            size_hint_y=None,
            height=dp(44),
        )
        self.btn_importar_foto.bind(on_release=self._abrir_seletor_foto)
        barra_importacao.add_widget(self.btn_importar_foto)

        self.btn_iniciar_mascaras = Button(
            text="Aplicar Máscaras (Uma por Uma)",
            size_hint_y=None,
            height=dp(44),
            disabled=(self.foto_carregada is None),
        )
        self.btn_iniciar_mascaras.bind(on_release=self._iniciar_sequencia_mascaras)
        barra_importacao.add_widget(self.btn_iniciar_mascaras)
        conteudo.add_widget(barra_importacao)

        # 2. ÁREA CENTRAL: IMAGEM SELECIONADA + PINCEL/BORRACHA PERTO DA IMAGEM E CONTROLES
        linha_edicao = BoxLayout(
            orientation="horizontal" if eh_paisagem else "vertical",
            spacing=dp(8),
            size_hint_y=None,
            height=dp(360) if eh_paisagem else dp(660),
        )

        coluna_imagem = BoxLayout(orientation="vertical", spacing=dp(6))
        barra_pincel = BoxLayout(
            orientation="horizontal",
            spacing=dp(6),
            size_hint_y=None,
            height=dp(42),
        )
        self.btn_pincel = Button(
            text="Pincel",
            disabled=(self.foto_carregada is None),
        )
        self.btn_pincel.bind(on_release=lambda _x: self._selecionar_ferramenta("pincel_criacao"))
        self.btn_borracha = Button(
            text="Borracha",
            disabled=(self.foto_carregada is None),
        )
        self.btn_borracha.bind(on_release=lambda _x: self._selecionar_ferramenta("borracha"))
        self.btn_desfazer = Button(
            text="Desfazer",
            disabled=(self.foto_carregada is None),
        )
        self.btn_desfazer.bind(on_release=lambda _x: self.gerenciador_mascaras.desfazer())
        barra_pincel.add_widget(self.btn_pincel)
        barra_pincel.add_widget(self.btn_borracha)
        barra_pincel.add_widget(self.btn_desfazer)
        coluna_imagem.add_widget(barra_pincel)

        self.img_preview_original = KivyImage(
            source=self.caminho_foto_atual or "",
            allow_stretch=True,
            keep_ratio=True,
        )
        coluna_imagem.add_widget(self.img_preview_original)
        linha_edicao.add_widget(coluna_imagem)

        painel_passo = BoxLayout(orientation="vertical", spacing=dp(6))
        self.spinner_postura = Spinner(
            text=self.gerenciador_mascaras.postura_atual,
            values=("frente", "costas", "perfil", "tres_quartos", "sentada", "agachada", "deitada"),
            size_hint_y=None,
            height=dp(40),
        )
        self.spinner_postura.bind(text=self._ao_alterar_postura)
        painel_passo.add_widget(self.spinner_postura)

        self.label_passo_mascara = Label(
            text=self._texto_passo_mascara(),
            size_hint_y=None,
            height=dp(52),
        )
        painel_passo.add_widget(self.label_passo_mascara)

        botoes_sequencia = BoxLayout(orientation="horizontal", spacing=dp(6), size_hint_y=None, height=dp(42))
        btn_ant = Button(text="Etapa Anterior")
        btn_ant.bind(on_release=self._voltar_mascara)
        btn_concluir_etapa = Button(text="Concluir Esta Máscara")
        btn_concluir_etapa.bind(on_release=self._avancar_mascara)
        btn_fim = Button(text="Finalizar Todas")
        btn_fim.bind(on_release=self._finalizar_mascaras)
        botoes_sequencia.add_widget(btn_ant)
        botoes_sequencia.add_widget(btn_concluir_etapa)
        botoes_sequencia.add_widget(btn_fim)
        painel_passo.add_widget(botoes_sequencia)

        self.label_idade = Label(text=f"Opções de Idade: {self.idade_desejada} anos", size_hint_y=None, height=dp(28))
        painel_passo.add_widget(self.label_idade)

        self.slider_idade = Slider(min=1, max=60, step=1, value=self.idade_desejada, size_hint_y=None, height=dp(36))
        self.slider_idade.bind(value=self._ao_alterar_idade)
        painel_passo.add_widget(self.slider_idade)

        self.label_intensidade = Label(text=f"Intensidade: {int(self.intensidade_global * 100)}%", size_hint_y=None, height=dp(28))
        painel_passo.add_widget(self.label_intensidade)

        self.slider_intensidade = Slider(min=0.0, max=1.5, step=0.05, value=self.intensidade_global, size_hint_y=None, height=dp(36))
        self.slider_intensidade.bind(value=self._ao_alterar_intensidade)
        painel_passo.add_widget(self.slider_intensidade)

        self.btn_aplicar_filtro = Button(
            text="Aplicar Filtro e Gerar Imagem",
            size_hint_y=None,
            height=dp(48),
            disabled=not (self.foto_carregada is not None and self.gerenciador_mascaras.mascaras_finalizadas),
        )
        self.btn_aplicar_filtro.bind(on_release=self._executar_geracao)
        painel_passo.add_widget(self.btn_aplicar_filtro)

        self.barra_progresso = ProgressBar(max=100, value=0, size_hint_y=None, height=dp(18))
        painel_passo.add_widget(self.barra_progresso)

        linha_edicao.add_widget(painel_passo)
        conteudo.add_widget(linha_edicao)

        # 3. PARTE DE BAIXO DA HOME: EXIBIÇÃO DA IMAGEM PRONTA E BOTÕES DE SALVAR
        painel_resultado_inferior = BoxLayout(
            orientation="vertical",
            spacing=dp(6),
            size_hint_y=None,
            height=dp(220),
        )
        self.label_resultado_titulo = Label(
            text="Resultado Final (exibido aqui embaixo após aplicar o filtro)",
            size_hint_y=None,
            height=dp(30),
        )
        painel_resultado_inferior.add_widget(self.label_resultado_titulo)

        self.label_status_visual = Label(
            text="Importe uma imagem dos arquivos para começar pelas máscaras e aplicar o filtro.",
            halign="center",
            valign="middle",
            size_hint_y=None,
            height=dp(120),
        )
        self.label_status_visual.bind(size=self.label_status_visual.setter("text_size"))
        painel_resultado_inferior.add_widget(self.label_status_visual)

        linha_salvar = BoxLayout(orientation="horizontal", spacing=dp(8), size_hint_y=None, height=dp(44))
        self.btn_salvar = Button(text="Salvar Imagem Final", disabled=(self.resultado_atual is None))
        self.btn_salvar.bind(on_release=self._salvar_imagem_final)
        self.btn_salvar_historico = Button(
            text="Salvar Configuração no Histórico",
            disabled=(self.resultado_atual is None),
        )
        self.btn_salvar_historico.bind(on_release=self._salvar_no_historico)
        linha_salvar.add_widget(self.btn_salvar)
        linha_salvar.add_widget(self.btn_salvar_historico)
        painel_resultado_inferior.add_widget(linha_salvar)

        conteudo.add_widget(painel_resultado_inferior)
        scroll_raiz.add_widget(conteudo)
        self.add_widget(scroll_raiz)

    def _texto_passo_mascara(self) -> str:
        if self.gerenciador_mascaras.mascaras_finalizadas:
            return "Todas as 5 etapas de máscaras concluídas. Escolha a idade e toque em Aplicar Filtro e Gerar Imagem."
        if self.gerenciador_mascaras.sequencia_guiada_ativa:
            etapa = self.gerenciador_mascaras.obter_etapa_atual_sequencia()
            return (
                f"Etapa {etapa['indice_etapa'] + 1} de {etapa['total_etapas']}: "
                f"{etapa['titulo']} — {etapa['descricao']}"
            )
        return "Importe uma imagem para iniciar: 1. Corpo -> 2. Articulações -> 3. Músculos -> 4. Membros -> 5. Rosto, Pele e Cabelo."

    def _ao_girar_tela(self, _janela: Any, tamanho: Any) -> None:
        largura, altura = tamanho
        self.gerenciador_mascaras.orientacao_foto = "paisagem" if largura >= altura else "retrato"
        self._construir_componentes_interface()

    def _ao_alterar_postura(self, _spinner: Any, postura_id: str) -> None:
        self.gerenciador_mascaras.definir_postura(postura_id)
        self.label_passo_mascara.text = self._texto_passo_mascara()

    def _iniciar_sequencia_mascaras(self, _instancia: Any) -> None:
        self.gerenciador_mascaras.iniciar_sequencia_guiada()
        self.btn_aplicar_filtro.disabled = True
        self.label_passo_mascara.text = self._texto_passo_mascara()

    def _avancar_mascara(self, _instancia: Any) -> None:
        self.gerenciador_mascaras.concluir_etapa_atual()
        self.label_passo_mascara.text = self._texto_passo_mascara()
        if self.gerenciador_mascaras.mascaras_finalizadas and self.foto_carregada is not None:
            self.btn_aplicar_filtro.disabled = False

    def _voltar_mascara(self, _instancia: Any) -> None:
        self.gerenciador_mascaras.voltar_etapa_anterior()
        self.btn_aplicar_filtro.disabled = True
        self.label_passo_mascara.text = self._texto_passo_mascara()

    def _finalizar_mascaras(self, _instancia: Any) -> None:
        self.gerenciador_mascaras.finalizar_sequencia_guiada()
        self.label_passo_mascara.text = self._texto_passo_mascara()
        if self.foto_carregada is not None:
            self.btn_aplicar_filtro.disabled = False

    def _ao_alterar_idade(self, _slider: Any, valor: float) -> None:
        self.idade_desejada = int(round(valor))
        self.label_idade.text = f"Selecionar Idade: {self.idade_desejada} anos"

    def _ao_alterar_intensidade(self, _slider: Any, valor: float) -> None:
        self.intensidade_global = round(float(valor), 2)
        self.label_intensidade.text = f"Intensidade: {int(self.intensidade_global * 100)}%"

    def _selecionar_ferramenta(self, ferramenta: str) -> None:
        self.gerenciador_mascaras.ferramenta_atual = ferramenta
        nomes = {
            "pincel_criacao": "Pincel",
            "borracha": "Borracha",
            "pincel_remocao": "Remover",
            "reposicionar": "Mover",
        }
        nome_exibicao = nomes.get(ferramenta, ferramenta)
        self.label_status_visual.text = f"Ferramenta ativa ao lado da imagem: {nome_exibicao}."

    def _abrir_seletor_foto(self, _instancia: Any) -> None:
        self.label_status_visual.text = (
            "Selecione uma imagem JPEG/PNG dos arquivos do Android para liberar 'Aplicar Máscaras'."
        )

    def carregar_fotografia_caminho(self, caminho: str) -> None:
        from PIL import Image  # type: ignore

        img = Image.open(caminho).convert("RGB")
        self.caminho_foto_atual = caminho
        self.foto_carregada = img
        self.gerenciador_mascaras.largura_imagem = img.size[0]
        self.gerenciador_mascaras.altura_imagem = img.size[1]
        self.btn_iniciar_mascaras.disabled = False
        self.btn_pincel.disabled = False
        self.btn_borracha.disabled = False
        self.btn_desfazer.disabled = False
        self.img_preview_original.source = caminho
        self.img_preview_original.reload()
        self.gerenciador_mascaras.iniciar_sequencia_guiada()
        self.label_passo_mascara.text = self._texto_passo_mascara()
        self.label_status_visual.text = f"Imagem importada: {os.path.basename(caminho)} ({img.size[0]}x{img.size[1]})."

    def _executar_geracao(self, _instancia: Any) -> None:
        if self.foto_carregada is None:
            self.label_status_visual.text = "Importe uma fotografia antes de aplicar o filtro."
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
                "postura": self.gerenciador_mascaras.postura_atual,
                "callback_progresso": atualizar_progresso,
            },
        )

        self.ultimo_relatorio_tecnico = resposta.get("relatorio_tecnico", {})
        self.ultimo_relatorio_erro = resposta.get("relatorio_erro", {})

        if resposta.get("sucesso"):
            self.resultado_atual = resposta["imagem"]
            self.btn_salvar.disabled = False
            self.btn_salvar_historico.disabled = False
            self.label_resultado_titulo.text = f"Imagem Pronta — Idade {self.idade_desejada} anos (exibida abaixo)"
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
        self.caminho_resultado_salvo = destino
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
