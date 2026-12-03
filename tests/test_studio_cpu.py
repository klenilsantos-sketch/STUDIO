# ==============================================================================
# Nome do arquivo: test_studio_cpu.py
# Caminho: /tests/test_studio_cpu.py
# Finalidade: Bateria real de testes unitários e de integração do STUDIO ANDROID CPU.
#             Verifica perfis de 1 a 60 anos, máscaras anatômicas, articulações,
#             execução completa de generate_age_image, preservação de áreas
#             bloqueadas, relatórios, histórico, backup/restauração, validação de
#             código, criação de novas funções e exportação do pacote ZIP.
# O que ele controla: Validação automatizada executada via python3 -m unittest.
# Bibliotecas utilizadas: os, shutil, tempfile, unittest, zipfile.
# ==============================================================================

import os
import shutil
import tempfile
import unittest
import zipfile

from app.backup_manager import GerenciadorBackups
from app.bridge_cli import executar_acao
from app.customization_center import CentralPersonalizacao
from app.engines_manager import GerenciadorMotores
from app.function_creator import CriadorFuncoes
from app.history_manager import GerenciadorHistorico
from app.joints_manager import GerenciadorArticulacoes
from app.library_manager import GerenciadorBibliotecas
from app.masks_manager import GerenciadorMascaras
from app.reports_manager import formatar_relatorio_erro_texto, formatar_relatorio_tecnico_texto
from app.zip_exporter import gerar_pacote_completo_zip
from engine.age_engine import generate_age_image
from engine.vision_mediapipe import detectar_anatomia_local, diagnosticar_mediapipe_local
from engine.body_proportions import executar_motor_proporcoes_corporais
from engine.detail_reconstruction import executar_reconstrucao_detalhes
from engine.facial_rejuvenation import executar_rejuvenescimento_facial
from engine.hair_engine import executar_motor_cabelo
from engine.local_ai_bridge import inspecionar_capacidade_ia_local
from engine.quality_evaluator import avaliar_qualidade_transformacao
from engine.segmentation import (
    calcular_mapa_rugas_e_sulcos,
    detectar_regioes_capilares,
    gerar_mapa_pele_ycbcr,
    segmentar_subregioes_faciais,
    verificar_informacao_suficiente,
)
from engine.skin_reconstruction import executar_reconstrucao_pele
from models.age_profiles_generator import (
    calcular_perfil_padrao_idade,
    gerar_todos_os_60_perfis,
    restaurar_perfil_original,
)
from models.anatomical_definitions import (
    ARTICULACOES_ANATOMICAS,
    REGIOES_CAPILARES,
    REGIOES_ESQUELETO_MEMBROS,
    REGIOES_FACIAIS_DETALHES,
    REGIOES_MUSCULARES_EXTERNAS,
)


class TestStudioAndroidCpu(unittest.TestCase):
    """
    Conjunto de testes reais para validar todas as camadas do aplicativo.
    """

    def test_01_definicoes_anatomicas_completas(self) -> None:
        self.assertEqual(len(REGIOES_ESQUELETO_MEMBROS), 32)
        self.assertEqual(len(REGIOES_MUSCULARES_EXTERNAS), 21)
        self.assertEqual(len(ARTICULACOES_ANATOMICAS), 19)

    def test_02_sessenta_perfis_independentes_e_restauracao(self) -> None:
        catalogo = gerar_todos_os_60_perfis()
        self.assertEqual(len(catalogo["perfis"]), 60)
        for idade in range(1, 61):
            self.assertIn(str(idade), catalogo["perfis"])

        with tempfile.TemporaryDirectory() as tmp:
            caminho_json = os.path.join(tmp, "age_profiles.json")
            p10 = calcular_perfil_padrao_idade(10)
            p25 = calcular_perfil_padrao_idade(25)
            self.assertNotEqual(p10["regioes"]["cabeca"]["largura"], p25["regioes"]["cabeca"]["largura"])

            restaurado = restaurar_perfil_original(10, caminho_json)
            self.assertEqual(restaurado["idade"], 10)
            self.assertFalse(restaurado["personalizado"])

    def test_03_mascaras_e_desfazer_refazer_e_protecao(self) -> None:
        ger = GerenciadorMascaras(1000, 1200)
        ger.definir_postura("tres_quartos", "retrato")
        ger.aplicar_traco_pincel("rosto", 0.5, 0.2, "pincel_criacao", 30)
        self.assertTrue(ger.mascaras["rosto"].ativa)

        ger.configurar_protecao_e_margens("cabeca", bloqueada=True, margem_px=15)
        with self.assertRaises(PermissionError):
            ger.aplicar_traco_pincel("cabeca", 0.5, 0.15)

        self.assertTrue(ger.desfazer())
        self.assertFalse(ger.mascaras["cabeca"].bloqueada)
        self.assertTrue(ger.refazer())
        self.assertTrue(ger.mascaras["cabeca"].bloqueada)

        ger.aplicar_traco_pincel("mascara_corporal", 0.5, 0.5, "pincel_criacao", 20)
        primeira = ger.iniciar_sequencia_guiada()
        self.assertEqual(primeira.id_regiao, "mascara_corporal")
        self.assertEqual(ger.obter_etapa_atual_sequencia()["etapa_id"], "corpo_inteiro")
        e2 = ger.concluir_etapa_atual()
        self.assertEqual(e2["etapa_id"], "articulacoes")
        self.assertTrue(ger.mascaras["mascara_corporal"].concluida)
        self.assertGreaterEqual(ger.mascaras["mascara_corporal"].transparencia, 0.85)
        e3 = ger.concluir_etapa_atual()
        self.assertEqual(e3["etapa_id"], "muscular")
        e4 = ger.concluir_etapa_atual()
        self.assertEqual(e4["etapa_id"], "esqueleto")
        e5 = ger.concluir_etapa_atual()
        self.assertEqual(e5["etapa_id"], "facial_cabelo")
        efim = ger.concluir_etapa_atual()
        self.assertTrue(efim["finalizada"])

        ger.iniciar_sequencia_guiada()
        passo2 = ger.avancar_proxima_mascara()
        self.assertEqual(passo2["indice"], 1)
        fim = ger.finalizar_sequencia_guiada()
        self.assertTrue(fim["finalizada"])

    def test_04_articulacoes_arraste_bloqueio_e_exclusao(self) -> None:
        arts = GerenciadorArticulacoes()
        self.assertEqual(len(arts.pontos), 19)
        arts.reposicionar_ponto("ombro_esquerdo", 0.66, 0.30)
        self.assertAlmostEqual(arts.pontos["ombro_esquerdo"].x, 0.66, places=2)

        arts.alternar_bloqueio("ombro_esquerdo", True)
        with self.assertRaises(PermissionError):
            arts.reposicionar_ponto("ombro_esquerdo", 0.70, 0.35)

        arts.excluir_ponto("joelho_direito")
        ativos = arts.exportar_para_motor()
        self.assertEqual(len(ativos), 18)

    def test_05_motor_geometrico_preserva_area_bloqueada_e_gera_relatorios(self) -> None:
        # Cria imagem sintética 24x24 RGB em lista pura com gradiente determinístico
        grade = [
            [((x * 10) % 255, (y * 10) % 255, ((x + y) * 5) % 255) for x in range(24)]
            for y in range(24)
        ]

        ger_m = GerenciadorMascaras(24, 24)
        ger_m.aplicar_traco_pincel("tronco", 0.5, 0.5, "pincel_criacao", 6)
        ger_m.configurar_protecao_e_margens("cabeca", bloqueada=True, margem_px=2)
        ger_m.mascaras["cabeca"].centro_x = 0.2
        ger_m.mascaras["cabeca"].centro_y = 0.2
        ger_m.mascaras["cabeca"].raio_x = 0.15
        ger_m.mascaras["cabeca"].raio_y = 0.15

        arts = GerenciadorArticulacoes()
        resposta = generate_age_image(
            photo=grade,
            source_age=30,
            target_age=10,
            masks=ger_m.exportar_para_motor(),
            joints=arts.exportar_para_motor(),
            options={"intensidade_global": 1.0},
        )

        self.assertTrue(resposta["sucesso"])
        self.assertEqual(resposta["relatorio_tecnico"]["idade_selecionada"], 10)
        self.assertEqual(resposta["relatorio_tecnico"]["resolucao_original"], [24, 24])
        self.assertFalse(resposta["relatorio_erro"]["ocorreu_erro"])

        texto_tec = formatar_relatorio_tecnico_texto(resposta["relatorio_tecnico"])
        texto_err = formatar_relatorio_erro_texto(resposta["relatorio_erro"])
        self.assertIn("RELATÓRIO TÉCNICO COMPLETO", texto_tec)
        self.assertIn("sem erros detectados", texto_err)

    def test_06_motor_erro_estruturado_quando_idade_invalida(self) -> None:
        grade = [[(10, 20, 30) for _ in range(8)] for _ in range(8)]
        resposta = generate_age_image(grade, None, 99, [], [], {})
        self.assertFalse(resposta["sucesso"])
        self.assertTrue(resposta["relatorio_erro"]["ocorreu_erro"])
        self.assertEqual(resposta["relatorio_erro"]["nome_erro"], "ValueError")

    def test_07_historico_nao_salva_sem_sucesso_e_versiona(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hist = GerenciadorHistorico(os.path.join(tmp, "history.json"))
            with self.assertRaises(ValueError):
                hist.salvar_configuracao("Falha", 15, None, "frente", {}, [], [], {}, {}, False)

            v1 = hist.salvar_configuracao("Teste 15", 15, 30, "frente", {}, [], [], {}, {"sequencia_processamento": ["ok"]}, True)
            v2 = hist.salvar_configuracao("Teste 15 v2", 15, 30, "frente", {}, [], [], {}, {"sequencia_processamento": ["ok"]}, True, versao_origem_id=v1["id"])
            self.assertEqual(v1["versao"], 1)
            self.assertEqual(v2["versao"], 2)

    def test_08_central_personalizacao_backup_e_criador_funcoes(self) -> None:
        central = CentralPersonalizacao()
        arquivos = central.listar_arquivos_reais()
        caminhos = {a["caminho"] for a in arquivos}
        self.assertIn("engine/age_engine.py", caminhos)
        self.assertIn("engine/age_model.py", caminhos)

        teste_errado = central.testar_codigo("engine/age_engine.py", "def quebrado(:\n pass")
        self.assertFalse(teste_errado["aprovado"])

        teste_ok = central.testar_codigo("engine/age_engine.py", "def ok():\n    return 1\n")
        self.assertTrue(teste_ok["aprovado"])

        libs = GerenciadorBibliotecas().consultar_bibliotecas()
        self.assertGreaterEqual(len(libs["bibliotecas"]), 4)

    def test_09_backup_e_restauracao_isolada(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "app"), exist_ok=True)
            os.makedirs(os.path.join(tmp, "storage"), exist_ok=True)
            arq_teste = os.path.join(tmp, "app", "main.py")
            with open(arq_teste, "w", encoding="utf-8") as f:
                f.write("# versao original\n")

            bkp = GerenciadorBackups(tmp)
            reg = bkp.criar_backup("principal", "Teste unitario", marcar_como_estavel=True)
            with open(arq_teste, "w", encoding="utf-8") as f:
                f.write("# versao quebrada\n")

            bkp.recuperar_ultima_versao_estavel("Erro simulado de boot")
            with open(arq_teste, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "# versao original\n")

    def test_10_exportacao_zip_sem_fotos_pessoais(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            destino_zip = os.path.join(tmp, "pacote.zip")
            caminho = gerar_pacote_completo_zip(caminho_saida_zip=destino_zip)
            self.assertTrue(os.path.exists(caminho))
            with zipfile.ZipFile(caminho, "r") as zf:
                nomes = zf.namelist()
                self.assertIn("engine/age_engine.py", nomes)
                self.assertIn("engine/age_model.py", nomes)
                self.assertIn("docs/CONTEXTO_COMPLETO_PARA_IA.md", nomes)
                self.assertIn("requirements.txt", nomes)
                self.assertIn("buildozer.spec", nomes)
                for n in nomes:
                    self.assertFalse(n.lower().endswith((".jpg", ".jpeg", ".png")))

    def test_11_editor_motor_teste_real_funcao_e_protecao_obrigatoria(self) -> None:
        central = CentralPersonalizacao()
        insp = central.inspecionar_arquivo_detalhado("engine/age_model.py")
        self.assertEqual(insp["versao_motor"], "2.0.0")
        self.assertEqual(len(insp["restricoes"]), 16)
        self.assertGreaterEqual(len(insp["funcoes_detalhadas"]), 7)
        fn_seg = next(f for f in insp["funcoes_detalhadas"] if f["nome"] == "aplicar_restricoes_de_seguranca")
        self.assertEqual(len(fn_seg["secoes_doc"]), 11)

        # Teste real completo em imagem demo 32x32 com o código atual
        teste_ok = central.testar_motor_completo()
        self.assertTrue(teste_ok["aprovado"], msg=str(teste_ok))
        self.assertEqual(teste_ok["metricas_demo"]["pixels_bloqueados_alterados"], 0)
        self.assertGreater(teste_ok["metricas_demo"]["pixels_editados_alterados"], 0)

        # Tentativa de desativar regra obrigatória de proteção deve falhar no teste real
        with open(os.path.join(central.raiz, "engine", "age_model.py"), "r", encoding="utf-8") as arq:
            cod_model = arq.read()
        cod_inseguro = cod_model.replace(
            '"protecao_obrigatoria_bloqueadas": True,',
            '"protecao_obrigatoria_bloqueadas": False,',
        )
        teste_inseguro = central.testar_motor_completo(codigo_age_model=cod_inseguro)
        self.assertFalse(teste_inseguro["aprovado"])

        # Edição isolada de uma única função via AST splice + diff
        nova_fn = fn_seg["codigo_funcao"].replace("0.35", "0.34")
        splice = central.substituir_funcao_codigo(
            "engine/age_model.py",
            "aplicar_restricoes_de_seguranca",
            nova_fn,
            codigo_base=cod_model,
        )
        self.assertTrue(splice["sucesso"])
        diff = central.comparar_codigos_motor(cod_model, splice["codigo_atualizado"])
        self.assertTrue(diff["tem_diferencas"])
        self.assertGreaterEqual(diff["adicoes"], 1)

        teste_splice = central.testar_motor_completo(codigo_age_model=splice["codigo_atualizado"])
        self.assertTrue(teste_splice["aprovado"], msg=str(teste_splice))

    def test_12_segmentacao_ycbcr_e_verificacao_info(self) -> None:
        self.assertEqual(len(REGIOES_FACIAIS_DETALHES), 10)
        self.assertEqual(len(REGIOES_CAPILARES), 3)

        w, h = 24, 24
        grade = [[[210.0, 160.0, 132.0] for _ in range(w)] for _ in range(h)]
        # Sulco escuro horizontal simulando ruga na testa
        for x in range(6, 18):
            grade[8][x] = [130.0, 95.0, 78.0]

        pele = gerar_mapa_pele_ycbcr(grade, w, h)
        rugas = calcular_mapa_rugas_e_sulcos(grade, w, h)
        self.assertGreater(pele[4][4], 0.4)
        self.assertGreater(rugas[8][12], 0.05)

        # Região pequena (< 6px) deve ser rejeitada
        info_peq = verificar_informacao_suficiente(grade, w, h, 2, 2, 4, 4)
        self.assertFalse(info_peq["suficiente"])

        # Região >= 6px porém uniforme (lisa) também deve ser rejeitada por contraste
        grade_lisa = [[[180.0, 140.0, 120.0] for _ in range(w)] for _ in range(h)]
        info_lisa = verificar_informacao_suficiente(grade_lisa, w, h, 4, 4, 14, 14)
        self.assertFalse(info_lisa["suficiente"])

        # Região >= 6px com textura/sulco real deve ser aprovada
        info_ok = verificar_informacao_suficiente(grade, w, h, 4, 4, 16, 16)
        self.assertTrue(info_ok["suficiente"])

    def test_13_rejuvenescimento_facial_e_protecao(self) -> None:
        w, h = 28, 28
        grade = [[[214.0, 164.0, 136.0] for _ in range(w)] for _ in range(h)]
        for x in range(8, 20):
            grade[12][x] = [135.0, 98.0, 82.0]

        mapa_prot = [[0.0 for _ in range(w)] for _ in range(h)]
        for yy in range(4):
            for xx in range(4):
                mapa_prot[yy][xx] = 1.0

        mascaras = [
            {
                "id_regiao": "pele_rosto",
                "camada": "facial",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.5,
                "centro_y": 0.5,
                "raio_x": 0.35,
                "raio_y": 0.35,
                "margem_px": 2,
            }
        ]
        seg_f = segmentar_subregioes_faciais(mascaras, [], w, h)
        res = executar_rejuvenescimento_facial(
            grade,
            w,
            h,
            seg_f,
            mapa_prot,
            {"reducao_rugas": 0.75, "preservacao_poros": 0.80, "ajuste_contorno": 0.25},
            1.0,
        )
        self.assertTrue(res["executado"])
        # Pixel bloqueado preservado exatamente igual
        self.assertEqual(res["grade_saida"][1][1], grade[1][1])
        # Sulco escuro deve ter sido suavizado/clareado na direção da pele saudável
        self.assertGreater(res["grade_saida"][12][14][0], grade[12][14][0])

    def test_14_reconstrucao_pele_bilateral_preserva_bloqueio(self) -> None:
        w, h = 24, 24
        grade = [[[208.0, 158.0, 132.0] for _ in range(w)] for _ in range(h)]
        # Pequena mancha localizada no centro facial
        grade[12][12] = [148.0, 108.0, 95.0]
        mapa_m = [[1.0 if 5 <= x <= 19 and 5 <= y <= 19 else 0.0 for x in range(w)] for y in range(h)]
        mapa_prot = [[1.0 if (x < 4 and y < 4) else 0.0 for x in range(w)] for y in range(h)]

        res = executar_reconstrucao_pele(
            grade,
            w,
            h,
            mapa_m,
            mapa_prot,
            {"uniformizacao_tom": 0.6, "suavizacao_bilateral": 0.5, "reducao_manchas": 0.65, "preservacao_textura": 0.8},
            1.0,
        )
        self.assertTrue(res["executado"])
        self.assertEqual(res["grade_saida"][1][1], grade[1][1])
        self.assertGreater(res["grade_saida"][12][12][0], grade[12][12][0])

    def test_15_motor_cabelo_tonalizacao_e_brilho(self) -> None:
        w, h = 24, 24
        # Fios grisalhos (baixa saturação, luminância médio-alta) e 1 pixel de brilho especular intenso
        grade = [[[165.0, 163.0, 161.0] for _ in range(w)] for _ in range(h)]
        grade[10][12] = [248.0, 248.0, 248.0]  # brilho especular alto deve ser protegido
        grade[1][1] = [165.0, 163.0, 161.0]

        mapa_prot = [[1.0 if (x < 4 and y < 4) else 0.0 for x in range(w)] for y in range(h)]
        mascaras = [
            {
                "id_regiao": "cabelo_contorno",
                "camada": "cabelo",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.5,
                "centro_y": 0.45,
                "raio_x": 0.35,
                "raio_y": 0.30,
                "margem_px": 2,
            }
        ]
        seg_c = detectar_regioes_capilares(grade, w, h, mascaras)
        res = executar_motor_cabelo(
            grade,
            w,
            h,
            seg_c,
            mapa_prot,
            {"reducao_fios_brancos": 0.80, "intensidade_cor": 0.45, "tom_alvo_rgb": [58, 42, 32]},
            1.0,
        )
        self.assertTrue(res["executado"])
        self.assertEqual(res["grade_saida"][1][1], grade[1][1])
        # Fio grisalho escurecido em direção ao tom alvo
        self.assertLess(res["grade_saida"][10][10][0], grade[10][10][0])
        # Brilho especular preservado bem mais claro que fios vizinhos escurecidos
        self.assertGreater(res["grade_saida"][10][12][0], res["grade_saida"][10][10][0] + 50.0)

    def test_16_proporcoes_corporais_postura_e_bloqueio(self) -> None:
        w, h = 24, 24
        grade = [[[(x * 9) % 255, (y * 11) % 255, 110] for x in range(w)] for y in range(h)]
        mapa_prot = [[1.0 if (x < 4 and y < 4) else 0.0 for x in range(w)] for y in range(h)]
        perfil_18 = calcular_perfil_padrao_idade(18)

        # Em postura 'costas', a máscara facial frontal 'bochecha_esquerda' não deve ser ajustada como visível
        mascaras = [
            {
                "id_regiao": "tronco",
                "camada": "esqueleto",
                "grupo_parametro": "tronco",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.55,
                "centro_y": 0.55,
                "raio_x": 0.25,
                "raio_y": 0.25,
                "margem_px": 2,
            },
            {
                "id_regiao": "rosto",
                "camada": "esqueleto",
                "grupo_parametro": "rosto",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.5,
                "centro_y": 0.2,
                "raio_x": 0.15,
                "raio_y": 0.15,
                "margem_px": 2,
            },
        ]
        res = executar_motor_proporcoes_corporais(
            grade,
            w,
            h,
            mascaras,
            [],
            perfil_18,
            mapa_prot,
            {"ajuste_tronco": 1.15},
            1.0,
            postura="costas",
        )
        self.assertEqual(res["grade_saida"][1][1], grade[1][1])
        ajustadas = [r["regiao"] for r in res["regioes_ajustadas"]]
        self.assertIn("tronco", ajustadas)
        self.assertNotIn("rosto", ajustadas)

    def test_17_reconstrucao_detalhes_recusa_sem_informacao(self) -> None:
        w, h = 28, 28
        # Grade lisa onde lábios não têm contraste + região de olhos com borda real nítida
        grade = [[[200.0, 150.0, 128.0] for _ in range(w)] for _ in range(h)]
        for x in range(8, 20):
            grade[9][x] = [70.0, 50.0, 45.0]
            grade[10][x] = [230.0, 200.0, 180.0]
        mapa_prot = [[0.0 for _ in range(w)] for _ in range(h)]

        mascaras = [
            {
                "id_regiao": "regiao_olhos",
                "camada": "facial",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.5,
                "centro_y": 0.35,
                "raio_x": 0.24,
                "raio_y": 0.16,
                "margem_px": 2,
            },
            {
                "id_regiao": "labios",
                "camada": "facial",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.5,
                "centro_y": 0.78,
                "raio_x": 0.18,
                "raio_y": 0.12,
                "margem_px": 2,
            },
        ]
        res = executar_reconstrucao_detalhes(
            grade,
            w,
            h,
            mascaras,
            mapa_prot,
            {"nitidez_olhos_labios": 0.6, "lado_minimo_px": 6, "contraste_minimo_std": 3.5},
            1.0,
        )
        self.assertIn("regiao_olhos", res["regioes_reconstruidas"])
        self.assertNotIn("labios", res["regioes_reconstruidas"])
        self.assertTrue(any("labios" in lim for lim in res["limitacoes_registradas"]))

    def test_18_ponte_ia_local_honesta_sem_simulacao(self) -> None:
        diag = inspecionar_capacidade_ia_local()
        self.assertIn("tem_onnxruntime", diag)
        self.assertIn("tem_tflite", diag)
        self.assertIn("modelos_encontrados", diag)
        # No container padrão não há modelo nem runtime simulado
        self.assertIsInstance(diag["disponivel_para_inferencia"], bool)
        self.assertTrue(len(diag["mensagem"]) > 10)

    def test_19_pipeline_integrado_46_para_18_e_engines_manager(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Testa GerenciadorMotores isolado em diretório temporário
            os.makedirs(os.path.join(tmp, "storage"), exist_ok=True)
            mgr = GerenciadorMotores(tmp)
            cfg = mgr.carregar_config()
            self.assertEqual(len(cfg["motores"]), 7)
            salvo = mgr.salvar_motor("rejuvenescimento_facial", habilitado=True, parametros={"reducao_rugas": 0.72})
            self.assertAlmostEqual(salvo["parametros"]["reducao_rugas"], 0.72, places=2)

            for mid in [
                "segmentacao",
                "rejuvenescimento_facial",
                "reconstrucao_pele",
                "cabelo",
                "proporcoes_corporais",
                "reconstrucao_detalhes",
                "ia_local",
            ]:
                tmod = mgr.testar_modulo(mid)
                self.assertTrue(tmod["aprovado"], msg=f"Falha no módulo {mid}: {tmod}")
                self.assertGreaterEqual(tmod["pico_memoria_kb"], 0.0)

        # Execução real do pipeline integrado em 15 etapas (46 -> 18 anos)
        w, h = 28, 28
        grade = [[[210, 160, 134] for _ in range(w)] for _ in range(h)]
        for x in range(8, 20):
            grade[9][x] = [132, 96, 80]
        for y in range(2, 7):
            for x in range(8, 20):
                grade[y][x] = [170, 168, 166]

        ger_m = GerenciadorMascaras(w, h)
        ger_m.aplicar_traco_pincel("pele_rosto", 0.5, 0.45, "pincel_criacao", 8)
        ger_m.aplicar_traco_pincel("cabelo_contorno", 0.5, 0.18, "pincel_criacao", 6)
        ger_m.configurar_protecao_e_margens("braco_esquerdo", bloqueada=True, margem_px=2)
        ger_m.mascaras["braco_esquerdo"].centro_x = 0.1
        ger_m.mascaras["braco_esquerdo"].centro_y = 0.85
        ger_m.mascaras["braco_esquerdo"].raio_x = 0.12
        ger_m.mascaras["braco_esquerdo"].raio_y = 0.12

        arts = GerenciadorArticulacoes()
        resp = generate_age_image(
            photo=grade,
            source_age=46,
            target_age=18,
            masks=ger_m.exportar_para_motor(),
            joints=arts.exportar_para_motor(),
            options={"intensidade_global": 1.0, "postura": "frente"},
        )
        self.assertTrue(resp["sucesso"], msg=str(resp.get("relatorio_erro")))
        rel = resp["relatorio_tecnico"]
        self.assertEqual(rel["versao_motor"], "2.0.0")
        self.assertEqual(rel["idade_referencia"], 46)
        self.assertEqual(rel["idade_selecionada"], 18)
        self.assertGreater(rel["pico_memoria_kb"], 0.0)
        self.assertGreaterEqual(len(rel["motores_executados"]), 2)
        self.assertEqual(tuple(resp["imagem"][24][3]), tuple(grade[24][3]))

        # Verifica também que o ZIP inclui os novos motores e documentação
        with tempfile.TemporaryDirectory() as tmp_zip:
            caminho_zip = gerar_pacote_completo_zip(caminho_saida_zip=os.path.join(tmp_zip, "pacote_v2.zip"))
            with zipfile.ZipFile(caminho_zip, "r") as zf:
                nomes = set(zf.namelist())
                for arq_esperado in [
                    "engine/segmentation.py",
                    "engine/facial_rejuvenation.py",
                    "engine/skin_reconstruction.py",
                    "engine/hair_engine.py",
                    "engine/body_proportions.py",
                    "engine/detail_reconstruction.py",
                    "engine/local_ai_bridge.py",
                    "app/engines_manager.py",
                    "models/local_ai/README.md",
                ]:
                    self.assertIn(arq_esperado, nomes)

    def test_20_avaliador_qualidade_e_matriz_capacidades(self) -> None:
        diag = inspecionar_capacidade_ia_local()
        self.assertIn("matriz_capacidades", diag)
        matriz = diag["matriz_capacidades"]
        for cat in [
            "efetivamente_implementada",
            "implementada_parcialmente",
            "depende_de_modelos_adicionais",
            "incompativel_com_hardware_cpu_android",
        ]:
            self.assertIn(cat, matriz)
            self.assertGreater(len(matriz[cat]), 0)

        w, h = 24, 24
        orig = [[[195, 148, 122] if (x + y) % 2 == 0 else [188, 141, 115] for x in range(w)] for y in range(h)]
        final = [[list(orig[y][x]) for x in range(w)] for y in range(h)]
        mapa_edit = [[1.0 if (4 <= x < 20 and 4 <= y < 20) else 0.0 for x in range(w)] for y in range(h)]
        mapa_prot = [[1.0 if (x < 3 or y < 3) else 0.0 for x in range(w)] for y in range(h)]

        # Caso íntegro: mantém áreas bloqueadas intactas
        av = avaliar_qualidade_transformacao(
            orig,
            final,
            w,
            h,
            mapa_edit,
            mapa_prot,
            tempo_ms=12.5,
            pico_memoria_kb=128.0,
        )
        self.assertEqual(av["pixels_bloqueados_alterados"], 0)
        self.assertTrue(av["invariancia_areas_bloqueadas"])
        self.assertGreaterEqual(av["pontuacao_geral"], 80.0)

        # Caso com violação de área bloqueada: deve denunciar sem mascarar
        final_violado = [[list(orig[y][x]) for x in range(w)] for y in range(h)]
        final_violado[1][1] = [10, 20, 30]
        av_violado = avaliar_qualidade_transformacao(orig, final_violado, w, h, mapa_edit, mapa_prot)
        self.assertGreaterEqual(av_violado["pixels_bloqueados_alterados"], 1)
        self.assertFalse(av_violado["invariancia_areas_bloqueadas"])
        self.assertEqual(av_violado["classificacao"], "revisao_recomendada")

    def test_21_transformacoes_bidirecionais_1_a_60_e_tornozelos(self) -> None:
        # Garante que 'tornozelos' possui perfil independente nos 60 perfis e atua de forma distinta por idade
        import json as _json
        with open("models/age_profiles.json", "r", encoding="utf-8") as _fp:
            dados_perfis = _json.load(_fp)
        perfis = dados_perfis["perfis"]
        self.assertEqual(len(perfis), 60)
        p10 = perfis["10"]
        p46 = perfis["46"]
        p60 = perfis["60"]
        for p in (p10, p46, p60):
            self.assertIn("tornozelos", p["regioes"])
            self.assertIn("pele_textura", p["motores"])
            self.assertIn("prateamento_progressivo", p["motores"]["cabelo"])

        self.assertNotEqual(
            p10["regioes"]["tornozelos"]["largura"],
            p46["regioes"]["tornozelos"]["largura"],
        )

        # Monta imagem sintética realista com textura facial, cabelo e tornozelos
        w, h = 36, 48
        grade = [[[198, 152, 126] if (x + y) % 3 != 0 else [190, 144, 118] for x in range(w)] for y in range(h)]
        for y in range(2, 10):
            for x in range(10, 26):
                grade[y][x] = [145, 138, 132]  # cabelo com leve prateamento
        for x in range(12, 24):
            grade[14][x] = [138, 102, 84]  # linha de expressão/olho

        ger_m = GerenciadorMascaras(w, h)
        ger_m.aplicar_traco_pincel("pele_rosto", 0.5, 0.30, "pincel_criacao", 8)
        ger_m.aplicar_traco_pincel("cabelo_contorno", 0.5, 0.12, "pincel_criacao", 6)
        ger_m.aplicar_traco_pincel("tornozelo_esquerdo", 0.42, 0.85, "pincel_criacao", 4)
        ger_m.aplicar_traco_pincel("tornozelo_direito", 0.58, 0.85, "pincel_criacao", 4)
        ger_m.configurar_protecao_e_margens("braco_direito", bloqueada=True, margem_px=2)
        ger_m.mascaras["braco_direito"].centro_x = 0.08
        ger_m.mascaras["braco_direito"].centro_y = 0.55
        ger_m.mascaras["braco_direito"].raio_x = 0.08
        ger_m.mascaras["braco_direito"].raio_y = 0.08
        arts = GerenciadorArticulacoes()
        mascaras_exportadas = ger_m.exportar_para_motor()
        articulacoes_exportadas = arts.exportar_para_motor()

        pares_idades = [
            (46, 18, "rejuvenescimento"),
            (55, 25, "rejuvenescimento"),
            (35, 10, "rejuvenescimento"),
            (10, 30, "envelhecimento"),
            (18, 50, "envelhecimento"),
            (25, 60, "envelhecimento"),
            (5, 40, "envelhecimento"),
            (20, 20, "neutra"),
        ]
        for idade_orig, idade_dest, direcao_esperada in pares_idades:
            resp = generate_age_image(
                photo=grade,
                source_age=idade_orig,
                target_age=idade_dest,
                masks=mascaras_exportadas,
                joints=articulacoes_exportadas,
                options={"intensidade_global": 1.0, "postura": "frente"},
            )
            self.assertTrue(resp["sucesso"], msg=f"Falha em {idade_orig}->{idade_dest}: {resp.get('relatorio_erro')}")
            rel = resp["relatorio_tecnico"]
            self.assertEqual(rel["direcao_etaria"], direcao_esperada)
            av = rel["avaliacao_qualidade"]
            self.assertEqual(av["pixels_bloqueados_alterados"], 0, msg=f"Violação em {idade_orig}->{idade_dest}")
            self.assertTrue(av["invariancia_areas_bloqueadas"])
            self.assertIn("matriz_capacidades", rel)
            # Pixel dentro da área bloqueada do braço direito permanece idêntico
            self.assertEqual(tuple(resp["imagem"][26][2]), tuple(grade[26][2]))

    def test_22_multiresolucao_desempenho_e_zip_com_quality_evaluator(self) -> None:
        for w, h in [(24, 24), (48, 64), (96, 96)]:
            grade = [[[202, 155, 128] if (x + y) % 2 == 0 else [194, 147, 120] for x in range(w)] for y in range(h)]
            ger_m = GerenciadorMascaras(w, h)
            ger_m.aplicar_traco_pincel("pele_rosto", 0.5, 0.35, "pincel_criacao", max(4, w // 6))
            resp = generate_age_image(
                photo=grade,
                source_age=46,
                target_age=18,
                masks=ger_m.exportar_para_motor(),
                joints=GerenciadorArticulacoes().exportar_para_motor(),
                options={"intensidade_global": 1.0, "postura": "frente"},
            )
            self.assertTrue(resp["sucesso"], msg=f"Falha resolução {w}x{h}: {resp.get('relatorio_erro')}")
            av = resp["relatorio_tecnico"]["avaliacao_qualidade"]
            self.assertTrue(av["invariancia_areas_bloqueadas"])
            self.assertGreater(av["pontuacao_geral"], 50.0)
            self.assertGreater(resp["relatorio_tecnico"]["tempo_processamento_ms"], 0.0)

        # Confirma que quality_evaluator.py está na Central de Personalização com docstrings em 11 pontos e no ZIP
        central = CentralPersonalizacao()
        insp = central.inspecionar_arquivo_detalhado("engine/quality_evaluator.py")
        self.assertGreaterEqual(len(insp["funcoes_detalhadas"]), 2)
        self.assertTrue(all(len(f.get("secoes_doc", {})) >= 11 for f in insp["funcoes_detalhadas"]))

        with tempfile.TemporaryDirectory() as tmp_zip:
            caminho_zip = gerar_pacote_completo_zip(caminho_saida_zip=os.path.join(tmp_zip, "pacote_qualidade.zip"))
            with zipfile.ZipFile(caminho_zip, "r") as zf:
                self.assertIn("engine/quality_evaluator.py", set(zf.namelist()))

    def test_23_seis_bibliotecas_locais_e_mediapipe_offline(self) -> None:
        libs = GerenciadorBibliotecas().consultar_bibliotecas()["bibliotecas"]
        por_nome = {b["nome"]: b for b in libs}
        for obrigatoria in [
            "pillow",
            "numpy",
            "opencv-python-headless",
            "scipy",
            "scikit-image",
            "mediapipe",
        ]:
            self.assertIn(obrigatoria, por_nome)
            self.assertIsNotNone(por_nome[obrigatoria]["versao_instalada"], msg=f"{obrigatoria} não instalada")

        diag = diagnosticar_mediapipe_local()
        self.assertTrue(diag["mediapipe_disponivel"])
        self.assertTrue(diag["modo_offline"])
        self.assertGreater(diag["modelos_tflite_embutidos_count"], 0)

        sample_path = os.path.join("src", "assets", "images", "sample_frontal_person_1796297154176.jpg")
        self.assertTrue(os.path.isfile(sample_path))
        vis = detectar_anatomia_local(sample_path, incluir_segmentacao_corporal=True)
        self.assertTrue(vis["detectado"], msg=str(vis))
        self.assertTrue(vis["pose_detectada"])
        self.assertGreaterEqual(len(vis["articulacoes_sugeridas"]), 19)
        self.assertGreaterEqual(vis["face_landmarks_count"], 468)
        for chave_masc in ["rosto", "regiao_olhos", "nariz", "labios", "contorno_facial"]:
            self.assertIn(chave_masc, vis["mascaras_sugeridas"])

        central = CentralPersonalizacao()
        insp_mp = central.inspecionar_arquivo_detalhado("engine/vision_mediapipe.py")
        self.assertGreaterEqual(len(insp_mp["funcoes_detalhadas"]), 4)
        self.assertTrue(all(len(f.get("secoes_doc", {})) >= 11 for f in insp_mp["funcoes_detalhadas"]))

        with tempfile.TemporaryDirectory() as tmp_zip:
            caminho_zip = gerar_pacote_completo_zip(caminho_saida_zip=os.path.join(tmp_zip, "pacote_mp.zip"))
            with zipfile.ZipFile(caminho_zip, "r") as zf:
                self.assertIn("engine/vision_mediapipe.py", set(zf.namelist()))

    def test_24_bridge_cli_processamento_imagem_real_e_idades_distintas(self) -> None:
        import base64
        import io
        from PIL import Image

        sample_path = os.path.join("src", "assets", "images", "sample_frontal_person_1796297154176.jpg")
        det = executar_acao("detectar_visao_local", {"caminho_imagem": sample_path})
        self.assertTrue(det["detectado"])
        self.assertGreaterEqual(det["face_landmarks_count"], 468)

        with Image.open(sample_path) as im:
            im_reduzida = im.convert("RGB").resize((240, 320))
            buf = io.BytesIO()
            im_reduzida.save(buf, format="PNG")
            data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        ger_m = GerenciadorMascaras(240, 320)
        rosto_box = det["mascaras_sugeridas"]["rosto"]
        ger_m.aplicar_traco_pincel("pele_rosto", rosto_box["centro_x"], rosto_box["centro_y"], "pincel_criacao", 24)
        ger_m.aplicar_traco_pincel("rosto", rosto_box["centro_x"], rosto_box["centro_y"], "pincel_criacao", 24)
        ger_m.aplicar_traco_pincel("tronco", 0.5, 0.5, "pincel_criacao", 36)
        ger_m.configurar_protecao_e_margens("braco_esquerdo", bloqueada=True, margem_px=2)
        ger_m.mascaras["braco_esquerdo"].centro_x = 0.08
        ger_m.mascaras["braco_esquerdo"].centro_y = 0.88
        ger_m.mascaras["braco_esquerdo"].raio_x = 0.06
        ger_m.mascaras["braco_esquerdo"].raio_y = 0.06

        arts = GerenciadorArticulacoes().exportar_para_motor()
        mascaras = ger_m.exportar_para_motor()

        res_12 = executar_acao(
            "processar_imagem_python",
            {
                "imagem_base64": data_url,
                "source_age": 35,
                "target_age": 12,
                "masks": mascaras,
                "joints": arts,
                "options": {
                    "intensidade_global": 1.0,
                    "interpolacao": "spline_scipy",
                    "postura": det.get("postura_sugerida", "frente"),
                    "detectar_mediapipe": True,
                },
            },
        )
        res_55 = executar_acao(
            "processar_imagem_python",
            {
                "imagem_base64": data_url,
                "source_age": 35,
                "target_age": 55,
                "masks": mascaras,
                "joints": arts,
                "options": {
                    "intensidade_global": 1.0,
                    "interpolacao": "bicubica",
                    "postura": det.get("postura_sugerida", "frente"),
                    "detectar_mediapipe": True,
                },
            },
        )

        self.assertTrue(res_12["sucesso"], msg=str(res_12.get("relatorio_erro")))
        self.assertTrue(res_55["sucesso"], msg=str(res_55.get("relatorio_erro")))
        self.assertTrue(res_12["dataUrl"].startswith("data:image/png;base64,"))
        self.assertNotEqual(res_12["dataUrl"], res_55["dataUrl"])

        rel12 = res_12["relatorio_tecnico"]
        rel55 = res_55["relatorio_tecnico"]
        self.assertEqual(rel12["direcao_etaria"], "rejuvenescimento")
        self.assertEqual(rel55["direcao_etaria"], "envelhecimento")
        self.assertTrue(rel12["mediapipe_resumo"]["detectado"])
        self.assertEqual(rel12["avaliacao_qualidade"]["pixels_bloqueados_alterados"], 0)
        self.assertEqual(rel55["avaliacao_qualidade"]["pixels_bloqueados_alterados"], 0)
        self.assertIsNotNone(rel12["avaliacao_qualidade"].get("ssim_estrutural"))
        for lib_key in ["pillow", "numpy", "opencv", "scipy", "skimage", "mediapipe"]:
            self.assertIn(lib_key, rel12["versoes_efetivas"])

    def test_25_identificacao_automatica_10_poses_e_enquadramentos(self) -> None:
        from PIL import Image, ImageDraw

        def caminho(nome: str) -> str:
            return os.path.join("src", "assets", "images", nome)

        # 1 & 2. De frente em pé, corpo inteiro visível + contorno, esqueleto e polilinhas faciais
        r_frente = detectar_anatomia_local(caminho("sample_frontal_person_1796297154176.jpg"), True)
        self.assertTrue(r_frente["detectado"])
        self.assertEqual(r_frente["postura_sugerida"], "frente")
        self.assertEqual(r_frente["enquadramento"], "corpo_inteiro")
        self.assertEqual(len(r_frente["articulacoes_sugeridas"]), 19)
        self.assertGreaterEqual(r_frente["face_landmarks_count"], 468)
        self.assertEqual(r_frente["maos_detectadas"], 2)
        self.assertGreaterEqual(len(r_frente["contorno_pessoa"]), 8)
        self.assertGreaterEqual(len(r_frente["esqueleto_conexoes"]), 15)
        self.assertIn("malha_polilinhas", r_frente["pontos_faciais"])

        # 3. Três quartos em pé
        r_34 = detectar_anatomia_local(caminho("sample_three_quarter_person_1796297154850.jpg"), True)
        self.assertTrue(r_34["detectado"])
        self.assertEqual(r_34["postura_sugerida"], "tres_quartos")
        self.assertEqual(r_34["enquadramento"], "corpo_inteiro")
        self.assertEqual(len(r_34["articulacoes_sugeridas"]), 19)

        # 4. De costas (sem rosto frontal -> regiões faciais marcadas como ausentes, não inventadas)
        r_costas = detectar_anatomia_local(caminho("pose_costas_referencia_1796307321641.jpg"), True)
        self.assertTrue(r_costas["detectado"])
        self.assertEqual(r_costas["postura_sugerida"], "costas")
        self.assertEqual(r_costas["enquadramento"], "corpo_inteiro")
        self.assertEqual(r_costas["face_landmarks_count"], 0)
        ausentes_costas = {r["id_regiao"] for r in r_costas["regioes_nao_identificadas"]}
        self.assertIn("rosto", ausentes_costas)
        self.assertIn("pele_rosto", ausentes_costas)

        # 5. De perfil
        r_perfil = detectar_anatomia_local(caminho("pose_perfil_referencia_1796307323142.jpg"), True)
        self.assertTrue(r_perfil["detectado"])
        self.assertEqual(r_perfil["postura_sugerida"], "perfil")
        self.assertGreaterEqual(r_perfil["face_landmarks_count"], 468)

        # 6. Sentada
        r_sentada = detectar_anatomia_local(caminho("pose_sentada_referencia_1796307322365.jpg"), True)
        self.assertTrue(r_sentada["detectado"])
        self.assertEqual(r_sentada["postura_sugerida"], "sentada")
        self.assertGreaterEqual(r_sentada["face_landmarks_count"], 468)
        self.assertEqual(r_sentada["maos_detectadas"], 2)

        # 7. Braços levantados
        r_bracos = detectar_anatomia_local(caminho("pose_bracos_levantados_1796307328210.jpg"), True)
        self.assertTrue(r_bracos["detectado"])
        self.assertEqual(r_bracos["postura_sugerida"], "bracos_levantados")
        self.assertEqual(len(r_bracos["articulacoes_sugeridas"]), 19)

        with Image.open(caminho("sample_frontal_person_1796297154176.jpg")) as im_base:
            rgb_base = im_base.convert("RGB")
            w, h = rgb_base.size

            # 8. Pessoa inclinada (rotação de 25 graus)
            inclinada = rgb_base.rotate(25, expand=False, fillcolor=(230, 230, 230))
            r_inc = detectar_anatomia_local(inclinada, True)
            self.assertTrue(r_inc["detectado"])
            self.assertTrue(any("inclinad" in obs.lower() for obs in r_inc["observacoes_postura"]))

            # 9. Enquadramento parcial (busto/cintura para cima — pernas/pés não inventados)
            recorte_busto = rgb_base.crop((0, 0, w, int(h * 0.48)))
            r_parcial = detectar_anatomia_local(recorte_busto, True)
            self.assertTrue(r_parcial["detectado"])
            self.assertEqual(r_parcial["enquadramento"], "enquadramento_parcial")
            j_ausentes_parcial = {a["id_ponto"] for a in r_parcial["articulacoes_nao_identificadas"]}
            r_ausentes_parcial = {r["id_regiao"] for r in r_parcial["regioes_nao_identificadas"]}
            self.assertIn("joelho_esquerdo", j_ausentes_parcial)
            self.assertIn("tornozelo_direito", j_ausentes_parcial)
            self.assertIn("perna_esquerda", r_ausentes_parcial)
            self.assertIn("pe_esquerdo", r_ausentes_parcial)

            # 10. Partes parcialmente ocultas (oclusão do braço/perna esquerda da pessoa)
            oculta = rgb_base.copy()
            ImageDraw.Draw(oculta).rectangle([int(w * 0.55), int(h * 0.25), w, int(h * 0.95)], fill=(0, 0, 0))
            r_oculta = detectar_anatomia_local(oculta, True)
            self.assertTrue(r_oculta["detectado"])
            j_ausentes_oculta = {a["id_ponto"] for a in r_oculta["articulacoes_nao_identificadas"]}
            r_ausentes_oculta = {r["id_regiao"] for r in r_oculta["regioes_nao_identificadas"]}
            self.assertTrue(
                "punho_esquerdo" in j_ausentes_oculta or "tornozelo_esquerdo" in j_ausentes_oculta,
                msg=f"Oclusão deveria sinalizar ausência: {j_ausentes_oculta}",
            )
            self.assertIn("perna_esquerda", r_ausentes_oculta)

    def test_26_guarda_seguranca_pontos_ausentes_e_costas(self) -> None:
        from PIL import Image

        # Em foto de costas, transformações faciais automáticas/não-manuais NÃO podem ser executadas
        with Image.open(os.path.join("src", "assets", "images", "pose_costas_referencia_1796307321641.jpg")) as im_costas:
            costas_small = im_costas.convert("RGB").resize((240, 320))

        ger_c = GerenciadorMascaras(240, 320)
        ger_c.aplicar_traco_pincel("tronco", 0.5, 0.42, "pincel_criacao", 28)
        ger_c.aplicar_traco_pincel("pele_rosto", 0.5, 0.16, "pincel_criacao", 16)
        ger_c.aplicar_traco_pincel("rosto", 0.5, 0.16, "pincel_criacao", 16)
        ger_c.configurar_protecao_e_margens("braco_direito", bloqueada=True, margem_px=2)
        ger_c.mascaras["braco_direito"].centro_x = 0.08
        ger_c.mascaras["braco_direito"].centro_y = 0.85
        ger_c.mascaras["braco_direito"].raio_x = 0.06
        ger_c.mascaras["braco_direito"].raio_y = 0.06

        mascaras_c = ger_c.exportar_para_motor()
        for m in mascaras_c:
            m["origem"] = "mediapipe_holistic"

        resp_c = generate_age_image(
            photo=costas_small,
            source_age=40,
            target_age=20,
            masks=mascaras_c,
            joints=GerenciadorArticulacoes().exportar_para_motor(),
            options={"intensidade_global": 1.0, "postura": "costas", "detectar_mediapipe": True},
        )
        self.assertTrue(resp_c["sucesso"], msg=str(resp_c.get("relatorio_erro")))
        rel_c = resp_c["relatorio_tecnico"]
        self.assertEqual(rel_c["mediapipe_resumo"]["postura_sugerida"], "costas")
        self.assertNotIn("rejuvenescimento_facial", rel_c["motores_executados"])
        self.assertIn("rosto", rel_c["mediapipe_resumo"]["regioes_ignoradas_por_ausencia"])
        self.assertIn("pele_rosto", rel_c["mediapipe_resumo"]["regioes_ignoradas_por_ausencia"])
        self.assertEqual(rel_c["avaliacao_qualidade"]["pixels_bloqueados_alterados"], 0)

    def test_27_identificacao_musculos_esquerdo_direito_e_subposturas(self) -> None:
        def caminho(nome: str) -> str:
            return os.path.join("src", "assets", "images", nome)

        # Vista frontal: músculos anteriores visíveis + bilaterais separados + posteriores não inventados
        r_f = detectar_anatomia_local(caminho("sample_frontal_person_1796297154176.jpg"), True)
        self.assertTrue(r_f["detectado"])
        for musc_ant in [
            "peitoral_externa",
            "abdominal_superior",
            "abdominal_inferior",
            "regiao_ombros",
            "regiao_biceps",
            "regiao_antebracos",
            "regiao_quadris",
            "coxas_anteriores",
            "coxas_laterais",
            "regiao_joelhos",
            "pernas_anteriores",
            "braco_esquerdo",
            "braco_direito",
            "coxa_esquerda",
            "coxa_direita",
            "perna_esquerda",
            "perna_direita",
        ]:
            self.assertIn(musc_ant, r_f["mascaras_sugeridas"], msg=f"Faltou região frontal: {musc_ant}")
        aus_f = {r["id_regiao"] for r in r_f["regioes_nao_identificadas"]}
        for musc_post in ["dorsal_superior", "lombar", "glutea_externa_esquerda", "glutea_externa_direita"]:
            self.assertIn(musc_post, aus_f)

        cam = r_f["camadas_resumo"]
        self.assertGreater(len(cam["camada_1_esqueleto_e_membros"]), 10)
        self.assertEqual(len(cam["camada_2_articulacoes"]), 19)
        self.assertGreater(len(cam["camada_3_regioes_musculares_e_corporais"]), 10)
        self.assertEqual(cam["camada_4_silhueta_corporal"], ["mascara_corporal"])
        self.assertIn("pose_landmark_full.tflite", r_f["modelos_utilizados"])
        self.assertIn("selfie_segmentation.tflite", r_f["modelos_utilizados"])

        # Vista posterior (costas): dorsais, lombar, glútea externa esquerda/direita e panturrilhas
        r_c = detectar_anatomia_local(caminho("pose_costas_referencia_1796307321641.jpg"), True)
        self.assertTrue(r_c["detectado"])
        for musc_c in [
            "dorsal_superior",
            "dorsal_inferior",
            "lombar",
            "glutea_externa_esquerda",
            "glutea_externa_direita",
            "regiao_panturrilhas",
            "coxas_posteriores",
            "pernas_posteriores",
        ]:
            self.assertIn(musc_c, r_c["mascaras_sugeridas"], msg=f"Faltou região posterior: {musc_c}")
        aus_c = {r["id_regiao"] for r in r_c["regioes_nao_identificadas"]}
        self.assertIn("peitoral_externa", aus_c)
        self.assertIn("coxas_anteriores", aus_c)

        # Vista de perfil: diferencia perfil esquerdo vs direito mantendo postura_sugerida == "perfil"
        r_p = detectar_anatomia_local(caminho("pose_perfil_referencia_1796307323142.jpg"), True)
        self.assertEqual(r_p["postura_sugerida"], "perfil")
        self.assertIn(r_p["subpostura_detalhada"], ("perfil_esquerdo", "perfil_direito"))

    def test_28_multi_pessoa_iluminacao_roupa_e_alimentacao_automatica_motor(self) -> None:
        from PIL import Image, ImageDraw, ImageEnhance

        p_frente = os.path.join("src", "assets", "images", "sample_frontal_person_1796297154176.jpg")
        p_34 = os.path.join("src", "assets", "images", "sample_three_quarter_person_1796297154850.jpg")

        with Image.open(p_frente) as im1, Image.open(p_34) as im2:
            rgb1 = im1.convert("RGB")
            rgb2 = im2.convert("RGB").resize(rgb1.size)

            # 1. Baixa iluminação (58% brilho)
            escura = ImageEnhance.Brightness(rgb1).enhance(0.58)
            r_esc = detectar_anatomia_local(escura, True)
            self.assertTrue(r_esc["detectado"])
            self.assertTrue(r_esc["pose_detectada"])

            # 2. Variação de vestimenta / casaco escuro no tronco mantendo membros e cabeça
            roupa = rgb1.copy()
            rw, rh = roupa.size
            ImageDraw.Draw(roupa).rectangle(
                [int(rw * 0.42), int(rh * 0.27), int(rw * 0.58), int(rh * 0.46)],
                fill=(18, 22, 30),
            )
            r_roupa = detectar_anatomia_local(roupa, True)
            self.assertTrue(r_roupa["detectado"])
            self.assertGreaterEqual(len(r_roupa["articulacoes_sugeridas"]), 15)

            # 3. Cena com múltiplas pessoas lado a lado
            h_m = 480
            w1 = int(rgb1.width * (h_m / rgb1.height))
            w2 = int(rgb2.width * (h_m / rgb2.height))
            m1 = rgb1.resize((w1, h_m))
            m2 = rgb2.resize((w2, h_m))
            cena_multi = Image.new("RGB", (w1 + w2, h_m), (235, 235, 235))
            cena_multi.paste(m1, (0, 0))
            cena_multi.paste(m2, (w1, 0))
            r_multi = detectar_anatomia_local(cena_multi, True)
            self.assertTrue(r_multi["detectado"])
            self.assertGreaterEqual(r_multi["pessoas_detectadas_count"], 2)
            self.assertGreaterEqual(len(r_multi["pessoas_identificadas"]), 2)

            # 4. Alimentação automática do motor com masks=[]/apenas bloqueio e joints=[]
            img_small = rgb1.resize((240, 320))
            mascara_bloqueada = {
                "id_regiao": "pe_direito",
                "camada": "esqueleto",
                "ativa": True,
                "bloqueada": True,
                "centro_x": 0.06,
                "centro_y": 0.94,
                "raio_x": 0.05,
                "raio_y": 0.05,
                "margem_px": 2,
                "tracos": [{"x": 0.06, "y": 0.94, "r": 12, "tipo": "adicionar"}],
            }
            resp = generate_age_image(
                photo=img_small,
                source_age=42,
                target_age=18,
                masks=[mascara_bloqueada],
                joints=[],
                options={"intensidade_global": 1.0, "detectar_mediapipe": True},
            )
            self.assertTrue(resp["sucesso"], msg=str(resp.get("relatorio_erro")))
            rel = resp["relatorio_tecnico"]
            self.assertTrue(rel["mediapipe_resumo"]["alimentacao_automatica_motor"])
            self.assertGreaterEqual(len(rel["mascaras_utilizadas"]), 10)
            self.assertGreaterEqual(len(rel["articulacoes_utilizadas"]), 10)
            self.assertGreaterEqual(len(rel["motores_executados"]), 3)
            self.assertEqual(rel["avaliacao_qualidade"]["pixels_bloqueados_alterados"], 0)
            self.assertIn("rejuvenescimento_facial", rel["motores_executados"])

        # Garante conformidade de docstrings em 11 pontos na Central de Personalização
        central = CentralPersonalizacao()
        for arq_doc in ["engine/vision_mediapipe.py", "engine/age_engine.py"]:
            insp = central.inspecionar_arquivo_detalhado(arq_doc)
            self.assertTrue(
                all(len(f.get("secoes_doc", {})) >= 11 for f in insp["funcoes_detalhadas"]),
                msg=f"Função sem 11 seções em {arq_doc}",
            )

    def test_29_catalogo_completo_central_personalizacao(self) -> None:
        from app.function_catalog import CATEGORIAS_ORDEM, CATALOGO_CURADO, CatalogoFuncionalCompleto

        catalogo = CatalogoFuncionalCompleto()
        res = catalogo.listar_catalogo_completo()
        self.assertEqual(len(res["categorias"]), len(CATEGORIAS_ORDEM))
        ids_cat = [c["id"] for c in res["categorias"]]
        self.assertEqual(ids_cat, [cid for cid, _, _ in CATEGORIAS_ORDEM])
        self.assertGreaterEqual(res["total_funcoes"], len(CATALOGO_CURADO))

        # Confirma que todas as funções curadas (A.1..K.14) estão presentes com caminho e arquivo verdadeiros
        por_id = {fn["id"]: fn for c in res["categorias"] for fn in c["funcoes"]}
        for item_curado in CATALOGO_CURADO:
            self.assertIn(item_curado["id"], por_id)
            fn = por_id[item_curado["id"]]
            self.assertTrue(fn["nome"])
            self.assertTrue(fn["finalidade"])
            if fn["implementada"]:
                self.assertTrue(fn["arquivo_nome"])
                self.assertTrue(os.path.isfile(fn["caminho_completo"]))

        # Verifica extração de código real para Python, trechos marcados, JSON e TypeScript/React
        for id_alvo in ["A.1", "B.2", "B.8", "C.1", "E.2", "E.3", "F.1", "H.1", "J.1", "K.1", "K.4", "K.12"]:
            det = catalogo.obter_detalhe_funcao(id_alvo)
            self.assertTrue(det["implementada"], msg=f"{id_alvo} deveria estar implementada")
            self.assertTrue(det["codigo_funcao"].strip(), msg=f"{id_alvo} sem codigo_funcao")
            self.assertTrue(det["codigo_arquivo_completo"].strip(), msg=f"{id_alvo} sem codigo_arquivo_completo")
            self.assertTrue(det["arquivo_nome"].endswith((".py", ".json", ".ts", ".tsx")))
            self.assertGreaterEqual(det["linha_fim"], det["linha_inicio"])

        # Verifica integração real com bridge_cli
        cli_cat = executar_acao("catalogo_funcional", {})
        self.assertEqual(cli_cat["total_funcoes"], res["total_funcoes"])
        cli_det = executar_acao("detalhe_funcao_catalogo", {"id": "A.1"})
        self.assertEqual(cli_det["id"], "A.1")
        self.assertIn("def generate_age_image", cli_det["codigo_funcao"])

    def test_30_edicao_substituicao_dependencia_e_reinicio(self) -> None:
        import json as _json
        import subprocess
        import sys
        from app.function_catalog import CatalogoFuncionalCompleto

        raiz_real = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as tmp_proj:
            for pasta in ("app", "engine", "models", "storage", "src"):
                shutil.copytree(
                    os.path.join(raiz_real, pasta),
                    os.path.join(tmp_proj, pasta),
                    ignore=shutil.ignore_patterns("__pycache__", "backups", "*.pyc"),
                )
            for raiz_arq in ("requirements.txt", "buildozer.spec", "server.ts"):
                orig_arq = os.path.join(raiz_real, raiz_arq)
                if os.path.isfile(orig_arq):
                    shutil.copy2(orig_arq, os.path.join(tmp_proj, raiz_arq))

            os.makedirs(os.path.join(tmp_proj, "storage", "backups"), exist_ok=True)
            cat_tmp = CatalogoFuncionalCompleto(tmp_proj)
            listagem = cat_tmp.listar_catalogo_completo()
            item_clamp = next(
                fn
                for c in listagem["categorias"]
                for fn in c["funcoes"]
                if fn.get("caminho_relativo") == "engine/segmentation.py" and fn.get("simbolo_real") == "clamp_valor"
            )

            # 1. Rejeita código vazio e erro sintático sem tocar no arquivo original
            resp_vazio = cat_tmp.salvar_codigo_funcao(item_clamp["id"], "   ", modo="funcao")
            self.assertFalse(resp_vazio["salvo"])
            resp_erro = cat_tmp.salvar_codigo_funcao(item_clamp["id"], "def clamp_valor(:", modo="funcao")
            self.assertFalse(resp_erro["salvo"])
            self.assertIn("sintaxe", resp_erro["erro"].lower())

            # 2. Substitui função real por nova implementação com marca verificável e reinicia
            novo_codigo = (
                "def clamp_valor(valor: float, minimo: float, maximo: float) -> float:\n"
                '    """Versão personalizada de teste na Central."""\n'
                "    ajustado = max(minimo, min(maximo, float(valor)))\n"
                "    return round(ajustado, 4)\n"
            )
            resp_ok = cat_tmp.salvar_codigo_funcao(item_clamp["id"], novo_codigo, modo="funcao")
            self.assertTrue(resp_ok["salvo"], msg=str(resp_ok))
            self.assertTrue(resp_ok["aguardando_reinicializacao"])
            self.assertTrue(resp_ok["executavel_no_ambiente"])

            # Verifica detecção honesta de dependência ausente
            codigo_dep_ausente = (
                "def clamp_valor(valor: float, minimo: float, maximo: float) -> float:\n"
                "    import biblioteca_inexistente_studio_cpu\n"
                "    return max(minimo, min(maximo, float(valor)))\n"
            )
            resp_dep = cat_tmp.salvar_codigo_funcao(item_clamp["id"], codigo_dep_ausente, modo="funcao")
            self.assertTrue(resp_dep["salvo"])
            self.assertFalse(resp_dep["executavel_no_ambiente"])
            self.assertIn("biblioteca_inexistente_studio_cpu", resp_dep["dependencias_ausentes"])

            # Restaura versão executável personalizada e aciona reiniciar_e_confirmar_aplicativo
            resp_ok2 = cat_tmp.salvar_codigo_funcao(item_clamp["id"], novo_codigo, modo="funcao")
            self.assertTrue(resp_ok2["salvo"])
            status_reinicio = cat_tmp.reiniciar_e_confirmar_aplicativo()
            self.assertTrue(status_reinicio["sucesso"], msg=str(status_reinicio))
            self.assertFalse(cat_tmp._ler_manifesto()["aguardando_reinicializacao"])

            # Confirma em processo isolado no tmp_proj que a nova versão foi carregada e executa
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import json; from engine.segmentation import clamp_valor; print(json.dumps({'val': clamp_valor(0.123456, 0.0, 1.0)}))",
                ],
                cwd=tmp_proj,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(_json.loads(proc.stdout.strip())["val"], 0.1235)

    def test_31_otimizacao_cpu_perfis_blocos_threads_e_memoria(self) -> None:
        from app.function_catalog import CatalogoFuncionalCompleto
        from engine.age_model import (
            PERFIS_CPU_ANDROID,
            configurar_threads_cpu_android,
            liberar_buffers_cpu,
            obter_perfil_cpu_android,
            redimensionar_trabalho_adaptativo,
        )

        # 1. Valida resolução dos 3 perfis oficiais + threads + liberação de buffers
        for pid in ("rapido_cpu", "equilibrado_cpu", "alta_fidelidade_cpu"):
            self.assertIn(pid, PERFIS_CPU_ANDROID)
            p = obter_perfil_cpu_android(pid)
            self.assertEqual(p["id"], pid)
            thr = configurar_threads_cpu_android(p["num_threads_cpu"])
            self.assertGreaterEqual(thr["threads_configuradas"], 1)
            self.assertLessEqual(thr["threads_configuradas"], 8)
        lib = liberar_buffers_cpu(True)
        self.assertTrue(lib["executado"])

        # 2. Valida redimensionamento adaptativo proporcional (800x600 -> 720x540)
        grade_800 = [[(180, 140, 120) for _ in range(800)] for _ in range(600)]
        img_redim, w_t, h_t, w_o, h_o, esc, foi_redim = redimensionar_trabalho_adaptativo(grade_800, 720)
        self.assertTrue(foi_redim)
        self.assertEqual((w_o, h_o), (800, 600))
        self.assertEqual((w_t, h_t), (720, 540))
        self.assertAlmostEqual(esc, 0.9, places=3)
        self.assertEqual(len(img_redim), 540)
        self.assertEqual(len(img_redim[0]), 720)
        del grade_800, img_redim

        # 3. Executa generate_age_image com grade 160x120 e teto max_lado_trabalho_px=128 + blocos de 64px
        w, h = 160, 120
        grade_160 = [[(205, 155, 130) for _ in range(w)] for _ in range(h)]
        for x in range(50, 110):
            grade_160[35][x] = (140, 102, 85)

        ger_m = GerenciadorMascaras(w, h)
        ger_m.aplicar_traco_pincel("pele_rosto", 0.5, 0.35, "pincel_criacao", 18)
        ger_m.aplicar_traco_pincel("tronco", 0.5, 0.65, "pincel_criacao", 22)
        ger_m.configurar_protecao_e_margens("braco_esquerdo", bloqueada=True, margem_px=2)
        ger_m.mascaras["braco_esquerdo"].centro_x = 0.08
        ger_m.mascaras["braco_esquerdo"].centro_y = 0.90
        ger_m.mascaras["braco_esquerdo"].raio_x = 0.08
        ger_m.mascaras["braco_esquerdo"].raio_y = 0.08

        arts = GerenciadorArticulacoes()
        resp = generate_age_image(
            photo=grade_160,
            source_age=46,
            target_age=18,
            masks=ger_m.exportar_para_motor(),
            joints=arts.exportar_para_motor(),
            options={
                "intensidade_global": 1.0,
                "postura": "frente",
                "perfil_cpu": "rapido_cpu",
                "max_lado_trabalho_px": 128,
                "tamanho_bloco_px": 64,
                "num_threads_cpu": 2,
                "liberar_buffers_intermediarios": True,
            },
        )
        self.assertTrue(resp["sucesso"], msg=str(resp.get("relatorio_erro")))
        rel = resp["relatorio_tecnico"]
        self.assertEqual(rel["resolucao_original"], [160, 120])
        self.assertEqual(rel["resolucao_final"], [128, 96])
        self.assertEqual(rel["perfil_cpu_aplicado"]["id"], "rapido_cpu")
        self.assertTrue(rel["otimizacao_cpu"]["foi_redimensionada_trabalho"])
        self.assertGreaterEqual(rel["otimizacao_cpu"]["blocos_processados"], 2)
        self.assertGreater(rel["pico_memoria_kb"], 0.0)
        self.assertGreater(rel["tempo_processamento_ms"], 0.0)
        self.assertEqual(rel["avaliacao_qualidade"]["pixels_bloqueados_alterados"], 0)
        texto_rel = formatar_relatorio_tecnico_texto(rel)
        self.assertIn("Otimização CPU Android:", texto_rel)

        # 4. Persiste perfil CPU no GerenciadorMotores (mantendo 7 motores) e roda benchmark real tracemalloc
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "storage"), exist_ok=True)
            mgr = GerenciadorMotores(tmp)
            cfg_ini = mgr.carregar_config()
            self.assertEqual(len(cfg_ini["motores"]), 7)
            salvo = mgr.salvar_perfil_cpu("rapido_cpu", max_lado_trabalho_px=720, tamanho_bloco_px=128, num_threads_cpu=2)
            self.assertEqual(salvo["id"], "rapido_cpu")
            self.assertEqual(mgr.carregar_config()["perfil_cpu_android"]["id"], "rapido_cpu")
            self.assertEqual(len(mgr.carregar_config()["motores"]), 7)

            bench = mgr.testar_otimizacao_cpu()
            self.assertTrue(bench["aprovado"], msg=str(bench))
            self.assertEqual(len(bench["resultados_perfis"]), 3)
            for item_b in bench["resultados_perfis"]:
                self.assertTrue(item_b["aprovado"])
                self.assertGreater(item_b["tempo_ms"], 0.0)
                self.assertGreater(item_b["pico_memoria_kb"], 0.0)
                self.assertTrue(item_b["area_bloqueada_inalterada"])

        # 5. Valida presença das novas funções da Etapa 1 no Catálogo da Central de Personalização
        cat = CatalogoFuncionalCompleto()
        res_cat = cat.listar_catalogo_completo()
        ids_cat = {fn["id"] for c in res_cat["categorias"] for fn in c["funcoes"]}
        for esperado in ("A.13", "G.16", "G.17", "I.14", "I.15", "I.16", "I.17"):
            self.assertIn(esperado, ids_cat)

    def test_32_transformacao_facial_478_marcos_idw_3_escalas_bidirecional(self) -> None:
        from app.function_catalog import CatalogoFuncionalCompleto
        from engine.facial_rejuvenation import (
            aplicar_deformacao_facial_por_marcos,
            calcular_decomposicao_fotometrica_3_escalas,
            executar_rejuvenescimento_facial,
        )
        from engine.segmentation import segmentar_subregioes_faciais
        from engine.vision_mediapipe import extrair_ancoras_478_norm
        from models.age_profiles_generator import calcular_perfil_padrao_idade

        # 1. Valida extração de âncoras normalizadas a partir de malha completa de 478 marcos
        lms_478 = [(0.50, 0.42) for _ in range(478)]
        def _set_pts(idxs: list[int], pt: tuple[float, float]) -> None:
            for idx in idxs:
                lms_478[idx] = pt

        _set_pts([10, 151, 108, 337], (0.50, 0.22))
        _set_pts([103, 67, 105], (0.41, 0.24))
        _set_pts([332, 297, 334], (0.59, 0.24))
        _set_pts([9, 8, 107, 336], (0.50, 0.29))
        _set_pts([33, 133, 159, 145, 468], (0.39, 0.34))
        _set_pts([362, 263, 386, 374, 473], (0.61, 0.34))
        _set_pts([119, 118, 101, 229], (0.39, 0.38))
        _set_pts([348, 347, 330, 449], (0.61, 0.38))
        _set_pts([226, 124, 156], (0.33, 0.35))
        _set_pts([446, 353, 383], (0.67, 0.35))
        _set_pts([168, 6, 197, 195], (0.50, 0.36))
        _set_pts([1, 4, 5], (0.50, 0.43))
        _set_pts([116, 123, 50, 187], (0.36, 0.44))
        _set_pts([345, 352, 280, 411], (0.64, 0.44))
        _set_pts([98, 203], (0.44, 0.44))
        _set_pts([206, 216], (0.41, 0.49))
        _set_pts([212, 57, 61], (0.41, 0.54))
        _set_pts([327, 423], (0.56, 0.44))
        _set_pts([426, 436], (0.59, 0.49))
        _set_pts([432, 287, 291], (0.59, 0.54))
        _set_pts([13, 14, 0, 17], (0.50, 0.54))
        _set_pts([172, 136, 150, 58], (0.36, 0.60))
        _set_pts([397, 365, 379, 288], (0.64, 0.60))
        _set_pts([152, 148, 377], (0.50, 0.68))

        anc_478 = extrair_ancoras_478_norm(lms_478)
        self.assertTrue(anc_478["tem_iris_478"])
        self.assertEqual(anc_478["total_marcos_utilizados"], 478)
        self.assertIn("olho_direito", anc_478["ancoras_fixas_identidade"])
        self.assertIn("mandibula_esquerda", anc_478["ancoras_zonas_faciais"])
        self.assertEqual(len(anc_478["segmentos_nasolabiais"]["direito"]), 3)

        # 2. Monta grade sintética 64x64 com testa, sulcos nasolabiais, olhos (núcleo protegido) e bloqueio
        w, h = 64, 64
        grade = [
            [
                [
                    210.0 + (3.0 if (x + y) % 2 == 0 else -3.0),
                    160.0 + (2.0 if (x + y) % 2 == 0 else -2.0),
                    132.0 + (2.0 if (x + y) % 2 == 0 else -2.0),
                ]
                for x in range(w)
            ]
            for y in range(h)
        ]
        # Vinco horizontal real na testa (y=15) e sulco nasolabial esquerdo/direito
        for x in range(22, 42):
            grade[15][x] = [148.0, 112.0, 92.0]
        for k in range(7):
            grade[28 + k][26 - (k // 2)] = [142.0, 108.0, 88.0]
            grade[28 + k][38 + (k // 2)] = [142.0, 108.0, 88.0]
        # Núcleos dos olhos (identidade fixa)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                grade[22 + dy][25 + dx] = [45.0, 35.0, 30.0]
                grade[22 + dy][39 + dx] = [45.0, 35.0, 30.0]
        # Borda inferior mandíbula -> pescoço/fundo
        for y in range(44, h):
            for x in range(w):
                grade[y][x] = [182.0, 138.0, 116.0] if y < 52 else [92.0, 82.0, 76.0]

        mapa_prot = [[1.0 if (y < 7 and x < 7) else 0.0 for x in range(w)] for y in range(h)]
        mascaras_faciais = [
            {
                "id_regiao": "pele_rosto",
                "camada": "facial",
                "grupo_parametro": "rosto",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.50,
                "centro_y": 0.42,
                "raio_x": 0.28,
                "raio_y": 0.30,
                "margem_px": 3,
            },
            {
                "id_regiao": "pescoco",
                "camada": "esqueleto",
                "grupo_parametro": "pescoco",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.50,
                "centro_y": 0.76,
                "raio_x": 0.16,
                "raio_y": 0.12,
                "margem_px": 2,
            },
            {
                "id_regiao": "braco_direito",
                "camada": "esqueleto",
                "grupo_parametro": "bracos",
                "ativa": True,
                "bloqueada": True,
                "centro_x": 0.05,
                "centro_y": 0.05,
                "raio_x": 0.08,
                "raio_y": 0.08,
                "margem_px": 2,
            },
        ]
        pontos_mp_mock = {
            "face_landmarks_count": 478,
            "pontos_faciais": {"ancoras_faciais_norm": anc_478},
            "mascaras_sugeridas": {},
        }

        seg = segmentar_subregioes_faciais(
            mascaras_faciais, [], w, h, retornar_numpy=False, pontos_mediapipe=pontos_mp_mock
        )
        self.assertTrue(seg["tem_regiao_facial"])
        self.assertEqual(seg["fonte_ancoras"], "mediapipe_478")
        for zona_k in ("testa", "periorbital", "bochechas", "nasolabial", "mandibula_queixo", "pescoco"):
            self.assertIn(zona_k, seg["zonas_mapas"])

        decomp = calcular_decomposicao_fotometrica_3_escalas(grade, w, h)
        self.assertEqual(len(decomp["raios"]), 3)
        self.assertLess(decomp["raios"][0], decomp["raios"][1])
        self.assertLess(decomp["raios"][1], decomp["raios"][2])

        # 3. Rejuvenescimento 46 -> 18: atenua sulcos, preserva núcleo ocular e deforma contorno via IDW
        p18 = calcular_perfil_padrao_idade(18)["motores"]["rejuvenescimento_facial"]
        p18["direcao_etaria"] = "rejuvenescimento"
        res_juv = executar_rejuvenescimento_facial(grade, w, h, seg, mapa_prot, p18, 1.0)
        self.assertTrue(res_juv["executado"])
        self.assertEqual(res_juv["fonte_ancoras"], "mediapipe_478")
        self.assertGreater(res_juv["pixels_deformados"], 0)
        self.assertEqual(res_juv["grade_saida"][2][2], grade[2][2])  # Bloqueio intacto
        self.assertGreater(res_juv["grade_saida"][15][32][0], grade[15][32][0])  # Vinco testa atenuado
        self.assertEqual(res_juv["grade_saida"][22][25], grade[22][25])  # Núcleo do olho direito intacto

        # Deformação IDW isolada preserva olhos e área bloqueada
        res_idw = aplicar_deformacao_facial_por_marcos(grade, w, h, seg, mapa_prot, p18, 1.0)
        self.assertTrue(res_idw["executado"])
        self.assertEqual(res_idw["grade_saida"][2][2], grade[2][2])
        self.assertEqual(res_idw["grade_saida"][22][25], grade[22][25])

        # 4. Envelhecimento 40 -> 60: aprofunda vincos sem violar olho nem bloqueio
        p60 = calcular_perfil_padrao_idade(60)["motores"]["rejuvenescimento_facial"]
        p60["direcao_etaria"] = "envelhecimento"
        res_env = executar_rejuvenescimento_facial(grade, w, h, seg, mapa_prot, p60, 1.0)
        self.assertTrue(res_env["executado"])
        self.assertEqual(res_env["grade_saida"][2][2], grade[2][2])
        self.assertLess(res_env["grade_saida"][15][32][0], grade[15][32][0])  # Vinco aprofundado
        self.assertLess(res_env["grade_saida"][31][25][0], grade[31][25][0])  # Sulco nasolabial aprofundado

        # 5. Pipeline completo generate_age_image nas 4 transições principais (46->18, 30->20, 20->40, 40->60)
        ger_m = GerenciadorMascaras(w, h)
        ger_m.aplicar_traco_pincel("pele_rosto", 0.50, 0.42, "pincel_criacao", 16)
        ger_m.aplicar_traco_pincel("pescoco", 0.50, 0.76, "pincel_criacao", 8)
        ger_m.configurar_protecao_e_margens("braco_direito", bloqueada=True, margem_px=2)
        ger_m.mascaras["braco_direito"].centro_x = 0.05
        ger_m.mascaras["braco_direito"].centro_y = 0.05
        ger_m.mascaras["braco_direito"].raio_x = 0.07
        ger_m.mascaras["braco_direito"].raio_y = 0.07
        arts = GerenciadorArticulacoes().exportar_para_motor()

        for orig_age, dest_age, dir_esp in [
            (46, 18, "rejuvenescimento"),
            (30, 20, "rejuvenescimento"),
            (20, 40, "envelhecimento"),
            (40, 60, "envelhecimento"),
        ]:
            resp = generate_age_image(
                photo=grade,
                source_age=orig_age,
                target_age=dest_age,
                masks=ger_m.exportar_para_motor(),
                joints=arts,
                options={"intensidade_global": 1.0, "postura": "frente"},
            )
            self.assertTrue(resp["sucesso"], msg=f"Erro {orig_age}->{dest_age}: {resp.get('relatorio_erro')}")
            rel = resp["relatorio_tecnico"]
            self.assertEqual(rel["direcao_etaria"], dir_esp)
            self.assertEqual(rel["avaliacao_qualidade"]["pixels_bloqueados_alterados"], 0)
            fac_res = rel.get("transformacao_facial_resumo") or {}
            self.assertTrue(fac_res.get("executado"))
            self.assertIn("nasolabial", fac_res.get("zonas_processadas", []))
            self.assertIn("Transformação facial (Etapa 2):", formatar_relatorio_tecnico_texto(rel))

        # 6. Catálogo da Central de Personalização contém todas as novas funções da Etapa 2
        cat = CatalogoFuncionalCompleto()
        ids_cat = {fn["id"] for c in cat.listar_catalogo_completo()["categorias"] for fn in c["funcoes"]}
        for esperado in ("B.21", "C.26", "F.14", "F.15"):
            self.assertIn(esperado, ids_cat)

    def test_33_deformacao_corporal_articulada_ossos_e_protecao_fundo_roupas(self) -> None:
        from app.function_catalog import CatalogoFuncionalCompleto
        from engine.body_proportions import (
            MAPA_OSSOS_CORPORAIS_OFICIAIS,
            construir_mapa_isolamento_fundo_corporal,
            executar_motor_proporcoes_corporais,
            extrair_segmentos_osseos_corporais,
        )
        from models.age_profiles_generator import calcular_perfil_padrao_idade

        w, h = 64, 64
        # 1. Braço levantado em diagonal (-45 graus: ombro (0.35, 0.65) -> cotovelo (0.65, 0.35))
        articulacoes_diag = [
            {"id_ponto": "ombro_direito", "x": 0.35, "y": 0.65, "regiao_associada": "ombro_direito", "excluido": False},
            {"id_ponto": "cotovelo_direito", "x": 0.65, "y": 0.35, "regiao_associada": "cotovelo_direito", "excluido": False},
            {"id_ponto": "centro_torax", "x": 0.50, "y": 0.45, "regiao_associada": "tronco", "excluido": False},
            {"id_ponto": "pelve", "x": 0.50, "y": 0.68, "regiao_associada": "pelve", "excluido": False},
        ]
        mascaras_diag = [
            {
                "id_regiao": "braco_direito",
                "camada": "esqueleto",
                "grupo_parametro": "bracos",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.50,
                "centro_y": 0.50,
                "raio_x": 0.16,
                "raio_y": 0.24,
                "margem_px": 4,
                "limite_deformacao": 0.28,
                "intensidade": 1.0,
            }
        ]

        info_ossos = extrair_segmentos_osseos_corporais(articulacoes_diag, mascaras_diag, w, h)
        self.assertEqual(info_ossos["fonte_esqueleto"], "articulacoes_reais")
        self.assertGreaterEqual(info_ossos["total_ossos_reais"], 1)
        seg_braco = info_ossos["segmentos_por_regiao"]["braco_direito"]
        self.assertTrue(seg_braco["tem_osso_real"])
        self.assertAlmostEqual(seg_braco["ux"] * seg_braco["vx"] + seg_braco["uy"] * seg_braco["vy"], 0.0, places=5)
        self.assertAlmostEqual(seg_braco["angulo_graus"], -45.0, places=1)
        self.assertEqual(seg_braco["junta_a"], "ombro_direito")
        self.assertEqual(seg_braco["junta_b"], "cotovelo_direito")

        # 2. Grade 64x64: fundo azul escuro (28, 36, 72) + braço diagonal em tom de pele + borda de camisa
        grade = [[[28.0, 36.0, 72.0] for _ in range(w)] for _ in range(h)]
        for y in range(h):
            for x in range(w):
                # Faixa diagonal ao redor de x + y == 64 (braço inclinado a -45°)
                dist_diag = abs((x + y) - 64) / 1.4142
                if 16 <= x <= 48 and 16 <= y <= 48 and dist_diag <= 7.0:
                    tom = 212.0 - dist_diag * 5.0
                    grade[y][x] = [tom, 162.0 - dist_diag * 3.0, 134.0 - dist_diag * 2.0]
        # Bloqueio no canto superior esquerdo
        mapa_prot = [[1.0 if (y < 6 and x < 6) else 0.0 for x in range(w)] for y in range(h)]
        contorno_diag = [[0.25, 0.72], [0.68, 0.25], [0.76, 0.34], [0.34, 0.78]]

        iso_res = construir_mapa_isolamento_fundo_corporal(
            grade,
            w,
            h,
            mascaras_diag,
            pontos_mediapipe={"contorno_pessoa": contorno_diag},
            peso_protecao_fundo=0.90,
            peso_protecao_roupas=0.35,
            retornar_numpy=False,
        )
        self.assertTrue(iso_res["protecao_fundo_ativa"])
        self.assertTrue(iso_res["usou_contorno_pessoa"])
        self.assertGreater(iso_res["pixels_fundo_protegidos"], 0)
        mapa_iso = iso_res["mapa_isolamento"]
        self.assertGreater(mapa_iso[32][32], mapa_iso[6][6])

        # 3. Deformação corporal articulada no braço levantado (postura='bracos_levantados')
        perfil_18 = calcular_perfil_padrao_idade(18)
        res_prop = executar_motor_proporcoes_corporais(
            grade=grade,
            largura=w,
            altura=h,
            mascaras=mascaras_diag,
            articulacoes=articulacoes_diag,
            parametros_idade=perfil_18,
            mapa_protecao=mapa_prot,
            params_proporcoes={
                "ajuste_tronco": 1.0,
                "ajuste_ombros": 1.0,
                "ajuste_membros": 1.14,
                "ajuste_quadris": 1.0,
                "proteger_fundo": 0.90,
                "proteger_roupas": 0.35,
                "preservacao_continuidade_juntas": 0.80,
            },
            intensidade_global=1.0,
            postura="bracos_levantados",
            pontos_mediapipe={"contorno_pessoa": contorno_diag},
        )
        self.assertTrue(res_prop["executado"])
        self.assertTrue(res_prop["protecao_fundo_ativa"])
        self.assertGreaterEqual(len(res_prop["ossos_utilizados"]), 1)
        self.assertEqual(res_prop["grade_saida"][2][2], grade[2][2])  # Bloqueio intacto
        self.assertEqual(res_prop["grade_saida"][58][58], grade[58][58])  # Fundo distante intacto

        # 4. Pipeline completo com múltiplas regiões conectadas (tronco -> coxa -> joelho -> perna)
        grade_corpo = [[[30.0, 42.0, 78.0] for _ in range(w)] for _ in range(h)]
        for y in range(18, 60):
            for x in range(22, 42):
                grade_corpo[y][x] = [198.0 + ((x + y) % 5), 152.0, 126.0]

        ger_m = GerenciadorMascaras(w, h)
        for reg_c, cy_c, r_pincel in [
            ("tronco", 0.44, 14),
            ("coxa_esquerda", 0.64, 11),
            ("joelho_esquerdo", 0.75, 9),
            ("perna_esquerda", 0.86, 10),
        ]:
            ger_m.aplicar_traco_pincel(reg_c, 0.52, cy_c, "pincel_criacao", r_pincel)
        ger_m.configurar_protecao_e_margens("rosto", bloqueada=True, margem_px=2)
        ger_m.mascaras["rosto"].centro_x = 0.06
        ger_m.mascaras["rosto"].centro_y = 0.06
        ger_m.mascaras["rosto"].raio_x = 0.07
        ger_m.mascaras["rosto"].raio_y = 0.07

        arts = GerenciadorArticulacoes().exportar_para_motor()
        for orig_age, dest_age in [(46, 18), (30, 20), (20, 40), (40, 60)]:
            resp = generate_age_image(
                photo=grade_corpo,
                source_age=orig_age,
                target_age=dest_age,
                masks=ger_m.exportar_para_motor(),
                joints=arts,
                options={"intensidade_global": 1.0, "postura": "frente"},
            )
            self.assertTrue(resp["sucesso"], msg=f"Erro {orig_age}->{dest_age}: {resp.get('relatorio_erro')}")
            rel = resp["relatorio_tecnico"]
            self.assertEqual(rel["avaliacao_qualidade"]["pixels_bloqueados_alterados"], 0)
            corp_res = rel.get("transformacao_corporal_resumo") or {}
            self.assertEqual(corp_res.get("fonte_esqueleto"), "articulacoes_reais")
            self.assertGreaterEqual(corp_res.get("total_ossos_reais", 0), 3)
            self.assertTrue(corp_res.get("protecao_fundo_ativa"))
            self.assertIn("Transformação corporal articulada (Etapa 3):", formatar_relatorio_tecnico_texto(rel))

        # 5. Catálogo da Central de Personalização registra todos os novos símbolos da Etapa 3
        self.assertGreaterEqual(len(MAPA_OSSOS_CORPORAIS_OFICIAIS), 45)
        cat = CatalogoFuncionalCompleto()
        ids_cat = {fn["id"] for c in cat.listar_catalogo_completo()["categorias"] for fn in c["funcoes"]}
        for esperado in ("A.14", "A.15", "D.18"):
            self.assertIn(esperado, ids_cat)
            det = cat.obter_detalhe_funcao(esperado)
            self.assertTrue(det["implementada"])
            self.assertTrue(det["codigo_funcao"].strip())

    def test_34_etapa4_pele_multiescala_cabelo_tensor_detalhes_e_ia_local(self) -> None:
        from engine.detail_reconstruction import (
            aplicar_realce_multiescala_conservador,
            executar_reconstrucao_detalhes,
        )
        from engine.hair_engine import (
            calcular_orientacao_fios_tensor,
            executar_motor_cabelo,
            realcar_fios_direcional,
        )
        from engine.local_ai_bridge import (
            MODELOS_IA_LOCAL_AVALIADOS,
            executar_restauracao_onnx_por_blocos,
            executar_segmentacao_multiclasse_tflite,
            inspecionar_capacidade_ia_local,
        )
        from engine.skin_reconstruction import (
            equalizar_macro_iluminacao_rosto_corpo,
            executar_reconstrucao_pele,
        )

        w, h = 40, 40
        # 1. Pele multiescala: rosto (metade superior) mais claro que corpo (metade inferior), com micro-poros e bloqueio
        grade_pele = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]
        mapa_atuacao = [[0.0 for _ in range(w)] for _ in range(h)]
        mapa_facial = [[0.0 for _ in range(w)] for _ in range(h)]
        mapa_prot = [[1.0 if (y < 4 and x < 4) else 0.0 for x in range(w)] for y in range(h)]

        for y in range(h):
            for x in range(w):
                poro = 4.0 if ((x + y) % 2 == 0) else -4.0
                if y < 20:
                    grade_pele[y][x] = [212.0 + poro, 168.0 + poro * 0.8, 138.0 + poro * 0.6]
                    if 4 <= y <= 18 and 8 <= x <= 32:
                        mapa_atuacao[y][x] = 1.0
                        mapa_facial[y][x] = 1.0
                else:
                    grade_pele[y][x] = [174.0 + poro, 130.0 + poro * 0.8, 102.0 + poro * 0.6]
                    if 22 <= y <= 35 and 8 <= x <= 32:
                        mapa_atuacao[y][x] = 1.0

        grade_macro = [[[c for c in px] for px in row] for row in grade_pele]
        res_macro = equalizar_macro_iluminacao_rosto_corpo(
            grade=grade_macro,
            largura=w,
            altura=h,
            mapa_atuacao=mapa_atuacao,
            mapa_protecao=mapa_prot,
            forca_harmonizacao=0.65,
            mapa_facial=mapa_facial,
        )
        self.assertGreater(res_macro["pixels_harmonizados"], 0)
        self.assertTrue(res_macro["poros_preservados"])
        self.assertEqual(grade_macro[1][1], grade_pele[1][1])  # Bloqueio 100% intacto

        # Delta macro rosto<->corpo deve diminuir enquanto micro-variação de poros permanece positiva
        rosto_orig = sum(grade_pele[y][x][0] for y in range(8, 15) for x in range(12, 28)) / (7 * 16)
        corpo_orig = sum(grade_pele[y][x][0] for y in range(25, 32) for x in range(12, 28)) / (7 * 16)
        rosto_out = sum(grade_macro[y][x][0] for y in range(8, 15) for x in range(12, 28)) / (7 * 16)
        corpo_out = sum(grade_macro[y][x][0] for y in range(25, 32) for x in range(12, 28)) / (7 * 16)
        self.assertLess(abs(rosto_out - corpo_out), abs(rosto_orig - corpo_orig))

        res_pele = executar_reconstrucao_pele(
            grade=grade_pele,
            largura=w,
            altura=h,
            mapa_mascaras_pele=mapa_atuacao,
            mapa_protecao=mapa_prot,
            params_pele={"uniformizacao_tom": 0.55, "suavizacao_bilateral": 0.4, "preservacao_textura": 0.85, "harmonizacao_macro_tom": 0.5},
            intensidade_global=1.0,
            mapa_facial=mapa_facial,
        )
        self.assertTrue(res_pele["executado"])
        self.assertTrue(res_pele["poros_preservados"])
        self.assertGreater(res_pele["harmonizacao_macro_px"], 0)
        self.assertEqual(res_pele["grade_saida"][1][1], grade_pele[1][1])

        # 2. Cabelo direcional via tensor de estrutura + proteção especular + bidirecionalidade
        grade_cab = [[[62.0, 44.0, 32.0] for _ in range(w)] for _ in range(h)]
        seg_cab = [[0.0 for _ in range(w)] for _ in range(h)]
        mapa_brilho = [[0.0 for _ in range(w)] for _ in range(h)]
        for y in range(h):
            for x in range(w):
                if 6 <= y <= 34 and 6 <= x <= 34:
                    seg_cab[y][x] = 1.0
                    if (x - y) % 4 == 0:
                        grade_cab[y][x] = [145.0, 128.0, 112.0]  # Fios inclinados a 45° / grisalhos claros
        # Reflexo especular intenso no centro e pixel bloqueado em (1, 1)
        grade_cab[20][20] = [248.0, 246.0, 244.0]
        mapa_brilho[20][20] = 1.0
        grade_cab[1][1] = [90.0, 60.0, 40.0]

        seg_cab_dict = {
            "tem_cabelo": True,
            "mapa_cabelo": seg_cab,
            "mapa_brilho_especular": mapa_brilho,
            "mapa_energia_fios": [[1.0 for _ in range(w)] for _ in range(h)],
        }
        tensor_res = calcular_orientacao_fios_tensor(grade_cab, w, h, segmentacao_cabelo=seg_cab_dict)
        self.assertGreater(tensor_res["coerencia_media"], 0.1)
        self.assertIn("angulo_dominante_graus", tensor_res)

        dir_grade = realcar_fios_direcional(
            grade=[[[c for c in px] for px in row] for row in grade_cab],
            largura=w,
            altura=h,
            mapa_cabelo=seg_cab,
            mapa_brilho=mapa_brilho,
            mapa_protecao=mapa_prot,
            tensor_fios=tensor_res,
            definicao_fios=0.65,
            correcao_contorno=0.35,
        )
        self.assertEqual(dir_grade[1][1], grade_cab[1][1])

        cab_juv = executar_motor_cabelo(
            grade=grade_cab,
            largura=w,
            altura=h,
            segmentacao_cabelo=seg_cab_dict,
            mapa_protecao=mapa_prot,
            params_cabelo={"direcao_etaria": "rejuvenescimento", "intensidade_cor": 0.4, "reducao_fios_brancos": 0.75, "definicao_fios": 0.55},
        )
        self.assertTrue(cab_juv["executado"])
        self.assertGreater(cab_juv["coerencia_direcional_media"], 0.1)
        self.assertGreaterEqual(cab_juv["grade_saida"][20][20][0], 215.0)  # Brilho especular protegido
        self.assertEqual(cab_juv["grade_saida"][1][1], grade_cab[1][1])

        cab_env = executar_motor_cabelo(
            grade=grade_cab,
            largura=w,
            altura=h,
            segmentacao_cabelo=seg_cab_dict,
            mapa_protecao=mapa_prot,
            params_cabelo={"direcao_etaria": "envelhecimento", "prateamento_progressivo": 0.65, "definicao_fios": 0.45},
        )
        self.assertTrue(cab_env["executado"])
        luma_cab_antes = sum(0.299 * grade_cab[y][x][0] + 0.587 * grade_cab[y][x][1] + 0.114 * grade_cab[y][x][2] for y in range(10, 30) for x in range(10, 30)) / 400.0
        luma_cab_depois = sum(0.299 * cab_env["grade_saida"][y][x][0] + 0.587 * cab_env["grade_saida"][y][x][1] + 0.114 * cab_env["grade_saida"][y][x][2] for y in range(10, 30) for x in range(10, 30)) / 400.0
        sat_antes = sum(max(grade_cab[y][x]) - min(grade_cab[y][x]) for y in range(10, 30) for x in range(10, 30)) / 400.0
        sat_depois = sum(max(cab_env["grade_saida"][y][x]) - min(cab_env["grade_saida"][y][x]) for y in range(10, 30) for x in range(10, 30)) / 400.0
        self.assertGreater(luma_cab_depois, luma_cab_antes)
        self.assertLess(sat_depois, sat_antes)

        # 3. Detalhes multiescala conservadores: realça área com textura real e recusa patch plano
        grade_tex = [[[120.0, 120.0, 120.0] for _ in range(w)] for _ in range(h)]
        for y in range(10, 30):
            for x in range(10, 30):
                if (x + y) % 3 == 0:
                    grade_tex[y][x] = [178.0, 172.0, 168.0]
        grade_tex_copia = [[[c for c in px] for px in row] for row in grade_tex]
        px_det = aplicar_realce_multiescala_conservador(
            grade=grade_tex_copia,
            largura=w,
            altura=h,
            x0=6,
            y0=6,
            x1=34,
            y1=34,
            mapa_m=seg_cab,
            mapa_protecao=mapa_prot,
            nitidez=0.6,
            contraste_local=0.5,
            suav_transicoes=0.4,
        )
        self.assertGreater(px_det, 0)
        self.assertEqual(grade_tex_copia[1][1], grade_tex[1][1])

        res_det_real = executar_reconstrucao_detalhes(
            grade=grade_tex,
            largura=w,
            altura=h,
            mascaras=[{"id_regiao": "regiao_olhos", "ativa": True, "bloqueada": False, "centro_x": 0.5, "centro_y": 0.5, "raio_x": 0.25, "raio_y": 0.25, "tracos": []}],
            mapa_protecao=mapa_prot,
            params_detalhes={"nitidez_olhos_labios": 0.55, "contraste_microdetalhes": 0.45, "lado_minimo_px": 6, "contraste_minimo_std": 3.5},
        )
        self.assertTrue(res_det_real["executado"])
        self.assertEqual(len(res_det_real["escalas_aplicadas"]), 2)
        self.assertEqual(res_det_real["grade_saida"][1][1], grade_tex[1][1])

        grade_plana = [[[120.0, 120.0, 120.0] for _ in range(w)] for _ in range(h)]
        res_det_recusa = executar_reconstrucao_detalhes(
            grade=grade_plana,
            largura=w,
            altura=h,
            mascaras=[{"id_regiao": "regiao_olhos", "ativa": True, "bloqueada": False, "centro_x": 0.5, "centro_y": 0.5, "raio_x": 0.25, "raio_y": 0.25, "tracos": []}],
            mapa_protecao=mapa_prot,
            params_detalhes={"lado_minimo_px": 6, "contraste_minimo_std": 3.5},
        )
        self.assertFalse(res_det_recusa["executado"])

        # 4. Ponte IA local honesta: catálogo auditado completo + executou=False quando ausente
        diag = inspecionar_capacidade_ia_local()
        ids_mod = {m["id"] for m in MODELOS_IA_LOCAL_AVALIADOS}
        for req_id in (
            "mediapipe_multiclass_segmenter",
            "mediapipe_hair_segmenter",
            "realesrgan_compact_onnx",
            "gfpgan_v14_onnx",
            "difusao_sam_hrfae_fran",
        ):
            self.assertIn(req_id, ids_mod)
        self.assertGreaterEqual(len(diag["modelos_avaliados"]), 4)
        self.assertIn("licenca", diag["modelos_avaliados"][0])
        seg_tflite = executar_segmentacao_multiclasse_tflite(grade_tex)
        self.assertFalse(seg_tflite["executou"])
        onnx_tiles = executar_restauracao_onnx_por_blocos(grade_tex, tamanho_tile=128)
        self.assertFalse(onnx_tiles["executou"])

    def test_35_etapa5_avaliador_4_dimensoes_jacobiano_transicoes_e_catalogo(self) -> None:
        from app.customization_center import CentralPersonalizacao
        from app.engines_manager import GerenciadorMotores
        from app.function_catalog import CatalogoFuncionalCompleto
        from app.joints_manager import GerenciadorArticulacoes
        from app.masks_manager import GerenciadorMascaras
        from app.reports_manager import formatar_relatorio_tecnico_texto
        from app.zip_exporter import gerar_pacote_completo_zip
        from engine.age_engine import generate_age_image
        from engine.quality_evaluator import (
            avaliar_integridade_malha_jacobiano,
            avaliar_qualidade_transformacao,
        )

        w, h = 44, 44
        # 1. Detector de dobras de malha (Jacobiano negativo)
        dx_limpo = [[0.15 for _ in range(w)] for _ in range(h)]
        dy_limpo = [[0.15 for _ in range(w)] for _ in range(h)]
        jac_limpo = avaliar_integridade_malha_jacobiano(campo_dx=dx_limpo, campo_dy=dy_limpo, largura=w, altura=h)
        self.assertEqual(jac_limpo["dobras_jacobiano_negativo"], 0)
        self.assertGreater(jac_limpo["jacobiano_minimo"], 0.5)

        dx_dobra = [[0.0 for _ in range(w)] for _ in range(h)]
        dy_dobra = [[0.0 for _ in range(w)] for _ in range(h)]
        for y in range(10, 26):
            for x in range(10, 26):
                # Inversão abrupta de deslocamento provoca derivada < -1 (Jacobiano <= 0)
                dx_dobra[y][x] = -3.2 * (x - 16)
        jac_dobra = avaliar_integridade_malha_jacobiano(campo_dx=dx_dobra, campo_dy=dy_dobra, largura=w, altura=h)
        self.assertGreater(jac_dobra["dobras_jacobiano_negativo"], 0)
        self.assertLessEqual(jac_dobra["jacobiano_minimo"], 0.0)

        # 2. Avaliador em 4 dimensões + alerta explícito de qualidade baixa
        g_orig = [[[140.0 + ((x + y) % 7), 110.0, 95.0] for x in range(w)] for y in range(h)]
        g_edit = [[[142.0 + ((x + y) % 7), 112.0, 97.0] if (12 <= x <= 32 and 12 <= y <= 32) else list(g_orig[y][x]) for x in range(w)] for y in range(h)]
        m_edit = [[1.0 if (12 <= x <= 32 and 12 <= y <= 32) else 0.0 for x in range(w)] for y in range(h)]
        m_prot = [[1.0 if (y < 4 and x < 4) else 0.0 for x in range(w)] for y in range(h)]

        av_ok = avaliar_qualidade_transformacao(
            grade_original=g_orig,
            grade_final=g_edit,
            largura=w,
            altura=h,
            mapa_editavel=m_edit,
            mapa_protecao=m_prot,
            tempo_ms=12.0,
            analise_mediapipe={"detectado": True, "confianca_media": 0.91},
            campo_dx=dx_limpo,
            campo_dy=dy_limpo,
        )
        dims = av_ok["pontuacao_dimensoes"]
        self.assertIn("confianca_deteccao", dims)
        self.assertIn("qualidade_segmentacao", dims)
        self.assertIn("qualidade_transformacao", dims)
        self.assertIn("preservacao_identidade", dims)
        self.assertFalse(av_ok["alerta_qualidade_baixa"])
        self.assertEqual(av_ok["integridade_malha"]["vazamento_fora_mascara_px"], 0)

        av_alerta = avaliar_qualidade_transformacao(
            grade_original=g_orig,
            grade_final=g_edit,
            largura=w,
            altura=h,
            mapa_editavel=m_edit,
            mapa_protecao=m_prot,
            tempo_ms=12.0,
            campo_dx=dx_dobra,
            campo_dy=dy_dobra,
        )
        self.assertTrue(av_alerta["alerta_qualidade_baixa"])
        self.assertGreater(len(av_alerta["motivos_alerta_qualidade"]), 0)

        # 3. Transições reais 46->18, 30->20, 20->40 e 40->60 no pipeline completo
        grade_full = [[[32.0, 42.0, 74.0] for _ in range(w)] for _ in range(h)]
        for y in range(4, 40):
            for x in range(10, 34):
                poro = 3.0 if ((x * y) % 2 == 0) else -2.0
                if y < 10:
                    grade_full[y][x] = [55.0 + (x % 5) * 14.0, 42.0, 35.0]  # Cabelo + fios claros
                elif y < 22:
                    grade_full[y][x] = [206.0 + poro, 160.0, 130.0]  # Rosto
                else:
                    grade_full[y][x] = [178.0 + poro, 134.0, 108.0]  # Tronco/corpo

        ger_m = GerenciadorMascaras(w, h)
        ger_m.aplicar_traco_pincel("cabelo_contorno", 0.50, 0.16, "pincel_criacao", 8)
        ger_m.aplicar_traco_pincel("pele_rosto", 0.50, 0.36, "pincel_criacao", 10)
        ger_m.aplicar_traco_pincel("regiao_olhos", 0.50, 0.34, "pincel_criacao", 6)
        ger_m.aplicar_traco_pincel("tronco", 0.50, 0.68, "pincel_criacao", 11)
        ger_m.configurar_protecao_e_margens("mao_esquerda", bloqueada=True, margem_px=2)
        ger_m.mascaras["mao_esquerda"].centro_x = 0.06
        ger_m.mascaras["mao_esquerda"].centro_y = 0.06
        ger_m.mascaras["mao_esquerda"].raio_x = 0.06
        ger_m.mascaras["mao_esquerda"].raio_y = 0.06
        arts = GerenciadorArticulacoes().exportar_para_motor()

        for orig_age, dest_age, dir_esp in [
            (46, 18, "rejuvenescimento"),
            (30, 20, "rejuvenescimento"),
            (20, 40, "envelhecimento"),
            (40, 60, "envelhecimento"),
        ]:
            resp = generate_age_image(
                photo=grade_full,
                source_age=orig_age,
                target_age=dest_age,
                masks=ger_m.exportar_para_motor(),
                joints=arts,
                options={"intensidade_global": 1.0, "postura": "frente"},
            )
            self.assertTrue(resp["sucesso"], msg=f"Erro {orig_age}->{dest_age}: {resp.get('relatorio_erro')}")
            rel = resp["relatorio_tecnico"]
            self.assertEqual(rel["direcao_etaria"], dir_esp)
            self.assertEqual(rel["avaliacao_qualidade"]["pixels_bloqueados_alterados"], 0)
            self.assertIn("pontuacao_dimensoes", rel["avaliacao_qualidade"])
            self.assertIn("integridade_malha", rel["avaliacao_qualidade"])
            self.assertIn("Dimensões: detecção=", formatar_relatorio_tecnico_texto(rel))

        # 4. Motores individuais (todos os 7 módulos), docstrings de 11 pontos, catálogo e pacote ZIP
        gm = GerenciadorMotores()
        for mod_id in (
            "segmentacao",
            "rejuvenescimento_facial",
            "reconstrucao_pele",
            "cabelo",
            "proporcoes_corporais",
            "reconstrucao_detalhes",
            "ia_local",
        ):
            t_mod = gm.testar_modulo(mod_id)
            self.assertTrue(t_mod["aprovado"], msg=f"Falha no módulo {mod_id}: {t_mod}")

        central = CentralPersonalizacao()
        for arq in (
            "engine/skin_reconstruction.py",
            "engine/hair_engine.py",
            "engine/detail_reconstruction.py",
            "engine/local_ai_bridge.py",
            "engine/quality_evaluator.py",
        ):
            insp = central.inspecionar_arquivo_detalhado(arq)
            funcoes = insp.get("funcoes_detalhadas", [])
            self.assertGreater(len(funcoes), 0)
            for fn in funcoes:
                sec = fn.get("secoes_doc", {})
                self.assertEqual(len(sec), 11, msg=f"Docstring incompleta em {arq}::{fn.get('nome')}: {list(sec.keys())}")

        cat = CatalogoFuncionalCompleto()
        ids_cat = {fn["id"] for c in cat.listar_catalogo_completo()["categorias"] for fn in c["funcoes"]}
        for sym_id in ("B.22", "B.23", "F.12", "F.16", "F.17", "F.18", "G.13", "G.18", "G.19"):
            self.assertIn(sym_id, ids_cat)
            det = cat.obter_detalhe_funcao(sym_id)
            self.assertTrue(det["implementada"], msg=f"{sym_id} não marcada como implementada")
            self.assertTrue(det["codigo_funcao"].strip(), msg=f"Snippet vazio em {sym_id}")

        zip_path = gerar_pacote_completo_zip()
        self.assertTrue(os.path.exists(zip_path))

    def test_35_selecao_auto_fallback_sem_opcionais_e_relatorio(self) -> None:
        from engine.body_selection import selecionar_corpo_automatico

        w, h = 64, 80
        grade = [[[30, 40, 65] for _ in range(w)] for _ in range(h)]
        for y in range(10, 72):
            for x in range(18, 46):
                grade[y][x] = [205, 165, 140] if y < 24 else [70, 115, 175]

        res = selecionar_corpo_automatico(grade, {"perfil_cpu": "rapido_cpu", "max_lado_trabalho_px": 64})
        self.assertTrue(res.sucesso)
        self.assertGreaterEqual(len(res.contorno_poligono), 3)
        self.assertIn("bibliotecas_ausentes", res.relatorio)
        self.assertIn("fallbacks_usados", res.relatorio)
        self.assertIn("tempos_por_camada_ms", res.relatorio)
        self.assertIn("ram_pico_por_camada_mb", res.relatorio)
        self.assertGreater(res.relatorio["tempo_total_ms"], 0.0)
        self.assertGreaterEqual(len(res.articulacoes), 10)
        self.assertGreater(len(res.partes_resumo), 0)

    def test_36_selecao_componente_unico_e_zero_pixels_fora_mascara(self) -> None:
        from app.body_mask_manager import rasterizar_poligono_para_mascara, validar_poligono_selecao
        from engine.age_engine import generate_age_image

        w, h = 48, 48
        grade = [[[22, 34, 62] for _ in range(w)] for _ in range(h)]
        for y in range(10, 38):
            for x in range(14, 34):
                grade[y][x] = [205, 158, 130] if y < 22 else [165, 128, 105]

        contorno_poly = [[0.30, 0.22], [0.70, 0.22], [0.70, 0.78], [0.30, 0.78]]
        val = validar_poligono_selecao(contorno_poly)
        self.assertTrue(val["valido"], msg=str(val))
        self.assertGreater(val["area_relativa"], 0.01)

        mask_2d = rasterizar_poligono_para_mascara(contorno_poly, w, h, suavizacao_borda_px=0)
        fora_count = sum(1 for y in range(h) for x in range(w) if mask_2d[y][x] <= 0.0)
        self.assertGreater(fora_count, 200)

        for target in (15, 50):
            resp = generate_age_image(
                photo=grade,
                source_age=30,
                target_age=target,
                masks=[],
                joints=[],
                options={
                    "intensidade_global": 1.0,
                    "postura": "frente",
                    "body_selection": {
                        "contorno_poligono": contorno_poly,
                        "suavizacao_borda_px": 0,
                    },
                },
            )
            self.assertTrue(resp["sucesso"], msg=str(resp.get("relatorio_erro")))
            saida = resp["imagem"]
            alterados_fora = 0
            for y in range(h):
                for x in range(w):
                    if mask_2d[y][x] <= 0.0:
                        px_o = tuple(grade[y][x])
                        px_s = tuple(int(v) for v in saida[y][x][:3]) if not isinstance(saida, list) else tuple(saida[y][x])
                        if px_o != px_s:
                            alterados_fora += 1
            self.assertEqual(alterados_fora, 0, msg=f"Vazou edição fora da máscara na idade {target}")

    def test_37_foto_frontal_e_fusao_multi_candidato_iou(self) -> None:
        from engine.body_selection import _fundir_candidatos, selecionar_corpo_automatico

        frontal = os.path.join("src", "assets", "images", "sample_frontal_person_1796297154176.jpg")
        self.assertTrue(os.path.isfile(frontal))
        res = selecionar_corpo_automatico(frontal, {"perfil_cpu": "rapido_cpu", "max_lado_trabalho_px": 64})
        self.assertTrue(res.sucesso)
        self.assertFalse(res.recusada)
        self.assertGreaterEqual(len(res.contorno_poligono), 8)
        self.assertGreater(res.confianca_selecao, 0.3)

        # Testa fusão ponderada multi-candidato (0.40 B3 + 0.30 B2 + 0.30 B1) e IoU >= 0.85
        gt = [[1.0 if (6 <= x <= 26 and 4 <= y <= 28) else 0.0 for x in range(32)] for y in range(32)]
        b1 = [[0.92 if (6 <= x <= 25 and 4 <= y <= 28) else 0.05 for x in range(32)] for y in range(32)]
        b2 = [[0.90 if (6 <= x <= 26 and 5 <= y <= 28) else 0.05 for x in range(32)] for y in range(32)]
        b3 = [[0.95 if (6 <= x <= 26 and 4 <= y <= 28) else 0.02 for x in range(32)] for y in range(32)]
        fundida, conc = _fundir_candidatos({"B1": b1, "B2": b2, "B3": b3}, 32, 32)
        inter = sum(1 for y in range(32) for x in range(32) if fundida[y][x] >= 0.65 and gt[y][x] >= 0.5)
        uniao = sum(1 for y in range(32) for x in range(32) if fundida[y][x] >= 0.65 or gt[y][x] >= 0.5)
        iou = inter / max(1, uniao)
        self.assertGreaterEqual(iou, 0.85)
        self.assertGreaterEqual(conc, 0.85)

    def test_38_validacao_poligono_autointersecao_e_rasterizacao_feather(self) -> None:
        from app.body_mask_manager import rasterizar_poligono_para_mascara, validar_poligono_selecao

        poucos = validar_poligono_selecao([[0.1, 0.1], [0.5, 0.5]])
        self.assertFalse(poucos["valido"])

        cruzado = validar_poligono_selecao([[0.2, 0.2], [0.8, 0.8], [0.8, 0.2], [0.2, 0.8]])
        self.assertFalse(cruzado["valido"])
        self.assertTrue(cruzado["auto_intersectante"])

        minusculo = validar_poligono_selecao([[0.50, 0.50], [0.52, 0.50], [0.52, 0.52], [0.50, 0.52]])
        self.assertFalse(minusculo["valido"])

        valido = [[0.25, 0.15], [0.75, 0.15], [0.75, 0.85], [0.25, 0.85]]
        ok = validar_poligono_selecao(valido)
        self.assertTrue(ok["valido"])
        self.assertGreater(ok["area_relativa"], 0.30)

        m_sem = rasterizar_poligono_para_mascara(valido, 40, 40, suavizacao_borda_px=0)
        m_com = rasterizar_poligono_para_mascara(valido, 40, 40, suavizacao_borda_px=6)
        self.assertGreater(m_sem[20][20], 0.9)
        self.assertEqual(m_sem[0][0], 0.0)
        tem_transicao = any(0.0 < m_com[y][x] < 1.0 for y in range(40) for x in range(40))
        self.assertTrue(tem_transicao)

    def test_39_persistencia_roundtrip_sha256_e_seguranca_hash(self) -> None:
        from app.body_mask_manager import (
            calcular_hash_foto,
            carregar_selecao_foto,
            salvar_selecao_foto,
        )

        hash_fake = calcular_hash_foto(b"foto_teste_roundtrip_studio_cpu")
        self.assertEqual(len(hash_fake), 64)
        payload = {
            "contorno_poligono": [[0.25, 0.15], [0.75, 0.15], [0.75, 0.85], [0.25, 0.85]],
            "suavizacao_borda_px": 4,
            "articulacoes": [{"id_ponto": "ombro_esquerdo", "x": 0.6, "y": 0.3, "confianca": 0.9, "visivel": True}],
            "partes_resumo": {"tronco": {"area_px": 500, "fracao_corpo": 0.45, "caixa_norm": {"x_min": 0.3, "y_min": 0.2, "x_max": 0.7, "y_max": 0.6}}},
            "partes_tracos": [{"id_regiao": "tronco", "x": 0.5, "y": 0.4, "r": 20}],
            "vista_costas": False,
        }
        res_salvo = salvar_selecao_foto(hash_fake, payload)
        caminho_salvo = res_salvo["caminho_relativo"]
        try:
            self.assertTrue(res_salvo["salvo"])
            self.assertTrue(os.path.isfile(caminho_salvo))
            res_carr = carregar_selecao_foto(hash_fake)
            self.assertTrue(res_carr["encontrado"])
            carregado = res_carr["selecao"]
            self.assertIsNotNone(carregado)
            self.assertEqual(carregado["suavizacao_borda_px"], 4)
            self.assertEqual(len(carregado["contorno_poligono"]), 4)
            self.assertEqual(carregado["partes_tracos"][0]["id_regiao"], "tronco")

            with self.assertRaises(ValueError):
                salvar_selecao_foto("../../etc/passwd", payload)
            with self.assertRaises(ValueError):
                carregar_selecao_foto("hash_invalido!!")
        finally:
            if os.path.isfile(caminho_salvo):
                os.remove(caminho_salvo)

    def test_40_junta_invisivel_omitida_ossos_ativos(self) -> None:
        from engine.age_model import validar_e_filtrar_articulacoes
        from engine.body_proportions import extrair_segmentos_osseos_corporais
        from engine.skeleton_fusion import atribuir_pixels_a_ossos

        juntas = [
            {"id_ponto": "centro_torax", "x": 0.50, "y": 0.35, "confianca": 0.95, "visivel": True},
            {"id_ponto": "pelve", "x": 0.50, "y": 0.60, "confianca": 0.95, "visivel": True},
            {"id_ponto": "ombro_esquerdo", "x": 0.62, "y": 0.32, "confianca": 0.92, "visivel": True},
            {"id_ponto": "cotovelo_esquerdo", "x": 0.70, "y": 0.48, "confianca": 0.15, "visivel": False},
            {"id_ponto": "punho_esquerdo", "x": 0.74, "y": 0.62, "confianca": 0.10, "visivel": False},
        ]
        mapa_val = validar_e_filtrar_articulacoes(juntas)
        self.assertNotIn("cotovelo_esquerdo", mapa_val)
        self.assertNotIn("punho_esquerdo", mapa_val)

        info_bp = extrair_segmentos_osseos_corporais(
            juntas,
            [{"id_regiao": "braco_esquerdo", "ativa": True}, {"id_regiao": "tronco", "ativa": True}],
            64,
            64,
        )
        regioes_ativas_bp = {o["regiao"] for o in info_bp["ossos_ativos"]}
        self.assertIn("tronco", regioes_ativas_bp)
        self.assertNotIn("braco_esquerdo", regioes_ativas_bp)

        mask = [[1.0 if (15 <= x <= 48 and 10 <= y <= 55) else 0.0 for x in range(64)] for y in range(64)]
        atrib = atribuir_pixels_a_ossos(mask, juntas, 64, 64)
        ossos_reg = {o["id_regiao"] for o in atrib["ossos_ativos"]}
        self.assertIn("tronco", ossos_reg)
        self.assertNotIn("braco_esquerdo", ossos_reg)
        self.assertNotIn("antebraco_esquerdo", ossos_reg)

    def test_41_vista_costas_troca_juntas_esquerda_direita(self) -> None:
        from engine.skeleton_fusion import detectar_vista_costas, fundir_juntas_esqueleto

        juntas_costas_geometria = {
            "ombro_esquerdo": {"x": 0.36, "y": 0.30, "confianca": 0.90},
            "ombro_direito": {"x": 0.64, "y": 0.30, "confianca": 0.90},
        }
        self.assertTrue(detectar_vista_costas(juntas_costas_geometria))

        # Detector rotulado como frontal (x_esquerdo > x_direito) em foto declarada de costas deve inverter L<->R
        mp_frontal_errado = {
            "ombro_esquerdo": {"x": 0.64, "y": 0.30, "confianca": 0.90},
            "ombro_direito": {"x": 0.36, "y": 0.30, "confianca": 0.90},
            "quadril_esquerdo": {"x": 0.60, "y": 0.58, "confianca": 0.88},
            "quadril_direito": {"x": 0.40, "y": 0.58, "confianca": 0.88},
            "centro_torax": {"x": 0.50, "y": 0.38, "confianca": 0.90},
            "pelve": {"x": 0.50, "y": 0.58, "confianca": 0.90},
        }
        mv_divergente = {
            "ombro_esquerdo": {"x": 0.72, "y": 0.30, "confianca": 0.85},  # >6% largura dos ombros
            "ombro_direito": {"x": 0.36, "y": 0.30, "confianca": 0.85},
        }
        fusao = fundir_juntas_esqueleto(mp_frontal_errado, mv_divergente, postura_dica="costas")
        self.assertTrue(fusao["vista_costas"])
        por_id = {j["id_ponto"]: j for j in fusao["juntas_lista"]}
        # Após troca esquerda<->direita em vista de costas, ombro_esquerdo passa para esquerda da imagem (0.36) e ombro_direito para direita (0.64)
        self.assertLess(por_id["ombro_esquerdo"]["x"], por_id["ombro_direito"]["x"])
        self.assertTrue(por_id["ombro_esquerdo"]["baixa_confianca"] or por_id["ombro_direito"]["baixa_confianca"])

    def test_42_refinamento_regional_grabcut_pincel_interativo(self) -> None:
        from engine.matting_refine import refinar_regiao_grabcut

        w, h = 48, 48
        img = [[[25, 35, 60] for _ in range(w)] for _ in range(h)]
        for y in range(12, 36):
            for x in range(14, 34):
                img[y][x] = [210, 170, 145]

        mask_ini = [[1.0 if (16 <= x <= 28 and 14 <= y <= 34) else 0.0 for x in range(w)] for y in range(h)]
        # Traço para adicionar pixel na direita do corpo (x=31, y=24) e remover pixel na esquerda (x=16, y=24)
        res_add = refinar_regiao_grabcut(
            img,
            mask_ini,
            [{"x": 31 / 47.0, "y": 24 / 47.0, "r": 12, "tipo": "adicionar"}],
        )
        mask_add = res_add["mascara_refinada"]
        self.assertGreaterEqual(mask_add[24][31], 0.5)

        res_rem = refinar_regiao_grabcut(
            img,
            mask_add,
            [{"x": 16 / 47.0, "y": 24 / 47.0, "r": 12, "tipo": "remover"}],
        )
        mask_rem = res_rem["mascara_refinada"]
        self.assertLessEqual(mask_rem[24][16], 0.3)

    def test_43_reutilizacao_cache_troca_idade_e_6_fotos_referencia(self) -> None:
        from app.body_mask_manager import calcular_hash_foto, salvar_selecao_foto
        from engine.age_engine import generate_age_image
        from engine.body_selection import selecionar_corpo_automatico

        fotos_ref = [
            "sample_frontal_person_1796297154176.jpg",
            "sample_three_quarter_person_1796297154850.jpg",
            "pose_costas_referencia_1796307321641.jpg",
            "pose_perfil_referencia_1796307323142.jpg",
            "pose_sentada_referencia_1796307322365.jpg",
            "pose_bracos_levantados_1796307328210.jpg",
        ]
        for fname in fotos_ref:
            caminho = os.path.join("src", "assets", "images", fname)
            self.assertTrue(os.path.isfile(caminho), msg=f"Foto ausente: {caminho}")
            sel = selecionar_corpo_automatico(caminho, {"perfil_cpu": "rapido_cpu", "max_lado_trabalho_px": 48})
            self.assertTrue(sel.sucesso, msg=f"Falha na foto {fname}: {sel.motivo_recusa}")
            self.assertGreaterEqual(len(sel.contorno_poligono), 3)

        # Testa reutilização de cache em generate_age_image via hash_foto sem refazer detecção
        hash_cache = calcular_hash_foto(b"cache_reuso_idade_studio_cpu")
        res_cache_salvo = salvar_selecao_foto(
            hash_cache,
            {
                "contorno_poligono": [[0.25, 0.20], [0.75, 0.20], [0.75, 0.80], [0.25, 0.80]],
                "suavizacao_borda_px": 2,
                "articulacoes": [
                    {"id_ponto": "centro_torax", "x": 0.50, "y": 0.38, "confianca": 0.9, "visivel": True},
                    {"id_ponto": "pelve", "x": 0.50, "y": 0.62, "confianca": 0.9, "visivel": True},
                ],
                "vista_costas": False,
            },
        )
        caminho_cache = res_cache_salvo["caminho_relativo"]
        try:
            grade_40 = [[[28, 38, 66] for _ in range(40)] for _ in range(40)]
            for y in range(8, 32):
                for x in range(10, 30):
                    grade_40[y][x] = [198, 152, 126]
            resp = generate_age_image(
                photo=grade_40,
                source_age=30,
                target_age=16,
                masks=[],
                joints=[],
                options={"hash_foto": hash_cache, "intensidade_global": 1.0},
            )
            self.assertTrue(resp["sucesso"], msg=str(resp.get("relatorio_erro")))
            rel = resp["relatorio_tecnico"]
            self.assertIsNotNone(rel.get("body_selection_resumo"))
            self.assertTrue(rel["body_selection_resumo"]["reutilizou_cache"])
            self.assertIn("carregar_selecao_foto", rel["funcoes_executadas"])
            self.assertIsNone(rel.get("mediapipe_resumo"))  # Não rodou MediaPipe novamente
        finally:
            if os.path.isfile(caminho_cache):
                os.remove(caminho_cache)

    def test_44_catalogo_docstrings_11_pontos_e_bridge_selecao(self) -> None:
        import py_compile
        from app.function_catalog import CatalogoFuncionalCompleto

        novos_py = [
            "engine/body_selection.py",
            "engine/matting_refine.py",
            "engine/skeleton_fusion.py",
            "app/body_mask_manager.py",
        ]
        central = CentralPersonalizacao()
        for arq in novos_py:
            py_compile.compile(arq, doraise=True)
            insp = central.inspecionar_arquivo_detalhado(arq)
            funcoes = insp.get("funcoes_detalhadas", [])
            self.assertGreater(len(funcoes), 0, msg=f"Sem funções detalhadas em {arq}")
            for fn in funcoes:
                sec = fn.get("secoes_doc", {})
                self.assertEqual(len(sec), 11, msg=f"Docstring incompleta em {arq}::{fn.get('nome')}: {list(sec.keys())}")

        cat = CatalogoFuncionalCompleto()
        ids_cat = {fn["id"] for c in cat.listar_catalogo_completo()["categorias"] for fn in c["funcoes"]}
        for sym_id in ("C.27", "C.28", "C.29", "C.30", "C.31", "C.32", "C.33", "C.34", "C.35", "C.36", "D.19", "D.20", "D.21", "D.22", "K.15", "K.16"):
            self.assertIn(sym_id, ids_cat, msg=f"{sym_id} ausente no catálogo da Central de Personalização")

        res_bridge = executar_acao("testar_selecao_corpo", {})
        self.assertTrue(res_bridge.get("aprovado"), msg=str(res_bridge))


if __name__ == "__main__":
    unittest.main()
