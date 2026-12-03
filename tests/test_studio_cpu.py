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


if __name__ == "__main__":
    unittest.main()
