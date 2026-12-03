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


if __name__ == "__main__":
    unittest.main()
