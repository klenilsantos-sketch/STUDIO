# ==============================================================================
# Nome do arquivo: engines_manager.py
# Caminho: /app/engines_manager.py
# Finalidade: Gerenciar configuração, ativação/desativação, parâmetros,
#             inspeção real de memória (tracemalloc) e testes unitários
#             individuais de cada módulo do painel MOTORES DE TRANSFORMAÇÃO.
# O que ele controla:
#   - Persistência de storage/engines_config.json
#   - Estado real de cada motor (segmentação + MediaPipe, rejuvenescimento facial,
#     pele, cabelo, proporções corporais, reconstrução de detalhes, ia_local)
#   - Teste isolado e medição de memória/tempo por módulo em grade RGB 32x32
# Quais partes utilizam: Configurações -> MOTORES DE TRANSFORMAÇÃO, age_engine.py.
# Quais arquivos chama: engine/*, engine/local_ai_bridge.py, engine/vision_mediapipe.py.
# Bibliotecas utilizadas: json, os, time, tracemalloc, typing.
# ==============================================================================

import json
import os
import time
import tracemalloc
from typing import Any, Dict, List, Optional

from engine.age_model import (
    PERFIS_CPU_ANDROID,
    REGRAS_MOTOR_CONFIG,
    AgeModelExecutor,
    configurar_threads_cpu_android,
    liberar_buffers_cpu,
    obter_perfil_cpu_android,
    redimensionar_trabalho_adaptativo,
)
from engine.local_ai_bridge import inspecionar_capacidade_ia_local
from engine.segmentation import TEM_NUMPY, TEM_OPENCV, TEM_SKIMAGE
from engine.skin_reconstruction import TEM_SCIPY
from engine.vision_mediapipe import TEM_MEDIAPIPE


CONFIG_PADRAO_MOTORES: Dict[str, Any] = {
    "versao": "2.0.0",
    "perfil_cpu_android": {
        "perfil_ativo": str(REGRAS_MOTOR_CONFIG.get("perfil_cpu_padrao", "equilibrado_cpu")),
        "max_lado_trabalho_px": PERFIS_CPU_ANDROID["equilibrado_cpu"]["max_lado_trabalho_px"],
        "tamanho_bloco_px": PERFIS_CPU_ANDROID["equilibrado_cpu"]["tamanho_bloco_px"],
        "num_threads_cpu": PERFIS_CPU_ANDROID["equilibrado_cpu"]["num_threads_cpu"],
        "liberar_buffers_intermediarios": True,
    },
    "motores": {
        "segmentacao": {
            "id": "segmentacao",
            "nome": "Motor de Segmentação, Análise Regional e Visão Local (MediaPipe)",
            "finalidade": "Detectar rosto (478 pts), postura (19 articulações), mãos, pele (YCbCr), sulcos/rugas, brilho capilar e suficiência de informação.",
            "estado": "ativo",
            "habilitado": True,
            "tecnologia": "MediaPipe Pose/FaceMesh/Hands + OpenCV Sobel/YCbCr + scikit-image",
            "biblioteca_modelo": "MediaPipe (.tflite embutidos) + OpenCV + NumPy + scikit-image",
            "compatibilidade_android": "YCbCr/OpenCV/NumPy 100% nativos no APK; MediaPipe requer TFLite/AAR no APK Android",
            "arquivo_codigo": "engine/segmentation.py",
            "parametros": {
                "limiar_contraste_detalhe": 3.5,
                "lado_minimo_detalhe_px": 6,
                "usar_mediapipe": True,
            },
        },
        "rejuvenescimento_facial": {
            "id": "rejuvenescimento_facial",
            "nome": "Motor de Rejuvenescimento Facial",
            "finalidade": "Modelar testa/glabela, região periorbital/olheiras, sulco nasolabial, zigomático, mandíbula e pescoço em 3 escalas e IDW pelos 478 marcos preservando poros e identidade.",
            "estado": "ativo",
            "habilitado": True,
            "tecnologia": "Decomposição Fotométrica em 3 Escalas + Campo Contínuo IDW por 478 Marcos",
            "biblioteca_modelo": "OpenCV / NumPy / SciPy / Pillow",
            "compatibilidade_android": "100% compatível em CPU Android (fallback automático NumPy/OpenCV)",
            "arquivo_codigo": "engine/facial_rejuvenation.py",
            "parametros": {
                "reducao_rugas": 0.65,
                "preservacao_poros": 0.80,
                "correcao_manchas": 0.48,
                "ajuste_contorno": 0.28,
                "preservacao_expressao": 0.88,
                "firmeza_mandibula": 0.55,
                "volume_zigomatico": 0.16,
                "suavizacao_olheiras": 0.52,
                "firmeza_pescoco": 0.48,
            },
        },
        "reconstrucao_pele": {
            "id": "reconstrucao_pele",
            "nome": "Motor de Reconstrução e Tratamento de Pele",
            "finalidade": "Uniformizar tonalidades em macro-escala Lab/YCbCr (rosto↔pescoço↔corpo) mantendo poros, atenuar manchas, reparar pontos (cv2.inpaint) e suavizar bordas.",
            "estado": "ativo",
            "habilitado": True,
            "tecnologia": "Harmonização Macro Lab/YCbCr + Filtro Bilateral (OpenCV/scikit-image) + Inpainting TELEA",
            "biblioteca_modelo": "OpenCV / scikit-image / SciPy / NumPy",
            "compatibilidade_android": "100% compatível em CPU Android",
            "arquivo_codigo": "engine/skin_reconstruction.py",
            "parametros": {
                "uniformizacao_tom": 0.55,
                "suavizacao_bilateral": 0.45,
                "reducao_manchas": 0.52,
                "preservacao_textura": 0.82,
                "equalizacao_iluminacao": 0.38,
                "harmonizacao_macro_tom": 0.45,
            },
        },
        "cabelo": {
            "id": "cabelo",
            "nome": "Motor de Cabelo",
            "finalidade": "Ajustar volume (cv2.remap), contorno, tonalidade/fios brancos ou prateamento progressivo preservando reflexos e definição direcional por tensor de gradiente.",
            "estado": "ativo",
            "habilitado": True,
            "tecnologia": "Tensor de Estrutura (Orientação de Fios) + Remapeamento Capilar + Crominância Especular",
            "biblioteca_modelo": "OpenCV / SciPy / NumPy",
            "compatibilidade_android": "100% compatível em CPU Android",
            "arquivo_codigo": "engine/hair_engine.py",
            "parametros": {
                "ajuste_volume": 0.06,
                "intensidade_cor": 0.35,
                "reducao_fios_brancos": 0.50,
                "definicao_fios": 0.45,
                "correcao_contorno": 0.35,
            },
        },
        "proporcoes_corporais": {
            "id": "proporcoes_corporais",
            "nome": "Motor de Proporções Corporais",
            "finalidade": "Ajustar tronco, ombros, braços, antebraços, mãos, pelve, quadris, coxas, joelhos, pernas, tornozelos e pés no eixo real de cada osso respeitando postura, roupas e fundo.",
            "estado": "ativo",
            "habilitado": True,
            "tecnologia": "Referencial Ósseo Local (Junta A -> Junta B) + Isolamento de Fundo/Roupas + Curva Hermite",
            "biblioteca_modelo": "OpenCV (cv2.remap) / SciPy / NumPy",
            "compatibilidade_android": "100% compatível em CPU Android",
            "arquivo_codigo": "engine/body_proportions.py",
            "parametros": {
                "ajuste_tronco": 1.0,
                "ajuste_ombros": 1.0,
                "ajuste_membros": 1.0,
                "ajuste_quadris": 1.0,
                "proteger_fundo": 0.85,
                "proteger_roupas": 0.35,
                "preservacao_continuidade_juntas": 0.78,
            },
        },
        "reconstrucao_detalhes": {
            "id": "reconstrucao_detalhes",
            "nome": "Motor de Reconstrução de Detalhes",
            "finalidade": "Reforçar definição multiescala (micro-bordas 3x3 + contraste médio 5x5) de olhos, sobrancelhas, nariz, lábios, orelhas, mãos e pés apenas com sinal real.",
            "estado": "ativo",
            "habilitado": True,
            "tecnologia": "Realce Multiescala + Coring Anti-Ruído com Auditoria Anti-Alucinação",
            "biblioteca_modelo": "scikit-image / NumPy (não generativo)",
            "compatibilidade_android": "100% compatível em CPU Android",
            "arquivo_codigo": "engine/detail_reconstruction.py",
            "parametros": {
                "nitidez_olhos_labios": 0.45,
                "contraste_microdetalhes": 0.35,
                "suavizacao_transicoes": 0.42,
                "lado_minimo_px": 6,
                "contraste_minimo_std": 3.5,
            },
        },
        "ia_local": {
            "id": "ia_local",
            "nome": "Ponte de IA Local Compacta (ONNX / TFLite)",
            "finalidade": "Executar opcionalmente segmentação multiclasse (selfie_multiclass_256x256.tflite / hair_segmenter.tflite) e restauração por tiles (realesr-general-x4v3.onnx / GFPGANv1.4.onnx) sem simular IA.",
            "estado": "aguardando_modelo_ou_runtime",
            "habilitado": False,
            "tecnologia": "Segmentação TFLite 6 Classes + Restauração ONNX por Blocos (Tiles)",
            "biblioteca_modelo": "onnxruntime / tflite-runtime + pesos em models/local_ai/",
            "compatibilidade_android": "Compatível apenas em ARM64 (>= 3 GB RAM) quando pesos locais existem",
            "arquivo_codigo": "engine/local_ai_bridge.py",
            "parametros": {
                "usar_se_disponivel": False,
            },
        },
    },
}


class GerenciadorMotores:
    """
    1. O que é essa classe: Controlador de estado, parâmetros e testes individuais de cada motor do aplicativo.
    2. Para que serve: Alimentar Configurações -> MOTORES DE TRANSFORMAÇÃO e fornecer parâmetros ativos ao pipeline.
    3. Como funciona: Lê/grava storage/engines_config.json e mede memória real via tracemalloc nos testes de módulo.
    4. Limitações: Não instala pacotes binários nem pesos neurais ausentes automaticamente.
    """

    def __init__(self, raiz_projeto: Optional[str] = None) -> None:
        self.raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.caminho_config = os.path.join(self.raiz, "storage", "engines_config.json")
        self._garantir_arquivo()

    def _garantir_arquivo(self) -> None:
        os.makedirs(os.path.dirname(self.caminho_config), exist_ok=True)
        if not os.path.exists(self.caminho_config):
            with open(self.caminho_config, "w", encoding="utf-8") as arq:
                json.dump(CONFIG_PADRAO_MOTORES, arq, ensure_ascii=False, indent=2)

    def carregar_config(self) -> Dict[str, Any]:
        """
        Carrega configuração ativa dos motores combinando valores padrão com edições salvas.
        """
        self._garantir_arquivo()
        with open(self.caminho_config, "r", encoding="utf-8") as arq:
            dados = json.load(arq)

        motores_merged: Dict[str, Any] = {}
        for mid, base in CONFIG_PADRAO_MOTORES["motores"].items():
            salvo = dados.get("motores", {}).get(mid, {})
            combinado = dict(base)
            if "habilitado" in salvo:
                combinado["habilitado"] = bool(salvo["habilitado"])
            if isinstance(salvo.get("parametros"), dict):
                params = dict(base["parametros"])
                params.update(salvo["parametros"])
                combinado["parametros"] = params
            motores_merged[mid] = combinado

        diag_ia = inspecionar_capacidade_ia_local(self.raiz)
        ia_cfg = motores_merged["ia_local"]
        ia_cfg["diagnostico_ia_local"] = diag_ia
        if diag_ia["disponivel_para_inferencia"] and ia_cfg["habilitado"]:
            ia_cfg["estado"] = "ativo_com_modelo_local"
        elif diag_ia["disponivel_para_inferencia"]:
            ia_cfg["estado"] = "disponivel_desativado"
        else:
            ia_cfg["estado"] = diag_ia["estado"]

        camadas_ativas = []
        if TEM_NUMPY:
            camadas_ativas.append("NumPy")
        if TEM_OPENCV:
            camadas_ativas.append("OpenCV")
        if TEM_SCIPY:
            camadas_ativas.append("SciPy")
        if TEM_SKIMAGE:
            camadas_ativas.append("scikit-image")
        if TEM_MEDIAPIPE:
            camadas_ativas.append("MediaPipe")
        aceleracao_str = f"{' + '.join(camadas_ativas)} CPU" if camadas_ativas else "Python CPU Puro"

        for mid, m in motores_merged.items():
            if mid == "ia_local":
                continue
            m["estado"] = "ativo" if m["habilitado"] else "desativado_pelo_usuario"
            m["aceleracao_atual"] = aceleracao_str

        cpu_salvo = dados.get("perfil_cpu_android") if isinstance(dados.get("perfil_cpu_android"), dict) else {}
        perfil_ativo_id = str(
            cpu_salvo.get("perfil_ativo")
            or CONFIG_PADRAO_MOTORES["perfil_cpu_android"]["perfil_ativo"]
        )
        perfil_resolvido = obter_perfil_cpu_android(perfil_ativo_id, cpu_salvo)
        perfil_resolvido["perfil_ativo"] = perfil_resolvido["id"]

        return {
            "versao": CONFIG_PADRAO_MOTORES["versao"],
            "motores": motores_merged,
            "perfil_cpu_android": perfil_resolvido,
            "perfis_cpu_disponiveis": PERFIS_CPU_ANDROID,
        }

    def salvar_motor(
        self,
        motor_id: str,
        habilitado: Optional[bool] = None,
        parametros: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Atualiza e salva ativação ou parâmetros de um único motor em storage/engines_config.json.
        """
        cfg = self.carregar_config()
        if motor_id not in cfg["motores"]:
            raise KeyError(f"Motor desconhecido: {motor_id}")
        alvo = cfg["motores"][motor_id]
        if habilitado is not None:
            alvo["habilitado"] = bool(habilitado)
        if isinstance(parametros, dict):
            novos_params = dict(alvo["parametros"])
            novos_params.update(parametros)
            alvo["parametros"] = novos_params

        para_salvar = {
            "versao": cfg["versao"],
            "perfil_cpu_android": cfg["perfil_cpu_android"],
            "motores": {
                k: {
                    "habilitado": v["habilitado"],
                    "parametros": v["parametros"],
                }
                for k, v in cfg["motores"].items()
            },
        }
        with open(self.caminho_config, "w", encoding="utf-8") as arq:
            json.dump(para_salvar, arq, ensure_ascii=False, indent=2)
        return self.carregar_config()["motores"][motor_id]

    def salvar_perfil_cpu(
        self,
        perfil_id: str,
        max_lado_trabalho_px: Optional[int] = None,
        tamanho_bloco_px: Optional[int] = None,
        num_threads_cpu: Optional[int] = None,
        liberar_buffers_intermediarios: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        1. O que é essa função: Persistidor do perfil de otimização de CPU Android e memória RAM.
        2. Para que serve: Salvar em storage/engines_config.json o perfil escolhido e seus limites de trabalho, blocos e threads.
        3. Como funciona: Valida os limites via obter_perfil_cpu_android e grava mantendo os 7 motores intactos.
        4. Quando é executada: Ao selecionar um perfil CPU ou salvar ajustes avançados na aba Configurações.
        5. Quais dados recebe: perfil_id e overrides opcionais (max_lado_trabalho_px, tamanho_bloco_px, num_threads_cpu, liberar_buffers_intermediarios).
        6. Quais dados devolve: Dicionário completo do perfil_cpu_android salvo e validado.
        7. Quais bibliotecas utiliza: json, typing e engine.age_model.
        8. Quais outras funções chama: carregar_config e obter_perfil_cpu_android.
        9. Quais parâmetros controla: max_lado_trabalho_px, tamanho_bloco_px, num_threads_cpu e liberação de buffers.
        10. Quais restrições possui: Impõe intervalos seguros de memória e threads para evitar travamentos no Android.
        11. O que pode acontecer se for modificada: Gravar valores inválidos pode degradar desempenho ou esgotar memória.
        """
        cfg = self.carregar_config()
        overrides: Dict[str, Any] = {}
        if max_lado_trabalho_px is not None:
            overrides["max_lado_trabalho_px"] = int(max_lado_trabalho_px)
        if tamanho_bloco_px is not None:
            overrides["tamanho_bloco_px"] = int(tamanho_bloco_px)
        if num_threads_cpu is not None:
            overrides["num_threads_cpu"] = int(num_threads_cpu)
        if liberar_buffers_intermediarios is not None:
            overrides["liberar_buffers_intermediarios"] = bool(liberar_buffers_intermediarios)

        perfil_validado = obter_perfil_cpu_android(perfil_id, overrides)
        perfil_validado["perfil_ativo"] = perfil_validado["id"]

        para_salvar = {
            "versao": cfg["versao"],
            "perfil_cpu_android": {
                "perfil_ativo": perfil_validado["id"],
                "max_lado_trabalho_px": perfil_validado["max_lado_trabalho_px"],
                "tamanho_bloco_px": perfil_validado["tamanho_bloco_px"],
                "num_threads_cpu": perfil_validado["num_threads_cpu"],
                "modo_interpolacao": perfil_validado["modo_interpolacao"],
                "liberar_buffers_intermediarios": perfil_validado["liberar_buffers_intermediarios"],
            },
            "motores": {
                k: {
                    "habilitado": v["habilitado"],
                    "parametros": v["parametros"],
                }
                for k, v in cfg["motores"].items()
            },
        }
        with open(self.caminho_config, "w", encoding="utf-8") as arq:
            json.dump(para_salvar, arq, ensure_ascii=False, indent=2)
        return self.carregar_config()["perfil_cpu_android"]

    def testar_otimizacao_cpu(self, perfil_id: Optional[str] = None) -> Dict[str, Any]:
        """
        1. O que é essa função: Benchmark real de otimização CPU e consumo de RAM com tracemalloc.
        2. Para que serve: Medir tempo real (ms), pico de memória (KB), blocos processados e redimensionamento adaptativo por perfil.
        3. Como funciona: Cria grade RGB sintética 160x120 com máscara editável e bloqueada, executa AgeModelExecutor e libera buffers.
        4. Quando é executada: Ao acionar 'Testar Otimização CPU' em Configurações ou nos testes unitários.
        5. Quais dados recebe: perfil_id opcional (quando omitido, avalia os 3 perfis oficiais em sequência).
        6. Quais dados devolve: Dicionário com aprovado (bool), aceleracao_atual e lista resultados_perfis com métricas reais.
        7. Quais bibliotecas utiliza: time, tracemalloc, typing e engine.age_model.
        8. Quais outras funções chama: obter_perfil_cpu_android, configurar_threads_cpu_android, redimensionar_trabalho_adaptativo, AgeModelExecutor e liberar_buffers_cpu.
        9. Quais parâmetros controla: Blocos horizontais, threads CPU e liberação de memória.
        10. Quais restrições possui: Nunca simula métricas; mede alocação e tempo reais na CPU local.
        11. O que pode acontecer se for modificada: Alterar o protocolo de medição impede validar economia de RAM entre perfis.
        """
        from models.age_profiles_generator import calcular_perfil_padrao_idade

        cfg = self.carregar_config()
        ids_avaliar = [perfil_id] if perfil_id else list(PERFIS_CPU_ANDROID.keys())
        w_teste, h_teste = 160, 120
        grade_base = [
            [(190, 145, 120) for _ in range(w_teste)]
            for _ in range(h_teste)
        ]
        mascaras_teste = [
            {
                "id_regiao": "tronco",
                "grupo_parametro": "tronco",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.5,
                "centro_y": 0.55,
                "raio_x": 0.25,
                "raio_y": 0.25,
                "margem_px": 4,
                "margem_proporcional": 0.04,
                "suavizacao_borda": 0.7,
                "tolerancia": 0.08,
                "area_protecao": 0.0,
                "limite_deformacao": 0.25,
                "intensidade": 1.0,
            },
            {
                "id_regiao": "rosto",
                "grupo_parametro": "rosto",
                "ativa": True,
                "bloqueada": True,
                "centro_x": 0.5,
                "centro_y": 0.15,
                "raio_x": 0.12,
                "raio_y": 0.12,
                "margem_px": 2,
                "margem_proporcional": 0.02,
            },
        ]
        perfil_idade = calcular_perfil_padrao_idade(18)
        executor = AgeModelExecutor()
        resultados_perfis: List[Dict[str, Any]] = []
        aprovado_geral = True

        for pid in ids_avaliar:
            p_cfg = dict(cfg["perfil_cpu_android"]) if pid == cfg["perfil_cpu_android"]["id"] else obter_perfil_cpu_android(pid)
            p_cfg = obter_perfil_cpu_android(pid, p_cfg)
            tracemalloc.start()
            t0 = time.perf_counter()
            threads_info = configurar_threads_cpu_android(p_cfg["num_threads_cpu"])
            img_trab, w_t, h_t, w_o, h_o, esc, redim = redimensionar_trabalho_adaptativo(
                grade_base,
                96 if pid == "rapido_cpu" else p_cfg["max_lado_trabalho_px"],
            )
            res_exec = executor.executar_transformacao_geometrica(
                imagem_entrada=img_trab,
                parametros_idade=perfil_idade,
                mascaras=mascaras_teste,
                articulacoes=[],
                opcoes={
                    "intensidade_global": 1.0,
                    "interpolacao": p_cfg["modo_interpolacao"],
                    "perfil_cpu": p_cfg["id"],
                    "max_lado_trabalho_px": p_cfg["max_lado_trabalho_px"],
                    "tamanho_bloco_px": p_cfg["tamanho_bloco_px"],
                    "num_threads_cpu": p_cfg["num_threads_cpu"],
                    "liberar_buffers_intermediarios": p_cfg["liberar_buffers_intermediarios"],
                },
            )
            lib_res = liberar_buffers_cpu(p_cfg["liberar_buffers_intermediarios"])
            tempo_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            _, pico_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            saida = res_exec["imagem_saida"]
            px_bloq_inalterado = tuple(saida[int(0.15 * h_t)][int(0.5 * w_t)]) == tuple(img_trab[int(0.15 * h_t)][int(0.5 * w_t)])
            ok_perfil = bool(px_bloq_inalterado and len(res_exec["redimensionamentos"]) >= 1)
            if not ok_perfil:
                aprovado_geral = False

            otim = res_exec.get("otimizacao_cpu") or {}
            resultados_perfis.append({
                "perfil_id": p_cfg["id"],
                "nome": p_cfg["nome"],
                "aprovado": ok_perfil,
                "tempo_ms": tempo_ms,
                "pico_memoria_kb": round(pico_bytes / 1024.0, 2),
                "resolucao_entrada": [w_o, h_o],
                "resolucao_trabalho": [w_t, h_t],
                "redimensionamento_adaptativo_testado": redim,
                "escala_adaptativa": esc,
                "blocos_processados": int(otim.get("blocos_processados", 1)),
                "tamanho_bloco_px": p_cfg["tamanho_bloco_px"],
                "threads_configuradas": threads_info["threads_configuradas"],
                "opencv_threads_ativo": threads_info["opencv_ativo"],
                "buffers_liberados": int(lib_res["objetos_coletados"]) + int(otim.get("buffers_liberados_objetos", 0)),
                "area_bloqueada_inalterada": px_bloq_inalterado,
            })

        return {
            "aprovado": aprovado_geral,
            "perfil_ativo": cfg["perfil_cpu_android"]["id"],
            "resultados_perfis": resultados_perfis,
        }

    def testar_modulo(self, motor_id: str) -> Dict[str, Any]:
        """
        Executa um teste REAL e isolado do módulo selecionado em uma grade RGB
        sintética 32x32, medindo tempo real (ms) e pico de memória (KB) via tracemalloc.
        """
        from engine.body_proportions import executar_motor_proporcoes_corporais
        from engine.detail_reconstruction import executar_reconstrucao_detalhes
        from engine.facial_rejuvenation import executar_rejuvenescimento_facial
        from engine.hair_engine import executar_motor_cabelo
        from engine.local_ai_bridge import executar_inferencia_ia_local_se_disponivel
        from engine.segmentation import (
            calcular_mapa_rugas_e_sulcos,
            detectar_regioes_capilares,
            gerar_mapa_pele_ycbcr,
            segmentar_subregioes_faciais,
        )
        from engine.skin_reconstruction import executar_reconstrucao_pele
        from models.age_profiles_generator import calcular_perfil_padrao_idade

        cfg = self.carregar_config()
        if motor_id not in cfg["motores"]:
            raise KeyError(f"Motor desconhecido para teste: {motor_id}")

        params_motor = cfg["motores"][motor_id]["parametros"]
        w, h = 32, 32
        grade_pele = [
            [[215.0 - (y % 4) * 8.0, 165.0 - (x % 3) * 5.0, 138.0] for x in range(w)]
            for y in range(h)
        ]
        for x in range(10, 22):
            grade_pele[12][x] = [140.0, 105.0, 88.0]
        mapa_prot = [[0.0 for _ in range(w)] for _ in range(h)]
        for yy in range(5):
            for xx in range(5):
                mapa_prot[yy][xx] = 1.0

        mascaras_demo: List[Dict[str, Any]] = [
            {
                "id_regiao": "pele_rosto",
                "camada": "facial",
                "grupo_parametro": "rosto",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.5,
                "centro_y": 0.5,
                "raio_x": 0.28,
                "raio_y": 0.28,
                "margem_px": 2,
            },
            {
                "id_regiao": "regiao_olhos",
                "camada": "facial",
                "grupo_parametro": "rosto",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.5,
                "centro_y": 0.42,
                "raio_x": 0.22,
                "raio_y": 0.14,
                "margem_px": 2,
            },
            {
                "id_regiao": "cabelo_contorno",
                "camada": "cabelo",
                "grupo_parametro": "cabeca",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.5,
                "centro_y": 0.22,
                "raio_x": 0.25,
                "raio_y": 0.14,
                "margem_px": 2,
            },
            {
                "id_regiao": "tronco",
                "camada": "esqueleto",
                "grupo_parametro": "tronco",
                "ativa": True,
                "bloqueada": False,
                "centro_x": 0.5,
                "centro_y": 0.72,
                "raio_x": 0.22,
                "raio_y": 0.20,
                "margem_px": 2,
            },
        ]

        tracemalloc.start()
        inicio = time.perf_counter()
        aprovado = True
        detalhes = ""
        operacoes: List[str] = []

        if motor_id == "segmentacao":
            pele = gerar_mapa_pele_ycbcr(grade_pele, w, h)
            rugas = calcular_mapa_rugas_e_sulcos(grade_pele, w, h)
            seg_f = segmentar_subregioes_faciais(mascaras_demo, [], w, h)
            seg_c = detectar_regioes_capilares(grade_pele, w, h, mascaras_demo)
            px_pele = sum(1 for row in pele for v in row if v > 0.3)
            px_rugas = sum(1 for row in rugas for v in row if v > 0.05)
            aprovado = px_pele > 0 and seg_f["tem_regiao_facial"] and seg_c["tem_cabelo"]
            detalhes = f"Segmentação OK: {px_pele} px de pele YCbCr e {px_rugas} px de sulco detectados (MediaPipe={TEM_MEDIAPIPE})."
            operacoes = [detalhes]
        elif motor_id == "rejuvenescimento_facial":
            seg_f = segmentar_subregioes_faciais(mascaras_demo, [], w, h)
            res = executar_rejuvenescimento_facial(grade_pele, w, h, seg_f, mapa_prot, params_motor, 1.0)
            aprovado = bool(res["executado"]) and res["grade_saida"][0][0] == grade_pele[0][0]
            detalhes = f"Rejuvenescimento processou {res['pixels_processados']} px preservando área bloqueada."
            operacoes = res["operacoes"]
        elif motor_id == "reconstrucao_pele":
            mapa_m = [[1.0 if 6 <= x <= 26 and 6 <= y <= 26 else 0.0 for x in range(w)] for y in range(h)]
            res = executar_reconstrucao_pele(grade_pele, w, h, mapa_m, mapa_prot, params_motor, 1.0)
            aprovado = bool(res["executado"]) and res["grade_saida"][0][0] == grade_pele[0][0] and bool(res.get("poros_preservados", True))
            detalhes = (
                f"Reconstrução multiescala processou {res['pixels_processados']} px "
                f"(macro={res.get('harmonizacao_macro_px', 0)} px) preservando bloqueio e poros."
            )
            operacoes = res["operacoes"]
        elif motor_id == "cabelo":
            seg_c = detectar_regioes_capilares(grade_pele, w, h, mascaras_demo)
            res = executar_motor_cabelo(grade_pele, w, h, seg_c, mapa_prot, params_motor, 1.0)
            aprovado = bool(res["executado"]) and res["grade_saida"][0][0] == grade_pele[0][0] and ("coerencia_direcional_media" in res)
            detalhes = (
                f"Motor de cabelo direcional processou {res['pixels_processados']} px "
                f"(ângulo={res.get('angulo_dominante_graus', 0.0)}°, coerência={res.get('coerencia_direcional_media', 0.0)}) preservando brilho."
            )
            operacoes = res["operacoes"]
        elif motor_id == "proporcoes_corporais":
            perfil_18 = calcular_perfil_padrao_idade(18)
            articulacoes_demo = [
                {"id_ponto": "centro_torax", "x": 0.5, "y": 0.58, "regiao_associada": "tronco", "excluido": False},
                {"id_ponto": "pelve", "x": 0.5, "y": 0.88, "regiao_associada": "pelve", "excluido": False},
            ]
            res = executar_motor_proporcoes_corporais(
                grade_pele, w, h, mascaras_demo, articulacoes_demo, perfil_18, mapa_prot, params_motor, 1.0, "frente"
            )
            aprovado = res["grade_saida"][0][0] == grade_pele[0][0] and len(res.get("ossos_utilizados", [])) >= 1
            detalhes = (
                f"Proporções corporais ajustou {len(res['regioes_ajustadas'])} região(ões) "
                f"com {len(res.get('ossos_utilizados', []))} osso(s) ativo(s) e proteção de fundo={res.get('protecao_fundo_ativa')}."
            )
            operacoes = res["operacoes"]
        elif motor_id == "reconstrucao_detalhes":
            res = executar_reconstrucao_detalhes(grade_pele, w, h, mascaras_demo, mapa_prot, params_motor, 1.0)
            aprovado = res["grade_saida"][0][0] == grade_pele[0][0]
            detalhes = (
                f"Detalhes multiescala avaliou {len(res['regioes_reconstruidas'])} região(ões) "
                f"(escalas={len(res.get('escalas_aplicadas', []))}); limitações: {len(res['limitacoes_registradas'])}."
            )
            operacoes = res["operacoes"]
        elif motor_id == "ia_local":
            res = executar_inferencia_ia_local_se_disponivel(grade_pele, raiz_projeto=self.raiz)
            aprovado = True
            detalhes = str(res["motivo"])
            operacoes = [detalhes]

        tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
        _, pico_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return {
            "motor_id": motor_id,
            "aprovado": aprovado,
            "tempo_ms": tempo_ms,
            "pico_memoria_kb": round(pico_bytes / 1024.0, 2),
            "detalhes": detalhes,
            "operacoes": operacoes,
        }
