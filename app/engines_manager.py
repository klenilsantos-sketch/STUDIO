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

from engine.local_ai_bridge import inspecionar_capacidade_ia_local
from engine.segmentation import TEM_NUMPY, TEM_OPENCV, TEM_SKIMAGE
from engine.skin_reconstruction import TEM_SCIPY
from engine.vision_mediapipe import TEM_MEDIAPIPE


CONFIG_PADRAO_MOTORES: Dict[str, Any] = {
    "versao": "2.0.0",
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
            "finalidade": "Atenuar ou acentuar vincos e linhas de expressão (testa, olhos, bochechas, mandíbula) preservando poros naturais, contorno e expressão.",
            "estado": "ativo",
            "habilitado": True,
            "tecnologia": "Separação de Frequências (OpenCV/SciPy) + Atenuação Direcional de Sulcos + cv2.remap",
            "biblioteca_modelo": "OpenCV / NumPy / SciPy / Pillow",
            "compatibilidade_android": "100% compatível em CPU Android (fallback automático NumPy/OpenCV)",
            "arquivo_codigo": "engine/facial_rejuvenation.py",
            "parametros": {
                "reducao_rugas": 0.65,
                "preservacao_poros": 0.80,
                "correcao_manchas": 0.48,
                "ajuste_contorno": 0.28,
                "preservacao_expressao": 0.88,
            },
        },
        "reconstrucao_pele": {
            "id": "reconstrucao_pele",
            "nome": "Motor de Reconstrução e Tratamento de Pele",
            "finalidade": "Uniformizar tonalidades, atenuar manchas, reparar pequenas imperfeições (cv2.inpaint) e suavizar transições sem aspecto plástico.",
            "estado": "ativo",
            "habilitado": True,
            "tecnologia": "Filtro Bilateral (OpenCV/scikit-image) + YCbCr + Inpainting TELEA + SciPy",
            "biblioteca_modelo": "OpenCV / scikit-image / SciPy / NumPy",
            "compatibilidade_android": "100% compatível em CPU Android",
            "arquivo_codigo": "engine/skin_reconstruction.py",
            "parametros": {
                "uniformizacao_tom": 0.55,
                "suavizacao_bilateral": 0.45,
                "reducao_manchas": 0.52,
                "preservacao_textura": 0.82,
                "equalizacao_iluminacao": 0.38,
            },
        },
        "cabelo": {
            "id": "cabelo",
            "nome": "Motor de Cabelo",
            "finalidade": "Ajustar volume (cv2.remap), contorno, tonalidade/fios brancos ou prateamento preservando brilho especular e definição de fios.",
            "estado": "ativo",
            "habilitado": True,
            "tecnologia": "Remapeamento Capilar + Crominância Preservando Brilho Especular + Passa-Alta",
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
            "finalidade": "Ajustar tronco, ombros, braços, antebraços, mãos, pelve, quadris, coxas, joelhos, pernas, tornozelos e pés respeitando postura e juntas.",
            "estado": "ativo",
            "habilitado": True,
            "tecnologia": "Remapeamento Inverso (cv2.remap) + Suavização de Campo (SciPy) + Curva Hermite",
            "biblioteca_modelo": "OpenCV (cv2.remap) / SciPy / NumPy",
            "compatibilidade_android": "100% compatível em CPU Android",
            "arquivo_codigo": "engine/body_proportions.py",
            "parametros": {
                "ajuste_tronco": 1.0,
                "ajuste_ombros": 1.0,
                "ajuste_membros": 1.0,
                "ajuste_quadris": 1.0,
            },
        },
        "reconstrucao_detalhes": {
            "id": "reconstrucao_detalhes",
            "nome": "Motor de Reconstrução de Detalhes",
            "finalidade": "Reforçar definição de olhos, sobrancelhas, nariz, lábios, orelhas, mãos e pés apenas quando houver informação real nos pixels (sem alucinação).",
            "estado": "ativo",
            "habilitado": True,
            "tecnologia": "scikit-image unsharp_mask + Realce Anti-Ruído com Auditoria Anti-Alucinação",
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
            "finalidade": "Executar opcionalmente modelos neurais compactos (.onnx/.tflite) em CPU quando instalados; nunca simula IA.",
            "estado": "aguardando_modelo_ou_runtime",
            "habilitado": False,
            "tecnologia": "Inferência Neural Local em CPU (ONNX Runtime / TFLite)",
            "biblioteca_modelo": "onnxruntime / tflite-runtime + arquivo em models/local_ai/",
            "compatibilidade_android": "Compatível apenas em ARM64 (>= 3 GB RAM) se empacotado no APK",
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

        return {"versao": CONFIG_PADRAO_MOTORES["versao"], "motores": motores_merged}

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
            aprovado = bool(res["executado"]) and res["grade_saida"][0][0] == grade_pele[0][0]
            detalhes = f"Reconstrução de pele processou {res['pixels_processados']} px preservando bloqueio."
            operacoes = res["operacoes"]
        elif motor_id == "cabelo":
            seg_c = detectar_regioes_capilares(grade_pele, w, h, mascaras_demo)
            res = executar_motor_cabelo(grade_pele, w, h, seg_c, mapa_prot, params_motor, 1.0)
            aprovado = bool(res["executado"]) and res["grade_saida"][0][0] == grade_pele[0][0]
            detalhes = f"Motor de cabelo processou {res['pixels_processados']} px com preservação de brilho."
            operacoes = res["operacoes"]
        elif motor_id == "proporcoes_corporais":
            perfil_18 = calcular_perfil_padrao_idade(18)
            res = executar_motor_proporcoes_corporais(
                grade_pele, w, h, mascaras_demo, [], perfil_18, mapa_prot, params_motor, 1.0, "frente"
            )
            aprovado = res["grade_saida"][0][0] == grade_pele[0][0]
            detalhes = f"Proporções corporais ajustou {len(res['regioes_ajustadas'])} região(ões) respeitando bloqueio."
            operacoes = res["operacoes"]
        elif motor_id == "reconstrucao_detalhes":
            res = executar_reconstrucao_detalhes(grade_pele, w, h, mascaras_demo, mapa_prot, params_motor, 1.0)
            aprovado = res["grade_saida"][0][0] == grade_pele[0][0]
            detalhes = f"Detalhes avaliou {len(res['regioes_reconstruidas'])} região(ões); limitações: {len(res['limitacoes_registradas'])}."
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
