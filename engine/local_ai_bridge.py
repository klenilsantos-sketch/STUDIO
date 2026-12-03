# ==============================================================================
# Nome do arquivo: local_ai_bridge.py
# Caminho: /engine/local_ai_bridge.py
# Finalidade: Ponte honesta e real para execução opcional de modelos neurais
#             locais compactos (ONNX Runtime / TensorFlow Lite) diretamente na
#             CPU do Android, sem servidores externos, sem internet e sem APIs.
#             Suporta segmentação multiclasse TFLite (selfie_multiclass_256x256.tflite
#             e hair_segmenter.tflite) e restauração por blocos/tiles em ONNX
#             (realesr-general-x4v3.onnx / GFPGANv1.4.onnx) EXCLUSIVAMENTE quando
#             runtime e pesos reais existem em models/local_ai/.
#             IMPORTANTE: Este módulo NUNCA simula IA com filtros comuns.
# O que ele controla:
#   - Diagnóstico real de runtimes neurais instalados (onnxruntime / tflite_runtime)
#   - Varredura de arquivos de pesos reais em models/local_ai/
#   - Catálogo técnico auditado com licença, caminho esperado, tamanho e viabilidade
#   - Execução real de segmentação multiclasse TFLite e restauração ONNX por blocos
# Quais partes utilizam: engine/age_engine.py, Configurações -> MOTORES DE TRANSFORMAÇÃO.
# Bibliotecas utilizadas: importlib.util, os, typing.
# ==============================================================================

import importlib.util
import os
from typing import Any, Dict, List, Optional


MODELOS_IA_LOCAL_AVALIADOS: List[Dict[str, Any]] = [
    {
        "id": "mediapipe_multiclass_segmenter",
        "nome": "MediaPipe Selfie Multiclass Segmenter",
        "arquivo_esperado": "selfie_multiclass_256x256.tflite",
        "caminho_esperado": "models/local_ai/selfie_multiclass_256x256.tflite",
        "licenca": "Apache 2.0",
        "formato": ".tflite (6 classes: fundo, cabelo, pele_corpo, pele_rosto, roupas, outros)",
        "tamanho_estimado_mb": 16.4,
        "ram_estimada_mb": 100,
        "viavel_android_cpu": True,
        "quantizacao_recomendada": "TFLite FP16 / INT8 nativo (ARMv8)",
        "descricao": "Segmenta 6 classes anatômicas e de vestuário para isolar rosto, pele corporal, cabelo, roupas e fundo na CPU local.",
    },
    {
        "id": "mediapipe_hair_segmenter",
        "nome": "MediaPipe Hair Segmenter",
        "arquivo_esperado": "hair_segmenter.tflite",
        "caminho_esperado": "models/local_ai/hair_segmenter.tflite",
        "licenca": "Apache 2.0",
        "formato": ".tflite (segmentação capilar fina)",
        "tamanho_estimado_mb": 0.8,
        "ram_estimada_mb": 55,
        "viavel_android_cpu": True,
        "quantizacao_recomendada": "TFLite leve embutível (0,8 MB)",
        "descricao": "Isola fios capilares com alta precisão para tingimento, prateamento e realce sem vazar para testa ou fundo.",
    },
    {
        "id": "movenet_singlepose_thunder",
        "nome": "MoveNet SinglePose Thunder (TFLite CPU)",
        "arquivo_esperado": "movenet_singlepose_thunder.tflite",
        "caminho_esperado": "models/local_ai/movenet_singlepose_thunder.tflite",
        "licenca": "Apache 2.0",
        "formato": ".tflite (17 articulações corporais de alta precisão em 256x256)",
        "tamanho_estimado_mb": 12.6,
        "ram_estimada_mb": 65,
        "viavel_android_cpu": True,
        "quantizacao_recomendada": "TFLite INT8 / FP16 nativo para CPU ARM64",
        "descricao": "Estima 17 pontos anatômicos do corpo em postura frontal, lateral, sentada ou de costas para fusão com o esqueleto.",
    },
    {
        "id": "u2net_human_seg_onnx",
        "nome": "U2Net Human Seg / Silueta (ONNX CPU)",
        "arquivo_esperado": "u2net_human_seg.onnx",
        "arquivos_alternativos": ["silueta.onnx"],
        "caminho_esperado": "models/local_ai/u2net_human_seg.onnx",
        "licenca": "Apache 2.0 / MIT",
        "formato": ".onnx (máscara contínua pessoa vs fundo 320x320 em CPU)",
        "tamanho_estimado_mb": 176.0,
        "ram_estimada_mb": 280,
        "viavel_android_cpu": True,
        "quantizacao_recomendada": "Preferir silueta.onnx (~43 MB) ou u2net_human_seg quantizado em dispositivos com <= 4 GB RAM",
        "descricao": "Segmenta silhueta humana completa (incluindo roupas e contorno corporal) localmente via rembg ou onnxruntime.",
    },
    {
        "id": "realesrgan_compact_onnx",
        "nome": "Real-ESRGAN Compacto (realesr-general-x4v3)",
        "arquivo_esperado": "realesr-general-x4v3.onnx",
        "caminho_esperado": "models/local_ai/realesr-general-x4v3.onnx",
        "licenca": "BSD-3-Clause",
        "formato": ".onnx (restauração/nitidez auxiliar por blocos 128-256 px)",
        "tamanho_estimado_mb": 4.8,
        "ram_estimada_mb": 240,
        "viavel_android_cpu": True,
        "quantizacao_recomendada": "FP32 (4,8 MB) ou INT8 (1,3 MB) executado por tiles",
        "descricao": "Auxiliar de recuperação de detalhes em recortes/tiles na CPU ARM64 (>= 2-3 GB RAM). Não altera idade.",
    },
    {
        "id": "gfpgan_v14_onnx",
        "nome": "GFPGAN v1.4 (ONNX Restaurador Facial)",
        "arquivo_esperado": "GFPGANv1.4.onnx",
        "caminho_esperado": "models/local_ai/GFPGANv1.4.onnx",
        "licenca": "Apache 2.0",
        "formato": ".onnx (restauração facial pesada por blocos)",
        "tamanho_estimado_mb": 340.0,
        "ram_estimada_mb": 900,
        "viavel_android_cpu": False,
        "quantizacao_recomendada": "Parcial / Pesado — não embutir no APK base; só opcional externo em >= 6 GB RAM",
        "descricao": "Auxiliar pesado de restauração facial em rostos degradados; lento em CPU móvel e não altera idade.",
    },
    {
        "id": "difusao_sam_hrfae_fran",
        "nome": "SAM / HRFAE / FRAN / Difusão (SDXL / Flux)",
        "arquivo_esperado": "(não suportado em CPU Android)",
        "caminho_esperado": "Incompatível com models/local_ai/ em CPU móvel",
        "licenca": "Restrita / Proprietária / Acadêmica",
        "formato": "PyTorch / Safetensors",
        "tamanho_estimado_mb": 4200.0,
        "ram_estimada_mb": 6500,
        "viavel_android_cpu": False,
        "quantizacao_recomendada": "Incompatível mesmo quantizado na CPU móvel",
        "descricao": "INVIÁVEL na CPU de smartphone Android: licenças restritivas ou gigabytes de RAM/pesos causariam OOM.",
    },
]


MATRIZ_ESTADO_CAPACIDADES: Dict[str, List[str]] = {
    "efetivamente_implementada": [
        "Otimização CPU Android com perfis (rápido, equilibrado, alta fidelidade), processamento em blocos horizontais, controle de threads e liberação progressiva de buffers.",
        "Transformação facial bidirecional (1 a 60 anos) guiada pelos 478 marcos do FaceMesh via campo contínuo IDW e decomposição fotométrica em 3 escalas.",
        "Deformação corporal articulada no eixo ósseo real (Junta A -> Junta B) com isolamento automático de fundo e preservação de roupas.",
        "Reconstrução multiescala de pele (Lab/YCbCr macro rosto↔pescoço↔corpo + bilateral preservador de poros + inpainting pontual TELEA).",
        "Motor capilar direcional com tensor de gradiente (orientação/coerência dos fios), preservação de brilho especular e prateamento/pigmentação bidirecional.",
        "Reconstrução multiescala conservadora de detalhes (bandas 3x3 e 5x5 + coring anti-ruído) com recusa honesta anti-alucinação.",
        "Avaliador objetivo em 4 dimensões independentes, verificação de integridade da malha (Jacobiano) e invariância absoluta de áreas bloqueadas.",
        "Edição, inspeção AST, backup, histórico sem fotos pessoais e exportação ZIP completos na Central de Personalização.",
    ],
    "implementada_parcialmente": [
        "Ajustes finos de contorno mandibular e volume corporal dependentes da visibilidade e qualidade da pintura/detecção nas fotografias.",
        "Realce de detalhes finos (olhos, sobrancelhas, nariz, lábios, mãos, pés) limitado ao sinal real existente nos pixels.",
        "Super-resolução e restauração neural por tiles (realesr-general-x4v3.onnx / GFPGANv1.4.onnx) ativas apenas quando usuário fornece pesos e onnxruntime.",
    ],
    "depende_de_modelos_adicionais": [
        "Segmentação multiclasse de 6 classes em TFLite (requer selfie_multiclass_256x256.tflite em models/local_ai/ + tflite_runtime/ai_edge_litert).",
        "Segmentação capilar dedicada em TFLite (requer hair_segmenter.tflite em models/local_ai/ + tflite_runtime/ai_edge_litert).",
        "Detecção de 17 articulações via MoveNet SinglePose Thunder (requer movenet_singlepose_thunder.tflite em models/local_ai/ + tflite_runtime/ai_edge_litert).",
        "Segmentação humana contínua U2Net/Silueta (requer u2net_human_seg.onnx ou silueta.onnx em models/local_ai/ + onnxruntime/rembg).",
        "Restauração auxiliar ONNX por blocos (requer realesr-general-x4v3.onnx ou GFPGANv1.4.onnx em models/local_ai/ + onnxruntime).",
    ],
    "incompativel_com_hardware_cpu_android": [
        "Síntese fotorealista generativa completa estilo nuvem (Stable Diffusion / SDXL / Flux) para gerar novas cenas, novos dentes ou cabelos inventados.",
        "Modelos etários/GAN pesados (SAM, HRFAE, FRAN proprietário) com licenças restritas ou consumo de memória incompatível com CPU Android.",
        "Troca automática de vestuário ou calçados offline em CPU móvel.",
    ],
}


def inspecionar_capacidade_ia_local(raiz_projeto: Optional[str] = None) -> Dict[str, Any]:
    """
    1. O que é essa função: Auditor real de disponibilidade de inferência neural local em CPU (sem internet).
    2. Para que serve: Informar com total transparência se onnxruntime/tflite e os pesos locais gratuitos em models/local_ai/ existem no aparelho.
    3. O que ela faz na imagem: Não toca nos pixels; inspeciona o sistema de arquivos e pacotes Python reais, cruzando com os modelos avaliados.
    4. Quando é executada: Na tela MOTORES DE TRANSFORMAÇÃO, na Central de Personalização, nos testes e no diagnóstico do pipeline.
    5. Quais dados recebe: raiz_projeto opcional.
    6. Quais dados devolve: Dicionário com flags reais (tem_onnxruntime, tem_tflite, modelos_encontrados, modelos_avaliados com status_real, disponivel_para_inferencia e matriz_capacidades).
    7. Quais bibliotecas utiliza: importlib.util, os, typing.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Diretório models/local_ai/.
    10. Quais restrições possui: Nunca inventa que há modelo neural ativo quando runtime ou arquivo de pesos está ausente.
    11. O que pode acontecer se for modificada: Pode induzir o usuário a acreditar em IA inexistente (proibido pela arquitetura).
    """
    raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pasta_modelos = os.path.join(raiz, "models", "local_ai")

    tem_onnx = importlib.util.find_spec("onnxruntime") is not None
    tem_tflite = (
        importlib.util.find_spec("tflite_runtime") is not None
        or importlib.util.find_spec("ai_edge_litert") is not None
    )

    modelos_encontrados: List[Dict[str, Any]] = []
    arquivos_em_disco: Dict[str, Dict[str, Any]] = {}
    if os.path.isdir(pasta_modelos):
        for nome in sorted(os.listdir(pasta_modelos)):
            if nome.lower().endswith((".onnx", ".tflite")):
                caminho = os.path.join(pasta_modelos, nome)
                tam_mb = round(os.path.getsize(caminho) / (1024.0 * 1024.0), 2)
                info_arq = {
                    "arquivo": nome,
                    "formato": "onnx" if nome.lower().endswith(".onnx") else "tflite",
                    "tamanho_mb": tam_mb,
                    "caminho_completo": caminho,
                }
                modelos_encontrados.append(info_arq)
                arquivos_em_disco[nome] = info_arq

    modelos_avaliados_detalhados: List[Dict[str, Any]] = []
    for item in MODELOS_IA_LOCAL_AVALIADOS:
        arq_esp = str(item.get("arquivo_esperado", ""))
        alts = [str(a) for a in item.get("arquivos_alternativos", [])]
        disco = arquivos_em_disco.get(arq_esp)
        arquivo_detectado = arq_esp
        if disco is None:
            for alt in alts:
                if alt in arquivos_em_disco:
                    disco = arquivos_em_disco[alt]
                    arquivo_detectado = alt
                    break
        presente = disco is not None
        if not item.get("viavel_android_cpu", False) and item.get("id") == "difusao_sam_hrfae_fran":
            status_real = "incompativel_cpu_android"
            estado_peso = "incompativel"
        elif presente:
            eh_onnx = arquivo_detectado.endswith(".onnx")
            rt_ok = tem_onnx if eh_onnx else tem_tflite
            status_real = "disponivel_em_disco" if rt_ok else "presente_sem_runtime"
            estado_peso = "presente" if rt_ok else "runtime_faltando"
        else:
            status_real = "aguardando_arquivo_pesos"
            estado_peso = "ausente"

        modelos_avaliados_detalhados.append(
            {
                **item,
                "arquivo_detectado": arquivo_detectado if presente else arq_esp,
                "presente_em_disco": presente,
                "tamanho_real_mb": disco["tamanho_mb"] if disco else 0.0,
                "status_real": status_real,
                "estado_peso": estado_peso,
            }
        )

    disponivel = (tem_onnx and any(m["arquivo"].endswith(".onnx") for m in modelos_encontrados)) or (
        tem_tflite and any(m["arquivo"].endswith(".tflite") for m in modelos_encontrados)
    )

    if disponivel:
        estado = "ativo_com_modelo_local"
        mensagem = "Runtime neural local e arquivo de pesos detectados e prontos para execução offline em CPU."
    elif not tem_onnx and not tem_tflite:
        estado = "runtime_ausente_no_ambiente"
        mensagem = (
            "Nenhum runtime neural (onnxruntime / tflite_runtime) instalado e nenhum peso .onnx/.tflite encontrado em models/local_ai/. "
            "O aplicativo opera com os motores matemáticos reais em CPU."
        )
    else:
        estado = "aguardando_arquivo_de_pesos"
        mensagem = (
            "Runtime detectado, mas a pasta models/local_ai/ não contém arquivos .onnx/.tflite. "
            "Adicione um modelo válido para habilitar inferência neural real."
        )

    return {
        "disponivel_para_inferencia": disponivel,
        "estado": estado,
        "tem_onnxruntime": tem_onnx,
        "tem_tflite": tem_tflite,
        "pasta_modelos": pasta_modelos,
        "modelos_encontrados": modelos_encontrados,
        "modelos_avaliados": modelos_avaliados_detalhados,
        "matriz_capacidades": MATRIZ_ESTADO_CAPACIDADES,
        "mensagem": mensagem,
    }


def executar_segmentacao_multiclasse_tflite(
    imagem: Any,
    caminho_modelo: Optional[str] = None,
    raiz_projeto: Optional[str] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor opcional e honesto de segmentação multiclasse (.tflite) para 6 classes (fundo, cabelo, pele corporal, pele facial, roupas, outros).
    2. Para que serve: Aproveitar selfie_multiclass_256x256.tflite ou hair_segmenter.tflite exclusivamente quando runtime TFLite e arquivo de pesos estiverem no aparelho.
    3. O que ela faz na imagem: Não altera pixels da foto; quando disponível, roda o interpretador TFLite na entrada normalizada e devolve mapa de classes; quando ausente, retorna executou=False.
    4. Quando é executada: Chamada opcionalmente pelo módulo ia_local ou testes de ponte neural.
    5. Quais dados recebe: imagem RGB, caminho_modelo opcional e raiz_projeto opcional.
    6. Quais dados devolve: Dicionário com 'executou', 'motivo', 'classes_detectadas', 'mapa_classes' e 'diagnostico'.
    7. Quais bibliotecas utiliza: importlib.util, os, typing e tflite_runtime / ai_edge_litert somente se presentes.
    8. Quais outras funções chama: inspecionar_capacidade_ia_local.
    9. Quais parâmetros controla: Seleção de modelo selfie_multiclass_256x256.tflite ou hair_segmenter.tflite em CPU.
    10. Quais restrições possui: Jamais simula segmentação multiclasse neural quando o arquivo .tflite ou runtime TFLite não existe.
    11. O que pode acontecer se for modificada: Simular máscaras aqui violaria a transparência de execução neural real.
    """
    diag = inspecionar_capacidade_ia_local(raiz_projeto)
    if not diag["tem_tflite"]:
        return {
            "executou": False,
            "motivo": "Runtime TFLite (tflite_runtime / ai_edge_litert) não instalado neste ambiente.",
            "classes_detectadas": [],
            "mapa_classes": None,
            "diagnostico": diag,
        }

    alvo = caminho_modelo
    if alvo is None:
        preferidos = ("selfie_multiclass_256x256.tflite", "hair_segmenter.tflite")
        for nome_p in preferidos:
            cand = os.path.join(diag["pasta_modelos"], nome_p)
            if os.path.exists(cand):
                alvo = cand
                break
        if alvo is None:
            tflites = [m["arquivo"] for m in diag["modelos_encontrados"] if m["arquivo"].endswith(".tflite")]
            if tflites:
                alvo = os.path.join(diag["pasta_modelos"], tflites[0])

    if not alvo or not os.path.exists(alvo):
        return {
            "executou": False,
            "motivo": "Nenhum peso .tflite (ex.: selfie_multiclass_256x256.tflite ou hair_segmenter.tflite) encontrado em models/local_ai/.",
            "classes_detectadas": [],
            "mapa_classes": None,
            "diagnostico": diag,
        }

    if importlib.util.find_spec("numpy") is None:
        return {
            "executou": False,
            "motivo": "NumPy não disponível para preparar tensor TFLite.",
            "classes_detectadas": [],
            "mapa_classes": None,
            "diagnostico": diag,
        }

    import numpy as np  # type: ignore

    if importlib.util.find_spec("tflite_runtime") is not None:
        from tflite_runtime.interpreter import Interpreter  # type: ignore
    else:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore

    interp = Interpreter(model_path=alvo)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    shape_in = in_det["shape"]
    h_in, w_in = int(shape_in[1]), int(shape_in[2])

    arr = np.asarray(imagem, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return {
            "executou": False,
            "motivo": f"Imagem inválida para tensor TFLite (shape={arr.shape}).",
            "classes_detectadas": [],
            "mapa_classes": None,
            "diagnostico": diag,
        }

    ys = np.clip(np.round(np.linspace(0, arr.shape[0] - 1, h_in)).astype(np.int32), 0, arr.shape[0] - 1)
    xs = np.clip(np.round(np.linspace(0, arr.shape[1] - 1, w_in)).astype(np.int32), 0, arr.shape[1] - 1)
    amostra = (arr[ys[:, None], xs[None, :], :3] / 255.0).astype(np.float32)[None, ...]

    interp.set_tensor(in_det["index"], amostra)
    interp.invoke()
    saida = np.asarray(interp.get_tensor(out_det["index"]))

    classes = ["fundo", "cabelo", "pele_corpo", "pele_rosto", "roupas", "outros"]
    if saida.ndim == 4 and saida.shape[-1] >= 2:
        mapa_idx = np.argmax(saida[0], axis=-1).astype(np.int32)
        n_classes = int(saida.shape[-1])
        nomes = classes[:n_classes] if n_classes <= len(classes) else [f"classe_{i}" for i in range(n_classes)]
        return {
            "executou": True,
            "motivo": f"Segmentação TFLite executada com '{os.path.basename(alvo)}' ({n_classes} classes).",
            "classes_detectadas": nomes,
            "mapa_classes": mapa_idx.tolist(),
            "diagnostico": diag,
        }

    return {
        "executou": False,
        "motivo": f"Saída TFLite não reconhecida (shape={saida.shape}).",
        "classes_detectadas": [],
        "mapa_classes": None,
        "diagnostico": diag,
    }


def executar_restauracao_onnx_por_blocos(
    imagem: Any,
    caminho_modelo: Optional[str] = None,
    raiz_projeto: Optional[str] = None,
    tamanho_tile: int = 128,
    sobreposicao: int = 16,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor opcional por blocos (tiles) para modelos ONNX auxiliares (Real-ESRGAN / GFPGAN) em CPU.
    2. Para que serve: Permitir restauração ou nitidez em recortes de 128-256 px sem estourar memória RAM em smartphones Android.
    3. O que ela faz na imagem: Se onnxruntime e .onnx compatível existirem, divide a imagem em blocos com sobreposição, executa inferência NCHW e recombina suavemente; caso contrário retorna imagem intacta e executou=False.
    4. Quando é executada: Chamada pelo fluxo de IA local opcional quando ativado pelo usuário.
    5. Quais dados recebe: imagem RGB, caminho_modelo, raiz_projeto, tamanho_tile e sobreposicao.
    6. Quais dados devolve: Dicionário com 'executou', 'tiles_processados', 'motivo', 'diagnostico' e 'imagem_saida'.
    7. Quais bibliotecas utiliza: importlib.util, os, typing e onnxruntime/numpy apenas quando instalados.
    8. Quais outras funções chama: inspecionar_capacidade_ia_local, executar_modelo_onnx_imagem.
    9. Quais parâmetros controla: tamanho_tile (64..256 px) e sobreposicao entre blocos para evitar costuras.
    10. Quais restrições possui: Nunca simula super-resolução neural quando runtime ou arquivo .onnx está ausente.
    11. O que pode acontecer se for modificada: Tiles muito grandes (> 256 px) causam lentidão ou pico alto de RAM em CPU Android.
    """
    diag = inspecionar_capacidade_ia_local(raiz_projeto)
    if not diag["tem_onnxruntime"]:
        return {
            "executou": False,
            "tiles_processados": 0,
            "motivo": "Runtime onnxruntime não instalado; restauração por blocos não executada.",
            "diagnostico": diag,
            "imagem_saida": imagem,
        }

    alvo = caminho_modelo
    if alvo is None:
        preferidos = ("realesr-general-x4v3.onnx", "GFPGANv1.4.onnx")
        for nome_p in preferidos:
            cand = os.path.join(diag["pasta_modelos"], nome_p)
            if os.path.exists(cand):
                alvo = cand
                break
        if alvo is None:
            onxs = [m["arquivo"] for m in diag["modelos_encontrados"] if m["arquivo"].endswith(".onnx")]
            if onxs:
                alvo = os.path.join(diag["pasta_modelos"], onxs[0])

    if not alvo or not os.path.exists(alvo):
        return {
            "executou": False,
            "tiles_processados": 0,
            "motivo": "Nenhum arquivo .onnx encontrado em models/local_ai/ para restauração por blocos.",
            "diagnostico": diag,
            "imagem_saida": imagem,
        }

    if importlib.util.find_spec("numpy") is None:
        return {
            "executou": False,
            "tiles_processados": 0,
            "motivo": "NumPy ausente para fatiamento de tiles ONNX.",
            "diagnostico": diag,
            "imagem_saida": imagem,
        }

    import numpy as np  # type: ignore
    import onnxruntime as ort  # type: ignore

    sess = ort.InferenceSession(alvo, providers=["CPUExecutionProvider"])
    arr = np.asarray(imagem, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return {
            "executou": False,
            "tiles_processados": 0,
            "motivo": f"Formato de imagem incompatível para tiles ONNX (shape={arr.shape}).",
            "diagnostico": diag,
            "imagem_saida": imagem,
        }

    h, w = arr.shape[:2]
    tile = max(64, min(256, int(tamanho_tile)))
    ov = max(0, min(tile // 4, int(sobreposicao)))
    passo = max(32, tile - ov)

    acum = np.zeros_like(arr[:, :, :3], dtype=np.float32)
    pesos = np.zeros((h, w, 1), dtype=np.float32)
    tiles_ok = 0

    for y0 in range(0, h, passo):
        y1 = min(h, y0 + tile)
        for x0 in range(0, w, passo):
            x1 = min(w, x0 + tile)
            recorte = arr[y0:y1, x0:x1, :3]
            res_t = executar_modelo_onnx_imagem(sess, recorte)
            if not res_t.get("executou_tensor"):
                return {
                    "executou": False,
                    "tiles_processados": tiles_ok,
                    "motivo": f"Modelo '{os.path.basename(alvo)}' incompatível com recorte {x1 - x0}x{y1 - y0}: {res_t.get('detalhe')}",
                    "diagnostico": diag,
                    "imagem_saida": imagem,
                }
            out_t = np.asarray(res_t["imagem_saida"], dtype=np.float32)
            if out_t.shape[0] != (y1 - y0) or out_t.shape[1] != (x1 - x0):
                ys = np.clip(np.round(np.linspace(0, out_t.shape[0] - 1, y1 - y0)).astype(np.int32), 0, out_t.shape[0] - 1)
                xs = np.clip(np.round(np.linspace(0, out_t.shape[1] - 1, x1 - x0)).astype(np.int32), 0, out_t.shape[1] - 1)
                out_t = out_t[ys[:, None], xs[None, :]]
            acum[y0:y1, x0:x1] += out_t
            pesos[y0:y1, x0:x1] += 1.0
            tiles_ok += 1

    saida = np.clip(acum / np.maximum(1.0, pesos), 0.0, 255.0).round().astype(np.uint8)
    return {
        "executou": tiles_ok > 0,
        "tiles_processados": tiles_ok,
        "motivo": f"Restauração ONNX por blocos executada com '{os.path.basename(alvo)}' ({tiles_ok} tile(s)).",
        "diagnostico": diag,
        "imagem_saida": saida.tolist() if isinstance(imagem, list) else saida,
    }


def executar_modelo_onnx_imagem(
    sessao: Any,
    imagem: Any,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor real de tensor de imagem sobre uma sessão onnxruntime.InferenceSession já validada.
    2. Para que serve: Preparar entrada NCHW normalizada (quando NumPy estiver disponível) e executar sessao.run() na CPU ARM/x86.
    3. O que ela faz na imagem: Converte a imagem para tensor NCHW, roda inferência caso compatível com entrada 4D de imagem e devolve saída ou diagnóstico honesto.
    4. Quando é executada: Chamada exclusivamente por executar_inferencia_ia_local_se_disponivel ou executar_restauracao_onnx_por_blocos quando runtime e .onnx existem.
    5. Quais dados recebe: sessao (InferenceSession) e imagem.
    6. Quais dados devolve: Dicionário com 'executou_tensor', 'entradas', 'saidas' e 'imagem_saida'.
    7. Quais bibliotecas utiliza: importlib.util, typing e numpy somente quando presente.
    8. Quais outras funções chama: Nenhuma.
    9. Quais parâmetros controla: Formato esperado (1, 3, H, W) em float32 [0..1].
    10. Quais restrições possui: Nunca simula saída neural; se NumPy ou shape compatível não existirem, retorna executou_tensor=False.
    11. O que pode acontecer se for modificada: Pode quebrar compatibilidade com pesos ONNX locais reais empacotados pelo usuário.
    """
    entradas_meta = sessao.get_inputs()
    saidas_meta = sessao.get_outputs()
    nomes_entradas = [inp.name for inp in entradas_meta]
    nomes_saidas = [out.name for out in saidas_meta]

    if importlib.util.find_spec("numpy") is None or not entradas_meta:
        return {
            "executou_tensor": False,
            "entradas": nomes_entradas,
            "saidas": nomes_saidas,
            "imagem_saida": imagem,
            "detalhe": "Sessão ONNX pronta, mas NumPy não está instalado neste ambiente para preparar o tensor NCHW.",
        }

    import numpy as np  # type: ignore

    arr = np.asarray(imagem, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return {
            "executou_tensor": False,
            "entradas": nomes_entradas,
            "saidas": nomes_saidas,
            "imagem_saida": imagem,
            "detalhe": f"Formato de imagem incompatível com tensor RGB NCHW (shape={arr.shape}).",
        }

    tensor = np.transpose(arr[:, :, :3] / 255.0, (2, 0, 1))[None, ...]
    shape_modelo = getattr(entradas_meta[0], "shape", None)
    if isinstance(shape_modelo, (list, tuple)) and len(shape_modelo) == 4:
        h_esp, w_esp = shape_modelo[2], shape_modelo[3]
        if isinstance(h_esp, int) and isinstance(w_esp, int) and (h_esp != arr.shape[0] or w_esp != arr.shape[1]):
            return {
                "executou_tensor": False,
                "entradas": nomes_entradas,
                "saidas": nomes_saidas,
                "imagem_saida": imagem,
                "detalhe": f"Modelo ONNX exige resolução fixa {w_esp}x{h_esp}; imagem atual é {arr.shape[1]}x{arr.shape[0]}.",
            }

    saidas_brutas = sessao.run(nomes_saidas, {nomes_entradas[0]: tensor})
    out_arr = np.asarray(saidas_brutas[0])
    if out_arr.ndim == 4 and out_arr.shape[1] >= 3:
        img_chw = np.clip(out_arr[0, :3], 0.0, 1.0) * 255.0
        img_hwc = np.transpose(img_chw, (1, 2, 0)).round().astype(np.uint8)
        return {
            "executou_tensor": True,
            "entradas": nomes_entradas,
            "saidas": nomes_saidas,
            "imagem_saida": img_hwc.tolist() if isinstance(imagem, list) else img_hwc,
            "detalhe": f"Inferência NCHW executada com sucesso ({nomes_entradas[0]} -> {nomes_saidas[0]}).",
        }

    return {
        "executou_tensor": False,
        "entradas": nomes_entradas,
        "saidas": nomes_saidas,
        "imagem_saida": imagem,
        "detalhe": f"Modelo ONNX executado, porém saída não é imagem RGB 4D (shape={out_arr.shape}).",
    }


def executar_inferencia_ia_local_se_disponivel(
    imagem: Any,
    caminho_modelo: Optional[str] = None,
    raiz_projeto: Optional[str] = None,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor opcional de modelo neural local (.onnx/.tflite) em CPU quando realmente presente.
    2. Para que serve: Permitir acoplar um modelo neural compacto real (tiles ONNX ou segmentação TFLite) sem reescrever o pipeline principal.
    3. O que ela faz na imagem: Quando indisponível, devolve a imagem intacta e executou=False; nunca simula IA com filtros.
    4. Quando é executada: Quando o usuário ativa o módulo 'ia_local' e fornece um modelo real em models/local_ai/.
    5. Quais dados recebe: imagem, caminho_modelo opcional e raiz_projeto.
    6. Quais dados devolve: Dicionário honesto com 'executou', 'motivo', 'diagnostico' e 'imagem_saida'.
    7. Quais bibliotecas utiliza: os, typing e onnxruntime/tflite apenas quando instalados e validados.
    8. Quais outras funções chama: inspecionar_capacidade_ia_local, executar_restauracao_onnx_por_blocos, executar_segmentacao_multiclasse_tflite.
    9. Quais parâmetros controla: Sessão CPUExecutionProvider em ONNX Runtime ou Interpreter em TFLite.
    10. Quais restrições possui: Se não houver runtime ou arquivo válido, recusa executar e informa o motivo técnico.
    11. O que pode acontecer se for modificada: Substituir por filtro comum violaria a regra de honestidade técnica do aplicativo.
    """
    diag = inspecionar_capacidade_ia_local(raiz_projeto)
    if not diag["disponivel_para_inferencia"]:
        return {
            "executou": False,
            "motivo": diag["mensagem"],
            "diagnostico": diag,
            "imagem_saida": imagem,
        }

    if diag["tem_onnxruntime"] and any(m["arquivo"].endswith(".onnx") for m in diag["modelos_encontrados"]):
        return executar_restauracao_onnx_por_blocos(imagem, caminho_modelo=caminho_modelo, raiz_projeto=raiz_projeto)

    if diag["tem_tflite"] and any(m["arquivo"].endswith(".tflite") for m in diag["modelos_encontrados"]):
        seg_res = executar_segmentacao_multiclasse_tflite(imagem, caminho_modelo=caminho_modelo, raiz_projeto=raiz_projeto)
        return {
            "executou": bool(seg_res.get("executou")),
            "motivo": seg_res.get("motivo", ""),
            "diagnostico": diag,
            "segmentacao_multiclasse": seg_res.get("mapa_classes"),
            "imagem_saida": imagem,
        }

    return {
        "executou": False,
        "motivo": "Arquivo de modelo neural válido não encontrado para execução local.",
        "diagnostico": diag,
        "imagem_saida": imagem,
    }
