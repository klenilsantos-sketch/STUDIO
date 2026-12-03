# ==============================================================================
# Nome do arquivo: local_ai_bridge.py
# Caminho: /engine/local_ai_bridge.py
# Finalidade: Ponte honesta e real para execução opcional de modelos neurais
#             locais compactos (ONNX Runtime / TensorFlow Lite) diretamente na
#             CPU do Android, sem servidores externos, sem internet e sem APIs.
#             IMPORTANTE: Este módulo NUNCA simula IA com filtros comuns. Se o
#             runtime (onnxruntime/tflite_runtime) ou os arquivos de pesos reais
#             (.onnx/.tflite em models/local_ai/) não existirem no dispositivo,
#             ele informa claramente a indisponibilidade.
# O que ele controla:
#   - Diagnóstico real de runtimes neurais instalados (onnxruntime / tflite_runtime)
#   - Varredura de arquivos de pesos reais em models/local_ai/
#   - Catálogo técnico de modelos viáveis vs inviáveis em Android CPU
#   - Carregamento seguro de sessão ONNX quando runtime + arquivo existem
# Quais partes utilizam: engine/age_engine.py, Configurações -> MOTORES DE TRANSFORMAÇÃO.
# Bibliotecas utilizadas: importlib.util, os, typing.
# ==============================================================================

import importlib.util
import os
from typing import Any, Dict, List, Optional


MODELOS_IA_LOCAL_AVALIADOS: List[Dict[str, Any]] = [
    {
        "id": "selfie_segmentation_tflite",
        "nome": "Segmentação Corporal/Cabelo Leve (TFLite / ONNX)",
        "formato": ".tflite ou .onnx (quantização INT8 / FP16)",
        "tamanho_estimado_mb": 4.5,
        "ram_estimada_mb": 95,
        "viavel_android_cpu": True,
        "quantizacao_recomendada": "INT8 pós-treinamento (ARMv8 dot-product)",
        "descricao": "Separa contorno corporal e capilar do fundo em ~60-150 ms na CPU ARM64 quando o arquivo de pesos está presente.",
    },
    {
        "id": "face_landmark_onnx",
        "nome": "Detecção de Pontos Faciais 2D (ONNX Compacto)",
        "formato": ".onnx (INT8 / FP16)",
        "tamanho_estimado_mb": 3.2,
        "ram_estimada_mb": 70,
        "viavel_android_cpu": True,
        "quantizacao_recomendada": "INT8 ou FP16 leve",
        "descricao": "Posiciona automaticamente guias de olhos, nariz, lábios, testa e mandíbula para acelerar a pintura de máscaras.",
    },
    {
        "id": "super_resolucao_facial_int8",
        "nome": "Restauração Facial Quantizada INT8 (ONNX)",
        "formato": ".onnx (quantizado INT8)",
        "tamanho_estimado_mb": 38.0,
        "ram_estimada_mb": 380,
        "viavel_android_cpu": True,
        "quantizacao_recomendada": "INT8 obrigatório (FP32 excede orçamento de RAM/latência em CPU móvel)",
        "descricao": "Viável somente em aparelhos ARM64 com >= 4 GB RAM; demora alguns segundos na CPU e aumenta o APK.",
    },
    {
        "id": "difusao_generativa_sd",
        "nome": "Modelos Generativos de Difusão / Troca de Vestuário (SDXL / Flux / IP-Adapter)",
        "formato": "PyTorch / Safetensors",
        "tamanho_estimado_mb": 4200.0,
        "ram_estimada_mb": 6500,
        "viavel_android_cpu": False,
        "quantizacao_recomendada": "Incompatível mesmo quantizado na CPU móvel",
        "descricao": "INVIÁVEL na CPU de smartphone Android: exige gigabytes de armazenamento/RAM e causaria travamento imediato (OOM).",
    },
]


MATRIZ_ESTADO_CAPACIDADES: Dict[str, List[str]] = {
    "efetivamente_implementada": [
        "Remapeamento geométrico relativo (origem -> destino, 1 a 60 anos) em 15 grupos anatômicos independentes incluindo tornozelos.",
        "Rejuvenescimento e envelhecimento facial bidirecional em CPU com separação de frequências em duas escalas (poros vs sulcos).",
        "Reconstrução de pele em rosto e corpo com filtro bilateral preservador de poros, uniformização YCbCr, equalização de iluminação e fusão suave de bordas.",
        "Motor capilar bidirecional: redução de fios brancos ou prateamento progressivo preservando brilho especular e nitidez de fios.",
        "Avaliação automática objetiva da qualidade (poros, identidade, transições, iluminação e invariância absoluta de áreas bloqueadas).",
        "Edição, inspeção AST, backup, histórico sem fotos pessoais e exportação ZIP completos na Central de Personalização.",
    ],
    "implementada_parcialmente": [
        "Ajustes finos de contorno mandibular e volume corporal dependentes da qualidade das máscaras e articulações desenhadas pelo usuário.",
        "Realce de detalhes finos (olhos, sobrancelhas, nariz, lábios, mãos, pés) limitado à informação realmente existente nos pixels (recusa regiões desfocadas/minúsculas).",
        "Corpo completo depende de cobertura manual de máscaras por etapa em vez de detecção automática neural quando não há pesos .tflite/.onnx.",
    ],
    "depende_de_modelos_adicionais": [
        "Segmentação automática de corpo, vestuário e cabelo em foto única (requer peso .tflite/.onnx em models/local_ai/ + runtime TFLite/ONNX).",
        "Detecção automática de 68/468 marcos faciais em tempo real (requer peso .onnx + onnxruntime empacotado no Buildozer).",
        "Super-resolução e restauração neural facial INT8 (requer arquivo .onnx quantizado <= 40 MB + aparelho ARM64 >= 4 GB RAM).",
    ],
    "incompativel_com_hardware_cpu_android": [
        "Síntese fotorealista generativa completa estilo nuvem (Stable Diffusion / SDXL / Flux) para gerar novas cenas, novos dentes ou cabelos inventados.",
        "Troca automática de vestuário ou calçados (ex.: substituir regata/chinelo por top rosa/tênis como na imagem ilustrativa) offline em CPU móvel.",
        "Inferência de modelos de vários gigabytes em PyTorch/CUDA dentro de APK Android sem GPU dedicada ou servidor remoto.",
    ],
}


def inspecionar_capacidade_ia_local(raiz_projeto: Optional[str] = None) -> Dict[str, Any]:
    """
    1. O que é essa função: Auditor real de disponibilidade de inferência neural local em CPU (sem internet).
    2. Para que serve: Informar com total transparência se onnxruntime/tflite e pesos locais (.onnx/.tflite) existem no aparelho.
    3. O que ela faz na imagem: Não toca nos pixels; inspeciona o sistema de arquivos e pacotes Python reais.
    4. Quando é executada: Na tela MOTORES DE TRANSFORMAÇÃO, nos testes e no diagnóstico do pipeline.
    5. Quais dados recebe: raiz_projeto opcional.
    6. Quais dados devolve: Dicionário com flags reais (tem_onnxruntime, tem_tflite, modelos_encontrados, disponivel_para_inferencia e matriz_capacidades).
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
    if os.path.isdir(pasta_modelos):
        for nome in sorted(os.listdir(pasta_modelos)):
            if nome.lower().endswith((".onnx", ".tflite")):
                caminho = os.path.join(pasta_modelos, nome)
                modelos_encontrados.append(
                    {
                        "arquivo": nome,
                        "formato": "onnx" if nome.lower().endswith(".onnx") else "tflite",
                        "tamanho_mb": round(os.path.getsize(caminho) / (1024.0 * 1024.0), 2),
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
        "modelos_avaliados": MODELOS_IA_LOCAL_AVALIADOS,
        "matriz_capacidades": MATRIZ_ESTADO_CAPACIDADES,
        "mensagem": mensagem,
    }


def executar_modelo_onnx_imagem(
    sessao: Any,
    imagem: Any,
) -> Dict[str, Any]:
    """
    1. O que é essa função: Executor real de tensor de imagem sobre uma sessão onnxruntime.InferenceSession já validada.
    2. Para que serve: Preparar entrada NCHW normalizada (quando NumPy estiver disponível) e executar sessao.run() na CPU ARM/x86.
    3. O que ela faz na imagem: Converte a imagem para tensor NCHW, roda inferência caso compatível com entrada 4D de imagem e devolve saída ou diagnóstico honesto.
    4. Quando é executada: Chamada exclusivamente por executar_inferencia_ia_local_se_disponivel quando runtime e .onnx existem.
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
    1. O que é essa função: Executor opcional de modelo neural local (.onnx) em CPU via onnxruntime quando realmente presente.
    2. Para que serve: Permitir acoplar um modelo neural compacto real no futuro sem reescrever o pipeline principal.
    3. O que ela faz na imagem: Quando indisponível, devolve a imagem intacta e executou=False; nunca simula IA com filtros.
    4. Quando é executada: Quando o usuário ativa o módulo 'ia_local' e fornece um modelo real em models/local_ai/.
    5. Quais dados recebe: imagem, caminho_modelo opcional e raiz_projeto.
    6. Quais dados devolve: Dicionário honesto com 'executou', 'motivo', 'diagnostico' e 'imagem_saida'.
    7. Quais bibliotecas utiliza: os, typing e onnxruntime apenas quando instalado e validado.
    8. Quais outras funções chama: inspecionar_capacidade_ia_local, executar_modelo_onnx_imagem.
    9. Quais parâmetros controla: Sessão CPUExecutionProvider em ONNX Runtime.
    10. Quais restrições possui: Se não houver runtime ou arquivo .onnx válido, recusa executar e informa o motivo técnico.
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

    alvo = caminho_modelo
    if alvo is None:
        onnx_files = [m["arquivo"] for m in diag["modelos_encontrados"] if m["arquivo"].endswith(".onnx")]
        if onnx_files:
            alvo = os.path.join(diag["pasta_modelos"], onnx_files[0])

    if not alvo or not os.path.exists(alvo):
        return {
            "executou": False,
            "motivo": "Arquivo de modelo ONNX não encontrado para inferência local.",
            "diagnostico": diag,
            "imagem_saida": imagem,
        }

    # Caso onnxruntime e modelo .onnx realmente existam, instancia sessão CPU sem GPU/nuvem
    import onnxruntime as ort  # type: ignore

    sess = ort.InferenceSession(alvo, providers=["CPUExecutionProvider"])
    res_tensor = executar_modelo_onnx_imagem(sess, imagem)
    return {
        "executou": bool(res_tensor["executou_tensor"]),
        "motivo": f"Modelo '{os.path.basename(alvo)}': {res_tensor['detalhe']}",
        "diagnostico": diag,
        "imagem_saida": res_tensor["imagem_saida"],
    }
