# ==============================================================================
# Nome do arquivo: age_model.py
# Caminho: /engine/age_model.py
# Finalidade: Executor dos algoritmos matemáticos e geométricos em CPU local.
#             IMPORTANTE: Apesar do nome solicitado ("age_model.py"), este
#             arquivo NÃO é um modelo de inteligência artificial e NÃO usa IA.
#             Ele realiza exclusivamente deformações geométricas, ajustes de
#             proporção, redimensionamento local, transformações afins,
#             interpolação bilinear e proteção rigorosa de regiões bloqueadas.
# O que ele controla:
#   - Cálculo do campo de deslocamento geométrico por região mascarada
#   - Aplicação dos limites e restrições matemáticas de segurança
#   - Proteção de regiões não selecionadas ou bloqueadas
#   - Interpolação bilinear e suavização de bordas/margens
#   - Execução sobre matriz NumPy/OpenCV/Pillow quando disponível no dispositivo,
#     ou sobre grade matricial Python pura para validação sem dependências nativas.
# Quais partes do aplicativo utilizam esse arquivo:
#   - Exclusivamente engine/age_engine.py (a interface não deve chamá-lo direto)
# Quais arquivos ele chama:
#   - models/anatomical_definitions.py
# Quais arquivos dependem dele:
#   - engine/age_engine.py
#   - tests/test_studio_cpu.py
# Bibliotecas utilizadas:
#   - math, time, typing (padrão Python)
#   - numpy, cv2, PIL (opcionais em tempo de execução; detectadas dinamicamente)
# ==============================================================================

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from models.anatomical_definitions import MAPA_REGIOES_POR_ID

# Detecção segura das bibliotecas de imagem instaladas no ambiente atual.
# No Android compilado via Buildozer, numpy, PIL e opencv estarão presentes.
try:
    import numpy as np  # type: ignore
    TEM_NUMPY = True
except ImportError:
    np = None  # type: ignore
    TEM_NUMPY = False

try:
    import cv2  # type: ignore
    TEM_OPENCV = True
except ImportError:
    cv2 = None  # type: ignore
    TEM_OPENCV = False

try:
    from PIL import Image  # type: ignore
    TEM_PILLOW = True
except ImportError:
    Image = None  # type: ignore
    TEM_PILLOW = False


# ==============================================================================
# SEÇÃO 8.3: RESTRIÇÕES E LIMITES DOCUMENTADOS DO MOTOR GEOMÉTRICO
# Cada restrição abaixo explica o que impede, por que existe, qual função aplica,
# quais parâmetros podem ser editados, o que ocorre ao alterar e a natureza
# (matemática, física ou de segurança).
# ==============================================================================
RESTRICOES_MOTOR: List[Dict[str, Any]] = [
    {
        "id": "LIMITE_ESCALA_SEGURA",
        "titulo": "Limite mínimo e máximo de escala local por região",
        "o_que_impede": "Impede que uma região seja encolhida a ponto de desaparecer ou esticada além de 35% do tamanho original.",
        "por_que_existe": "Deformações extremas invertem a ordem dos pixels (dobra de malha / Jacobian negativo) e causam rasgões visuais irreversíveis.",
        "funcao_que_aplica": "aplicar_restricoes_de_seguranca",
        "parametros_modificaveis": ["limite_deformacao", "escala_minima_segura", "escala_maxima_segura"],
        "consequencia_ao_alterar": "Aumentar demais o limite provoca serrilhado, distorção severa e vazamento fora dos contornos anatômicos.",
        "natureza": "Matemática e de segurança visual",
    },
    {
        "id": "PRESERVACAO_REGIOES_BLOQUEADAS",
        "titulo": "Proteção absoluta de regiões bloqueadas e fundo não mascarado",
        "o_que_impede": "Impede que o deslocamento geométrico de uma máscara invada áreas marcadas como bloqueadas ou áreas sem máscara.",
        "por_que_existe": "Evita que editar o tronco entorte braços, fundo, móveis ou rosto quando protegidos pelo usuário.",
        "funcao_que_aplica": "calcular_peso_protecao_pixel",
        "parametros_modificaveis": ["bloqueada", "margem_px", "margem_proporcional", "suavizacao_borda"],
        "consequencia_ao_alterar": "Reduzir a margem de proteção a zero pode gerar degraus abruptos (costuras visíveis) na fronteira da máscara.",
        "natureza": "Matemática e de integridade estrutural",
    },
    {
        "id": "LIMITACAO_BIOLOGICA_ALGORITMO",
        "titulo": "Impossibilidade de síntese biológica sem IA generativa",
        "o_que_impede": "Não cria rugas realistas, barba, mudança de textura capilar ou características biológicas inexistentes na fotografia.",
        "por_que_existe": "Este motor utiliza apenas remapeamento geométrico (transformações afins, escala local e interpolação bilinear) em CPU.",
        "funcao_que_aplica": "AgeModelExecutor.executar_transformacao_geometrica",
        "parametros_modificaveis": ["intensidade_global", "suavizacao", "largura", "altura"],
        "consequencia_ao_alterar": "Ajustar parâmetros altera apenas proporções geométricas dos pixels já existentes na fotografia.",
        "natureza": "Física e matemática (limitação real de processamento tradicional)",
    },
    {
        "id": "LIMITE_RESOLUCAO_MEMORIA_CPU",
        "titulo": "Controle de consumo de CPU e memória RAM no smartphone",
        "o_que_impede": "Previne travamento ou fechamento por falta de memória (OOM) em fotografias com dezenas de megapixels.",
        "por_que_existe": "Mapas de remapeamento em ponto flutuante consomem memória proporcional à largura x altura da imagem.",
        "funcao_que_aplica": "verificar_resolucao_trabalho",
        "parametros_modificaveis": ["resolucao_maxima_lado"],
        "consequencia_ao_alterar": "Elevar muito o limite aumenta o tempo de CPU e o uso de RAM em aparelhos básicos.",
        "natureza": "Segurança de hardware (CPU e RAM móveis)",
    },
]


def aplicar_restricoes_de_seguranca(
    fator_escala_x: float,
    fator_escala_y: float,
    deslocamento_y: float,
    limite_deformacao: float,
    intensidade_global: float,
) -> Tuple[float, float, float, List[str]]:
    """
    Nome e finalidade: aplicar_restricoes_de_seguranca — Aplica os limites
    matemáticos documentados aos fatores de escala e deslocamento antes de
    qualquer cálculo nos pixels.

    O que faz: Calcula os desvios em relação a 1.0, multiplica pela intensidade
    global, limita pelo teto `limite_deformacao` e garante intervalo seguro.
    Quando é executada: Antes de deformar cada região mascarada.
    Dados recebidos: fatores X/Y desejados, deslocamento vertical, limite e intensidade.
    Retorno: (escala_x_segura, escala_y_segura, desloc_y_seguro, avisos).
    Erros possíveis: Nenhum; valores inválidos são corrigidos e registrados.
    Restrições: Impede inversão de malha (fator <= 0) e esticamento > 35%.
    """
    avisos: List[str] = []
    teto = max(0.02, min(0.35, float(limite_deformacao)))
    intensidade = max(0.0, min(1.5, float(intensidade_global)))

    delta_x = (float(fator_escala_x) - 1.0) * intensidade
    delta_y = (float(fator_escala_y) - 1.0) * intensidade
    delta_desloc_y = float(deslocamento_y) * intensidade

    if abs(delta_x) > teto:
        avisos.append(f"Delta horizontal ({delta_x:.3f}) limitado ao teto de segurança ({teto:.3f}).")
        delta_x = math.copysign(teto, delta_x)

    if abs(delta_y) > teto:
        avisos.append(f"Delta vertical ({delta_y:.3f}) limitado ao teto de segurança ({teto:.3f}).")
        delta_y = math.copysign(teto, delta_y)

    if abs(delta_desloc_y) > teto * 0.5:
        delta_desloc_y = math.copysign(teto * 0.5, delta_desloc_y)

    escala_x_segura = max(0.65, min(1.35, 1.0 + delta_x))
    escala_y_segura = max(0.65, min(1.35, 1.0 + delta_y))
    return escala_x_segura, escala_y_segura, delta_desloc_y, avisos


def calcular_peso_protecao_pixel(
    valor_mascara: float,
    peso_bloqueio: float,
    tolerancia: float,
    suavizacao_borda: float,
) -> float:
    """
    Nome e finalidade: calcular_peso_protecao_pixel — Determina o peso final
    (entre 0.0 e 1.0) com que uma deformação pode agir sobre um pixel.

    O que faz: Zera ou atenua o efeito se houver máscara protegida/bloqueada,
    aplica o limiar de tolerância e suaviza a curva de transição (smoothstep).
    """
    if peso_bloqueio >= 0.99:
        return 0.0

    # Desconta a tolerância da máscara antes de normalizar
    tol = max(0.0, min(0.8, tolerancia))
    if valor_mascara <= tol:
        return 0.0

    normalizado = (valor_mascara - tol) / max(1e-5, 1.0 - tol)
    normalizado = max(0.0, min(1.0, normalizado))

    # Aplica curva suave cúbica (Hermite) proporcional à suavização configurada
    suave = normalizado * normalizado * (3.0 - 2.0 * normalizado)
    fator_suav = max(0.0, min(1.0, suavizacao_borda))
    peso = (1.0 - fator_suav) * normalizado + fator_suav * suave

    # Reduz proporcionalmente onde houver área protegida próxima
    return max(0.0, min(1.0, peso * (1.0 - peso_bloqueio)))


def interpolar_bilinear_grade(
    pixels_rgb: List[List[Tuple[int, int, int]]],
    largura: int,
    altura: int,
    x_origem: float,
    y_origem: float,
) -> Tuple[int, int, int]:
    """
    Nome e finalidade: interpolar_bilinear_grade — Amostra um pixel RGB em
    coordenadas fracionárias usando interpolação bilinear pura em Python.

    Para que serve: Evita serrilhamento quando pixels são deslocados para
    posições não inteiras durante deformações geométricas sem OpenCV.
    """
    x_c = max(0.0, min(float(largura - 1), x_origem))
    y_c = max(0.0, min(float(altura - 1), y_origem))

    x0 = int(math.floor(x_c))
    y0 = int(math.floor(y_c))
    x1 = min(largura - 1, x0 + 1)
    y1 = min(altura - 1, y0 + 1)

    dx = x_c - x0
    dy = y_c - y0

    c00 = pixels_rgb[y0][x0]
    c10 = pixels_rgb[y0][x1]
    c01 = pixels_rgb[y1][x0]
    c11 = pixels_rgb[y1][x1]

    r = int(round((1 - dx) * (1 - dy) * c00[0] + dx * (1 - dy) * c10[0] + (1 - dx) * dy * c01[0] + dx * dy * c11[0]))
    g = int(round((1 - dx) * (1 - dy) * c00[1] + dx * (1 - dy) * c10[1] + (1 - dx) * dy * c01[1] + dx * dy * c11[1]))
    b = int(round((1 - dx) * (1 - dy) * c00[2] + dx * (1 - dy) * c10[2] + (1 - dx) * dy * c01[2] + dx * dy * c11[2]))

    return (
        max(0, min(255, r)),
        max(0, min(255, g)),
        max(0, min(255, b)),
    )


class AgeModelExecutor:
    """
    Classe responsável por executar as operações geométricas locais em CPU.

    Mantém registro auditável de todas as etapas realmente executadas para
    alimentar o Relatório Técnico Completo sem inventar operações não feitas.
    """

    def executar_transformacao_geometrica(
        self,
        imagem_entrada: Any,
        parametros_idade: Dict[str, Any],
        mascaras: List[Dict[str, Any]],
        articulacoes: List[Dict[str, Any]],
        opcoes: Dict[str, Any],
        callback_progresso: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Nome e finalidade: executar_transformacao_geometrica — Aplica ajustes
        proporcionais, transformações afins/locais por malha e interpolação
        bilinear sobre as regiões mascaradas, guiadas pelas articulações.

        Dados recebidos:
          - imagem_entrada: Matriz RGB (NumPy ndarray, PIL Image ou lista 2D RGB)
          - parametros_idade: Perfil da idade alvo (1..60)
          - mascaras: Lista de regiões mascaradas com pontos/mapa, margem e bloqueio
          - articulacoes: Pontos anatômicos posicionados pelo usuário
          - opcoes: Intensidade global, suavização, modo de interpolação, etc.
          - callback_progresso: Função opcional (porcentagem, etapa)

        Retorno: Dicionário contendo imagem_saida, operacoes_executadas,
                 redimensionamentos, interpolacoes, avisos_restricoes e metricas.
        """
        inicio = time.perf_counter()
        operacoes_executadas: List[str] = []
        redimensionamentos: List[Dict[str, Any]] = []
        interpolacoes: List[str] = []
        avisos: List[str] = []

        if callback_progresso:
            callback_progresso(10, "Validando formato da fotografia e preparando mapa de coordenadas")

        # Normaliza imagem para grade RGB ou NumPy
        usa_numpy = TEM_NUMPY and hasattr(imagem_entrada, "shape")
        if usa_numpy:
            altura, largura = int(imagem_entrada.shape[0]), int(imagem_entrada.shape[1])
            modo_execucao = "numpy_cpu"
        elif TEM_PILLOW and Image is not None and isinstance(imagem_entrada, Image.Image):
            imagem_rgb = imagem_entrada.convert("RGB")
            largura, altura = imagem_rgb.size
            if TEM_NUMPY and np is not None:
                imagem_entrada = np.array(imagem_rgb, dtype=np.uint8)
                usa_numpy = True
                modo_execucao = "pillow_numpy_cpu"
            else:
                bruto = list(imagem_rgb.getdata())
                imagem_entrada = [bruto[y * largura : (y + 1) * largura] for y in range(altura)]
                modo_execucao = "pillow_python_cpu"
        elif isinstance(imagem_entrada, list) and len(imagem_entrada) > 0:
            altura = len(imagem_entrada)
            largura = len(imagem_entrada[0])
            modo_execucao = "python_puro_cpu"
        else:
            raise ValueError(
                "Formato de fotografia não suportado pelo executor. Envie matriz NumPy, PIL.Image ou grade RGB."
            )

        operacoes_executadas.append(f"Normalização de entrada ({largura}x{altura}) via {modo_execucao}")

        intensidade_global = float(opcoes.get("intensidade_global", 1.0))
        mapa_articulacoes = {
            a["id_ponto"]: a for a in articulacoes if "id_ponto" in a and not a.get("excluido", False)
        }

        # Separa máscaras bloqueadas (área protegida) de máscaras ativas editáveis
        mascaras_bloqueadas = [m for m in mascaras if m.get("bloqueada", False) and m.get("ativa", True)]
        mascaras_editaveis = [m for m in mascaras if not m.get("bloqueada", False) and m.get("ativa", True)]

        if callback_progresso:
            callback_progresso(30, "Calculando parâmetros regionais e limites de segurança")

        # Calcula os vetores de deformação local para cada máscara ativa
        transformacoes_regionais: List[Dict[str, Any]] = []
        regioes_perfil = parametros_idade.get("regioes", {})

        for masc in mascaras_editaveis:
            id_regiao = masc.get("id_regiao", "")
            definicao = MAPA_REGIOES_POR_ID.get(id_regiao)
            grupo = definicao.grupo_parametro if definicao else masc.get("grupo_parametro", "tronco")
            params_grupo = regioes_perfil.get(grupo, {})

            if not params_grupo:
                continue

            # Determina o centro geométrico da deformação: prioriza articulação associada
            centro_x = float(masc.get("centro_x", 0.5)) * largura
            centro_y = float(masc.get("centro_y", 0.5)) * altura
            raio_x = max(12.0, float(masc.get("raio_x", 0.14)) * largura)
            raio_y = max(12.0, float(masc.get("raio_y", 0.14)) * altura)

            # Caso exista articulação associada posicionada pelo usuário, usa sua coordenada
            for art in mapa_articulacoes.values():
                if art.get("regiao_associada") == id_regiao:
                    centro_x = float(art.get("x", 0.5)) * largura
                    centro_y = float(art.get("y", 0.5)) * altura
                    break

            fator_largura = float(params_grupo.get("largura", 1.0))
            fator_altura = float(params_grupo.get("altura", 1.0))
            desloc_y = float(params_grupo.get("deslocamento_y", 0.0))
            limite_def = float(masc.get("limite_deformacao", params_grupo.get("limite_deformacao", 0.22)))
            intens_masc = float(masc.get("intensidade", params_grupo.get("intensidade", 0.7)))

            escala_x, escala_y, desloc_y_seguro, avisos_reg = aplicar_restricoes_de_seguranca(
                fator_largura,
                fator_altura,
                desloc_y,
                limite_def,
                intensidade_global * intens_masc,
            )
            avisos.extend(avisos_reg)

            transformacoes_regionais.append(
                {
                    "id_regiao": id_regiao,
                    "grupo_parametro": grupo,
                    "centro_x": centro_x,
                    "centro_y": centro_y,
                    "raio_x": raio_x,
                    "raio_y": raio_y,
                    "escala_x": escala_x,
                    "escala_y": escala_y,
                    "desloc_y": desloc_y_seguro * altura,
                    "margem_px": float(masc.get("margem_px", 8.0)),
                    "suavizacao": float(masc.get("suavizacao_borda", params_grupo.get("suavizacao", 0.6))),
                    "tolerancia": float(masc.get("tolerancia", 0.05)),
                    "area_protecao": float(masc.get("area_protecao", 0.25)),
                    "pixels_mascara": masc.get("pixels_mascara"),  # grade opcional 0..1
                }
            )
            redimensionamentos.append(
                {
                    "regiao": id_regiao,
                    "escala_x_aplicada": round(escala_x, 4),
                    "escala_y_aplicada": round(escala_y, 4),
                    "centro_px": [round(centro_x, 1), round(centro_y, 1)],
                }
            )

        if not transformacoes_regionais:
            operacoes_executadas.append("Nenhuma máscara ativa editável informada; imagem original preservada")
            tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
            return {
                "imagem_saida": imagem_entrada,
                "operacoes_executadas": operacoes_executadas,
                "redimensionamentos": redimensionamentos,
                "interpolacoes": interpolacoes,
                "avisos_restricoes": avisos,
                "tempo_ms": tempo_ms,
                "resolucao_original": [largura, altura],
                "resolucao_final": [largura, altura],
            }

        if callback_progresso:
            callback_progresso(60, "Executando remapeamento geométrico local em CPU")

        metodo_interp = str(opcoes.get("interpolacao", "bilinear"))
        interpolacoes.append(f"Interpolação {metodo_interp} com suavização Hermite nas margens")
        operacoes_executadas.append(
            f"Aplicação de transformação afim/radial local em {len(transformacoes_regionais)} região(ões)"
        )

        # Execução vetorizada com NumPy/OpenCV quando disponível
        if usa_numpy and np is not None:
            grade_y, grade_x = np.mgrid[0:altura, 0:largura].astype(np.float32)
            mapa_src_x = grade_x.copy()
            mapa_src_y = grade_y.copy()

            # Constrói máscara de proteção acumulada para regiões bloqueadas
            peso_protegido = np.zeros((altura, largura), dtype=np.float32)
            for bloq in mascaras_bloqueadas:
                bx = float(bloq.get("centro_x", 0.5)) * largura
                by = float(bloq.get("centro_y", 0.5)) * altura
                brx = max(8.0, float(bloq.get("raio_x", 0.12)) * largura + float(bloq.get("margem_px", 8.0)))
                bry = max(8.0, float(bloq.get("raio_y", 0.12)) * altura + float(bloq.get("margem_px", 8.0)))
                dist_b = ((grade_x - bx) / brx) ** 2 + ((grade_y - by) / bry) ** 2
                peso_b = np.clip(1.0 - dist_b, 0.0, 1.0)
                peso_protegido = np.maximum(peso_protegido, peso_b)

            for tr in transformacoes_regionais:
                rx = tr["raio_x"] + tr["margem_px"]
                ry = tr["raio_y"] + tr["margem_px"]
                dx_norm = (grade_x - tr["centro_x"]) / max(1.0, rx)
                dy_norm = (grade_y - tr["centro_y"]) / max(1.0, ry)
                dist2 = dx_norm ** 2 + dy_norm ** 2

                peso_bruto = np.clip(1.0 - dist2, 0.0, 1.0)
                # Suavização cúbica de borda
                peso_suave = peso_bruto * peso_bruto * (3.0 - 2.0 * peso_bruto)
                peso_final = peso_suave * (1.0 - peso_protegido)

                # Mapeamento inverso: para ampliar uma região em escala S,
                # buscamos na origem (centro + (pos - centro) / S)
                alvo_x = tr["centro_x"] + (grade_x - tr["centro_x"]) / tr["escala_x"]
                alvo_y = tr["centro_y"] + (grade_y - tr["centro_y"] - tr["desloc_y"]) / tr["escala_y"]

                mapa_src_x += peso_final * (alvo_x - grade_x)
                mapa_src_y += peso_final * (alvo_y - grade_y)

            if TEM_OPENCV and cv2 is not None:
                interp_flag = cv2.INTER_CUBIC if metodo_interp == "bicubica" else cv2.INTER_LINEAR
                imagem_saida = cv2.remap(
                    imagem_entrada,
                    mapa_src_x,
                    mapa_src_y,
                    interpolation=interp_flag,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                operacoes_executadas.append("Remapeamento final executado com cv2.remap")
            else:
                # Fallback vetorizado bilinear puro em NumPy
                x0 = np.clip(np.floor(mapa_src_x).astype(np.int32), 0, largura - 1)
                y0 = np.clip(np.floor(mapa_src_y).astype(np.int32), 0, altura - 1)
                x1 = np.clip(x0 + 1, 0, largura - 1)
                y1 = np.clip(y0 + 1, 0, altura - 1)
                wx = np.clip(mapa_src_x - x0, 0.0, 1.0)[..., None]
                wy = np.clip(mapa_src_y - y0, 0.0, 1.0)[..., None]

                c00 = imagem_entrada[y0, x0].astype(np.float32)
                c10 = imagem_entrada[y0, x1].astype(np.float32)
                c01 = imagem_entrada[y1, x0].astype(np.float32)
                c11 = imagem_entrada[y1, x1].astype(np.float32)

                interpolado = (
                    (1 - wx) * (1 - wy) * c00
                    + wx * (1 - wy) * c10
                    + (1 - wx) * wy * c01
                    + wx * wy * c11
                )
                imagem_saida = np.clip(np.rint(interpolado), 0, 255).astype(np.uint8)
                operacoes_executadas.append("Remapeamento final executado com interpolador bilinear NumPy")
        else:
            # Execução em Python puro (usada em ambientes sem bibliotecas nativas ou testes unitários)
            imagem_saida: List[List[Tuple[int, int, int]]] = []
            for y in range(altura):
                linha_saida: List[Tuple[int, int, int]] = []
                for x in range(largura):
                    peso_bloq_max = 0.0
                    for bloq in mascaras_bloqueadas:
                        bx = float(bloq.get("centro_x", 0.5)) * largura
                        by = float(bloq.get("centro_y", 0.5)) * altura
                        brx = max(4.0, float(bloq.get("raio_x", 0.12)) * largura + float(bloq.get("margem_px", 4.0)))
                        bry = max(4.0, float(bloq.get("raio_y", 0.12)) * altura + float(bloq.get("margem_px", 4.0)))
                        dist_b = ((x - bx) / brx) ** 2 + ((y - by) / bry) ** 2
                        if dist_b < 1.0:
                            peso_bloq_max = max(peso_bloq_max, 1.0 - dist_b)

                    src_x = float(x)
                    src_y = float(y)

                    for tr in transformacoes_regionais:
                        rx = tr["raio_x"] + tr["margem_px"]
                        ry = tr["raio_y"] + tr["margem_px"]
                        dist2 = ((x - tr["centro_x"]) / max(1.0, rx)) ** 2 + ((y - tr["centro_y"]) / max(1.0, ry)) ** 2
                        if dist2 < 1.0:
                            valor_bruto = 1.0 - dist2
                            peso = calcular_peso_protecao_pixel(
                                valor_bruto,
                                peso_bloq_max,
                                tr["tolerancia"],
                                tr["suavizacao"],
                            )
                            alvo_x = tr["centro_x"] + (x - tr["centro_x"]) / tr["escala_x"]
                            alvo_y = tr["centro_y"] + (y - tr["centro_y"] - tr["desloc_y"]) / tr["escala_y"]
                            src_x += peso * (alvo_x - x)
                            src_y += peso * (alvo_y - y)

                    linha_saida.append(interpolar_bilinear_grade(imagem_entrada, largura, altura, src_x, src_y))
                imagem_saida.append(linha_saida)
            operacoes_executadas.append("Remapeamento final executado com interpolador bilinear Python puro")

        if mascaras_bloqueadas:
            operacoes_executadas.append(
                f"Proteção aplicada em {len(mascaras_bloqueadas)} região(ões) bloqueada(s)"
            )

        if callback_progresso:
            callback_progresso(100, "Processamento geométrico concluído")

        tempo_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
        return {
            "imagem_saida": imagem_saida,
            "operacoes_executadas": operacoes_executadas,
            "redimensionamentos": redimensionamentos,
            "interpolacoes": interpolacoes,
            "avisos_restricoes": avisos,
            "tempo_ms": tempo_ms,
            "resolucao_original": [largura, altura],
            "resolucao_final": [largura, altura],
        }
