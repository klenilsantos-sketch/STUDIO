# ==============================================================================
# Nome do arquivo: bridge_cli.py
# Caminho: /app/bridge_cli.py
# Finalidade: Ponte segura em linha de comando (sem shell) entre o servidor
#             local da interface web e os módulos Python reais do projeto
#             (Central de Personalização, Criador de Funções, Backups,
#             Bibliotecas, Perfis por Idade, Histórico, Visão MediaPipe e
#             Processamento completo via generate_age_image).
# O que ele controla: Leitura de comando JSON via stdin e retorno JSON em stdout.
# Quais partes utilizam: server.ts (rotas /api/*).
# Quais arquivos chama:
#   - app/customization_center.py
#   - app/function_creator.py
#   - app/backup_manager.py
#   - app/library_manager.py
#   - app/history_manager.py
#   - app/zip_exporter.py
#   - engine/age_engine.py
#   - engine/age_model.py
#   - engine/vision_mediapipe.py
#   - models/age_profiles_generator.py
# Bibliotecas utilizadas: base64, io, json, os, sys, typing, PIL.
# ==============================================================================

import base64
import io
import json
import os
import sys
from typing import Any, Dict

RAIZ_PROJETO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ_PROJETO not in sys.path:
    sys.path.insert(0, RAIZ_PROJETO)

import tempfile
from app.backup_manager import GerenciadorBackups
from app.body_mask_manager import (
    GerenciadorSelecaoCorpo,
    calcular_hash_foto,
    carregar_selecao_foto,
    rasterizar_poligono_para_mascara,
    salvar_selecao_foto,
    validar_poligono_selecao,
)
from app.customization_center import CentralPersonalizacao
from app.engines_manager import GerenciadorMotores
from app.function_creator import CriadorFuncoes
from app.history_manager import GerenciadorHistorico
from app.joints_manager import GerenciadorArticulacoes
from app.library_manager import GerenciadorBibliotecas
from app.masks_manager import GerenciadorMascaras
from app.zip_exporter import gerar_pacote_completo_zip
from engine.age_engine import generate_age_image
from engine.age_model import abrir_fotografia_pillow, salvar_fotografia_pillow
from engine.body_selection import (
    _abrir_rgb_uint8_original,
    _limpar_e_extrair_contorno,
    selecionar_corpo_automatico,
)
from engine.matting_refine import refinar_regiao_grabcut
from engine.skeleton_fusion import _derivar_ossos_oficiais_ativos, atribuir_pixels_a_ossos, executar_camada_f_esqueleto
from engine.vision_mediapipe import detectar_anatomia_local
from models.age_profiles_generator import restaurar_perfil_original


def _resolver_entrada_selecao(payload: Dict[str, Any]) -> tuple[Any, str | None, str | None]:
    """
    Resolve entrada de imagem para ações de seleção corporal (suporta matriz, caminho,
    dataUrl/base64 com ou sem Pillow instalado). Retorna (imagem_ou_caminho, hash_foto, temp_path).
    """
    matriz = payload.get("imagem_matriz")
    if isinstance(matriz, list) and len(matriz) > 0:
        return matriz, payload.get("hash_foto") or calcular_hash_foto(matriz), None

    b64 = payload.get("imagem_base64") or payload.get("dataUrl") or ""
    if isinstance(b64, str) and b64.strip():
        bruto = b64.split(",", 1)[1] if "," in b64 else b64
        bytes_img = base64.b64decode(bruto)
        hash_calc = payload.get("hash_foto") or calcular_hash_foto(bytes_img)
        try:
            return abrir_fotografia_pillow(io.BytesIO(bytes_img)), hash_calc, None
        except RuntimeError:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            tmp.write(bytes_img)
            tmp.close()
            return tmp.name, hash_calc, tmp.name

    caminho_rel = payload.get("caminho_imagem")
    if isinstance(caminho_rel, str) and caminho_rel.strip():
        candidato = os.path.abspath(os.path.join(RAIZ_PROJETO, caminho_rel.lstrip("/")))
        raiz_abs = os.path.abspath(RAIZ_PROJETO)
        if not candidato.startswith(raiz_abs + os.sep) or not os.path.isfile(candidato):
            raise ValueError("Caminho de imagem fora do diretório permitido ou inexistente.")
        hash_calc = payload.get("hash_foto") or calcular_hash_foto(candidato)
        try:
            return abrir_fotografia_pillow(candidato), hash_calc, None
        except RuntimeError:
            return candidato, hash_calc, None

    raise ValueError("Nenhuma imagem válida (imagem_base64, caminho_imagem ou imagem_matriz) foi fornecida.")


def _decodificar_imagem_entrada(payload: Dict[str, Any]) -> Any:
    """
    Decodifica imagem enviada em dataUrl/base64 ou caminho seguro dentro do projeto
    usando Pillow (abrir_fotografia_pillow) com correção automática EXIF.
    """
    b64 = payload.get("imagem_base64") or payload.get("dataUrl") or ""
    if isinstance(b64, str) and b64.strip():
        bruto = b64.split(",", 1)[1] if "," in b64 else b64
        bytes_img = base64.b64decode(bruto)
        return abrir_fotografia_pillow(io.BytesIO(bytes_img))

    caminho_rel = payload.get("caminho_imagem")
    if isinstance(caminho_rel, str) and caminho_rel.strip():
        candidato = os.path.abspath(os.path.join(RAIZ_PROJETO, caminho_rel.lstrip("/")))
        raiz_abs = os.path.abspath(RAIZ_PROJETO)
        if not candidato.startswith(raiz_abs + os.sep) or not os.path.isfile(candidato):
            raise ValueError("Caminho de imagem fora do diretório permitido ou inexistente.")
        return abrir_fotografia_pillow(candidato)

    raise ValueError("Nenhuma imagem válida (imagem_base64 ou caminho_imagem) foi fornecida.")


def _codificar_pil_para_data_url(imagem: Any) -> str:
    """
    Codifica uma PIL.Image RGB ou grade retornada pelo motor em Data URL PNG offline.
    """
    if not (hasattr(imagem, "mode") and hasattr(imagem, "size")):
        from engine.segmentation import converter_grade_float_para_saida
        from PIL import Image  # type: ignore

        altura = len(imagem)
        largura = len(imagem[0]) if altura > 0 else 1
        ref = Image.new("RGB", (largura, altura))
        imagem = converter_grade_float_para_saida(imagem, ref)

    buffer = io.BytesIO()
    salvar_fotografia_pillow(imagem, buffer, formato="PNG")
    cod = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{cod}"


def executar_acao(acao: str, payload: Dict[str, Any]) -> Any:
    """
    Despacha somente ações explicitamente permitidas para os módulos Python reais.
    """
    central = CentralPersonalizacao(RAIZ_PROJETO)
    backups = GerenciadorBackups(RAIZ_PROJETO)
    criador = CriadorFuncoes(RAIZ_PROJETO)
    motores = GerenciadorMotores(RAIZ_PROJETO)
    historico = GerenciadorHistorico(os.path.join(RAIZ_PROJETO, "storage", "history.json"))
    bibliotecas = GerenciadorBibliotecas(RAIZ_PROJETO)

    if acao == "detectar_visao_local":
        try:
            img = _decodificar_imagem_entrada(payload)
        except RuntimeError as erro_pil:
            if "Pillow" in str(erro_pil) or "PIL" in str(erro_pil):
                return detectar_anatomia_local(
                    None,
                    incluir_segmentacao_corporal=bool(payload.get("incluir_segmentacao", True)),
                )
            raise
        return detectar_anatomia_local(
            img,
            incluir_segmentacao_corporal=bool(payload.get("incluir_segmentacao", True)),
        )

    if acao == "selecionar_corpo_automatico":
        entrada_img, hash_calc, tmp_path = _resolver_entrada_selecao(payload)
        try:
            cfg = dict(payload.get("config") or {})
            cfg.setdefault("raiz_projeto", RAIZ_PROJETO)
            if payload.get("perfil_cpu_id") or payload.get("perfil_cpu"):
                cfg["perfil_cpu_id"] = payload.get("perfil_cpu_id") or payload.get("perfil_cpu")
            if payload.get("postura_dica"):
                cfg["postura_dica"] = payload["postura_dica"]
            res = selecionar_corpo_automatico(entrada_img, cfg)
            saida = res.to_dict(incluir_matrizes=bool(payload.get("incluir_matrizes", False)))
            saida["hash_foto"] = hash_calc
            return saida
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    if acao == "carregar_selecao_foto":
        hash_foto = str(payload.get("hash_foto", ""))
        return carregar_selecao_foto(hash_foto, raiz_projeto=RAIZ_PROJETO)

    if acao == "salvar_mascara_corpo_manual":
        hash_foto = str(payload.get("hash_foto", ""))
        poligono = payload.get("contorno_poligono") or []
        val = validar_poligono_selecao(poligono)
        if not val["valido"]:
            raise ValueError(" ".join(val["motivos"]))
        suavizacao = max(0, min(12, int(payload.get("suavizacao_borda_px", 3))))
        juntas = payload.get("articulacoes") or []
        partes_resumo = payload.get("partes_resumo") or {}

        res_orig = payload.get("resolucao_original") or [1080, 1440]
        w_res = max(1, int(res_orig[0])) if len(res_orig) >= 2 else 1080
        h_res = max(1, int(res_orig[1])) if len(res_orig) >= 2 else 1440
        ger_sel = GerenciadorSelecaoCorpo(poligono, suavizacao_borda_px=suavizacao)
        ger_masc = GerenciadorMascaras(w_res, h_res)
        ger_art = GerenciadorArticulacoes()
        sync = ger_sel.sincronizar_com_gerenciadores(
            gerenciador_mascaras=ger_masc,
            gerenciador_articulacoes=ger_art,
            juntas_atualizadas=juntas,
            partes_resumo=partes_resumo,
        )

        # Recalcula atribuição pixel -> osso quando houver dimensões compatíveis
        if payload.get("recalcular_partes") and juntas:
            lado_calc = 128
            escala = lado_calc / float(max(w_res, h_res))
            w_c = max(16, int(round(w_res * escala)))
            h_c = max(16, int(round(h_res * escala)))
            mask_c = rasterizar_poligono_para_mascara(poligono, w_c, h_c, suavizacao_borda_px=suavizacao)
            res_g = atribuir_pixels_a_ossos(mask_c, juntas, w_c, h_c)
            partes_resumo = res_g.get("partes_resumo") or partes_resumo

        salvo = salvar_selecao_foto(
            hash_foto,
            {
                "resolucao_original": [w_res, h_res],
                "suavizacao_borda_px": suavizacao,
                "contorno_poligono": poligono,
                "articulacoes": juntas,
                "ossos_ativos": sync["ossos_ativos"],
                "vista_costas": bool(payload.get("vista_costas", False)),
                "partes_resumo": partes_resumo,
                "partes_tracos": payload.get("partes_tracos") or [],
                "origem": str(payload.get("origem", "manual")),
                "confianca_selecao": float(payload.get("confianca_selecao", 1.0)),
            },
            raiz_projeto=RAIZ_PROJETO,
        )
        return {
            **salvo,
            "validacao": val,
            "sincronizacao": {
                "ossos_ativos": sync["ossos_ativos"],
                "articulacoes_ativas": len(sync["articulacoes_motor"]),
            },
        }

    if acao == "refinar_regiao_grabcut":
        entrada_img, _, tmp_path = _resolver_entrada_selecao(payload)
        try:
            rgb_orig, w_orig, h_orig, _ = _abrir_rgb_uint8_original(entrada_img)
            # Trabalha em lado máximo 256 para resposta rápida interativa
            h_trab = len(rgb_orig) if isinstance(rgb_orig, list) else int(rgb_orig.shape[0])
            w_trab = (len(rgb_orig[0]) if h_trab > 0 else 1) if isinstance(rgb_orig, list) else int(rgb_orig.shape[1])
            poligono = payload.get("contorno_poligono") or []
            if poligono and len(poligono) >= 3:
                mask_atual = rasterizar_poligono_para_mascara(poligono, w_trab, h_trab, suavizacao_borda_px=0)
            else:
                mask_atual = [[0.0] * w_trab for _ in range(h_trab)]
            tracos = payload.get("tracos") or []
            res_ref = refinar_regiao_grabcut(rgb_orig, mask_atual, tracos, iteracoes=int(payload.get("iteracoes", 4)))
            res_limp = _limpar_e_extrair_contorno(res_ref["mascara_refinada"])
            return {
                "contorno_poligono": res_limp["contorno_norm"],
                "caixa_norm": res_limp["caixa_norm"],
                "regiao_caixa": res_ref.get("regiao_caixa"),
                "metodo": res_ref.get("metodo"),
                "tracos_aplicados": res_ref.get("tracos_aplicados", 0),
                "resolucao_original": [w_orig, h_orig],
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    if acao == "detectar_esqueleto_fusao":
        entrada_img, hash_calc, tmp_path = _resolver_entrada_selecao(payload)
        try:
            rgb_orig, _, _, _ = _abrir_rgb_uint8_original(entrada_img)
            res_f = executar_camada_f_esqueleto(
                rgb_orig,
                perfil_cpu_id=str(payload.get("perfil_cpu_id", "equilibrado_cpu")),
                postura_dica=payload.get("postura_dica"),
                raiz_projeto=RAIZ_PROJETO,
            )
            return {
                "hash_foto": hash_calc,
                "juntas": res_f["juntas"],
                "ossos_ativos": res_f["ossos_ativos"],
                "vista_costas": res_f["vista_costas"],
                "postura_sugerida": res_f["postura_sugerida"],
                "executou_mediapipe": res_f["executou_mediapipe"],
                "executou_movenet": res_f["executou_movenet"],
                "motivo_mediapipe": res_f["motivo_mediapipe"],
                "motivo_movenet": res_f["motivo_movenet"],
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    if acao == "salvar_juntas_manuais":
        hash_foto = str(payload.get("hash_foto", ""))
        juntas = payload.get("articulacoes") or []
        juntas_mapa = {
            str(j["id_ponto"]): {
                **j,
                "visivel": bool(j.get("visivel", not j.get("excluido", False))),
                "excluido": not bool(j.get("visivel", not j.get("excluido", False))),
            }
            for j in juntas
            if isinstance(j, dict) and j.get("id_ponto")
        }
        ossos_ativos = _derivar_ossos_oficiais_ativos(juntas_mapa)
        existente = carregar_selecao_foto(hash_foto, raiz_projeto=RAIZ_PROJETO)
        base = existente.get("selecao") or {}
        salvo = salvar_selecao_foto(
            hash_foto,
            {
                **base,
                "articulacoes": list(juntas_mapa.values()),
                "ossos_ativos": ossos_ativos,
                "vista_costas": bool(payload.get("vista_costas", base.get("vista_costas", False))),
                "origem": "manual_juntas",
            },
            raiz_projeto=RAIZ_PROJETO,
        )
        return {**salvo, "ossos_ativos": ossos_ativos}

    if acao == "testar_selecao_corpo":
        caminho_teste = payload.get("caminho_imagem") or "src/assets/images/sample_frontal_person_1796297154176.jpg"
        entrada_img, hash_calc, tmp_path = _resolver_entrada_selecao({"caminho_imagem": caminho_teste})
        try:
            res = selecionar_corpo_automatico(entrada_img, {"perfil_cpu_id": str(payload.get("perfil_cpu_id", "equilibrado_cpu")), "raiz_projeto": RAIZ_PROJETO})
            return {
                "ok": res.sucesso,
                "aprovado": bool(res.sucesso),
                "hash_foto": hash_calc,
                "confianca_selecao": res.confianca_selecao,
                "total_pontos_contorno": len(res.contorno_poligono),
                "total_ossos_ativos": len(res.ossos_ativos),
                "partes_detectadas": list(res.partes_resumo.keys()),
                "relatorio": res.relatorio,
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    if acao == "processar_imagem_python":
        img = _decodificar_imagem_entrada(payload)
        source_age = payload.get("source_age")
        if source_age is not None:
            source_age = int(source_age)
        target_age = int(payload["target_age"])
        masks = payload.get("masks") or []
        joints = payload.get("joints") or []
        options = dict(payload.get("options") or {})

        res = generate_age_image(
            photo=img,
            source_age=source_age,
            target_age=target_age,
            masks=masks,
            joints=joints,
            options=options,
        )
        data_url = _codificar_pil_para_data_url(res["imagem"]) if res.get("sucesso") and res.get("imagem") is not None else None
        return {
            "sucesso": bool(res.get("sucesso")),
            "dataUrl": data_url,
            "relatorio_tecnico": res.get("relatorio_tecnico", {}),
            "relatorio_erro": res.get("relatorio_erro", {}),
        }

    if acao == "listar_arquivos":
        return central.listar_arquivos_reais()

    if acao == "catalogo_funcional":
        return central.listar_catalogo_funcional()

    if acao == "detalhe_funcao_catalogo":
        return central.obter_detalhe_funcao_catalogo(str(payload["id"]))

    if acao == "salvar_funcao_catalogo":
        return central.salvar_funcao_catalogo(
            item_id=str(payload["id"]),
            novo_codigo=str(payload.get("codigo", "")),
            modo=str(payload.get("modo", "funcao")),
            motivo=str(payload.get("motivo", "Edição via Central de Personalização")),
        )

    if acao == "reiniciar_aplicativo":
        return central.reiniciar_aplicativo_completo()

    if acao == "inspecionar_arquivo":
        return central.inspecionar_arquivo_detalhado(
            payload["caminho"],
            payload.get("codigo"),
        )

    if acao == "substituir_funcao":
        return central.substituir_funcao_codigo(
            payload["caminho"],
            payload["nome_funcao"],
            payload["novo_codigo_funcao"],
            payload.get("codigo_base"),
        )

    if acao == "testar_motor":
        return central.testar_motor_completo(
            payload.get("codigo_age_model"),
            payload.get("codigo_age_engine"),
        )

    if acao == "aplicar_motor":
        return central.aplicar_motor_completo(
            payload.get("codigo_age_model"),
            payload.get("codigo_age_engine"),
            payload.get("motivo", "Edição via Editor do Motor de Geração"),
        )

    if acao == "status_motor":
        return central.reiniciar_e_confirmar_motor()

    if acao == "listar_versoes_motor":
        return central.listar_versoes_motor()

    if acao == "ler_versao_motor":
        return central.ler_arquivos_versao_motor(payload["versao_id"])

    if acao == "comparar_motor":
        return central.comparar_codigos_motor(
            payload["codigo_anterior"],
            payload["codigo_novo"],
            payload.get("rotulo_anterior", "Versão anterior"),
            payload.get("rotulo_novo", "Edição nova"),
        )

    if acao == "restaurar_versao_motor":
        return central.restaurar_versao_motor(payload["versao_id"])

    if acao == "restaurar_motor_original":
        return central.restaurar_motor_original()

    if acao == "reiniciar_motor":
        return central.reiniciar_e_confirmar_motor()

    if acao == "testar_codigo":
        return central.testar_codigo(payload["caminho"], payload["codigo"])

    if acao == "aplicar_codigo":
        return central.aplicar_alteracao(
            payload["caminho"],
            payload["codigo"],
            payload.get("motivo", "Alteração via Central de Personalização"),
        )

    if acao == "salvar_nova_versao_arquivo":
        return central.salvar_como_nova_versao_arquivo(
            payload["caminho"],
            payload["codigo"],
            payload.get("titulo", "Nova versão personalizada"),
        )

    if acao == "aplicar_juntos":
        return central.aplicar_codigo_e_interface_juntos(
            payload["caminho_funcional"],
            payload["codigo_funcional"],
            payload["caminho_interface"],
            payload["codigo_interface"],
        )

    if acao == "executar_testes":
        return central.executar_suite_testes()

    if acao == "listar_motores":
        return motores.carregar_config()

    if acao == "salvar_motor":
        return motores.salvar_motor(
            payload["motor_id"],
            payload.get("habilitado"),
            payload.get("parametros"),
        )

    if acao == "salvar_perfil_cpu":
        return motores.salvar_perfil_cpu(
            perfil_id=str(payload.get("perfil_id", "equilibrado_cpu")),
            max_lado_trabalho_px=payload.get("max_lado_trabalho_px"),
            tamanho_bloco_px=payload.get("tamanho_bloco_px"),
            num_threads_cpu=payload.get("num_threads_cpu"),
            liberar_buffers_intermediarios=payload.get("liberar_buffers_intermediarios"),
        )

    if acao == "testar_otimizacao_cpu":
        return motores.testar_otimizacao_cpu(payload.get("perfil_id"))

    if acao == "testar_modulo":
        return motores.testar_modulo(payload["motor_id"])

    if acao == "listar_funcoes":
        return criador.listar_funcoes_criadas()

    if acao == "testar_funcao":
        return criador.testar_nova_funcao(
            payload["nome"],
            payload["codigo_funcional"],
            payload.get("codigo_interface", ""),
            payload.get("dependencias", []),
        )

    if acao == "aplicar_funcao":
        return criador.aplicar_nova_funcao(
            payload["nome"],
            payload.get("descricao", ""),
            payload["codigo_funcional"],
            payload.get("codigo_interface", ""),
            payload.get("area_destino", "estudio"),
            payload.get("dependencias", []),
        )

    if acao == "listar_backups":
        return backups.listar_backups(payload.get("categoria"))

    if acao == "criar_backup":
        return backups.criar_backup(
            payload.get("categoria", "completo"),
            payload.get("motivo", "Backup manual pelo usuário"),
            payload.get("arquivos"),
            "manual",
            bool(payload.get("marcar_estavel", False)),
        )

    if acao == "restaurar_backup":
        return backups.restaurar_backup(
            payload["backup_id"],
            payload.get("caminho_arquivo_unico"),
        )

    if acao == "recuperar_estavel":
        return backups.recuperar_ultima_versao_estavel(
            payload.get("motivo", "Recuperação manual acionada pelo usuário")
        )

    if acao == "consultar_bibliotecas":
        return bibliotecas.consultar_bibliotecas()

    if acao == "listar_historico":
        return historico.listar_configuracoes()

    if acao == "salvar_historico":
        return historico.salvar_configuracao(
            titulo=payload["titulo"],
            idade_utilizada=int(payload["idade_utilizada"]),
            idade_referencia=payload.get("idade_referencia"),
            postura=payload.get("postura", "frente"),
            parametros=payload.get("parametros", {}),
            mascaras=payload.get("mascaras", []),
            articulacoes=payload.get("articulacoes", []),
            opcoes=payload.get("opcoes", {}),
            relatorio_tecnico=payload.get("relatorio_tecnico", {}),
            processamento_concluido_com_sucesso=bool(payload.get("sucesso", False)),
            versao_origem_id=payload.get("versao_origem_id"),
        )

    if acao == "restaurar_perfil_idade":
        return restaurar_perfil_original(
            int(payload["idade"]),
            os.path.join(RAIZ_PROJETO, "models", "age_profiles.json"),
        )

    if acao == "gerar_zip":
        caminho = gerar_pacote_completo_zip(RAIZ_PROJETO)
        return {"caminho_zip": caminho}

    raise ValueError(f"Ação não reconhecida: {acao}")


if __name__ == "__main__":
    bruto = sys.stdin.read()
    requisicao = json.loads(bruto) if bruto.strip() else {}
    acao_req = str(requisicao.get("acao", ""))
    payload_req = requisicao.get("payload", {})
    try:
        resultado = executar_acao(acao_req, payload_req)
        print(json.dumps({"ok": True, "dados": resultado}, ensure_ascii=False))
    except Exception as erro:
        print(json.dumps({"ok": False, "erro": str(erro)}, ensure_ascii=False))
        sys.exit(1)
