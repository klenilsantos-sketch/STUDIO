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

from app.backup_manager import GerenciadorBackups
from app.customization_center import CentralPersonalizacao
from app.engines_manager import GerenciadorMotores
from app.function_creator import CriadorFuncoes
from app.history_manager import GerenciadorHistorico
from app.library_manager import GerenciadorBibliotecas
from app.zip_exporter import gerar_pacote_completo_zip
from engine.age_engine import generate_age_image
from engine.age_model import abrir_fotografia_pillow, salvar_fotografia_pillow
from engine.vision_mediapipe import detectar_anatomia_local
from models.age_profiles_generator import restaurar_perfil_original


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
