# ==============================================================================
# Nome do arquivo: bridge_cli.py
# Caminho: /app/bridge_cli.py
# Finalidade: Ponte segura em linha de comando (sem shell) entre o servidor
#             local da interface web e os módulos Python reais do projeto
#             (Central de Personalização, Criador de Funções, Backups,
#             Bibliotecas, Perfis por Idade, Histórico e Exportação ZIP).
# O que ele controla: Leitura de comando JSON via stdin e retorno JSON em stdout.
# Quais partes utilizam: server.ts (rotas /api/*).
# Quais arquivos chama:
#   - app/customization_center.py
#   - app/function_creator.py
#   - app/backup_manager.py
#   - app/library_manager.py
#   - app/history_manager.py
#   - app/zip_exporter.py
#   - models/age_profiles_generator.py
# Bibliotecas utilizadas: json, os, sys, typing.
# ==============================================================================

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
from models.age_profiles_generator import restaurar_perfil_original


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

    if acao == "listar_arquivos":
        return central.listar_arquivos_reais()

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
