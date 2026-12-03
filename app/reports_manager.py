# ==============================================================================
# Nome do arquivo: reports_manager.py
# Caminho: /app/reports_manager.py
# Finalidade: Formatar e organizar o Relatório de Erros e o Relatório Técnico
#             Completo produzidos pelo motor após cada processamento.
# O que ele controla: Formatação legível para tela e texto pronto para cópia.
# Quais partes do aplicativo utilizam: app/ui_principal.py, app/history_manager.py.
# Quais arquivos ele chama: Nenhum (apenas biblioteca padrão json e typing).
# Bibliotecas utilizadas: json, typing.
# ==============================================================================

import json
from typing import Any, Dict


def formatar_relatorio_erro_texto(relatorio_erro: Dict[str, Any]) -> str:
    """
    Nome e finalidade: formatar_relatorio_erro_texto — Converte o dicionário
    de erro em texto estruturado para exibição e cópia pelo usuário.
    """
    if not relatorio_erro or not relatorio_erro.get("ocorreu_erro", False):
        return (
            "RELATÓRIO DE ERROS — STUDIO ANDROID CPU\n"
            "Estado: Processamento concluído sem erros detectados."
        )

    linhas = [
        "RELATÓRIO DE ERROS — STUDIO ANDROID CPU",
        f"Nome do erro: {relatorio_erro.get('nome_erro', 'Desconhecido')}",
        f"Tipo do erro: {relatorio_erro.get('tipo_erro', 'Desconhecido')}",
        f"Arquivo envolvido: {relatorio_erro.get('arquivo_envolvido', '-')}",
        f"Função envolvida: {relatorio_erro.get('funcao_envolvida', '-')}",
        f"Etapa do processamento: {relatorio_erro.get('etapa_processamento', '-')}",
        f"Momento em que ocorreu: {relatorio_erro.get('momento_ocorrencia', '-')}",
        f"Causa identificada: {relatorio_erro.get('causa_identificada', '-')}",
        f"Possível solução: {relatorio_erro.get('possivel_solucao', '-')}",
        "Detalhes técnicos:",
        str(relatorio_erro.get("detalhes_tecnicos", "")),
    ]
    return "\n".join(linhas)


def formatar_relatorio_tecnico_texto(relatorio_tecnico: Dict[str, Any]) -> str:
    """
    Nome e finalidade: formatar_relatorio_tecnico_texto — Gera o texto integral
    do Relatório Técnico Completo contendo exclusivamente operações executadas.
    """
    if not relatorio_tecnico:
        return "Nenhum processamento foi executado ainda."

    linhas = [
        "RELATÓRIO TÉCNICO COMPLETO — STUDIO ANDROID CPU",
        f"Versão do motor: {relatorio_tecnico.get('versao_motor', '1.1.0')}",
        f"Idade selecionada: {relatorio_tecnico.get('idade_selecionada', '-')} ano(s)",
        f"Idade de referência: {relatorio_tecnico.get('idade_referencia', 'Não informada')}",
        f"Direção etária: {relatorio_tecnico.get('direcao_etaria', '-')}",
        f"Resolução original: {relatorio_tecnico.get('resolucao_original', '-')}",
        f"Resolução final: {relatorio_tecnico.get('resolucao_final', '-')}",
        f"Tempo de processamento: {relatorio_tecnico.get('tempo_processamento_ms', 0)} ms",
        f"Bibliotecas utilizadas: {', '.join(relatorio_tecnico.get('bibliotecas_utilizadas', []))}",
        f"Versões efetivas: {json.dumps(relatorio_tecnico.get('versoes_efetivas', {}), ensure_ascii=False)}",
        f"Arquivos executados: {', '.join(relatorio_tecnico.get('arquivos_executados', []))}",
        f"Funções executadas: {', '.join(relatorio_tecnico.get('funcoes_executadas', []))}",
        f"Máscaras utilizadas: {', '.join(relatorio_tecnico.get('mascaras_utilizadas', [])) or 'Nenhuma'}",
        f"Articulações utilizadas: {', '.join(relatorio_tecnico.get('articulacoes_utilizadas', [])) or 'Nenhuma'}",
        "Operações geométricas realizadas:",
    ]
    for op in relatorio_tecnico.get("operacoes_geometricas_realizadas", []):
        linhas.append(f"  - {op}")

    linhas.append("Redimensionamentos realizados:")
    for red in relatorio_tecnico.get("redimensionamentos_realizados", []):
        linhas.append(f"  - {json.dumps(red, ensure_ascii=False)}")

    linhas.append("Interpolações realizadas:")
    for interp in relatorio_tecnico.get("interpolacoes_realizadas", []):
        linhas.append(f"  - {interp}")

    aval = relatorio_tecnico.get("avaliacao_qualidade")
    if isinstance(aval, dict):
        linhas.extend(
            [
                "Avaliação automática de qualidade (CPU):",
                f"  - Pontuação geral: {aval.get('pontuacao_geral', '-')} / 100 ({aval.get('classificacao', '-')})",
                f"  - Preservação de poros/textura: {aval.get('preservacao_textura_poros', '-')}",
                f"  - Preservação estrutural de identidade: {aval.get('preservacao_identidade_estrutural', '-')}",
                f"  - Suavidade nas bordas das máscaras: {aval.get('suavidade_transicoes', '-')}",
                f"  - Consistência de iluminação: {aval.get('consistencia_iluminacao', '-')}",
                f"  - Pixels bloqueados alterados: {aval.get('pixels_bloqueados_alterados', 0)}",
            ]
        )

    mp_res = relatorio_tecnico.get("mediapipe_resumo")
    if isinstance(mp_res, dict):
        ausentes_ids = [
            str(r.get("id_regiao", ""))
            for r in mp_res.get("regioes_nao_identificadas", [])
            if isinstance(r, dict)
        ]
        modelos_usados = mp_res.get("modelos_utilizados") or []
        linhas.extend(
            [
                "Detecção anatômica local (MediaPipe offline):",
                (
                    f"  - Detectado: {mp_res.get('detectado')} | Pessoas: {mp_res.get('pessoas_detectadas_count', 1)} | "
                    f"Método: {mp_res.get('metodo_principal', 'holistic')} | "
                    f"Confiança: {round(float(mp_res.get('confianca_media', 0.0)) * 100, 1)}% | "
                    f"Pose={mp_res.get('pose_detectada')} ({mp_res.get('articulacoes_identificadas_count', 0)}/19 pts), "
                    f"FaceMesh={mp_res.get('face_landmarks_count', 0)} pts, Mãos={mp_res.get('maos_detectadas', 0)}, "
                    f"Postura={mp_res.get('subpostura_detalhada') or mp_res.get('postura_sugerida')}, Enquadramento={mp_res.get('enquadramento', '-')}"
                ),
                f"  - Modelos locais .tflite utilizados: {', '.join(modelos_usados) if modelos_usados else 'Nenhum'}",
                f"  - Alimentação automática ao motor: {'Sim' if mp_res.get('alimentacao_automatica_motor') else 'Manual/Híbrida'}",
                f"  - Regiões não identificadas: {', '.join(ausentes_ids) if ausentes_ids else 'Nenhuma'}",
            ]
        )

    linhas.append("Sequência de processamento:")
    for idx, seq in enumerate(relatorio_tecnico.get("sequencia_processamento", []), start=1):
        linhas.append(f"  {idx}. {seq}")

    return "\n".join(linhas)
