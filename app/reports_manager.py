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
        f"Pico de memória RAM (tracemalloc): {relatorio_tecnico.get('pico_memoria_kb', '-')} KB",
    ]
    perfil_cpu = relatorio_tecnico.get("perfil_cpu_aplicado")
    otim_cpu = relatorio_tecnico.get("otimizacao_cpu")
    if isinstance(perfil_cpu, dict) or isinstance(otim_cpu, dict):
        p_id = (perfil_cpu or {}).get("id", "equilibrado_cpu")
        p_nome = (perfil_cpu or {}).get("nome", p_id)
        blocos = (otim_cpu or {}).get("blocos_processados", "-")
        bloco_px = (otim_cpu or {}).get("tamanho_bloco_px", (perfil_cpu or {}).get("tamanho_bloco_px", "-"))
        threads = (otim_cpu or {}).get("threads_configuradas", (perfil_cpu or {}).get("num_threads_cpu", "-"))
        redim_trab = (otim_cpu or {}).get("foi_redimensionada_trabalho", False)
        buffers = (otim_cpu or {}).get("buffers_liberados_total", 0)
        linhas.append(
            f"Otimização CPU Android: perfil={p_id} ({p_nome}) | blocos={blocos} ({bloco_px}px) | "
            f"threads={threads} | redimensionamento_adaptativo={redim_trab} | buffers_liberados={buffers}"
        )

    linhas.extend([
        f"Bibliotecas utilizadas: {', '.join(relatorio_tecnico.get('bibliotecas_utilizadas', []))}",
        f"Versões efetivas: {json.dumps(relatorio_tecnico.get('versoes_efetivas', {}), ensure_ascii=False)}",
        f"Arquivos executados: {', '.join(relatorio_tecnico.get('arquivos_executados', []))}",
        f"Funções executadas: {', '.join(relatorio_tecnico.get('funcoes_executadas', []))}",
        f"Máscaras utilizadas: {', '.join(relatorio_tecnico.get('mascaras_utilizadas', [])) or 'Nenhuma'}",
        f"Articulações utilizadas: {', '.join(relatorio_tecnico.get('articulacoes_utilizadas', [])) or 'Nenhuma'}",
        "Operações geométricas realizadas:",
    ])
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
        dims = aval.get("pontuacao_dimensoes") if isinstance(aval.get("pontuacao_dimensoes"), dict) else {}
        malha = aval.get("integridade_malha") if isinstance(aval.get("integridade_malha"), dict) else {}
        linhas.extend(
            [
                "Avaliação automática de qualidade (CPU - 4 Dimensões):",
                f"  - Pontuação geral: {aval.get('pontuacao_geral', '-')} / 100 ({aval.get('classificacao', '-')})",
                (
                    f"  - Dimensões: detecção={dims.get('confianca_deteccao', '-')}/100 | "
                    f"segmentação={dims.get('qualidade_segmentacao', '-')}/100 | "
                    f"transformação={dims.get('qualidade_transformacao', '-')}/100 | "
                    f"identidade={dims.get('preservacao_identidade', '-')}/100"
                ),
                (
                    f"  - Integridade da malha: dobras_jacobiano={malha.get('dobras_jacobiano_negativo', 0)} | "
                    f"jacobiano_min={malha.get('jacobiano_minimo', 1.0)} | "
                    f"contornos={malha.get('continuidade_contornos', '-')} | "
                    f"articular={malha.get('consistencia_articular', '-')} | "
                    f"vazamento_fora_mascara={malha.get('vazamento_fora_mascara_px', 0)} px"
                ),
                f"  - Preservação de poros/textura: {aval.get('preservacao_textura_poros', '-')}",
                f"  - Preservação estrutural de identidade: {aval.get('preservacao_identidade_estrutural', '-')}",
                f"  - Suavidade nas bordas das máscaras: {aval.get('suavidade_transicoes', '-')}",
                f"  - Consistência de iluminação: {aval.get('consistencia_iluminacao', '-')}",
                f"  - Pixels bloqueados alterados: {aval.get('pixels_bloqueados_alterados', 0)}",
            ]
        )
        if aval.get("alerta_qualidade_baixa"):
            motivos = "; ".join(aval.get("motivos_alerta_qualidade") or []) or "Abaixo do limiar"
            linhas.append(f"  - ALERTA DE QUALIDADE BAIXA: {motivos}")

    fac_res = relatorio_tecnico.get("transformacao_facial_resumo")
    if isinstance(fac_res, dict):
        zonas_str = ", ".join(fac_res.get("zonas_processadas") or []) or "Nenhuma"
        linhas.append(
            f"Transformação facial (Etapa 2): direção={fac_res.get('direcao_etaria', '-')} | "
            f"âncoras={fac_res.get('fonte_ancoras', '-')} | zonas=[{zonas_str}] | "
            f"px_fotométricos={fac_res.get('pixels_processados', 0)} | "
            f"px_deformados_idw={fac_res.get('pixels_deformados', 0)}"
        )

    corp_res = relatorio_tecnico.get("transformacao_corporal_resumo")
    if isinstance(corp_res, dict):
        ossos_str = ", ".join(
            f"{o.get('regiao', '?')}({o.get('angulo_graus', '-')}°)"
            for o in (corp_res.get("ossos_ativos") or [])[:6]
            if isinstance(o, dict)
        ) or "Nenhum"
        linhas.append(
            f"Transformação corporal articulada (Etapa 3): fonte={corp_res.get('fonte_esqueleto', '-')} | "
            f"ossos_reais={corp_res.get('total_ossos_reais', 0)} | "
            f"protecao_fundo={corp_res.get('protecao_fundo_ativa', False)} "
            f"({corp_res.get('pixels_fundo_protegidos', 0)} px) | ossos_ativos=[{ossos_str}]"
        )

    pele_res = relatorio_tecnico.get("pele_multiescala_resumo")
    if isinstance(pele_res, dict):
        linhas.append(
            f"Pele multiescala (Etapa 4): executado={pele_res.get('executado')} | "
            f"px={pele_res.get('pixels_processados', 0)} | macro_lab_ycbcr={pele_res.get('harmonizacao_macro_px', 0)} px | "
            f"poros_preservados={pele_res.get('poros_preservados', True)}"
        )

    cab_res = relatorio_tecnico.get("cabelo_direcional_resumo")
    if isinstance(cab_res, dict):
        linhas.append(
            f"Cabelo direcional (Etapa 4): executado={cab_res.get('executado')} | "
            f"px={cab_res.get('pixels_processados', 0)} | "
            f"coerencia_tensor={cab_res.get('coerencia_direcional_media', 0.0)} | "
            f"angulo={cab_res.get('angulo_dominante_graus', 0.0)}°"
        )

    det_res = relatorio_tecnico.get("detalhes_multiescala_resumo")
    if isinstance(det_res, dict):
        linhas.append(
            f"Detalhes multiescala (Etapa 4): executado={det_res.get('executado')} | "
            f"escalas={det_res.get('escalas_aplicadas', [])} | "
            f"regioes={det_res.get('regioes_reconstruidas', [])}"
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
