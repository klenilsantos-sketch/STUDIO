import React, { useState } from 'react';
import { Check, Copy } from 'lucide-react';
import type { ErrorReport, TechnicalReport } from '../types/studio';

interface ReportsPanelProps {
  technicalReport: TechnicalReport | null;
  errorReport: ErrorReport | null;
}

export const ReportsPanel: React.FC<ReportsPanelProps> = ({
  technicalReport,
  errorReport,
}) => {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const copyText = async (key: string, text: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1800);
  };

  const buildErrorText = () => {
    if (!errorReport || !errorReport.ocorreu_erro) {
      return `RELATÓRIO DE ERROS — STUDIO ANDROID CPU\nEstado: ${
        errorReport?.mensagem || 'Nenhum processamento executado ainda.'
      }`;
    }
    return [
      'RELATÓRIO DE ERROS — STUDIO ANDROID CPU',
      `Nome do erro: ${errorReport.nome_erro}`,
      `Tipo do erro: ${errorReport.tipo_erro}`,
      `Arquivo envolvido: ${errorReport.arquivo_envolvido}`,
      `Função envolvida: ${errorReport.funcao_envolvida}`,
      `Etapa do processamento: ${errorReport.etapa_processamento}`,
      `Momento em que ocorreu: ${errorReport.momento_ocorrencia}`,
      `Causa identificada: ${errorReport.causa_identificada}`,
      `Possível solução: ${errorReport.possivel_solucao}`,
      'Detalhes técnicos:',
      errorReport.detalhes_tecnicos || '',
    ].join('\n');
  };

  const buildTechnicalText = () => {
    if (!technicalReport) return 'Nenhum processamento realizado ainda.';
    return JSON.stringify(technicalReport, null, 2);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
      {/* ÁREA 1: RELATÓRIO DE ERROS */}
      <section className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 space-y-4">
        <div className="flex items-center justify-between gap-4">
          <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
            Relatório de Erros
          </h2>
          <button
            type="button"
            onClick={() => copyText('erro', buildErrorText())}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-neutral-200 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800 whitespace-nowrap"
          >
            {copiedKey === 'erro' ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
            Copiar relatório de erro
          </button>
        </div>

        {!errorReport ? (
          <p className="text-sm text-neutral-500 dark:text-slate-400">
            Execute um processamento no Estúdio para visualizar o estado de erros.
          </p>
        ) : !errorReport.ocorreu_erro ? (
          <div className="rounded-lg border border-emerald-200 dark:border-emerald-900/60 bg-emerald-50/70 dark:bg-emerald-950/30 p-4 text-sm text-emerald-800 dark:text-emerald-300">
            {errorReport.mensagem || 'Processamento concluído sem erros detectados.'}
          </div>
        ) : (
          <div className="space-y-2 text-xs">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <div className="p-2.5 rounded-lg bg-red-50 dark:bg-red-950/30 border border-red-200 dark:border-red-900">
                <div className="text-neutral-500 dark:text-slate-400">Nome / Tipo</div>
                <div className="font-mono font-medium text-red-700 dark:text-red-300">
                  {errorReport.nome_erro} ({errorReport.tipo_erro})
                </div>
              </div>
              <div className="p-2.5 rounded-lg bg-neutral-50 dark:bg-slate-800 border border-neutral-200 dark:border-slate-700">
                <div className="text-neutral-500 dark:text-slate-400">Momento</div>
                <div className="font-mono tabular-nums">{errorReport.momento_ocorrencia}</div>
              </div>
              <div className="p-2.5 rounded-lg bg-neutral-50 dark:bg-slate-800 border border-neutral-200 dark:border-slate-700">
                <div className="text-neutral-500 dark:text-slate-400">Arquivo envolvido</div>
                <div className="font-mono">{errorReport.arquivo_envolvido}</div>
              </div>
              <div className="p-2.5 rounded-lg bg-neutral-50 dark:bg-slate-800 border border-neutral-200 dark:border-slate-700">
                <div className="text-neutral-500 dark:text-slate-400">Função / Etapa</div>
                <div className="font-mono">{errorReport.funcao_envolvida} · {errorReport.etapa_processamento}</div>
              </div>
            </div>
            <div className="p-3 rounded-lg bg-neutral-50 dark:bg-slate-800 border border-neutral-200 dark:border-slate-700 space-y-1">
              <div className="font-medium text-neutral-900 dark:text-slate-100">Causa identificada</div>
              <p className="text-neutral-700 dark:text-slate-300">{errorReport.causa_identificada}</p>
              <div className="font-medium text-neutral-900 dark:text-slate-100 pt-2">Possível solução</div>
              <p className="text-neutral-700 dark:text-slate-300">{errorReport.possivel_solucao}</p>
            </div>
            <pre className="p-3 rounded-lg bg-slate-950 text-slate-100 text-[11px] overflow-x-auto">
              {errorReport.detalhes_tecnicos}
            </pre>
          </div>
        )}
      </section>

      {/* ÁREA 2: RELATÓRIO TÉCNICO COMPLETO */}
      <section className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 space-y-4">
        <div className="flex items-center justify-between gap-4">
          <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
            Relatório Técnico Completo
          </h2>
          <button
            type="button"
            disabled={!technicalReport}
            onClick={() => copyText('tecnico', buildTechnicalText())}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-neutral-200 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800 disabled:opacity-40 whitespace-nowrap"
          >
            {copiedKey === 'tecnico' ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
            Copiar relatório completo
          </button>
        </div>

        {!technicalReport ? (
          <p className="text-sm text-neutral-500 dark:text-slate-400">
            Somente operações realmente executadas pela CPU aparecerão aqui após gerar uma imagem.
          </p>
        ) : (
          <div className="space-y-4 text-xs">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <div className="p-2.5 rounded-lg border border-neutral-200 dark:border-slate-800">
                <div className="text-neutral-500 dark:text-slate-400">Idade selecionada</div>
                <div className="font-mono font-semibold tabular-nums">{technicalReport.idade_selecionada} anos</div>
              </div>
              <div className="p-2.5 rounded-lg border border-neutral-200 dark:border-slate-800">
                <div className="text-neutral-500 dark:text-slate-400">Resolução orig. → final</div>
                <div className="font-mono font-semibold tabular-nums">
                  {technicalReport.resolucao_original.join('×')} → {technicalReport.resolucao_final.join('×')}
                </div>
              </div>
              <div className="p-2.5 rounded-lg border border-neutral-200 dark:border-slate-800">
                <div className="text-neutral-500 dark:text-slate-400">Tempo de CPU</div>
                <div className="font-mono font-semibold tabular-nums">{technicalReport.tempo_processamento_ms} ms</div>
              </div>
              <div className="p-2.5 rounded-lg border border-neutral-200 dark:border-slate-800">
                <div className="text-neutral-500 dark:text-slate-400">Memória estimada / pico</div>
                <div className="font-mono font-semibold tabular-nums">
                  {technicalReport.pico_memoria_kb != null ? `${technicalReport.pico_memoria_kb} KB` : '—'}
                </div>
              </div>
            </div>

            <div className="space-y-2 border-t border-neutral-100 dark:border-slate-800 pt-3">
              <div>
                <span className="font-medium text-neutral-800 dark:text-slate-200">Versão do motor: </span>
                <span className="font-mono text-neutral-600 dark:text-slate-400">
                  {technicalReport.versao_motor || '2.0.0'}
                </span>
              </div>
              <div>
                <span className="font-medium text-neutral-800 dark:text-slate-200">Motores realmente executados: </span>
                <span className="font-mono text-neutral-600 dark:text-slate-400">
                  {technicalReport.motores_executados && technicalReport.motores_executados.length > 0
                    ? technicalReport.motores_executados.join(', ')
                    : 'Nenhum módulo de transformação aplicado'}
                </span>
              </div>
              {technicalReport.perfil_cpu_aplicado && (
                <div>
                  <span className="font-medium text-neutral-800 dark:text-slate-200">Perfil CPU Android / Blocos: </span>
                  <span className="font-mono text-neutral-600 dark:text-slate-400">
                    {technicalReport.perfil_cpu_aplicado.nome} ({technicalReport.perfil_cpu_aplicado.id}) ·{' '}
                    teto={technicalReport.perfil_cpu_aplicado.max_lado_trabalho_px}px ·{' '}
                    blocos={technicalReport.otimizacao_cpu?.blocos_processados ?? '—'} (
                    {technicalReport.otimizacao_cpu?.tamanho_bloco_px ??
                      technicalReport.perfil_cpu_aplicado.tamanho_bloco_px}
                    px) · threads=
                    {technicalReport.otimizacao_cpu?.threads_configuradas ??
                      technicalReport.perfil_cpu_aplicado.num_threads_cpu}
                    {technicalReport.otimizacao_cpu?.foi_redimensionada_trabalho
                      ? ' · redimensionada p/ RAM'
                      : ''}
                  </span>
                </div>
              )}
              <div>
                <span className="font-medium text-neutral-800 dark:text-slate-200">Bibliotecas / Versões: </span>
                <span className="font-mono text-neutral-600 dark:text-slate-400">
                  {JSON.stringify(technicalReport.versoes_efetivas)}
                </span>
              </div>
              <div>
                <span className="font-medium text-neutral-800 dark:text-slate-200">Arquivos executados: </span>
                <span className="font-mono text-neutral-600 dark:text-slate-400">
                  {technicalReport.arquivos_executados.join(', ')}
                </span>
              </div>
              <div>
                <span className="font-medium text-neutral-800 dark:text-slate-200">Funções executadas: </span>
                <span className="font-mono text-neutral-600 dark:text-slate-400">
                  {technicalReport.funcoes_executadas.join(', ')}
                </span>
              </div>
              <div>
                <span className="font-medium text-neutral-800 dark:text-slate-200">Máscaras utilizadas: </span>
                <span className="text-neutral-600 dark:text-slate-400">
                  {technicalReport.mascaras_utilizadas.join(', ') || 'Nenhuma'}
                </span>
              </div>
              <div>
                <span className="font-medium text-neutral-800 dark:text-slate-200">Direção etária: </span>
                <span className="font-mono text-neutral-600 dark:text-slate-400">
                  {technicalReport.direcao_etaria || 'rejuvenescimento'}
                </span>
              </div>
              <div>
                <span className="font-medium text-neutral-800 dark:text-slate-200">Articulações utilizadas: </span>
                <span className="text-neutral-600 dark:text-slate-400">
                  {technicalReport.articulacoes_utilizadas.length} ponto(s)
                </span>
              </div>
              {technicalReport.mediapipe_resumo && (
                <div className="space-y-1">
                  <div>
                    <span className="font-medium text-neutral-800 dark:text-slate-200">Visão local MediaPipe: </span>
                    <span className="font-mono text-neutral-600 dark:text-slate-400">
                      {technicalReport.mediapipe_resumo.detectado
                        ? `Pessoas=${technicalReport.mediapipe_resumo.pessoas_detectadas_count ?? 1}, Método=${technicalReport.mediapipe_resumo.metodo_principal || 'holistic'}, Confiança=${Math.round((technicalReport.mediapipe_resumo.confianca_media || 0) * 100)}%, Articulações=${technicalReport.mediapipe_resumo.articulacoes_identificadas_count ?? '—'}/19, FaceMesh=${technicalReport.mediapipe_resumo.face_landmarks_count} pts, Mãos=${technicalReport.mediapipe_resumo.maos_detectadas}, Postura=${technicalReport.mediapipe_resumo.subpostura_detalhada || technicalReport.mediapipe_resumo.postura_sugerida || '—'}, Enquadramento=${technicalReport.mediapipe_resumo.enquadramento || '—'} (${technicalReport.mediapipe_resumo.tempo_ms} ms)`
                        : `Sem detecção ativa (${technicalReport.mediapipe_resumo.tempo_ms} ms)`}
                    </span>
                  </div>
                  {technicalReport.mediapipe_resumo.modelos_utilizados &&
                    technicalReport.mediapipe_resumo.modelos_utilizados.length > 0 && (
                      <div className="text-[11px] text-neutral-600 dark:text-slate-400 font-mono">
                        Modelos locais .tflite: {technicalReport.mediapipe_resumo.modelos_utilizados.join(', ')}
                      </div>
                    )}
                  {technicalReport.mediapipe_resumo.regioes_ignoradas_por_ausencia &&
                    technicalReport.mediapipe_resumo.regioes_ignoradas_por_ausencia.length > 0 && (
                      <div className="text-[11px] text-amber-700 dark:text-amber-300 font-mono">
                        Regiões ignoradas por ausência de pontos obrigatórios:{' '}
                        {technicalReport.mediapipe_resumo.regioes_ignoradas_por_ausencia.join(', ')}
                      </div>
                    )}
                </div>
              )}
            </div>

            {technicalReport.avaliacao_qualidade && (
              <div
                className={`p-3 rounded-lg border space-y-2.5 ${
                  technicalReport.avaliacao_qualidade.alerta_qualidade_baixa
                    ? 'bg-amber-50/70 dark:bg-amber-950/25 border-amber-300 dark:border-amber-800'
                    : 'bg-emerald-50/60 dark:bg-emerald-950/20 border-emerald-200 dark:border-emerald-900'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span
                    className={`font-semibold ${
                      technicalReport.avaliacao_qualidade.alerta_qualidade_baixa
                        ? 'text-amber-900 dark:text-amber-200'
                        : 'text-emerald-900 dark:text-emerald-200'
                    }`}
                  >
                    Avaliação Objetiva de Qualidade (CPU)
                  </span>
                  <span
                    className={`font-mono font-semibold ${
                      technicalReport.avaliacao_qualidade.alerta_qualidade_baixa
                        ? 'text-amber-800 dark:text-amber-300'
                        : 'text-emerald-800 dark:text-emerald-300'
                    }`}
                  >
                    {technicalReport.avaliacao_qualidade.pontuacao_geral}/100 ·{' '}
                    {technicalReport.avaliacao_qualidade.classificacao}
                  </span>
                </div>

                {technicalReport.avaliacao_qualidade.alerta_qualidade_baixa && (
                  <div className="rounded-md bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-900 p-2.5 text-[11px] text-red-800 dark:text-red-200 space-y-1">
                    <div className="font-semibold">Alerta explícito de qualidade baixa — revisão recomendada</div>
                    {technicalReport.avaliacao_qualidade.motivos_alerta_qualidade &&
                      technicalReport.avaliacao_qualidade.motivos_alerta_qualidade.length > 0 && (
                        <ul className="list-disc pl-4 space-y-0.5">
                          {technicalReport.avaliacao_qualidade.motivos_alerta_qualidade.map((motivo, idx) => (
                            <li key={idx}>{motivo}</li>
                          ))}
                        </ul>
                      )}
                  </div>
                )}

                {technicalReport.avaliacao_qualidade.pontuacao_dimensoes && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
                    <div className="p-2 rounded bg-white/80 dark:bg-slate-900/70 border border-neutral-200/80 dark:border-slate-800">
                      <div className="text-neutral-500 dark:text-slate-400">Confiança Detecção</div>
                      <div className="font-mono font-semibold tabular-nums">
                        {technicalReport.avaliacao_qualidade.pontuacao_dimensoes.confianca_deteccao}/100
                      </div>
                    </div>
                    <div className="p-2 rounded bg-white/80 dark:bg-slate-900/70 border border-neutral-200/80 dark:border-slate-800">
                      <div className="text-neutral-500 dark:text-slate-400">Qualid. Segmentação</div>
                      <div className="font-mono font-semibold tabular-nums">
                        {technicalReport.avaliacao_qualidade.pontuacao_dimensoes.qualidade_segmentacao}/100
                      </div>
                    </div>
                    <div className="p-2 rounded bg-white/80 dark:bg-slate-900/70 border border-neutral-200/80 dark:border-slate-800">
                      <div className="text-neutral-500 dark:text-slate-400">Qualid. Transformação</div>
                      <div className="font-mono font-semibold tabular-nums">
                        {technicalReport.avaliacao_qualidade.pontuacao_dimensoes.qualidade_transformacao}/100
                      </div>
                    </div>
                    <div className="p-2 rounded bg-white/80 dark:bg-slate-900/70 border border-neutral-200/80 dark:border-slate-800">
                      <div className="text-neutral-500 dark:text-slate-400">Preserv. Identidade</div>
                      <div className="font-mono font-semibold tabular-nums">
                        {technicalReport.avaliacao_qualidade.pontuacao_dimensoes.preservacao_identidade}/100
                      </div>
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 font-mono text-[11px]">
                  <div>
                    Poros/Textura: {technicalReport.avaliacao_qualidade.preservacao_textura_poros}
                  </div>
                  <div>
                    Identidade: {technicalReport.avaliacao_qualidade.preservacao_identidade_estrutural}
                  </div>
                  <div>
                    Bordas: {technicalReport.avaliacao_qualidade.suavidade_transicoes}
                  </div>
                  <div>
                    Iluminação: {technicalReport.avaliacao_qualidade.consistencia_iluminacao}
                  </div>
                  {technicalReport.avaliacao_qualidade.ssim_estrutural != null && (
                    <div>
                      SSIM (skimage): {technicalReport.avaliacao_qualidade.ssim_estrutural}
                    </div>
                  )}
                  <div>
                    Bloq. alterados: {technicalReport.avaliacao_qualidade.pixels_bloqueados_alterados} px
                  </div>
                </div>

                {technicalReport.avaliacao_qualidade.integridade_malha && (
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 font-mono text-[11px] pt-1.5 border-t border-neutral-200/70 dark:border-slate-800">
                    <div>
                      Dobras Jacobiano: {technicalReport.avaliacao_qualidade.integridade_malha.dobras_jacobiano_negativo} (J_min={technicalReport.avaliacao_qualidade.integridade_malha.jacobiano_minimo})
                    </div>
                    <div>
                      Cont. Contornos: {technicalReport.avaliacao_qualidade.integridade_malha.continuidade_contornos}
                    </div>
                    <div>
                      Consist. Articular: {technicalReport.avaliacao_qualidade.integridade_malha.consistencia_articular}
                    </div>
                    <div>
                      Vazamento fora máscara: {technicalReport.avaliacao_qualidade.integridade_malha.vazamento_fora_mascara_px} px
                    </div>
                    <div>
                      Nota Malha: {technicalReport.avaliacao_qualidade.integridade_malha.integridade_malha_nota}/100
                    </div>
                  </div>
                )}

                <ul className="list-disc pl-4 space-y-0.5 text-neutral-700 dark:text-slate-300">
                  {technicalReport.avaliacao_qualidade.observacoes_honestas.map((obs, idx) => (
                    <li key={idx}>{obs}</li>
                  ))}
                </ul>
              </div>
            )}

            {technicalReport.limitacoes_informacao && technicalReport.limitacoes_informacao.length > 0 && (
              <div className="p-3 rounded-lg bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-900 space-y-1">
                <div className="font-medium text-amber-900 dark:text-amber-200">
                  Limitações e verificação real de informação
                </div>
                <ul className="list-disc pl-4 space-y-0.5 text-amber-800 dark:text-amber-300">
                  {technicalReport.limitacoes_informacao.map((lim, i) => (
                    <li key={i}>{lim}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="space-y-1.5 border-t border-neutral-100 dark:border-slate-800 pt-3">
              <div className="font-medium text-neutral-800 dark:text-slate-200">
                Operações executadas e sequência do pipeline
              </div>
              <ul className="list-disc pl-4 space-y-1 text-neutral-600 dark:text-slate-400">
                {technicalReport.operacoes_geometricas_realizadas.map((op, i) => (
                  <li key={i}>{op}</li>
                ))}
                {technicalReport.interpolacoes_realizadas.map((it, i) => (
                  <li key={`it-${i}`}>{it}</li>
                ))}
                {technicalReport.sequencia_processamento.map((sq, i) => (
                  <li key={`sq-${i}`}>{sq}</li>
                ))}
              </ul>
            </div>

            {technicalReport.redimensionamentos_realizados.length > 0 && (
              <div className="space-y-1.5 border-t border-neutral-100 dark:border-slate-800 pt-3">
                <div className="font-medium text-neutral-800 dark:text-slate-200">
                  Redimensionamentos locais aplicados
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="border-b border-neutral-200 dark:border-slate-800 text-neutral-500 dark:text-slate-400">
                        <th className="py-1.5 pr-3">Região</th>
                        <th className="py-1.5 pr-3 text-right">Escala X</th>
                        <th className="py-1.5 pr-3 text-right">Escala Y</th>
                        <th className="py-1.5 text-right">Centro (px)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-neutral-100 dark:divide-slate-800 font-mono tabular-nums">
                      {technicalReport.redimensionamentos_realizados.map((r) => (
                        <tr key={r.regiao}>
                          <td className="py-1.5 pr-3">{r.regiao}</td>
                          <td className="py-1.5 pr-3 text-right">{r.escala_x_aplicada}</td>
                          <td className="py-1.5 pr-3 text-right">{r.escala_y_aplicada}</td>
                          <td className="py-1.5 text-right">{r.centro_px.join(', ')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
};
