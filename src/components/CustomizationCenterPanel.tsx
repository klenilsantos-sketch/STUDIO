import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ClipboardPaste,
  Code2,
  Copy,
  FileCode2,
  FlaskConical,
  FolderOpen,
  History,
  Power,
  RotateCcw,
  Save,
  Search,
  ShieldAlert,
  Trash2,
} from 'lucide-react';
import type {
  AppRestartStatus,
  CatalogCategoryGroup,
  CatalogFunctionDetail,
  CatalogFunctionSummary,
  CatalogManifest,
  CatalogSaveResponse,
  EngineFileInspection,
  EngineVersionEntry,
  LocalAiDiagnostic,
} from '../types/studio';

interface CustomizationCenterPanelProps {
  onFilesUpdated: () => void;
  initialFilePath?: string | null;
  onConsumeInitialFilePath?: () => void;
}

const ROTULOS_11_PONTOS: Array<{ chave: string; label: string }> = [
  { chave: '1', label: '1. O que é essa função' },
  { chave: '2', label: '2. Para que serve' },
  { chave: '3', label: '3. O que ela faz na imagem' },
  { chave: '4', label: '4. Quando é executada' },
  { chave: '5', label: '5. Quais dados recebe' },
  { chave: '6', label: '6. Quais dados devolve' },
  { chave: '7', label: '7. Quais bibliotecas utiliza' },
  { chave: '8', label: '8. Quais outras funções chama' },
  { chave: '9', label: '9. Quais parâmetros controla' },
  { chave: '10', label: '10. Quais restrições possui' },
  { chave: '11', label: '11. O que pode acontecer se for modificada' },
];

const BADGE_MODO: Record<string, { label: string; cls: string }> = {
  executavel_local: {
    label: 'Executável na CPU local',
    cls: 'bg-emerald-100 dark:bg-emerald-950/60 text-emerald-800 dark:text-emerald-300 border-emerald-200 dark:border-emerald-900',
  },
  parcial_dependencia_opcional: {
    label: 'Execução condicional a runtime/pesos locais',
    cls: 'bg-amber-100 dark:bg-amber-950/60 text-amber-800 dark:text-amber-300 border-amber-200 dark:border-amber-900',
  },
  interface_web_vite: {
    label: 'Interface React/Vite (recarrega no reinício)',
    cls: 'bg-blue-100 dark:bg-blue-950/60 text-blue-800 dark:text-blue-300 border-blue-200 dark:border-blue-900',
  },
  config_apk_ou_servidor: {
    label: 'Configuração / APK / Servidor',
    cls: 'bg-purple-100 dark:bg-purple-950/60 text-purple-800 dark:text-purple-300 border-purple-200 dark:border-purple-900',
  },
  nao_implementada: {
    label: 'Não implementada no projeto',
    cls: 'bg-neutral-200 dark:bg-slate-800 text-neutral-700 dark:text-slate-300 border-neutral-300 dark:border-slate-700',
  },
};

export const CustomizationCenterPanel: React.FC<CustomizationCenterPanelProps> = ({
  onFilesUpdated,
  initialFilePath,
  onConsumeInitialFilePath,
}) => {
  const [categories, setCategories] = useState<CatalogCategoryGroup[]>([]);
  const [totalFunctions, setTotalFunctions] = useState<number>(0);
  const [manifest, setManifest] = useState<CatalogManifest | null>(null);
  const [expandedCats, setExpandedCats] = useState<Record<string, boolean>>({
    A: true,
    B: true,
    C: false,
    D: false,
    E: false,
    F: false,
    G: false,
    H: false,
    I: false,
    J: false,
    K: false,
  });

  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedId, setSelectedId] = useState<string>('A.1');
  const [detail, setDetail] = useState<CatalogFunctionDetail | null>(null);
  const [editMode, setEditMode] = useState<'funcao' | 'arquivo_completo'>('funcao');
  const [editorText, setEditorText] = useState<string>('');
  const [saveReason, setSaveReason] = useState<string>('Personalização via Central');

  const [loadingCatalog, setLoadingCatalog] = useState<boolean>(false);
  const [loadingDetail, setLoadingDetail] = useState<boolean>(false);
  const [saving, setSaving] = useState<boolean>(false);
  const [restarting, setRestarting] = useState<boolean>(false);

  const [feedback, setFeedback] = useState<{ tipo: 'ok' | 'aviso' | 'erro'; texto: string } | null>(null);
  const [manualPasteOpen, setManualPasteOpen] = useState<boolean>(false);
  const [manualPasteBuffer, setManualPasteBuffer] = useState<string>('');

  // Ferramentas auxiliares opcionais (documentação 11 pontos, histórico de versões e suíte de testes)
  const [showDoc11, setShowDoc11] = useState<boolean>(false);
  const [showVersions, setShowVersions] = useState<boolean>(false);
  const [fileInspection, setFileInspection] = useState<EngineFileInspection | null>(null);
  const [engineVersions, setEngineVersions] = useState<EngineVersionEntry[]>([]);
  const [suiteOutput, setSuiteOutput] = useState<{ aprovado: boolean; saida: string; erros: string } | null>(null);
  const [restartReport, setRestartReport] = useState<AppRestartStatus | null>(null);
  const [localAiDiag, setLocalAiDiag] = useState<LocalAiDiagnostic | null>(null);

  const loadCatalog = useCallback(async () => {
    setLoadingCatalog(true);
    try {
      const [res, engRes] = await Promise.all([
        fetch('/api/catalog/functions'),
        fetch('/api/engines'),
      ]);
      const data = await res.json();
      if (Array.isArray(data.categorias)) {
        setCategories(data.categorias);
        setTotalFunctions(Number(data.total_funcoes || 0));
        if (data.manifesto) {
          setManifest(data.manifesto);
          if (data.manifesto.status_ultimo_reinicio) {
            setRestartReport(data.manifesto.status_ultimo_reinicio);
          }
        }
      }
      if (engRes.ok) {
        const engData = await engRes.json();
        const iaLocal = engData?.motores?.ia_local_opcional?.diagnostico_ia_local;
        if (iaLocal) setLocalAiDiag(iaLocal);
      }
    } finally {
      setLoadingCatalog(false);
    }
  }, []);

  const loadFunctionDetail = useCallback(async (id: string, preserveMode?: 'funcao' | 'arquivo_completo') => {
    setSelectedId(id);
    setLoadingDetail(true);
    setFeedback(null);
    setManualPasteOpen(false);
    try {
      const res = await fetch(`/api/catalog/function?id=${encodeURIComponent(id)}`);
      const data: CatalogFunctionDetail = await res.json();
      if (!res.ok) {
        throw new Error((data as unknown as { error?: string }).error || 'Falha ao carregar código da função.');
      }
      setDetail(data);
      const nextMode = preserveMode || (data.tipo_codigo === 'arquivo_json' || data.tipo_codigo === 'arquivo_config' ? 'arquivo_completo' : 'funcao');
      setEditMode(nextMode);
      setEditorText(
        nextMode === 'arquivo_completo'
          ? (data.codigo_arquivo_completo || '')
          : (data.codigo_funcao || data.codigo_arquivo_completo || ''),
      );

      if (data.caminho_relativo && data.caminho_relativo.endsWith('.py')) {
        const inspRes = await fetch('/api/files/inspect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path: data.caminho_relativo }),
        });
        if (inspRes.ok) {
          setFileInspection(await inspRes.json());
        } else {
          setFileInspection(null);
        }
      } else {
        setFileInspection(null);
      }
    } catch (error) {
      setFeedback({
        tipo: 'erro',
        texto: error instanceof Error ? error.message : 'Erro ao carregar código real da função.',
      });
    } finally {
      setLoadingDetail(false);
    }
  }, []);

  useEffect(() => {
    void loadCatalog();
    void loadFunctionDetail('A.1');
    fetch('/api/engine/versions')
      .then((r) => r.json())
      .then((d) => {
        if (Array.isArray(d.versions)) setEngineVersions(d.versions);
      })
      .catch(() => {});
  }, [loadCatalog, loadFunctionDetail]);

  // Se outra aba pedir abertura de um arquivo específico, localiza a função correspondente pela trilha real
  useEffect(() => {
    if (!initialFilePath || categories.length === 0) return;
    for (const cat of categories) {
      const hit = cat.funcoes.find((fn) => fn.caminho_relativo === initialFilePath);
      if (hit) {
        setExpandedCats((prev) => ({ ...prev, [cat.id]: true }));
        void loadFunctionDetail(hit.id);
        break;
      }
    }
    onConsumeInitialFilePath?.();
  }, [initialFilePath, categories, loadFunctionDetail, onConsumeInitialFilePath]);

  const filteredCategories = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return categories;
    return categories
      .map((cat) => {
        const matchesCat = cat.titulo.toLowerCase().includes(q);
        const funcoes = matchesCat
          ? cat.funcoes
          : cat.funcoes.filter(
              (fn) =>
                fn.nome.toLowerCase().includes(q) ||
                fn.finalidade.toLowerCase().includes(q) ||
                (fn.simbolo_real || '').toLowerCase().includes(q) ||
                (fn.arquivo_nome || '').toLowerCase().includes(q) ||
                (fn.caminho_relativo || '').toLowerCase().includes(q),
            );
        return { ...cat, funcoes, total: funcoes.length };
      })
      .filter((cat) => cat.funcoes.length > 0);
  }, [categories, searchQuery]);

  const selectedSummary: CatalogFunctionSummary | null = useMemo(() => {
    for (const cat of categories) {
      const found = cat.funcoes.find((f) => f.id === selectedId);
      if (found) return found;
    }
    return null;
  }, [categories, selectedId]);

  const handleSwitchEditMode = (nextMode: 'funcao' | 'arquivo_completo') => {
    if (!detail) return;
    setEditMode(nextMode);
    setEditorText(
      nextMode === 'arquivo_completo'
        ? detail.codigo_arquivo_completo
        : detail.codigo_funcao || detail.codigo_arquivo_completo,
    );
  };

  // 1. COPIAR CÓDIGO
  const handleCopyCode = async () => {
    try {
      await navigator.clipboard.writeText(editorText);
      setFeedback({ tipo: 'ok', texto: 'Todo o código exibido foi copiado para a área de transferência.' });
    } catch {
      setFeedback({
        tipo: 'aviso',
        texto: 'Copie diretamente selecionando o texto na caixa de edição (Ctrl+A / Ctrl+C).',
      });
    }
  };

  // 2. EXCLUIR CÓDIGO
  const handleDeleteCode = () => {
    setEditorText('');
    setFeedback({
      tipo: 'aviso',
      texto: 'Conteúdo da caixa apagado. Cole ou escreva o novo código e clique em SALVAR CÓDIGO.',
    });
  };

  // 3. COLAR CÓDIGO
  const handlePasteCode = async () => {
    try {
      const clip = await navigator.clipboard.readText();
      if (clip) {
        setEditorText(clip);
        setFeedback({ tipo: 'ok', texto: 'Novo código colado na caixa de edição. Revise e clique em SALVAR CÓDIGO.' });
      } else {
        setManualPasteOpen(true);
      }
    } catch {
      setManualPasteOpen(true);
      setFeedback({
        tipo: 'aviso',
        texto: 'O navegador bloqueou leitura automática da área de transferência. Cole abaixo ou use Ctrl+V na caixa principal.',
      });
    }
  };

  // 4. SALVAR CÓDIGO
  const handleSaveCode = async () => {
    if (!detail) return;
    setSaving(true);
    setFeedback(null);
    try {
      const res = await fetch('/api/catalog/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          id: detail.id,
          code: editorText,
          mode: editMode,
          reason: saveReason.trim() || `Edição de ${detail.nome}`,
        }),
      });
      const data: CatalogSaveResponse = await res.json();
      if (!res.ok || !data.salvo) {
        setFeedback({
          tipo: 'erro',
          texto: data.erro || 'Não foi possível salvar o código no arquivo.',
        });
        return;
      }

      if (data.funcao_atualizada) {
        setDetail(data.funcao_atualizada);
        setEditorText(
          editMode === 'arquivo_completo'
            ? data.funcao_atualizada.codigo_arquivo_completo
            : data.funcao_atualizada.codigo_funcao,
        );
      }

      await loadCatalog();
      onFilesUpdated();

      if (data.aviso_dependencia) {
        setFeedback({
          tipo: data.dependencias_ausentes && data.dependencias_ausentes.length > 0 ? 'aviso' : 'ok',
          texto: `${data.mensagem || 'Código salvo.'} ${data.aviso_dependencia}`,
        });
      } else {
        setFeedback({
          tipo: 'ok',
          texto:
            data.mensagem ||
            `Código salvo em ${data.caminho_relativo}. Clique em REINICIAR APLICATIVO no final da página quando terminar suas edições.`,
        });
      }
    } catch (error) {
      setFeedback({
        tipo: 'erro',
        texto: error instanceof Error ? error.message : 'Erro ao gravar código no disco.',
      });
    } finally {
      setSaving(false);
    }
  };

  // BOTÃO ÚNICO NO FINAL DA PÁGINA: REINICIAR APLICATIVO
  const handleRestartApplication = async () => {
    setRestarting(true);
    setFeedback(null);
    try {
      const res = await fetch('/api/app/restart', { method: 'POST' });
      const data: AppRestartStatus = await res.json();
      setRestartReport(data);
      await loadCatalog();
      await loadFunctionDetail(selectedId, editMode);
      onFilesUpdated();

      if (data.arquivos_interface_recarregar && data.arquivos_interface_recarregar.length > 0) {
        const url = new URL(window.location.href);
        url.searchParams.set('aba', 'personalizacao');
        window.history.replaceState({}, '', url.toString());
        window.location.reload();
        return;
      }

      setFeedback({
        tipo: data.sucesso ? 'ok' : 'erro',
        texto: data.mensagem,
      });
    } catch (error) {
      setFeedback({
        tipo: 'erro',
        texto: error instanceof Error ? error.message : 'Falha ao reiniciar o aplicativo.',
      });
    } finally {
      setRestarting(false);
    }
  };

  const handleRunTests = async () => {
    const res = await fetch('/api/tests/run', { method: 'POST' });
    const data = await res.json();
    setSuiteOutput(data);
  };

  const matchedDoc11 = useMemo(() => {
    if (!fileInspection || !detail?.simbolo_real) return null;
    return (
      fileInspection.funcoes_detalhadas.find(
        (f) => f.nome_completo === detail.simbolo_real || f.nome === detail.simbolo_real,
      ) || null
    );
  }, [fileInspection, detail]);

  const badgeInfo = detail
    ? BADGE_MODO[detail.modo_execucao] || BADGE_MODO.executavel_local
    : BADGE_MODO.executavel_local;

  const pendingCount = manifest?.alteracoes_pendentes?.length || 0;

  return (
    <div className="space-y-6">
      {/* CABEÇALHO DA CENTRAL DE PERSONALIZAÇÃO */}
      <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
            Central de Personalização — Editor Completo por Funções
          </h2>
          <p className="text-xs text-neutral-500 dark:text-slate-400 mt-0.5">
            Todas as {totalFunctions} funções, módulos, regras, máscaras, articulações e interfaces reais do aplicativo organizadas por categoria e finalidade.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {pendingCount > 0 && (
            <span className="px-2.5 py-1 text-xs font-medium rounded-lg border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300">
              {pendingCount} alteração(ões) salva(s) aguardando reinício no final da página
            </span>
          )}
          <button
            type="button"
            onClick={handleRunTests}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-neutral-200 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
          >
            <FlaskConical className="w-3.5 h-3.5" />
            Executar Suíte Python
          </button>
        </div>
      </div>

      {suiteOutput && (
        <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-slate-950 text-slate-100 p-4 space-y-2 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-semibold">
              Testes Python (unittest): {suiteOutput.aprovado ? 'APROVADO' : 'FALHOU'}
            </span>
            <button type="button" onClick={() => setSuiteOutput(null)} className="text-slate-400 hover:text-white">
              Fechar
            </button>
          </div>
          <pre className="overflow-x-auto whitespace-pre-wrap text-[11px] text-slate-300 max-h-60">
            {suiteOutput.saida || suiteOutput.erros}
          </pre>
        </div>
      )}

      {/* GRADE PRINCIPAL: CATEGORIAS A..K E FUNÇÕES À ESQUERDA | DETALHES E EDITOR DIRETO À DIREITA */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* COLUNA ESQUERDA: LISTA ORGANIZADA POR CATEGORIAS (A..K) E PELO NOME/FINALIDADE DE CADA FUNÇÃO */}
        <aside className="lg:col-span-5 border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 overflow-hidden">
          <div className="p-3 border-b border-neutral-100 dark:border-slate-800 space-y-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-neutral-400 absolute left-2.5 top-2.5" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Buscar função pelo nome, finalidade ou símbolo..."
                className="w-full pl-8 pr-3 py-1.5 text-xs rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800"
              />
            </div>
            <div className="flex items-center justify-between text-[11px] text-neutral-500 dark:text-slate-400">
              <span>{loadingCatalog ? 'Auditando projeto...' : `${filteredCategories.length} categoria(s) · ${totalFunctions} funções reais`}</span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    const next: Record<string, boolean> = {};
                    categories.forEach((c) => {
                      next[c.id] = true;
                    });
                    setExpandedCats(next);
                  }}
                  className="hover:underline text-blue-600 dark:text-blue-400"
                >
                  Expandir tudo
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const next: Record<string, boolean> = {};
                    categories.forEach((c) => {
                      next[c.id] = false;
                    });
                    setExpandedCats(next);
                  }}
                  className="hover:underline"
                >
                  Recolher
                </button>
              </div>
            </div>
          </div>

          <div className="max-h-[820px] overflow-y-auto divide-y divide-neutral-100 dark:divide-slate-800">
            {filteredCategories.map((cat) => {
              const isOpen = Boolean(searchQuery.trim()) || Boolean(expandedCats[cat.id]);
              return (
                <div key={cat.id}>
                  <button
                    type="button"
                    onClick={() =>
                      setExpandedCats((prev) => ({ ...prev, [cat.id]: !prev[cat.id] }))
                    }
                    className="w-full px-3 py-2.5 flex items-center justify-between gap-2 bg-neutral-50/80 dark:bg-slate-800/60 hover:bg-neutral-100 dark:hover:bg-slate-800 text-left"
                  >
                    <div className="min-w-0">
                      <div className="text-xs font-semibold text-neutral-900 dark:text-slate-100 truncate">
                        {cat.titulo}
                      </div>
                      <div className="text-[11px] text-neutral-500 dark:text-slate-400 truncate">
                        {cat.descricao}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <span className="text-[11px] font-mono text-neutral-500 dark:text-slate-400">
                        {cat.funcoes.length}
                      </span>
                      {isOpen ? (
                        <ChevronDown className="w-4 h-4 text-neutral-500" />
                      ) : (
                        <ChevronRight className="w-4 h-4 text-neutral-500" />
                      )}
                    </div>
                  </button>

                  {isOpen && (
                    <div className="divide-y divide-neutral-100 dark:divide-slate-800/80">
                      {cat.funcoes.map((fn) => {
                        const isSelected = selectedId === fn.id;
                        const wasEdited = Boolean(
                          manifest?.alteracoes_pendentes?.some((p) => p.id === fn.id),
                        );
                        return (
                          <button
                            key={fn.id}
                            type="button"
                            onClick={() => void loadFunctionDetail(fn.id)}
                            className={`w-full text-left px-3 py-2.5 transition-colors ${
                              isSelected
                                ? 'bg-blue-50 dark:bg-blue-950/40 border-l-2 border-blue-600'
                                : 'hover:bg-neutral-50 dark:hover:bg-slate-800/40'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span
                                className={`text-xs font-medium ${
                                  isSelected
                                    ? 'text-blue-900 dark:text-blue-200 font-semibold'
                                    : 'text-neutral-900 dark:text-slate-100'
                                }`}
                              >
                                {fn.nome}
                              </span>
                              {wasEdited && (
                                <span className="text-[10px] font-medium px-1.5 py-0.5 rounded bg-amber-100 dark:bg-amber-950/60 text-amber-800 dark:text-amber-300 shrink-0">
                                  Salva
                                </span>
                              )}
                            </div>
                            <p className="text-[11px] text-neutral-600 dark:text-slate-400 mt-0.5 line-clamp-2">
                              {fn.finalidade}
                            </p>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </aside>

        {/* COLUNA DIREITA: METADADOS REAIS + CAIXA DIRETA DE EDIÇÃO + 4 BOTÕES OBRIGATÓRIOS */}
        <section className="lg:col-span-7 border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 space-y-4">
          {loadingDetail && !detail ? (
            <div className="py-12 text-center text-xs text-neutral-500">
              Carregando código-fonte verdadeiro da função...
            </div>
          ) : detail ? (
            <>
              {/* Identificação obrigatória da função selecionada */}
              <div className="space-y-2 pb-3 border-b border-neutral-100 dark:border-slate-800">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="text-[11px] font-medium text-blue-600 dark:text-blue-400">
                      {detail.categoria_titulo}
                    </div>
                    <h3 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
                      {detail.nome}
                    </h3>
                    <p className="text-xs text-neutral-600 dark:text-slate-400 mt-0.5">
                      {detail.finalidade}
                    </p>
                  </div>
                  <span className={`text-[11px] font-medium px-2.5 py-1 rounded-md border ${badgeInfo.cls}`}>
                    {badgeInfo.label}
                  </span>
                </div>

                {/* Nome verdadeiro do arquivo + Caminho completo */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-2 text-xs">
                  <div className="rounded-lg bg-neutral-50 dark:bg-slate-800/60 border border-neutral-200/80 dark:border-slate-700/70 p-2.5">
                    <div className="text-[11px] text-neutral-500 dark:text-slate-400 flex items-center gap-1">
                      <FileCode2 className="w-3.5 h-3.5" />
                      Nome verdadeiro do arquivo
                    </div>
                    <div className="font-mono font-semibold text-neutral-900 dark:text-slate-100 mt-0.5">
                      {detail.arquivo_nome || 'Não implementada'}
                    </div>
                    {detail.simbolo_real && (
                      <div className="text-[11px] font-mono text-neutral-600 dark:text-slate-400 mt-0.5">
                        Símbolo: {detail.simbolo_real} (L{detail.linha_inicio}–L{detail.linha_fim})
                      </div>
                    )}
                  </div>

                  <div className="rounded-lg bg-neutral-50 dark:bg-slate-800/60 border border-neutral-200/80 dark:border-slate-700/70 p-2.5">
                    <div className="text-[11px] text-neutral-500 dark:text-slate-400 flex items-center gap-1">
                      <FolderOpen className="w-3.5 h-3.5" />
                      Caminho completo no projeto
                    </div>
                    <div className="font-mono text-[11px] font-medium text-neutral-900 dark:text-slate-100 mt-0.5 break-all">
                      {detail.caminho_completo || 'Sem arquivo associado'}
                    </div>
                    {detail.caminho_relativo && (
                      <div className="text-[11px] font-mono text-neutral-500 dark:text-slate-400 mt-0.5">
                        Relativo: {detail.caminho_relativo} ({detail.total_linhas_arquivo} linhas)
                      </div>
                    )}
                  </div>
                </div>

                {/* Observação honesta de execução + dependências reais */}
                <div className="text-xs text-neutral-600 dark:text-slate-300 bg-neutral-50 dark:bg-slate-800/40 rounded-lg px-3 py-2 space-y-1">
                  <div>
                    <strong>Execução:</strong> {detail.observacao_execucao}
                  </div>
                  {detail.dependencias_necessarias.length > 0 && (
                    <div className="text-[11px] text-neutral-500 dark:text-slate-400">
                      <strong>Dependências detectadas:</strong>{' '}
                      <span className="font-mono">{detail.dependencias_necessarias.join(', ')}</span>
                    </div>
                  )}
                  {detail.dependencias_ausentes.length > 0 && (
                    <div className="text-[11px] text-amber-700 dark:text-amber-300 flex items-center gap-1">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                      Bibliotecas não instaladas neste ambiente:{' '}
                      <span className="font-mono font-semibold">{detail.dependencias_ausentes.join(', ')}</span>
                    </div>
                  )}
                </div>
              </div>

              {/* Alternância opcional: Código da função vs Código completo do arquivo + utilitários */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1 p-1 bg-neutral-100 dark:bg-slate-800 rounded-lg text-xs">
                  <button
                    type="button"
                    onClick={() => handleSwitchEditMode('funcao')}
                    className={`px-3 py-1 rounded-md font-medium ${
                      editMode === 'funcao'
                        ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                        : 'text-neutral-600 dark:text-slate-400'
                    }`}
                  >
                    Código da função
                  </button>
                  <button
                    type="button"
                    onClick={() => handleSwitchEditMode('arquivo_completo')}
                    className={`px-3 py-1 rounded-md font-medium ${
                      editMode === 'arquivo_completo'
                        ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                        : 'text-neutral-600 dark:text-slate-400'
                    }`}
                  >
                    Arquivo completo ({detail.arquivo_nome})
                  </button>
                </div>

                <div className="flex items-center gap-2 text-xs">
                  {matchedDoc11 && (
                    <button
                      type="button"
                      onClick={() => setShowDoc11((v) => !v)}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md border border-neutral-200 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
                    >
                      <Code2 className="w-3.5 h-3.5" />
                      {showDoc11 ? 'Ocultar explicação' : 'Explicação 11 pontos'}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setShowVersions((v) => !v)}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md border border-neutral-200 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
                  >
                    <History className="w-3.5 h-3.5" />
                    Versões ({engineVersions.length})
                  </button>
                </div>
              </div>

              {showDoc11 && matchedDoc11 && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs p-3 rounded-lg border border-neutral-200 dark:border-slate-800 bg-neutral-50 dark:bg-slate-800/40 max-h-60 overflow-y-auto">
                  {ROTULOS_11_PONTOS.map((item) => (
                    <div key={item.chave}>
                      <div className="font-semibold text-neutral-800 dark:text-slate-200">{item.label}</div>
                      <div className="text-[11px] text-neutral-600 dark:text-slate-400">
                        {matchedDoc11.secoes_doc[item.chave] || 'Documentado nos comentários da função.'}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {showVersions && (
                <div className="rounded-lg border border-neutral-200 dark:border-slate-800 p-3 space-y-2 text-xs max-h-48 overflow-y-auto">
                  <div className="font-semibold text-neutral-800 dark:text-slate-200">
                    Histórico de versões salvas do motor
                  </div>
                  {engineVersions.map((ver) => (
                    <div key={ver.id} className="flex items-center justify-between gap-2 border-t border-neutral-100 dark:border-slate-800 pt-1.5">
                      <div>
                        <span className="font-medium">{ver.titulo}</span>
                        <span className="text-[11px] text-neutral-500 ml-2">{ver.criado_em}</span>
                      </div>
                      <span className="font-mono text-[10px] text-neutral-500">{ver.diferenca_resumo}</span>
                    </div>
                  ))}
                </div>
              )}

              {/* CAIXA DE EDIÇÃO DIRETA COM O CÓDIGO VERDADEIRO */}
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="editor-codigo-funcao" className="font-medium text-neutral-700 dark:text-slate-300">
                    Caixa de edição do código real ({editMode === 'funcao' ? 'função selecionada' : 'arquivo completo'})
                  </label>
                  <button
                    type="button"
                    onClick={() =>
                      setEditorText(
                        editMode === 'arquivo_completo'
                          ? detail.codigo_arquivo_completo
                          : detail.codigo_funcao,
                      )
                    }
                    className="inline-flex items-center gap-1 text-[11px] text-neutral-500 hover:text-neutral-900 dark:hover:text-slate-200"
                  >
                    <RotateCcw className="w-3 h-3" />
                    Recarregar do disco
                  </button>
                </div>

                <textarea
                  id="editor-codigo-funcao"
                  value={editorText}
                  onChange={(e) => setEditorText(e.target.value)}
                  spellCheck={false}
                  placeholder="Caixa vazia. Cole aqui o novo código da função ou módulo e clique em SALVAR CÓDIGO."
                  className="w-full h-[420px] font-mono text-xs p-3 rounded-lg border border-neutral-300 dark:border-slate-700 bg-slate-950 text-slate-100 leading-relaxed focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>

              {manualPasteOpen && (
                <div className="rounded-lg border border-blue-200 dark:border-blue-900 bg-blue-50/70 dark:bg-blue-950/30 p-3 space-y-2 text-xs">
                  <div className="font-medium text-blue-900 dark:text-blue-200">
                    Cole seu novo código abaixo (Ctrl+V / Colar do dispositivo) e clique em Aplicar na caixa:
                  </div>
                  <textarea
                    value={manualPasteBuffer}
                    onChange={(e) => setManualPasteBuffer(e.target.value)}
                    placeholder="Cole o código aqui..."
                    className="w-full h-28 font-mono text-xs p-2 rounded border border-blue-300 dark:border-blue-800 bg-white dark:bg-slate-950"
                  />
                  <div className="flex justify-end gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setManualPasteOpen(false);
                        setManualPasteBuffer('');
                      }}
                      className="px-2.5 py-1 rounded border border-neutral-300 dark:border-slate-700"
                    >
                      Cancelar
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setEditorText(manualPasteBuffer);
                        setManualPasteBuffer('');
                        setManualPasteOpen(false);
                        setFeedback({ tipo: 'ok', texto: 'Código inserido na caixa de edição. Clique em SALVAR CÓDIGO.' });
                      }}
                      className="px-3 py-1 rounded bg-blue-600 text-white font-medium"
                    >
                      Inserir na caixa de edição
                    </button>
                  </div>
                </div>
              )}

              {/* MOTIVO OPCIONAL + OS 4 BOTÕES EXATOS OBRIGATÓRIOS */}
              <div className="space-y-3 pt-1">
                <input
                  type="text"
                  value={saveReason}
                  onChange={(e) => setSaveReason(e.target.value)}
                  placeholder="Descrição breve da alteração (registrada no backup automático)..."
                  className="w-full px-3 py-1.5 text-xs rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800"
                />

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                  <button
                    type="button"
                    onClick={handleCopyCode}
                    className="inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-semibold rounded-lg border border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-800 hover:bg-neutral-50 dark:hover:bg-slate-700"
                  >
                    <Copy className="w-3.5 h-3.5" />
                    COPIAR CÓDIGO
                  </button>

                  <button
                    type="button"
                    onClick={handleDeleteCode}
                    className="inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-semibold rounded-lg border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 text-red-800 dark:text-red-300 hover:opacity-90"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    EXCLUIR CÓDIGO
                  </button>

                  <button
                    type="button"
                    onClick={handlePasteCode}
                    className="inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-semibold rounded-lg border border-blue-300 dark:border-blue-800 bg-blue-50 dark:bg-blue-950/40 text-blue-800 dark:text-blue-200 hover:opacity-90"
                  >
                    <ClipboardPaste className="w-3.5 h-3.5" />
                    COLAR CÓDIGO
                  </button>

                  <button
                    type="button"
                    disabled={saving || !detail.implementada}
                    onClick={handleSaveCode}
                    className="inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-700 disabled:opacity-45 text-white"
                  >
                    <Save className="w-3.5 h-3.5" />
                    {saving ? 'SALVANDO...' : 'SALVAR CÓDIGO'}
                  </button>
                </div>
              </div>

              {feedback && (
                <div
                  className={`p-3 rounded-lg text-xs flex items-start gap-2 border ${
                    feedback.tipo === 'ok'
                      ? 'bg-emerald-50 dark:bg-emerald-950/30 border-emerald-200 dark:border-emerald-900 text-emerald-900 dark:text-emerald-200'
                      : feedback.tipo === 'aviso'
                      ? 'bg-amber-50 dark:bg-amber-950/30 border-amber-200 dark:border-amber-900 text-amber-900 dark:text-amber-200'
                      : 'bg-red-50 dark:bg-red-950/30 border-red-200 dark:border-red-900 text-red-900 dark:text-red-200'
                  }`}
                >
                  {feedback.tipo === 'ok' ? (
                    <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                  ) : feedback.tipo === 'aviso' ? (
                    <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                  ) : (
                    <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
                  )}
                  <div>{feedback.texto}</div>
                </div>
              )}
            </>
          ) : selectedSummary ? (
            <div className="py-8 text-xs text-neutral-500">
              Selecione uma função para visualizar seu código verdadeiro.
            </div>
          ) : null}
        </section>
      </div>

      {/* RESUMO DAS ALTERAÇÕES PENDENTES OU RESULTADO DO ÚLTIMO REINÍCIO */}
      {restartReport && (
        <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 space-y-2 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-neutral-900 dark:text-slate-100">
              Último reinício confirmado em {restartReport.reiniciado_em}
            </span>
            <span
              className={`font-medium ${
                restartReport.sucesso
                  ? 'text-emerald-700 dark:text-emerald-400'
                  : 'text-red-700 dark:text-red-400'
              }`}
            >
              {restartReport.sucesso ? 'Módulos carregados com sucesso' : 'Falha ao carregar módulo editado'}
            </span>
          </div>
          <p className="text-neutral-600 dark:text-slate-400">{restartReport.mensagem}</p>
          {restartReport.falhas_carregamento && restartReport.falhas_carregamento.length > 0 && (
            <div className="space-y-1 text-red-700 dark:text-red-300 font-mono text-[11px]">
              {restartReport.falhas_carregamento.map((f) => (
                <div key={f.caminho}>
                  {f.caminho}: {f.erro}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* PESOS IA LOCAL (models/local_ai/) */}
      {localAiDiag && localAiDiag.modelos_avaliados && localAiDiag.modelos_avaliados.length > 0 && (
        <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 space-y-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-neutral-900 dark:text-slate-100">
                Pesos locais de IA offline ({localAiDiag.pasta_modelos || 'models/local_ai/'})
              </h3>
              <p className="text-[11px] text-neutral-500 dark:text-slate-400">
                onnxruntime: {localAiDiag.tem_onnxruntime ? 'presente' : 'ausente'} · tflite:{' '}
                {localAiDiag.tem_tflite ? 'presente' : 'ausente'} · Nenhum peso é baixado em tempo de execução.
              </p>
            </div>
            <span className="font-mono text-[11px] text-neutral-600 dark:text-slate-400">
              {localAiDiag.modelos_encontrados.length} arquivo(s) encontrado(s)
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
            {localAiDiag.modelos_avaliados.map((mod) => {
              const estado =
                mod.estado_peso === 'runtime_faltando' || mod.status_real === 'presente_sem_runtime'
                  ? 'Runtime faltando'
                  : mod.presente_em_disco
                    ? 'Presente'
                    : 'Ausente';
              const badgeCls =
                estado === 'Presente'
                  ? 'text-emerald-700 dark:text-emerald-300 bg-emerald-50 dark:bg-emerald-950/40 border-emerald-200 dark:border-emerald-900'
                  : estado === 'Runtime faltando'
                    ? 'text-amber-700 dark:text-amber-300 bg-amber-50 dark:bg-amber-950/40 border-amber-200 dark:border-amber-900'
                    : 'text-neutral-600 dark:text-slate-400 bg-neutral-100 dark:bg-slate-800 border-neutral-200 dark:border-slate-700';
              return (
                <div
                  key={mod.id}
                  className="rounded-lg border border-neutral-200 dark:border-slate-800 bg-neutral-50/70 dark:bg-slate-800/40 p-2.5 space-y-1"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-neutral-900 dark:text-slate-100 truncate">
                      {mod.nome}
                    </span>
                    <span className={`px-2 py-0.5 rounded border text-[10px] font-mono shrink-0 ${badgeCls}`}>
                      {estado}
                    </span>
                  </div>
                  <div className="font-mono text-[10px] text-neutral-600 dark:text-slate-400 truncate">
                    {mod.caminho_esperado || mod.arquivo_esperado || mod.id}
                  </div>
                  <div className="text-[10px] text-neutral-500 dark:text-slate-400">
                    Licença: {mod.licenca || '—'} · Tamanho:{' '}
                    {mod.presente_em_disco && mod.tamanho_real_mb
                      ? `${mod.tamanho_real_mb} MB em disco`
                      : `~${mod.tamanho_estimado_mb} MB esperado`}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* ÚNICO BOTÃO GERAL NO FINAL DA CENTRAL DE PERSONALIZAÇÃO: REINICIAR APLICATIVO */}
      <div className="border-t border-neutral-200 dark:border-slate-800 pt-6 pb-4">
        <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="text-sm font-semibold text-neutral-900 dark:text-slate-100">
              Concluiu suas personalizações?
            </div>
            <p className="text-xs text-neutral-600 dark:text-slate-400">
              Clique abaixo para reiniciar o aplicativo, recarregar todas as funções salvas nos módulos Python/Interface e colocar suas alterações em uso imediato.
              {pendingCount > 0 && ` (${pendingCount} alteração(ões) pendente(s) de recarga.)`}
            </p>
          </div>
          <button
            type="button"
            disabled={restarting}
            onClick={handleRestartApplication}
            className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-6 py-3 text-sm font-semibold rounded-xl bg-neutral-900 dark:bg-slate-100 text-white dark:text-slate-900 hover:opacity-90 disabled:opacity-50 shrink-0"
          >
            <Power className="w-4 h-4" />
            {restarting ? 'REINICIANDO APLICATIVO...' : 'REINICIAR APLICATIVO'}
          </button>
        </div>
      </div>
    </div>
  );
};
