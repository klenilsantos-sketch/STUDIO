import React, { useEffect, useState } from 'react';
import {
  Archive,
  Code2,
  Cpu,
  Download,
  FlaskConical,
  PlusCircle,
  Power,
  RotateCcw,
  Save,
  ShieldCheck,
} from 'lucide-react';
import type {
  AgeProfile,
  BackupEntry,
  CpuProfileConfig,
  CpuProfileTestResult,
  CustomFunctionRecord,
  EngineModuleConfig,
  EngineModuleTestResult,
  LibraryInfo,
  MatrixAndroidCpuItem,
  RegionAgeParams,
} from '../types/studio';

interface SettingsPanelProps {
  profiles: Record<string, AgeProfile>;
  selectedAgeInitial: number;
  customFunctions: CustomFunctionRecord[];
  enginesConfig?: Record<string, EngineModuleConfig>;
  cpuProfile?: CpuProfileConfig | null;
  availableCpuProfiles?: Record<string, CpuProfileConfig>;
  onProfileUpdated: (age: number, profile: AgeProfile) => void;
  onFunctionsChanged: () => void;
  onEnginesChanged?: () => void;
  onOpenCodeFile?: (filePath: string) => void;
}

type SettingsTab =
  | 'idades'
  | 'motores'
  | 'nova_funcao'
  | 'backups'
  | 'bibliotecas'
  | 'documentacao';

const ENGINE_ORDER = [
  'segmentacao',
  'rejuvenescimento_facial',
  'reconstrucao_pele',
  'cabelo',
  'proporcoes_corporais',
  'reconstrucao_detalhes',
  'ia_local',
];

const ROTULOS_PARAMETRO_MOTOR: Record<string, string> = {
  limiar_contraste_detalhe: 'Limiar contraste mín.',
  lado_minimo_detalhe_px: 'Lado mínimo (px)',
  reducao_rugas: 'Redução de rugas',
  preservacao_poros: 'Preservação de poros',
  correcao_manchas: 'Correção de manchas',
  ajuste_contorno: 'Ajuste de contorno',
  preservacao_expressao: 'Preservação de expressão',
  uniformizacao_tom: 'Uniformização de tom',
  suavizacao_bilateral: 'Suavização bilateral',
  reducao_manchas: 'Redução de manchas',
  preservacao_textura: 'Preservação de textura',
  ajuste_volume: 'Ajuste de volume',
  intensidade_cor: 'Intensidade de cor',
  reducao_fios_brancos: 'Redução fios brancos',
  definicao_fios: 'Definição de fios',
  correcao_contorno: 'Correção de contorno',
  ajuste_tronco: 'Ajuste tronco',
  ajuste_ombros: 'Ajuste ombros',
  ajuste_membros: 'Ajuste membros',
  ajuste_quadris: 'Ajuste quadris',
  proteger_fundo: 'Proteger fundo externo',
  proteger_roupas: 'Proteger bordas de roupas',
  preservacao_continuidade_juntas: 'Continuidade entre juntas',
  nitidez_olhos_labios: 'Nitidez olhos/lábios',
  contraste_microdetalhes: 'Contraste microdetalhes',
  suavizacao_transicoes: 'Suavização transições',
  lado_minimo_px: 'Lado mínimo região (px)',
  contraste_minimo_std: 'Desvio-padrão mínimo',
  usar_se_disponivel: 'Usar modelo local se instalado',
  acentuacao_vincos_envelhecimento: 'Acentuação de vincos (envelh.)',
  profundidade_sulco_envelhecimento: 'Profundidade sulco (envelh.)',
  equalizacao_iluminacao: 'Equalização de iluminação',
  harmonizacao_macro_tom: 'Harmonização macro rosto↔corpo',
  prateamento_progressivo: 'Prateamento progressivo',
  blocos_inferencia_onnx: 'Tamanho do bloco ONNX (px)',
  elasticidade_cutanea: 'Elasticidade cutânea',
  densidade_poros: 'Densidade natural de poros',
  luminosidade_pele: 'Luminosidade da pele',
  uniformidade_corpo_rosto: 'Uniformidade corpo-rosto',
  suavizacao_testa_olhos: 'Tratamento testa/olhos',
  atenuacao_sulco_nasolabial: 'Sulco nasolabial',
  marcacao_vincos_maduros: 'Vincos maduros naturais',
  suavizacao_pescoco_colo: 'Transição pescoço/colo',
  firmeza_mandibula: 'Firmeza da mandíbula / contorno',
  volume_zigomatico: 'Volume zigomático (bochechas)',
  suavizacao_olheiras: 'Suavização de olheiras / periorbital',
  profundidade_olheiras_envelhecimento: 'Profundidade olheiras (envelh.)',
  firmeza_pescoco: 'Firmeza do pescoço',
  vincos_testa_glabela: 'Vincos testa/glabela (envelh.)',
  pes_de_galinha_intensidade: 'Pés de galinha (envelh.)',
  sulco_nasolabial_envelhecimento: 'Sulco nasolabial (envelh.)',
};

export const SettingsPanel: React.FC<SettingsPanelProps> = ({
  profiles,
  selectedAgeInitial,
  customFunctions,
  enginesConfig,
  cpuProfile,
  availableCpuProfiles,
  onProfileUpdated,
  onFunctionsChanged,
  onEnginesChanged,
  onOpenCodeFile,
}) => {
  const [tab, setTab] = useState<SettingsTab>('idades');
  const [editAge, setEditAge] = useState<number>(selectedAgeInitial);
  const [draftRegions, setDraftRegions] = useState<Record<string, RegionAgeParams>>({});
  const [draftMotores, setDraftMotores] = useState<Record<string, Record<string, unknown>>>({});
  const [ageFeedback, setAgeFeedback] = useState<string | null>(null);

  // Motores de Transformação & Perfil CPU Android
  const [localEngines, setLocalEngines] = useState<Record<string, EngineModuleConfig>>(
    enginesConfig || {},
  );
  const [paramDrafts, setParamDrafts] = useState<Record<string, Record<string, unknown>>>({});
  const [engineTestResults, setEngineTestResults] = useState<
    Record<string, EngineModuleTestResult>
  >({});
  const [engineFeedback, setEngineFeedback] = useState<string | null>(null);
  const [engineBusyId, setEngineBusyId] = useState<string | null>(null);
  const [cpuProfilesMap, setCpuProfilesMap] = useState<Record<string, CpuProfileConfig>>(
    availableCpuProfiles || {},
  );
  const [cpuDraft, setCpuDraft] = useState<CpuProfileConfig>(
    cpuProfile || {
      id: 'equilibrado_cpu',
      nome: 'Equilibrado CPU (Padrão Android)',
      descricao: 'Trabalha em até 1280px com blocos de 192px e até 4 threads.',
      max_lado_trabalho_px: 1280,
      tamanho_bloco_px: 192,
      num_threads_cpu: 4,
      modo_interpolacao: 'bilinear',
      liberar_buffers_intermediarios: true,
    },
  );
  const [cpuTestResult, setCpuTestResult] = useState<CpuProfileTestResult | null>(null);

  // Criar Nova Função
  const [fnName, setFnName] = useState('');
  const [fnDesc, setFnDesc] = useState('');
  const [fnArea, setFnArea] = useState('estudio');
  const [fnDeps, setFnDeps] = useState('numpy');
  const [fnCode, setFnCode] = useState(
    '# Nova função personalizada em Python\ndef executar_ajuste_extra(valor: float) -> float:\n    """Retorna o fator ajustado com segurança."""\n    return max(0.5, min(1.5, float(valor)))\n',
  );
  const [fnUiCode, setFnUiCode] = useState('');
  const [fnTestRes, setFnTestRes] = useState<{
    aprovado: boolean;
    aviso_apk?: string;
    teste_funcional?: { erros?: string[] };
  } | null>(null);
  const [fnFeedback, setFnFeedback] = useState<string | null>(null);

  // Backups
  const [backups, setBackups] = useState<BackupEntry[]>([]);
  const [recoveryInfo, setRecoveryInfo] = useState<{
    ultima_versao_estavel_id: string | null;
    atualizado_em: string | null;
    ultimo_erro_boot?: { motivo: string; recuperado_em: string } | null;
  } | null>(null);
  const [backupCategory, setBackupCategory] = useState<string>('completo');
  const [backupFeedback, setBackupFeedback] = useState<string | null>(null);

  // Bibliotecas & Documentação
  const [libraries, setLibraries] = useState<LibraryInfo[]>([]);
  const [matrixAndroid, setMatrixAndroid] = useState<MatrixAndroidCpuItem[]>([]);
  const [pythonVer, setPythonVer] = useState<string>('');
  const [libAviso, setLibAviso] = useState<string>('');
  const [docsContent, setDocsContent] = useState<string>('');

  useEffect(() => {
    const p = profiles[String(editAge)];
    if (p) {
      setDraftRegions(JSON.parse(JSON.stringify(p.regioes || {})));
      setDraftMotores(JSON.parse(JSON.stringify(p.motores || {})));
    }
  }, [editAge, profiles]);

  useEffect(() => {
    if (enginesConfig && Object.keys(enginesConfig).length > 0) {
      setLocalEngines(enginesConfig);
      const nextDrafts: Record<string, Record<string, unknown>> = {};
      for (const [id, cfg] of Object.entries(enginesConfig)) {
        nextDrafts[id] = { ...(cfg.parametros || {}) };
      }
      setParamDrafts(nextDrafts);
    }
  }, [enginesConfig]);

  useEffect(() => {
    if (cpuProfile) setCpuDraft(cpuProfile);
    if (availableCpuProfiles && Object.keys(availableCpuProfiles).length > 0) {
      setCpuProfilesMap(availableCpuProfiles);
    }
  }, [cpuProfile, availableCpuProfiles]);

  const loadEngines = async () => {
    const res = await fetch('/api/engines');
    const data = await res.json();
    if (data.motores) {
      setLocalEngines(data.motores);
      const nextDrafts: Record<string, Record<string, unknown>> = {};
      for (const [id, cfg] of Object.entries(
        data.motores as Record<string, EngineModuleConfig>,
      )) {
        nextDrafts[id] = { ...(cfg.parametros || {}) };
      }
      setParamDrafts(nextDrafts);
    }
    if (data.perfil_cpu_android) {
      setCpuDraft(data.perfil_cpu_android);
    }
    if (data.perfis_cpu_disponiveis) {
      setCpuProfilesMap(data.perfis_cpu_disponiveis);
    }
  };

  const loadBackups = async () => {
    const res = await fetch('/api/backups');
    const data = await res.json();
    setBackups(data.backups || []);
    setRecoveryInfo(data.recovery || null);
  };

  const loadLibraries = async () => {
    const res = await fetch('/api/libraries');
    const data = await res.json();
    setLibraries(data.bibliotecas || []);
    setMatrixAndroid(data.matriz_android_cpu || []);
    setPythonVer(data.python_versao || '');
    setLibAviso(data.aviso_android || '');
  };

  const loadDocs = async () => {
    const res = await fetch('/api/docs');
    const data = await res.json();
    setDocsContent(data.content || '');
  };

  useEffect(() => {
    if (tab === 'motores') loadEngines();
    if (tab === 'backups') loadBackups();
    if (tab === 'bibliotecas') loadLibraries();
    if (tab === 'documentacao') loadDocs();
  }, [tab]);

  const saveAgeProfile = async () => {
    setAgeFeedback(null);
    const res = await fetch(`/api/profiles/${editAge}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        regioes: draftRegions,
        motores: draftMotores,
      }),
    });
    const data = await res.json();
    if (data.perfil) {
      onProfileUpdated(editAge, data.perfil);
      setAgeFeedback(
        `Perfil de ${editAge} ano(s) (regiões + fatores de rejuvenescimento/pele/cabelo) salvo sem alterar as outras 59 idades.`,
      );
    }
  };

  const restoreAgeProfile = async () => {
    setAgeFeedback(null);
    const res = await fetch(`/api/profiles/${editAge}/restore`, { method: 'POST' });
    const data = await res.json();
    if (data.perfil) {
      onProfileUpdated(editAge, data.perfil);
      setDraftRegions(data.perfil.regioes || {});
      setDraftMotores(data.perfil.motores || {});
      setAgeFeedback(`Valores originais da idade ${editAge} restaurados.`);
    }
  };

  const handleToggleEngine = async (motor: EngineModuleConfig) => {
    setEngineBusyId(motor.id);
    setEngineFeedback(null);
    try {
      const res = await fetch(`/api/engines/${encodeURIComponent(motor.id)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          habilitado: !motor.habilitado,
          parametros: paramDrafts[motor.id] || motor.parametros,
        }),
      });
      const data = await res.json();
      if (data.motor) {
        setLocalEngines((prev) => ({ ...prev, [motor.id]: data.motor }));
        setEngineFeedback(
          `${data.motor.nome} agora está ${data.motor.habilitado ? 'ativado' : 'desativado'}.`,
        );
        onEnginesChanged?.();
      }
    } finally {
      setEngineBusyId(null);
    }
  };

  const handleSaveEngineParams = async (motorId: string) => {
    setEngineBusyId(motorId);
    setEngineFeedback(null);
    try {
      const res = await fetch(`/api/engines/${encodeURIComponent(motorId)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          parametros: paramDrafts[motorId] || {},
        }),
      });
      const data = await res.json();
      if (data.motor) {
        setLocalEngines((prev) => ({ ...prev, [motorId]: data.motor }));
        setParamDrafts((prev) => ({ ...prev, [motorId]: { ...data.motor.parametros } }));
        setEngineFeedback(`Parâmetros de "${data.motor.nome}" salvos em storage/engines_config.json.`);
        onEnginesChanged?.();
      }
    } finally {
      setEngineBusyId(null);
    }
  };

  const handleTestEngineModule = async (motorId: string) => {
    setEngineBusyId(motorId);
    setEngineFeedback(null);
    try {
      const res = await fetch(`/api/engines/${encodeURIComponent(motorId)}/test`, {
        method: 'POST',
      });
      const data: EngineModuleTestResult = await res.json();
      setEngineTestResults((prev) => ({ ...prev, [motorId]: data }));
    } finally {
      setEngineBusyId(null);
    }
  };

  const handleSelectCpuPreset = (perfilId: string) => {
    const base = cpuProfilesMap[perfilId];
    if (base) {
      setCpuDraft({ ...base, perfil_ativo: base.id });
    } else {
      setCpuDraft((prev) => ({ ...prev, id: perfilId, perfil_ativo: perfilId }));
    }
  };

  const handleSaveCpuProfile = async () => {
    setEngineBusyId('cpu_profile');
    setEngineFeedback(null);
    try {
      const res = await fetch('/api/engines/cpu-profile', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          perfil_id: cpuDraft.id,
          max_lado_trabalho_px: cpuDraft.max_lado_trabalho_px,
          tamanho_bloco_px: cpuDraft.tamanho_bloco_px,
          num_threads_cpu: cpuDraft.num_threads_cpu,
          liberar_buffers_intermediarios: cpuDraft.liberar_buffers_intermediarios,
        }),
      });
      const data = await res.json();
      if (data.perfil_cpu_android) {
        setCpuDraft(data.perfil_cpu_android);
        setEngineFeedback(
          `Perfil CPU "${data.perfil_cpu_android.nome}" (${data.perfil_cpu_android.max_lado_trabalho_px}px · blocos ${data.perfil_cpu_android.tamanho_bloco_px}px · ${data.perfil_cpu_android.num_threads_cpu} threads) salvo em storage/engines_config.json.`,
        );
        onEnginesChanged?.();
      }
    } finally {
      setEngineBusyId(null);
    }
  };

  const handleTestCpuOptimization = async () => {
    setEngineBusyId('cpu_profile_test');
    setEngineFeedback(null);
    try {
      const res = await fetch('/api/engines/cpu-profile/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      const data: CpuProfileTestResult = await res.json();
      setCpuTestResult(data);
    } finally {
      setEngineBusyId(null);
    }
  };

  const testNewFunction = async () => {
    setFnFeedback(null);
    const res = await fetch('/api/functions/test', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        nome: fnName,
        codigo_funcional: fnCode,
        codigo_interface: fnUiCode,
        dependencias: fnDeps
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean),
      }),
    });
    const data = await res.json();
    setFnTestRes(data);
  };

  const applyNewFunction = async () => {
    const res = await fetch('/api/functions/apply', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        nome: fnName,
        descricao: fnDesc,
        codigo_funcional: fnCode,
        codigo_interface: fnUiCode,
        area_destino: fnArea,
        dependencias: fnDeps
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean),
      }),
    });
    const data = await res.json();
    if (data.aplicado) {
      setFnFeedback(
        `Função "${fnName}" validada, salva com backup (${data.backup_id}) e aplicada!`,
      );
      onFunctionsChanged();
    } else {
      setFnFeedback(data.erro || 'Erro ao aplicar nova função.');
    }
  };

  const orderedEngines: EngineModuleConfig[] = [
    ...ENGINE_ORDER.map((id) => localEngines[id]).filter(Boolean),
    ...Object.values(localEngines).filter((m) => !ENGINE_ORDER.includes(m.id)),
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-1 p-1 bg-neutral-100 dark:bg-slate-800 rounded-xl w-fit">
        {[
          { id: 'idades', label: 'Parâmetros por Idade (1–60)' },
          { id: 'motores', label: 'MOTORES DE TRANSFORMAÇÃO' },
          { id: 'nova_funcao', label: 'Criar Nova Função' },
          { id: 'backups', label: 'Backup e Restauração' },
          { id: 'bibliotecas', label: 'Bibliotecas e Android' },
          { id: 'documentacao', label: 'Documentação e ZIP' },
        ].map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setTab(item.id as SettingsTab)}
            className={`px-3 py-2 text-xs font-medium rounded-lg whitespace-nowrap transition-colors ${
              tab === item.id
                ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                : 'text-neutral-600 dark:text-slate-400 hover:text-neutral-900 dark:hover:text-slate-200'
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>

      {/* ABA 1: PARÂMETROS POR IDADE (1 A 60 ANOS) */}
      {tab === 'idades' && (
        <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
                Configurações → Parâmetros por Idade ({editAge}{' '}
                {editAge === 1 ? 'ano' : 'anos'})
              </h2>
              <p className="text-xs text-neutral-500 dark:text-slate-400 mt-0.5">
                Cada perfil de 1 a 60 anos é totalmente independente (regiões corporais + parâmetros dos motores avançados).
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={editAge}
                onChange={(e) => setEditAge(Number(e.target.value))}
                className="rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-3 py-2 text-xs font-mono"
              >
                {Array.from({ length: 60 }, (_, idx) => idx + 1).map((age) => (
                  <option key={age} value={age}>
                    Idade {age} {profiles[String(age)]?.personalizado ? '(Editado)' : ''}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={restoreAgeProfile}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-neutral-200 dark:border-slate-700"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Restaurar idade {editAge}
              </button>
              <button
                type="button"
                onClick={saveAgeProfile}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 text-white"
              >
                <Save className="w-3.5 h-3.5" />
                Salvar perfil
              </button>
            </div>
          </div>

          {ageFeedback && (
            <div className="p-3 rounded-lg bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-900 text-xs text-emerald-800 dark:text-emerald-300">
              {ageFeedback}
            </div>
          )}

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-neutral-200 dark:border-slate-800 text-neutral-500 dark:text-slate-400">
                  <th className="py-2 pr-3">Região</th>
                  <th className="py-2 pr-3">Largura</th>
                  <th className="py-2 pr-3">Altura</th>
                  <th className="py-2 pr-3">Desloc. Y</th>
                  <th className="py-2 pr-3">Intensidade</th>
                  <th className="py-2 pr-3">Limite def.</th>
                  <th className="py-2">Suavização</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100 dark:divide-slate-800 font-mono tabular-nums">
                {Object.entries(draftRegions).map(([grupo, params]) => (
                  <tr key={grupo}>
                    <td className="py-2 pr-3 font-sans font-medium capitalize text-neutral-900 dark:text-slate-100">
                      {grupo}
                    </td>
                    {(
                      [
                        'largura',
                        'altura',
                        'deslocamento_y',
                        'intensidade',
                        'limite_deformacao',
                        'suavizacao',
                      ] as const
                    ).map((field) => (
                      <td key={field} className="py-2 pr-3">
                        <input
                          type="number"
                          step="0.01"
                          value={params[field]}
                          onChange={(e) =>
                            setDraftRegions((prev) => ({
                              ...prev,
                              [grupo]: { ...prev[grupo], [field]: Number(e.target.value) },
                            }))
                          }
                          className="w-20 rounded border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-2 py-1 text-xs"
                        />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Parâmetros dos motores avançados para esta idade */}
          {Object.keys(draftMotores).length > 0 && (
            <div className="pt-4 border-t border-neutral-200 dark:border-slate-800 space-y-3">
              <div>
                <h3 className="text-sm font-semibold text-neutral-900 dark:text-slate-100">
                  Parâmetros de Rejuvenescimento Facial, Pele, Cabelo e Detalhes para {editAge} anos
                </h3>
                <p className="text-xs text-neutral-500 dark:text-slate-400">
                  Controlam diretamente a força dos módulos avançados quando esta idade alvo é escolhida.
                </p>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {Object.entries(draftMotores).map(([motorKey, params]) => (
                  <div
                    key={motorKey}
                    className="rounded-lg border border-neutral-200 dark:border-slate-800 bg-neutral-50/60 dark:bg-slate-800/40 p-3 space-y-2"
                  >
                    <div className="text-xs font-semibold capitalize text-neutral-900 dark:text-slate-100">
                      {motorKey.replace(/_/g, ' ')}
                    </div>
                    <div className="grid grid-cols-2 gap-2 text-xs">
                      {Object.entries(params).map(([paramKey, paramVal]) => {
                        if (typeof paramVal !== 'number') return null;
                        return (
                          <label key={paramKey} className="space-y-1">
                            <span className="block text-[11px] text-neutral-600 dark:text-slate-400">
                              {ROTULOS_PARAMETRO_MOTOR[paramKey] || paramKey}
                            </span>
                            <input
                              type="number"
                              step="0.02"
                              value={paramVal}
                              onChange={(e) =>
                                setDraftMotores((prev) => ({
                                  ...prev,
                                  [motorKey]: {
                                    ...prev[motorKey],
                                    [paramKey]: Number(e.target.value),
                                  },
                                }))
                              }
                              className="w-full rounded border border-neutral-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-2 py-1 text-xs font-mono"
                            />
                          </label>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* ABA: MOTORES DE TRANSFORMAÇÃO */}
      {tab === 'motores' && (
        <div className="space-y-4">
          <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
                Configurações → MOTORES DE TRANSFORMAÇÃO
              </h2>
              <p className="text-xs text-neutral-500 dark:text-slate-400 mt-0.5">
                Gerencie cada módulo do pipeline de processamento local, edite seus parâmetros, execute testes isolados com medição de memória ou abra o código-fonte real na Central.
              </p>
            </div>
            <button
              type="button"
              onClick={loadEngines}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs rounded-lg border border-neutral-200 dark:border-slate-700"
            >
              <Cpu className="w-3.5 h-3.5" />
              Atualizar estado real
            </button>
          </div>

          {engineFeedback && (
            <div className="p-3 rounded-lg bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-900 text-xs text-emerald-800 dark:text-emerald-300">
              {engineFeedback}
            </div>
          )}

          {/* PERFIL DE DESEMPENHO, BLOCOS E MEMÓRIA RAM EM CPU ANDROID */}
          <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-neutral-900 dark:text-slate-100">
                  Perfil de Otimização CPU Android e Memória RAM
                </h3>
                <p className="text-xs text-neutral-500 dark:text-slate-400 mt-0.5">
                  Controla o redimensionamento adaptativo de trabalho, tamanho dos blocos horizontais, threads de CPU e liberação progressiva de buffers.
                </p>
              </div>
              <span className="text-[11px] font-mono px-2 py-1 rounded bg-neutral-100 dark:bg-slate-800 text-neutral-700 dark:text-slate-300">
                ativo: {cpuDraft.id}
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
              {(
                ['rapido_cpu', 'equilibrado_cpu', 'alta_fidelidade_cpu'] as const
              ).map((pid) => {
                const preset = cpuProfilesMap[pid];
                const selected = cpuDraft.id === pid;
                return (
                  <button
                    key={pid}
                    type="button"
                    onClick={() => handleSelectCpuPreset(pid)}
                    className={`text-left p-3 rounded-lg border transition-colors ${
                      selected
                        ? 'border-blue-600 bg-blue-50/70 dark:bg-blue-950/30'
                        : 'border-neutral-200 dark:border-slate-800 hover:bg-neutral-50 dark:hover:bg-slate-800/50'
                    }`}
                  >
                    <div className="text-xs font-semibold text-neutral-900 dark:text-slate-100">
                      {preset?.nome || pid}
                    </div>
                    <div className="text-[11px] text-neutral-600 dark:text-slate-400 mt-1">
                      {preset
                        ? `Teto ${preset.max_lado_trabalho_px}px · Bloco ${preset.tamanho_bloco_px}px · ${preset.num_threads_cpu} threads`
                        : pid}
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <label className="space-y-1">
                <span className="block text-[11px] text-neutral-600 dark:text-slate-400">
                  Lado máx. trabalho (px)
                </span>
                <input
                  type="number"
                  min={256}
                  max={4096}
                  step={64}
                  value={cpuDraft.max_lado_trabalho_px}
                  onChange={(e) =>
                    setCpuDraft((prev) => ({
                      ...prev,
                      max_lado_trabalho_px: Number(e.target.value),
                    }))
                  }
                  className="w-full rounded border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-2.5 py-1.5 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="block text-[11px] text-neutral-600 dark:text-slate-400">
                  Tamanho do bloco (px)
                </span>
                <input
                  type="number"
                  min={64}
                  max={512}
                  step={32}
                  value={cpuDraft.tamanho_bloco_px}
                  onChange={(e) =>
                    setCpuDraft((prev) => ({
                      ...prev,
                      tamanho_bloco_px: Number(e.target.value),
                    }))
                  }
                  className="w-full rounded border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-2.5 py-1.5 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="block text-[11px] text-neutral-600 dark:text-slate-400">
                  Threads CPU (1–8)
                </span>
                <input
                  type="number"
                  min={1}
                  max={8}
                  step={1}
                  value={cpuDraft.num_threads_cpu}
                  onChange={(e) =>
                    setCpuDraft((prev) => ({
                      ...prev,
                      num_threads_cpu: Number(e.target.value),
                    }))
                  }
                  className="w-full rounded border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-2.5 py-1.5 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="block text-[11px] text-neutral-600 dark:text-slate-400">
                  Liberar buffers RAM
                </span>
                <select
                  value={cpuDraft.liberar_buffers_intermediarios ? 'true' : 'false'}
                  onChange={(e) =>
                    setCpuDraft((prev) => ({
                      ...prev,
                      liberar_buffers_intermediarios: e.target.value === 'true',
                    }))
                  }
                  className="w-full rounded border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-2.5 py-1.5 text-xs"
                >
                  <option value="true">Sim (recomendado)</option>
                  <option value="false">Não</option>
                </select>
              </label>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={engineBusyId === 'cpu_profile'}
                onClick={handleSaveCpuProfile}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg bg-blue-600 hover:bg-blue-700 text-white"
              >
                <Save className="w-3.5 h-3.5" />
                Salvar perfil CPU
              </button>
              <button
                type="button"
                disabled={engineBusyId === 'cpu_profile_test'}
                onClick={handleTestCpuOptimization}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-blue-600 text-blue-600 dark:text-blue-400"
              >
                <FlaskConical className="w-3.5 h-3.5" />
                Testar otimização CPU (tracemalloc)
              </button>
            </div>

            {cpuTestResult && (
              <div className="rounded-lg border border-neutral-200 dark:border-slate-800 bg-neutral-50 dark:bg-slate-800/50 p-3 text-xs space-y-2">
                <div className="font-semibold text-neutral-900 dark:text-slate-100">
                  Benchmark real dos 3 perfis CPU ({cpuTestResult.aprovado ? 'Aprovado' : 'Com alertas'}):
                </div>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-2 font-mono text-[11px]">
                  {cpuTestResult.resultados_perfis.map((r) => (
                    <div
                      key={r.perfil_id}
                      className="p-2 rounded border border-neutral-200 dark:border-slate-700 bg-white dark:bg-slate-900 space-y-0.5"
                    >
                      <div className="font-sans font-semibold text-neutral-900 dark:text-slate-100">
                        {r.nome}
                      </div>
                      <div>
                        Tempo: {r.tempo_ms} ms · Pico RAM: {r.pico_memoria_kb} KB
                      </div>
                      <div>
                        Grade: {r.resolucao_entrada.join('×')} → {r.resolucao_trabalho.join('×')}
                      </div>
                      <div>
                        Blocos: {r.blocos_processados} ({r.tamanho_bloco_px}px) · Threads: {r.threads_configuradas}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {orderedEngines.map((motor) => {
              const testRes = engineTestResults[motor.id];
              const currentDraft = paramDrafts[motor.id] || motor.parametros || {};
              const busy = engineBusyId === motor.id;
              return (
                <div
                  key={motor.id}
                  className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 space-y-3"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <h3 className="text-sm font-semibold text-neutral-900 dark:text-slate-100">
                          {motor.nome}
                        </h3>
                        <span
                          className={`text-[11px] font-mono px-2 py-0.5 rounded ${
                            motor.habilitado && !motor.estado.includes('aguardando') && !motor.estado.includes('ausente')
                              ? 'bg-emerald-100 dark:bg-emerald-950/60 text-emerald-800 dark:text-emerald-300'
                              : 'bg-neutral-100 dark:bg-slate-800 text-neutral-700 dark:text-slate-300'
                          }`}
                        >
                          {motor.estado}
                        </span>
                      </div>
                      <p className="text-xs text-neutral-600 dark:text-slate-400">
                        {motor.finalidade}
                      </p>
                    </div>

                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => handleToggleEngine(motor)}
                      className={`inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg shrink-0 ${
                        motor.habilitado
                          ? 'bg-emerald-600 text-white hover:bg-emerald-700'
                          : 'border border-neutral-300 dark:border-slate-700 text-neutral-700 dark:text-slate-300'
                      }`}
                    >
                      <Power className="w-3.5 h-3.5" />
                      {motor.habilitado ? 'Ativo' : 'Desativado'}
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] rounded-lg bg-neutral-50 dark:bg-slate-800/50 p-2.5">
                    <div>
                      <span className="font-semibold text-neutral-700 dark:text-slate-300">
                        Tecnologia:{' '}
                      </span>
                      <span className="text-neutral-600 dark:text-slate-400">
                        {motor.tecnologia}
                      </span>
                    </div>
                    <div>
                      <span className="font-semibold text-neutral-700 dark:text-slate-300">
                        Biblioteca/Modelo:{' '}
                      </span>
                      <span className="text-neutral-600 dark:text-slate-400">
                        {motor.biblioteca_modelo}
                      </span>
                    </div>
                    <div>
                      <span className="font-semibold text-neutral-700 dark:text-slate-300">
                        Android CPU:{' '}
                      </span>
                      <span className="text-neutral-600 dark:text-slate-400">
                        {motor.compatibilidade_android}
                      </span>
                    </div>
                    <div>
                      <span className="font-semibold text-neutral-700 dark:text-slate-300">
                        Arquivo:{' '}
                      </span>
                      <span className="font-mono text-neutral-600 dark:text-slate-400">
                        {motor.arquivo_codigo}
                        {motor.aceleracao_atual ? ` · ${motor.aceleracao_atual}` : ''}
                      </span>
                    </div>
                  </div>

                  {motor.diagnostico_ia_local && (
                    <div className="rounded-lg border border-amber-200 dark:border-amber-900 bg-amber-50/70 dark:bg-amber-950/30 p-2.5 text-[11px] space-y-2 text-amber-900 dark:text-amber-200">
                      <div className="font-semibold">
                        Diagnóstico honesto da Ponte IA Local:
                      </div>
                      <div className="font-mono">
                        onnxruntime: {motor.diagnostico_ia_local.tem_onnxruntime ? 'instalado' : 'ausente'} ·{' '}
                        tflite: {motor.diagnostico_ia_local.tem_tflite ? 'instalado' : 'ausente'} ·{' '}
                        modelos em models/local_ai/: {motor.diagnostico_ia_local.modelos_encontrados.length}
                      </div>
                      <div>{motor.diagnostico_ia_local.mensagem}</div>
                      {motor.diagnostico_ia_local.modelos_avaliados &&
                        motor.diagnostico_ia_local.modelos_avaliados.length > 0 && (
                          <div className="pt-1.5 border-t border-amber-200/70 dark:border-amber-900/60 space-y-1.5">
                            <div className="font-semibold text-[10px] uppercase tracking-wide">
                              Catálogo real auditado (licença, peso, RAM e compatibilidade CPU):
                            </div>
                            <div className="grid grid-cols-1 gap-1.5">
                              {motor.diagnostico_ia_local.modelos_avaliados.map((mod) => (
                                <div
                                  key={mod.id}
                                  className="rounded border border-amber-200/80 dark:border-amber-900/60 bg-white/70 dark:bg-slate-900/50 p-2 text-[10px] space-y-0.5"
                                >
                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <span className="font-semibold text-neutral-900 dark:text-slate-100">
                                      {mod.nome}
                                    </span>
                                    <span
                                      className={`font-mono font-medium ${
                                        mod.viavel_android_cpu
                                          ? 'text-emerald-700 dark:text-emerald-300'
                                          : 'text-red-700 dark:text-red-300'
                                      }`}
                                    >
                                      {mod.viavel_android_cpu ? 'Viável Android CPU' : 'Inviável Android CPU'} ·{' '}
                                      {mod.estado_peso === 'runtime_faltando' || mod.status_real === 'presente_sem_runtime'
                                        ? `Presente (runtime faltando${mod.tamanho_real_mb ? `, ${mod.tamanho_real_mb} MB` : ''})`
                                        : mod.presente_em_disco
                                          ? `Presente (${mod.tamanho_real_mb} MB)`
                                          : 'Ausente'}
                                    </span>
                                  </div>
                                  <div className="font-mono text-neutral-600 dark:text-slate-400">
                                    {mod.caminho_esperado || mod.arquivo_esperado || mod.id} · Lic:{' '}
                                    {mod.licenca || '—'} · Disco: ~{mod.tamanho_estimado_mb} MB · RAM: ~{mod.ram_estimada_mb} MB
                                  </div>
                                  <div className="text-neutral-700 dark:text-slate-300">{mod.descricao}</div>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      {motor.diagnostico_ia_local.matriz_capacidades && (
                        <div className="pt-1.5 border-t border-amber-200/70 dark:border-amber-900/60 space-y-1 text-[10px]">
                          <div>
                            <strong>Implementado em CPU:</strong>{' '}
                            {motor.diagnostico_ia_local.matriz_capacidades.efetivamente_implementada[0]}
                          </div>
                          <div>
                            <strong>Depende de pesos .onnx/.tflite:</strong>{' '}
                            {motor.diagnostico_ia_local.matriz_capacidades.depende_de_modelos_adicionais[0]}
                          </div>
                          <div>
                            <strong>Incompatível com Android CPU:</strong>{' '}
                            {motor.diagnostico_ia_local.matriz_capacidades.incompativel_com_hardware_cpu_android[1]}
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Parâmetros editáveis do motor */}
                  {Object.keys(currentDraft).length > 0 && (
                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 pt-1 text-xs">
                      {Object.entries(currentDraft).map(([pkey, pval]) => (
                        <label key={pkey} className="space-y-1">
                          <span className="block text-[11px] text-neutral-600 dark:text-slate-400 truncate">
                            {ROTULOS_PARAMETRO_MOTOR[pkey] || pkey}
                          </span>
                          {typeof pval === 'boolean' ? (
                            <select
                              value={pval ? 'true' : 'false'}
                              onChange={(e) =>
                                setParamDrafts((prev) => ({
                                  ...prev,
                                  [motor.id]: {
                                    ...prev[motor.id],
                                    [pkey]: e.target.value === 'true',
                                  },
                                }))
                              }
                              className="w-full rounded border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-2 py-1 text-xs"
                            >
                              <option value="true">Sim</option>
                              <option value="false">Não</option>
                            </select>
                          ) : (
                            <input
                              type="number"
                              step="0.05"
                              value={Number(pval)}
                              onChange={(e) =>
                                setParamDrafts((prev) => ({
                                  ...prev,
                                  [motor.id]: {
                                    ...prev[motor.id],
                                    [pkey]: Number(e.target.value),
                                  },
                                }))
                              }
                              className="w-full rounded border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-2 py-1 text-xs font-mono"
                            />
                          )}
                        </label>
                      ))}
                    </div>
                  )}

                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => handleSaveEngineParams(motor.id)}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg bg-blue-600 hover:bg-blue-700 text-white"
                    >
                      <Save className="w-3.5 h-3.5" />
                      Salvar parâmetros
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => handleTestEngineModule(motor.id)}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-blue-600 text-blue-600 dark:text-blue-400"
                    >
                      <FlaskConical className="w-3.5 h-3.5" />
                      Testar módulo
                    </button>
                    {onOpenCodeFile && (
                      <button
                        type="button"
                        onClick={() => onOpenCodeFile(motor.arquivo_codigo)}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-neutral-300 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
                      >
                        <Code2 className="w-3.5 h-3.5" />
                        Personalizar código
                      </button>
                    )}
                  </div>

                  {testRes && (
                    <div
                      className={`p-2.5 rounded-lg border text-xs space-y-1 ${
                        testRes.aprovado
                          ? 'bg-emerald-50/70 dark:bg-emerald-950/30 border-emerald-200 dark:border-emerald-900 text-emerald-900 dark:text-emerald-200'
                          : 'bg-red-50/70 dark:bg-red-950/30 border-red-200 dark:border-red-900 text-red-900 dark:text-red-200'
                      }`}
                    >
                      <div className="flex items-center justify-between font-semibold">
                        <span>{testRes.aprovado ? 'Módulo aprovado' : 'Falha no teste'}</span>
                        <span className="font-mono text-[11px]">
                          {testRes.tempo_ms} ms · Pico: {testRes.pico_memoria_kb} KB
                        </span>
                      </div>
                      <div>{testRes.detalhes}</div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* ABA: CRIAR NOVA FUNÇÃO */}
      {tab === 'nova_funcao' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-7 border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 space-y-4">
            <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
              Criar Nova Função
            </h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="font-medium">Nome da função</span>
                <input
                  type="text"
                  value={fnName}
                  onChange={(e) => setFnName(e.target.value)}
                  placeholder="Ex.: Simetria Lateral"
                  className="w-full rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-3 py-2"
                />
              </label>
              <label className="space-y-1">
                <span className="font-medium">Área onde deve aparecer</span>
                <select
                  value={fnArea}
                  onChange={(e) => setFnArea(e.target.value)}
                  className="w-full rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-3 py-2"
                >
                  <option value="estudio">Tela Principal (Estúdio)</option>
                  <option value="relatorios">Relatórios</option>
                  <option value="configuracoes">Configurações</option>
                </select>
              </label>
              <label className="space-y-1 sm:col-span-2">
                <span className="font-medium">O que a função deve fazer</span>
                <input
                  type="text"
                  value={fnDesc}
                  onChange={(e) => setFnDesc(e.target.value)}
                  placeholder="Descrição clara para uso futuro e documentação"
                  className="w-full rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-3 py-2"
                />
              </label>
              <label className="space-y-1 sm:col-span-2">
                <span className="font-medium">Dependências (separadas por vírgula)</span>
                <input
                  type="text"
                  value={fnDeps}
                  onChange={(e) => setFnDeps(e.target.value)}
                  className="w-full rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-3 py-2 font-mono"
                />
              </label>
            </div>

            <div className="space-y-1 text-xs">
              <span className="font-medium">Código funcional (Python)</span>
              <textarea
                value={fnCode}
                onChange={(e) => {
                  setFnCode(e.target.value);
                  setFnTestRes(null);
                }}
                className="w-full h-40 font-mono text-xs p-3 rounded-lg border border-neutral-200 dark:border-slate-700 bg-slate-950 text-slate-100"
              />
            </div>

            <div className="space-y-1 text-xs">
              <span className="font-medium">Código da interface (Kivy opcional)</span>
              <textarea
                value={fnUiCode}
                onChange={(e) => {
                  setFnUiCode(e.target.value);
                  setFnTestRes(null);
                }}
                placeholder="# Opcional: classe/widget Kivy caso a função possua interface própria"
                className="w-full h-28 font-mono text-xs p-3 rounded-lg border border-neutral-200 dark:border-slate-700 bg-slate-950 text-slate-100"
              />
            </div>

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={testNewFunction}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-blue-600 text-blue-600 dark:text-blue-400"
              >
                <FlaskConical className="w-3.5 h-3.5" />
                Testar função
              </button>
              <button
                type="button"
                disabled={!fnTestRes?.aprovado}
                onClick={applyNewFunction}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 disabled:opacity-40 text-white"
              >
                <PlusCircle className="w-3.5 h-3.5" />
                Aplicar ao aplicativo (com backup)
              </button>
            </div>

            {fnTestRes && (
              <div className="p-3 rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 text-xs space-y-1">
                <div className="font-medium">
                  {fnTestRes.aprovado ? 'Validação aprovada!' : 'Erro de sintaxe encontrado'}
                </div>
                {fnTestRes.aviso_apk && <div>{fnTestRes.aviso_apk}</div>}
                {fnTestRes.teste_funcional?.erros?.map((e, i) => (
                  <div key={i} className="text-red-600 font-mono">
                    {e}
                  </div>
                ))}
              </div>
            )}

            {fnFeedback && (
              <div className="p-3 rounded-lg bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-900 text-xs text-emerald-800 dark:text-emerald-300">
                {fnFeedback}
              </div>
            )}
          </div>

          <div className="lg:col-span-5 border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 space-y-3">
            <h3 className="text-sm font-semibold text-neutral-900 dark:text-slate-100">
              Pré-visualização e Funções Registradas ({customFunctions.length})
            </h3>
            {fnName.trim() && (
              <div className="p-3 rounded-lg border border-dashed border-blue-400 bg-blue-50/40 dark:bg-blue-950/20 text-xs space-y-1">
                <div className="text-[11px] text-blue-600 dark:text-blue-400 font-medium">
                  Prévia na área: {fnArea}
                </div>
                <div className="font-semibold">{fnName}</div>
                <div className="text-neutral-600 dark:text-slate-400">
                  {fnDesc || 'Sem descrição'}
                </div>
              </div>
            )}
            <div className="divide-y divide-neutral-100 dark:divide-slate-800 text-xs">
              {customFunctions.length === 0 ? (
                <p className="text-neutral-500 dark:text-slate-400 py-4">
                  Nenhuma função extra criada ainda.
                </p>
              ) : (
                customFunctions.map((f) => (
                  <div key={f.slug} className="py-2.5 space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="font-medium text-neutral-900 dark:text-slate-100">
                        {f.nome}
                      </span>
                      <span className="font-mono text-[11px] text-neutral-500">
                        {f.area_destino}
                      </span>
                    </div>
                    <p className="text-neutral-600 dark:text-slate-400">{f.descricao}</p>
                    <div className="font-mono text-[11px] text-neutral-500">
                      {f.caminho_funcional}{' '}
                      {f.requer_recompilacao_apk ? '· Requer novo APK' : ''}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {/* ABA: BACKUP E RESTAURAÇÃO */}
      {tab === 'backups' && (
        <div className="space-y-4">
          <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 flex flex-wrap items-center justify-between gap-4">
            <div className="space-y-1">
              <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
                Backup, Restauração e Ponto de Recuperação
              </h2>
              <p className="text-xs text-neutral-500 dark:text-slate-400">
                Última versão estável protegida:{' '}
                <span className="font-mono">
                  {recoveryInfo?.ultima_versao_estavel_id || 'Nenhuma'}
                </span>
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={backupCategory}
                onChange={(e) => setBackupCategory(e.target.value)}
                className="rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-3 py-2 text-xs"
              >
                <option value="completo">Aplicativo completo</option>
                <option value="principal">Código principal</option>
                <option value="motor">Motores de imagem e módulos</option>
                <option value="funcoes">Funções</option>
                <option value="interfaces">Interfaces</option>
                <option value="configuracoes">Configurações e parâmetros</option>
                <option value="dependencias">Dependências</option>
              </select>
              <button
                type="button"
                onClick={async () => {
                  const res = await fetch('/api/backups/create', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                      categoria: backupCategory,
                      motivo: `Backup manual (${backupCategory})`,
                      marcar_estavel: backupCategory === 'completo',
                    }),
                  });
                  const data = await res.json();
                  setBackupFeedback(`Backup criado: ${data.backup?.id}`);
                  loadBackups();
                }}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 text-white"
              >
                <Archive className="w-3.5 h-3.5" />
                Criar backup manual
              </button>
              <button
                type="button"
                onClick={async () => {
                  const res = await fetch('/api/backups/recover-stable', { method: 'POST' });
                  const data = await res.json();
                  setBackupFeedback(`Recuperação concluída: ${data.backup_restaurado}`);
                  loadBackups();
                }}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-amber-500 text-amber-700 dark:text-amber-300"
              >
                <ShieldCheck className="w-3.5 h-3.5" />
                Recuperar última versão estável
              </button>
            </div>
          </div>

          {backupFeedback && (
            <div className="p-3 rounded-lg bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-900 text-xs text-emerald-800 dark:text-emerald-300">
              {backupFeedback}
            </div>
          )}

          <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 divide-y divide-neutral-100 dark:divide-slate-800">
            {backups.map((b) => (
              <div
                key={b.id}
                className="p-4 flex flex-wrap items-center justify-between gap-4 text-xs"
              >
                <div className="space-y-1">
                  <div className="font-mono font-semibold text-neutral-900 dark:text-slate-100">
                    {b.id} · {b.categoria} ({b.origem})
                  </div>
                  <div className="text-neutral-600 dark:text-slate-400">
                    {b.criado_em} — {b.motivo}
                  </div>
                  <div className="font-mono text-[11px] text-neutral-500 dark:text-slate-400">
                    {b.arquivos.length} arquivo(s):{' '}
                    {b.arquivos
                      .map((a) => a.caminho)
                      .slice(0, 4)
                      .join(', ')}
                    {b.arquivos.length > 4 ? '...' : ''}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={async () => {
                    const res = await fetch('/api/backups/restore', {
                      method: 'POST',
                      headers: { 'Content-Type': 'application/json' },
                      body: JSON.stringify({ backup_id: b.id }),
                    });
                    const data = await res.json();
                    setBackupFeedback(
                      `Restaurado backup ${data.backup_restaurado} (${data.arquivos_restaurados?.length || 0} arquivo(s)).`,
                    );
                    loadBackups();
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-neutral-300 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Restaurar esta versão
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ABA: GERENCIAMENTO DE BIBLIOTECAS E MATRIZ ANDROID CPU */}
      {tab === 'bibliotecas' && (
        <div className="space-y-4">
          <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
                  Bibliotecas Python e Compatibilidade Android
                </h2>
                <p className="text-xs text-neutral-500 dark:text-slate-400 mt-0.5">
                  Python detectado neste servidor:{' '}
                  <span className="font-mono">{pythonVer}</span>
                </p>
              </div>
            </div>

            <div className="p-3 rounded-lg bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-900 text-xs text-amber-900 dark:text-amber-200">
              {libAviso}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-neutral-200 dark:border-slate-800 text-neutral-500 dark:text-slate-400">
                    <th className="py-2 pr-3">Biblioteca</th>
                    <th className="py-2 pr-3">Versão req.</th>
                    <th className="py-2 pr-3">Estado neste ambiente</th>
                    <th className="py-2 pr-3">Finalidade e Arquivos</th>
                    <th className="py-2">Compatibilidade Android / Notas</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100 dark:divide-slate-800">
                  {libraries.map((lib) => (
                    <tr key={lib.nome}>
                      <td className="py-2.5 pr-3 font-mono font-semibold">{lib.nome}</td>
                      <td className="py-2.5 pr-3 font-mono tabular-nums">
                        {lib.versao_especificada}
                      </td>
                      <td className="py-2.5 pr-3 font-mono">
                        {lib.versao_instalada
                          ? `Instalada (${lib.versao_instalada})`
                          : lib.estado === 'opcional_nao_instalado'
                            ? 'Opcional não instalado'
                            : 'Empacotada via Buildozer'}
                      </td>
                      <td className="py-2.5 pr-3">
                        <div>{lib.finalidade}</div>
                        <div className="font-mono text-[11px] text-neutral-500">
                          {lib.arquivos.join(', ')}
                        </div>
                      </td>
                      <td className="py-2.5">
                        <div>{lib.compatibilidade_android}</div>
                        <div className="text-[11px] text-neutral-500 mt-0.5">
                          {lib.erros_conhecidos}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {matrixAndroid.length > 0 && (
            <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 space-y-3">
              <div>
                <h3 className="text-sm font-semibold text-neutral-900 dark:text-slate-100">
                  Comparação Honesta de Bibliotecas e Modelos para Android em CPU
                </h3>
                <p className="text-xs text-neutral-500 dark:text-slate-400">
                  Avaliação técnica real de viabilidade, tamanho do APK e consumo de RAM em smartphone sem GPU dedicada ou nuvem.
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-neutral-200 dark:border-slate-800 text-neutral-500 dark:text-slate-400">
                      <th className="py-2 pr-3">Categoria</th>
                      <th className="py-2 pr-3">Exemplos</th>
                      <th className="py-2 pr-3">Viabilidade CPU Android</th>
                      <th className="py-2 pr-3">Impacto APK</th>
                      <th className="py-2 pr-3">RAM estimada</th>
                      <th className="py-2">Observação técnica</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-neutral-100 dark:divide-slate-800">
                    {matrixAndroid.map((row) => (
                      <tr key={row.categoria}>
                        <td className="py-2 pr-3 font-semibold text-neutral-900 dark:text-slate-100">
                          {row.categoria}
                        </td>
                        <td className="py-2 pr-3 font-mono text-[11px]">{row.exemplos}</td>
                        <td className="py-2 pr-3 font-medium">{row.viabilidade_android_cpu}</td>
                        <td className="py-2 pr-3 font-mono text-[11px]">{row.impacto_apk}</td>
                        <td className="py-2 pr-3 font-mono text-[11px]">{row.ram_estimada}</td>
                        <td className="py-2 text-neutral-600 dark:text-slate-400">
                          {row.observacao}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ABA: DOCUMENTAÇÃO E EXPORTAÇÃO ZIP */}
      {tab === 'documentacao' && (
        <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
                Documentação e Contexto do Aplicativo
              </h2>
              <p className="text-xs text-neutral-500 dark:text-slate-400 mt-0.5">
                Gera um pacote ZIP com todos os códigos reais e documentação atualizada (sem fotos pessoais ou tokens).
              </p>
            </div>
            <a
              href="/api/export/zip"
              download="studio_android_cpu_pacote_completo.zip"
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 text-white"
            >
              <Download className="w-4 h-4" />
              Gerar Pacote Completo ZIP
            </a>
          </div>

          <pre className="p-4 rounded-lg border border-neutral-200 dark:border-slate-800 bg-neutral-50 dark:bg-slate-950 text-xs whitespace-pre-wrap leading-relaxed">
            {docsContent}
          </pre>
        </div>
      )}
    </div>
  );
};
