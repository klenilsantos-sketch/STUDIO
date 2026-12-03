import React, { useEffect, useMemo, useState } from 'react';
import {
  CheckCircle2,
  Code2,
  Copy,
  Cpu,
  FileText,
  FlaskConical,
  GitCompare,
  History,
  Layers,
  RefreshCw,
  RotateCcw,
  Save,
  Search,
  ShieldAlert,
  ShieldCheck,
  Wrench,
} from 'lucide-react';
import type {
  EngineFileInspection,
  EngineFunctionDoc,
  EngineStatus,
  EngineTestResult,
  EngineVersionEntry,
  ProjectFileMeta,
} from '../types/studio';

interface CustomizationCenterPanelProps {
  onFilesUpdated: () => void;
  initialFilePath?: string | null;
  onConsumeInitialFilePath?: () => void;
}

type CenterMainTab = 'motor' | 'arquivos';
type MotorSubTab = 'funcoes' | 'restricoes' | 'codigo' | 'versoes';
type EngineFilePath =
  | 'engine/age_model.py'
  | 'engine/age_engine.py'
  | 'engine/segmentation.py'
  | 'engine/facial_rejuvenation.py'
  | 'engine/skin_reconstruction.py'
  | 'engine/hair_engine.py'
  | 'engine/body_proportions.py'
  | 'engine/detail_reconstruction.py'
  | 'engine/quality_evaluator.py'
  | 'engine/local_ai_bridge.py';

const MOTOR_FILES: Array<{ path: EngineFilePath; label: string; desc: string }> = [
  {
    path: 'engine/age_model.py',
    label: 'age_model.py',
    desc: 'Base geométrica, malha, proteção e 16 restrições',
  },
  {
    path: 'engine/age_engine.py',
    label: 'age_engine.py',
    desc: 'Orquestrador em 15 etapas (generate_age_image)',
  },
  {
    path: 'engine/segmentation.py',
    label: 'segmentation.py',
    desc: 'Segmentação YCbCr pele, rugas, cabelo e validação',
  },
  {
    path: 'engine/facial_rejuvenation.py',
    label: 'facial_rejuvenation.py',
    desc: 'Processamento facial bidirecional (2 escalas, sulcos)',
  },
  {
    path: 'engine/skin_reconstruction.py',
    label: 'skin_reconstruction.py',
    desc: 'Tratamento e reconstrução da pele (bilateral e luz)',
  },
  {
    path: 'engine/hair_engine.py',
    label: 'hair_engine.py',
    desc: 'Motor capilar bidirecional (fios, prateamento, brilho)',
  },
  {
    path: 'engine/body_proportions.py',
    label: 'body_proportions.py',
    desc: 'Proporções corporais (15 grupos incl. tornozelos)',
  },
  {
    path: 'engine/detail_reconstruction.py',
    label: 'detail_reconstruction.py',
    desc: 'Detalhes reais com recusa anti-alucinação',
  },
  {
    path: 'engine/quality_evaluator.py',
    label: 'quality_evaluator.py',
    desc: 'Avaliador automático de qualidade e bloqueios',
  },
  {
    path: 'engine/local_ai_bridge.py',
    label: 'local_ai_bridge.py',
    desc: 'Ponte opcional ONNX/TFLite INT8 e matriz de capacidades',
  },
];

const MOTOR_FILE_SET = new Set<string>(MOTOR_FILES.map((m) => m.path));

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

export const CustomizationCenterPanel: React.FC<CustomizationCenterPanelProps> = ({
  onFilesUpdated,
  initialFilePath,
  onConsumeInitialFilePath,
}) => {
  const [mainTab, setMainTab] = useState<CenterMainTab>('motor');
  const [motorSubTab, setMotorSubTab] = useState<MotorSubTab>('funcoes');

  // --- Estado dedicado do EDITOR DO MOTOR DE GERAÇÃO DE IMAGENS (10 arquivos) ---
  const [activeMotorFile, setActiveMotorFile] = useState<EngineFilePath>('engine/age_model.py');
  const [motorDiskCodes, setMotorDiskCodes] = useState<Record<string, string>>({});
  const [motorDraftCodes, setMotorDraftCodes] = useState<Record<string, string>>({});
  const [motorInspections, setMotorInspections] = useState<
    Record<string, EngineFileInspection | null>
  >({});

  const [engineStatus, setEngineStatus] = useState<EngineStatus | null>(null);
  const [engineVersions, setEngineVersions] = useState<EngineVersionEntry[]>([]);

  const [funcSearch, setFuncSearch] = useState<string>('');
  const [ruleSearch, setRuleSearch] = useState<string>('');
  const [codeSearch, setCodeSearch] = useState<string>('');
  const [selectedFuncName, setSelectedFuncName] = useState<string>('');
  const [editingSingleFunc, setEditingSingleFunc] = useState<boolean>(false);
  const [singleFuncCode, setSingleFuncCode] = useState<string>('');

  const [engineTestResult, setEngineTestResult] = useState<EngineTestResult | null>(null);
  const [moduleSyntaxTest, setModuleSyntaxTest] = useState<{
    aprovado: boolean;
    mensagem?: string;
    erros?: string[];
  } | null>(null);
  const [applyReason, setApplyReason] = useState<string>('Ajuste personalizado no Motor de Geração');
  const [motorFeedback, setMotorFeedback] = useState<string | null>(null);
  const [motorLoading, setMotorLoading] = useState<boolean>(false);

  const [diffResult, setDiffResult] = useState<{
    tem_diferencas: boolean;
    adicoes: number;
    remocoes: number;
    diff_texto: string;
  } | null>(null);
  const [diffCompareTarget, setDiffCompareTarget] = useState<string>('disco');

  // --- Estado da aba "Todos os Arquivos do Projeto" ---
  const [files, setFiles] = useState<ProjectFileMeta[]>([]);
  const [fileListFilter, setFileListFilter] = useState<string>('');
  const [selectedPath, setSelectedPath] = useState<string>('app/masks_manager.py');
  const [codeContent, setCodeContent] = useState<string>('');
  const [originalContent, setOriginalContent] = useState<string>('');
  const [fileInspection, setFileInspection] = useState<EngineFileInspection | null>(null);
  const [pairPath, setPairPath] = useState<string | null>(null);
  const [pairCodeContent, setPairCodeContent] = useState<string>('');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [versionTitle, setVersionTitle] = useState<string>('Versão personalizada');
  const [testResult, setTestResult] = useState<{
    aprovado: boolean;
    mensagem?: string;
    erros?: string[];
  } | null>(null);
  const [pairTestResult, setPairTestResult] = useState<{
    aprovado: boolean;
    mensagem?: string;
    erros?: string[];
  } | null>(null);
  const [suiteOutput, setSuiteOutput] = useState<{
    aprovado: boolean;
    saida: string;
    erros: string;
  } | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(false);

  const inspectFile = async (
    caminho: string,
    code?: string,
  ): Promise<EngineFileInspection | null> => {
    const res = await fetch('/api/files/inspect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: caminho, code }),
    });
    if (!res.ok) return null;
    return res.json();
  };

  const loadSingleMotorFile = async (filePath: EngineFilePath) => {
    const [readRes, insp] = await Promise.all([
      fetch(`/api/files/read?path=${encodeURIComponent(filePath)}`),
      inspectFile(filePath),
    ]);
    const data = await readRes.json();
    const content = data.content || '';
    setMotorDiskCodes((prev) => ({ ...prev, [filePath]: content }));
    setMotorDraftCodes((prev) => ({ ...prev, [filePath]: content }));
    setMotorInspections((prev) => ({ ...prev, [filePath]: insp }));
    return { content, insp };
  };

  const loadEngineWorkspace = async () => {
    const [modelReadRes, engineReadRes, statusRes, versionsRes] = await Promise.all([
      fetch(`/api/files/read?path=${encodeURIComponent('engine/age_model.py')}`),
      fetch(`/api/files/read?path=${encodeURIComponent('engine/age_engine.py')}`),
      fetch('/api/engine/status'),
      fetch('/api/engine/versions'),
    ]);
    const modelData = await modelReadRes.json();
    const engineData = await engineReadRes.json();
    const statusData = await statusRes.json();
    const versionsData = await versionsRes.json();

    const codM = modelData.content || '';
    const codE = engineData.content || '';
    setMotorDiskCodes((prev) => ({
      ...prev,
      'engine/age_model.py': codM,
      'engine/age_engine.py': codE,
    }));
    setMotorDraftCodes((prev) => ({
      ...prev,
      'engine/age_model.py': codM,
      'engine/age_engine.py': codE,
    }));
    if (statusData && statusData.versao_ativa) setEngineStatus(statusData);
    if (versionsData && versionsData.versions) setEngineVersions(versionsData.versions);

    const [inspM, inspE] = await Promise.all([
      inspectFile('engine/age_model.py', codM),
      inspectFile('engine/age_engine.py', codE),
    ]);
    setMotorInspections((prev) => ({
      ...prev,
      'engine/age_model.py': inspM,
      'engine/age_engine.py': inspE,
    }));
    if (inspM && inspM.funcoes_detalhadas.length > 0 && !selectedFuncName) {
      setSelectedFuncName(inspM.funcoes_detalhadas[0].nome_completo);
      setSingleFuncCode(inspM.funcoes_detalhadas[0].codigo_funcao);
    }
  };

  const loadFiles = async () => {
    const res = await fetch('/api/files');
    const data = await res.json();
    if (data.files) {
      setFiles(data.files);
    }
  };

  const openFile = async (caminho: string, metaList?: ProjectFileMeta[]) => {
    setSelectedPath(caminho);
    setTestResult(null);
    setPairTestResult(null);
    setFeedback(null);
    const [readRes, insp] = await Promise.all([
      fetch(`/api/files/read?path=${encodeURIComponent(caminho)}`),
      inspectFile(caminho),
    ]);
    const data = await readRes.json();
    setCodeContent(data.content || '');
    setOriginalContent(data.content || '');
    setFileInspection(insp);

    const list = metaList || files;
    const meta = list.find((f) => f.caminho === caminho);
    const paired = meta?.par_interface || meta?.par_funcional || null;
    setPairPath(paired || null);
    if (paired) {
      const resPair = await fetch(`/api/files/read?path=${encodeURIComponent(paired)}`);
      const dataPair = await resPair.json();
      setPairCodeContent(dataPair.content || '');
    } else {
      setPairCodeContent('');
    }
  };

  const handleSelectMotorFile = async (file: EngineFilePath) => {
    setActiveMotorFile(file);
    setEditingSingleFunc(false);
    setModuleSyntaxTest(null);
    setMotorFeedback(null);
    let insp = motorInspections[file];
    if (!insp || motorDiskCodes[file] === undefined) {
      const loaded = await loadSingleMotorFile(file);
      insp = loaded.insp;
    }
    if (insp && insp.funcoes_detalhadas.length > 0) {
      setSelectedFuncName(insp.funcoes_detalhadas[0].nome_completo);
      setSingleFuncCode(insp.funcoes_detalhadas[0].codigo_funcao);
    } else {
      setSelectedFuncName('');
      setSingleFuncCode('');
    }
  };

  useEffect(() => {
    (async () => {
      await loadEngineWorkspace();
      const res = await fetch('/api/files');
      const data = await res.json();
      if (data.files) {
        setFiles(data.files);
        await openFile('app/masks_manager.py', data.files);
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!initialFilePath) return;
    if (MOTOR_FILE_SET.has(initialFilePath)) {
      setMainTab('motor');
      handleSelectMotorFile(initialFilePath as EngineFilePath);
    } else {
      setMainTab('arquivos');
      openFile(initialFilePath);
    }
    onConsumeInitialFilePath?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialFilePath]);

  const draftModelCode = motorDraftCodes['engine/age_model.py'] || '';
  const draftEngineCode = motorDraftCodes['engine/age_engine.py'] || '';
  const diskModelCode = motorDiskCodes['engine/age_model.py'] || '';
  const diskEngineCode = motorDiskCodes['engine/age_engine.py'] || '';

  const currentMotorCode = motorDraftCodes[activeMotorFile] || '';
  const currentDiskMotorCode = motorDiskCodes[activeMotorFile] || '';
  const currentMotorInspection = motorInspections[activeMotorFile] || null;
  const modelInspection = motorInspections['engine/age_model.py'] || null;

  const isCoreMotorFile =
    activeMotorFile === 'engine/age_model.py' || activeMotorFile === 'engine/age_engine.py';

  const hasMotorDraftChanges = Object.keys(motorDraftCodes).some(
    (key) => (motorDraftCodes[key] || '') !== (motorDiskCodes[key] || ''),
  );

  const setActiveDraftCode = (nextCode: string) => {
    setEngineTestResult(null);
    setModuleSyntaxTest(null);
    setMotorDraftCodes((prev) => ({ ...prev, [activeMotorFile]: nextCode }));
  };

  const filteredMotorFunctions = useMemo(() => {
    const lista = currentMotorInspection?.funcoes_detalhadas || [];
    const q = funcSearch.trim().toLowerCase();
    if (!q) return lista;
    return lista.filter(
      (fn) =>
        fn.nome_completo.toLowerCase().includes(q) ||
        fn.docstring_completa.toLowerCase().includes(q) ||
        fn.codigo_funcao.toLowerCase().includes(q),
    );
  }, [currentMotorInspection, funcSearch]);

  const selectedFunctionDoc: EngineFunctionDoc | null = useMemo(() => {
    const lista = currentMotorInspection?.funcoes_detalhadas || [];
    return (
      lista.find((f) => f.nome_completo === selectedFuncName) ||
      filteredMotorFunctions[0] ||
      lista[0] ||
      null
    );
  }, [currentMotorInspection, selectedFuncName, filteredMotorFunctions]);

  const filteredRestrictions = useMemo(() => {
    const lista = modelInspection?.restricoes || [];
    const q = ruleSearch.trim().toLowerCase();
    if (!q) return lista;
    return lista.filter(
      (r) =>
        r.titulo.toLowerCase().includes(q) ||
        r.o_que_impede.toLowerCase().includes(q) ||
        r.por_que_existe.toLowerCase().includes(q) ||
        r.funcao_que_aplica.toLowerCase().includes(q),
    );
  }, [modelInspection, ruleSearch]);

  const motorSearchLines = useMemo(() => {
    if (!codeSearch.trim()) return [];
    const q = codeSearch.toLowerCase();
    return currentMotorCode
      .split('\n')
      .map((line, i) => ({ lineNumber: i + 1, text: line }))
      .filter((item) => item.text.toLowerCase().includes(q))
      .slice(0, 40);
  }, [currentMotorCode, codeSearch]);

  const filteredProjectFiles = useMemo(() => {
    const q = fileListFilter.trim().toLowerCase();
    if (!q) return files;
    return files.filter(
      (f) =>
        f.caminho.toLowerCase().includes(q) ||
        f.finalidade.toLowerCase().includes(q) ||
        f.categoria.toLowerCase().includes(q),
    );
  }, [files, fileListFilter]);

  const handleSpliceFunction = async () => {
    if (!selectedFunctionDoc) return;
    setMotorLoading(true);
    setMotorFeedback(null);
    try {
      const res = await fetch('/api/engine/splice-function', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          path: activeMotorFile,
          functionName: selectedFunctionDoc.nome_completo,
          functionCode: singleFuncCode,
          baseCode: currentMotorCode,
        }),
      });
      const data = await res.json();
      if (data.sucesso && data.codigo_atualizado) {
        setActiveDraftCode(data.codigo_atualizado);
        const updatedInsp = await inspectFile(activeMotorFile, data.codigo_atualizado);
        setMotorInspections((prev) => ({ ...prev, [activeMotorFile]: updatedInsp }));
        setEditingSingleFunc(false);
        setMotorFeedback(
          `Função "${selectedFunctionDoc.nome_completo}" atualizada no rascunho de ${activeMotorFile}. Execute o teste antes de aplicar.`,
        );
      } else {
        setMotorFeedback(data.erro || 'Não foi possível atualizar a função.');
      }
    } finally {
      setMotorLoading(false);
    }
  };

  const handleTestRealMotor = async () => {
    setMotorLoading(true);
    setMotorFeedback(null);
    try {
      const res = await fetch('/api/engine/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ageModelCode: draftModelCode,
          ageEngineCode: draftEngineCode,
        }),
      });
      const data: EngineTestResult = await res.json();
      setEngineTestResult(data);
    } finally {
      setMotorLoading(false);
    }
  };

  const handleTestModularFile = async () => {
    setMotorLoading(true);
    setMotorFeedback(null);
    try {
      const res = await fetch('/api/files/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: activeMotorFile, code: currentMotorCode }),
      });
      const data = await res.json();
      setModuleSyntaxTest(data);
    } finally {
      setMotorLoading(false);
    }
  };

  const handleApplyMotor = async () => {
    setMotorLoading(true);
    setMotorFeedback(null);
    try {
      const res = await fetch('/api/engine/apply', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ageModelCode: draftModelCode,
          ageEngineCode: draftEngineCode,
          reason: applyReason.trim() || 'Alteração via Editor do Motor de Geração',
        }),
      });
      const data = await res.json();
      if (data.aplicado) {
        setMotorFeedback(data.mensagem);
        setEngineTestResult(null);
        await loadEngineWorkspace();
        await loadFiles();
        onFilesUpdated();
      } else {
        setMotorFeedback(data.erro || 'Alteração recusada pelo validador do motor.');
        if (data.detalhes_teste) setEngineTestResult(data.detalhes_teste);
      }
    } finally {
      setMotorLoading(false);
    }
  };

  const handleApplyModularFile = async () => {
    setMotorLoading(true);
    setMotorFeedback(null);
    try {
      const res = await fetch('/api/files/apply', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          path: activeMotorFile,
          code: currentMotorCode,
          reason: applyReason.trim() || `Alteração aplicada em ${activeMotorFile}`,
        }),
      });
      const data = await res.json();
      if (data.aplicado) {
        setMotorFeedback(`${data.mensagem} Backup automático criado: ${data.backup_id}.`);
        setModuleSyntaxTest(null);
        await loadSingleMotorFile(activeMotorFile);
        await loadFiles();
        onFilesUpdated();
      } else {
        setMotorFeedback(data.erro || 'Alteração recusada.');
      }
    } finally {
      setMotorLoading(false);
    }
  };

  const handleSaveAsNewVersion = async (targetPath: string, targetCode: string, customTitle?: string) => {
    setMotorLoading(true);
    setLoading(true);
    try {
      const res = await fetch('/api/files/save-version', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          path: targetPath,
          code: targetCode,
          title: customTitle || applyReason.trim() || 'Versão personalizada',
        }),
      });
      const data = await res.json();
      if (data.salvo) {
        const msg = `Nova versão salva em "${data.caminho_versao}" sem sobrescrever o arquivo original.`;
        setMotorFeedback(msg);
        setFeedback(msg);
        await loadFiles();
        onFilesUpdated();
      } else {
        setMotorFeedback(data.erro || 'Erro ao salvar nova versão.');
        setFeedback(data.erro || 'Erro ao salvar nova versão.');
      }
    } finally {
      setMotorLoading(false);
      setLoading(false);
    }
  };

  const handleRestartConfirmMotor = async () => {
    setMotorLoading(true);
    setMotorFeedback(null);
    try {
      const res = await fetch('/api/engine/restart', { method: 'POST' });
      const data: EngineStatus = await res.json();
      if (data.versao_ativa) {
        setEngineStatus(data);
        setMotorFeedback(
          `Motor reiniciado e confirmado em execução: versão ativa ${data.versao_ativa} (confirmado em ${data.confirmado_em}).`,
        );
      }
    } finally {
      setMotorLoading(false);
    }
  };

  const handleRestoreOriginalMotor = async () => {
    setMotorLoading(true);
    setMotorFeedback(null);
    try {
      const res = await fetch('/api/engine/restore-original', { method: 'POST' });
      const data = await res.json();
      if (data.aplicado) {
        setEngineTestResult(null);
        setMotorFeedback(
          `Código original do motor restaurado e confirmado com backup preventivo (${data.backup_id}).`,
        );
        await loadEngineWorkspace();
        onFilesUpdated();
      } else {
        setMotorFeedback(data.erro || 'Falha ao restaurar código original.');
      }
    } finally {
      setMotorLoading(false);
    }
  };

  const handleRestoreEngineVersion = async (versionId: string) => {
    setMotorLoading(true);
    setMotorFeedback(null);
    try {
      const res = await fetch('/api/engine/restore-version', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ versionId }),
      });
      const data = await res.json();
      if (data.aplicado) {
        setEngineTestResult(null);
        setMotorFeedback(
          `Versão ${versionId} restaurada com backup preventivo (${data.backup_id}).`,
        );
        await loadEngineWorkspace();
        onFilesUpdated();
      } else {
        setMotorFeedback(data.erro || 'Não foi possível restaurar a versão selecionada.');
      }
    } finally {
      setMotorLoading(false);
    }
  };

  const handleCompareDiff = async (target: string) => {
    setDiffCompareTarget(target);
    setMotorLoading(true);
    try {
      let baseCode = currentDiskMotorCode;
      let baseLabel = `Em uso (${activeMotorFile})`;
      if (target !== 'disco') {
        const resVer = await fetch(`/api/engine/version-files?id=${encodeURIComponent(target)}`);
        const dataVer = await resVer.json();
        if (dataVer.files && dataVer.files[activeMotorFile]) {
          baseCode = dataVer.files[activeMotorFile];
          baseLabel = `Versão salva (${target})`;
        }
      }
      const resDiff = await fetch('/api/engine/diff', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          oldCode: baseCode,
          newCode: currentMotorCode,
          oldLabel: baseLabel,
          newLabel: `Rascunho atual (${activeMotorFile})`,
        }),
      });
      const diff = await resDiff.json();
      setDiffResult(diff);
    } finally {
      setMotorLoading(false);
    }
  };

  // --- Handlers da aba Geral de Arquivos ---
  const currentMeta = useMemo(
    () => files.find((f) => f.caminho === selectedPath) || null,
    [files, selectedPath],
  );

  const matchingLines = useMemo(() => {
    if (!searchQuery.trim()) return [];
    const q = searchQuery.toLowerCase();
    return codeContent
      .split('\n')
      .map((line, i) => ({ lineNumber: i + 1, text: line }))
      .filter((item) => item.text.toLowerCase().includes(q))
      .slice(0, 30);
  }, [codeContent, searchQuery]);

  const handleTest = async () => {
    setLoading(true);
    setFeedback(null);
    try {
      const res = await fetch('/api/files/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: selectedPath, code: codeContent }),
      });
      const data = await res.json();
      setTestResult(data);
    } finally {
      setLoading(false);
    }
  };

  const handleTestPair = async () => {
    if (!pairPath) return;
    setLoading(true);
    try {
      const res = await fetch('/api/files/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: pairPath, code: pairCodeContent }),
      });
      const data = await res.json();
      setPairTestResult(data);
    } finally {
      setLoading(false);
    }
  };

  const handleApply = async () => {
    setLoading(true);
    setFeedback(null);
    try {
      const res = await fetch('/api/files/apply', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          path: selectedPath,
          code: codeContent,
          reason: `Alteração aplicada via Central em ${selectedPath}`,
        }),
      });
      const data = await res.json();
      if (data.aplicado) {
        setOriginalContent(codeContent);
        setFeedback(`${data.mensagem} Backup automático criado: ${data.backup_id}.`);
        await loadFiles();
        if (MOTOR_FILE_SET.has(selectedPath)) {
          await loadEngineWorkspace();
        }
        onFilesUpdated();
      } else {
        setFeedback(data.erro || 'Alteração recusada.');
      }
    } finally {
      setLoading(false);
    }
  };

  const handleApplyBoth = async () => {
    if (!pairPath) return;
    setLoading(true);
    setFeedback(null);
    try {
      const isMainFunctional = Boolean(currentMeta?.par_interface);
      const functionalPath = isMainFunctional ? selectedPath : pairPath;
      const functionalCode = isMainFunctional ? codeContent : pairCodeContent;
      const interfacePath = isMainFunctional ? pairPath : selectedPath;
      const interfaceCode = isMainFunctional ? pairCodeContent : codeContent;

      const res = await fetch('/api/files/apply-pair', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          functionalPath,
          functionalCode,
          interfacePath,
          interfaceCode,
        }),
      });
      const data = await res.json();
      if (data.aplicado) {
        setOriginalContent(codeContent);
        setFeedback(`${data.mensagem} Backup automático: ${data.backup_id}.`);
        await loadFiles();
        onFilesUpdated();
      } else {
        setFeedback(data.mensagem || 'Falha ao aplicar ambos.');
      }
    } finally {
      setLoading(false);
    }
  };

  const handleRunTestSuite = async () => {
    setLoading(true);
    try {
      const res = await fetch('/api/tests/run', { method: 'POST' });
      const data = await res.json();
      setSuiteOutput(data);
    } finally {
      setLoading(false);
    }
  };

  const bothPassed = Boolean(testResult?.aprovado && pairTestResult?.aprovado);

  return (
    <div className="space-y-6">
      {/* CABEÇALHO DA CENTRAL DE PERSONALIZAÇÃO */}
      <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
            Central de Personalização e Editor do Motor
          </h2>
          <p className="text-xs text-neutral-500 dark:text-slate-400 mt-0.5">
            Acesse, compreenda em português, edite função por função ou arquivo inteiro, teste com imagem de demonstração, salve novas versões e aplique com backup automático.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 p-1 bg-neutral-100 dark:bg-slate-800 rounded-lg text-xs">
            <button
              type="button"
              onClick={() => setMainTab('motor')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium whitespace-nowrap ${
                mainTab === 'motor'
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-neutral-700 dark:text-slate-300'
              }`}
            >
              <Cpu className="w-3.5 h-3.5" />
              Editor do Motor (10 módulos)
            </button>
            <button
              type="button"
              onClick={() => setMainTab('arquivos')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium whitespace-nowrap ${
                mainTab === 'arquivos'
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-neutral-700 dark:text-slate-300'
              }`}
            >
              <FileText className="w-3.5 h-3.5" />
              Todos os Arquivos ({files.length})
            </button>
          </div>
          <button
            type="button"
            onClick={handleRunTestSuite}
            disabled={loading || motorLoading}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-neutral-200 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
          >
            <FlaskConical className="w-3.5 h-3.5" />
            Suíte Python (unittest)
          </button>
        </div>
      </div>

      {suiteOutput && (
        <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-slate-950 text-slate-100 p-4 space-y-2 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-semibold">
              Resultado dos testes Python: {suiteOutput.aprovado ? 'APROVADO' : 'FALHOU'}
            </span>
            <button
              type="button"
              onClick={() => setSuiteOutput(null)}
              className="text-slate-400 hover:text-white"
            >
              Fechar
            </button>
          </div>
          <pre className="overflow-x-auto whitespace-pre-wrap text-[11px] text-slate-300">
            {suiteOutput.saida || suiteOutput.erros}
          </pre>
        </div>
      )}

      {/* =====================================================================
          ABA 1: EDITOR DO MOTOR DE GERAÇÃO DE IMAGENS E SEUS 10 MÓDULOS
      ===================================================================== */}
      {mainTab === 'motor' && (
        <div className="space-y-5">
          {/* Status ativo do motor + Reiniciar / Restaurar Original */}
          <div className="border border-blue-200 dark:border-blue-900/70 rounded-xl bg-blue-50/60 dark:bg-blue-950/25 p-4 flex flex-wrap items-center justify-between gap-4">
            <div className="space-y-1 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold text-sm text-neutral-900 dark:text-slate-100">
                  Motor Ativo em Execução: v{engineStatus?.versao_ativa || '2.0.0'}
                </span>
                {hasMotorDraftChanges && (
                  <span className="font-mono text-[11px] text-amber-700 dark:text-amber-300">
                    · Rascunho com alterações ainda não aplicadas
                  </span>
                )}
              </div>
              <div className="text-neutral-600 dark:text-slate-400 font-mono text-[11px]">
                Confirmado em: {engineStatus?.confirmado_em || 'Sessão atual'} · age_model:{' '}
                {engineStatus?.hashes['engine/age_model.py'] || '-'} · age_engine:{' '}
                {engineStatus?.hashes['engine/age_engine.py'] || '-'}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={motorLoading}
                onClick={handleRestartConfirmMotor}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-neutral-50 dark:hover:bg-slate-800"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Reiniciar e Confirmar Motor
              </button>
              <button
                type="button"
                disabled={motorLoading}
                onClick={handleRestoreOriginalMotor}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 text-amber-900 dark:text-amber-200 hover:opacity-90"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Restaurar Código Original
              </button>
            </div>
          </div>

          {/* Seletor de arquivo do motor (todos os 10 arquivos de engine/) + Sub-abas */}
          <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-3 lg:grid-cols-3 gap-2">
              {MOTOR_FILES.map((item) => (
                <button
                  key={item.path}
                  type="button"
                  onClick={() => handleSelectMotorFile(item.path)}
                  className={`px-3 py-2 text-xs rounded-lg border text-left transition-colors ${
                    activeMotorFile === item.path
                      ? 'border-blue-600 bg-blue-50 dark:bg-blue-950/40 text-blue-800 dark:text-blue-200 font-semibold'
                      : 'border-neutral-200 dark:border-slate-700 text-neutral-700 dark:text-slate-300 hover:bg-neutral-50 dark:hover:bg-slate-800/50'
                  }`}
                >
                  <div className="font-mono truncate">{item.path}</div>
                  <div className="text-[11px] opacity-80 font-normal truncate">{item.desc}</div>
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-neutral-100 dark:border-slate-800">
              <div className="text-xs font-mono text-neutral-600 dark:text-slate-400">
                Arquivo selecionado: <strong>{activeMotorFile}</strong>
              </div>
              <div className="flex flex-wrap items-center gap-1 p-1 bg-neutral-100 dark:bg-slate-800 rounded-lg text-xs">
                {(
                  [
                    ['funcoes', 'Funções (11 pontos)', Wrench],
                    ['restricoes', 'Restrições e Regras (16)', ShieldCheck],
                    ['codigo', 'Código Completo', Code2],
                    ['versoes', 'Comparar (Diff) e Versões', GitCompare],
                  ] as Array<[MotorSubTab, string, React.ComponentType<{ className?: string }>]>
                ).map(([tabId, label, Icon]) => (
                  <button
                    key={tabId}
                    type="button"
                    onClick={() => {
                      setMotorSubTab(tabId);
                      if (tabId === 'versoes') {
                        handleCompareDiff(diffCompareTarget);
                      }
                    }}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium whitespace-nowrap ${
                      motorSubTab === tabId
                        ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                        : 'text-neutral-600 dark:text-slate-400'
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* SUB-ABA 1: FUNÇÕES COM EXPLICAÇÃO COMPLETA EM 11 PONTOS + EDIÇÃO DE FUNÇÃO ÚNICA */}
            {motorSubTab === 'funcoes' && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start pt-2 border-t border-neutral-100 dark:border-slate-800">
                <div className="lg:col-span-4 space-y-2">
                  <div className="relative">
                    <Search className="w-3.5 h-3.5 text-neutral-400 absolute left-2.5 top-2.5" />
                    <input
                      type="text"
                      value={funcSearch}
                      onChange={(e) => setFuncSearch(e.target.value)}
                      placeholder="Pesquisar função ou explicação..."
                      className="w-full pl-8 pr-3 py-1.5 text-xs rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800"
                    />
                  </div>
                  <div className="border border-neutral-200 dark:border-slate-800 rounded-lg divide-y divide-neutral-100 dark:divide-slate-800 max-h-[520px] overflow-y-auto">
                    {filteredMotorFunctions.map((fn) => (
                      <button
                        key={fn.nome_completo}
                        type="button"
                        onClick={() => {
                          setSelectedFuncName(fn.nome_completo);
                          setSingleFuncCode(fn.codigo_funcao);
                          setEditingSingleFunc(false);
                        }}
                        className={`w-full text-left p-2.5 text-xs transition-colors ${
                          selectedFunctionDoc?.nome_completo === fn.nome_completo
                            ? 'bg-blue-50 dark:bg-blue-950/40 font-semibold text-blue-900 dark:text-blue-200'
                            : 'hover:bg-neutral-50 dark:hover:bg-slate-800/60'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono truncate">{fn.nome_completo}</span>
                          <span className="font-mono text-[10px] text-neutral-500 shrink-0">
                            L{fn.linha_inicio}–{fn.linha_fim}
                          </span>
                        </div>
                        {fn.secoes_doc['1'] && (
                          <p className="text-[11px] font-normal text-neutral-600 dark:text-slate-400 mt-1 line-clamp-2">
                            {fn.secoes_doc['1']}
                          </p>
                        )}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="lg:col-span-8 space-y-4">
                  {selectedFunctionDoc ? (
                    <>
                      <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-neutral-100 dark:border-slate-800">
                        <div>
                          <div className="font-mono text-sm font-semibold text-neutral-900 dark:text-slate-100">
                            {selectedFunctionDoc.nome_completo}
                          </div>
                          <div className="font-mono text-[11px] text-neutral-500 dark:text-slate-400 mt-0.5 break-all">
                            {selectedFunctionDoc.assinatura} (linhas {selectedFunctionDoc.linha_inicio}–
                            {selectedFunctionDoc.linha_fim})
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            setSingleFuncCode(selectedFunctionDoc.codigo_funcao);
                            setEditingSingleFunc(!editingSingleFunc);
                          }}
                          className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-lg ${
                            editingSingleFunc
                              ? 'bg-neutral-200 dark:bg-slate-700 text-neutral-900 dark:text-slate-100'
                              : 'bg-blue-600 hover:bg-blue-700 text-white'
                          }`}
                        >
                          <Wrench className="w-3.5 h-3.5" />
                          {editingSingleFunc ? 'Voltar para explicação' : 'Editar somente esta função'}
                        </button>
                      </div>

                      {editingSingleFunc ? (
                        <div className="space-y-3">
                          <p className="text-xs text-neutral-600 dark:text-slate-400">
                            Você está editando apenas a função{' '}
                            <strong className="font-mono">{selectedFunctionDoc.nome_completo}</strong>. O restante de{' '}
                            <span className="font-mono">{activeMotorFile}</span> será preservado intacto.
                          </p>
                          <textarea
                            value={singleFuncCode}
                            onChange={(e) => setSingleFuncCode(e.target.value)}
                            spellCheck={false}
                            className="w-full h-80 font-mono text-xs p-3 rounded-lg border border-neutral-200 dark:border-slate-700 bg-slate-950 text-slate-100 leading-relaxed"
                          />
                          <div className="flex flex-wrap items-center justify-end gap-2">
                            <button
                              type="button"
                              onClick={() => setSingleFuncCode(selectedFunctionDoc.codigo_funcao)}
                              className="px-3 py-1.5 text-xs rounded-md border border-neutral-200 dark:border-slate-700"
                            >
                              Restaurar função
                            </button>
                            <button
                              type="button"
                              disabled={motorLoading}
                              onClick={handleSpliceFunction}
                              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold rounded-md bg-blue-600 hover:bg-blue-700 text-white"
                            >
                              <Save className="w-3.5 h-3.5" />
                              Aplicar função no rascunho
                            </button>
                          </div>
                        </div>
                      ) : (
                        <div className="space-y-3">
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs">
                            {ROTULOS_11_PONTOS.map((item) => {
                              const valor = selectedFunctionDoc.secoes_doc[item.chave];
                              return (
                                <div
                                  key={item.chave}
                                  className="rounded-lg border border-neutral-200 dark:border-slate-800 bg-neutral-50/70 dark:bg-slate-800/40 p-2.5 space-y-1"
                                >
                                  <div className="font-semibold text-neutral-900 dark:text-slate-100">
                                    {item.label}
                                  </div>
                                  <div className="text-neutral-600 dark:text-slate-300 leading-relaxed">
                                    {valor || 'Documentado diretamente nos comentários da função.'}
                                  </div>
                                </div>
                              );
                            })}
                          </div>

                          <div className="space-y-1">
                            <div className="text-xs font-medium text-neutral-700 dark:text-slate-300">
                              Código real da função:
                            </div>
                            <pre className="max-h-56 overflow-auto font-mono text-[11px] p-3 rounded-lg bg-slate-950 text-slate-200 leading-relaxed">
                              {selectedFunctionDoc.codigo_funcao}
                            </pre>
                          </div>
                        </div>
                      )}
                    </>
                  ) : (
                    <p className="text-xs text-neutral-500">Nenhuma função encontrada para este filtro.</p>
                  )}
                </div>
              </div>
            )}

            {/* SUB-ABA 2: RESTRIÇÕES, LIMITES E REGRAS CENTRALIZADAS */}
            {motorSubTab === 'restricoes' && (
              <div className="space-y-4 pt-2 border-t border-neutral-100 dark:border-slate-800">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="relative flex-1 min-w-[240px]">
                    <Search className="w-3.5 h-3.5 text-neutral-400 absolute left-2.5 top-2.5" />
                    <input
                      type="text"
                      value={ruleSearch}
                      onChange={(e) => setRuleSearch(e.target.value)}
                      placeholder="Pesquisar restrição, regra ou função que a aplica..."
                      className="w-full pl-8 pr-3 py-1.5 text-xs rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800"
                    />
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setActiveMotorFile('engine/age_model.py');
                      setCodeSearch('REGRAS_MOTOR_CONFIG');
                      setMotorSubTab('codigo');
                    }}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-blue-600 text-blue-600 dark:text-blue-400"
                  >
                    <Code2 className="w-3.5 h-3.5" />
                    Editar seção REGRAS_MOTOR_CONFIG no código
                  </button>
                </div>

                {modelInspection?.regras_config && (
                  <div className="rounded-lg border border-neutral-200 dark:border-slate-800 bg-neutral-50 dark:bg-slate-800/50 p-3 text-xs space-y-2">
                    <div className="font-semibold text-neutral-900 dark:text-slate-100">
                      Parâmetros atuais centralizados em REGRAS_MOTOR_CONFIG (engine/age_model.py):
                    </div>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono text-[11px]">
                      <div>
                        Deformação: {String(modelInspection.regras_config['limite_deformacao_min'])} ..{' '}
                        {String(modelInspection.regras_config['limite_deformacao_max'])}
                      </div>
                      <div>
                        Escala segura: {String(modelInspection.regras_config['escala_minima_segura'])} ..{' '}
                        {String(modelInspection.regras_config['escala_maxima_segura'])}
                      </div>
                      <div>
                        Idade válida: {String(modelInspection.regras_config['idade_minima'])} ..{' '}
                        {String(modelInspection.regras_config['idade_maxima'])}
                      </div>
                      <div>
                        Resolução CPU máx: {String(modelInspection.regras_config['resolucao_maxima_lado_cpu'])} px
                      </div>
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {filteredRestrictions.map((regra) => (
                    <div
                      key={regra.id}
                      className="rounded-lg border border-neutral-200 dark:border-slate-800 p-3 space-y-2 text-xs bg-white dark:bg-slate-900"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="font-semibold text-neutral-900 dark:text-slate-100">
                          {regra.titulo}
                        </div>
                        <span
                          className={`text-[10px] font-semibold px-2 py-0.5 rounded shrink-0 ${
                            regra.obrigatoria
                              ? 'bg-red-100 dark:bg-red-950/60 text-red-800 dark:text-red-300'
                              : 'bg-blue-100 dark:bg-blue-950/60 text-blue-800 dark:text-blue-300'
                          }`}
                        >
                          {regra.obrigatoria ? 'Obrigatória (protegida)' : 'Configurável'}
                        </span>
                      </div>
                      <p className="text-neutral-700 dark:text-slate-300">
                        <strong>O que impede:</strong> {regra.o_que_impede}
                      </p>
                      <p className="text-neutral-600 dark:text-slate-400">
                        <strong>Por que existe:</strong> {regra.por_que_existe}
                      </p>
                      <p className="text-neutral-600 dark:text-slate-400">
                        <strong>Função que aplica:</strong>{' '}
                        <span className="font-mono">{regra.funcao_que_aplica}</span>
                      </p>
                      <p className="text-neutral-600 dark:text-slate-400">
                        <strong>Consequência ao alterar:</strong> {regra.consequencia_ao_alterar}
                      </p>
                      {regra.parametros_modificaveis.length > 0 && (
                        <div className="font-mono text-[11px] text-blue-700 dark:text-blue-300">
                          Parâmetros: {regra.parametros_modificaveis.join(', ')}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* SUB-ABA 3: CÓDIGO-FONTE COMPLETO DO ARQUIVO SELECIONADO */}
            {motorSubTab === 'codigo' && (
              <div className="space-y-3 pt-2 border-t border-neutral-100 dark:border-slate-800">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="relative flex-1 min-w-[220px]">
                    <Search className="w-3.5 h-3.5 text-neutral-400 absolute left-2.5 top-2.5" />
                    <input
                      type="text"
                      value={codeSearch}
                      onChange={(e) => setCodeSearch(e.target.value)}
                      placeholder={`Pesquisar no código-fonte de ${activeMotorFile}...`}
                      className="w-full pl-8 pr-3 py-1.5 text-xs rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800"
                    />
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => navigator.clipboard.writeText(currentMotorCode)}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-neutral-200 dark:border-slate-700"
                    >
                      <Copy className="w-3.5 h-3.5" />
                      Copiar código
                    </button>
                    <button
                      type="button"
                      onClick={() => setActiveDraftCode(currentDiskMotorCode)}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-neutral-200 dark:border-slate-700"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      Descartar rascunho
                    </button>
                  </div>
                </div>

                {motorSearchLines.length > 0 && (
                  <div className="max-h-32 overflow-y-auto rounded-lg bg-neutral-50 dark:bg-slate-800 p-2 text-[11px] font-mono space-y-0.5">
                    {motorSearchLines.map((m) => (
                      <div key={m.lineNumber} className="truncate">
                        <span className="text-blue-600 dark:text-blue-400 mr-2">
                          L{m.lineNumber}:
                        </span>
                        <span>{m.text}</span>
                      </div>
                    ))}
                  </div>
                )}

                <textarea
                  value={currentMotorCode}
                  onChange={(e) => setActiveDraftCode(e.target.value)}
                  spellCheck={false}
                  className="w-full h-[460px] font-mono text-xs p-3 rounded-lg border border-neutral-200 dark:border-slate-700 bg-slate-950 text-slate-100 leading-relaxed"
                />
              </div>
            )}

            {/* SUB-ABA 4: COMPARADOR (DIFF) E HISTÓRICO DE VERSÕES DO MOTOR */}
            {motorSubTab === 'versoes' && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 pt-2 border-t border-neutral-100 dark:border-slate-800">
                <div className="lg:col-span-5 space-y-2">
                  <div className="flex items-center justify-between text-xs font-semibold text-neutral-900 dark:text-slate-100">
                    <span className="inline-flex items-center gap-1.5">
                      <History className="w-3.5 h-3.5" />
                      Versões salvas do Motor ({engineVersions.length})
                    </span>
                    <button
                      type="button"
                      onClick={() => handleCompareDiff('disco')}
                      className="text-blue-600 dark:text-blue-400 font-medium hover:underline"
                    >
                      Comparar com versão em uso
                    </button>
                  </div>
                  <div className="border border-neutral-200 dark:border-slate-800 rounded-lg divide-y divide-neutral-100 dark:divide-slate-800 max-h-96 overflow-y-auto">
                    {engineVersions.map((ver) => (
                      <div key={ver.id} className="p-3 text-xs space-y-1.5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-neutral-900 dark:text-slate-100">
                            {ver.titulo}
                          </span>
                          <span className="font-mono text-[10px] text-neutral-500">
                            v{ver.versao_motor}
                          </span>
                        </div>
                        <p className="text-neutral-600 dark:text-slate-400">{ver.motivo}</p>
                        <div className="font-mono text-[10px] text-neutral-500">
                          {ver.criado_em} · {ver.diferenca_resumo}
                        </div>
                        <div className="flex flex-wrap items-center gap-2 pt-1">
                          <button
                            type="button"
                            onClick={() => handleCompareDiff(ver.id)}
                            className="px-2 py-1 text-[11px] rounded border border-neutral-300 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
                          >
                            Comparar (Diff)
                          </button>
                          <button
                            type="button"
                            disabled={motorLoading}
                            onClick={() => handleRestoreEngineVersion(ver.id)}
                            className="px-2 py-1 text-[11px] font-medium rounded bg-neutral-900 dark:bg-slate-100 text-white dark:text-slate-900"
                          >
                            Restaurar esta versão
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="lg:col-span-7 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-neutral-900 dark:text-slate-100">
                      Comparação linha a linha ({activeMotorFile})
                    </span>
                    {diffResult && (
                      <span className="font-mono text-[11px]">
                        +{diffResult.adicoes} adicionadas / -{diffResult.remocoes} removidas
                      </span>
                    )}
                  </div>
                  <pre className="h-96 overflow-auto rounded-lg bg-slate-950 text-slate-200 p-3 font-mono text-[11px] leading-relaxed">
                    {diffResult
                      ? diffResult.diff_texto
                      : 'Clique em "Comparar (Diff)" para visualizar as diferenças linha a linha.'}
                  </pre>
                </div>
              </div>
            )}

            {/* BARRA DE TESTE + APLICAÇÃO + SALVAR COMO NOVA VERSÃO */}
            <div className="pt-4 border-t border-neutral-200 dark:border-slate-800 space-y-4">
              <div className="flex flex-wrap items-center gap-3">
                <input
                  type="text"
                  value={applyReason}
                  onChange={(e) => setApplyReason(e.target.value)}
                  placeholder="Motivo da alteração / descrição da versão..."
                  className="flex-1 min-w-[220px] rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-3 py-2 text-xs"
                />
                {isCoreMotorFile ? (
                  <>
                    <button
                      type="button"
                      disabled={motorLoading}
                      onClick={handleTestRealMotor}
                      className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-lg border border-blue-600 text-blue-600 dark:text-blue-400 hover:bg-blue-50 dark:hover:bg-blue-950/30"
                    >
                      <FlaskConical className="w-4 h-4" />
                      1. Testar Motor Real (Foto Demo 32×32)
                    </button>
                    <button
                      type="button"
                      disabled={motorLoading || !engineTestResult?.aprovado}
                      onClick={handleApplyMotor}
                      className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-700 disabled:opacity-40 text-white"
                    >
                      <Save className="w-4 h-4" />
                      2. Aplicar com Backup Automático
                    </button>
                  </>
                ) : (
                  <>
                    <button
                      type="button"
                      disabled={motorLoading}
                      onClick={handleTestModularFile}
                      className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-lg border border-blue-600 text-blue-600 dark:text-blue-400 hover:bg-blue-50 dark:hover:bg-blue-950/30"
                    >
                      <FlaskConical className="w-4 h-4" />
                      1. Testar Sintaxe e AST ({activeMotorFile})
                    </button>
                    <button
                      type="button"
                      disabled={motorLoading || !moduleSyntaxTest?.aprovado}
                      onClick={handleApplyModularFile}
                      className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-700 disabled:opacity-40 text-white"
                    >
                      <Save className="w-4 h-4" />
                      2. Aplicar com Backup Automático
                    </button>
                  </>
                )}
                <button
                  type="button"
                  disabled={motorLoading}
                  onClick={() => handleSaveAsNewVersion(activeMotorFile, currentMotorCode)}
                  className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-neutral-300 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
                >
                  <Layers className="w-3.5 h-3.5" />
                  Salvar como Nova Versão
                </button>
              </div>

              {moduleSyntaxTest && !isCoreMotorFile && (
                <div
                  className={`p-3 rounded-lg text-xs flex items-start gap-2 ${
                    moduleSyntaxTest.aprovado
                      ? 'bg-emerald-50 dark:bg-emerald-950/30 text-emerald-800 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-900'
                      : 'bg-red-50 dark:bg-red-950/30 text-red-800 dark:text-red-300 border border-red-200 dark:border-red-900'
                  }`}
                >
                  {moduleSyntaxTest.aprovado ? (
                    <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                  ) : (
                    <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
                  )}
                  <div>
                    <div className="font-medium">{moduleSyntaxTest.mensagem}</div>
                    {moduleSyntaxTest.erros?.map((e, i) => (
                      <div key={i} className="font-mono mt-1">
                        {e}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {engineTestResult && isCoreMotorFile && (
                <div
                  className={`rounded-lg border p-3.5 text-xs space-y-2.5 ${
                    engineTestResult.aprovado
                      ? 'border-emerald-200 dark:border-emerald-900 bg-emerald-50/70 dark:bg-emerald-950/30'
                      : 'border-red-200 dark:border-red-900 bg-red-50/70 dark:bg-red-950/30'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 font-semibold">
                    <span className="inline-flex items-center gap-1.5">
                      {engineTestResult.aprovado ? (
                        <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                      ) : (
                        <ShieldAlert className="w-4 h-4 text-red-600" />
                      )}
                      {engineTestResult.mensagem}
                    </span>
                    <span className="font-mono text-[11px]">
                      Versão testada: {engineTestResult.versao_motor_testada}
                    </span>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                    {engineTestResult.checks.map((chk) => (
                      <div
                        key={chk.id}
                        className="rounded border border-black/10 dark:border-white/10 bg-white/70 dark:bg-slate-900/70 p-2"
                      >
                        <div className="font-medium">
                          {chk.aprovado ? 'PASSOU' : 'FALHOU'} — {chk.titulo}
                        </div>
                        <div className="text-[11px] opacity-85 mt-0.5">{chk.detalhe}</div>
                      </div>
                    ))}
                  </div>

                  {engineTestResult.metricas_demo && (
                    <div className="font-mono text-[11px] text-neutral-700 dark:text-slate-300">
                      Foto sintética {engineTestResult.metricas_demo.resolucao} · Tempo CPU:{' '}
                      {engineTestResult.metricas_demo.tempo_ms} ms · Pixels editados:{' '}
                      {engineTestResult.metricas_demo.pixels_editados_alterados} · Pixels bloqueados
                      alterados: {engineTestResult.metricas_demo.pixels_bloqueados_alterados}
                    </div>
                  )}
                </div>
              )}

              {motorFeedback && (
                <div className="p-3 rounded-lg bg-blue-50 dark:bg-blue-950/30 border border-blue-200 dark:border-blue-900 text-xs text-blue-900 dark:text-blue-200">
                  {motorFeedback}
                </div>
              )}

              {/* Componentes integrados que dependem do motor */}
              {engineStatus?.componentes_afetados && (
                <div className="rounded-lg border border-neutral-200 dark:border-slate-800 p-3 text-xs space-y-2">
                  <div className="font-semibold text-neutral-800 dark:text-slate-200">
                    Módulos integrados que dependem do Motor de Geração de Imagens:
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
                    {engineStatus.componentes_afetados.map((comp) => (
                      <div
                        key={comp.caminho}
                        className="rounded bg-neutral-50 dark:bg-slate-800/50 p-2"
                      >
                        <div className="font-mono text-[11px] font-semibold">{comp.caminho}</div>
                        <div className="text-[11px] text-neutral-500 dark:text-slate-400 mt-0.5">
                          {comp.papel}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* =====================================================================
          ABA 2: TODOS OS ARQUIVOS DO PROJETO + DOCUMENTAÇÃO AUTOMÁTICA EM PORTUGUÊS
      ===================================================================== */}
      {mainTab === 'arquivos' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <aside className="lg:col-span-4 border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 overflow-hidden">
            <div className="p-2.5 border-b border-neutral-100 dark:border-slate-800">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-neutral-400 absolute left-2.5 top-2.5" />
                <input
                  type="text"
                  value={fileListFilter}
                  onChange={(e) => setFileListFilter(e.target.value)}
                  placeholder="Filtrar arquivo por nome ou categoria..."
                  className="w-full pl-8 pr-3 py-1.5 text-xs rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800"
                />
              </div>
            </div>
            <div className="divide-y divide-neutral-100 dark:divide-slate-800 max-h-[720px] overflow-y-auto">
              {filteredProjectFiles.map((f) => (
                <button
                  key={f.caminho}
                  type="button"
                  onClick={() => openFile(f.caminho)}
                  className={`w-full text-left p-3 transition-colors ${
                    selectedPath === f.caminho
                      ? 'bg-blue-50 dark:bg-blue-950/30'
                      : 'hover:bg-neutral-50 dark:hover:bg-slate-800/50'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold text-neutral-900 dark:text-slate-100 truncate">
                      {f.caminho}
                    </span>
                    <span className="font-mono text-[11px] text-neutral-500 dark:text-slate-400 shrink-0">
                      {f.linhas}L
                    </span>
                  </div>
                  <p className="text-[11px] text-neutral-500 dark:text-slate-400 mt-1 line-clamp-2">
                    {f.finalidade}
                  </p>
                </button>
              ))}
            </div>
          </aside>

          <div className="lg:col-span-8 space-y-4">
            {currentMeta && (
              <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 space-y-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="font-mono text-sm font-semibold text-neutral-900 dark:text-slate-100">
                      {currentMeta.caminho}
                    </div>
                    <p className="text-neutral-600 dark:text-slate-400 mt-0.5">
                      {currentMeta.finalidade}
                    </p>
                  </div>
                  <span className="text-[11px] font-mono text-neutral-600 dark:text-slate-300">
                    Recarga: {currentMeta.tipo_recarga.replace(/_/g, ' ')}
                  </span>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-2 border-t border-neutral-100 dark:border-slate-800">
                  <div>
                    <span className="font-medium text-neutral-700 dark:text-slate-300">
                      Funções/Classes:{' '}
                    </span>
                    <span className="font-mono text-neutral-500 dark:text-slate-400">
                      {[...currentMeta.classes, ...currentMeta.funcoes].join(', ') ||
                        'Arquivo de configuração'}
                    </span>
                  </div>
                  <div>
                    <span className="font-medium text-neutral-700 dark:text-slate-300">
                      Dependências:{' '}
                    </span>
                    <span className="font-mono text-neutral-500 dark:text-slate-400">
                      {currentMeta.dependencias.join(', ') || 'Nenhuma'}
                    </span>
                  </div>
                </div>

                {fileInspection && fileInspection.funcoes_detalhadas.length > 0 && (
                  <div className="pt-2 border-t border-neutral-100 dark:border-slate-800 space-y-1.5">
                    <div className="font-semibold text-neutral-800 dark:text-slate-200">
                      Explicação automática das funções do arquivo:
                    </div>
                    <div className="max-h-36 overflow-y-auto space-y-1.5">
                      {fileInspection.funcoes_detalhadas.map((fn) => (
                        <div
                          key={fn.nome_completo}
                          className="rounded bg-neutral-50 dark:bg-slate-800/50 p-2"
                        >
                          <span className="font-mono font-semibold text-blue-700 dark:text-blue-300">
                            {fn.nome_completo}
                          </span>{' '}
                          <span className="text-neutral-600 dark:text-slate-300">
                            —{' '}
                            {fn.secoes_doc['1'] ||
                              fn.docstring_completa.split('\n')[0] ||
                              'Função interna do módulo.'}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="relative flex-1 min-w-[200px]">
                  <Search className="w-3.5 h-3.5 text-neutral-400 absolute left-2.5 top-2.5" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Pesquisar dentro do código..."
                    className="w-full pl-8 pr-3 py-1.5 text-xs rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800"
                  />
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => navigator.clipboard.writeText(codeContent)}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-neutral-200 dark:border-slate-700"
                  >
                    <Copy className="w-3.5 h-3.5" />
                    Copiar
                  </button>
                  <button
                    type="button"
                    onClick={() => setCodeContent(originalContent)}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-neutral-200 dark:border-slate-700"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Descartar edição
                  </button>
                  <button
                    type="button"
                    onClick={handleTest}
                    disabled={loading}
                    className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium rounded-md border border-blue-600 text-blue-600 dark:text-blue-400"
                  >
                    <FlaskConical className="w-3.5 h-3.5" />
                    Testar código
                  </button>
                  <button
                    type="button"
                    onClick={handleApply}
                    disabled={loading || !testResult?.aprovado}
                    className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-semibold rounded-md bg-blue-600 hover:bg-blue-700 disabled:opacity-40 text-white"
                  >
                    <Save className="w-3.5 h-3.5" />
                    Aplicar com backup
                  </button>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-xs">
                <input
                  type="text"
                  value={versionTitle}
                  onChange={(e) => setVersionTitle(e.target.value)}
                  placeholder="Nome para nova versão..."
                  className="flex-1 min-w-[180px] rounded-md border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-2.5 py-1.5 text-xs"
                />
                <button
                  type="button"
                  disabled={loading}
                  onClick={() =>
                    handleSaveAsNewVersion(selectedPath, codeContent, versionTitle)
                  }
                  className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium rounded-md border border-neutral-300 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
                >
                  <Layers className="w-3.5 h-3.5" />
                  Salvar como Nova Versão
                </button>
              </div>

              {matchingLines.length > 0 && (
                <div className="max-h-28 overflow-y-auto rounded-lg bg-neutral-50 dark:bg-slate-800 p-2 text-[11px] font-mono space-y-0.5">
                  {matchingLines.map((m) => (
                    <div key={m.lineNumber} className="truncate">
                      <span className="text-blue-600 dark:text-blue-400 mr-2">
                        L{m.lineNumber}:
                      </span>
                      <span>{m.text}</span>
                    </div>
                  ))}
                </div>
              )}

              <textarea
                value={codeContent}
                onChange={(e) => {
                  setCodeContent(e.target.value);
                  setTestResult(null);
                }}
                spellCheck={false}
                className="w-full h-96 font-mono text-xs p-3 rounded-lg border border-neutral-200 dark:border-slate-700 bg-slate-950 text-slate-100 leading-relaxed"
              />

              {testResult && (
                <div
                  className={`p-3 rounded-lg text-xs flex items-start gap-2 ${
                    testResult.aprovado
                      ? 'bg-emerald-50 dark:bg-emerald-950/30 text-emerald-800 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-900'
                      : 'bg-red-50 dark:bg-red-950/30 text-red-800 dark:text-red-300 border border-red-200 dark:border-red-900'
                  }`}
                >
                  {testResult.aprovado ? (
                    <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                  ) : (
                    <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
                  )}
                  <div>
                    <div className="font-medium">{testResult.mensagem}</div>
                    {testResult.erros?.map((e, i) => (
                      <div key={i} className="font-mono mt-1">
                        {e}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {feedback && (
                <div className="p-3 rounded-lg bg-blue-50 dark:bg-blue-950/30 border border-blue-200 dark:border-blue-900 text-xs text-blue-900 dark:text-blue-200">
                  {feedback}
                </div>
              )}
            </div>

            {pairPath && (
              <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-neutral-900 dark:text-slate-100">
                      Componente Pareado (Interface / Funcional):{' '}
                      <span className="font-mono">{pairPath}</span>
                    </h3>
                    <p className="text-xs text-neutral-500 dark:text-slate-400">
                      Edite lógica e interface separadamente, teste ambos e aplique juntos após aprovação.
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={handleTestPair}
                      disabled={loading}
                      className="px-3 py-1.5 text-xs font-medium rounded-md border border-blue-600 text-blue-600 dark:text-blue-400"
                    >
                      Testar componente pareado
                    </button>
                    <button
                      type="button"
                      onClick={handleApplyBoth}
                      disabled={loading || !bothPassed}
                      className="px-3 py-1.5 text-xs font-semibold rounded-md bg-emerald-600 hover:bg-emerald-700 disabled:opacity-40 text-white"
                    >
                      Aplicar código e interface juntos
                    </button>
                  </div>
                </div>

                <textarea
                  value={pairCodeContent}
                  onChange={(e) => {
                    setPairCodeContent(e.target.value);
                    setPairTestResult(null);
                  }}
                  spellCheck={false}
                  className="w-full h-56 font-mono text-xs p-3 rounded-lg border border-neutral-200 dark:border-slate-700 bg-slate-950 text-slate-100 leading-relaxed"
                />

                {pairTestResult && (
                  <div
                    className={`p-2.5 rounded-lg text-xs ${
                      pairTestResult.aprovado
                        ? 'bg-emerald-50 dark:bg-emerald-950/30 text-emerald-800 dark:text-emerald-300'
                        : 'bg-red-50 dark:bg-red-950/30 text-red-800 dark:text-red-300'
                    }`}
                  >
                    {pairTestResult.mensagem} {pairTestResult.erros?.join(' ')}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
