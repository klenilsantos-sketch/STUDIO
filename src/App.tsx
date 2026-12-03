import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Monitor, Moon, Smartphone, Sun } from 'lucide-react';
import {
  ARTICULACOES_INICIAIS,
  SAMPLE_PHOTOS,
  criarEstadoInicialMascaras,
} from './data/anatomicalCatalog';
import { executarMotorGeometricoNavegador } from './engine/browserCpuEngine';
import { StudioWorkspace } from './components/StudioWorkspace';
import { ReportsPanel } from './components/ReportsPanel';
import { HistoryPanel } from './components/HistoryPanel';
import { CustomizationCenterPanel } from './components/CustomizationCenterPanel';
import { SettingsPanel } from './components/SettingsPanel';
import type {
  AgeProfile,
  CustomFunctionRecord,
  EngineModuleConfig,
  ErrorReport,
  HistoryConfigItem,
  JointPointState,
  MaskRegionState,
  MaskToolType,
  OrientationMode,
  TechnicalReport,
} from './types/studio';

type AppView = 'estudio' | 'relatorios' | 'historico' | 'personalizacao' | 'configuracoes';

export default function App() {
  const [activeView, setActiveView] = useState<AppView>('estudio');

  // Tema automático seguindo o aparelho (com alternância opcional)
  const [themeMode, setThemeMode] = useState<'auto' | 'light' | 'dark'>('auto');
  const [orientationPreview, setOrientationPreview] = useState<OrientationMode>('paisagem');

  // Estado principal preservado ao girar tela ou navegar entre abas
  const [photoUrl, setPhotoUrl] = useState<string | null>(null);
  const [photoImported, setPhotoImported] = useState<boolean>(false);
  const [photoName, setPhotoName] = useState<string>('Nenhuma imagem importada');
  const [imageElement, setImageElement] = useState<HTMLImageElement | null>(null);
  const [resultDataUrl, setResultDataUrl] = useState<string | null>(null);
  const [posture, setPosture] = useState<string>('frente');
  const [sourceAge, setSourceAge] = useState<number | null>(30);
  const [targetAge, setTargetAge] = useState<number>(15);
  const [intensidadeGlobal, setIntensidadeGlobal] = useState<number>(1.0);
  const [interpolacaoModo, setInterpolacaoModo] = useState<string>('bilinear');

  // Máscaras + pilhas Desfazer/Refazer
  const [masks, setMasks] = useState<Record<string, MaskRegionState>>(() =>
    criarEstadoInicialMascaras(),
  );
  const masksUndoRef = useRef<Record<string, MaskRegionState>[]>([]);
  const masksRedoRef = useRef<Record<string, MaskRegionState>[]>([]);

  // Articulações + pilhas Desfazer/Refazer
  const [joints, setJoints] = useState<JointPointState[]>(() =>
    ARTICULACOES_INICIAIS.map((j) => ({ ...j })),
  );
  const jointsUndoRef = useRef<JointPointState[][]>([]);
  const jointsRedoRef = useRef<JointPointState[][]>([]);

  // Motor, progresso, relatórios e histórico
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [progressPct, setProgressPct] = useState<number>(0);
  const [progressText, setProgressText] = useState<string>('Pronto para processar');
  const [technicalReport, setTechnicalReport] = useState<TechnicalReport | null>(null);
  const [errorReport, setErrorReport] = useState<ErrorReport | null>(null);
  const [canSaveHistory, setCanSaveHistory] = useState<boolean>(false);
  const [versionSourceId, setVersionSourceId] = useState<string | undefined>(undefined);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Dados carregados do servidor/arquivos reais
  const [profiles, setProfiles] = useState<Record<string, AgeProfile>>({});
  const [historyItems, setHistoryItems] = useState<HistoryConfigItem[]>([]);
  const [customFunctions, setCustomFunctions] = useState<CustomFunctionRecord[]>([]);
  const [enginesConfig, setEnginesConfig] = useState<Record<string, EngineModuleConfig>>({});
  const [requestedCustomFile, setRequestedCustomFile] = useState<string | null>(null);

  // Sincronizar tema automático do sistema
  useEffect(() => {
    const applyTheme = () => {
      const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
      const shouldDark = themeMode === 'dark' || (themeMode === 'auto' && prefersDark);
      document.documentElement.classList.toggle('dark', shouldDark);
    };
    applyTheme();
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    mq.addEventListener('change', applyTheme);
    return () => mq.removeEventListener('change', applyTheme);
  }, [themeMode]);

  // Adaptação automática ao girar janela (retrato/paisagem) preservando estado
  useEffect(() => {
    const handleResize = () => {
      if (orientationPreview === 'auto') {
        // O layout responsivo CSS adapta naturalmente
      }
    };
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, [orientationPreview]);

  // Carregar imagem HTMLImageElement sempre que photoUrl mudar
  useEffect(() => {
    if (!photoUrl) {
      setImageElement(null);
      return;
    }
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => setImageElement(img);
    img.src = photoUrl;
  }, [photoUrl]);

  const loadBackendData = useCallback(async () => {
    try {
      const [profRes, histRes, fnRes, engRes] = await Promise.all([
        fetch('/api/profiles'),
        fetch('/api/history'),
        fetch('/api/functions'),
        fetch('/api/engines'),
      ]);
      const profData = await profRes.json();
      const histData = await histRes.json();
      const fnData = await fnRes.json();
      const engData = await engRes.json();
      if (profData.perfis) setProfiles(profData.perfis);
      if (histData.items) setHistoryItems(histData.items);
      if (fnData.functions) setCustomFunctions(fnData.functions);
      if (engData.motores) setEnginesConfig(engData.motores);
    } catch {
      // Mantém estado local se servidor ainda estiver iniciando
    }
  }, []);

  useEffect(() => {
    loadBackendData();
  }, [loadBackendData]);

  const pushMasksUndo = (current: Record<string, MaskRegionState>) => {
    masksUndoRef.current.push(JSON.parse(JSON.stringify(current)));
    if (masksUndoRef.current.length > 40) masksUndoRef.current.shift();
    masksRedoRef.current = [];
  };

  const pushJointsUndo = (current: JointPointState[]) => {
    jointsUndoRef.current.push(JSON.parse(JSON.stringify(current)));
    if (jointsUndoRef.current.length > 40) jointsUndoRef.current.shift();
    jointsRedoRef.current = [];
  };

  const handleSelectPhotoFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setPhotoUrl(reader.result);
        setPhotoImported(true);
        setPhotoName(file.name);
        setResultDataUrl(null);
        setCanSaveHistory(false);
        setStatusMessage(`Imagem "${file.name}" importada. Etapa 1/5 iniciada: pinte o corpo inteiro e clique em "Concluir esta máscara".`);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleSelectSamplePhoto = (url: string, nome: string, posturaSugerida: string) => {
    setPhotoUrl(url);
    setPhotoImported(true);
    setPhotoName(nome);
    setPosture(posturaSugerida);
    setResultDataUrl(null);
    setCanSaveHistory(false);
    setStatusMessage(`Imagem "${nome}" carregada. Etapa 1/5 iniciada: pinte o corpo inteiro e clique em "Concluir esta máscara".`);
  };

  const handlePaintMask = (
    regionId: string,
    xNorm: number,
    yNorm: number,
    isStart: boolean,
    tool: MaskToolType,
    brushSize: number,
  ) => {
    setMasks((prev) => {
      const target = prev[regionId];
      if (!target || target.bloqueada) return prev;
      if (isStart) pushMasksUndo(prev);

      let nextStrokes = [...target.tracos];
      if (tool === 'pincel_criacao') {
        nextStrokes.push({ x: xNorm, y: yNorm, r: brushSize, tipo: 'adicionar' });
      } else {
        const rNorm = brushSize / 540;
        nextStrokes = nextStrokes.filter(
          (t) => Math.hypot(t.x - xNorm, t.y - yNorm) > rNorm * 1.15,
        );
      }

      const xs = nextStrokes.map((s) => s.x);
      const ys = nextStrokes.map((s) => s.y);
      const cx = xs.length ? (Math.min(...xs) + Math.max(...xs)) / 2 : target.centro_x;
      const cy = ys.length ? (Math.min(...ys) + Math.max(...ys)) / 2 : target.centro_y;
      const rx = xs.length ? Math.max(0.05, (Math.max(...xs) - Math.min(...xs)) / 2 + brushSize / 540) : target.raio_x;
      const ry = ys.length ? Math.max(0.05, (Math.max(...ys) - Math.min(...ys)) / 2 + brushSize / 720) : target.raio_y;

      return {
        ...prev,
        [regionId]: {
          ...target,
          ativa: nextStrokes.length > 0,
          concluida: false,
          transparencia: target.concluida ? 0.45 : target.transparencia,
          tracos: nextStrokes,
          centro_x: Number(cx.toFixed(4)),
          centro_y: Number(cy.toFixed(4)),
          raio_x: Number(rx.toFixed(4)),
          raio_y: Number(ry.toFixed(4)),
        },
      };
    });
  };

  const handleRepositionMask = (
    regionId: string,
    dxNorm: number,
    dyNorm: number,
    isStart: boolean,
  ) => {
    setMasks((prev) => {
      const target = prev[regionId];
      if (!target || target.bloqueada) return prev;
      if (isStart) {
        pushMasksUndo(prev);
        return prev;
      }
      const nextStrokes = target.tracos.map((t) => ({
        ...t,
        x: Math.max(0, Math.min(1, t.x + dxNorm)),
        y: Math.max(0, Math.min(1, t.y + dyNorm)),
      }));
      return {
        ...prev,
        [regionId]: {
          ...target,
          tracos: nextStrokes,
          centro_x: Math.max(0, Math.min(1, target.centro_x + dxNorm)),
          centro_y: Math.max(0, Math.min(1, target.centro_y + dyNorm)),
        },
      };
    });
  };

  const handleUpdateMaskConfig = (regionId: string, patch: Partial<MaskRegionState>) => {
    setMasks((prev) => {
      pushMasksUndo(prev);
      return {
        ...prev,
        [regionId]: { ...prev[regionId], ...patch },
      };
    });
  };

  const handleDeleteMaskRegion = (regionId: string) => {
    setMasks((prev) => {
      pushMasksUndo(prev);
      return {
        ...prev,
        [regionId]: { ...prev[regionId], tracos: [], ativa: false },
      };
    });
  };

  const handleSetRegionsConcluded = (regionIds: string[], concluida: boolean) => {
    const idSet = new Set(regionIds);
    setMasks((prev) => {
      const next: Record<string, MaskRegionState> = { ...prev };
      for (const id of idSet) {
        const current = next[id];
        if (!current) continue;
        next[id] = {
          ...current,
          concluida,
          transparencia: concluida ? 0.88 : 0.45,
        };
      }
      return next;
    });
  };

  const handleClearAllMasks = () => {
    setMasks((prev) => {
      pushMasksUndo(prev);
      const next: Record<string, MaskRegionState> = {};
      for (const [k, v] of Object.entries(prev)) {
        next[k] = { ...v, tracos: [], ativa: false, bloqueada: false, concluida: false, transparencia: 0.45 };
      }
      return next;
    });
  };

  const handleUndoMasks = () => {
    const prev = masksUndoRef.current.pop();
    if (!prev) return;
    masksRedoRef.current.push(JSON.parse(JSON.stringify(masks)));
    setMasks(prev);
  };

  const handleRedoMasks = () => {
    const next = masksRedoRef.current.pop();
    if (!next) return;
    masksUndoRef.current.push(JSON.parse(JSON.stringify(masks)));
    setMasks(next);
  };

  const handleMoveJoint = (jointId: string, xNorm: number, yNorm: number, isStart: boolean) => {
    setJoints((prev) => {
      const target = prev.find((j) => j.id_ponto === jointId);
      if (!target || target.bloqueado) return prev;
      if (isStart) pushJointsUndo(prev);
      const fator = target.precisao;
      return prev.map((j) =>
        j.id_ponto === jointId
          ? {
              ...j,
              x: Number(Math.max(0, Math.min(1, j.x + (xNorm - j.x) * fator)).toFixed(4)),
              y: Number(Math.max(0, Math.min(1, j.y + (yNorm - j.y) * fator)).toFixed(4)),
            }
          : j,
      );
    });
  };

  const handleUpdateJoint = (jointId: string, patch: Partial<JointPointState>) => {
    setJoints((prev) => {
      pushJointsUndo(prev);
      return prev.map((j) => (j.id_ponto === jointId ? { ...j, ...patch } : j));
    });
  };

  const handleAddCustomJoint = (nome: string, regiaoAssociada: string) => {
    setJoints((prev) => {
      pushJointsUndo(prev);
      const id = `custom_${Date.now()}`;
      return [
        ...prev,
        {
          id_ponto: id,
          nome_exibicao: nome,
          lado: 'centro',
          regiao_associada: regiaoAssociada,
          x: 0.5,
          y: 0.5,
          precisao: 1.0,
          bloqueado: false,
          excluido: false,
        },
      ];
    });
  };

  const handleRestoreDefaultJoints = () => {
    pushJointsUndo(joints);
    setJoints(ARTICULACOES_INICIAIS.map((j) => ({ ...j })));
    setStatusMessage('Articulações restauradas às posições padrão.');
  };

  const handleUndoJoints = () => {
    const prev = jointsUndoRef.current.pop();
    if (!prev) return;
    jointsRedoRef.current.push(JSON.parse(JSON.stringify(joints)));
    setJoints(prev);
  };

  const handleRedoJoints = () => {
    const next = jointsRedoRef.current.pop();
    if (!next) return;
    jointsUndoRef.current.push(JSON.parse(JSON.stringify(joints)));
    setJoints(next);
  };

  const handleSaveJointPositions = () => {
    localStorage.setItem('studio_android_cpu_joints_saved', JSON.stringify(joints));
    setStatusMessage('Posições das articulações salvas localmente.');
  };

  const handleGenerate = async () => {
    if (!imageElement) return;
    const profile = profiles[String(targetAge)];
    if (!profile) {
      setStatusMessage('Aguarde o carregamento dos perfis de idade 1–60.');
      return;
    }

    setIsProcessing(true);
    setProgressPct(5);
    setProgressText('Iniciando processamento CPU...');
    setStatusMessage(null);
    setCanSaveHistory(false);

    const sourceProfile = sourceAge !== null ? profiles[String(sourceAge)] : undefined;
    const res = await executarMotorGeometricoNavegador({
      imageElement,
      sourceAge,
      targetAge,
      profile,
      sourceProfile,
      masks: Object.values(masks),
      joints,
      intensidadeGlobal,
      enginesConfig,
      onProgress: (pct, etapa) => {
        setProgressPct(pct);
        setProgressText(etapa);
      },
    });

    setIsProcessing(false);
    setTechnicalReport(res.relatorioTecnico);
    setErrorReport(res.relatorioErro);

    if (res.sucesso && res.dataUrl) {
      setResultDataUrl(res.dataUrl);
      setCanSaveHistory(true);
      setStatusMessage(`Imagem gerada em ${res.relatorioTecnico.tempo_processamento_ms} ms na CPU local.`);
    } else {
      setCanSaveHistory(false);
      setStatusMessage('Erro durante o processamento. Consulte a aba Relatórios.');
    }
  };

  const handleSaveFinalImage = () => {
    if (!resultDataUrl) return;
    const a = document.createElement('a');
    a.href = resultDataUrl;
    a.download = `studio_android_cpu_${targetAge}_anos.png`;
    a.click();
  };

  const handleSaveToHistory = async () => {
    if (!canSaveHistory || !technicalReport) return;
    const res = await fetch('/api/history', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        titulo: `Idade ${targetAge} anos (${posture})`,
        idade_utilizada: targetAge,
        idade_referencia: sourceAge,
        postura: posture,
        parametros: technicalReport.parametros_aplicados,
        mascaras: Object.values(masks).filter((m) => m.ativa || m.bloqueada),
        articulacoes: joints.filter((j) => !j.excluido),
        opcoes: { intensidade_global: intensidadeGlobal, interpolacao: interpolacaoModo },
        relatorio_tecnico: technicalReport,
        sucesso: true,
        versao_origem_id: versionSourceId,
      }),
    });
    const data = await res.json();
    if (data.item) {
      setVersionSourceId(undefined);
      setStatusMessage(`Configuração "${data.item.titulo}" (v${data.item.versao}) salva no histórico.`);
      loadBackendData();
    }
  };

  const handleReuseHistoryConfig = (item: HistoryConfigItem, createNewVersionFromId?: string) => {
    pushMasksUndo(masks);
    pushJointsUndo(joints);
    const restoredMasks = criarEstadoInicialMascaras();
    for (const m of item.mascaras) {
      if (restoredMasks[m.id_regiao]) {
        restoredMasks[m.id_regiao] = { ...restoredMasks[m.id_regiao], ...m };
      }
    }
    setMasks(restoredMasks);
    if (item.articulacoes.length > 0) {
      setJoints(item.articulacoes);
    }
    setPosture(item.postura);
    setTargetAge(item.idade_utilizada);
    setSourceAge(item.idade_referencia);
    setVersionSourceId(createNewVersionFromId);
    setActiveView('estudio');
    setStatusMessage(
      createNewVersionFromId
        ? `Configuração carregada para criar nova versão (original v${item.versao} preservada). Revise máscaras e articulações antes de gerar.`
        : `Configuração v${item.versao} aplicada. Revise máscaras e articulações conforme a fotografia atual.`,
    );
  };

  return (
    <div className="min-h-screen flex flex-col bg-neutral-50 dark:bg-slate-950 text-neutral-900 dark:text-slate-100">
      {/* TOP BAR CONTRACT: 3 ZONAS LIMPAS */}
      <header className="border-b border-neutral-200 dark:border-slate-800 bg-white dark:bg-slate-900">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-8 overflow-x-auto">
          <button
            type="button"
            onClick={() => setActiveView('estudio')}
            className="text-base font-bold tracking-tight text-neutral-900 dark:text-slate-100 whitespace-nowrap shrink-0"
          >
            STUDIO ANDROID CPU
          </button>

          <nav className="flex items-center gap-6 text-sm font-medium">
            {(
              [
                ['estudio', 'Estúdio'],
                ['relatorios', 'Relatórios'],
                ['historico', 'Histórico'],
                ['personalizacao', 'Personalização'],
                ['configuracoes', 'Configurações'],
              ] as Array<[AppView, string]>
            ).map(([viewId, label]) => (
              <button
                key={viewId}
                type="button"
                onClick={() => setActiveView(viewId)}
                className={`py-1 whitespace-nowrap shrink-0 border-b-2 transition-colors ${
                  activeView === viewId
                    ? 'border-blue-600 text-neutral-900 dark:text-slate-100'
                    : 'border-transparent text-neutral-600 dark:text-slate-400 hover:text-neutral-900 dark:hover:text-slate-200'
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          <a
            href="/api/export/zip"
            download="studio_android_cpu_pacote_completo.zip"
            className="px-4 py-2 text-xs font-semibold rounded-lg bg-neutral-900 dark:bg-slate-100 text-white dark:text-slate-900 hover:opacity-90 whitespace-nowrap shrink-0"
          >
            Exportar ZIP
          </a>
        </div>
      </header>

      {/* BARRA DE ORIENTAÇÃO E TEMA DA ÁREA DE TRABALHO */}
      <div className="max-w-[1440px] w-full mx-auto px-4 sm:px-6 pt-4 flex flex-wrap items-center justify-between gap-3">
        <div className="text-xs text-neutral-500 dark:text-slate-400">
          Motor v2.0.0 offline em CPU · Idades de 1 a 60 anos · 67 regiões (corporal, músculos, membros, rosto e cabelo) · 19 articulações
        </div>
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1 p-1 bg-neutral-200/70 dark:bg-slate-800 rounded-lg text-xs">
            <button
              type="button"
              onClick={() => setOrientationPreview('paisagem')}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md whitespace-nowrap ${
                orientationPreview === 'paisagem'
                  ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                  : 'text-neutral-600 dark:text-slate-400'
              }`}
            >
              <Monitor className="w-3.5 h-3.5" />
              Paisagem
            </button>
            <button
              type="button"
              onClick={() => setOrientationPreview('retrato')}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md whitespace-nowrap ${
                orientationPreview === 'retrato'
                  ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                  : 'text-neutral-600 dark:text-slate-400'
              }`}
            >
              <Smartphone className="w-3.5 h-3.5" />
              Retrato
            </button>
          </div>

          <button
            type="button"
            onClick={() =>
              setThemeMode((prev) =>
                prev === 'auto' ? 'dark' : prev === 'dark' ? 'light' : 'auto',
              )
            }
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs rounded-lg border border-neutral-200 dark:border-slate-700 bg-white dark:bg-slate-900 whitespace-nowrap"
          >
            {themeMode === 'dark' ? (
              <Moon className="w-3.5 h-3.5" />
            ) : themeMode === 'light' ? (
              <Sun className="w-3.5 h-3.5" />
            ) : (
              <Sun className="w-3.5 h-3.5" />
            )}
            Tema: {themeMode === 'auto' ? 'Sistema' : themeMode === 'dark' ? 'Escuro' : 'Claro'}
          </button>
        </div>
      </div>

      {/* CONTEÚDO PRINCIPAL */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-4">
        {activeView === 'estudio' && (
          <StudioWorkspace
            photoUrl={photoUrl}
            photoImported={photoImported}
            photoName={photoName}
            imageElement={imageElement}
            resultDataUrl={resultDataUrl}
            posture={posture}
            orientationPreview={orientationPreview}
            masks={masks}
            joints={joints}
            sourceAge={sourceAge}
            targetAge={targetAge}
            intensidadeGlobal={intensidadeGlobal}
            interpolacaoModo={interpolacaoModo}
            isProcessing={isProcessing}
            progressPct={progressPct}
            progressText={progressText}
            canSaveHistory={canSaveHistory}
            profiles={profiles}
            customFunctions={customFunctions}
            statusMessage={statusMessage}
            onSelectPhotoFile={handleSelectPhotoFile}
            onSelectSamplePhoto={handleSelectSamplePhoto}
            onChangePosture={setPosture}
            onChangeOrientationPreview={setOrientationPreview}
            onPaintMask={handlePaintMask}
            onRepositionMask={handleRepositionMask}
            onUpdateMaskConfig={handleUpdateMaskConfig}
            onSetRegionsConcluded={handleSetRegionsConcluded}
            onDeleteMaskRegion={handleDeleteMaskRegion}
            onClearAllMasks={handleClearAllMasks}
            onUndoMasks={handleUndoMasks}
            onRedoMasks={handleRedoMasks}
            onMoveJoint={handleMoveJoint}
            onUpdateJoint={handleUpdateJoint}
            onAddCustomJoint={handleAddCustomJoint}
            onRestoreDefaultJoints={handleRestoreDefaultJoints}
            onUndoJoints={handleUndoJoints}
            onRedoJoints={handleRedoJoints}
            onSaveJointPositions={handleSaveJointPositions}
            onChangeSourceAge={setSourceAge}
            onChangeTargetAge={setTargetAge}
            onChangeIntensidadeGlobal={setIntensidadeGlobal}
            onChangeInterpolacaoModo={setInterpolacaoModo}
            onGenerate={handleGenerate}
            onSaveFinalImage={handleSaveFinalImage}
            onSaveToHistory={handleSaveToHistory}
          />
        )}

        {activeView === 'relatorios' && (
          <ReportsPanel technicalReport={technicalReport} errorReport={errorReport} />
        )}

        {activeView === 'historico' && (
          <HistoryPanel items={historyItems} onReuseConfig={handleReuseHistoryConfig} />
        )}

        {activeView === 'personalizacao' && (
          <CustomizationCenterPanel
            onFilesUpdated={loadBackendData}
            initialFilePath={requestedCustomFile}
            onConsumeInitialFilePath={() => setRequestedCustomFile(null)}
          />
        )}

        {activeView === 'configuracoes' && (
          <SettingsPanel
            profiles={profiles}
            selectedAgeInitial={targetAge}
            customFunctions={customFunctions}
            enginesConfig={enginesConfig}
            onProfileUpdated={(age, prof) => {
              setProfiles((prev) => ({ ...prev, [String(age)]: prof }));
            }}
            onFunctionsChanged={loadBackendData}
            onEnginesChanged={loadBackendData}
            onOpenCodeFile={(filePath) => {
              setRequestedCustomFile(filePath);
              setActiveView('personalizacao');
            }}
          />
        )}
      </main>
    </div>
  );
}
