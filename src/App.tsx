import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Monitor, Moon, Smartphone, Sun } from 'lucide-react';
import {
  ARTICULACOES_INICIAIS,
  SAMPLE_PHOTOS,
  criarEstadoInicialMascaras,
} from './data/anatomicalCatalog';
import { executarMotorGeometricoNavegador } from './engine/browserCpuEngine';
import { detectarAnatomiaMediaPipeNavegador } from './engine/browserMediaPipeVision';
import {
  calcularHashSha256DataUrl,
  executarSelecaoCorporalNavegadorFallback,
} from './engine/browserBodySelection';
import { StudioWorkspace } from './components/StudioWorkspace';
import { ReportsPanel } from './components/ReportsPanel';
import { HistoryPanel } from './components/HistoryPanel';
import { CustomizationCenterPanel } from './components/CustomizationCenterPanel';
import { SettingsPanel } from './components/SettingsPanel';
import type {
  AgeProfile,
  BodySelectionResult,
  CpuProfileConfig,
  CustomFunctionRecord,
  EngineModuleConfig,
  ErrorReport,
  HistoryConfigItem,
  JointPointState,
  MaskRegionState,
  MaskToolType,
  OrientationMode,
  TechnicalReport,
  VisionDetectResponse,
  VisionOverlaySettings,
} from './types/studio';

type AppView = 'estudio' | 'relatorios' | 'historico' | 'personalizacao' | 'configuracoes';

export default function App() {
  const [activeView, setActiveView] = useState<AppView>(() => {
    const aba = new URLSearchParams(window.location.search).get('aba');
    if (
      aba === 'estudio' ||
      aba === 'relatorios' ||
      aba === 'historico' ||
      aba === 'personalizacao' ||
      aba === 'configuracoes'
    ) {
      return aba;
    }
    return 'estudio';
  });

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

  // Motor, progresso, visão local, relatórios e histórico
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [isDetectingVision, setIsDetectingVision] = useState<boolean>(false);
  const [visionAnalysis, setVisionAnalysis] = useState<VisionDetectResponse | null>(null);
  const [overlayOptions, setOverlayOptions] = useState<VisionOverlaySettings>({
    mostrarContorno: true,
    mostrarSilhueta: true,
    mostrarEsqueleto: true,
    mostrarPontos: true,
    mostrarMusculos: true,
    mostrarFaciaisECabelo: true,
    mostrarMalhaFacial: true,
    mostrarRegioesSegmentadas: true,
  });
  const autoDetectedForUrlRef = useRef<string | null>(null);
  const pythonVisionUnavailableRef = useRef<boolean>(false);
  const [photoHash, setPhotoHash] = useState<string>('');
  const [bodySelection, setBodySelection] = useState<BodySelectionResult | null>(null);
  const [isDetectingBodySelection, setIsDetectingBodySelection] = useState<boolean>(false);
  const [isBodyEditorOpen, setIsBodyEditorOpen] = useState<boolean>(false);
  const autoBodySelectionForUrlRef = useRef<string | null>(null);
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
  const [cpuProfileConfig, setCpuProfileConfig] = useState<CpuProfileConfig | null>(null);
  const [availableCpuProfiles, setAvailableCpuProfiles] = useState<Record<string, CpuProfileConfig>>({});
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
    let cancelled = false;
    setImageElement(null);
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (!cancelled) setImageElement(img);
    };
    img.src = photoUrl;
    return () => {
      cancelled = true;
    };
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
      if (engData.perfil_cpu_android) setCpuProfileConfig(engData.perfil_cpu_android);
      if (engData.perfis_cpu_disponiveis) setAvailableCpuProfiles(engData.perfis_cpu_disponiveis);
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

  const resetAnnotationsForNewPhoto = () => {
    masksUndoRef.current = [];
    masksRedoRef.current = [];
    jointsUndoRef.current = [];
    jointsRedoRef.current = [];
    setMasks(criarEstadoInicialMascaras());
    setJoints(ARTICULACOES_INICIAIS.map((j) => ({ ...j })));
    setVisionAnalysis(null);
    setBodySelection(null);
    setPhotoHash('');
    setIsBodyEditorOpen(false);
    autoDetectedForUrlRef.current = null;
    autoBodySelectionForUrlRef.current = null;
  };

  const handleSelectPhotoFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        resetAnnotationsForNewPhoto();
        setPhotoUrl(reader.result);
        setPhotoImported(true);
        setPhotoName(file.name);
        setResultDataUrl(null);
        setCanSaveHistory(false);
        setStatusMessage(`Imagem "${file.name}" importada. Iniciando identificação anatômica automática (MediaPipe Holistic)...`);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleSelectSamplePhoto = (url: string, nome: string, posturaSugerida: string) => {
    resetAnnotationsForNewPhoto();
    setPhotoUrl(url);
    setPhotoImported(true);
    setPhotoName(nome);
    setPosture(posturaSugerida);
    setResultDataUrl(null);
    setCanSaveHistory(false);
    setStatusMessage(`Imagem "${nome}" carregada. Iniciando identificação anatômica automática (MediaPipe Holistic)...`);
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
          origem: 'manual',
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

  const extractImageDataUrl = (img: HTMLImageElement, currentUrl: string | null): string => {
    if (currentUrl && currentUrl.startsWith('data:image/')) {
      return currentUrl;
    }
    const canvas = document.createElement('canvas');
    canvas.width = img.naturalWidth || img.width;
    canvas.height = img.naturalHeight || img.height;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    }
    return canvas.toDataURL('image/png');
  };

  const runMediaPipeDetection = useCallback(
    async (img: HTMLImageElement, currentUrl: string) => {
      setIsDetectingVision(true);
      setStatusMessage('Identificando corpo inteiro, contorno, esqueleto, rosto e mãos automaticamente (MediaPipe Holistic offline)...');

      try {
        let res: (VisionDetectResponse & { error?: string }) | null = null;

        if (!pythonVisionUnavailableRef.current) {
          try {
            const dataUrl = extractImageDataUrl(img, currentUrl);
            const response = await fetch('/api/vision/detect', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                imagem_base64: dataUrl,
                incluir_segmentacao: true,
              }),
            });
            const pyRes: VisionDetectResponse & { error?: string } = await response.json();
            if (response.ok && !pyRes.error && pyRes.mediapipe_ativo) {
              res = pyRes;
            } else {
              pythonVisionUnavailableRef.current = true;
            }
          } catch {
            pythonVisionUnavailableRef.current = true;
          }
        }

        if (!res) {
          res = await detectarAnatomiaMediaPipeNavegador(img, true);
        }

        setVisionAnalysis(res);

        if (!res.detectado) {
          setStatusMessage(res.motivo || 'Nenhuma pessoa ou rosto detectado pelo MediaPipe.');
          return;
        }

        if (res.postura_sugerida) {
          setPosture(res.postura_sugerida);
        }

        const ausentesJointMap = new Map(
          (res.articulacoes_nao_identificadas || []).map((a) => [a.id_ponto, a]),
        );

        setJoints((prev) => {
          pushJointsUndo(prev);
          return prev.map((j) => {
            if (j.bloqueado) return j;
            const sug = res.articulacoes_sugeridas?.[j.id_ponto];
            if (sug) {
              return {
                ...j,
                x: Number(Math.max(0, Math.min(1, sug.x)).toFixed(4)),
                y: Number(Math.max(0, Math.min(1, sug.y)).toFixed(4)),
                confianca: sug.confianca ?? 0.9,
                identificado: true,
                excluido: false,
                motivo_ausencia: undefined,
              };
            }
            const aus = ausentesJointMap.get(j.id_ponto);
            if (aus) {
              return {
                ...j,
                identificado: false,
                excluido: true,
                confianca: aus.confianca,
                motivo_ausencia: aus.motivo,
              };
            }
            return j;
          });
        });

        const ausentesRegMap = new Map(
          (res.regioes_nao_identificadas || []).map((r) => [r.id_regiao, r]),
        );
        let regioesAtualizadas = 0;

        setMasks((prev) => {
          pushMasksUndo(prev);
          const next = { ...prev };

          // Desativa regiões ausentes que não tenham sido pintadas manualmente
          for (const [regionId, aus] of ausentesRegMap.entries()) {
            const existing = next[regionId];
            if (!existing || existing.bloqueada || existing.origem === 'manual') continue;
            next[regionId] = {
              ...existing,
              ativa: false,
              concluida: false,
              confianca: aus.confianca,
              origem: 'ausente_mediapipe',
              status_identificacao: 'indisponivel',
              motivo_status: aus.motivo,
              tracos: [],
            };
          }

          if (res.mascaras_sugeridas) {
            for (const [regionId, box] of Object.entries(res.mascaras_sugeridas)) {
              const existing = next[regionId];
              if (!existing || existing.bloqueada) continue;
              regioesAtualizadas += 1;

              const isManual = existing.origem === 'manual' && existing.tracos.length > 0;
              if (isManual) {
                next[regionId] = {
                  ...existing,
                  centro_x: box.centro_x,
                  centro_y: box.centro_y,
                  raio_x: box.raio_x,
                  raio_y: box.raio_y,
                  confianca: box.confianca,
                  status_identificacao: box.status || 'identificada',
                  motivo_status: box.motivo_status,
                };
              } else {
                const strokes =
                  box.tracos && box.tracos.length > 0
                    ? box.tracos
                    : [
                        {
                          x: box.centro_x,
                          y: box.centro_y,
                          r: Math.round(Math.max(8, Math.min(64, Math.max(box.raio_x, box.raio_y) * 540))),
                          tipo: 'adicionar' as const,
                        },
                      ];

                next[regionId] = {
                  ...existing,
                  ativa: true,
                  concluida: regionId !== 'mascara_corporal',
                  transparencia: regionId === 'mascara_corporal' ? 0.72 : 0.65,
                  confianca: box.confianca,
                  origem: box.origem || 'mediapipe_holistic',
                  status_identificacao: box.status || 'identificada',
                  motivo_status: box.motivo_status,
                  centro_x: box.centro_x,
                  centro_y: box.centro_y,
                  raio_x: box.raio_x,
                  raio_y: box.raio_y,
                  tracos: strokes,
                };
              }
            }
          }
          return next;
        });

        const identCount = Object.keys(res.articulacoes_sugeridas || {}).length;
        const confPct = Math.round((res.confianca_media ?? 0) * 100);
        const pessoasCount = res.pessoas_detectadas_count ?? 1;
        setStatusMessage(
          `Identificação automática concluída em ${res.tempo_ms} ms (${confPct}% confiança): ` +
            `${pessoasCount} pessoa(s), ${identCount}/19 articulações, ${res.face_landmarks_count} marcos faciais, ` +
            `${res.maos_detectadas} mão(s), ${regioesAtualizadas} máscara(s) prontas para edição direta.`,
        );
      } catch (error) {
        setStatusMessage(
          `Erro na detecção MediaPipe: ${error instanceof Error ? error.message : 'Falha desconhecida'}.`,
        );
      } finally {
        setIsDetectingVision(false);
      }
    },
    [],
  );

  const applyBodySelectionToState = useCallback(
    (sel: BodySelectionResult) => {
      setBodySelection(sel);

      if (sel.vista_costas) {
        setPosture((prev) => (prev === 'frente' ? 'costas' : prev));
      }

      if (Array.isArray(sel.articulacoes) && sel.articulacoes.length > 0) {
        const selJointMap = new Map(sel.articulacoes.map((j) => [j.id_ponto, j]));
        setJoints((prev) =>
          prev.map((j) => {
            if (j.bloqueado) return j;
            const sj = selJointMap.get(j.id_ponto);
            if (!sj) return j;
            return {
              ...j,
              x: Number(Math.max(0, Math.min(1, sj.x)).toFixed(4)),
              y: Number(Math.max(0, Math.min(1, sj.y)).toFixed(4)),
              confianca: sj.confianca ?? j.confianca,
              identificado: sj.visivel !== false,
              excluido: sj.visivel === false || Boolean(sj.excluido),
            };
          }),
        );
      }

      if (Array.isArray(sel.contorno_poligono) && sel.contorno_poligono.length >= 3) {
        const xs = sel.contorno_poligono.map((p) => p[0]);
        const ys = sel.contorno_poligono.map((p) => p[1]);
        const minX = Math.min(...xs);
        const maxX = Math.max(...xs);
        const minY = Math.min(...ys);
        const maxY = Math.max(...ys);
        const step = Math.max(1, Math.floor(sel.contorno_poligono.length / 28));
        const strokes = sel.contorno_poligono
          .filter((_, idx) => idx % step === 0)
          .map((p) => ({ x: p[0], y: p[1], r: 24, tipo: 'adicionar' as const }));

        setMasks((prev) => {
          const next = { ...prev };
          const corp = next.mascara_corporal;
          if (corp && !corp.bloqueada) {
            next.mascara_corporal = {
              ...corp,
              ativa: true,
              concluida: false,
              origem: sel.origem || 'selecao_corporal',
              confianca: sel.confianca_selecao,
              suavizacao_borda: sel.suavizacao_borda_px ?? corp.suavizacao_borda,
              centro_x: Number(((minX + maxX) / 2).toFixed(4)),
              centro_y: Number(((minY + maxY) / 2).toFixed(4)),
              raio_x: Number(Math.max(0.08, (maxX - minX) / 2).toFixed(4)),
              raio_y: Number(Math.max(0.12, (maxY - minY) / 2).toFixed(4)),
              tracos: strokes,
            };
          }
          for (const [partId, summary] of Object.entries(sel.partes_resumo || {})) {
            const existing = next[partId];
            if (!existing || existing.bloqueada) continue;
            const cx = (summary.caixa_norm.x_min + summary.caixa_norm.x_max) / 2;
            const cy = (summary.caixa_norm.y_min + summary.caixa_norm.y_max) / 2;
            const rx = Math.max(0.03, (summary.caixa_norm.x_max - summary.caixa_norm.x_min) / 2);
            const ry = Math.max(0.03, (summary.caixa_norm.y_max - summary.caixa_norm.y_min) / 2);
            const manualStrokes = (sel.partes_tracos || [])
              .filter((t) => t.id_regiao === partId)
              .map((t) => ({ x: t.x, y: t.y, r: t.r, tipo: 'adicionar' as const }));
            if (existing.origem !== 'manual' || manualStrokes.length > 0) {
              next[partId] = {
                ...existing,
                ativa: true,
                origem: manualStrokes.length > 0 ? 'manual' : 'selecao_corporal',
                centro_x: Number(cx.toFixed(4)),
                centro_y: Number(cy.toFixed(4)),
                raio_x: Number(rx.toFixed(4)),
                raio_y: Number(ry.toFixed(4)),
                tracos:
                  manualStrokes.length > 0
                    ? manualStrokes
                    : [{ x: cx, y: cy, r: Math.round(Math.max(10, Math.min(48, Math.max(rx, ry) * 420))), tipo: 'adicionar' as const }],
              };
            }
          }
          return next;
        });
      }
    },
    [],
  );

  const runAutoBodySelection = useCallback(
    async (
      img: HTMLImageElement,
      currentUrl: string,
      forceReanalyze = false,
      knownHash?: string,
    ): Promise<BodySelectionResult | null> => {
      setIsDetectingBodySelection(true);
      try {
        const dataUrl = extractImageDataUrl(img, currentUrl);
        const hash = knownHash || (await calcularHashSha256DataUrl(dataUrl));
        setPhotoHash(hash);

        if (!forceReanalyze && hash) {
          try {
            const cachedRes = await fetch(`/api/body-selection/${encodeURIComponent(hash)}`);
            if (cachedRes.ok) {
              const cachedData = await cachedRes.json();
              if (cachedData.encontrado && cachedData.selecao) {
                const loaded: BodySelectionResult = {
                  ...cachedData.selecao,
                  sucesso: true,
                  recusada: false,
                  motivo_recusa: '',
                  hash_foto: hash,
                  origem: cachedData.selecao.origem || 'cache_salva',
                };
                applyBodySelectionToState(loaded);
                return loaded;
              }
            }
          } catch {
            // Segue para seleção automática se cache falhar
          }
        }

        let result: BodySelectionResult | null = null;
        try {
          const resp = await fetch('/api/body-selection/auto', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              imagem_base64: dataUrl,
              hash_foto: hash,
              perfil_cpu: cpuProfileConfig?.id || 'equilibrado_cpu',
              postura_dica: posture,
            }),
          });
          const data = await resp.json();
          if (resp.ok && data && Array.isArray(data.contorno_poligono) && data.contorno_poligono.length >= 3) {
            result = { ...data, hash_foto: data.hash_foto || hash };
          }
        } catch {
          // Fallback para motor no navegador
        }

        if (!result) {
          result = await executarSelecaoCorporalNavegadorFallback(img, hash, posture);
        }

        applyBodySelectionToState(result);
        return result;
      } finally {
        setIsDetectingBodySelection(false);
      }
    },
    [applyBodySelectionToState, cpuProfileConfig?.id, posture],
  );

  // Disparo 100% automático assim que uma fotografia é carregada no canvas
  useEffect(() => {
    if (photoImported && imageElement && photoUrl && autoDetectedForUrlRef.current !== photoUrl) {
      autoDetectedForUrlRef.current = photoUrl;
      void runMediaPipeDetection(imageElement, photoUrl);
    }
  }, [photoImported, imageElement, photoUrl, runMediaPipeDetection]);

  useEffect(() => {
    if (photoImported && imageElement && photoUrl && autoBodySelectionForUrlRef.current !== photoUrl) {
      autoBodySelectionForUrlRef.current = photoUrl;
      void runAutoBodySelection(imageElement, photoUrl, false);
    }
  }, [photoImported, imageElement, photoUrl, runAutoBodySelection]);

  const handleDetectMediaPipe = async () => {
    if (!imageElement || !photoUrl) {
      setStatusMessage('Importe ou selecione uma fotografia antes de executar a detecção MediaPipe.');
      return;
    }
    autoDetectedForUrlRef.current = photoUrl;
    await runMediaPipeDetection(imageElement, photoUrl);
    await runAutoBodySelection(imageElement, photoUrl, true, photoHash || undefined);
  };

  const handleSaveBodySelectionManual = async (finalSel: BodySelectionResult) => {
    const hash = finalSel.hash_foto || photoHash;
    try {
      if (hash) {
        const resp = await fetch('/api/body-selection/manual', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            hash_foto: hash,
            contorno_poligono: finalSel.contorno_poligono,
            suavizacao_borda_px: finalSel.suavizacao_borda_px ?? 3,
            articulacoes: finalSel.articulacoes,
            ossos_ativos: finalSel.ossos_ativos,
            partes_resumo: finalSel.partes_resumo,
            partes_tracos: finalSel.partes_tracos || [],
            resolucao_original: finalSel.resolucao_original,
            vista_costas: finalSel.vista_costas,
            confianca_selecao: finalSel.confianca_selecao,
          }),
        });
        const saved = await resp.json();
        if (resp.ok && saved?.selecao) {
          applyBodySelectionToState({ ...finalSel, ...saved.selecao, origem: 'manual_salva' });
        } else {
          applyBodySelectionToState({ ...finalSel, origem: 'manual_local' });
        }
      } else {
        applyBodySelectionToState({ ...finalSel, origem: 'manual_local' });
      }
      setIsBodyEditorOpen(false);
      setStatusMessage(
        `Seleção corporal salva (${finalSel.contorno_poligono.length} pontos, suavização ${finalSel.suavizacao_borda_px ?? 3} px) e sincronizada com o motor.`,
      );
    } catch (err) {
      applyBodySelectionToState({ ...finalSel, origem: 'manual_local' });
      setIsBodyEditorOpen(false);
      setStatusMessage(
        `Seleção corporal aplicada na sessão (${err instanceof Error ? err.message : 'erro ao gravar no servidor'}).`,
      );
    }
  };

  const handleGenerate = async () => {
    if (!imageElement) return;
    const profile = profiles[String(targetAge)];
    if (!profile) {
      setStatusMessage('Aguarde o carregamento dos perfis de idade 1–60.');
      return;
    }

    setIsProcessing(true);
    setProgressPct(15);
    setProgressText('Enviando imagem ao motor Python local (Pillow/OpenCV/SciPy/skimage)...');
    setStatusMessage(null);
    setCanSaveHistory(false);

    const progressTimer = window.setInterval(() => {
      setProgressPct((prev) => (prev < 82 ? prev + 9 : prev));
    }, 320);

    try {
      const dataUrl = extractImageDataUrl(imageElement, photoUrl);
      setProgressPct(35);
      setProgressText('Executando etapas Python na CPU (MediaPipe, OpenCV, SciPy, scikit-image)...');

      const response = await fetch('/api/engine/process', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imagem_base64: dataUrl,
          source_age: sourceAge,
          target_age: targetAge,
          masks: Object.values(masks),
          joints,
          options: {
            intensidade_global: intensidadeGlobal,
            interpolacao: interpolacaoModo,
            postura: posture,
            perfil_cpu: cpuProfileConfig?.id,
            engines_config: {
              ...enginesConfig,
              ...(cpuProfileConfig ? { perfil_cpu_android: cpuProfileConfig } : {}),
            },
            detectar_mediapipe: true,
            ...(bodySelection
              ? {
                  body_selection: {
                    hash_foto: photoHash || bodySelection.hash_foto,
                    contorno_poligono: bodySelection.contorno_poligono,
                    suavizacao_borda_px: bodySelection.suavizacao_borda_px ?? 3,
                    partes_tracos: bodySelection.partes_tracos || [],
                    vista_costas: bodySelection.vista_costas,
                  },
                }
              : {}),
          },
        }),
      });

      const res = await response.json();
      const pythonMissingLibs =
        (!response.ok || !res.sucesso) &&
        /Pillow|PIL|NumPy|OpenCV|MediaPipe|não está instalado|não disponível/i.test(
          String(res.error || res.relatorio_erro?.causa_identificada || ''),
        );

      if (pythonMissingLibs) {
        setProgressText('Executando motor geométrico CPU local no navegador...');
        const browserRes = await executarMotorGeometricoNavegador({
          imageElement,
          sourceAge,
          targetAge,
          profile,
          sourceProfile: sourceAge !== null ? profiles[String(sourceAge)] : undefined,
          masks: Object.values(masks),
          joints,
          intensidadeGlobal,
          enginesConfig,
          cpuProfile: cpuProfileConfig,
          visionAnalysis,
          bodySelection,
          onProgress: (pct, etapa) => {
            setProgressPct(pct);
            setProgressText(etapa);
          },
        });
        setProgressPct(100);
        setTechnicalReport(browserRes.relatorioTecnico);
        setErrorReport(browserRes.relatorioErro);
        if (browserRes.sucesso && browserRes.dataUrl) {
          setResultDataUrl(browserRes.dataUrl);
          setCanSaveHistory(true);
          const ms = browserRes.relatorioTecnico?.tempo_processamento_ms ?? 0;
          setStatusMessage(`Imagem gerada em ${ms} ms pelo motor CPU local (navegador).`);
        } else {
          setCanSaveHistory(false);
          setStatusMessage('Erro durante o processamento CPU. Consulte a aba Relatórios.');
        }
        return;
      }

      if (!response.ok && !res.relatorio_erro) {
        throw new Error(res.error || 'Falha ao processar imagem no motor Python.');
      }

      setProgressPct(100);
      setProgressText(res.sucesso ? 'Processamento Python concluído.' : 'Falha no processamento Python.');
      if (res.relatorio_tecnico) setTechnicalReport(res.relatorio_tecnico);
      if (res.relatorio_erro) setErrorReport(res.relatorio_erro);

      if (res.sucesso && res.dataUrl) {
        setResultDataUrl(res.dataUrl);
        setCanSaveHistory(true);
        const ms = res.relatorio_tecnico?.tempo_processamento_ms ?? 0;
        setStatusMessage(`Imagem gerada em ${ms} ms pelo motor Python local (CPU).`);
      } else {
        setCanSaveHistory(false);
        setStatusMessage('Erro durante o processamento Python. Consulte a aba Relatórios.');
      }
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Erro desconhecido ao acionar motor Python.';
      setProgressPct(0);
      setProgressText('Falha ao conectar com o motor Python.');
      setErrorReport({
        ocorreu_erro: true,
        nome_erro: 'PythonEngineBridgeError',
        tipo_erro: 'ProcessamentoLocal',
        arquivo_envolvido: 'engine/age_engine.py',
        funcao_envolvida: 'generate_age_image',
        etapa_processamento: 'Ponte Python',
        momento_ocorrencia: new Date().toISOString(),
        causa_identificada: msg,
        detalhes_tecnicos: msg,
        possivel_solucao: 'Verifique se as bibliotecas Python (PIL, numpy, cv2, scipy, skimage, mediapipe) estão acessíveis.',
      });
      setCanSaveHistory(false);
      setStatusMessage(`Erro no motor Python: ${msg}`);
    } finally {
      window.clearInterval(progressTimer);
      setIsProcessing(false);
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
            isDetectingVision={isDetectingVision}
            visionAnalysis={visionAnalysis}
            overlayOptions={overlayOptions}
            progressPct={progressPct}
            progressText={progressText}
            canSaveHistory={canSaveHistory}
            profiles={profiles}
            customFunctions={customFunctions}
            statusMessage={statusMessage}
            onSelectPhotoFile={handleSelectPhotoFile}
            onSelectSamplePhoto={handleSelectSamplePhoto}
            onDetectMediaPipe={handleDetectMediaPipe}
            onChangeOverlayOptions={setOverlayOptions}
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
            photoHash={photoHash}
            bodySelection={bodySelection}
            isDetectingBodySelection={isDetectingBodySelection}
            isBodyEditorOpen={isBodyEditorOpen}
            onOpenBodyEditor={() => setIsBodyEditorOpen(true)}
            onCloseBodyEditor={() => setIsBodyEditorOpen(false)}
            onReanalyzeBodySelection={async () => {
              if (!imageElement || !photoUrl) return null;
              return runAutoBodySelection(imageElement, photoUrl, true, photoHash || undefined);
            }}
            onSaveBodySelectionManual={handleSaveBodySelectionManual}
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
            cpuProfile={cpuProfileConfig}
            availableCpuProfiles={availableCpuProfiles}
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
