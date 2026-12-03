import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Brush,
  CheckCircle2,
  Download,
  Eraser,
  Eye,
  EyeOff,
  History as HistoryIcon,
  ImagePlus,
  Layers,
  Lock,
  Move,
  Play,
  Plus,
  Redo2,
  RotateCcw,
  Save,
  ScanFace,
  SlidersHorizontal,
  Trash2,
  Undo2,
  Unlock,
} from 'lucide-react';
import {
  ETAPAS_SEQUENCIA_GUIADA,
  MASCARA_CORPORAL_BASE,
  POSTURAS_CORPORAIS,
  REGIOES_CAPILARES,
  REGIOES_ESQUELETO_MEMBROS,
  REGIOES_FACIAIS_DETALHES,
  REGIOES_MUSCULARES_EXTERNAS,
  SAMPLE_PHOTOS,
  obterRegioesPorCamadaEPostura,
  type EtapaSequenciaId,
} from '../data/anatomicalCatalog';
import { StudioCanvas } from './StudioCanvas';
import { BodyMaskEditor } from './BodyMaskEditor';
import type {
  AgeProfile,
  BodySelectionResult,
  CustomFunctionRecord,
  JointPointState,
  MaskLayerType,
  MaskRegionState,
  MaskToolType,
  MaskViewMode,
  OrientationMode,
  StudioMode,
  VisionDetectResponse,
  VisionOverlaySettings,
} from '../types/studio';

interface StudioWorkspaceProps {
  photoUrl: string | null;
  photoImported: boolean;
  photoName: string;
  imageElement: HTMLImageElement | null;
  resultDataUrl: string | null;
  posture: string;
  orientationPreview: OrientationMode;
  masks: Record<string, MaskRegionState>;
  joints: JointPointState[];
  sourceAge: number | null;
  targetAge: number;
  intensidadeGlobal: number;
  interpolacaoModo: string;
  isProcessing: boolean;
  isDetectingVision: boolean;
  visionAnalysis: VisionDetectResponse | null;
  overlayOptions: VisionOverlaySettings;
  progressPct: number;
  progressText: string;
  canSaveHistory: boolean;
  profiles: Record<string, AgeProfile>;
  customFunctions: CustomFunctionRecord[];
  statusMessage: string | null;
  onSelectPhotoFile: (file: File) => void;
  onSelectSamplePhoto: (url: string, nome: string, posturaSugerida: string) => void;
  onDetectMediaPipe: () => void;
  onChangeOverlayOptions: (next: VisionOverlaySettings) => void;
  onChangePosture: (postura: string) => void;
  onChangeOrientationPreview: (o: OrientationMode) => void;
  onPaintMask: (regionId: string, xNorm: number, yNorm: number, isStart: boolean, tool: MaskToolType, brushSize: number) => void;
  onRepositionMask: (regionId: string, dxNorm: number, dyNorm: number, isStart: boolean) => void;
  onUpdateMaskConfig: (regionId: string, patch: Partial<MaskRegionState>) => void;
  onSetRegionsConcluded: (regionIds: string[], concluida: boolean) => void;
  onDeleteMaskRegion: (regionId: string) => void;
  onClearAllMasks: () => void;
  onUndoMasks: () => void;
  onRedoMasks: () => void;
  onMoveJoint: (jointId: string, xNorm: number, yNorm: number, isStart: boolean) => void;
  onUpdateJoint: (jointId: string, patch: Partial<JointPointState>) => void;
  onAddCustomJoint: (nome: string, regiaoAssociada: string) => void;
  onRestoreDefaultJoints: () => void;
  onUndoJoints: () => void;
  onRedoJoints: () => void;
  onSaveJointPositions: () => void;
  onChangeSourceAge: (age: number | null) => void;
  onChangeTargetAge: (age: number) => void;
  onChangeIntensidadeGlobal: (val: number) => void;
  onChangeInterpolacaoModo: (val: string) => void;
  onGenerate: () => void;
  onSaveFinalImage: () => void;
  onSaveToHistory: () => void;
  photoHash: string;
  bodySelection: BodySelectionResult | null;
  isDetectingBodySelection: boolean;
  isBodyEditorOpen: boolean;
  onOpenBodyEditor: () => void;
  onCloseBodyEditor: () => void;
  onReanalyzeBodySelection: () => Promise<BodySelectionResult | null>;
  onSaveBodySelectionManual: (finalSelection: BodySelectionResult) => Promise<void>;
}

export const StudioWorkspace: React.FC<StudioWorkspaceProps> = ({
  photoUrl,
  photoImported,
  photoName,
  imageElement,
  resultDataUrl,
  posture,
  orientationPreview,
  masks,
  joints,
  sourceAge,
  targetAge,
  intensidadeGlobal,
  interpolacaoModo,
  isProcessing,
  isDetectingVision,
  visionAnalysis,
  overlayOptions,
  progressPct,
  progressText,
  canSaveHistory,
  customFunctions,
  statusMessage,
  onSelectPhotoFile,
  onSelectSamplePhoto,
  onDetectMediaPipe,
  onChangeOverlayOptions,
  onChangePosture,
  onPaintMask,
  onRepositionMask,
  onUpdateMaskConfig,
  onSetRegionsConcluded,
  onDeleteMaskRegion,
  onClearAllMasks,
  onUndoMasks,
  onRedoMasks,
  onMoveJoint,
  onUpdateJoint,
  onAddCustomJoint,
  onRestoreDefaultJoints,
  onUndoJoints,
  onRedoJoints,
  onSaveJointPositions,
  onChangeSourceAge,
  onChangeTargetAge,
  onChangeIntensidadeGlobal,
  onChangeInterpolacaoModo,
  onGenerate,
  onSaveFinalImage,
  onSaveToHistory,
  photoHash,
  bodySelection,
  isDetectingBodySelection,
  isBodyEditorOpen,
  onOpenBodyEditor,
  onCloseBodyEditor,
  onReanalyzeBodySelection,
  onSaveBodySelectionManual,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const bottomResultRef = useRef<HTMLElement | null>(null);

  const [studioMode, setStudioMode] = useState<StudioMode>('mascara');
  const [activeLayer, setActiveLayer] = useState<MaskLayerType>('corporal');
  const [selectedRegionId, setSelectedRegionId] = useState<string>('mascara_corporal');
  const [maskTool, setMaskTool] = useState<MaskToolType | 'reposicionar'>('pincel_criacao');
  const [maskViewMode, setMaskViewMode] = useState<MaskViewMode>('colorida');
  const [brushSize, setBrushSize] = useState<number>(26);
  const [selectedJointId, setSelectedJointId] = useState<string>('centro_cabeca');
  const [showJointLabels, setShowJointLabels] = useState<boolean>(true);
  const [newJointName, setNewJointName] = useState<string>('');
  const [regionFilter, setRegionFilter] = useState<string>('');
  const [onlyPostureRegions, setOnlyPostureRegions] = useState<boolean>(false);

  // Fluxo sequencial automático após importação:
  // 1. Corpo inteiro -> 2. Articulações (com nomes) -> 3. Músculos -> 4. Membros e cabeça -> Gerar imagem (Idade + Aplicar filtro)
  const [wizardActive, setWizardActive] = useState<boolean>(false);
  const [wizardStageIndex, setWizardStageIndex] = useState<number>(0);
  const [subRegionIndex, setSubRegionIndex] = useState<number>(0);
  const [masksFinalized, setMasksFinalized] = useState<boolean>(false);

  const muscularRegionsForPosture = useMemo(
    () => obterRegioesPorCamadaEPostura('muscular', posture),
    [posture],
  );
  const esqueletoRegionsForPosture = useMemo(
    () => obterRegioesPorCamadaEPostura('esqueleto', posture),
    [posture],
  );
  const facialCabeloRegionsForPosture = useMemo(
    () => [
      ...obterRegioesPorCamadaEPostura('facial', posture),
      ...obterRegioesPorCamadaEPostura('cabelo', posture),
    ],
    [posture],
  );

  const currentStage = ETAPAS_SEQUENCIA_GUIADA[wizardStageIndex] || ETAPAS_SEQUENCIA_GUIADA[0];

  const getRegionIdsForStage = (stageId: EtapaSequenciaId): string[] => {
    if (stageId === 'corpo_inteiro') return [MASCARA_CORPORAL_BASE.id_regiao];
    if (stageId === 'muscular') return REGIOES_MUSCULARES_EXTERNAS.map((r) => r.id_regiao);
    if (stageId === 'esqueleto') return REGIOES_ESQUELETO_MEMBROS.map((r) => r.id_regiao);
    if (stageId === 'facial_cabelo') {
      return [
        ...REGIOES_FACIAIS_DETALHES.map((r) => r.id_regiao),
        ...REGIOES_CAPILARES.map((r) => r.id_regiao),
      ];
    }
    return [];
  };

  const activateStage = (stageIdx: number) => {
    const clamped = Math.max(0, Math.min(ETAPAS_SEQUENCIA_GUIADA.length - 1, stageIdx));
    const stage = ETAPAS_SEQUENCIA_GUIADA[clamped];
    setWizardStageIndex(clamped);
    setWizardActive(true);
    setMasksFinalized(false);
    setSubRegionIndex(0);

    const idsEtapa = getRegionIdsForStage(stage.id);
    if (idsEtapa.length > 0) {
      onSetRegionsConcluded(idsEtapa, false);
    }

    if (stage.id === 'corpo_inteiro') {
      setStudioMode('mascara');
      setActiveLayer('corporal');
      setSelectedRegionId('mascara_corporal');
      setMaskTool('pincel_criacao');
    } else if (stage.id === 'articulacoes') {
      setStudioMode('articulacao');
      setShowJointLabels(true);
    } else if (stage.id === 'muscular') {
      setStudioMode('mascara');
      setActiveLayer('muscular');
      setMaskTool('pincel_criacao');
      const first = muscularRegionsForPosture[0] || REGIOES_MUSCULARES_EXTERNAS[0];
      if (first) setSelectedRegionId(first.id_regiao);
    } else if (stage.id === 'esqueleto') {
      setStudioMode('mascara');
      setActiveLayer('esqueleto');
      setMaskTool('pincel_criacao');
      const first = esqueletoRegionsForPosture[0] || REGIOES_ESQUELETO_MEMBROS[0];
      if (first) setSelectedRegionId(first.id_regiao);
    } else if (stage.id === 'facial_cabelo') {
      setStudioMode('mascara');
      setActiveLayer('facial');
      setMaskTool('pincel_criacao');
      const first = facialCabeloRegionsForPosture[0] || REGIOES_FACIAIS_DETALHES[0];
      if (first) setSelectedRegionId(first.id_regiao);
    }
  };

  // Ao selecionar fotografia, aguarda detecção automática via MediaPipe Holistic (sem obrigar desenho manual)
  useEffect(() => {
    setWizardActive(false);
    setMasksFinalized(false);
    setWizardStageIndex(0);
  }, [photoImported, photoUrl]);

  useEffect(() => {
    if (visionAnalysis?.detectado && !wizardActive) {
      setMasksFinalized(true);
    }
  }, [visionAnalysis, wizardActive]);

  // Quando a imagem final é gerada, rola suavemente para a área inferior da Home
  useEffect(() => {
    if (resultDataUrl && bottomResultRef.current) {
      bottomResultRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [resultDataUrl]);

  const startGuidedMasks = () => {
    activateStage(0);
  };

  const concludeCurrentMaskStage = () => {
    const idsConcluidos = getRegionIdsForStage(currentStage.id);
    if (idsConcluidos.length > 0) {
      onSetRegionsConcluded(idsConcluidos, true);
    }
    if (wizardStageIndex + 1 < ETAPAS_SEQUENCIA_GUIADA.length) {
      activateStage(wizardStageIndex + 1);
    } else {
      setWizardActive(false);
      setMasksFinalized(true);
    }
  };

  const goToPreviousMaskStage = () => {
    if (wizardStageIndex > 0) {
      activateStage(wizardStageIndex - 1);
    }
  };

  const stepSubRegion = (delta: number) => {
    const list =
      currentStage.id === 'muscular'
        ? muscularRegionsForPosture
        : currentStage.id === 'esqueleto'
          ? esqueletoRegionsForPosture
          : currentStage.id === 'facial_cabelo'
            ? facialCabeloRegionsForPosture
            : [];
    if (list.length === 0) return;
    const nextIdx = (subRegionIndex + delta + list.length) % list.length;
    setSubRegionIndex(nextIdx);
    setSelectedRegionId(list[nextIdx].id_regiao);
    setStudioMode('mascara');
    setActiveLayer(list[nextIdx].camada);
  };

  const selectedMask = masks[selectedRegionId] || Object.values(masks)[0];
  const selectedJoint = joints.find((j) => j.id_ponto === selectedJointId) || joints[0];

  const layerRegions = useMemo(() => {
    const base =
      activeLayer === 'corporal'
        ? [MASCARA_CORPORAL_BASE]
        : activeLayer === 'esqueleto'
          ? REGIOES_ESQUELETO_MEMBROS
          : activeLayer === 'muscular'
            ? REGIOES_MUSCULARES_EXTERNAS
            : activeLayer === 'facial'
              ? REGIOES_FACIAIS_DETALHES
              : REGIOES_CAPILARES;
    return base.filter((r) => {
      if (onlyPostureRegions && r.visivel_em_posturas.length > 0 && !r.visivel_em_posturas.includes(posture)) {
        return false;
      }
      if (regionFilter.trim()) {
        return r.nome_exibicao.toLowerCase().includes(regionFilter.trim().toLowerCase());
      }
      return true;
    });
  }, [activeLayer, onlyPostureRegions, posture, regionFilter]);

  const activeMaskCount = useMemo(
    () => Object.values(masks).filter((m) => m.ativa && m.tracos.length > 0).length,
    [masks],
  );

  const isPortraitLayout = orientationPreview === 'retrato';
  const stageRegions =
    currentStage.id === 'muscular'
      ? muscularRegionsForPosture
      : currentStage.id === 'esqueleto'
        ? esqueletoRegionsForPosture
        : currentStage.id === 'facial_cabelo'
          ? facialCabeloRegionsForPosture
          : [MASCARA_CORPORAL_BASE];

  const getStageNextButtonLabel = (stageId: EtapaSequenciaId) => {
    if (stageId === 'corpo_inteiro') return 'Concluir esta máscara (ir para Articulações)';
    if (stageId === 'articulacoes') return 'Concluir esta máscara (ir para Músculos)';
    if (stageId === 'muscular') return 'Concluir esta máscara (ir para Membros e cabeça)';
    if (stageId === 'esqueleto') return 'Concluir esta máscara (ir para Rosto e Cabelo)';
    return 'Concluir última máscara (liberar Gerar imagem)';
  };

  return (
    <div className="space-y-6">
      {/* BARRA INICIAL DA HOME: IMPORTAR IMAGEM + SEQUÊNCIA DE MÁSCARAS EM 4 ETAPAS + GERAR IMAGEM */}
      <section className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onSelectPhotoFile(file);
                e.currentTarget.value = '';
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 text-white whitespace-nowrap"
            >
              <ImagePlus className="w-4 h-4" />
              Importar imagem dos arquivos
            </button>

            {photoImported && (
              <>
                <button
                  type="button"
                  disabled={isDetectingVision || isProcessing || !imageElement}
                  onClick={onDetectMediaPipe}
                  className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-700 disabled:opacity-50 text-white whitespace-nowrap"
                >
                  <ScanFace className="w-4 h-4" />
                  {isDetectingVision
                    ? 'Identificando corpo e rosto...'
                    : 'Reanalisar automaticamente (MediaPipe Holistic)'}
                </button>
                <button
                  type="button"
                  disabled={!imageElement || !bodySelection}
                  onClick={onOpenBodyEditor}
                  className="inline-flex items-center gap-2 px-4 py-2.5 min-h-[40px] text-sm font-semibold rounded-lg bg-blue-700 hover:bg-blue-800 disabled:opacity-50 text-white whitespace-nowrap"
                >
                  <SlidersHorizontal className="w-4 h-4" />
                  {isDetectingBodySelection
                    ? 'Selecionando corpo...'
                    : 'Editar seleção corporal'}
                  {bodySelection && (
                    <span
                      className={`px-1.5 py-0.5 rounded text-[11px] font-mono ${
                        bodySelection.recusada
                          ? 'bg-red-500 text-white'
                          : bodySelection.alerta_revisao_manual || bodySelection.confianca_selecao < 0.6
                            ? 'bg-amber-400 text-neutral-950'
                            : 'bg-emerald-400 text-neutral-950'
                      }`}
                    >
                      {Math.round(bodySelection.confianca_selecao * 100)}%
                    </span>
                  )}
                </button>
                <button
                  type="button"
                  onClick={startGuidedMasks}
                  className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-semibold rounded-lg bg-neutral-900 dark:bg-slate-100 text-white dark:text-slate-900 hover:opacity-90 whitespace-nowrap"
                >
                  <Layers className="w-4 h-4" />
                  {wizardActive ? 'Reiniciar correção manual' : 'Corrigir máscaras manualmente (opcional)'}
                </button>
              </>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-neutral-500 dark:text-slate-400">Exemplos locais:</span>
            {SAMPLE_PHOTOS.map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => onSelectSamplePhoto(s.url, s.nome, s.posturaSugerida)}
                className="px-2.5 py-1.5 text-xs rounded-lg border border-neutral-200 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800 whitespace-nowrap"
              >
                {s.nome}
              </button>
            ))}
          </div>
        </div>

        {/* INDICADOR DE PROGRESSO DAS 5 MÁSCARAS + GERAR IMAGEM */}
        {photoImported && (
          <div className="grid grid-cols-2 sm:grid-cols-6 gap-2">
            {ETAPAS_SEQUENCIA_GUIADA.map((st, idx) => {
              const concluida = masksFinalized || (!masksFinalized && wizardActive && idx < wizardStageIndex);
              const atual = !masksFinalized && wizardActive && idx === wizardStageIndex;
              return (
                <button
                  key={st.id}
                  type="button"
                  onClick={() => activateStage(idx)}
                  className={`text-left px-3 py-2 rounded-lg border text-xs transition-colors ${
                    atual
                      ? 'border-blue-600 bg-blue-50 dark:bg-blue-950/40 text-blue-800 dark:text-blue-200 font-semibold'
                      : concluida
                        ? 'border-emerald-300 dark:border-emerald-800 bg-emerald-50/70 dark:bg-emerald-950/30 text-emerald-800 dark:text-emerald-300'
                        : 'border-neutral-200 dark:border-slate-800 text-neutral-600 dark:text-slate-400 hover:bg-neutral-50 dark:hover:bg-slate-800/50'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono text-[11px]">{st.numero}/5</span>
                    {concluida && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />}
                  </div>
                  <div className="truncate mt-0.5">{st.tituloCurto}</div>
                </button>
              );
            })}
            <div
              className={`px-3 py-2 rounded-lg border text-xs ${
                masksFinalized
                  ? 'border-emerald-600 bg-emerald-600 text-white font-semibold'
                  : 'border-dashed border-neutral-300 dark:border-slate-700 text-neutral-400 dark:text-slate-500'
              }`}
            >
              <div className="font-mono text-[11px]">Final</div>
              <div className="truncate mt-0.5">Gerar imagem</div>
            </div>
          </div>
        )}

        {/* ASSISTENTE ATIVO DE CADA MÁSCARA NA SEQUÊNCIA */}
        {photoImported && wizardActive && !masksFinalized && (
          <div className="rounded-lg border border-blue-200 dark:border-blue-900 bg-blue-50/70 dark:bg-blue-950/30 p-3.5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="space-y-1 min-w-[240px] flex-1">
                <div className="flex items-center gap-2 text-xs font-semibold text-blue-700 dark:text-blue-300">
                  <span>{currentStage.titulo}</span>
                  <span>·</span>
                  <span>Etapa {wizardStageIndex + 1} de {ETAPAS_SEQUENCIA_GUIADA.length}</span>
                </div>
                <p className="text-xs text-neutral-700 dark:text-slate-200">
                  {currentStage.descricao}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={wizardStageIndex === 0}
                  onClick={goToPreviousMaskStage}
                  className="inline-flex items-center gap-1 px-3 py-2 text-xs font-medium rounded-lg border border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900 disabled:opacity-40"
                >
                  <ArrowLeft className="w-3.5 h-3.5" />
                  Voltar
                </button>
                <button
                  type="button"
                  onClick={concludeCurrentMaskStage}
                  className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white"
                >
                  <CheckCircle2 className="w-4 h-4" />
                  {getStageNextButtonLabel(currentStage.id)}
                </button>
              </div>
            </div>

            {(currentStage.id === 'muscular' || currentStage.id === 'esqueleto' || currentStage.id === 'facial_cabelo') && (
              <div className="pt-2 border-t border-blue-200/70 dark:border-blue-900/60 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs">
                  <span className="font-medium text-neutral-700 dark:text-slate-300">
                    Região selecionada ({subRegionIndex + 1}/{stageRegions.length}):
                  </span>
                  <span
                    className="w-3 h-3 rounded-sm inline-block border border-black/15"
                    style={{ backgroundColor: `rgb(${(masks[selectedRegionId]?.cor_rgb || [37, 99, 235]).join(',')})` }}
                  />
                  <strong className="text-neutral-900 dark:text-slate-100">
                    {masks[selectedRegionId]?.nome_exibicao}
                  </strong>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => stepSubRegion(-1)}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900"
                  >
                    <ArrowLeft className="w-3 h-3" />
                    Anterior
                  </button>
                  <button
                    type="button"
                    onClick={() => stepSubRegion(1)}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-md bg-blue-600 text-white hover:bg-blue-700"
                  >
                    {currentStage.id === 'muscular'
                      ? 'Próximo músculo'
                      : currentStage.id === 'facial_cabelo'
                        ? 'Próxima região rosto/cabelo'
                        : 'Próximo membro'}
                    <ArrowRight className="w-3 h-3" />
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {photoImported && masksFinalized && (
          <div className="rounded-lg border border-emerald-200 dark:border-emerald-900 bg-emerald-50/70 dark:bg-emerald-950/30 px-3.5 py-2.5 space-y-2 text-xs text-emerald-900 dark:text-emerald-200">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span>
                IA local pronta: <strong>{visionAnalysis?.pessoas_detectadas_count ?? 1} pessoa(s)</strong> ·{' '}
                <strong>{activeMaskCount}</strong> máscara(s) ativa(s) ·{' '}
                <strong>{joints.filter((j) => !j.excluido).length}/19</strong> articulações ·{' '}
                <strong>{Object.values(masks).filter((m) => m.status_identificacao === 'identificada').length}</strong> identificada(s),{' '}
                <strong>{Object.values(masks).filter((m) => m.status_identificacao === 'estimada' || m.status_identificacao === 'parcialmente_visivel').length}</strong> estimada(s)/parciais,{' '}
                <strong>{visionAnalysis?.regioes_nao_identificadas?.length ?? 0}</strong> indisponível(is).
              </span>
              {visionAnalysis?.detectado && (
                <span className="font-mono font-semibold text-emerald-800 dark:text-emerald-300">
                  Confiança: {Math.round((visionAnalysis.confianca_media ?? 0) * 100)}% ·{' '}
                  {visionAnalysis.subpostura_detalhada || visionAnalysis.postura_sugerida || posture} ·{' '}
                  {visionAnalysis.enquadramento === 'corpo_inteiro' ? 'Corpo inteiro' : 'Parcial'} ·{' '}
                  {visionAnalysis.face_landmarks_count} marcos faciais · {visionAnalysis.maos_detectadas} mão(s)
                </span>
              )}
            </div>
            {visionAnalysis &&
              ((visionAnalysis.regioes_nao_identificadas?.length ?? 0) > 0 ||
                (visionAnalysis.articulacoes_nao_identificadas?.length ?? 0) > 0) && (
                <div className="rounded-md bg-amber-50/90 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-800 px-2.5 py-1.5 text-[11px] text-amber-900 dark:text-amber-200">
                  <strong>Regiões indisponíveis na fotografia (não inventadas):</strong>{' '}
                  {[
                    ...(visionAnalysis.regioes_nao_identificadas || []).map((r) => `${r.nome}`),
                  ]
                    .slice(0, 6)
                    .join(', ') ||
                    `${visionAnalysis.articulacoes_nao_identificadas?.length || 0} articulação(ões) fora do quadro ou ocultas`}
                  {(visionAnalysis.regioes_nao_identificadas?.length ?? 0) > 6
                    ? ` e mais ${(visionAnalysis.regioes_nao_identificadas?.length ?? 0) - 6}`
                    : ''}
                </div>
              )}
          </div>
        )}
        {photoImported && bodySelection && (bodySelection.recusada || bodySelection.alerta_revisao_manual || bodySelection.confianca_selecao < 0.6) && (
          <div className="rounded-lg border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-amber-900 dark:text-amber-200">
            <div>
              <strong>
                {bodySelection.recusada
                  ? 'Seleção automática recusada ou incompleta:'
                  : 'Revisão manual recomendada na seleção corporal:'}
              </strong>{' '}
              {bodySelection.motivo_recusa ||
                `Confiança da seleção em ${Math.round(bodySelection.confianca_selecao * 100)}%. Ajuste o contorno ou juntas antes de gerar.`}
            </div>
            <button
              type="button"
              onClick={onOpenBodyEditor}
              className="px-3 py-1.5 min-h-[36px] rounded-md bg-amber-600 hover:bg-amber-700 text-white font-semibold text-xs whitespace-nowrap"
            >
              Abrir editor guiado
            </button>
          </div>
        )}
      </section>

      {/* ÁREA PRINCIPAL DE EDIÇÃO */}
      <div
        className={`grid gap-6 items-start ${
          isPortraitLayout
            ? 'grid-cols-1 max-w-2xl mx-auto'
            : 'grid-cols-1 lg:grid-cols-12'
        }`}
      >
        {/* COLUNA ESQUERDA: FERRAMENTAS DE MÁSCARAS E ARTICULAÇÕES */}
        <aside
          className={`${
            isPortraitLayout ? 'order-2' : 'lg:col-span-4'
          } border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 space-y-4`}
        >
          <div className="grid grid-cols-2 gap-1 p-1 bg-neutral-100 dark:bg-slate-800 rounded-lg">
            <button
              type="button"
              onClick={() => setStudioMode('mascara')}
              className={`px-3 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                studioMode === 'mascara'
                  ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                  : 'text-neutral-600 dark:text-slate-400 hover:text-neutral-900 dark:hover:text-slate-200'
              }`}
            >
              Máscaras ({activeMaskCount})
            </button>
            <button
              type="button"
              onClick={() => setStudioMode('articulacao')}
              className={`px-3 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                studioMode === 'articulacao'
                  ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                  : 'text-neutral-600 dark:text-slate-400 hover:text-neutral-900 dark:hover:text-slate-200'
              }`}
            >
              Articulações ({joints.filter((j) => !j.excluido).length})
            </button>
          </div>

          <div className="space-y-1.5">
            <label className="block text-xs font-medium text-neutral-700 dark:text-slate-300">
              Posição e postura corporal na fotografia
            </label>
            <select
              value={posture}
              onChange={(e) => onChangePosture(e.target.value)}
              className="w-full rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-3 py-2 text-sm text-neutral-900 dark:text-slate-100"
            >
              {POSTURAS_CORPORAIS.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.nome}
                </option>
              ))}
            </select>
          </div>

          {studioMode === 'mascara' ? (
            <div className="space-y-4">
              {/* Camadas: Corporal + Esqueleto/Membros + Musculares + Facial/Detalhes + Cabelo */}
              <div className="grid grid-cols-3 sm:grid-cols-5 gap-1 p-1 bg-neutral-100 dark:bg-slate-800 rounded-lg">
                <button
                  type="button"
                  onClick={() => {
                    setActiveLayer('corporal');
                    setSelectedRegionId('mascara_corporal');
                  }}
                  className={`px-1.5 py-1.5 text-[11px] font-medium rounded-md transition-colors truncate ${
                    activeLayer === 'corporal'
                      ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                      : 'text-neutral-600 dark:text-slate-400'
                  }`}
                >
                  Corpo (1)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setActiveLayer('esqueleto');
                    const first = REGIOES_ESQUELETO_MEMBROS[0];
                    if (first) setSelectedRegionId(first.id_regiao);
                  }}
                  className={`px-1.5 py-1.5 text-[11px] font-medium rounded-md transition-colors truncate ${
                    activeLayer === 'esqueleto'
                      ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                      : 'text-neutral-600 dark:text-slate-400'
                  }`}
                >
                  Membros (32)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setActiveLayer('muscular');
                    const first = REGIOES_MUSCULARES_EXTERNAS[0];
                    if (first) setSelectedRegionId(first.id_regiao);
                  }}
                  className={`px-1.5 py-1.5 text-[11px] font-medium rounded-md transition-colors truncate ${
                    activeLayer === 'muscular'
                      ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                      : 'text-neutral-600 dark:text-slate-400'
                  }`}
                >
                  Músculos (21)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setActiveLayer('facial');
                    const first = REGIOES_FACIAIS_DETALHES[0];
                    if (first) setSelectedRegionId(first.id_regiao);
                  }}
                  className={`px-1.5 py-1.5 text-[11px] font-medium rounded-md transition-colors truncate ${
                    activeLayer === 'facial'
                      ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                      : 'text-neutral-600 dark:text-slate-400'
                  }`}
                >
                  Facial (10)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setActiveLayer('cabelo');
                    const first = REGIOES_CAPILARES[0];
                    if (first) setSelectedRegionId(first.id_regiao);
                  }}
                  className={`px-1.5 py-1.5 text-[11px] font-medium rounded-md transition-colors truncate ${
                    activeLayer === 'cabelo'
                      ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                      : 'text-neutral-600 dark:text-slate-400'
                  }`}
                >
                  Cabelo (3)
                </button>
              </div>

              {/* Ferramentas de Pincel */}
              <div className="grid grid-cols-4 gap-1.5">
                <button
                  type="button"
                  onClick={() => setMaskTool('pincel_criacao')}
                  className={`flex flex-col items-center justify-center py-2 px-1 rounded-lg border text-[11px] font-medium ${
                    maskTool === 'pincel_criacao'
                      ? 'border-blue-600 bg-blue-50 dark:bg-blue-950/40 text-blue-700 dark:text-blue-300'
                      : 'border-neutral-200 dark:border-slate-800 text-neutral-700 dark:text-slate-300'
                  }`}
                >
                  <Brush className="w-4 h-4 mb-1" />
                  Criar
                </button>
                <button
                  type="button"
                  onClick={() => setMaskTool('pincel_remocao')}
                  className={`flex flex-col items-center justify-center py-2 px-1 rounded-lg border text-[11px] font-medium ${
                    maskTool === 'pincel_remocao'
                      ? 'border-blue-600 bg-blue-50 dark:bg-blue-950/40 text-blue-700 dark:text-blue-300'
                      : 'border-neutral-200 dark:border-slate-800 text-neutral-700 dark:text-slate-300'
                  }`}
                >
                  <SlidersHorizontal className="w-4 h-4 mb-1" />
                  Remover
                </button>
                <button
                  type="button"
                  onClick={() => setMaskTool('borracha')}
                  className={`flex flex-col items-center justify-center py-2 px-1 rounded-lg border text-[11px] font-medium ${
                    maskTool === 'borracha'
                      ? 'border-blue-600 bg-blue-50 dark:bg-blue-950/40 text-blue-700 dark:text-blue-300'
                      : 'border-neutral-200 dark:border-slate-800 text-neutral-700 dark:text-slate-300'
                  }`}
                >
                  <Eraser className="w-4 h-4 mb-1" />
                  Borracha
                </button>
                <button
                  type="button"
                  onClick={() => setMaskTool('reposicionar')}
                  className={`flex flex-col items-center justify-center py-2 px-1 rounded-lg border text-[11px] font-medium ${
                    maskTool === 'reposicionar'
                      ? 'border-blue-600 bg-blue-50 dark:bg-blue-950/40 text-blue-700 dark:text-blue-300'
                      : 'border-neutral-200 dark:border-slate-800 text-neutral-700 dark:text-slate-300'
                  }`}
                >
                  <Move className="w-4 h-4 mb-1" />
                  Mover
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={onUndoMasks}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-neutral-200 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
                >
                  <Undo2 className="w-3.5 h-3.5" />
                  Desfazer
                </button>
                <button
                  type="button"
                  onClick={onRedoMasks}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-neutral-200 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
                >
                  <Redo2 className="w-3.5 h-3.5" />
                  Refazer
                </button>
                <button
                  type="button"
                  onClick={() => onDeleteMaskRegion(selectedRegionId)}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-neutral-200 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Apagar região
                </button>
                <button
                  type="button"
                  onClick={onClearAllMasks}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-red-200 dark:border-red-900 text-red-700 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-950/30"
                >
                  Limpar tudo
                </button>
              </div>

              <div className="space-y-2.5 pt-2 border-t border-neutral-100 dark:border-slate-800">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-neutral-600 dark:text-slate-400">Tamanho do pincel</span>
                  <span className="font-mono tabular-nums">{brushSize} px</span>
                </div>
                <input
                  type="range"
                  min={6}
                  max={64}
                  value={brushSize}
                  onChange={(e) => setBrushSize(Number(e.target.value))}
                  className="w-full accent-blue-600"
                />

                <div className="grid grid-cols-3 gap-1 p-1 bg-neutral-100 dark:bg-slate-800 rounded-lg">
                  {(['colorida', 'contorno', 'sobreposta'] as MaskViewMode[]).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => {
                        setMaskViewMode(mode);
                        onUpdateMaskConfig(selectedRegionId, { modo_visualizacao: mode });
                      }}
                      className={`py-1 text-xs font-medium rounded capitalize ${
                        maskViewMode === mode
                          ? 'bg-white dark:bg-slate-900 text-neutral-900 dark:text-slate-100 shadow-sm'
                          : 'text-neutral-600 dark:text-slate-400'
                      }`}
                    >
                      {mode}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-2 pt-2 border-t border-neutral-100 dark:border-slate-800">
                <div className="flex items-center justify-between gap-2">
                  <input
                    type="text"
                    value={regionFilter}
                    onChange={(e) => setRegionFilter(e.target.value)}
                    placeholder="Filtrar região..."
                    className="w-full rounded-md border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-2.5 py-1.5 text-xs"
                  />
                  <button
                    type="button"
                    onClick={() => setOnlyPostureRegions(!onlyPostureRegions)}
                    className={`px-2 py-1.5 text-[11px] rounded-md border whitespace-nowrap ${
                      onlyPostureRegions
                        ? 'border-blue-600 text-blue-600 dark:text-blue-400'
                        : 'border-neutral-200 dark:border-slate-700 text-neutral-600 dark:text-slate-400'
                    }`}
                  >
                    Da postura
                  </button>
                </div>

                <div className="max-h-44 overflow-y-auto divide-y divide-neutral-100 dark:divide-slate-800 border border-neutral-200 dark:border-slate-800 rounded-lg">
                  {layerRegions.map((reg) => {
                    const st = masks[reg.id_regiao];
                    const isSel = selectedRegionId === reg.id_regiao;
                    return (
                      <div
                        key={reg.id_regiao}
                        className={`flex items-center justify-between px-2.5 py-1.5 text-xs cursor-pointer ${
                          isSel
                            ? 'bg-blue-50 dark:bg-blue-950/30 font-medium'
                            : 'hover:bg-neutral-50 dark:hover:bg-slate-800/60'
                        }`}
                        onClick={() => setSelectedRegionId(reg.id_regiao)}
                      >
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span
                            className="w-3 h-3 rounded-sm shrink-0 border border-black/10"
                            style={{ backgroundColor: `rgb(${reg.cor_rgb.join(',')})` }}
                          />
                          <span className="truncate text-neutral-800 dark:text-slate-200" title={st?.motivo_status}>
                            {reg.nome_exibicao}
                          </span>
                          {st?.status_identificacao && (
                            <span
                              title={st.motivo_status}
                              className={`text-[10px] px-1 py-0.5 rounded shrink-0 ${
                                st.status_identificacao === 'identificada'
                                  ? 'bg-emerald-100 dark:bg-emerald-950 text-emerald-800 dark:text-emerald-300'
                                  : st.status_identificacao === 'indisponivel'
                                    ? 'bg-neutral-200 dark:bg-slate-800 text-neutral-600 dark:text-slate-400'
                                    : 'bg-amber-100 dark:bg-amber-950 text-amber-800 dark:text-amber-300'
                              }`}
                            >
                              {st.status_identificacao === 'identificada'
                                ? st.confianca != null
                                  ? `${Math.round(st.confianca * 100)}%`
                                  : 'Identificada'
                                : st.status_identificacao === 'estimada'
                                  ? 'Estimada'
                                  : st.status_identificacao === 'parcialmente_visivel'
                                    ? 'Parcial'
                                    : 'Indisponível'}
                            </span>
                          )}
                        </div>
                        <div className="flex items-center gap-1 shrink-0" onClick={(e) => e.stopPropagation()}>
                          <button
                            type="button"
                            title={st?.visivel ? 'Ocultar máscara' : 'Mostrar máscara'}
                            onClick={() => onUpdateMaskConfig(reg.id_regiao, { visivel: !st?.visivel })}
                            className="p-1 text-neutral-500 hover:text-neutral-900 dark:hover:text-slate-100"
                          >
                            {st?.visivel ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                          </button>
                          <button
                            type="button"
                            title={st?.bloqueada ? 'Desbloquear região' : 'Bloquear para proteção'}
                            onClick={() => onUpdateMaskConfig(reg.id_regiao, { bloqueada: !st?.bloqueada })}
                            className={`p-1 ${
                              st?.bloqueada
                                ? 'text-amber-600 dark:text-amber-400'
                                : 'text-neutral-500 hover:text-neutral-900 dark:hover:text-slate-100'
                            }`}
                          >
                            {st?.bloqueada ? <Lock className="w-3.5 h-3.5" /> : <Unlock className="w-3.5 h-3.5" />}
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {selectedMask && (
                <div className="space-y-2.5 pt-2 border-t border-neutral-100 dark:border-slate-800 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-neutral-900 dark:text-slate-100 truncate">
                      {selectedMask.nome_exibicao}
                    </span>
                    <button
                      type="button"
                      onClick={() => onUpdateMaskConfig(selectedMask.id_regiao, { bloqueada: !selectedMask.bloqueada })}
                      className={`px-2 py-1 rounded text-[11px] font-medium shrink-0 ${
                        selectedMask.bloqueada
                          ? 'bg-amber-100 dark:bg-amber-950 text-amber-800 dark:text-amber-300'
                          : 'bg-neutral-100 dark:bg-slate-800 text-neutral-700 dark:text-slate-300'
                      }`}
                    >
                      {selectedMask.bloqueada ? 'Protegida' : 'Editável'}
                    </button>
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <label className="space-y-1">
                      <span className="text-neutral-600 dark:text-slate-400 block">
                        Transparência ({Math.round(selectedMask.transparencia * 100)}%)
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={0.9}
                        step={0.05}
                        value={selectedMask.transparencia}
                        onChange={(e) => onUpdateMaskConfig(selectedMask.id_regiao, { transparencia: Number(e.target.value) })}
                        className="w-full accent-blue-600"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-neutral-600 dark:text-slate-400 block">
                        Intensidade ({Math.round(selectedMask.intensidade * 100)}%)
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={selectedMask.intensidade}
                        onChange={(e) => onUpdateMaskConfig(selectedMask.id_regiao, { intensidade: Number(e.target.value) })}
                        className="w-full accent-blue-600"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-neutral-600 dark:text-slate-400 block">
                        Margem ({selectedMask.margem_px} px)
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={80}
                        value={selectedMask.margem_px}
                        onChange={(e) => onUpdateMaskConfig(selectedMask.id_regiao, { margem_px: Number(e.target.value) })}
                        className="w-full accent-blue-600"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-neutral-600 dark:text-slate-400 block">
                        Margem prop. ({(selectedMask.margem_proporcional * 100).toFixed(1)}%)
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={0.1}
                        step={0.005}
                        value={selectedMask.margem_proporcional}
                        onChange={(e) => onUpdateMaskConfig(selectedMask.id_regiao, { margem_proporcional: Number(e.target.value) })}
                        className="w-full accent-blue-600"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-neutral-600 dark:text-slate-400 block">
                        Suavização ({Math.round(selectedMask.suavizacao_borda * 100)}%)
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={selectedMask.suavizacao_borda}
                        onChange={(e) => onUpdateMaskConfig(selectedMask.id_regiao, { suavizacao_borda: Number(e.target.value) })}
                        className="w-full accent-blue-600"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-neutral-600 dark:text-slate-400 block">
                        Tolerância ({Math.round(selectedMask.tolerancia * 100)}%)
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={0.5}
                        step={0.02}
                        value={selectedMask.tolerancia}
                        onChange={(e) => onUpdateMaskConfig(selectedMask.id_regiao, { tolerancia: Number(e.target.value) })}
                        className="w-full accent-blue-600"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-neutral-600 dark:text-slate-400 block">
                        Área proteção ({Math.round(selectedMask.area_protecao * 100)}%)
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={selectedMask.area_protecao}
                        onChange={(e) => onUpdateMaskConfig(selectedMask.id_regiao, { area_protecao: Number(e.target.value) })}
                        className="w-full accent-blue-600"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-neutral-600 dark:text-slate-400 block">
                        Limite def. ({Math.round(selectedMask.limite_deformacao * 100)}%)
                      </span>
                      <input
                        type="range"
                        min={0.04}
                        max={0.35}
                        step={0.01}
                        value={selectedMask.limite_deformacao}
                        onChange={(e) => onUpdateMaskConfig(selectedMask.id_regiao, { limite_deformacao: Number(e.target.value) })}
                        className="w-full accent-blue-600"
                      />
                    </label>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={onUndoJoints}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-neutral-200 dark:border-slate-700"
                >
                  <Undo2 className="w-3.5 h-3.5" />
                  Desfazer
                </button>
                <button
                  type="button"
                  onClick={onRedoJoints}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-neutral-200 dark:border-slate-700"
                >
                  <Redo2 className="w-3.5 h-3.5" />
                  Refazer
                </button>
                <button
                  type="button"
                  onClick={onSaveJointPositions}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-neutral-200 dark:border-slate-700"
                >
                  <Save className="w-3.5 h-3.5" />
                  Salvar posições
                </button>
                <button
                  type="button"
                  onClick={onRestoreDefaultJoints}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-neutral-200 dark:border-slate-700"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Restaurar padrão
                </button>
              </div>

              <label className="flex items-center gap-2 text-xs text-neutral-700 dark:text-slate-300">
                <input
                  type="checkbox"
                  checked={showJointLabels}
                  onChange={(e) => setShowJointLabels(e.target.checked)}
                  className="accent-blue-600"
                />
                Mostrar nomes dos pontos sobre a fotografia
              </label>

              <div className="max-h-56 overflow-y-auto divide-y divide-neutral-100 dark:divide-slate-800 border border-neutral-200 dark:border-slate-800 rounded-lg">
                {joints.map((j) => (
                  <div
                    key={j.id_ponto}
                    onClick={() => setSelectedJointId(j.id_ponto)}
                    className={`flex items-center justify-between px-2.5 py-1.5 text-xs cursor-pointer ${
                      selectedJointId === j.id_ponto
                        ? 'bg-blue-50 dark:bg-blue-950/30 font-medium'
                        : 'hover:bg-neutral-50 dark:hover:bg-slate-800/60'
                    } ${j.excluido ? 'opacity-50' : ''}`}
                    title={j.motivo_ausencia || undefined}
                  >
                    <div className="min-w-0 flex items-center gap-1.5">
                      <span className={`truncate ${j.excluido ? 'line-through' : ''}`}>{j.nome_exibicao}</span>
                      {j.confianca != null && !j.excluido && (
                        <span
                          className={`font-mono text-[10px] px-1 py-0.5 rounded ${
                            j.confianca >= 0.7
                              ? 'bg-emerald-100 dark:bg-emerald-950 text-emerald-800 dark:text-emerald-300'
                              : 'bg-amber-100 dark:bg-amber-950 text-amber-800 dark:text-amber-300'
                          }`}
                        >
                          {Math.round(j.confianca * 100)}%
                        </span>
                      )}
                      {j.excluido && j.motivo_ausencia && (
                        <span className="text-[10px] text-amber-700 dark:text-amber-300 shrink-0">Ausente</span>
                      )}
                    </div>
                    <div className="flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
                      <span className="font-mono text-[10px] text-neutral-500 dark:text-slate-400">
                        {Math.round(j.x * 100)},{Math.round(j.y * 100)}
                      </span>
                      <button
                        type="button"
                        onClick={() => onUpdateJoint(j.id_ponto, { bloqueado: !j.bloqueado })}
                        className="p-1 text-neutral-500"
                        title={j.bloqueado ? 'Desbloquear ponto' : 'Bloquear ponto'}
                      >
                        {j.bloqueado ? <Lock className="w-3.5 h-3.5 text-amber-600" /> : <Unlock className="w-3.5 h-3.5" />}
                      </button>
                      <button
                        type="button"
                        onClick={() => onUpdateJoint(j.id_ponto, { excluido: !j.excluido })}
                        className="p-1 text-neutral-500 hover:text-red-600"
                        title={j.excluido ? 'Restaurar ponto' : 'Excluir temporariamente'}
                      >
                        {j.excluido ? <RotateCcw className="w-3.5 h-3.5 text-blue-600" /> : <Trash2 className="w-3.5 h-3.5" />}
                      </button>
                    </div>
                  </div>
                ))}
              </div>

              {selectedJoint && (
                <div className="space-y-2 pt-2 border-t border-neutral-100 dark:border-slate-800 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-medium">{selectedJoint.nome_exibicao}</span>
                    <span className="font-mono text-neutral-500">
                      Precisão {Math.round(selectedJoint.precisao * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={1}
                    step={0.1}
                    value={selectedJoint.precisao}
                    onChange={(e) => onUpdateJoint(selectedJoint.id_ponto, { precisao: Number(e.target.value) })}
                    className="w-full accent-blue-600"
                  />
                </div>
              )}

              <div className="flex gap-1.5 pt-2 border-t border-neutral-100 dark:border-slate-800">
                <input
                  type="text"
                  value={newJointName}
                  onChange={(e) => setNewJointName(e.target.value)}
                  placeholder="Nome de novo ponto anatômico"
                  className="flex-1 rounded-md border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-2.5 py-1.5 text-xs"
                />
                <button
                  type="button"
                  onClick={() => {
                    if (newJointName.trim()) {
                      onAddCustomJoint(newJointName.trim(), selectedRegionId);
                      setNewJointName('');
                    }
                  }}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-md bg-neutral-900 dark:bg-slate-100 text-white dark:text-slate-900"
                >
                  <Plus className="w-3.5 h-3.5" />
                  Criar
                </button>
              </div>
            </div>
          )}
        </aside>

        {/* CENTRO: FOTOGRAFIA IMPORTADA E PINTURA DE MÁSCARAS / ARTICULAÇÕES */}
        <section
          className={`${
            isPortraitLayout ? 'order-1' : 'lg:col-span-5'
          } border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 space-y-3`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-neutral-500 dark:text-slate-400">
            <span className="truncate">
              Fotografia: <strong className="text-neutral-800 dark:text-slate-200">{photoName}</strong>
              {imageElement && (
                <span className="ml-2 font-mono tabular-nums">
                  ({imageElement.naturalWidth}×{imageElement.naturalHeight})
                </span>
              )}
            </span>
            <span className="font-medium text-neutral-700 dark:text-slate-300">
              Região ativa: {selectedMask?.nome_exibicao}
            </span>
          </div>

          {photoImported && imageElement && (
            <div className="rounded-lg border border-neutral-200 dark:border-slate-800 bg-neutral-50 dark:bg-slate-800/60 p-2.5 space-y-2">
              {studioMode === 'mascara' ? (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          setStudioMode('mascara');
                          setMaskTool('pincel_criacao');
                        }}
                        className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border text-xs font-semibold transition-colors ${
                          maskTool === 'pincel_criacao'
                            ? 'border-blue-600 bg-blue-600 text-white'
                            : 'border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-neutral-800 dark:text-slate-200'
                        }`}
                      >
                        <Brush className="w-3.5 h-3.5" />
                        Pincel
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setStudioMode('mascara');
                          setMaskTool('borracha');
                        }}
                        className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border text-xs font-semibold transition-colors ${
                          maskTool === 'borracha'
                            ? 'border-blue-600 bg-blue-600 text-white'
                            : 'border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-neutral-800 dark:text-slate-200'
                        }`}
                      >
                        <Eraser className="w-3.5 h-3.5" />
                        Borracha
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setStudioMode('mascara');
                          setMaskTool('pincel_remocao');
                        }}
                        className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border text-xs font-medium transition-colors ${
                          maskTool === 'pincel_remocao'
                            ? 'border-blue-600 bg-blue-600 text-white'
                            : 'border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-neutral-700 dark:text-slate-300'
                        }`}
                      >
                        <SlidersHorizontal className="w-3.5 h-3.5" />
                        Remover
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setStudioMode('mascara');
                          setMaskTool('reposicionar');
                        }}
                        className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border text-xs font-medium transition-colors ${
                          maskTool === 'reposicionar'
                            ? 'border-blue-600 bg-blue-600 text-white'
                            : 'border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-neutral-700 dark:text-slate-300'
                        }`}
                      >
                        <Move className="w-3.5 h-3.5" />
                        Mover
                      </button>
                    </div>

                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={onUndoMasks}
                        title="Desfazer"
                        className="inline-flex items-center gap-1 px-2 py-1.5 text-xs rounded-md border border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-neutral-100 dark:hover:bg-slate-800"
                      >
                        <Undo2 className="w-3.5 h-3.5" />
                        Desfazer
                      </button>
                      <button
                        type="button"
                        onClick={onRedoMasks}
                        title="Refazer"
                        className="inline-flex items-center gap-1 px-2 py-1.5 text-xs rounded-md border border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-neutral-100 dark:hover:bg-slate-800"
                      >
                        <Redo2 className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteMaskRegion(selectedRegionId)}
                        title="Apagar esta máscara"
                        className="inline-flex items-center gap-1 px-2 py-1.5 text-xs rounded-md border border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-neutral-100 dark:hover:bg-slate-800 text-red-600 dark:text-red-400"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-3 text-xs">
                    <span className="text-neutral-600 dark:text-slate-400 whitespace-nowrap">
                      Tamanho:
                    </span>
                    <input
                      type="range"
                      min={6}
                      max={64}
                      value={brushSize}
                      onChange={(e) => setBrushSize(Number(e.target.value))}
                      className="flex-1 min-w-[120px] accent-blue-600"
                    />
                    <span className="font-mono tabular-nums text-neutral-700 dark:text-slate-300 w-11 text-right">
                      {brushSize} px
                    </span>
                    {wizardActive && !masksFinalized && (
                      <button
                        type="button"
                        onClick={concludeCurrentMaskStage}
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-700 text-white font-semibold whitespace-nowrap"
                      >
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        Concluir esta máscara
                      </button>
                    )}
                  </div>
                </>
              ) : (
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-semibold text-neutral-800 dark:text-slate-200">
                      Arraste cada ponto nomeado sobre o corpo
                    </span>
                    <button
                      type="button"
                      onClick={() => setShowJointLabels(!showJointLabels)}
                      className="px-2.5 py-1 rounded-md border border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900"
                    >
                      {showJointLabels ? 'Ocultar nomes' : 'Mostrar nomes'}
                    </button>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={onUndoJoints}
                      className="inline-flex items-center gap-1 px-2 py-1.5 rounded-md border border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900"
                    >
                      <Undo2 className="w-3.5 h-3.5" />
                      Desfazer
                    </button>
                    <button
                      type="button"
                      onClick={onRedoJoints}
                      className="inline-flex items-center gap-1 px-2 py-1.5 rounded-md border border-neutral-300 dark:border-slate-700 bg-white dark:bg-slate-900"
                    >
                      <Redo2 className="w-3.5 h-3.5" />
                    </button>
                    {wizardActive && !masksFinalized && (
                      <button
                        type="button"
                        onClick={concludeCurrentMaskStage}
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-700 text-white font-semibold whitespace-nowrap"
                      >
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        Concluir esta máscara
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {photoImported && (
            <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-neutral-200 dark:border-slate-800 bg-neutral-50 dark:bg-slate-800/40 px-2.5 py-2 text-[11px]">
              <span className="font-medium text-neutral-600 dark:text-slate-300">Camadas visuais:</span>
              {(
                [
                  ['mostrarContorno', 'Contorno'],
                  ['mostrarSilhueta', 'Silhueta'],
                  ['mostrarEsqueleto', 'Esqueleto'],
                  ['mostrarPontos', 'Pontos'],
                  ['mostrarMusculos', 'Músculos'],
                  ['mostrarFaciaisECabelo', 'Rosto/Cabelo'],
                  ['mostrarMalhaFacial', 'Malha facial'],
                ] as Array<[keyof VisionOverlaySettings, string]>
              ).map(([chave, label]) => (
                <label
                  key={chave}
                  className="inline-flex items-center gap-1 cursor-pointer select-none px-2 py-0.5 rounded border border-neutral-200 dark:border-slate-700 bg-white dark:bg-slate-900"
                >
                  <input
                    type="checkbox"
                    checked={overlayOptions[chave]}
                    onChange={(e) =>
                      onChangeOverlayOptions({ ...overlayOptions, [chave]: e.target.checked })
                    }
                    className="accent-blue-600"
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
          )}

          <StudioCanvas
            photoUrl={photoUrl}
            imageElement={imageElement}
            resultDataUrl={resultDataUrl}
            viewComparison="edicao"
            studioMode={studioMode}
            maskTool={maskTool}
            maskViewMode={maskViewMode}
            brushSize={brushSize}
            selectedRegionId={selectedRegionId}
            masks={masks}
            joints={joints}
            selectedJointId={selectedJointId}
            showJointLabels={showJointLabels}
            visionAnalysis={visionAnalysis}
            overlayOptions={overlayOptions}
            onPaintMask={(rid, x, y, start) =>
              onPaintMask(
                rid,
                x,
                y,
                start,
                maskTool === 'reposicionar' ? 'pincel_criacao' : maskTool,
                brushSize,
              )
            }
            onRepositionMask={onRepositionMask}
            onMoveJoint={onMoveJoint}
            onSelectJoint={setSelectedJointId}
          />

          <p className="text-xs text-neutral-500 dark:text-slate-400 leading-relaxed">
            {studioMode === 'mascara'
              ? `Pinte diretamente sobre a fotografia a região "${selectedMask?.nome_exibicao}". Regiões com cadeado permanecem protegidas.`
              : 'Arraste os pontos anatômicos nomeados (cabeça, ombro, cotovelo, quadril, joelho, tornozelo/pé) diretamente sobre a fotografia.'}
          </p>
        </section>

        {/* DIREITA: SEQUÊNCIA EM ANDAMENTO -> AO FINALIZAR, LIBERA GERAR IMAGEM (OPÇÕES DA IDADE + APLICAR FILTRO) */}
        <aside
          className={`${
            isPortraitLayout ? 'order-3' : 'lg:col-span-3'
          } border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4 space-y-4`}
        >
          {!photoImported ? (
            <div className="space-y-2 text-xs text-neutral-600 dark:text-slate-400">
              <h2 className="text-sm font-semibold text-neutral-900 dark:text-slate-100">
                Sequência de Edição
              </h2>
              <p>
                1. Importe uma fotografia dos arquivos acima.
              </p>
              <p>
                2. Aplique as 5 máscaras na sequência (Corpo inteiro, Articulações, Músculos, Membros e cabeça, Rosto e Cabelo).
              </p>
              <p>
                3. Ao concluir todas as máscaras, aparecerão as opções de idade (1–60) e o botão para aplicar o filtro e gerar a imagem.
              </p>
            </div>
          ) : isDetectingVision ? (
            <div className="space-y-3">
              <h2 className="text-sm font-semibold text-neutral-900 dark:text-slate-100">
                Identificação Automática pela IA Local
              </h2>
              <div className="rounded-lg border border-blue-200 dark:border-blue-900 bg-blue-50/70 dark:bg-blue-950/30 p-3 text-xs text-blue-900 dark:text-blue-200 space-y-1.5">
                <p>
                  Analisando pessoas, corpo inteiro, 19 articulações, 21 regiões musculares externas, rosto e cabelo em 4 camadas via MediaPipe Holistic offline...
                </p>
                <p className="text-[11px] opacity-80">
                  Nenhuma marcação manual é necessária; tudo é entregue pronto para o motor.
                </p>
              </div>
            </div>
          ) : wizardActive && !masksFinalized ? (
            <div className="space-y-4">
              <div className="space-y-1">
                <h2 className="text-sm font-semibold text-neutral-900 dark:text-slate-100">
                  Correção Manual Opcional ({wizardStageIndex + 1}/{ETAPAS_SEQUENCIA_GUIADA.length})
                </h2>
                <p className="text-xs text-neutral-500 dark:text-slate-400">
                  Ajuste manualmente apenas se desejar refinar alguma máscara automática e conclua para gerar.
                </p>
              </div>

              <div className="space-y-2">
                {ETAPAS_SEQUENCIA_GUIADA.map((st, idx) => {
                  const concluida = idx < wizardStageIndex;
                  const atual = idx === wizardStageIndex;
                  return (
                    <div
                      key={st.id}
                      className={`rounded-lg border p-2.5 text-xs ${
                        atual
                          ? 'border-blue-600 bg-blue-50/70 dark:bg-blue-950/30 text-blue-900 dark:text-blue-200'
                          : concluida
                            ? 'border-emerald-300 dark:border-emerald-800 bg-emerald-50/60 dark:bg-emerald-950/20 text-emerald-800 dark:text-emerald-300'
                            : 'border-neutral-200 dark:border-slate-800 text-neutral-500 dark:text-slate-400'
                      }`}
                    >
                      <div className="font-semibold flex items-center justify-between">
                        <span>{st.titulo}</span>
                        {concluida && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />}
                      </div>
                      <p className="text-[11px] mt-0.5 opacity-90">{st.descricao}</p>
                    </div>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={concludeCurrentMaskStage}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white"
              >
                <CheckCircle2 className="w-4 h-4" />
                {getStageNextButtonLabel(currentStage.id)}
              </button>
            </div>
          ) : (
            <>
              <div className="space-y-1 pb-2 border-b border-neutral-100 dark:border-slate-800">
                <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
                  Gerar Imagem
                </h2>
                <p className="text-xs text-emerald-700 dark:text-emerald-400">
                  {activeMaskCount > 0
                    ? `Máscaras automáticas prontas (${activeMaskCount} região(ões) ativa(s)). Escolha a idade e aplique o filtro.`
                    : 'Pronto para processamento: ao gerar, a IA local identifica automaticamente as regiões disponíveis.'}
                </p>
              </div>

              {activeMaskCount === 0 && (
                <p className="text-xs text-amber-700 dark:text-amber-300 bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-900 rounded-lg p-2.5">
                  Caso nenhuma pessoa tenha sido localizada automaticamente, use <strong>Reanalisar automaticamente</strong> ou <strong>Corrigir máscaras manualmente (opcional)</strong>.
                </p>
              )}

              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-neutral-900 dark:text-slate-100">
                    Opções da idade (1 a 60 anos)
                  </h3>
                  <span className="font-mono text-base font-semibold tabular-nums text-blue-600 dark:text-blue-400">
                    {targetAge} {targetAge === 1 ? 'ano' : 'anos'}
                  </span>
                </div>

                <input
                  type="range"
                  min={1}
                  max={60}
                  value={targetAge}
                  onChange={(e) => onChangeTargetAge(Number(e.target.value))}
                  className="w-full accent-blue-600"
                />

                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => onChangeTargetAge(Math.max(1, targetAge - 1))}
                    className="px-3 py-1.5 text-xs font-medium rounded-md border border-neutral-200 dark:border-slate-700"
                  >
                    -1 ano
                  </button>
                  <div className="flex items-center gap-1.5 text-xs">
                    <span className="text-neutral-500 dark:text-slate-400">Ref. opcional:</span>
                    <input
                      type="number"
                      min={1}
                      max={60}
                      value={sourceAge ?? ''}
                      placeholder="—"
                      onChange={(e) => {
                        const v = e.target.value;
                        onChangeSourceAge(v ? Math.max(1, Math.min(60, Number(v))) : null);
                      }}
                      className="w-14 rounded border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-2 py-1 text-xs font-mono tabular-nums"
                    />
                  </div>
                  <button
                    type="button"
                    onClick={() => onChangeTargetAge(Math.min(60, targetAge + 1))}
                    className="px-3 py-1.5 text-xs font-medium rounded-md border border-neutral-200 dark:border-slate-700"
                  >
                    +1 ano
                  </button>
                </div>
              </div>

              <div className="space-y-3 pt-3 border-t border-neutral-100 dark:border-slate-800">
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-neutral-700 dark:text-slate-300">Intensidade do filtro</span>
                    <span className="font-mono tabular-nums">{Math.round(intensidadeGlobal * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={intensidadeGlobal}
                    onChange={(e) => onChangeIntensidadeGlobal(Number(e.target.value))}
                    className="w-full accent-blue-600"
                  />
                </div>

                <div className="space-y-1">
                  <label className="block text-xs text-neutral-700 dark:text-slate-300">
                    Interpolação geométrica
                  </label>
                  <select
                    value={interpolacaoModo}
                    onChange={(e) => onChangeInterpolacaoModo(e.target.value)}
                    className="w-full rounded-lg border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800 px-2.5 py-1.5 text-xs"
                  >
                    <option value="bilinear">Bilinear CPU (OpenCV INTER_LINEAR / fallback)</option>
                    <option value="bicubica">Bicúbica (OpenCV INTER_CUBIC)</option>
                    <option value="spline_scipy">Spline Cúbica (SciPy map_coordinates)</option>
                  </select>
                </div>
              </div>

              <div className="space-y-3 pt-3 border-t border-neutral-100 dark:border-slate-800">
                <button
                  type="button"
                  disabled={isProcessing || !imageElement}
                  onClick={onGenerate}
                  className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 text-sm font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 disabled:opacity-45 text-white"
                >
                  <Play className="w-4 h-4" />
                  {isProcessing ? 'Aplicando filtro na CPU...' : 'Aplicar filtro e Gerar imagem'}
                </button>

                <div className="space-y-1">
                  <div className="w-full h-2 rounded-full bg-neutral-100 dark:bg-slate-800 overflow-hidden">
                    <div
                      className="h-full bg-blue-600 transition-all duration-150"
                      style={{ width: `${progressPct}%` }}
                    />
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-neutral-500 dark:text-slate-400">
                    <span className="truncate">{progressText}</span>
                    <span className="font-mono tabular-nums shrink-0">{progressPct}%</span>
                  </div>
                </div>
              </div>
            </>
          )}

          {statusMessage && (
            <p className="text-xs text-neutral-700 dark:text-slate-300 bg-neutral-100 dark:bg-slate-800 rounded-lg p-2.5">
              {statusMessage}
            </p>
          )}

          {customFunctions.filter((f) => f.ativa && f.area_destino === 'estudio').length > 0 && (
            <div className="pt-3 border-t border-neutral-100 dark:border-slate-800 space-y-1.5">
              <h3 className="text-xs font-semibold text-neutral-800 dark:text-slate-200">
                Funções personalizadas registradas
              </h3>
              {customFunctions
                .filter((f) => f.ativa && f.area_destino === 'estudio')
                .map((fn) => (
                  <div
                    key={fn.slug}
                    className="text-xs p-2 rounded-md border border-neutral-200 dark:border-slate-700 bg-neutral-50 dark:bg-slate-800/60"
                  >
                    <div className="font-medium text-neutral-900 dark:text-slate-100">{fn.nome}</div>
                    <div className="text-[11px] text-neutral-500 dark:text-slate-400">{fn.descricao}</div>
                  </div>
                ))}
            </div>
          )}

          <div className="pt-3 border-t border-neutral-100 dark:border-slate-800 text-[11px] text-neutral-500 dark:text-slate-400 leading-relaxed">
            Processamento local por CPU: altera proporções geométricas (largura, altura, escala e
            deslocamento) dentro das máscaras pintadas. Não gera características biológicas
            inexistentes na fotografia.
          </div>
        </aside>
      </div>

      {/* PARTE DE BAIXO DA HOME: IMAGEM PRONTA APÓS APLICAR O FILTRO */}
      <section
        ref={bottomResultRef}
        className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
              Resultado Final na Home
            </h2>
            <p className="text-xs text-neutral-500 dark:text-slate-400">
              {resultDataUrl
                ? `Imagem editada localmente na CPU com o perfil de ${targetAge} ${targetAge === 1 ? 'ano' : 'anos'}.`
                : 'A imagem final já editada aparecerá aqui embaixo após concluir as 5 máscaras, escolher a idade e clicar em Aplicar filtro e Gerar imagem.'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={!resultDataUrl}
              onClick={onSaveFinalImage}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 disabled:opacity-40 text-white"
            >
              <Download className="w-4 h-4" />
              Salvar Imagem Final
            </button>
            <button
              type="button"
              disabled={!canSaveHistory}
              onClick={onSaveToHistory}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-lg border border-neutral-300 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800 disabled:opacity-40"
            >
              <HistoryIcon className="w-4 h-4" />
              Salvar configuração no histórico
            </button>
          </div>
        </div>

        {resultDataUrl ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 items-start">
            <div className="space-y-1.5">
              <span className="text-xs font-medium text-neutral-600 dark:text-slate-400">
                Fotografia original
              </span>
              <div className="rounded-lg border border-neutral-200 dark:border-slate-800 overflow-hidden bg-neutral-900 max-h-[540px] flex items-center justify-center">
                {photoUrl && (
                  <img
                    src={photoUrl}
                    alt="Fotografia original"
                    referrerPolicy="no-referrer"
                    className="max-h-[540px] w-auto object-contain"
                  />
                )}
              </div>
            </div>

            <div className="space-y-1.5">
              <span className="text-xs font-medium text-blue-600 dark:text-blue-400">
                Imagem pronta (Filtro aplicado — {targetAge} {targetAge === 1 ? 'ano' : 'anos'})
              </span>
              <div className="rounded-lg border border-blue-200 dark:border-blue-900 overflow-hidden bg-neutral-900 max-h-[540px] flex items-center justify-center">
                <img
                  src={resultDataUrl}
                  alt="Imagem final editada"
                  referrerPolicy="no-referrer"
                  className="max-h-[540px] w-auto object-contain"
                />
              </div>
            </div>
          </div>
        ) : (
          <div className="rounded-lg border border-dashed border-neutral-200 dark:border-slate-800 p-8 text-center text-xs text-neutral-500 dark:text-slate-400">
            Importe uma fotografia acima, use a detecção local MediaPipe ou conclua cada uma das 5 máscaras na sequência (Corpo inteiro, Articulações, Músculos, Membros e cabeça, Rosto e Cabelo), selecione a idade e clique em &ldquo;Aplicar filtro e Gerar imagem&rdquo; para ver o resultado aqui embaixo.
          </div>
        )}
      </section>
      {isBodyEditorOpen && imageElement && photoUrl && bodySelection && (
        <BodyMaskEditor
          imageElement={imageElement}
          photoUrl={photoUrl}
          photoHash={photoHash || bodySelection.hash_foto || 'foto_atual'}
          initialSelection={bodySelection}
          isReanalyzing={isDetectingBodySelection}
          onReanalyzeAuto={onReanalyzeBodySelection}
          onSaveAndClose={onSaveBodySelectionManual}
          onCancel={onCloseBodyEditor}
        />
      )}
    </div>
  );
};
