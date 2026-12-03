// ==============================================================================
// Nome do arquivo: BodyMaskEditor.tsx
// Caminho: /src/components/BodyMaskEditor.tsx
// Finalidade: Editor interativo guiado em 3 etapas (Contorno poligonal ilimitado,
//             Articulações e Partes do corpo) para seleção corporal offline,
//             com lupa 3x ao arrastar pontos, pinça/zoom/arraste por toque,
//             pincel corretivo "É corpo"/"É fundo" via GrabCut regional,
//             suavização de borda (0..12 px) e validação em tempo real.
// ==============================================================================

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Brush,
  CheckCircle2,
  Eye,
  EyeOff,
  Maximize2,
  MousePointer2,
  Plus,
  Redo2,
  RefreshCw,
  Trash2,
  Undo2,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import {
  derivarOssosAtivos,
  validarPoligonoNavegador,
} from '../engine/browserBodySelection';
import type {
  BodyBoneSegment,
  BodyPartSummary,
  BodySelectionJoint,
  BodySelectionPartStroke,
  BodySelectionResult,
} from '../types/studio';

interface BodyMaskEditorProps {
  imageElement: HTMLImageElement;
  photoUrl: string;
  photoHash: string;
  initialSelection: BodySelectionResult;
  isReanalyzing?: boolean;
  onReanalyzeAuto: () => Promise<BodySelectionResult | null>;
  onSaveAndClose: (finalSelection: BodySelectionResult) => Promise<void>;
  onCancel: () => void;
}

type EditorStep = 1 | 2 | 3;
type Step1Tool = 'pontos' | 'pincel_corpo' | 'pincel_fundo';

interface EditorSnapshot {
  polygon: number[][];
  polygonClosed: boolean;
  joints: BodySelectionJoint[];
  partStrokes: BodySelectionPartStroke[];
  featherPx: number;
}

const PARTES_CORES: Record<string, string> = {
  cabeca: '#ef4444',
  cabelo: '#a855f7',
  pescoco: '#eab308',
  tronco: '#22c55e',
  braco_esquerdo: '#14b8a6',
  braco_direito: '#06b6d4',
  antebraco_esquerdo: '#6366f1',
  antebraco_direito: '#8b5cf6',
  mao_esquerda: '#ec4899',
  mao_direita: '#f43f5e',
  coxa_esquerda: '#10b981',
  coxa_direita: '#0d9488',
  perna_esquerda: '#2563eb',
  perna_direita: '#4f46e5',
  pe_esquerdo: '#c026d3',
  pe_direito: '#db2777',
};

const PARTES_DISPONIVEIS: Array<{ id: string; nome: string }> = [
  { id: 'cabeca', nome: 'Cabeça' },
  { id: 'pescoco', nome: 'Pescoço' },
  { id: 'tronco', nome: 'Tronco' },
  { id: 'braco_esquerdo', nome: 'Braço esquerdo' },
  { id: 'braco_direito', nome: 'Braço direito' },
  { id: 'antebraco_esquerdo', nome: 'Antebraço esquerdo' },
  { id: 'antebraco_direito', nome: 'Antebraço direito' },
  { id: 'mao_esquerda', nome: 'Mão esquerda' },
  { id: 'mao_direita', nome: 'Mão direita' },
  { id: 'coxa_esquerda', nome: 'Coxa esquerda' },
  { id: 'coxa_direita', nome: 'Coxa direita' },
  { id: 'perna_esquerda', nome: 'Perna esquerda' },
  { id: 'perna_direita', nome: 'Perna direita' },
  { id: 'pe_esquerdo', nome: 'Pé esquerdo' },
  { id: 'pe_direito', nome: 'Pé direito' },
  { id: 'cabelo', nome: 'Cabelo' },
];

const GUIDED_JOINT_ORDER: string[] = [
  'centro_cabeca',
  'pescoco',
  'ombro_esquerdo',
  'ombro_direito',
  'cotovelo_esquerdo',
  'cotovelo_direito',
  'punho_esquerdo',
  'punho_direito',
  'quadril_esquerdo',
  'quadril_direito',
  'joelho_esquerdo',
  'joelho_direito',
  'tornozelo_esquerdo',
  'tornozelo_direito',
];

function extractDataUrlFromImg(img: HTMLImageElement): string {
  const c = document.createElement('canvas');
  c.width = img.naturalWidth || img.width || 480;
  c.height = img.naturalHeight || img.height || 640;
  const ctx = c.getContext('2d');
  if (ctx) ctx.drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL('image/png');
}

function distanciaPontoSegmento(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  const abx = bx - ax;
  const aby = by - ay;
  const ab2 = abx * abx + aby * aby;
  if (ab2 < 1e-9) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * abx + (py - ay) * aby) / ab2));
  return Math.hypot(px - (ax + t * abx), py - (ay + t * aby));
}

export const BodyMaskEditor: React.FC<BodyMaskEditorProps> = ({
  imageElement,
  photoUrl,
  photoHash,
  initialSelection,
  isReanalyzing = false,
  onReanalyzeAuto,
  onSaveAndClose,
  onCancel,
}) => {
  const [step, setStep] = useState<EditorStep>(1);
  const [tool, setTool] = useState<Step1Tool>('pontos');
  const [brushRadiusNorm, setBrushRadiusNorm] = useState<number>(0.035);
  const [featherPx, setFeatherPx] = useState<number>(initialSelection.suavizacao_borda_px ?? 3);

  const [polygon, setPolygon] = useState<number[][]>(
    () => (initialSelection.contorno_poligono || []).map((p) => [p[0], p[1]]),
  );
  const [polygonClosed, setPolygonClosed] = useState<boolean>(
    (initialSelection.contorno_poligono || []).length >= 3,
  );
  const [selectedVertexIdx, setSelectedVertexIdx] = useState<number | null>(null);

  const [joints, setJoints] = useState<BodySelectionJoint[]>(
    () => (initialSelection.articulacoes || []).map((j) => ({ ...j })),
  );
  const [guidedJointIdx, setGuidedJointIdx] = useState<number>(0);

  const [partStrokes, setPartStrokes] = useState<BodySelectionPartStroke[]>(
    () => [...(initialSelection.partes_tracos || [])],
  );
  const [activePartId, setActivePartId] = useState<string>('tronco');
  const [partesResumo, setPartesResumo] = useState<Record<string, BodyPartSummary>>(
    () => initialSelection.partes_resumo || {},
  );

  // Toggles visuais e opacidade
  const [showContour, setShowContour] = useState<boolean>(true);
  const [showJoints, setShowJoints] = useState<boolean>(true);
  const [showBones, setShowBones] = useState<boolean>(true);
  const [showParts, setShowParts] = useState<boolean>(false);
  const [maskOpacity, setMaskOpacity] = useState<number>(0.42);

  // Zoom e Pan (suporta pinça 2 dedos + arraste 2 dedos + botões)
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });

  // Estado interativo de arraste + lupa 3x
  const [draggingVertexIdx, setDraggingVertexIdx] = useState<number | null>(null);
  const [draggingJointId, setDraggingJointId] = useState<string | null>(null);
  const [loupePos, setLoupePos] = useState<{ xNorm: number; yNorm: number; label: string } | null>(null);
  const [isRefining, setIsRefining] = useState<boolean>(false);
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [editorMessage, setEditorMessage] = useState<string | null>(null);

  const undoStackRef = useRef<EditorSnapshot[]>([]);
  const redoStackRef = useRef<EditorSnapshot[]>([]);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const brushPendingRef = useRef<Array<{ x: number; y: number; r: number; tipo: 'adicionar' | 'remover' }>>([]);
  const isPaintingBrushRef = useRef<boolean>(false);
  const pinchStateRef = useRef<{
    active: boolean;
    startDist: number;
    startZoom: number;
    startMidX: number;
    startMidY: number;
    startPanX: number;
    startPanY: number;
  } | null>(null);

  const pushSnapshot = useCallback(
    (override?: Partial<EditorSnapshot>) => {
      undoStackRef.current.push({
        polygon: polygon.map((p) => [...p]),
        polygonClosed,
        joints: joints.map((j) => ({ ...j })),
        partStrokes: partStrokes.map((s) => ({ ...s })),
        featherPx,
        ...override,
      });
      redoStackRef.current = [];
    },
    [featherPx, joints, partStrokes, polygon, polygonClosed],
  );

  const handleUndo = () => {
    const snap = undoStackRef.current.pop();
    if (!snap) return;
    redoStackRef.current.push({
      polygon: polygon.map((p) => [...p]),
      polygonClosed,
      joints: joints.map((j) => ({ ...j })),
      partStrokes: partStrokes.map((s) => ({ ...s })),
      featherPx,
    });
    setPolygon(snap.polygon);
    setPolygonClosed(snap.polygonClosed);
    setJoints(snap.joints);
    setPartStrokes(snap.partStrokes);
    setFeatherPx(snap.featherPx);
    setSelectedVertexIdx(null);
  };

  const handleRedo = () => {
    const snap = redoStackRef.current.pop();
    if (!snap) return;
    undoStackRef.current.push({
      polygon: polygon.map((p) => [...p]),
      polygonClosed,
      joints: joints.map((j) => ({ ...j })),
      partStrokes: partStrokes.map((s) => ({ ...s })),
      featherPx,
    });
    setPolygon(snap.polygon);
    setPolygonClosed(snap.polygonClosed);
    setJoints(snap.joints);
    setPartStrokes(snap.partStrokes);
    setFeatherPx(snap.featherPx);
    setSelectedVertexIdx(null);
  };

  const validation = useMemo(() => validarPoligonoNavegador(polygon), [polygon]);
  const ossosAtivos: BodyBoneSegment[] = useMemo(() => derivarOssosAtivos(joints), [joints]);

  const guidedJointList = useMemo(() => {
    const byId = new Map(joints.map((j) => [j.id_ponto, j]));
    const ordered: BodySelectionJoint[] = [];
    for (const id of GUIDED_JOINT_ORDER) {
      const found = byId.get(id);
      if (found) ordered.push(found);
    }
    for (const j of joints) {
      if (!GUIDED_JOINT_ORDER.includes(j.id_ponto)) ordered.push(j);
    }
    return ordered;
  }, [joints]);

  const currentGuidedJoint = guidedJointList[guidedJointIdx] || guidedJointList[0] || null;

  // Coordenadas normalizadas levando em conta zoom e pan
  const clientToNorm = useCallback(
    (clientX: number, clientY: number): { x: number; y: number } => {
      const canvas = canvasRef.current;
      if (!canvas) return { x: 0.5, y: 0.5 };
      const rect = canvas.getBoundingClientRect();
      const nxView = (clientX - rect.left) / Math.max(1, rect.width);
      const nyView = (clientY - rect.top) / Math.max(1, rect.height);
      const xImg = (nxView - 0.5 - pan.x) / zoom + 0.5;
      const yImg = (nyView - 0.5 - pan.y) / zoom + 0.5;
      return {
        x: Math.max(0, Math.min(1, Number(xImg.toFixed(5)))),
        y: Math.max(0, Math.min(1, Number(yImg.toFixed(5)))),
      };
    },
    [pan.x, pan.y, zoom],
  );

  // Desenho principal no Canvas + lupa 3x
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const wOrig = imageElement.naturalWidth || imageElement.width || 640;
    const hOrig = imageElement.naturalHeight || imageElement.height || 800;
    const maxW = 720;
    const scale = Math.min(1, maxW / Math.max(wOrig, hOrig));
    const cw = Math.max(320, Math.round(wOrig * scale));
    const ch = Math.max(320, Math.round(hOrig * scale));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, cw, ch);

    ctx.save();
    ctx.translate(cw * (0.5 + pan.x), ch * (0.5 + pan.y));
    ctx.scale(zoom, zoom);
    ctx.translate(-cw * 0.5, -ch * 0.5);

    // 1. Fotografia original intacta
    ctx.drawImage(imageElement, 0, 0, cw, ch);

    // 2. Máscara preenchida (fora escuro ou interior destacado)
    if (polygon.length >= 3 && polygonClosed) {
      ctx.save();
      ctx.beginPath();
      polygon.forEach((pt, idx) => {
        const px = pt[0] * cw;
        const py = pt[1] * ch;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = `rgba(16, 185, 129, ${Math.max(0.08, Math.min(0.85, maskOpacity))})`;
      ctx.fill();
      ctx.restore();
    }

    // 3. Partes coloridas (Camada G + pincel manual da etapa 3)
    if (showParts || step === 3) {
      ctx.save();
      for (const [rid, resumo] of Object.entries(partesResumo)) {
        const cor = PARTES_CORES[rid] || '#38bdf8';
        const bx = resumo.caixa_norm;
        if (!bx) continue;
        ctx.fillStyle = cor;
        ctx.globalAlpha = Math.max(0.15, maskOpacity * 0.7);
        ctx.fillRect(
          bx.x_min * cw,
          bx.y_min * ch,
          Math.max(4, (bx.x_max - bx.x_min) * cw),
          Math.max(4, (bx.y_max - bx.y_min) * ch),
        );
      }
      for (const st of partStrokes) {
        ctx.fillStyle = PARTES_CORES[st.id_regiao] || '#38bdf8';
        ctx.globalAlpha = Math.max(0.25, maskOpacity * 0.9);
        ctx.beginPath();
        ctx.arc(st.x * cw, st.y * ch, Math.max(4, st.r * Math.max(cw, ch)), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 4. Contorno poligonal e vértices
    if (showContour && polygon.length > 0) {
      ctx.save();
      ctx.beginPath();
      polygon.forEach((pt, idx) => {
        const px = pt[0] * cw;
        const py = pt[1] * ch;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      if (polygonClosed && polygon.length >= 3) ctx.closePath();
      ctx.lineWidth = Math.max(1.5, 2.2 / zoom);
      ctx.strokeStyle = validation.autoIntersectante ? '#ef4444' : '#34d399';
      ctx.stroke();

      if (step === 1) {
        polygon.forEach((pt, idx) => {
          const px = pt[0] * cw;
          const py = pt[1] * ch;
          const isFirst = idx === 0 && !polygonClosed && polygon.length >= 3;
          const isSelected = idx === selectedVertexIdx || idx === draggingVertexIdx;
          ctx.beginPath();
          ctx.arc(
            px,
            py,
            (isSelected ? 7 : isFirst ? 6.5 : 4.5) / Math.sqrt(zoom),
            0,
            Math.PI * 2,
          );
          ctx.fillStyle = isSelected ? '#f59e0b' : isFirst ? '#38bdf8' : '#ffffff';
          ctx.fill();
          ctx.lineWidth = 1.6 / Math.sqrt(zoom);
          ctx.strokeStyle = '#0f172a';
          ctx.stroke();
        });
      }
      ctx.restore();
    }

    // 5. Ossos do esqueleto
    if (showBones && ossosAtivos.length > 0) {
      ctx.save();
      ctx.lineWidth = Math.max(1.8, 2.5 / zoom);
      ctx.strokeStyle = '#fbbf24';
      for (const bone of ossosAtivos) {
        ctx.beginPath();
        ctx.moveTo(bone.ax * cw, bone.ay * ch);
        ctx.lineTo(bone.bx * cw, bone.by * ch);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 6. Juntas corporais
    if (showJoints || step === 2) {
      ctx.save();
      for (const j of joints) {
        if (!j.visivel || j.excluido) continue;
        const jx = j.x * cw;
        const jy = j.y * ch;
        const isCurrent = step === 2 && currentGuidedJoint?.id_ponto === j.id_ponto;
        ctx.beginPath();
        ctx.arc(jx, jy, (isCurrent ? 8 : 5.5) / Math.sqrt(zoom), 0, Math.PI * 2);
        ctx.fillStyle = isCurrent
          ? '#38bdf8'
          : j.baixa_confianca
            ? '#f59e0b'
            : '#22c55e';
        ctx.fill();
        ctx.lineWidth = 1.8 / Math.sqrt(zoom);
        ctx.strokeStyle = '#0f172a';
        ctx.stroke();

        if (isCurrent) {
          ctx.font = `600 ${Math.max(10, Math.round(12 / Math.sqrt(zoom)))}px sans-serif`;
          ctx.fillStyle = '#ffffff';
          ctx.strokeStyle = '#0f172a';
          ctx.lineWidth = 3 / Math.sqrt(zoom);
          ctx.strokeText(j.nome_exibicao, jx + 10 / zoom, jy - 8 / zoom);
          ctx.fillText(j.nome_exibicao, jx + 10 / zoom, jy - 8 / zoom);
        }
      }
      ctx.restore();
    }

    ctx.restore();
  }, [
    currentGuidedJoint,
    draggingVertexIdx,
    imageElement,
    joints,
    maskOpacity,
    ossosAtivos,
    pan.x,
    pan.y,
    partStrokes,
    partesResumo,
    polygon,
    polygonClosed,
    selectedVertexIdx,
    showBones,
    showContour,
    showJoints,
    showParts,
    step,
    validation.autoIntersectante,
    zoom,
  ]);

  // Lupa 3x durante arraste de vértice ou junta
  useEffect(() => {
    const lc = loupeCanvasRef.current;
    if (!lc || !loupePos) return;
    const ctx = lc.getContext('2d');
    if (!ctx) return;
    const wImg = imageElement.naturalWidth || imageElement.width || 640;
    const hImg = imageElement.naturalHeight || imageElement.height || 800;
    const sx = loupePos.xNorm * wImg;
    const sy = loupePos.yNorm * hImg;
    const patchSize = Math.max(40, Math.min(wImg, hImg) * 0.12);

    ctx.clearRect(0, 0, lc.width, lc.height);
    ctx.drawImage(
      imageElement,
      sx - patchSize * 0.5,
      sy - patchSize * 0.5,
      patchSize,
      patchSize,
      0,
      0,
      lc.width,
      lc.height,
    );
    // Mira central
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(lc.width * 0.5, 0);
    ctx.lineTo(lc.width * 0.5, lc.height);
    ctx.moveTo(0, lc.height * 0.5);
    ctx.lineTo(lc.width, lc.height * 0.5);
    ctx.stroke();
  }, [imageElement, loupePos]);

  const flushRefineBrush = useCallback(async () => {
    const strokes = brushPendingRef.current;
    brushPendingRef.current = [];
    if (strokes.length === 0) return;

    setIsRefining(true);
    try {
      const dataUrl = extractDataUrlFromImg(imageElement);
      const res = await fetch('/api/body-selection/refine', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imagem_base64: dataUrl,
          contorno_poligono: polygon,
          tracos: strokes,
        }),
      });
      const json = await res.json();
      if (res.ok && Array.isArray(json.contorno_poligono) && json.contorno_poligono.length >= 3) {
        pushSnapshot();
        setPolygon(json.contorno_poligono);
        setPolygonClosed(true);
        setEditorMessage(`Borda refinada (${json.metodo || 'GrabCut regional'}).`);
        return;
      }
      throw new Error(json.error || 'Fallback navegador');
    } catch {
      // Fallback geométrico instantâneo no navegador: ajusta vértices próximos ao pincel
      pushSnapshot();
      const cx = polygon.length > 0 ? polygon.reduce((s, p) => s + p[0], 0) / polygon.length : 0.5;
      const cy = polygon.length > 0 ? polygon.reduce((s, p) => s + p[1], 0) / polygon.length : 0.5;
      setPolygon((prev) =>
        prev.map((pt) => {
          let nx = pt[0];
          let ny = pt[1];
          for (const st of strokes) {
            const dist = Math.hypot(nx - st.x, ny - st.y);
            if (dist <= st.r * 1.8) {
              const fator = 0.45 * (1 - dist / Math.max(0.01, st.r * 2.0));
              if (st.tipo === 'adicionar') {
                nx = nx + (st.x - nx) * fator;
                ny = ny + (st.y - ny) * fator;
              } else {
                nx = nx + (cx - nx) * fator;
                ny = ny + (cy - ny) * fator;
              }
            }
          }
          return [
            Number(Math.max(0.01, Math.min(0.99, nx)).toFixed(5)),
            Number(Math.max(0.01, Math.min(0.99, ny)).toFixed(5)),
          ];
        }),
      );
      setEditorMessage('Ajuste regional aplicado localmente ao contorno.');
    } finally {
      setIsRefining(false);
    }
  }, [imageElement, polygon, pushSnapshot]);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (pinchStateRef.current?.active) return;
    const { x, y } = clientToNorm(e.clientX, e.clientY);
    const tol = 0.032 / zoom;

    if (step === 1) {
      if (tool === 'pincel_corpo' || tool === 'pincel_fundo') {
        isPaintingBrushRef.current = true;
        brushPendingRef.current.push({
          x,
          y,
          r: brushRadiusNorm,
          tipo: tool === 'pincel_corpo' ? 'adicionar' : 'remover',
        });
        return;
      }

      // 1. Checa clique em vértice existente
      let hitIdx = -1;
      let bestDist = tol;
      polygon.forEach((pt, idx) => {
        const d = Math.hypot(pt[0] - x, pt[1] - y);
        if (d < bestDist) {
          bestDist = d;
          hitIdx = idx;
        }
      });

      if (hitIdx >= 0) {
        if (hitIdx === 0 && !polygonClosed && polygon.length >= 3) {
          pushSnapshot();
          setPolygonClosed(true);
          setSelectedVertexIdx(0);
          return;
        }
        pushSnapshot();
        setSelectedVertexIdx(hitIdx);
        setDraggingVertexIdx(hitIdx);
        setLoupePos({ xNorm: x, yNorm: y, label: `Ponto ${hitIdx + 1}` });
        return;
      }

      // 2. Se polígono já fechado, checa clique sobre aresta para inserir ponto intermediário
      if (polygonClosed && polygon.length >= 3) {
        let edgeIdx = -1;
        let edgeBest = 0.022 / zoom;
        for (let i = 0; i < polygon.length; i += 1) {
          const a = polygon[i];
          const b = polygon[(i + 1) % polygon.length];
          const d = distanciaPontoSegmento(x, y, a[0], a[1], b[0], b[1]);
          if (d < edgeBest) {
            edgeBest = d;
            edgeIdx = i;
          }
        }
        if (edgeIdx >= 0) {
          pushSnapshot();
          const next = [...polygon];
          next.splice(edgeIdx + 1, 0, [x, y]);
          setPolygon(next);
          setSelectedVertexIdx(edgeIdx + 1);
          setDraggingVertexIdx(edgeIdx + 1);
          setLoupePos({ xNorm: x, yNorm: y, label: `Novo ponto` });
          return;
        }
      }

      // 3. Caso contrário adiciona ponto ilimitado ao contorno aberto (ou no ponto mais próximo se fechado)
      pushSnapshot();
      const next = [...polygon, [x, y]];
      setPolygon(next);
      setSelectedVertexIdx(next.length - 1);
    } else if (step === 2) {
      let hitJoint: BodySelectionJoint | null = null;
      let bestD = tol * 1.4;
      for (const j of joints) {
        if (!j.visivel || j.excluido) continue;
        const d = Math.hypot(j.x - x, j.y - y);
        if (d < bestD) {
          bestD = d;
          hitJoint = j;
        }
      }
      if (hitJoint) {
        pushSnapshot();
        setDraggingJointId(hitJoint.id_ponto);
        const gIdx = guidedJointList.findIndex((g) => g.id_ponto === hitJoint?.id_ponto);
        if (gIdx >= 0) setGuidedJointIdx(gIdx);
        setLoupePos({ xNorm: hitJoint.x, yNorm: hitJoint.y, label: hitJoint.nome_exibicao });
      } else if (currentGuidedJoint) {
        // Permite tocar para posicionar diretamente a articulação guiada atual
        pushSnapshot();
        setJoints((prev) =>
          prev.map((j) =>
            j.id_ponto === currentGuidedJoint.id_ponto
              ? { ...j, x, y, visivel: true, excluido: false, origem: 'manual' }
              : j,
          ),
        );
      }
    } else if (step === 3) {
      isPaintingBrushRef.current = true;
      pushSnapshot();
      setPartStrokes((prev) => [...prev, { id_regiao: activePartId, x, y, r: brushRadiusNorm }]);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (pinchStateRef.current?.active) return;
    const { x, y } = clientToNorm(e.clientX, e.clientY);

    if (step === 1 && draggingVertexIdx !== null) {
      setPolygon((prev) => prev.map((pt, idx) => (idx === draggingVertexIdx ? [x, y] : pt)));
      setLoupePos({ xNorm: x, yNorm: y, label: `Ponto ${draggingVertexIdx + 1}` });
      return;
    }

    if (step === 1 && isPaintingBrushRef.current && (tool === 'pincel_corpo' || tool === 'pincel_fundo')) {
      brushPendingRef.current.push({
        x,
        y,
        r: brushRadiusNorm,
        tipo: tool === 'pincel_corpo' ? 'adicionar' : 'remover',
      });
      return;
    }

    if (step === 2 && draggingJointId) {
      setJoints((prev) =>
        prev.map((j) =>
          j.id_ponto === draggingJointId
            ? { ...j, x, y, visivel: true, excluido: false, origem: 'manual' }
            : j,
        ),
      );
      setLoupePos((prev) => (prev ? { ...prev, xNorm: x, yNorm: y } : null));
      return;
    }

    if (step === 3 && isPaintingBrushRef.current) {
      setPartStrokes((prev) => [...prev, { id_regiao: activePartId, x, y, r: brushRadiusNorm }]);
    }
  };

  const handlePointerUp = () => {
    setDraggingVertexIdx(null);
    setDraggingJointId(null);
    setLoupePos(null);
    if (isPaintingBrushRef.current) {
      isPaintingBrushRef.current = false;
      if (step === 1 && (tool === 'pincel_corpo' || tool === 'pincel_fundo')) {
        void flushRefineBrush();
      }
    }
  };

  // Suporte a pinça-zoom e arraste com 2 dedos em touchscreens Android
  const handleTouchStart = (e: React.TouchEvent<HTMLCanvasElement>) => {
    if (e.touches.length === 2) {
      const t0 = e.touches[0];
      const t1 = e.touches[1];
      const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
      const midX = (t0.clientX + t1.clientX) * 0.5;
      const midY = (t0.clientY + t1.clientY) * 0.5;
      pinchStateRef.current = {
        active: true,
        startDist: Math.max(10, dist),
        startZoom: zoom,
        startMidX: midX,
        startMidY: midY,
        startPanX: pan.x,
        startPanY: pan.y,
      };
    }
  };

  const handleTouchMove = (e: React.TouchEvent<HTMLCanvasElement>) => {
    const st = pinchStateRef.current;
    if (st?.active && e.touches.length === 2) {
      e.preventDefault();
      const t0 = e.touches[0];
      const t1 = e.touches[1];
      const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
      const midX = (t0.clientX + t1.clientX) * 0.5;
      const midY = (t0.clientY + t1.clientY) * 0.5;
      const nextZoom = Math.max(1, Math.min(5, st.startZoom * (dist / st.startDist)));
      const rect = canvasRef.current?.getBoundingClientRect();
      const dxNorm = rect ? (midX - st.startMidX) / Math.max(1, rect.width) : 0;
      const dyNorm = rect ? (midY - st.startMidY) / Math.max(1, rect.height) : 0;
      setZoom(Number(nextZoom.toFixed(2)));
      setPan({
        x: Math.max(-0.6, Math.min(0.6, st.startPanX + dxNorm)),
        y: Math.max(-0.6, Math.min(0.6, st.startPanY + dyNorm)),
      });
    }
  };

  const handleTouchEnd = (e: React.TouchEvent<HTMLCanvasElement>) => {
    if (e.touches.length < 2) {
      pinchStateRef.current = null;
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.2 : -0.2;
    setZoom((z) => Number(Math.max(1, Math.min(5, z + delta)).toFixed(2)));
  };

  const handleReanalyze = async () => {
    const nova = await onReanalyzeAuto();
    if (!nova) return;
    pushSnapshot();
    setPolygon((nova.contorno_poligono || []).map((p) => [p[0], p[1]]));
    setPolygonClosed((nova.contorno_poligono || []).length >= 3);
    setJoints((nova.articulacoes || []).map((j) => ({ ...j })));
    setPartesResumo(nova.partes_resumo || {});
    setPartStrokes([]);
    setEditorMessage('Seleção automática recalculada para esta foto.');
  };

  const handleFinish = async () => {
    if (!validation.valido) {
      setEditorMessage(validation.motivos.join(' '));
      setStep(1);
      return;
    }
    setIsSaving(true);
    try {
      const finalSel: BodySelectionResult = {
        ...initialSelection,
        sucesso: true,
        recusada: false,
        motivo_recusa: '',
        contorno_poligono: polygon,
        suavizacao_borda_px: featherPx,
        articulacoes: joints,
        ossos_ativos: ossosAtivos,
        partes_resumo: partesResumo,
        partes_tracos: partStrokes,
        hash_foto: photoHash,
        origem: 'manual',
      };
      await onSaveAndClose(finalSel);
    } finally {
      setIsSaving(false);
    }
  };

  const confPct = Math.round((initialSelection.confianca_selecao ?? 0.7) * 100);
  const confColor =
    initialSelection.recusada || initialSelection.confianca_selecao < 0.3
      ? 'bg-red-100 dark:bg-red-950/60 text-red-800 dark:text-red-300 border-red-300 dark:border-red-800'
      : initialSelection.alerta_revisao_manual || initialSelection.confianca_selecao < 0.6
        ? 'bg-amber-100 dark:bg-amber-950/60 text-amber-800 dark:text-amber-300 border-amber-300 dark:border-amber-800'
        : 'bg-emerald-100 dark:bg-emerald-950/60 text-emerald-800 dark:text-emerald-300 border-emerald-300 dark:border-emerald-800';

  return (
    <div className="fixed inset-0 z-50 bg-neutral-950/80 backdrop-blur-sm flex items-center justify-center p-2 sm:p-4 overflow-y-auto">
      <div className="w-full max-w-[1280px] bg-white dark:bg-slate-900 rounded-2xl border border-neutral-200 dark:border-slate-800 shadow-2xl overflow-hidden flex flex-col max-h-[95vh]">
        {/* CABEÇALHO DO EDITOR */}
        <div className="px-4 py-3 border-b border-neutral-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={onCancel}
              className="min-h-[40px] inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-neutral-300 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
            >
              <ArrowLeft className="w-4 h-4" />
              Voltar
            </button>
            <div>
              <h2 className="text-sm sm:text-base font-bold text-neutral-900 dark:text-slate-100">
                Editor Guiado de Seleção Corporal
              </h2>
              <p className="text-[11px] text-neutral-500 dark:text-slate-400">
                Etapa {step}/3 · {step === 1 ? 'Contorno do corpo' : step === 2 ? 'Articulações' : 'Partes do corpo (opcional)'}
              </p>
            </div>
            <div className={`px-2.5 py-1 rounded-lg border text-xs font-semibold ${confColor}`}>
              Confiança automática: {confPct}%
              {initialSelection.recusada
                ? ' · Recusada (use contorno manual)'
                : initialSelection.alerta_revisao_manual
                  ? ' · Revisão manual recomendada'
                  : ' · Pronta'}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={isReanalyzing}
              onClick={handleReanalyze}
              className="min-h-[40px] inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold rounded-lg border border-blue-300 dark:border-blue-800 text-blue-700 dark:text-blue-300 hover:bg-blue-50 dark:hover:bg-blue-950/40 disabled:opacity-50"
            >
              <RefreshCw className={`w-4 h-4 ${isReanalyzing ? 'animate-spin' : ''}`} />
              Refazer automático
            </button>
            <button
              type="button"
              disabled={isSaving || !validation.valido}
              onClick={handleFinish}
              className="min-h-[40px] inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-700 disabled:opacity-50 text-white"
            >
              <CheckCircle2 className="w-4 h-4" />
              {isSaving ? 'Salvando...' : 'Concluir seleção'}
            </button>
          </div>
        </div>

        {/* PASSOS GUIADOS 1 -> 2 -> 3 */}
        <div className="px-4 py-2 bg-neutral-50 dark:bg-slate-950/60 border-b border-neutral-200 dark:border-slate-800 grid grid-cols-3 gap-2">
          {(
            [
              [1, '1. Contorno do corpo'],
              [2, '2. Articulações'],
              [3, '3. Partes (opcional)'],
            ] as Array<[EditorStep, string]>
          ).map(([sNum, label]) => (
            <button
              key={sNum}
              type="button"
              onClick={() => setStep(sNum)}
              className={`min-h-[40px] px-3 py-2 rounded-lg text-xs font-semibold border text-center transition-colors ${
                step === sNum
                  ? 'border-blue-600 bg-blue-600 text-white'
                  : 'border-neutral-200 dark:border-slate-800 bg-white dark:bg-slate-900 text-neutral-700 dark:text-slate-300'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {/* CORPO PRINCIPAL: CONTROLES ESQUERDA + CANVAS DIREITA */}
        <div className="flex-1 overflow-y-auto grid grid-cols-1 lg:grid-cols-12 gap-4 p-4">
          <aside className="lg:col-span-4 space-y-4">
            {/* ALERTAS E VALIDAÇÃO EM TEMPO REAL */}
            {!validation.valido && (
              <div className="p-3 rounded-lg bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-800 text-xs text-red-800 dark:text-red-300 flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                <div>
                  <div className="font-semibold">Contorno inválido:</div>
                  <div>{validation.motivos.join(' ')}</div>
                </div>
              </div>
            )}

            {editorMessage && (
              <div className="p-2.5 rounded-lg bg-blue-50 dark:bg-blue-950/40 border border-blue-200 dark:border-blue-800 text-xs text-blue-800 dark:text-blue-200">
                {editorMessage}
              </div>
            )}

            {/* ETAPA 1: CONTORNO */}
            {step === 1 && (
              <div className="space-y-3 p-3.5 rounded-xl border border-neutral-200 dark:border-slate-800">
                <h3 className="text-xs font-bold uppercase tracking-wide text-neutral-700 dark:text-slate-300">
                  Ferramentas do Contorno ({polygon.length} pontos)
                </h3>
                <div className="grid grid-cols-3 gap-1.5">
                  <button
                    type="button"
                    onClick={() => setTool('pontos')}
                    className={`min-h-[42px] px-2 py-2 rounded-lg border text-xs font-medium flex flex-col items-center justify-center gap-1 ${
                      tool === 'pontos'
                        ? 'border-blue-600 bg-blue-50 dark:bg-blue-950/40 text-blue-700 dark:text-blue-300'
                        : 'border-neutral-200 dark:border-slate-800'
                    }`}
                  >
                    <MousePointer2 className="w-4 h-4" />
                    Pontos
                  </button>
                  <button
                    type="button"
                    onClick={() => setTool('pincel_corpo')}
                    className={`min-h-[42px] px-2 py-2 rounded-lg border text-xs font-medium flex flex-col items-center justify-center gap-1 ${
                      tool === 'pincel_corpo'
                        ? 'border-emerald-600 bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300'
                        : 'border-neutral-200 dark:border-slate-800'
                    }`}
                  >
                    <Brush className="w-4 h-4" />
                    É corpo
                  </button>
                  <button
                    type="button"
                    onClick={() => setTool('pincel_fundo')}
                    className={`min-h-[42px] px-2 py-2 rounded-lg border text-xs font-medium flex flex-col items-center justify-center gap-1 ${
                      tool === 'pincel_fundo'
                        ? 'border-red-600 bg-red-50 dark:bg-red-950/40 text-red-700 dark:text-red-300'
                        : 'border-neutral-200 dark:border-slate-800'
                    }`}
                  >
                    <Brush className="w-4 h-4" />
                    É fundo
                  </button>
                </div>

                <p className="text-[11px] text-neutral-600 dark:text-slate-400">
                  {tool === 'pontos'
                    ? 'Toque na foto para adicionar pontos ilimitados, toque em uma linha para inserir vértice ou arraste qualquer ponto com lupa 3x.'
                    : 'Passe o pincel sobre cabelo, roupas ou bordas para refinar com GrabCut regional.'}
                </p>

                {(tool === 'pincel_corpo' || tool === 'pincel_fundo') && (
                  <label className="block space-y-1 text-xs">
                    <span className="text-neutral-600 dark:text-slate-400">
                      Tamanho do pincel ({Math.round(brushRadiusNorm * 1000)}‰) {isRefining ? '· Refinando...' : ''}
                    </span>
                    <input
                      type="range"
                      min={0.015}
                      max={0.12}
                      step={0.005}
                      value={brushRadiusNorm}
                      onChange={(e) => setBrushRadiusNorm(Number(e.target.value))}
                      className="w-full accent-blue-600"
                    />
                  </label>
                )}

                <label className="block space-y-1 text-xs">
                  <span className="text-neutral-600 dark:text-slate-400">
                    Suavização da borda ({featherPx} px)
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={12}
                    step={1}
                    value={featherPx}
                    onChange={(e) => setFeatherPx(Number(e.target.value))}
                    className="w-full accent-blue-600"
                  />
                </label>

                <div className="flex flex-wrap gap-2">
                  {!polygonClosed && polygon.length >= 3 && (
                    <button
                      type="button"
                      onClick={() => {
                        pushSnapshot();
                        setPolygonClosed(true);
                      }}
                      className="min-h-[40px] inline-flex items-center gap-1 px-3 py-1.5 text-xs font-semibold rounded-lg bg-emerald-600 text-white"
                    >
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      Fechar contorno
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={selectedVertexIdx === null}
                    onClick={() => {
                      if (selectedVertexIdx === null) return;
                      pushSnapshot();
                      setPolygon((prev) => prev.filter((_, i) => i !== selectedVertexIdx));
                      setSelectedVertexIdx(null);
                    }}
                    className="min-h-[40px] inline-flex items-center gap-1 px-3 py-1.5 text-xs rounded-lg border border-neutral-300 dark:border-slate-700 disabled:opacity-40"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Remover ponto
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      pushSnapshot();
                      setPolygon([]);
                      setPolygonClosed(false);
                      setSelectedVertexIdx(null);
                      setTool('pontos');
                    }}
                    className="min-h-[40px] inline-flex items-center gap-1 px-3 py-1.5 text-xs rounded-lg border border-neutral-300 dark:border-slate-700"
                  >
                    <Plus className="w-3.5 h-3.5" />
                    Começar do zero
                  </button>
                </div>
              </div>
            )}

            {/* ETAPA 2: ARTICULAÇÕES GUIADAS */}
            {step === 2 && (
              <div className="space-y-3 p-3.5 rounded-xl border border-neutral-200 dark:border-slate-800">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-xs font-bold uppercase tracking-wide text-neutral-700 dark:text-slate-300">
                    Articulação Guiada ({guidedJointIdx + 1}/{guidedJointList.length})
                  </h3>
                  {initialSelection.vista_costas && (
                    <span className="px-2 py-0.5 rounded bg-blue-100 dark:bg-blue-950 text-blue-700 dark:text-blue-300 text-[11px] font-semibold">
                      Vista de costas detectada
                    </span>
                  )}
                </div>

                {currentGuidedJoint && (
                  <div className="p-3 rounded-lg bg-blue-50/80 dark:bg-blue-950/30 border border-blue-200 dark:border-blue-800 space-y-2 text-xs">
                    <div className="flex items-center justify-between">
                      <strong className="text-blue-900 dark:text-blue-200">
                        {currentGuidedJoint.nome_exibicao}
                      </strong>
                      <span className="font-mono text-[11px] text-neutral-600 dark:text-slate-400">
                        {Math.round(currentGuidedJoint.confianca * 100)}%
                      </span>
                    </div>
                    <p className="text-[11px] text-neutral-600 dark:text-slate-300">
                      Arraste o ponto azul na foto ou toque na posição correta. Se o membro estiver oculto ou fora da foto, marque "Não visível".
                    </p>
                    <div className="flex flex-wrap gap-2 pt-1">
                      <button
                        type="button"
                        onClick={() => {
                          pushSnapshot();
                          setJoints((prev) =>
                            prev.map((j) =>
                              j.id_ponto === currentGuidedJoint.id_ponto
                                ? {
                                    ...j,
                                    visivel: !j.visivel,
                                    excluido: j.visivel,
                                  }
                                : j,
                            ),
                          );
                        }}
                        className={`min-h-[40px] inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border ${
                          !currentGuidedJoint.visivel || currentGuidedJoint.excluido
                            ? 'bg-red-600 text-white border-red-600'
                            : 'bg-white dark:bg-slate-900 border-neutral-300 dark:border-slate-700'
                        }`}
                      >
                        {currentGuidedJoint.visivel && !currentGuidedJoint.excluido ? (
                          <EyeOff className="w-3.5 h-3.5" />
                        ) : (
                          <Eye className="w-3.5 h-3.5" />
                        )}
                        {currentGuidedJoint.visivel && !currentGuidedJoint.excluido
                          ? 'Marcar Não visível'
                          : 'Reativar junta'}
                      </button>

                      <button
                        type="button"
                        onClick={() =>
                          setGuidedJointIdx((i) => (i - 1 + guidedJointList.length) % guidedJointList.length)
                        }
                        className="min-h-[40px] px-2.5 py-1.5 rounded-lg border border-neutral-300 dark:border-slate-700"
                      >
                        <ArrowLeft className="w-4 h-4" />
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          setGuidedJointIdx((i) => (i + 1) % guidedJointList.length)
                        }
                        className="min-h-[40px] inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-blue-600 text-white font-semibold"
                      >
                        Próxima
                        <ArrowRight className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                )}

                <div className="max-h-48 overflow-y-auto divide-y divide-neutral-100 dark:divide-slate-800 border border-neutral-200 dark:border-slate-800 rounded-lg text-xs">
                  {guidedJointList.map((j, idx) => (
                    <div
                      key={j.id_ponto}
                      onClick={() => setGuidedJointIdx(idx)}
                      className={`px-2.5 py-2 flex items-center justify-between cursor-pointer ${
                        idx === guidedJointIdx ? 'bg-blue-50 dark:bg-blue-950/30 font-semibold' : ''
                      }`}
                    >
                      <span className={!j.visivel || j.excluido ? 'line-through text-neutral-400' : ''}>
                        {j.nome_exibicao}
                      </span>
                      <span className="text-[11px] font-mono">
                        {!j.visivel || j.excluido ? 'Oculta' : `${Math.round(j.confianca * 100)}%`}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* ETAPA 3: PARTES DO CORPO */}
            {step === 3 && (
              <div className="space-y-3 p-3.5 rounded-xl border border-neutral-200 dark:border-slate-800">
                <h3 className="text-xs font-bold uppercase tracking-wide text-neutral-700 dark:text-slate-300">
                  Partes do Corpo (Pincel Opcional)
                </h3>
                <p className="text-[11px] text-neutral-600 dark:text-slate-400">
                  A atribuição automática pixel→osso já foi calculada. Escolha uma parte abaixo apenas se quiser corrigir pixels manualmente.
                </p>
                <div className="grid grid-cols-2 gap-1.5 max-h-56 overflow-y-auto">
                  {PARTES_DISPONIVEIS.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => setActivePartId(p.id)}
                      className={`min-h-[38px] px-2.5 py-1.5 rounded-lg border text-left text-xs flex items-center gap-2 ${
                        activePartId === p.id
                          ? 'border-blue-600 bg-blue-50 dark:bg-blue-950/40 font-semibold'
                          : 'border-neutral-200 dark:border-slate-800'
                      }`}
                    >
                      <span
                        className="w-3 h-3 rounded-sm shrink-0"
                        style={{ backgroundColor: PARTES_CORES[p.id] || '#38bdf8' }}
                      />
                      <span className="truncate">{p.nome}</span>
                    </button>
                  ))}
                </div>
                <label className="block space-y-1 text-xs">
                  <span className="text-neutral-600 dark:text-slate-400">
                    Raio do pincel ({Math.round(brushRadiusNorm * 1000)}‰)
                  </span>
                  <input
                    type="range"
                    min={0.015}
                    max={0.1}
                    step={0.005}
                    value={brushRadiusNorm}
                    onChange={(e) => setBrushRadiusNorm(Number(e.target.value))}
                    className="w-full accent-blue-600"
                  />
                </label>
              </div>
            )}

            {/* CONTROLES GLOBAIS: DESFAZER/REFAZER, ZOOM E EXIBIÇÃO */}
            <div className="space-y-3 p-3.5 rounded-xl border border-neutral-200 dark:border-slate-800 text-xs">
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={handleUndo}
                  className="min-h-[40px] flex-1 inline-flex items-center justify-center gap-1 px-2.5 py-1.5 rounded-lg border border-neutral-300 dark:border-slate-700"
                >
                  <Undo2 className="w-4 h-4" />
                  Desfazer
                </button>
                <button
                  type="button"
                  onClick={handleRedo}
                  className="min-h-[40px] flex-1 inline-flex items-center justify-center gap-1 px-2.5 py-1.5 rounded-lg border border-neutral-300 dark:border-slate-700"
                >
                  <Redo2 className="w-4 h-4" />
                  Refazer
                </button>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setZoom((z) => Number(Math.max(1, z - 0.3).toFixed(2)))}
                  className="min-h-[40px] px-2.5 py-1.5 rounded-lg border border-neutral-300 dark:border-slate-700"
                  title="Diminuir zoom"
                >
                  <ZoomOut className="w-4 h-4" />
                </button>
                <span className="font-mono text-xs flex-1 text-center">Zoom {Math.round(zoom * 100)}%</span>
                <button
                  type="button"
                  onClick={() => setZoom((z) => Number(Math.min(5, z + 0.3).toFixed(2)))}
                  className="min-h-[40px] px-2.5 py-1.5 rounded-lg border border-neutral-300 dark:border-slate-700"
                  title="Aumentar zoom"
                >
                  <ZoomIn className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setZoom(1);
                    setPan({ x: 0, y: 0 });
                  }}
                  className="min-h-[40px] px-2.5 py-1.5 rounded-lg border border-neutral-300 dark:border-slate-700"
                  title="Ajustar na tela"
                >
                  <Maximize2 className="w-4 h-4" />
                </button>
              </div>

              <label className="block space-y-1">
                <span className="text-neutral-600 dark:text-slate-400">
                  Opacidade da máscara ({Math.round(maskOpacity * 100)}%)
                </span>
                <input
                  type="range"
                  min={0.1}
                  max={0.9}
                  step={0.05}
                  value={maskOpacity}
                  onChange={(e) => setMaskOpacity(Number(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </label>

              <div className="grid grid-cols-2 gap-2 pt-1">
                {(
                  [
                    ['Contorno', showContour, setShowContour],
                    ['Juntas', showJoints, setShowJoints],
                    ['Ossos', showBones, setShowBones],
                    ['Partes coloridas', showParts, setShowParts],
                  ] as Array<[string, boolean, React.Dispatch<React.SetStateAction<boolean>>]>
                ).map(([label, checked, setter]) => (
                  <label key={label} className="inline-flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={(e) => setter(e.target.checked)}
                      className="rounded accent-blue-600"
                    />
                    <span>{label}</span>
                  </label>
                ))}
              </div>
            </div>
          </aside>

          {/* CANVAS INTERATIVO + LUPA 3X */}
          <div className="lg:col-span-8 relative flex items-center justify-center bg-neutral-900 rounded-xl border border-neutral-800 p-2 min-h-[420px]">
            <canvas
              ref={canvasRef}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerLeave={handlePointerUp}
              onTouchStart={handleTouchStart}
              onTouchMove={handleTouchMove}
              onTouchEnd={handleTouchEnd}
              onWheel={handleWheel}
              className="max-w-full max-h-[72vh] object-contain touch-none select-none cursor-crosshair rounded-lg"
            />

            {loupePos && (
              <div className="absolute top-3 left-3 pointer-events-none rounded-xl overflow-hidden border-2 border-sky-400 shadow-xl bg-black">
                <canvas ref={loupeCanvasRef} width={120} height={120} className="block" />
                <div className="px-2 py-0.5 bg-slate-900/90 text-[10px] text-sky-200 font-medium text-center">
                  3x · {loupePos.label}
                </div>
              </div>
            )}

            <div className="hidden" aria-hidden="true">
              <img src={photoUrl} alt="" />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
