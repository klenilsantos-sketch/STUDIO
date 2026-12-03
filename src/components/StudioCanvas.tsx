import React, { useEffect, useRef, useState } from 'react';
import type {
  JointPointState,
  MaskRegionState,
  MaskToolType,
  MaskViewMode,
  StudioMode,
} from '../types/studio';

interface StudioCanvasProps {
  photoUrl: string | null;
  imageElement: HTMLImageElement | null;
  resultDataUrl: string | null;
  viewComparison: 'edicao' | 'resultado' | 'lado_a_lado';
  studioMode: StudioMode;
  maskTool: MaskToolType | 'reposicionar';
  maskViewMode: MaskViewMode;
  brushSize: number;
  selectedRegionId: string;
  masks: Record<string, MaskRegionState>;
  joints: JointPointState[];
  selectedJointId: string;
  showJointLabels: boolean;
  onPaintMask: (regionId: string, xNorm: number, yNorm: number, isStart: boolean) => void;
  onRepositionMask: (regionId: string, dxNorm: number, dyNorm: number, isStart: boolean) => void;
  onMoveJoint: (jointId: string, xNorm: number, yNorm: number, isStart: boolean) => void;
  onSelectJoint: (jointId: string) => void;
}

export const StudioCanvas: React.FC<StudioCanvasProps> = ({
  photoUrl,
  imageElement,
  resultDataUrl,
  viewComparison,
  studioMode,
  maskTool,
  maskViewMode,
  brushSize,
  selectedRegionId,
  masks,
  joints,
  selectedJointId,
  showJointLabels,
  onPaintMask,
  onRepositionMask,
  onMoveJoint,
  onSelectJoint,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [draggingJointId, setDraggingJointId] = useState<string | null>(null);
  const [isPointerDown, setIsPointerDown] = useState(false);
  const lastPosRef = useRef<{ x: number; y: number } | null>(null);
  const [hoverPos, setHoverPos] = useState<{ x: number; y: number } | null>(null);

  const aspectRatio = imageElement && imageElement.naturalHeight
    ? imageElement.naturalWidth / imageElement.naturalHeight
    : 3 / 4;

  // Renderização contínua do canvas interativo
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);

    if (imageElement && imageElement.naturalWidth > 0) {
      ctx.drawImage(imageElement, 0, 0, width, height);
    } else {
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, width, height);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '14px DM Sans, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Selecione uma fotografia para iniciar', width / 2, height / 2);
      return;
    }

    // Desenhar máscaras visíveis
    const activeMasks = Object.values(masks).filter(
      (m) => m.visivel && (m.tracos.length > 0 || m.bloqueada),
    );

    for (const masc of activeMasks) {
      const [r, g, b] = masc.cor_rgb;
      const isConcluded = Boolean(masc.concluida);
      const effectiveMode = masc.id_regiao === selectedRegionId ? maskViewMode : masc.modo_visualizacao;
      const baseAlpha = Math.max(0.1, Math.min(0.85, 1 - masc.transparencia));
      const alpha = isConcluded ? Math.min(0.11, Math.max(0.06, baseAlpha)) : baseAlpha;

      if (masc.tracos.length > 0) {
        if (effectiveMode === 'colorida' || effectiveMode === 'sobreposta') {
          ctx.save();
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha})`;
          for (const t of masc.tracos) {
            ctx.beginPath();
            ctx.arc(t.x * width, t.y * height, Math.max(4, t.r), 0, Math.PI * 2);
            ctx.fill();
          }
          // Contorno sutil quando concluída para ainda ser identificável sem cobrir a foto
          if (isConcluded) {
            ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.22)`;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.ellipse(
              masc.centro_x * width,
              masc.centro_y * height,
              masc.raio_x * width,
              masc.raio_y * height,
              0,
              0,
              Math.PI * 2,
            );
            ctx.stroke();
          }
          ctx.restore();
        }

        if (effectiveMode === 'contorno' || effectiveMode === 'sobreposta') {
          ctx.save();
          ctx.strokeStyle = masc.bloqueada
            ? `rgba(239, 68, 68, ${isConcluded ? 0.32 : 1})`
            : `rgba(${r}, ${g}, ${b}, ${isConcluded ? 0.22 : 1})`;
          ctx.lineWidth = isConcluded ? 1 : masc.id_regiao === selectedRegionId ? 2 : 1.25;
          if (masc.bloqueada) {
            ctx.setLineDash([4, 3]);
          }
          for (const t of masc.tracos) {
            ctx.beginPath();
            ctx.arc(t.x * width, t.y * height, Math.max(4, t.r), 0, Math.PI * 2);
            ctx.stroke();
          }
          // Anel da margem configurada apenas enquanto a máscara está sendo editada
          if (masc.id_regiao === selectedRegionId && !isConcluded) {
            ctx.setLineDash([6, 4]);
            ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.85)`;
            ctx.beginPath();
            ctx.ellipse(
              masc.centro_x * width,
              masc.centro_y * height,
              masc.raio_x * width + masc.margem_px,
              masc.raio_y * height + masc.margem_px,
              0,
              0,
              Math.PI * 2,
            );
            ctx.stroke();
          }
          ctx.restore();
        }
      }
    }

    // Desenhar articulações ativas (ficam discretas fora da etapa de articulações)
    const activeJoints = joints.filter((j) => !j.excluido);
    for (const joint of activeJoints) {
      const jx = joint.x * width;
      const jy = joint.y * height;
      const isSelected = joint.id_ponto === selectedJointId;
      const jointEditMode = studioMode === 'articulacao';

      ctx.save();
      ctx.globalAlpha = jointEditMode || isSelected ? 1 : 0.42;
      ctx.beginPath();
      ctx.arc(jx, jy, isSelected ? 7 : jointEditMode ? 5 : 3.5, 0, Math.PI * 2);
      ctx.fillStyle = joint.bloqueado
        ? '#f59e0b'
        : isSelected
          ? '#2563eb'
          : '#ffffff';
      ctx.fill();
      ctx.lineWidth = jointEditMode ? 2 : 1.2;
      ctx.strokeStyle = '#0f172a';
      ctx.stroke();

      if (showJointLabels && (jointEditMode || isSelected)) {
        ctx.font = '500 11px DM Sans, sans-serif';
        const text = joint.nome_exibicao;
        const tw = ctx.measureText(text).width + 8;
        ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
        ctx.fillRect(jx + 9, jy - 9, tw, 18);
        ctx.fillStyle = '#f8fafc';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(text, jx + 13, jy);
      }
      ctx.restore();
    }

    // Preview do pincel no modo máscara
    if (studioMode === 'mascara' && hoverPos && maskTool !== 'reposicionar') {
      ctx.save();
      ctx.beginPath();
      ctx.arc(hoverPos.x * width, hoverPos.y * height, brushSize, 0, Math.PI * 2);
      ctx.strokeStyle = maskTool === 'pincel_criacao' ? '#2563eb' : '#ef4444';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.restore();
    }
  }, [
    imageElement,
    masks,
    joints,
    selectedRegionId,
    selectedJointId,
    maskViewMode,
    studioMode,
    maskTool,
    brushSize,
    showJointLabels,
    hoverPos,
  ]);

  const getNormalizedCoords = (e: React.PointerEvent<HTMLCanvasElement>): { x: number; y: number } => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return { x, y };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!imageElement) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const pos = getNormalizedCoords(e);
    setIsPointerDown(true);
    lastPosRef.current = pos;

    if (studioMode === 'articulacao') {
      // Encontra a articulação mais próxima dentro do raio de toque
      let nearest: JointPointState | null = null;
      let minDist = 0.045;
      for (const j of joints) {
        if (j.excluido) continue;
        const d = Math.hypot(j.x - pos.x, j.y - pos.y);
        if (d < minDist) {
          minDist = d;
          nearest = j;
        }
      }
      if (nearest) {
        setDraggingJointId(nearest.id_ponto);
        onSelectJoint(nearest.id_ponto);
        onMoveJoint(nearest.id_ponto, pos.x, pos.y, true);
      }
    } else if (maskTool === 'reposicionar') {
      onRepositionMask(selectedRegionId, 0, 0, true);
    } else {
      onPaintMask(selectedRegionId, pos.x, pos.y, true);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pos = getNormalizedCoords(e);
    setHoverPos(pos);
    if (!isPointerDown || !imageElement) return;

    if (studioMode === 'articulacao' && draggingJointId) {
      onMoveJoint(draggingJointId, pos.x, pos.y, false);
    } else if (studioMode === 'mascara') {
      if (maskTool === 'reposicionar' && lastPosRef.current) {
        const dx = pos.x - lastPosRef.current.x;
        const dy = pos.y - lastPosRef.current.y;
        onRepositionMask(selectedRegionId, dx, dy, false);
      } else if (maskTool !== 'reposicionar') {
        onPaintMask(selectedRegionId, pos.x, pos.y, false);
      }
    }
    lastPosRef.current = pos;
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setIsPointerDown(false);
    setDraggingJointId(null);
    lastPosRef.current = null;
  };

  if (viewComparison === 'resultado' && resultDataUrl) {
    return (
      <div className="flex flex-col items-center justify-center w-full">
        <div className="w-full max-w-md rounded-lg border border-neutral-200 dark:border-slate-800 overflow-hidden bg-neutral-900">
          <img
            src={resultDataUrl}
            alt="Resultado processado na CPU"
            referrerPolicy="no-referrer"
            className="w-full h-auto block object-contain"
          />
        </div>
        <p className="mt-2 text-xs text-neutral-500 dark:text-slate-400">
          Visualização do resultado gerado localmente na CPU
        </p>
      </div>
    );
  }

  if (viewComparison === 'lado_a_lado' && resultDataUrl && photoUrl) {
    return (
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 w-full items-start">
        <div className="flex flex-col gap-1.5">
          <span className="text-xs font-medium text-neutral-600 dark:text-slate-400">
            Original com máscaras e articulações
          </span>
          <div className="rounded-lg border border-neutral-200 dark:border-slate-800 overflow-hidden bg-neutral-900">
            <canvas
              ref={canvasRef}
              width={540}
              height={Math.round(540 / aspectRatio)}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerLeave={() => setHoverPos(null)}
              className="w-full h-auto block touch-none cursor-crosshair"
            />
          </div>
        </div>
        <div className="flex flex-col gap-1.5">
          <span className="text-xs font-medium text-neutral-600 dark:text-slate-400">
            Resultado geométrico (CPU)
          </span>
          <div className="rounded-lg border border-neutral-200 dark:border-slate-800 overflow-hidden bg-neutral-900">
            <img
              src={resultDataUrl}
              alt="Resultado processado"
              referrerPolicy="no-referrer"
              className="w-full h-auto block object-contain"
            />
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col items-center justify-center w-full">
      <div className="w-full max-w-md rounded-lg border border-neutral-200 dark:border-slate-800 overflow-hidden bg-neutral-900">
        <canvas
          ref={canvasRef}
          width={540}
          height={Math.round(540 / aspectRatio)}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => setHoverPos(null)}
          className="w-full h-auto block touch-none cursor-crosshair"
        />
      </div>
    </div>
  );
};
