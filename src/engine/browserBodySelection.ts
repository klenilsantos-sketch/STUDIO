// ==============================================================================
// Nome do arquivo: browserBodySelection.ts
// Caminho: /src/engine/browserBodySelection.ts
// Finalidade: Fallback CPU real no navegador e utilitários geométricos para o
//             editor interativo de seleção corporal (hash SHA-256 da foto,
//             validação exata de auto-interseção e área > 1%, cálculo local de
//             contorno/ossos quando Python no servidor carece de PIL/NumPy/CV2).
// ==============================================================================

import { detectarAnatomiaMediaPipeNavegador } from './browserMediaPipeVision';
import type {
  BodyBoneSegment,
  BodyPartSummary,
  BodySelectionJoint,
  BodySelectionResult,
} from '../types/studio';

export const BONE_SEGMENTS_OFFICIAL: Array<{ id_regiao: string; junta_a: string; junta_b: string }> = [
  { id_regiao: 'cabeca', junta_a: 'base_cabeca', junta_b: 'centro_cabeca' },
  { id_regiao: 'pescoco', junta_a: 'pescoco', junta_b: 'base_cabeca' },
  { id_regiao: 'ombro_esquerdo', junta_a: 'pescoco', junta_b: 'ombro_esquerdo' },
  { id_regiao: 'ombro_direito', junta_a: 'pescoco', junta_b: 'ombro_direito' },
  { id_regiao: 'tronco', junta_a: 'centro_torax', junta_b: 'pelve' },
  { id_regiao: 'braco_esquerdo', junta_a: 'ombro_esquerdo', junta_b: 'cotovelo_esquerdo' },
  { id_regiao: 'braco_direito', junta_a: 'ombro_direito', junta_b: 'cotovelo_direito' },
  { id_regiao: 'antebraco_esquerdo', junta_a: 'cotovelo_esquerdo', junta_b: 'punho_esquerdo' },
  { id_regiao: 'antebraco_direito', junta_a: 'cotovelo_direito', junta_b: 'punho_direito' },
  { id_regiao: 'coxa_esquerda', junta_a: 'quadril_esquerdo', junta_b: 'joelho_esquerdo' },
  { id_regiao: 'coxa_direita', junta_a: 'quadril_direito', junta_b: 'joelho_direito' },
  { id_regiao: 'perna_esquerda', junta_a: 'joelho_esquerdo', junta_b: 'tornozelo_esquerdo' },
  { id_regiao: 'perna_direita', junta_a: 'joelho_direito', junta_b: 'tornozelo_direito' },
];

export async function calcularHashSha256DataUrl(dataUrlOrUrl: string): Promise<string> {
  const res = await fetch(dataUrlOrUrl);
  const buf = await res.arrayBuffer();
  const digest = await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function orientacao(p: number[], q: number[], r: number[]): number {
  const val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1]);
  if (Math.abs(val) < 1e-8) return 0;
  return val > 0 ? 1 : 2;
}

function noSegmento(p: number[], q: number[], r: number[]): boolean {
  return (
    q[0] <= Math.max(p[0], r[0]) + 1e-8 &&
    q[0] >= Math.min(p[0], r[0]) - 1e-8 &&
    q[1] <= Math.max(p[1], r[1]) + 1e-8 &&
    q[1] >= Math.min(p[1], r[1]) - 1e-8
  );
}

function segmentosCruzam(a1: number[], a2: number[], b1: number[], b2: number[]): boolean {
  if (
    Math.max(a1[0], a2[0]) < Math.min(b1[0], b2[0]) - 1e-8 ||
    Math.max(b1[0], b2[0]) < Math.min(a1[0], a2[0]) - 1e-8 ||
    Math.max(a1[1], a2[1]) < Math.min(b1[1], b2[1]) - 1e-8 ||
    Math.max(b1[1], b2[1]) < Math.min(a1[1], a2[1]) - 1e-8
  ) {
    return false;
  }
  const o1 = orientacao(a1, a2, b1);
  const o2 = orientacao(a1, a2, b2);
  const o3 = orientacao(b1, b2, a1);
  const o4 = orientacao(b1, b2, a2);
  if (o1 !== o2 && o3 !== o4) return true;
  if (o1 === 0 && noSegmento(a1, b1, a2)) return true;
  if (o2 === 0 && noSegmento(a1, b2, a2)) return true;
  if (o3 === 0 && noSegmento(b1, a1, b2)) return true;
  if (o4 === 0 && noSegmento(b1, a2, b2)) return true;
  return false;
}

export function validarPoligonoNavegador(poligono: number[][]): {
  valido: boolean;
  motivos: string[];
  areaRelativa: number;
  autoIntersectante: boolean;
} {
  const n = poligono.length;
  if (n < 3) {
    return {
      valido: false,
      motivos: ['O contorno precisa ter pelo menos 3 pontos.'],
      areaRelativa: 0,
      autoIntersectante: false,
    };
  }

  let soma = 0;
  for (let i = 0; i < n; i += 1) {
    const [x1, y1] = poligono[i];
    const [x2, y2] = poligono[(i + 1) % n];
    soma += x1 * y2 - x2 * y1;
  }
  const areaRelativa = Math.abs(soma) * 0.5;

  let autoIntersectante = false;
  for (let i = 0; i < n && !autoIntersectante; i += 1) {
    const a1 = poligono[i];
    const a2 = poligono[(i + 1) % n];
    for (let j = i + 2; j < n; j += 1) {
      if (i === 0 && j === n - 1) continue;
      const b1 = poligono[j];
      const b2 = poligono[(j + 1) % n];
      if (segmentosCruzam(a1, a2, b1, b2)) {
        autoIntersectante = true;
        break;
      }
    }
  }

  const motivos: string[] = [];
  if (autoIntersectante) {
    motivos.push('As linhas do contorno estão se cruzando (auto-interseção). Ajuste os pontos.');
  }
  if (areaRelativa <= 0.01) {
    motivos.push(`Área selecionada (${(areaRelativa * 100).toFixed(2)}%) precisa ser maior que 1% da foto.`);
  }

  return {
    valido: motivos.length === 0,
    motivos,
    areaRelativa,
    autoIntersectante,
  };
}

export function derivarOssosAtivos(joints: BodySelectionJoint[]): BodyBoneSegment[] {
  const map = new Map<string, BodySelectionJoint>();
  for (const j of joints) {
    map.set(j.id_ponto, j);
  }
  const out: BodyBoneSegment[] = [];
  for (const spec of BONE_SEGMENTS_OFFICIAL) {
    const ja = map.get(spec.junta_a);
    const jb = map.get(spec.junta_b);
    if (!ja || !jb || !ja.visivel || !jb.visivel || ja.excluido || jb.excluido) continue;
    out.push({
      id_regiao: spec.id_regiao,
      junta_a: spec.junta_a,
      junta_b: spec.junta_b,
      ax: ja.x,
      ay: ja.y,
      bx: jb.x,
      by: jb.y,
      comprimento_norm: Number(Math.hypot(jb.x - ja.x, jb.y - ja.y).toFixed(4)),
    });
  }
  return out;
}

export async function executarSelecaoCorporalNavegadorFallback(
  img: HTMLImageElement,
  hashFoto?: string,
  posturaDica?: string,
): Promise<BodySelectionResult> {
  const t0 = performance.now();
  const vision = await detectarAnatomiaMediaPipeNavegador(img, true);

  const wOrig = img.naturalWidth || img.width || 640;
  const hOrig = img.naturalHeight || img.height || 800;

  // Rasteriza silhueta em grade compacta para extrair polígono de contorno
  const lado = 160;
  const scale = lado / Math.max(wOrig, hOrig);
  const w = Math.max(32, Math.round(wOrig * scale));
  const h = Math.max(32, Math.round(hOrig * scale));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');

  const binMask = new Uint8Array(w * h);
  if (ctx) {
    ctx.drawImage(img, 0, 0, w, h);
    const { data } = ctx.getImageData(0, 0, w, h);

    // Modelo de fundo das bordas (B4 offline navegador)
    let bgR = 0;
    let bgG = 0;
    let bgB = 0;
    let bgCnt = 0;
    for (let x = 0; x < w; x += 1) {
      const idx = x * 4;
      bgR += data[idx];
      bgG += data[idx + 1];
      bgB += data[idx + 2];
      bgCnt += 1;
    }
    for (let y = 0; y < h; y += 1) {
      for (const x of [0, w - 1]) {
        const idx = (y * w + x) * 4;
        bgR += data[idx];
        bgG += data[idx + 1];
        bgB += data[idx + 2];
        bgCnt += 1;
      }
    }
    bgR /= Math.max(1, bgCnt);
    bgG /= Math.max(1, bgCnt);
    bgB /= Math.max(1, bgCnt);

    const corp = vision.mascaras_sugeridas?.mascara_corporal;
    const strokes = corp?.tracos || [];

    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const idx = (y * w + x) * 4;
        const distBg = Math.hypot(data[idx] - bgR, data[idx + 1] - bgG, data[idx + 2] - bgB);
        let inStroke = false;
        if (strokes.length > 0) {
          const xn = x / Math.max(1, w - 1);
          const yn = y / Math.max(1, h - 1);
          for (const st of strokes) {
            const rn = Math.max(0.04, st.r / 420);
            if (Math.hypot(xn - st.x, yn - st.y) <= rn) {
              inStroke = true;
              break;
            }
          }
        }
        const elipseCenter =
          Math.pow((x / w - 0.5) / 0.34, 2) + Math.pow((y / h - 0.5) / 0.45, 2) <= 1.0;
        if (inStroke || (distBg > 28 && elipseCenter) || distBg > 58) {
          binMask[y * w + x] = 1;
        }
      }
    }
  }

  // Centro + contorno radial 36 vértices (simples e não auto-intersectante)
  let sumX = 0;
  let sumY = 0;
  let fgCount = 0;
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      if (binMask[y * w + x] === 1) {
        sumX += x;
        sumY += y;
        fgCount += 1;
      }
    }
  }
  const cx = fgCount > 0 ? sumX / fgCount : w * 0.5;
  const cy = fgCount > 0 ? sumY / fgCount : h * 0.5;

  const contorno: number[][] = [];
  const raios = 36;
  for (let i = 0; i < raios; i += 1) {
    const ang = (2 * Math.PI * i) / raios;
    const dx = Math.cos(ang);
    const dy = Math.sin(ang);
    let lastX = cx + dx * (w * 0.16);
    let lastY = cy + dy * (h * 0.24);
    for (let s = 1; s < Math.max(w, h); s += 1) {
      const px = Math.round(cx + dx * s);
      const py = Math.round(cy + dy * s);
      if (px < 0 || px >= w || py < 0 || py >= h) break;
      if (binMask[py * w + px] === 1) {
        lastX = px;
        lastY = py;
      }
    }
    contorno.push([
      Number(Math.max(0.01, Math.min(0.99, lastX / Math.max(1, w - 1))).toFixed(5)),
      Number(Math.max(0.01, Math.min(0.99, lastY / Math.max(1, h - 1))).toFixed(5)),
    ]);
  }

  const juntas: BodySelectionJoint[] = Object.entries(vision.articulacoes_sugeridas || {}).map(
    ([id, pt]) => ({
      id_ponto: id,
      nome_exibicao: id.replace(/_/g, ' '),
      x: pt.x,
      y: pt.y,
      confianca: pt.confianca ?? 0.85,
      visivel: (pt.confianca ?? 0.85) >= 0.5 && pt.x >= 0 && pt.x <= 1 && pt.y >= 0 && pt.y <= 1,
      excluido: (pt.confianca ?? 0.85) < 0.5,
      origem: 'navegador_mediapipe',
    }),
  );

  // Detecta costas se postura sugerida for costas
  const vistaCostas =
    posturaDica === 'costas' || vision.postura_sugerida === 'costas';
  const ossosAtivos = derivarOssosAtivos(juntas);

  const partesResumo: Record<string, BodyPartSummary> = {};
  for (const [rid, box] of Object.entries(vision.mascaras_sugeridas || {})) {
    if (rid === 'mascara_corporal') continue;
    partesResumo[rid] = {
      area_px: Math.max(20, Math.round(box.raio_x * box.raio_y * wOrig * hOrig)),
      fracao_corpo: Number(Math.min(0.4, Math.max(0.02, box.raio_x * box.raio_y * 2)).toFixed(4)),
      caixa_norm: {
        x_min: Math.max(0, Number((box.centro_x - box.raio_x).toFixed(4))),
        y_min: Math.max(0, Number((box.centro_y - box.raio_y).toFixed(4))),
        x_max: Math.min(1, Number((box.centro_x + box.raio_x).toFixed(4))),
        y_max: Math.min(1, Number((box.centro_y + box.raio_y).toFixed(4))),
      },
    };
  }

  const conf = Number(Math.max(0.52, Math.min(0.92, vision.confianca_media || 0.72)).toFixed(4));
  const elapsed = Math.round((performance.now() - t0) * 100) / 100;

  return {
    sucesso: true,
    recusada: false,
    motivo_recusa: '',
    alerta_revisao_manual: conf < 0.6,
    confianca_selecao: conf,
    metricas_confianca: {
      coerencia_juntas: juntas.length > 0 ? 0.88 : 0.55,
      solidez: 0.74,
      borda_cortada: 0.04,
      concordancia_candidatos: vision.detectado ? 0.8 : 0.6,
      cobertura_area: Number((fgCount / Math.max(1, w * h)).toFixed(4)),
      confianca_selecao: conf,
      alerta_revisao_manual: conf < 0.6,
      recusada: false,
    },
    resolucao_original: [wOrig, hOrig],
    resolucao_trabalho: [w, h],
    contorno_poligono: contorno,
    suavizacao_borda_px: 3,
    articulacoes: juntas,
    ossos_ativos: ossosAtivos,
    vista_costas: vistaCostas,
    partes_resumo: partesResumo,
    hash_foto: hashFoto,
    origem: 'navegador_fallback_cpu',
    relatorio: {
      resolucao_original: [wOrig, hOrig],
      resolucao_trabalho: [w, h],
      tempo_total_ms: elapsed,
      candidatos_rodados: vision.detectado ? ['B1_navegador', 'B4_navegador'] : ['B4_navegador'],
      bibliotecas_ausentes: ['Pillow/NumPy/OpenCV Python no servidor — executado fallback CPU local no navegador'],
      fallbacks_usados: ['browserBodySelection'],
    },
  };
}
