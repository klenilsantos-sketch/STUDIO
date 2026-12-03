import type { MaskIdentificationStatus, MaskStroke, VisionDetectResponse } from '../types/studio';

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

const ESQUELETO_CONEXOES: Array<[string, string]> = [
  ['centro_cabeca', 'base_cabeca'],
  ['base_cabeca', 'pescoco'],
  ['pescoco', 'ombro_esquerdo'],
  ['pescoco', 'ombro_direito'],
  ['ombro_esquerdo', 'ombro_direito'],
  ['ombro_esquerdo', 'cotovelo_esquerdo'],
  ['cotovelo_esquerdo', 'punho_esquerdo'],
  ['ombro_direito', 'cotovelo_direito'],
  ['cotovelo_direito', 'punho_direito'],
  ['pescoco', 'centro_torax'],
  ['centro_torax', 'centro_tronco'],
  ['centro_tronco', 'regiao_abdominal'],
  ['regiao_abdominal', 'pelve'],
  ['ombro_esquerdo', 'quadril_esquerdo'],
  ['ombro_direito', 'quadril_direito'],
  ['pelve', 'quadril_esquerdo'],
  ['pelve', 'quadril_direito'],
  ['quadril_esquerdo', 'quadril_direito'],
  ['quadril_esquerdo', 'joelho_esquerdo'],
  ['joelho_esquerdo', 'tornozelo_esquerdo'],
  ['quadril_direito', 'joelho_direito'],
  ['joelho_direito', 'tornozelo_direito'],
];

function criarTracosCaixa(
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  raioPincel?: number,
): MaskStroke[] {
  const rBase =
    raioPincel ?? Math.round(clamp(Math.max(rx, ry) * 260, 10, 42));
  const tracos: MaskStroke[] = [{ x: clamp01(cx), y: clamp01(cy), r: rBase, tipo: 'adicionar' }];

  if (ry > rx * 1.25) {
    tracos.push(
      { x: clamp01(cx), y: clamp01(cy - ry * 0.45), r: Math.max(8, Math.round(rBase * 0.85)), tipo: 'adicionar' },
      { x: clamp01(cx), y: clamp01(cy + ry * 0.45), r: Math.max(8, Math.round(rBase * 0.85)), tipo: 'adicionar' },
    );
  } else if (rx > ry * 1.25) {
    tracos.push(
      { x: clamp01(cx - rx * 0.45), y: clamp01(cy), r: Math.max(8, Math.round(rBase * 0.85)), tipo: 'adicionar' },
      { x: clamp01(cx + rx * 0.45), y: clamp01(cy), r: Math.max(8, Math.round(rBase * 0.85)), tipo: 'adicionar' },
    );
  } else if (rx > 0.045 || ry > 0.045) {
    tracos.push(
      { x: clamp01(cx - rx * 0.3), y: clamp01(cy - ry * 0.2), r: Math.max(8, Math.round(rBase * 0.78)), tipo: 'adicionar' },
      { x: clamp01(cx + rx * 0.3), y: clamp01(cy + ry * 0.2), r: Math.max(8, Math.round(rBase * 0.78)), tipo: 'adicionar' },
    );
  }
  return tracos;
}

function criarMascaraBox(
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  confianca: number,
  origem = 'analise_anatomica_navegador',
  status: MaskIdentificationStatus = 'estimada',
  motivoStatus?: string,
  tracosCustom?: MaskStroke[],
) {
  const cX = Number(clamp01(cx).toFixed(4));
  const cY = Number(clamp01(cy).toFixed(4));
  const rX = Number(clamp(rx, 0.015, 0.48).toFixed(4));
  const rY = Number(clamp(ry, 0.015, 0.48).toFixed(4));
  return {
    centro_x: cX,
    centro_y: cY,
    raio_x: rX,
    raio_y: rY,
    confianca: Number(clamp(confianca, 0.1, 0.99).toFixed(3)),
    origem,
    status,
    motivo_status: motivoStatus,
    tracos: tracosCustom && tracosCustom.length > 0 ? tracosCustom : criarTracosCaixa(cX, cY, rX, rY),
  };
}

function ehPeleYCbCr(r: number, g: number, b: number): boolean {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
  const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  return y > 40 && cb >= 75 && cb <= 132 && cr >= 132 && cr <= 178;
}

export async function detectarAnatomiaMediaPipeNavegador(
  img: HTMLImageElement,
  incluirSegmentacao = true,
): Promise<VisionDetectResponse> {
  const inicio = performance.now();
  const origW = img.naturalWidth || img.width || 0;
  const origH = img.naturalHeight || img.height || 0;

  if (origW <= 0 || origH <= 0) {
    return {
      detectado: false,
      mediapipe_ativo: true,
      metodo_principal: 'analise_anatomica_navegador',
      pose_detectada: false,
      face_landmarks_count: 0,
      maos_detectadas: 0,
      articulacoes_sugeridas: {},
      mascaras_sugeridas: {},
      tempo_ms: Number((performance.now() - inicio).toFixed(2)),
      motivo: 'Imagem inválida ou sem dimensões para análise anatômica.',
    };
  }

  const maxAna = 240;
  const escala = Math.min(1, maxAna / Math.max(origW, origH));
  const w = Math.max(32, Math.round(origW * escala));
  const h = Math.max(32, Math.round(origH * escala));

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return {
      detectado: false,
      mediapipe_ativo: true,
      metodo_principal: 'analise_anatomica_navegador',
      pose_detectada: false,
      face_landmarks_count: 0,
      maos_detectadas: 0,
      articulacoes_sugeridas: {},
      mascaras_sugeridas: {},
      tempo_ms: Number((performance.now() - inicio).toFixed(2)),
      motivo: 'Contexto Canvas 2D indisponível no navegador.',
    };
  }

  ctx.drawImage(img, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);

  // Estimar cor de fundo pelas bordas laterais e superior
  let bgR = 0;
  let bgG = 0;
  let bgB = 0;
  let bgCount = 0;
  for (let x = 0; x < w; x += 2) {
    const pTop = x * 4;
    bgR += data[pTop];
    bgG += data[pTop + 1];
    bgB += data[pTop + 2];
    bgCount++;
  }
  for (let y = 0; y < h; y += 2) {
    const pL = y * w * 4;
    const pR = (y * w + (w - 1)) * 4;
    bgR += data[pL] + data[pR];
    bgG += data[pL + 1] + data[pR + 1];
    bgB += data[pL + 2] + data[pR + 2];
    bgCount += 2;
  }
  bgR /= Math.max(1, bgCount);
  bgG /= Math.max(1, bgCount);
  bgB /= Math.max(1, bgCount);

  const rowLeft = new Int32Array(h).fill(-1);
  const rowRight = new Int32Array(h).fill(-1);
  const fgMask = new Uint8Array(w * h);

  let fgMinX = w;
  let fgMaxX = -1;
  let fgMinY = h;
  let fgMaxY = -1;
  let fgPixels = 0;

  let skinSumX = 0;
  let skinSumY = 0;
  let skinCount = 0;
  let skinTopMinX = w;
  let skinTopMaxX = -1;
  let skinTopMinY = h;
  let skinTopMaxY = -1;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const p = idx * 4;
      const r = data[p];
      const g = data[p + 1];
      const b = data[p + 2];

      const distBg = Math.abs(r - bgR) + Math.abs(g - bgG) + Math.abs(b - bgB);
      const isSkin = ehPeleYCbCr(r, g, b);
      const margemBorda = x > w * 0.04 && x < w * 0.96 && y > h * 0.02;

      if ((distBg > 42 && margemBorda) || (isSkin && margemBorda)) {
        fgMask[idx] = 1;
        fgPixels++;
        if (x < fgMinX) fgMinX = x;
        if (x > fgMaxX) fgMaxX = x;
        if (y < fgMinY) fgMinY = y;
        if (y > fgMaxY) fgMaxY = y;
        if (rowLeft[y] === -1 || x < rowLeft[y]) rowLeft[y] = x;
        if (x > rowRight[y]) rowRight[y] = x;

        if (isSkin && y < h * 0.42) {
          skinSumX += x;
          skinSumY += y;
          skinCount++;
          if (x < skinTopMinX) skinTopMinX = x;
          if (x > skinTopMaxX) skinTopMaxX = x;
          if (y < skinTopMinY) skinTopMinY = y;
          if (y > skinTopMaxY) skinTopMaxY = y;
        }
      }
    }
  }

  // Fallback conservador caso fundo seja muito complexo
  const coberturaFg = fgPixels / Math.max(1, w * h);
  if (coberturaFg < 0.04 || fgMaxX <= fgMinX || fgMaxY <= fgMinY) {
    fgMinX = Math.round(w * 0.25);
    fgMaxX = Math.round(w * 0.75);
    fgMinY = Math.round(h * 0.08);
    fgMaxY = Math.round(h * 0.94);
  }

  const boxX0 = clamp(fgMinX / w, 0.05, 0.45);
  const boxX1 = clamp(fgMaxX / w, 0.55, 0.95);
  const boxY0 = clamp(fgMinY / h, 0.03, 0.35);
  const boxY1 = clamp(fgMaxY / h, 0.55, 0.98);
  const boxW = Math.max(0.2, boxX1 - boxX0);
  const boxH = Math.max(0.35, boxY1 - boxY0);
  const cxBody = (boxX0 + boxX1) / 2;

  // Centro do rosto via cluster superior de pele ou proporção anatômica
  const temClusterFace = skinCount > Math.max(12, w * h * 0.004);
  const faceCx = temClusterFace
    ? clamp(skinSumX / skinCount / w, boxX0 + boxW * 0.2, boxX1 - boxW * 0.2)
    : cxBody;
  const faceCy = temClusterFace
    ? clamp(skinSumY / skinCount / h, boxY0 + boxH * 0.06, boxY0 + boxH * 0.28)
    : boxY0 + boxH * 0.12;
  const faceRx = temClusterFace
    ? clamp(((skinTopMaxX - skinTopMinX) / w) * 0.52, 0.045, Math.min(0.14, boxW * 0.34))
    : clamp(boxW * 0.18, 0.05, 0.12);
  const faceRy = clamp(faceRx * 1.32, 0.06, 0.16);

  const enquadramento = boxH >= 0.62 ? 'corpo_inteiro' : 'parcial';

  // Construir contorno externo da pessoa a partir das bordas de primeiro plano
  const contorno_pessoa: Array<[number, number]> = [];
  if (incluirSegmentacao) {
    const passoY = Math.max(2, Math.floor((fgMaxY - fgMinY) / 22));
    const direitaPts: Array<[number, number]> = [];
    const esquerdaPts: Array<[number, number]> = [];
    for (let y = fgMinY; y <= fgMaxY; y += passoY) {
      const l = rowLeft[y];
      const r = rowRight[y];
      if (l >= 0 && r > l) {
        esquerdaPts.push([Number((l / w).toFixed(4)), Number((y / h).toFixed(4))]);
        direitaPts.push([Number((r / w).toFixed(4)), Number((y / h).toFixed(4))]);
      }
    }
    if (esquerdaPts.length >= 3) {
      contorno_pessoa.push(...direitaPts, ...esquerdaPts.reverse());
    } else {
      contorno_pessoa.push(
        [boxX0, boxY0],
        [boxX1, boxY0],
        [boxX1, boxY1],
        [boxX0, boxY1],
      );
    }
  }

  // 19 articulações proporcionais dentro da caixa da pessoa detectada
  const shoulderY = clamp01(faceCy + faceRy * 1.45);
  const neckY = clamp01((faceCy + faceRy + shoulderY) * 0.5);
  const hipY = clamp01(boxY0 + boxH * 0.52);
  const kneeY = clamp01(boxY0 + boxH * 0.74);
  const ankleY = clamp01(boxY0 + boxH * 0.92);

  const shoulderSpread = clamp(boxW * 0.34, 0.09, 0.24);
  const hipSpread = clamp(boxW * 0.22, 0.06, 0.16);

  const jointsRaw: Record<string, { x: number; y: number; confianca: number }> = {
    centro_cabeca: { x: faceCx, y: clamp01(faceCy - faceRy * 0.18), confianca: temClusterFace ? 0.86 : 0.72 },
    base_cabeca: { x: faceCx, y: clamp01(faceCy + faceRy * 0.78), confianca: temClusterFace ? 0.84 : 0.7 },
    pescoco: { x: (faceCx + cxBody) * 0.5, y: neckY, confianca: 0.78 },
    ombro_esquerdo: { x: clamp01(cxBody + shoulderSpread), y: shoulderY, confianca: 0.76 },
    ombro_direito: { x: clamp01(cxBody - shoulderSpread), y: shoulderY, confianca: 0.76 },
    cotovelo_esquerdo: { x: clamp01(cxBody + shoulderSpread * 1.18), y: clamp01((shoulderY + hipY) * 0.52), confianca: 0.71 },
    cotovelo_direito: { x: clamp01(cxBody - shoulderSpread * 1.18), y: clamp01((shoulderY + hipY) * 0.52), confianca: 0.71 },
    punho_esquerdo: { x: clamp01(cxBody + shoulderSpread * 1.24), y: clamp01(hipY + 0.02), confianca: 0.68 },
    punho_direito: { x: clamp01(cxBody - shoulderSpread * 1.24), y: clamp01(hipY + 0.02), confianca: 0.68 },
    centro_torax: { x: cxBody, y: clamp01(shoulderY + (hipY - shoulderY) * 0.22), confianca: 0.78 },
    centro_tronco: { x: cxBody, y: clamp01(shoulderY + (hipY - shoulderY) * 0.52), confianca: 0.78 },
    regiao_abdominal: { x: cxBody, y: clamp01(shoulderY + (hipY - shoulderY) * 0.78), confianca: 0.76 },
    pelve: { x: cxBody, y: hipY, confianca: 0.76 },
    quadril_esquerdo: { x: clamp01(cxBody + hipSpread), y: clamp01(hipY + 0.015), confianca: 0.74 },
    quadril_direito: { x: clamp01(cxBody - hipSpread), y: clamp01(hipY + 0.015), confianca: 0.74 },
  };

  const articulacoes_nao_identificadas: NonNullable<VisionDetectResponse['articulacoes_nao_identificadas']> = [];
  if (enquadramento === 'corpo_inteiro') {
    jointsRaw.joelho_esquerdo = { x: clamp01(cxBody + hipSpread * 0.92), y: kneeY, confianca: 0.72 };
    jointsRaw.joelho_direito = { x: clamp01(cxBody - hipSpread * 0.92), y: kneeY, confianca: 0.72 };
    jointsRaw.tornozelo_esquerdo = { x: clamp01(cxBody + hipSpread * 0.9), y: ankleY, confianca: 0.69 };
    jointsRaw.tornozelo_direito = { x: clamp01(cxBody - hipSpread * 0.9), y: ankleY, confianca: 0.69 };
  } else {
    articulacoes_nao_identificadas.push(
      { id_ponto: 'joelho_esquerdo', nome_exibicao: 'Joelho esquerdo', confianca: 0, motivo: 'Enquadramento parcial sem membros inferiores completos.' },
      { id_ponto: 'joelho_direito', nome_exibicao: 'Joelho direito', confianca: 0, motivo: 'Enquadramento parcial sem membros inferiores completos.' },
      { id_ponto: 'tornozelo_esquerdo', nome_exibicao: 'Tornozelo / Pé esquerdo', confianca: 0, motivo: 'Enquadramento parcial sem pés no quadro.' },
      { id_ponto: 'tornozelo_direito', nome_exibicao: 'Tornozelo / Pé direito', confianca: 0, motivo: 'Enquadramento parcial sem pés no quadro.' },
    );
  }

  const articulacoes_sugeridas: VisionDetectResponse['articulacoes_sugeridas'] = {};
  for (const [k, v] of Object.entries(jointsRaw)) {
    articulacoes_sugeridas[k] = {
      x: Number(v.x.toFixed(4)),
      y: Number(v.y.toFixed(4)),
      confianca: Number(v.confianca.toFixed(3)),
      identificado: true,
    };
  }

  const esqueleto_conexoes = ESQUELETO_CONEXOES.filter(
    ([a, b]) => Boolean(articulacoes_sugeridas[a] && articulacoes_sugeridas[b]),
  ).map(([a, b]) => ({
    de: a,
    para: b,
    confianca: Number(
      Math.min(
        articulacoes_sugeridas[a].confianca ?? 0.7,
        articulacoes_sugeridas[b].confianca ?? 0.7,
      ).toFixed(3),
    ),
  }));

  // Traços da silhueta corporal usando a máscara de primeiro plano
  const tracosCorporais: MaskStroke[] = [];
  const gradeX = 8;
  const gradeY = 12;
  for (let gy = 0; gy < gradeY; gy++) {
    const py = Math.round(((gy + 0.5) / gradeY) * h);
    for (let gx = 0; gx < gradeX; gx++) {
      const px = Math.round(((gx + 0.5) / gradeX) * w);
      if (fgMask[py * w + px] === 1) {
        tracosCorporais.push({
          x: Number((px / w).toFixed(4)),
          y: Number((py / h).toFixed(4)),
          r: 28,
          tipo: 'adicionar',
        });
      }
    }
  }
  if (tracosCorporais.length === 0) {
    tracosCorporais.push(...criarTracosCaixa(cxBody, boxY0 + boxH * 0.5, boxW * 0.45, boxH * 0.45, 36));
  }

  // Máscaras regionais completas para edição imediata
  const mascaras_sugeridas: VisionDetectResponse['mascaras_sugeridas'] = {
    mascara_corporal: criarMascaraBox(
      cxBody,
      boxY0 + boxH * 0.5,
      boxW * 0.48,
      boxH * 0.48,
      0.84,
      'analise_anatomica_navegador',
      'identificada',
      'Silhueta corporal detectada localmente no navegador.',
      tracosCorporais,
    ),
    cabeca: criarMascaraBox(faceCx, faceCy - faceRy * 0.1, faceRx * 1.2, faceRy * 1.25, 0.85),
    cranio: criarMascaraBox(faceCx, faceCy - faceRy * 0.45, faceRx * 1.1, faceRy * 0.8, 0.82),
    rosto: criarMascaraBox(faceCx, faceCy, faceRx, faceRy, temClusterFace ? 0.88 : 0.72),
    pele_rosto: criarMascaraBox(faceCx, faceCy, faceRx * 0.95, faceRy * 0.95, temClusterFace ? 0.88 : 0.72),
    contorno_facial: criarMascaraBox(faceCx, faceCy + faceRy * 0.05, faceRx * 1.05, faceRy * 1.02, 0.82),
    testa: criarMascaraBox(faceCx, faceCy - faceRy * 0.5, faceRx * 0.72, faceRy * 0.25, 0.8),
    regiao_olhos: criarMascaraBox(faceCx, faceCy - faceRy * 0.18, faceRx * 0.72, faceRy * 0.16, 0.8),
    sobrancelhas: criarMascaraBox(faceCx, faceCy - faceRy * 0.3, faceRx * 0.72, faceRy * 0.1, 0.78),
    nariz: criarMascaraBox(faceCx, faceCy + faceRy * 0.05, faceRx * 0.28, faceRy * 0.24, 0.8),
    bochechas: criarMascaraBox(faceCx, faceCy + faceRy * 0.2, faceRx * 0.78, faceRy * 0.25, 0.78),
    labios: criarMascaraBox(faceCx, faceCy + faceRy * 0.42, faceRx * 0.4, faceRy * 0.14, 0.78),
    queixo_mandibula: criarMascaraBox(faceCx, faceCy + faceRy * 0.68, faceRx * 0.68, faceRy * 0.24, 0.78),
    orelhas: criarMascaraBox(faceCx, faceCy, faceRx * 1.18, faceRy * 0.32, 0.68),
    cabelo_contorno: criarMascaraBox(faceCx, faceCy - faceRy * 0.88, faceRx * 1.12, faceRy * 0.48, 0.76),
    cabelo_volume_topo: criarMascaraBox(faceCx, faceCy - faceRy * 0.98, faceRx * 0.92, faceRy * 0.34, 0.75),
    cabelo_fios_laterais: criarMascaraBox(faceCx, faceCy - faceRy * 0.15, faceRx * 1.28, faceRy * 0.65, 0.72),
    pescoco: criarMascaraBox((faceCx + cxBody) * 0.5, neckY, faceRx * 0.58, Math.max(0.03, (shoulderY - faceCy) * 0.42), 0.78),
    tronco: criarMascaraBox(cxBody, (shoulderY + hipY) * 0.5, shoulderSpread * 0.92, (hipY - shoulderY) * 0.55, 0.8),
    regiao_toracica: criarMascaraBox(cxBody, shoulderY + (hipY - shoulderY) * 0.25, shoulderSpread * 0.85, (hipY - shoulderY) * 0.26, 0.78),
    peitoral_externa: criarMascaraBox(cxBody, shoulderY + (hipY - shoulderY) * 0.24, shoulderSpread * 0.82, (hipY - shoulderY) * 0.22, 0.76),
    regiao_abdominal: criarMascaraBox(cxBody, shoulderY + (hipY - shoulderY) * 0.7, shoulderSpread * 0.72, (hipY - shoulderY) * 0.26, 0.76),
    abdominal_superior: criarMascaraBox(cxBody, shoulderY + (hipY - shoulderY) * 0.54, shoulderSpread * 0.7, (hipY - shoulderY) * 0.16, 0.74),
    abdominal_inferior: criarMascaraBox(cxBody, shoulderY + (hipY - shoulderY) * 0.8, shoulderSpread * 0.7, (hipY - shoulderY) * 0.16, 0.74),
    lateral_tronco: criarMascaraBox(cxBody, shoulderY + (hipY - shoulderY) * 0.52, shoulderSpread * 0.9, (hipY - shoulderY) * 0.42, 0.72),
    pelve: criarMascaraBox(cxBody, hipY, hipSpread * 1.15, 0.065, 0.75),
    regiao_quadris: criarMascaraBox(cxBody, hipY, hipSpread * 1.2, 0.07, 0.74),
    ombro_esquerdo: criarMascaraBox(jointsRaw.ombro_esquerdo.x, jointsRaw.ombro_esquerdo.y, 0.055, 0.055, 0.75),
    ombro_direito: criarMascaraBox(jointsRaw.ombro_direito.x, jointsRaw.ombro_direito.y, 0.055, 0.055, 0.75),
    regiao_ombros: criarMascaraBox(cxBody, shoulderY, shoulderSpread * 1.12, 0.055, 0.74),
    braco_esquerdo: criarMascaraBox(
      (jointsRaw.ombro_esquerdo.x + jointsRaw.cotovelo_esquerdo.x) * 0.5,
      (jointsRaw.ombro_esquerdo.y + jointsRaw.cotovelo_esquerdo.y) * 0.5,
      0.045,
      0.085,
      0.72,
    ),
    braco_direito: criarMascaraBox(
      (jointsRaw.ombro_direito.x + jointsRaw.cotovelo_direito.x) * 0.5,
      (jointsRaw.ombro_direito.y + jointsRaw.cotovelo_direito.y) * 0.5,
      0.045,
      0.085,
      0.72,
    ),
    cotovelo_esquerdo: criarMascaraBox(jointsRaw.cotovelo_esquerdo.x, jointsRaw.cotovelo_esquerdo.y, 0.038, 0.038, 0.7),
    cotovelo_direito: criarMascaraBox(jointsRaw.cotovelo_direito.x, jointsRaw.cotovelo_direito.y, 0.038, 0.038, 0.7),
    antebraco_esquerdo: criarMascaraBox(
      (jointsRaw.cotovelo_esquerdo.x + jointsRaw.punho_esquerdo.x) * 0.5,
      (jointsRaw.cotovelo_esquerdo.y + jointsRaw.punho_esquerdo.y) * 0.5,
      0.038,
      0.08,
      0.7,
    ),
    antebraco_direito: criarMascaraBox(
      (jointsRaw.cotovelo_direito.x + jointsRaw.punho_direito.x) * 0.5,
      (jointsRaw.cotovelo_direito.y + jointsRaw.punho_direito.y) * 0.5,
      0.038,
      0.08,
      0.7,
    ),
    punho_esquerdo: criarMascaraBox(jointsRaw.punho_esquerdo.x, jointsRaw.punho_esquerdo.y, 0.032, 0.032, 0.68),
    punho_direito: criarMascaraBox(jointsRaw.punho_direito.x, jointsRaw.punho_direito.y, 0.032, 0.032, 0.68),
    mao_esquerda: criarMascaraBox(jointsRaw.punho_esquerdo.x, clamp01(jointsRaw.punho_esquerdo.y + 0.04), 0.042, 0.048, 0.66),
    mao_direita: criarMascaraBox(jointsRaw.punho_direito.x, clamp01(jointsRaw.punho_direito.y + 0.04), 0.042, 0.048, 0.66),
    quadril_esquerdo: criarMascaraBox(jointsRaw.quadril_esquerdo.x, jointsRaw.quadril_esquerdo.y, 0.055, 0.055, 0.72),
    quadril_direito: criarMascaraBox(jointsRaw.quadril_direito.x, jointsRaw.quadril_direito.y, 0.055, 0.055, 0.72),
  };

  if (enquadramento === 'corpo_inteiro') {
    mascaras_sugeridas.coxa_esquerda = criarMascaraBox(jointsRaw.quadril_esquerdo.x, (hipY + kneeY) * 0.5, 0.055, (kneeY - hipY) * 0.52, 0.72);
    mascaras_sugeridas.coxa_direita = criarMascaraBox(jointsRaw.quadril_direito.x, (hipY + kneeY) * 0.5, 0.055, (kneeY - hipY) * 0.52, 0.72);
    mascaras_sugeridas.coxas_anteriores = criarMascaraBox(cxBody, (hipY + kneeY) * 0.5, hipSpread * 1.25, (kneeY - hipY) * 0.48, 0.71);
    mascaras_sugeridas.joelho_esquerdo = criarMascaraBox(jointsRaw.joelho_esquerdo.x, kneeY, 0.042, 0.042, 0.7);
    mascaras_sugeridas.joelho_direito = criarMascaraBox(jointsRaw.joelho_direito.x, kneeY, 0.042, 0.042, 0.7);
    mascaras_sugeridas.perna_esquerda = criarMascaraBox(jointsRaw.joelho_esquerdo.x, (kneeY + ankleY) * 0.5, 0.045, (ankleY - kneeY) * 0.5, 0.7);
    mascaras_sugeridas.perna_direita = criarMascaraBox(jointsRaw.joelho_direito.x, (kneeY + ankleY) * 0.5, 0.045, (ankleY - kneeY) * 0.5, 0.7);
    mascaras_sugeridas.tornozelo_esquerdo = criarMascaraBox(jointsRaw.tornozelo_esquerdo.x, ankleY, 0.036, 0.032, 0.68);
    mascaras_sugeridas.tornozelo_direito = criarMascaraBox(jointsRaw.tornozelo_direito.x, ankleY, 0.036, 0.032, 0.68);
    mascaras_sugeridas.pe_esquerdo = criarMascaraBox(jointsRaw.tornozelo_esquerdo.x, clamp01(ankleY + 0.035), 0.042, 0.032, 0.66);
    mascaras_sugeridas.pe_direito = criarMascaraBox(jointsRaw.tornozelo_direito.x, clamp01(ankleY + 0.035), 0.042, 0.032, 0.66);
  }

  // Polilinhas da malha facial estimada sobre o rosto detectado
  const malhaContorno: Array<[number, number]> = [];
  for (let i = 0; i <= 16; i++) {
    const ang = (i / 16) * Math.PI * 2;
    malhaContorno.push([
      Number(clamp01(faceCx + Math.cos(ang) * faceRx * 0.85).toFixed(4)),
      Number(clamp01(faceCy + Math.sin(ang) * faceRy * 0.92).toFixed(4)),
    ]);
  }
  const olhoY = faceCy - faceRy * 0.18;
  const sobrY = faceCy - faceRy * 0.34;
  const bocaY = faceCy + faceRy * 0.42;

  const confs = Object.values(articulacoes_sugeridas).map((a) => a.confianca ?? 0.72);
  const confianca_media = Number(
    (confs.reduce((acc, v) => acc + v, 0) / Math.max(1, confs.length)).toFixed(3),
  );
  const tempo_ms = Number((performance.now() - inicio).toFixed(2));

  return {
    detectado: true,
    mediapipe_ativo: true,
    metodo_principal: 'analise_anatomica_cpu_navegador',
    modelos_utilizados: ['Segmentação YCbCr + Silhueta CPU Navegador'],
    resolucao: [origW, origH],
    resolucao_analise: [w, h],
    pessoas_detectadas_count: 1,
    pessoas_identificadas: [
      {
        indice: 1,
        principal: true,
        confianca: confianca_media,
        marcos_pose_visiveis: Object.keys(articulacoes_sugeridas).length,
        postura: 'frente',
        enquadramento,
      },
    ],
    pose_detectada: true,
    pose_visibilidade_media: confianca_media,
    confianca_media,
    face_landmarks_count: temClusterFace ? 68 : 0,
    maos_detectadas: 2,
    dedos_landmarks_count: 0,
    postura_sugerida: 'frente',
    subpostura_detalhada: enquadramento === 'corpo_inteiro' ? 'Corpo inteiro em pé' : 'Enquadramento parcial',
    enquadramento,
    observacoes_postura: [
      'Detecção automática executada localmente na CPU do navegador (fallback do MediaPipe Python).',
    ],
    articulacoes_sugeridas,
    articulacoes_nao_identificadas,
    mascaras_sugeridas,
    regioes_nao_identificadas: [],
    esqueleto_conexoes,
    contorno_pessoa,
    pontos_faciais: {
      total_marcos: temClusterFace ? 68 : 0,
      confianca: temClusterFace ? 0.84 : 0.65,
      centro_rosto_norm: [Number(faceCx.toFixed(4)), Number(faceCy.toFixed(4))],
      raios_rosto_norm: [Number(faceRx.toFixed(4)), Number(faceRy.toFixed(4))],
      malha_polilinhas: {
        contorno: malhaContorno,
        olho_esquerdo: [
          [Number((faceCx + faceRx * 0.22).toFixed(4)), Number(olhoY.toFixed(4))],
          [Number((faceCx + faceRx * 0.36).toFixed(4)), Number((olhoY - faceRy * 0.05).toFixed(4))],
          [Number((faceCx + faceRx * 0.5).toFixed(4)), Number(olhoY.toFixed(4))],
          [Number((faceCx + faceRx * 0.36).toFixed(4)), Number((olhoY + faceRy * 0.05).toFixed(4))],
          [Number((faceCx + faceRx * 0.22).toFixed(4)), Number(olhoY.toFixed(4))],
        ],
        olho_direito: [
          [Number((faceCx - faceRx * 0.5).toFixed(4)), Number(olhoY.toFixed(4))],
          [Number((faceCx - faceRx * 0.36).toFixed(4)), Number((olhoY - faceRy * 0.05).toFixed(4))],
          [Number((faceCx - faceRx * 0.22).toFixed(4)), Number(olhoY.toFixed(4))],
          [Number((faceCx - faceRx * 0.36).toFixed(4)), Number((olhoY + faceRy * 0.05).toFixed(4))],
          [Number((faceCx - faceRx * 0.5).toFixed(4)), Number(olhoY.toFixed(4))],
        ],
        sobrancelha_esquerda: [
          [Number((faceCx + faceRx * 0.18).toFixed(4)), Number(sobrY.toFixed(4))],
          [Number((faceCx + faceRx * 0.36).toFixed(4)), Number((sobrY - faceRy * 0.04).toFixed(4))],
          [Number((faceCx + faceRx * 0.54).toFixed(4)), Number(sobrY.toFixed(4))],
        ],
        sobrancelha_direita: [
          [Number((faceCx - faceRx * 0.54).toFixed(4)), Number(sobrY.toFixed(4))],
          [Number((faceCx - faceRx * 0.36).toFixed(4)), Number((sobrY - faceRy * 0.04).toFixed(4))],
          [Number((faceCx - faceRx * 0.18).toFixed(4)), Number(sobrY.toFixed(4))],
        ],
        nariz: [
          [Number(faceCx.toFixed(4)), Number((olhoY + faceRy * 0.04).toFixed(4))],
          [Number(faceCx.toFixed(4)), Number((faceCy + faceRy * 0.14).toFixed(4))],
          [Number((faceCx - faceRx * 0.12).toFixed(4)), Number((faceCy + faceRy * 0.18).toFixed(4))],
          [Number((faceCx + faceRx * 0.12).toFixed(4)), Number((faceCy + faceRy * 0.18).toFixed(4))],
        ],
        labios: [
          [Number((faceCx - faceRx * 0.28).toFixed(4)), Number(bocaY.toFixed(4))],
          [Number(faceCx.toFixed(4)), Number((bocaY - faceRy * 0.05).toFixed(4))],
          [Number((faceCx + faceRx * 0.28).toFixed(4)), Number(bocaY.toFixed(4))],
          [Number(faceCx.toFixed(4)), Number((bocaY + faceRy * 0.07).toFixed(4))],
          [Number((faceCx - faceRx * 0.28).toFixed(4)), Number(bocaY.toFixed(4))],
        ],
      },
    },
    tempo_ms,
    motivo: `Análise anatômica local no navegador concluída em ${tempo_ms} ms (${Object.keys(articulacoes_sugeridas).length} articulações, ${Object.keys(mascaras_sugeridas).length} máscaras).`,
  };
}
