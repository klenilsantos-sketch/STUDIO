import type { QualityEvaluationReport } from '../types/studio';

// Espelho em TypeScript CPU (Canvas ImageData) dos módulos avançados Python em /engine/:
//   - segmentation.py
//   - facial_rejuvenation.py
//   - skin_reconstruction.py
//   - hair_engine.py
//   - detail_reconstruction.py
//   - quality_evaluator.py

function clampByte(v: number): number {
  return Math.max(0, Math.min(255, Math.round(v)));
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function rgbToLuminancia(data: Uint8ClampedArray, w: number, h: number): Float32Array {
  const lum = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const p = i * 4;
    lum[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
  }
  return lum;
}

/** Desfoque separável em caixas (rápido O(W*H) em CPU Web). */
function desfoqueCaixaSeparavel(
  src: Float32Array,
  w: number,
  h: number,
  raio: number,
): Float32Array {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  const r = Math.max(1, Math.min(8, Math.round(raio)));

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let soma = 0;
      let cont = 0;
      const x0 = Math.max(0, x - r);
      const x1 = Math.min(w - 1, x + r);
      for (let kx = x0; kx <= x1; kx++) {
        soma += src[row + kx];
        cont++;
      }
      tmp[row + x] = soma / cont;
    }
  }

  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(h - 1, y + r);
    for (let x = 0; x < w; x++) {
      let soma = 0;
      let cont = 0;
      for (let ky = y0; ky <= y1; ky++) {
        soma += tmp[ky * w + x];
        cont++;
      }
      out[y * w + x] = soma / cont;
    }
  }
  return out;
}

export function gerarMapaPeleYCbCrWeb(
  data: Uint8ClampedArray,
  w: number,
  h: number,
): Float32Array {
  const mapa = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const p = i * 4;
    const r = data[p];
    const g = data[p + 1];
    const b = data[p + 2];
    const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
    const yLum = 0.299 * r + 0.587 * g + 0.114 * b;
    if (yLum > 32 && cb >= 74 && cb <= 132 && cr >= 130 && cr <= 178) {
      const dist = Math.hypot((cb - 103) / 29, (cr - 154) / 24);
      mapa[i] = clamp(1.1 - dist * 0.6, 0.2, 1.0);
    }
  }
  return mapa;
}

export function verificarInformacaoSuficienteWeb(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  maskMap: Float32Array,
  ladoMinimoPx = 6,
  contrasteMinimoStd = 3.5,
): { suficiente: boolean; motivo: string; larguraUtil: number; alturaUtil: number; desvio: number } {
  let minX = w;
  let maxX = -1;
  let minY = h;
  let maxY = -1;
  let soma = 0;
  let soma2 = 0;
  let n = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (maskMap[idx] > 0.2) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        const p = idx * 4;
        const l = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
        soma += l;
        soma2 += l * l;
        n++;
      }
    }
  }

  if (n < 16 || maxX < minX || maxY < minY) {
    return {
      suficiente: false,
      motivo: 'Região mascarada insuficiente ou vazia para reconstrução confiável de detalhes.',
      larguraUtil: 0,
      alturaUtil: 0,
      desvio: 0,
    };
  }

  const larguraUtil = maxX - minX + 1;
  const alturaUtil = maxY - minY + 1;
  const media = soma / n;
  const variancia = Math.max(0, soma2 / n - media * media);
  const desvio = Math.sqrt(variancia);

  if (larguraUtil < ladoMinimoPx || alturaUtil < ladoMinimoPx) {
    return {
      suficiente: false,
      motivo: `Área útil (${larguraUtil}×${alturaUtil} px) abaixo do mínimo (${ladoMinimoPx} px); detalhes não inventados.`,
      larguraUtil,
      alturaUtil,
      desvio,
    };
  }

  if (desvio < contrasteMinimoStd) {
    return {
      suficiente: false,
      motivo: `Contraste local baixo (${desvio.toFixed(2)} < ${contrasteMinimoStd}); sem textura real suficiente.`,
      larguraUtil,
      alturaUtil,
      desvio,
    };
  }

  return { suficiente: true, motivo: 'Informação real suficiente verificada.', larguraUtil, alturaUtil, desvio };
}

export function executarRejuvenescimentoFacialWeb(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  maskMap: Float32Array,
  protecaoMap: Float32Array,
  skinMap: Float32Array,
  params: {
    direcaoEtaria?: string;
    reducaoRugas: number;
    preservacaoPoros: number;
    correcaoManchas: number;
    ajusteContorno: number;
    acentuacaoVincos?: number;
    profundidadeSulco?: number;
  },
): { pixelsAlterados: number } {
  const direcao = params.direcaoEtaria || 'rejuvenescimento';
  if (direcao === 'neutra') {
    return { pixelsAlterados: 0 };
  }

  const lum = rgbToLuminancia(data, w, h);
  const mediaMacro = desfoqueCaixaSeparavel(lum, w, h, Math.max(5, Math.round(Math.min(w, h) * 0.025)));
  const mediaLarga = desfoqueCaixaSeparavel(lum, w, h, Math.max(3, Math.round(Math.min(w, h) * 0.012)));
  const mediaMedia = desfoqueCaixaSeparavel(lum, w, h, 2);

  // Canais RGB suaves para correção de manchas sem apagar estrutura
  const canalR = new Float32Array(w * h);
  const canalG = new Float32Array(w * h);
  const canalB = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    canalR[i] = data[i * 4];
    canalG[i] = data[i * 4 + 1];
    canalB[i] = data[i * 4 + 2];
  }
  const rSuave = desfoqueCaixaSeparavel(canalR, w, h, 3);
  const gSuave = desfoqueCaixaSeparavel(canalG, w, h, 3);
  const bSuave = desfoqueCaixaSeparavel(canalB, w, h, 3);

  const fRugas = clamp(params.reducaoRugas, 0, 1);
  const fPoros = clamp(params.preservacaoPoros, 0.25, 1);
  const fManchas = clamp(params.correcaoManchas, 0, 1);
  const fVincosEnv = clamp(params.acentuacaoVincos ?? 0.32, 0, 0.85);
  const fSulcoEnv = clamp(params.profundidadeSulco ?? 0.28, 0, 0.85);
  let alterados = 0;

  for (let i = 0; i < w * h; i++) {
    const prot = protecaoMap[i];
    if (prot >= 0.99) continue;
    const pesoMasc = maskMap[i];
    if (pesoMasc <= 0.02) continue;

    // Preserva áreas de muito alto contraste local (cílios, pupilas, bordas nítidas de lábios)
    const p = i * 4;
    const altaFreq = lum[i] - mediaMedia[i];
    const mediaFreq = mediaMedia[i] - mediaLarga[i];
    const sulcoNegativo = Math.max(0, mediaLarga[i] - lum[i]);
    const sombraMacro = Math.max(0, mediaMacro[i] - mediaLarga[i]);
    const ehBordaForte = Math.abs(altaFreq) > 26;
    const pesoPele = Math.max(0.25, skinMap[i]);
    const peso = pesoMasc * (1 - prot) * pesoPele * (ehBordaForte ? 0.15 : 1.0);
    if (peso <= 0.01) continue;

    let rNovo: number;
    let gNovo: number;
    let bNovo: number;

    if (direcao === 'envelhecimento') {
      const escurecSulco = Math.min(18, sulcoNegativo * fSulcoEnv * 0.55) * peso;
      const realceMedia = mediaFreq * fVincosEnv * 0.18 * peso;
      const realcePoro = altaFreq * fVincosEnv * 0.38 * peso;
      rNovo = data[p] - escurecSulco * 0.95 + realceMedia + realcePoro;
      gNovo = data[p + 1] - escurecSulco + realceMedia + realcePoro;
      bNovo = data[p + 2] - escurecSulco * 1.05 + realceMedia + realcePoro;
    } else {
      // Atenuação de sulcos e macro-sombras mantendo microporos de alta frequência
      const ganhoSulco = Math.min(28, sulcoNegativo * fRugas * 0.65) * peso;
      const alivioMacro = Math.min(10, sombraMacro * fManchas * 0.35) * peso;
      const misturaTom = fManchas * 0.42 * peso;
      const detalhePoros = altaFreq * (fPoros - 1.0) * 0.25 * peso;
      rNovo = data[p] * (1 - misturaTom) + rSuave[i] * misturaTom + ganhoSulco + alivioMacro + detalhePoros;
      gNovo = data[p + 1] * (1 - misturaTom) + gSuave[i] * misturaTom + ganhoSulco + alivioMacro + detalhePoros;
      bNovo = data[p + 2] * (1 - misturaTom) + bSuave[i] * misturaTom + ganhoSulco + alivioMacro + detalhePoros;
    }

    const rOut = clampByte(rNovo);
    const gOut = clampByte(gNovo);
    const bOut = clampByte(bNovo);

    if (rOut !== data[p] || gOut !== data[p + 1] || bOut !== data[p + 2]) {
      data[p] = rOut;
      data[p + 1] = gOut;
      data[p + 2] = bOut;
      alterados++;
    }
  }

  // Elevação suave de contorno facial quando solicitada (rejuvenescimento eleva; envelhecimento relaxa sutilmente)
  const fLift = clamp(params.ajusteContorno, 0, 0.5);
  if (fLift > 0.05) {
    const copia = new Uint8ClampedArray(data);
    const sinal = direcao === 'envelhecimento' ? -0.45 : 1.0;
    const deslocPx = clamp(h * 0.004 * fLift, 0.4, 2.5) * sinal;
    for (let y = 1; y < h - 1; y++) {
      const sy = clamp(Math.round(y + deslocPx), 0, h - 1);
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const prot = protecaoMap[idx];
        const pesoMasc = maskMap[idx];
        if (prot >= 0.99 || pesoMasc <= 0.15) continue;
        const alpha = pesoMasc * (1 - prot) * fLift * 0.45;
        const p = idx * 4;
        const ps = (sy * w + x) * 4;
        data[p] = clampByte(copia[p] * (1 - alpha) + copia[ps] * alpha);
        data[p + 1] = clampByte(copia[p + 1] * (1 - alpha) + copia[ps + 1] * alpha);
        data[p + 2] = clampByte(copia[p + 2] * (1 - alpha) + copia[ps + 2] * alpha);
      }
    }
  }

  return { pixelsAlterados: alterados };
}

export function executarReconstrucaoPeleWeb(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  maskMap: Float32Array,
  protecaoMap: Float32Array,
  skinMap: Float32Array,
  params: {
    uniformizacaoTom: number;
    suavizacaoBilateral: number;
    preservacaoTextura: number;
    equalizacaoIluminacao?: number;
    harmonizacaoMacroTom?: number;
  },
  mapaFacial?: Float32Array | null,
): { pixelsAlterados: number; harmonizacaoMacroPx: number; porosPreservados: boolean } {
  const copia = new Uint8ClampedArray(data);
  const lum = rgbToLuminancia(copia, w, h);
  const lumSuave = desfoqueCaixaSeparavel(lum, w, h, 3);
  const fSuav = clamp(params.suavizacaoBilateral, 0, 1);
  const fUnif = clamp(params.uniformizacaoTom, 0, 1);
  const fText = clamp(params.preservacaoTextura, 0.25, 1);
  const fEqLum = clamp(params.equalizacaoIluminacao ?? 0.35, 0, 1);
  const fMacro = clamp(params.harmonizacaoMacroTom ?? 0.45, 0, 1);
  const sigmaCor = 24.0;
  let alterados = 0;

  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const prot = protecaoMap[idx];
      if (prot >= 0.99) continue;
      const pesoMasc = maskMap[idx];
      if (pesoMasc <= 0.02 || skinMap[idx] <= 0.15) continue;

      const p = idx * 4;
      const r0 = copia[p];
      const g0 = copia[p + 1];
      const b0 = copia[p + 2];

      let somaR = 0;
      let somaG = 0;
      let somaB = 0;
      let somaW = 0;

      for (let ky = -1; ky <= 1; ky++) {
        for (let kx = -1; kx <= 1; kx++) {
          const pn = ((y + ky) * w + (x + kx)) * 4;
          const dr = copia[pn] - r0;
          const dg = copia[pn + 1] - g0;
          const db = copia[pn + 2] - b0;
          const dist2 = dr * dr + dg * dg + db * db;
          const pesoCor = Math.exp(-dist2 / (2 * sigmaCor * sigmaCor * 3));
          somaR += copia[pn] * pesoCor;
          somaG += copia[pn + 1] * pesoCor;
          somaB += copia[pn + 2] * pesoCor;
          somaW += pesoCor;
        }
      }

      const bR = somaR / somaW;
      const bG = somaG / somaW;
      const bB = somaB / somaW;

      // Mantém componente fino dos poros e equaliza sutilmente iluminação local rosto/corpo
      const fatorBorda = pesoMasc < 0.65 ? (pesoMasc / 0.65) * (pesoMasc / 0.65) * (3 - 2 * (pesoMasc / 0.65)) : 1.0;
      const alpha = pesoMasc * (1 - prot) * skinMap[idx] * fSuav * (1.15 - 0.55 * fText) * fatorBorda;
      const mistUnif = alpha * (0.6 + 0.4 * fUnif);
      const deltaEq = (lumSuave[idx] - lum[idx]) * fEqLum * 0.28 * pesoMasc * (1 - prot) * skinMap[idx] * fatorBorda;

      const rOut = clampByte(r0 * (1 - mistUnif) + bR * mistUnif + deltaEq);
      const gOut = clampByte(g0 * (1 - mistUnif) + bG * mistUnif + deltaEq);
      const bOut = clampByte(b0 * (1 - mistUnif) + bB * mistUnif + deltaEq);

      if (rOut !== data[p] || gOut !== data[p + 1] || bOut !== data[p + 2]) {
        data[p] = rOut;
        data[p + 1] = gOut;
        data[p + 2] = bOut;
        alterados++;
      }
    }
  }

  // Etapa 4: Harmonização macro de iluminação e subtom rosto↔pescoço↔corpo em YCbCr
  // Altera apenas componentes de baixa frequência mantendo microporos intactos
  let harmonizacaoMacroPx = 0;
  if (fMacro > 0.03) {
    const n = w * h;
    const yCan = new Float32Array(n);
    const cbCan = new Float32Array(n);
    const crCan = new Float32Array(n);
    let somaRefY = 0;
    let somaRefCb = 0;
    let somaRefCr = 0;
    let contRef = 0;
    let somaGerY = 0;
    let somaGerCb = 0;
    let somaGerCr = 0;
    let contGer = 0;

    for (let i = 0; i < n; i++) {
      const p = i * 4;
      const r = data[p];
      const g = data[p + 1];
      const b = data[p + 2];
      const yv = 0.299 * r + 0.587 * g + 0.114 * b;
      const cbv = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const crv = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
      yCan[i] = yv;
      cbCan[i] = cbv;
      crCan[i] = crv;
      if (protecaoMap[i] < 0.99 && maskMap[i] > 0.15 && skinMap[i] > 0.25) {
        somaGerY += yv;
        somaGerCb += cbv;
        somaGerCr += crv;
        contGer++;
        if (mapaFacial && mapaFacial[i] > 0.25) {
          somaRefY += yv;
          somaRefCb += cbv;
          somaRefCr += crv;
          contRef++;
        }
      }
    }

    if (contGer >= 16) {
      const alvoY = contRef >= 12 ? somaRefY / contRef : somaGerY / contGer;
      const alvoCb = contRef >= 12 ? somaRefCb / contRef : somaGerCb / contGer;
      const alvoCr = contRef >= 12 ? somaRefCr / contRef : somaGerCr / contGer;
      const raioMacro = clamp(Math.round(Math.min(w, h) * 0.03), 3, 8);
      const macroY = desfoqueCaixaSeparavel(yCan, w, h, raioMacro);
      const macroCb = desfoqueCaixaSeparavel(cbCan, w, h, raioMacro);
      const macroCr = desfoqueCaixaSeparavel(crCan, w, h, raioMacro);

      for (let i = 0; i < n; i++) {
        const prot = protecaoMap[i];
        if (prot >= 0.99) continue;
        const wAt = maskMap[i] * skinMap[i];
        if (wAt <= 0.05) continue;

        const fatorRegiao = mapaFacial && mapaFacial[i] > 0.2 ? 0.55 : 1.0;
        const ganho = fMacro * 0.48 * wAt * (1 - prot) * fatorRegiao;
        const dY = clamp((alvoY - macroY[i]) * ganho, -16, 16);
        const dCb = clamp((alvoCb - macroCb[i]) * ganho * 0.72, -10, 10);
        const dCr = clamp((alvoCr - macroCr[i]) * ganho * 0.72, -10, 10);

        const yNovo = clamp(yCan[i] + dY, 0, 255);
        const cbNovo = clamp(cbCan[i] + dCb, 16, 240);
        const crNovo = clamp(crCan[i] + dCr, 16, 240);

        const rOut = clampByte(yNovo + 1.402 * (crNovo - 128));
        const gOut = clampByte(yNovo - 0.344136 * (cbNovo - 128) - 0.714136 * (crNovo - 128));
        const bOut = clampByte(yNovo + 1.772 * (cbNovo - 128));

        const p = i * 4;
        if (rOut !== data[p] || gOut !== data[p + 1] || bOut !== data[p + 2]) {
          data[p] = rOut;
          data[p + 1] = gOut;
          data[p + 2] = bOut;
          harmonizacaoMacroPx++;
          alterados++;
        }
      }
    }
  }

  return {
    pixelsAlterados: alterados,
    harmonizacaoMacroPx,
    porosPreservados: fText >= 0.6,
  };
}

export function executarMotorCabeloWeb(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  maskMap: Float32Array,
  protecaoMap: Float32Array,
  params: {
    direcaoEtaria?: string;
    intensidadeCor: number;
    reducaoFiosBrancos: number;
    prateamentoProgressivo?: number;
    definicaoFios: number;
  },
): { pixelsAlterados: number; coerenciaDirecionalMedia: number; anguloDominanteGraus: number } {
  const direcao = params.direcaoEtaria || 'rejuvenescimento';
  const lum = rgbToLuminancia(data, w, h);
  const fCor = clamp(params.intensidadeCor, 0, 1);
  const fBrancos = clamp(params.reducaoFiosBrancos, 0, 1);
  const fPrata = clamp(params.prateamentoProgressivo ?? 0, 0, 0.85);
  const fDef = clamp(params.definicaoFios, 0, 1);
  let alterados = 0;

  // Estima o tom pigmentado predominante dos fios escuros/médios dentro da máscara de cabelo
  let somaR = 0;
  let somaG = 0;
  let somaB = 0;
  let contPig = 0;
  for (let i = 0; i < w * h; i++) {
    if (maskMap[i] > 0.25 && lum[i] > 20 && lum[i] < 135) {
      const p = i * 4;
      somaR += data[p];
      somaG += data[p + 1];
      somaB += data[p + 2];
      contPig++;
    }
  }
  const alvoR = contPig > 12 ? somaR / contPig : 58;
  const alvoG = contPig > 12 ? somaG / contPig : 42;
  const alvoB = contPig > 12 ? somaB / contPig : 32;

  // Etapa 4: Tensor de estrutura 2D para orientação dos fios, coerência e realce direcional
  const n = w * h;
  const jxxRaw = new Float32Array(n);
  const jyyRaw = new Float32Array(n);
  const jxyRaw = new Float32Array(n);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const gx = 0.5 * (lum[idx + 1] - lum[idx - 1]);
      const gy = 0.5 * (lum[idx + w] - lum[idx - w]);
      jxxRaw[idx] = gx * gx;
      jyyRaw[idx] = gy * gy;
      jxyRaw[idx] = gx * gy;
    }
  }
  const jxx = desfoqueCaixaSeparavel(jxxRaw, w, h, 2);
  const jyy = desfoqueCaixaSeparavel(jyyRaw, w, h, 2);
  const jxy = desfoqueCaixaSeparavel(jxyRaw, w, h, 2);

  let somaCoerencia = 0;
  let contCoerencia = 0;
  let somaCos2 = 0;
  let somaSin2 = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const prot = protecaoMap[i];
      if (prot >= 0.99) continue;
      const pesoMasc = maskMap[i];
      if (pesoMasc <= 0.02) continue;

      const p = i * 4;
      const r = data[p];
      const g = data[p + 1];
      const b = data[p + 2];
      const saturacao = Math.max(r, g, b) - Math.min(r, g, b);
      const l = lum[i];

      const brilhoEspecular = clamp((l - 195) / 60, 0, 1);
      const pesoTotal = pesoMasc * (1 - prot);

      // Cálculo de orientação tangente do fio via autovetor menor do tensor de estrutura
      const xx = jxx[i];
      const yy = jyy[i];
      const xy = jxy[i];
      const tr = xx + yy;
      const diff = xx - yy;
      const disc = Math.sqrt(diff * diff + 4 * xy * xy);
      const coerencia = tr > 1e-3 ? clamp(disc / (tr + 1e-3), 0, 1) : 0;
      const anguloGrad = 0.5 * Math.atan2(2 * xy, diff);
      const anguloTang = anguloGrad + Math.PI / 2;
      const tx = Math.cos(anguloTang);
      const ty = Math.sin(anguloTang);
      const nx = -ty;
      const ny = tx;

      if (pesoMasc > 0.25) {
        somaCoerencia += coerencia;
        contCoerencia++;
        somaCos2 += coerencia * Math.cos(2 * anguloTang);
        somaSin2 += coerencia * Math.sin(2 * anguloTang);
      }

      // Realce transversal aos fios (nitidez) + preenchimento sutil ao longo da tangente
      const xA = clamp(Math.round(x + tx), 0, w - 1);
      const yA = clamp(Math.round(y + ty), 0, h - 1);
      const xB = clamp(Math.round(x - tx), 0, w - 1);
      const yB = clamp(Math.round(y - ty), 0, h - 1);
      const mediaLongo = 0.5 * (lum[yA * w + xA] + lum[yB * w + xB]);

      const xN1 = clamp(Math.round(x + nx), 0, w - 1);
      const yN1 = clamp(Math.round(y + ny), 0, h - 1);
      const xN2 = clamp(Math.round(x - nx), 0, w - 1);
      const yN2 = clamp(Math.round(y - ny), 0, h - 1);
      const mediaTransv = 0.5 * (lum[yN1 * w + xN1] + lum[yN2 * w + xN2]);

      const realceTransv = (l - mediaTransv) * fDef * (0.45 + 0.55 * coerencia) * (1 - brilhoEspecular * 0.7);
      const continuidadeLongo = (mediaLongo - l) * fDef * 0.16 * coerencia * (1 - brilhoEspecular * 0.8);
      const deltaDir = clamp(realceTransv + continuidadeLongo, -16, 16) * pesoTotal;

      let rBase = r;
      let gBase = g;
      let bBase = b;

      if (direcao === 'envelhecimento' && fPrata > 0.02) {
        const mixPrata = clamp(fPrata * (1 - brilhoEspecular * 0.65) * pesoTotal, 0, 0.78);
        const lumaGris = clamp(l * (1 + 0.32 * fPrata) + 18 * fPrata, 0, 232);
        rBase = r * (1 - mixPrata) + lumaGris * mixPrata;
        gBase = g * (1 - mixPrata) + lumaGris * mixPrata;
        bBase = b * (1 - mixPrata) + lumaGris * 0.99 * mixPrata;
      } else {
        const ehFioBranco = saturacao < 28 && l > 125 && l < 235;
        const pesoPigmento = ehFioBranco
          ? fBrancos * (1 - brilhoEspecular * 0.8)
          : fCor * 0.35 * (1 - brilhoEspecular * 0.7);
        const mix = clamp(pesoPigmento * pesoTotal, 0, 0.85);
        rBase = r * (1 - mix) + alvoR * mix;
        gBase = g * (1 - mix) + alvoG * mix;
        bBase = b * (1 - mix) + alvoB * mix;
      }

      const rOut = clampByte(rBase + deltaDir);
      const gOut = clampByte(gBase + deltaDir);
      const bOut = clampByte(bBase + deltaDir);

      if (rOut !== r || gOut !== g || bOut !== b) {
        data[p] = rOut;
        data[p + 1] = gOut;
        data[p + 2] = bOut;
        alterados++;
      }
    }
  }

  const coerenciaMedia = contCoerencia > 0 ? somaCoerencia / contCoerencia : 0;
  let anguloDom = 0;
  if (Math.abs(somaCos2) + Math.abs(somaSin2) > 1e-6) {
    anguloDom = (0.5 * Math.atan2(somaSin2, somaCos2) * 180) / Math.PI;
    if (anguloDom < 0) anguloDom += 180;
  }

  return {
    pixelsAlterados: alterados,
    coerenciaDirecionalMedia: Number(coerenciaMedia.toFixed(4)),
    anguloDominanteGraus: Number(anguloDom.toFixed(2)),
  };
}

export function executarReconstrucaoDetalhesWeb(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  maskMap: Float32Array,
  protecaoMap: Float32Array,
  params: {
    nitidezOlhosLabios: number;
    contrasteMicrodetalhes: number;
  },
): { executado: boolean; pixelsAlterados: number; escalasAplicadas: string[]; limitacao?: string } {
  const check = verificarInformacaoSuficienteWeb(data, w, h, maskMap, 6, 3.5);
  if (!check.suficiente) {
    return {
      executado: false,
      pixelsAlterados: 0,
      escalasAplicadas: [],
      limitacao: check.motivo,
    };
  }

  // Etapa 4: Decomposição multiescala conservadora (fina 1px + média 2px) com coring anti-ruído
  const lum = rgbToLuminancia(data, w, h);
  const blurFino = desfoqueCaixaSeparavel(lum, w, h, 1);
  const blurMedio = desfoqueCaixaSeparavel(lum, w, h, 2);
  const fNitidez = clamp(params.nitidezOlhosLabios, 0, 1);
  const fContraste = clamp(params.contrasteMicrodetalhes, 0, 1);
  let alterados = 0;

  for (let i = 0; i < w * h; i++) {
    const prot = protecaoMap[i];
    if (prot >= 0.99) continue;
    const pesoMasc = maskMap[i];
    if (pesoMasc <= 0.05) continue;

    const bandaFina = lum[i] - blurFino[i];
    const bandaMedia = blurFino[i] - blurMedio[i];

    // Coring: evita amplificar ruído plano em micro-bordas ou contraste médio
    const contribFina = Math.abs(bandaFina) >= 2.0 ? bandaFina * (0.45 * fNitidez + 0.25 * fContraste) : 0;
    const contribMedia = Math.abs(bandaMedia) >= 3.0 ? bandaMedia * (0.25 * fContraste) : 0;
    if (contribFina === 0 && contribMedia === 0) continue;

    const transicaoBorda = pesoMasc < 0.65 ? (pesoMasc / 0.65) : 1.0;
    const delta = clamp((contribFina + contribMedia) * pesoMasc * transicaoBorda * (1 - prot), -18, 18);
    const p = i * 4;
    const rOut = clampByte(data[p] + delta);
    const gOut = clampByte(data[p + 1] + delta);
    const bOut = clampByte(data[p + 2] + delta);
    if (rOut !== data[p] || gOut !== data[p + 1] || bOut !== data[p + 2]) {
      data[p] = rOut;
      data[p + 1] = gOut;
      data[p + 2] = bOut;
      alterados++;
    }
  }

  return {
    executado: true,
    pixelsAlterados: alterados,
    escalasAplicadas: ['fina_3x3_microbordas', 'media_5x5_contraste_local'],
  };
}

export function avaliarQualidadeWeb(
  srcData: Uint8ClampedArray,
  dstData: Uint8ClampedArray,
  w: number,
  h: number,
  editMap: Float32Array,
  protecaoMap: Float32Array,
  tempoMs: number,
  memoriaKb: number,
  contextoExtra?: {
    confiancaDeteccao?: number;
    origemDeteccao?: string;
    campoDx?: Float32Array | null;
    campoDy?: Float32Array | null;
    articulacoesAtivas?: number;
    articulacoesIdentificadas?: number;
  },
): QualityEvaluationReport {
  const lumOrig = rgbToLuminancia(srcData, w, h);
  const lumFinal = rgbToLuminancia(dstData, w, h);

  let pixelsBloqAlterados = 0;
  let pixelsEditAvaliados = 0;
  let vazamentoForaMascaraPx = 0;
  let lapO = 0;
  let lapF = 0;
  let contTex = 0;

  let sx = 0;
  let sy = 0;
  let sx2 = 0;
  let sy2 = 0;
  let sxy = 0;
  let contIdent = 0;

  let gradBorda = 0;
  let contBorda = 0;
  let gradInt = 0;
  let contInt = 0;
  let saltoContorno = 0;
  let contContorno = 0;

  let lumSumO = 0;
  let lumSumF = 0;
  let lumSqO = 0;
  let lumSqF = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const prot = protecaoMap[idx];
      const edit = editMap[idx];
      const p = idx * 4;
      const mudou =
        srcData[p] !== dstData[p] || srcData[p + 1] !== dstData[p + 1] || srcData[p + 2] !== dstData[p + 2];

      if (prot >= 0.99) {
        if (mudou) pixelsBloqAlterados++;
        continue;
      }
      if (edit <= 0.015) {
        if (mudou) vazamentoForaMascaraPx++;
      }
      if (edit > 0.05) pixelsEditAvaliados++;

      if (x >= 1 && x < w - 1 && y >= 1 && y < h - 1 && edit > 0.15) {
        const lo = lumOrig[idx];
        const lf = lumFinal[idx];
        lapO += Math.abs(4 * lo - lumOrig[idx - 1] - lumOrig[idx + 1] - lumOrig[idx - w] - lumOrig[idx + w]);
        lapF += Math.abs(4 * lf - lumFinal[idx - 1] - lumFinal[idx + 1] - lumFinal[idx - w] - lumFinal[idx + w]);
        contTex++;

        sx += lo;
        sy += lf;
        sx2 += lo * lo;
        sy2 += lf * lf;
        sxy += lo * lf;
        contIdent++;

        lumSumO += lo;
        lumSumF += lf;
        lumSqO += lo * lo;
        lumSqF += lf * lf;

        const gF = 0.5 * (Math.abs(lf - lumFinal[idx - 1]) + Math.abs(lf - lumFinal[idx - w]));
        if (edit < 0.6) {
          gradBorda += gF;
          contBorda++;
          const gO = 0.5 * (Math.abs(lo - lumOrig[idx - 1]) + Math.abs(lo - lumOrig[idx - w]));
          saltoContorno += Math.abs(gF - gO);
          contContorno++;
        } else {
          gradInt += gF;
          contInt++;
        }
      }
    }
  }

  let preservPoros = contTex > 0 && lapO > 1e-3 ? lapF / lapO : 0.9;
  preservPoros = preservPoros <= 1 ? clamp(preservPoros, 0, 1) : clamp(1 - (preservPoros - 1.15) * 0.65, 0.25, 1);

  let preservIdent = 1.0;
  if (contIdent >= 4) {
    const mo = sx / contIdent;
    const mf = sy / contIdent;
    const vo = Math.max(0, sx2 / contIdent - mo * mo);
    const vf = Math.max(0, sy2 / contIdent - mf * mf);
    const cov = sxy / contIdent - mo * mf;
    const den = Math.sqrt(vo * vf);
    preservIdent = den > 1e-4 ? clamp(0.5 + 0.5 * (cov / den), 0, 1) : clamp(1 - Math.abs(mo - mf) / 128, 0, 1);
  }

  let suavTrans = 1.0;
  if (contBorda > 0 && contInt > 0) {
    const gb = gradBorda / contBorda;
    const gi = Math.max(1, gradInt / contInt);
    const salto = Math.max(0, (gb - gi) / (gi + 12));
    suavTrans = clamp(1 - salto * 0.75, 0, 1);
  }

  const continuidadeContornos =
    contContorno > 0 ? clamp(1 - (saltoContorno / contContorno) / 32, 0.2, 1) : suavTrans;

  let consIlum = 1.0;
  if (contIdent >= 4) {
    const mo = lumSumO / contIdent;
    const mf = lumSumF / contIdent;
    const vo = Math.sqrt(Math.max(0, lumSqO / contIdent - mo * mo));
    const vf = Math.sqrt(Math.max(0, lumSqF / contIdent - mf * mf));
    const dDelta = Math.abs(vf - vo) / Math.max(12, vo + 12);
    const shift = Math.abs(mf - mo) / 140;
    consIlum = clamp(1 - 0.55 * dDelta - 0.45 * shift, 0, 1);
  }

  // Etapa 5: Cálculo real de dobras de malha (Jacobiano negativo) quando campo de deslocamento existe
  let dobrasJacobiano = 0;
  let jacobianoMin = 1.0;
  const campoDx = contextoExtra?.campoDx;
  const campoDy = contextoExtra?.campoDy;
  if (campoDx && campoDy && campoDx.length === w * h && campoDy.length === w * h) {
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = y * w + x;
        if (protecaoMap[idx] >= 0.99 || editMap[idx] <= 0.05) continue;
        const dux = 1.0 + 0.5 * (campoDx[idx + 1] - campoDx[idx - 1]);
        const duy = 0.5 * (campoDx[idx + w] - campoDx[idx - w]);
        const dvx = 0.5 * (campoDy[idx + 1] - campoDy[idx - 1]);
        const dvy = 1.0 + 0.5 * (campoDy[idx + w] - campoDy[idx - w]);
        const det = dux * dvy - duy * dvx;
        if (det < jacobianoMin) jacobianoMin = det;
        if (det <= 0) dobrasJacobiano++;
      }
    }
  }

  const nTotal = Math.max(1, w * h);
  const taxaVazamento = vazamentoForaMascaraPx / nTotal;
  const taxaDobras = dobrasJacobiano / Math.max(1, pixelsEditAvaliados);
  const notaMalha = Number(clamp((1 - taxaDobras * 18) * 100, 0, 100).toFixed(1));

  const artTotal = Math.max(1, contextoExtra?.articulacoesAtivas ?? 0);
  const artIdent = contextoExtra?.articulacoesIdentificadas ?? artTotal;
  const consistenciaArticular = Number(clamp(artTotal > 0 ? artIdent / artTotal : 0.85, 0.35, 1).toFixed(4));

  // 4 dimensões independentes (0..100)
  const dimDeteccao = Number(
    clamp((contextoExtra?.confiancaDeteccao ?? (pixelsEditAvaliados > 0 ? 0.72 : 0.45)) * 100, 0, 100).toFixed(1),
  );
  const dimSegmentacao = Number(
    clamp((suavTrans * 0.45 + continuidadeContornos * 0.35 + (1 - Math.min(1, taxaVazamento * 25)) * 0.2) * 100, 0, 100).toFixed(1),
  );
  const dimTransformacao = Number(
    clamp((preservPoros * 0.38 + consIlum * 0.32 + (notaMalha / 100) * 0.3) * 100, 0, 100).toFixed(1),
  );
  const dimIdentidade = Number(
    clamp((preservIdent * 0.7 + consistenciaArticular * 0.3) * 100, 0, 100).toFixed(1),
  );

  const invariancia = pixelsBloqAlterados === 0;
  const notaBase = (dimDeteccao * 0.16 + dimSegmentacao * 0.26 + dimTransformacao * 0.3 + dimIdentidade * 0.28);
  const pontuacao = Number((invariancia ? notaBase : Math.min(notaBase, 35)).toFixed(1));

  const motivosAlerta: string[] = [];
  if (!invariancia) {
    motivosAlerta.push(`Violação de proteção: ${pixelsBloqAlterados} px bloqueado(s) alterado(s).`);
  }
  if (dobrasJacobiano > Math.max(8, Math.round(pixelsEditAvaliados * 0.004))) {
    motivosAlerta.push(`Dobras na malha geométrica (Jacobiano <= 0 em ${dobrasJacobiano} px).`);
  }
  if (dimDeteccao < 50) {
    motivosAlerta.push(`Confiança de detecção baixa (${dimDeteccao}/100).`);
  }
  if (dimSegmentacao < 58) {
    motivosAlerta.push(`Qualidade de segmentação / bordas baixa (${dimSegmentacao}/100).`);
  }
  if (dimIdentidade < 60) {
    motivosAlerta.push(`Risco à preservação de identidade estrutural (${dimIdentidade}/100).`);
  }
  if (pontuacao < 62 && motivosAlerta.length === 0) {
    motivosAlerta.push(`Pontuação objetiva geral abaixo do limiar ideal (${pontuacao}/100).`);
  }

  const alertaQualidadeBaixa = motivosAlerta.length > 0;
  const classificacao =
    !invariancia || alertaQualidadeBaixa || pontuacao < 58
      ? 'revisao_recomendada'
      : pontuacao >= 78
        ? 'alta_qualidade_cpu'
        : 'boa_com_ressalvas';

  const obs: string[] = [
    invariancia
      ? 'Áreas bloqueadas permaneceram 100% intactas (0 pixels violados).'
      : `ALERTA: ${pixelsBloqAlterados} pixel(s) bloqueados foram alterados.`,
    `Dimensões: Detecção ${dimDeteccao} · Segmentação ${dimSegmentacao} · Transformação ${dimTransformacao} · Identidade ${dimIdentidade}.`,
    `Integridade da malha (Jacobiano): ${dobrasJacobiano} dobra(s), J_min=${jacobianoMin.toFixed(3)}, vazamento fora máscara=${vazamentoForaMascaraPx} px.`,
  ];

  return {
    pontuacao_geral: pontuacao,
    classificacao,
    preservacao_textura_poros: Number(preservPoros.toFixed(4)),
    preservacao_identidade_estrutural: Number(preservIdent.toFixed(4)),
    suavidade_transicoes: Number(suavTrans.toFixed(4)),
    consistencia_iluminacao: Number(consIlum.toFixed(4)),
    pixels_bloqueados_alterados: pixelsBloqAlterados,
    invariancia_areas_bloqueadas: invariancia,
    pixels_editados_avaliados: pixelsEditAvaliados,
    tempo_ms: Number(tempoMs.toFixed(2)),
    pico_memoria_kb: memoriaKb,
    observacoes_honestas: obs,
    pontuacao_dimensoes: {
      confianca_deteccao: dimDeteccao,
      qualidade_segmentacao: dimSegmentacao,
      qualidade_transformacao: dimTransformacao,
      preservacao_identidade: dimIdentidade,
      origem_deteccao: contextoExtra?.origemDeteccao || 'mascaras_manuais_e_heuristica_web',
    },
    integridade_malha: {
      dobras_jacobiano_negativo: dobrasJacobiano,
      jacobiano_minimo: Number(jacobianoMin.toFixed(4)),
      integridade_malha_nota: notaMalha,
      continuidade_contornos: Number(continuidadeContornos.toFixed(4)),
      consistencia_articular: consistenciaArticular,
      vazamento_fora_mascara_px: vazamentoForaMascaraPx,
      metodo_jacobiano: campoDx && campoDy ? 'campo_deslocamento_cpu_2d' : 'sem_deformacao_corporal',
    },
    alerta_qualidade_baixa: alertaQualidadeBaixa,
    motivos_alerta_qualidade: motivosAlerta,
  };
}
