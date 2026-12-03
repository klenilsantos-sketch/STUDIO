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
  },
): { pixelsAlterados: number } {
  const copia = new Uint8ClampedArray(data);
  const lum = rgbToLuminancia(copia, w, h);
  const lumSuave = desfoqueCaixaSeparavel(lum, w, h, 3);
  const fSuav = clamp(params.suavizacaoBilateral, 0, 1);
  const fUnif = clamp(params.uniformizacaoTom, 0, 1);
  const fText = clamp(params.preservacaoTextura, 0.25, 1);
  const fEqLum = clamp(params.equalizacaoIluminacao ?? 0.35, 0, 1);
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

  return { pixelsAlterados: alterados };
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
): { pixelsAlterados: number } {
  const direcao = params.direcaoEtaria || 'rejuvenescimento';
  const lum = rgbToLuminancia(data, w, h);
  const lumSuave = desfoqueCaixaSeparavel(lum, w, h, 1);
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

  for (let i = 0; i < w * h; i++) {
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
    const nitidez = (l - lumSuave[i]) * fDef * 0.65;
    const pesoTotal = pesoMasc * (1 - prot);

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

    const rOut = clampByte(rBase + nitidez * pesoTotal);
    const gOut = clampByte(gBase + nitidez * pesoTotal);
    const bOut = clampByte(bBase + nitidez * pesoTotal);

    if (rOut !== r || gOut !== g || bOut !== b) {
      data[p] = rOut;
      data[p + 1] = gOut;
      data[p + 2] = bOut;
      alterados++;
    }
  }

  return { pixelsAlterados: alterados };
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
): { executado: boolean; pixelsAlterados: number; limitacao?: string } {
  const check = verificarInformacaoSuficienteWeb(data, w, h, maskMap, 6, 3.5);
  if (!check.suficiente) {
    return { executado: false, pixelsAlterados: 0, limitacao: check.motivo };
  }

  const lum = rgbToLuminancia(data, w, h);
  const blur = desfoqueCaixaSeparavel(lum, w, h, 1);
  const fNitidez = clamp(params.nitidezOlhosLabios, 0, 1);
  const fContraste = clamp(params.contrasteMicrodetalhes, 0, 1);
  let alterados = 0;

  for (let i = 0; i < w * h; i++) {
    const prot = protecaoMap[i];
    if (prot >= 0.99) continue;
    const pesoMasc = maskMap[i];
    if (pesoMasc <= 0.05) continue;

    const high = lum[i] - blur[i];
    // Evita amplificar ruído plano (limiar mínimo 2.0 níveis)
    if (Math.abs(high) < 2.0) continue;

    const delta = clamp(high * (0.45 * fNitidez + 0.35 * fContraste) * pesoMasc * (1 - prot), -18, 18);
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

  return { executado: true, pixelsAlterados: alterados };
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
): QualityEvaluationReport {
  const lumOrig = rgbToLuminancia(srcData, w, h);
  const lumFinal = rgbToLuminancia(dstData, w, h);

  let pixelsBloqAlterados = 0;
  let pixelsEditAvaliados = 0;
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

  let lumSumO = 0;
  let lumSumF = 0;
  let lumSqO = 0;
  let lumSqF = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const prot = protecaoMap[idx];
      const edit = editMap[idx];
      if (prot >= 0.99) {
        const p = idx * 4;
        if (srcData[p] !== dstData[p] || srcData[p + 1] !== dstData[p + 1] || srcData[p + 2] !== dstData[p + 2]) {
          pixelsBloqAlterados++;
        }
        continue;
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

  const invariancia = pixelsBloqAlterados === 0;
  const notaBase = (preservPoros * 0.3 + preservIdent * 0.32 + suavTrans * 0.2 + consIlum * 0.18) * 100;
  const pontuacao = Number((invariancia ? notaBase : Math.min(notaBase, 35)).toFixed(1));
  const classificacao =
    !invariancia || pontuacao < 58
      ? 'revisao_recomendada'
      : pontuacao >= 78
        ? 'alta_qualidade_cpu'
        : 'boa_com_ressalvas';

  const obs: string[] = [
    invariancia
      ? 'Áreas bloqueadas permaneceram 100% intactas (0 pixels violados).'
      : `ALERTA: ${pixelsBloqAlterados} pixel(s) bloqueados foram alterados.`,
    `Índice de preservação de poros/textura: ${preservPoros.toFixed(2)}.`,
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
  };
}
