import type {
  AgeProfile,
  BodySelectionResult,
  CpuProfileConfig,
  EngineModuleConfig,
  ErrorReport,
  JointPointState,
  MaskRegionState,
  TechnicalReport,
  VisionDetectResponse,
} from '../types/studio';
import {
  avaliarQualidadeWeb,
  executarMotorCabeloWeb,
  executarReconstrucaoDetalhesWeb,
  executarReconstrucaoPeleWeb,
  executarRejuvenescimentoFacialWeb,
  gerarMapaPeleYCbCrWeb,
} from './advancedCpuModules';

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function aplicarRestricoesSeguranca(
  fatorX: number,
  fatorY: number,
  deslocY: number,
  limiteDeformacao: number,
  intensidadeGlobal: number,
): { escalaX: number; escalaY: number; deslocY: number; avisos: string[] } {
  const avisos: string[] = [];
  const teto = clamp(limiteDeformacao, 0.02, 0.35);
  const intens = clamp(intensidadeGlobal, 0.0, 1.5);

  let dx = (fatorX - 1.0) * intens;
  let dy = (fatorY - 1.0) * intens;
  let offY = deslocY * intens;

  if (Math.abs(dx) > teto) {
    avisos.push(`Delta horizontal (${dx.toFixed(3)}) limitado ao teto de segurança (${teto.toFixed(3)}).`);
    dx = Math.sign(dx) * teto;
  }
  if (Math.abs(dy) > teto) {
    avisos.push(`Delta vertical (${dy.toFixed(3)}) limitado ao teto de segurança (${teto.toFixed(3)}).`);
    dy = Math.sign(dy) * teto;
  }
  if (Math.abs(offY) > teto * 0.5) {
    offY = Math.sign(offY) * teto * 0.5;
  }

  return {
    escalaX: clamp(1.0 + dx, 0.65, 1.35),
    escalaY: clamp(1.0 + dy, 0.65, 1.35),
    deslocY: offY,
    avisos,
  };
}

const REGIAO_PARA_ARTICULACAO: Record<string, string[]> = {
  cabeca: ['centro_cabeca', 'base_cabeca'],
  rosto: ['base_cabeca', 'centro_cabeca'],
  pele_rosto: ['base_cabeca', 'centro_cabeca'],
  testa: ['centro_cabeca'],
  regiao_olhos: ['centro_cabeca', 'base_cabeca'],
  sobrancelhas: ['centro_cabeca'],
  nariz: ['base_cabeca'],
  bochechas: ['base_cabeca'],
  labios: ['base_cabeca'],
  queixo_mandibula: ['base_cabeca'],
  orelhas: ['centro_cabeca'],
  contorno_facial: ['base_cabeca'],
  cabelo_contorno: ['centro_cabeca'],
  cabelo_volume_topo: ['centro_cabeca'],
  cabelo_fios_laterais: ['centro_cabeca'],
  cranio: ['centro_cabeca'],
  pescoco: ['pescoco'],
  tronco: ['centro_tronco', 'centro_torax'],
  regiao_toracica: ['centro_torax'],
  peitoral_externa: ['centro_torax'],
  regiao_abdominal: ['regiao_abdominal', 'centro_tronco'],
  abdominal_superior: ['centro_tronco', 'centro_torax'],
  abdominal_inferior: ['regiao_abdominal', 'pelve'],
  pelve: ['pelve'],
  ombro_esquerdo: ['ombro_esquerdo'],
  ombro_direito: ['ombro_direito'],
  braco_esquerdo: ['ombro_esquerdo', 'cotovelo_esquerdo'],
  braco_direito: ['ombro_direito', 'cotovelo_direito'],
  cotovelo_esquerdo: ['cotovelo_esquerdo'],
  cotovelo_direito: ['cotovelo_direito'],
  antebraco_esquerdo: ['cotovelo_esquerdo', 'punho_esquerdo'],
  antebraco_direito: ['cotovelo_direito', 'punho_direito'],
  punho_esquerdo: ['punho_esquerdo'],
  punho_direito: ['punho_direito'],
  mao_esquerda: ['punho_esquerdo'],
  mao_direita: ['punho_direito'],
  quadril_esquerdo: ['quadril_esquerdo'],
  quadril_direito: ['quadril_direito'],
  glutea_externa_esquerda: ['quadril_esquerdo', 'pelve'],
  glutea_externa_direita: ['quadril_direito', 'pelve'],
  coxa_esquerda: ['quadril_esquerdo', 'joelho_esquerdo'],
  coxa_direita: ['quadril_direito', 'joelho_direito'],
  joelho_esquerdo: ['joelho_esquerdo'],
  joelho_direito: ['joelho_direito'],
  perna_esquerda: ['joelho_esquerdo', 'tornozelo_esquerdo'],
  perna_direita: ['joelho_direito', 'tornozelo_direito'],
  tornozelo_esquerdo: ['tornozelo_esquerdo'],
  tornozelo_direito: ['tornozelo_direito'],
  pe_esquerdo: ['tornozelo_esquerdo'],
  pe_direito: ['tornozelo_direito'],
};

const IDS_FACIAIS = new Set([
  'rosto',
  'pele_rosto',
  'testa',
  'regiao_olhos',
  'sobrancelhas',
  'nariz',
  'bochechas',
  'labios',
  'queixo_mandibula',
  'orelhas',
  'contorno_facial',
]);

const IDS_CAPILARES = new Set([
  'cabelo_contorno',
  'cabelo_volume_topo',
  'cabelo_fios_laterais',
]);

const IDS_DETALHES = new Set([
  'regiao_olhos',
  'sobrancelhas',
  'nariz',
  'labios',
  'orelhas',
  'contorno_facial',
  'mao_esquerda',
  'mao_direita',
  'pe_esquerdo',
  'pe_direito',
]);

const MAPA_OSSOS_CORPORAIS_WEB: Record<
  string,
  { juntaA: string; juntaB: string; eixoPadrao: [number, number]; ancora: 'a' | 'b' | 'medio' }
> = {
  cabeca: { juntaA: 'base_cabeca', juntaB: 'centro_cabeca', eixoPadrao: [0, -1], ancora: 'medio' },
  cranio: { juntaA: 'base_cabeca', juntaB: 'centro_cabeca', eixoPadrao: [0, -1], ancora: 'b' },
  pescoco: { juntaA: 'pescoco', juntaB: 'base_cabeca', eixoPadrao: [0, -1], ancora: 'medio' },
  ombro_esquerdo: { juntaA: 'pescoco', juntaB: 'ombro_esquerdo', eixoPadrao: [1, 0.25], ancora: 'b' },
  ombro_direito: { juntaA: 'pescoco', juntaB: 'ombro_direito', eixoPadrao: [-1, 0.25], ancora: 'b' },
  regiao_ombros: { juntaA: 'ombro_direito', juntaB: 'ombro_esquerdo', eixoPadrao: [1, 0], ancora: 'medio' },
  tronco: { juntaA: 'centro_torax', juntaB: 'pelve', eixoPadrao: [0, 1], ancora: 'medio' },
  mascara_corporal: { juntaA: 'centro_cabeca', juntaB: 'pelve', eixoPadrao: [0, 1], ancora: 'medio' },
  regiao_toracica: { juntaA: 'pescoco', juntaB: 'centro_tronco', eixoPadrao: [0, 1], ancora: 'medio' },
  peitoral_externa: { juntaA: 'pescoco', juntaB: 'centro_tronco', eixoPadrao: [0, 1], ancora: 'medio' },
  regiao_abdominal: { juntaA: 'centro_tronco', juntaB: 'pelve', eixoPadrao: [0, 1], ancora: 'medio' },
  abdominal_superior: { juntaA: 'centro_torax', juntaB: 'regiao_abdominal', eixoPadrao: [0, 1], ancora: 'medio' },
  abdominal_inferior: { juntaA: 'regiao_abdominal', juntaB: 'pelve', eixoPadrao: [0, 1], ancora: 'medio' },
  lateral_tronco: { juntaA: 'centro_torax', juntaB: 'pelve', eixoPadrao: [0, 1], ancora: 'medio' },
  dorsal_superior: { juntaA: 'pescoco', juntaB: 'centro_tronco', eixoPadrao: [0, 1], ancora: 'medio' },
  dorsal_inferior: { juntaA: 'centro_tronco', juntaB: 'pelve', eixoPadrao: [0, 1], ancora: 'medio' },
  lombar: { juntaA: 'regiao_abdominal', juntaB: 'pelve', eixoPadrao: [0, 1], ancora: 'medio' },
  pelve: { juntaA: 'quadril_direito', juntaB: 'quadril_esquerdo', eixoPadrao: [1, 0], ancora: 'medio' },
  quadril_esquerdo: { juntaA: 'pelve', juntaB: 'quadril_esquerdo', eixoPadrao: [1, 0.1], ancora: 'b' },
  quadril_direito: { juntaA: 'pelve', juntaB: 'quadril_direito', eixoPadrao: [-1, 0.1], ancora: 'b' },
  regiao_quadris: { juntaA: 'quadril_direito', juntaB: 'quadril_esquerdo', eixoPadrao: [1, 0], ancora: 'medio' },
  glutea_externa_esquerda: { juntaA: 'quadril_esquerdo', juntaB: 'joelho_esquerdo', eixoPadrao: [0, 1], ancora: 'a' },
  glutea_externa_direita: { juntaA: 'quadril_direito', juntaB: 'joelho_direito', eixoPadrao: [0, 1], ancora: 'a' },
  braco_esquerdo: { juntaA: 'ombro_esquerdo', juntaB: 'cotovelo_esquerdo', eixoPadrao: [0.2, 1], ancora: 'medio' },
  braco_direito: { juntaA: 'ombro_direito', juntaB: 'cotovelo_direito', eixoPadrao: [-0.2, 1], ancora: 'medio' },
  regiao_biceps: { juntaA: 'ombro_esquerdo', juntaB: 'cotovelo_esquerdo', eixoPadrao: [0, 1], ancora: 'medio' },
  regiao_triceps: { juntaA: 'ombro_direito', juntaB: 'cotovelo_direito', eixoPadrao: [0, 1], ancora: 'medio' },
  cotovelo_esquerdo: { juntaA: 'ombro_esquerdo', juntaB: 'cotovelo_esquerdo', eixoPadrao: [0.2, 1], ancora: 'b' },
  cotovelo_direito: { juntaA: 'ombro_direito', juntaB: 'cotovelo_direito', eixoPadrao: [-0.2, 1], ancora: 'b' },
  antebraco_esquerdo: { juntaA: 'cotovelo_esquerdo', juntaB: 'punho_esquerdo', eixoPadrao: [0.1, 1], ancora: 'medio' },
  antebraco_direito: { juntaA: 'cotovelo_direito', juntaB: 'punho_direito', eixoPadrao: [-0.1, 1], ancora: 'medio' },
  regiao_antebracos: { juntaA: 'cotovelo_esquerdo', juntaB: 'punho_esquerdo', eixoPadrao: [0, 1], ancora: 'medio' },
  punho_esquerdo: { juntaA: 'cotovelo_esquerdo', juntaB: 'punho_esquerdo', eixoPadrao: [0, 1], ancora: 'b' },
  punho_direito: { juntaA: 'cotovelo_direito', juntaB: 'punho_direito', eixoPadrao: [0, 1], ancora: 'b' },
  mao_esquerda: { juntaA: 'cotovelo_esquerdo', juntaB: 'punho_esquerdo', eixoPadrao: [0, 1], ancora: 'b' },
  mao_direita: { juntaA: 'cotovelo_direito', juntaB: 'punho_direito', eixoPadrao: [0, 1], ancora: 'b' },
  coxa_esquerda: { juntaA: 'quadril_esquerdo', juntaB: 'joelho_esquerdo', eixoPadrao: [0, 1], ancora: 'medio' },
  coxa_direita: { juntaA: 'quadril_direito', juntaB: 'joelho_direito', eixoPadrao: [0, 1], ancora: 'medio' },
  coxas_anteriores: { juntaA: 'quadril_esquerdo', juntaB: 'joelho_esquerdo', eixoPadrao: [0, 1], ancora: 'medio' },
  coxas_posteriores: { juntaA: 'quadril_esquerdo', juntaB: 'joelho_esquerdo', eixoPadrao: [0, 1], ancora: 'medio' },
  coxas_laterais: { juntaA: 'quadril_esquerdo', juntaB: 'joelho_esquerdo', eixoPadrao: [0, 1], ancora: 'medio' },
  joelho_esquerdo: { juntaA: 'quadril_esquerdo', juntaB: 'joelho_esquerdo', eixoPadrao: [0, 1], ancora: 'b' },
  joelho_direito: { juntaA: 'quadril_direito', juntaB: 'joelho_direito', eixoPadrao: [0, 1], ancora: 'b' },
  regiao_joelhos: { juntaA: 'quadril_esquerdo', juntaB: 'joelho_esquerdo', eixoPadrao: [0, 1], ancora: 'b' },
  perna_esquerda: { juntaA: 'joelho_esquerdo', juntaB: 'tornozelo_esquerdo', eixoPadrao: [0, 1], ancora: 'medio' },
  perna_direita: { juntaA: 'joelho_direito', juntaB: 'tornozelo_direito', eixoPadrao: [0, 1], ancora: 'medio' },
  pernas_anteriores: { juntaA: 'joelho_esquerdo', juntaB: 'tornozelo_esquerdo', eixoPadrao: [0, 1], ancora: 'medio' },
  pernas_posteriores: { juntaA: 'joelho_esquerdo', juntaB: 'tornozelo_esquerdo', eixoPadrao: [0, 1], ancora: 'medio' },
  regiao_panturrilhas: { juntaA: 'joelho_esquerdo', juntaB: 'tornozelo_esquerdo', eixoPadrao: [0, 1], ancora: 'medio' },
  tornozelo_esquerdo: { juntaA: 'joelho_esquerdo', juntaB: 'tornozelo_esquerdo', eixoPadrao: [0, 1], ancora: 'b' },
  tornozelo_direito: { juntaA: 'joelho_direito', juntaB: 'tornozelo_direito', eixoPadrao: [0, 1], ancora: 'b' },
  pe_esquerdo: { juntaA: 'joelho_esquerdo', juntaB: 'tornozelo_esquerdo', eixoPadrao: [0, 1], ancora: 'b' },
  pe_direito: { juntaA: 'joelho_direito', juntaB: 'tornozelo_direito', eixoPadrao: [0, 1], ancora: 'b' },
};

interface SegmentoOsseoWeb {
  cx: number;
  cy: number;
  ux: number;
  uy: number;
  vx: number;
  vy: number;
  comprimentoPx: number;
  temOssoReal: boolean;
  juntaA: string | null;
  juntaB: string | null;
  anguloGraus: number;
}

function resolverSegmentoOsseoWeb(
  masc: MaskRegionState,
  jointsAtivas: JointPointState[],
  largura: number,
  altura: number,
): SegmentoOsseoWeb {
  const spec = MAPA_OSSOS_CORPORAIS_WEB[masc.id_regiao];
  let cxFb = masc.centro_x * largura;
  let cyFb = masc.centro_y * altura;

  const candidatas = REGIAO_PARA_ARTICULACAO[masc.id_regiao] || [];
  let encontrouFb = false;
  for (const idArt of candidatas) {
    const art = jointsAtivas.find((j) => j.id_ponto === idArt);
    if (art) {
      cxFb = art.x * largura;
      cyFb = art.y * altura;
      encontrouFb = true;
      break;
    }
  }
  if (!encontrouFb) {
    const direta = jointsAtivas.find((j) => j.regiao_associada === masc.id_regiao);
    if (direta) {
      cxFb = direta.x * largura;
      cyFb = direta.y * altura;
    }
  }

  const eixoFb = spec ? spec.eixoPadrao : [0, 1];
  const fbNorm = Math.max(1e-5, Math.hypot(eixoFb[0], eixoFb[1]));
  const uxFb = eixoFb[0] / fbNorm;
  const uyFb = eixoFb[1] / fbNorm;

  const ja = spec ? jointsAtivas.find((j) => j.id_ponto === spec.juntaA) : undefined;
  const jb = spec ? jointsAtivas.find((j) => j.id_ponto === spec.juntaB) : undefined;

  let ux = uxFb;
  let uy = uyFb;
  let cx = cxFb;
  let cy = cyFb;
  let comp = Math.max(14, masc.raio_y * altura * 1.5);
  let temOssoReal = false;

  if (ja && jb) {
    const ax = ja.x * largura;
    const ay = ja.y * altura;
    const bx = jb.x * largura;
    const by = jb.y * altura;
    const dx = bx - ax;
    const dy = by - ay;
    const d = Math.hypot(dx, dy);
    if (d >= 4) {
      temOssoReal = true;
      comp = d;
      ux = dx / d;
      uy = dy / d;
      if (spec?.ancora === 'a') {
        cx = ax;
        cy = ay;
      } else if (spec?.ancora === 'b') {
        cx = bx;
        cy = by;
      } else {
        cx = (ax + bx) * 0.5;
        cy = (ay + by) * 0.5;
      }
    }
  }

  const vx = uy;
  const vy = -ux;
  const anguloGraus = Number(((Math.atan2(uy, ux) * 180) / Math.PI).toFixed(2));
  return {
    cx,
    cy,
    ux,
    uy,
    vx,
    vy,
    comprimentoPx: comp,
    temOssoReal,
    juntaA: spec?.juntaA || null,
    juntaB: spec?.juntaB || null,
    anguloGraus,
  };
}

function construirMapaIsolamentoFundoWeb(
  srcData: Uint8ClampedArray,
  largura: number,
  altura: number,
  mascarasCorpo: MaskRegionState[],
  mapasPorRegiao: Map<string, Float32Array>,
  protegerFundo: number,
  protegerRoupas: number,
): { mapaIso: Float32Array; pixelsProtegidos: number } {
  const total = largura * altura;
  const mapaIso = new Float32Array(total);
  mapaIso.fill(1.0);

  if (protegerFundo > 0.05) {
    for (const masc of mascarasCorpo) {
      const m = mapasPorRegiao.get(masc.id_regiao);
      if (!m) continue;
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let nCore = 0;
      for (let i = 0; i < total; i++) {
        if (m[i] >= 0.65) {
          const p = i * 4;
          sr += srcData[p];
          sg += srcData[p + 1];
          sb += srcData[p + 2];
          nCore++;
        }
      }
      if (nCore === 0) continue;
      const mr = sr / nCore;
      const mg = sg / nCore;
      const mb = sb / nCore;
      for (let i = 0; i < total; i++) {
        const mv = m[i];
        if (mv > 0.02 && mv < 0.65) {
          const p = i * 4;
          const dist = Math.hypot(srcData[p] - mr, srcData[p + 1] - mg, srcData[p + 2] - mb);
          const fator = clamp((dist - 38) / 52, 0, 1);
          const atenuacao = 1 - protegerFundo * fator * 0.92;
          if (atenuacao < mapaIso[i]) mapaIso[i] = atenuacao;
        }
      }
    }
  }

  if (protegerRoupas > 0.05 && largura >= 3 && altura >= 3) {
    for (let y = 1; y < altura - 1; y++) {
      for (let x = 1; x < largura - 1; x++) {
        const idx = y * largura + x;
        const p = idx * 4;
        const r = srcData[p];
        const g = srcData[p + 1];
        const b = srcData[p + 2];
        const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
        if (cb < 74 || cb > 133 || cr < 129 || cr > 179) {
          const pL = (idx - 1) * 4;
          const pR = (idx + 1) * 4;
          const pU = (idx - largura) * 4;
          const pD = (idx + largura) * 4;
          const lL = 0.299 * srcData[pL] + 0.587 * srcData[pL + 1] + 0.114 * srcData[pL + 2];
          const lR = 0.299 * srcData[pR] + 0.587 * srcData[pR + 1] + 0.114 * srcData[pR + 2];
          const lU = 0.299 * srcData[pU] + 0.587 * srcData[pU + 1] + 0.114 * srcData[pU + 2];
          const lD = 0.299 * srcData[pD] + 0.587 * srcData[pD + 1] + 0.114 * srcData[pD + 2];
          const grad = Math.hypot(lR - lL, lD - lU);
          if (grad > 34) {
            const rigidez = clamp((grad - 34) / 70, 0, 1);
            mapaIso[idx] = clamp(mapaIso[idx] * (1 - 0.38 * protegerRoupas * rigidez), 0.15, 1.0);
          }
        }
      }
    }
  }

  let pixelsProtegidos = 0;
  for (let i = 0; i < total; i++) {
    if (mapaIso[i] < 0.7) pixelsProtegidos++;
  }
  return { mapaIso, pixelsProtegidos };
}

function criarMapaInfluenciaMascara(
  masc: MaskRegionState,
  largura: number,
  altura: number,
): Float32Array {
  const mapa = new Float32Array(largura * altura);
  const margemTotal = Math.max(
    8,
    masc.margem_px,
    masc.margem_proporcional * Math.min(largura, altura),
  );

  if (masc.tracos.length === 0) {
    return mapa;
  }

  const escalaCanvas = largura / 540;
  for (const traco of masc.tracos) {
    const cx = traco.x * largura;
    const cy = traco.y * altura;
    const rBase = Math.max(10, traco.r * escalaCanvas);
    const rTotal = rBase + margemTotal;
    const rBase2 = rBase * rBase;
    const rTotal2 = rTotal * rTotal;

    const minX = Math.max(0, Math.floor(cx - rTotal));
    const maxX = Math.min(largura - 1, Math.ceil(cx + rTotal));
    const minY = Math.max(0, Math.floor(cy - rTotal));
    const maxY = Math.min(altura - 1, Math.ceil(cy + rTotal));

    for (let y = minY; y <= maxY; y++) {
      const dy = y - cy;
      const dy2 = dy * dy;
      const rowOffset = y * largura;
      for (let x = minX; x <= maxX; x++) {
        const dx = x - cx;
        const dist2 = dx * dx + dy2;
        if (dist2 < rTotal2) {
          let norm = 1.0;
          if (dist2 > rBase2) {
            const dist = Math.sqrt(dist2);
            norm = clamp(1.0 - (dist - rBase) / margemTotal, 0, 1);
          }
          const idx = rowOffset + x;
          if (norm > mapa[idx]) {
            mapa[idx] = norm;
          }
        }
      }
    }
  }
  return mapa;
}

function combinarMapasPorIds(
  editaveis: MaskRegionState[],
  mapas: Map<string, Float32Array>,
  idsPermitidos: Set<string>,
  tamanho: number,
): Float32Array | null {
  let combinado: Float32Array | null = null;
  for (const m of editaveis) {
    if (!idsPermitidos.has(m.id_regiao)) continue;
    const mp = mapas.get(m.id_regiao);
    if (!mp) continue;
    if (!combinado) combinado = new Float32Array(tamanho);
    for (let i = 0; i < tamanho; i++) {
      if (mp[i] > combinado[i]) combinado[i] = mp[i];
    }
  }
  return combinado;
}

function lerNum(obj: Record<string, unknown> | undefined, chave: string, padrao: number): number {
  const v = obj?.[chave];
  return typeof v === 'number' && !Number.isNaN(v) ? v : padrao;
}

export async function executarMotorGeometricoNavegador(params: {
  imageElement: HTMLImageElement;
  sourceAge: number | null;
  targetAge: number;
  profile: AgeProfile;
  sourceProfile?: AgeProfile;
  masks: MaskRegionState[];
  joints: JointPointState[];
  intensidadeGlobal: number;
  enginesConfig?: Record<string, EngineModuleConfig>;
  cpuProfile?: CpuProfileConfig | null;
  visionAnalysis?: VisionDetectResponse | null;
  bodySelection?: BodySelectionResult | null;
  onProgress: (pct: number, etapa: string) => void;
}): Promise<{
  sucesso: boolean;
  dataUrl: string | null;
  relatorioTecnico: TechnicalReport;
  relatorioErro: ErrorReport;
}> {
  const inicio = performance.now();
  const operacoesExecutadas: string[] = [];
  const sequencia: string[] = [];
  const motoresExecutados: string[] = [];
  const limitacoesInformacao: string[] = [];
  const funcoesExecutadas: string[] = ['executarMotorGeometricoNavegador'];
  const redimensionamentos: TechnicalReport['redimensionamentos_realizados'] = [];
  const avisos: string[] = [];

  try {
    const {
      imageElement,
      sourceAge,
      targetAge,
      profile,
      masks,
      joints,
      intensidadeGlobal,
      enginesConfig,
      cpuProfile,
      visionAnalysis,
      bodySelection,
      onProgress,
    } = params;

    if (!imageElement || !imageElement.naturalWidth) {
      throw new Error('Nenhuma fotografia válida carregada no visualizador.');
    }
    if (targetAge < 1 || targetAge > 60) {
      throw new Error(`Idade desejada inválida (${targetAge}). O intervalo permitido é 1 a 60 anos.`);
    }

    const perfilCpuEfetivo: CpuProfileConfig = cpuProfile || {
      id: 'equilibrado_cpu',
      nome: 'Equilibrado CPU (Padrão Android)',
      descricao: 'Trabalha em até 1280px com blocos de 192px.',
      max_lado_trabalho_px: 1280,
      tamanho_bloco_px: 192,
      num_threads_cpu: 4,
      modo_interpolacao: 'bilinear',
      liberar_buffers_intermediarios: true,
    };

    onProgress(8, '1/15 Validando fotografia, máscaras e perfil de idade');
    sequencia.push('1. Recepção e validação de fotografia e idade (1–60)');
    sequencia.push('2. Validação de máscaras anatômicas, faciais, capilares e articulações');
    sequencia.push(`3. Carregamento do perfil independente para ${targetAge} ano(s) (${perfilCpuEfetivo.id})`);

    const origW = imageElement.naturalWidth;
    const origH = imageElement.naturalHeight;
    const maxLado = Math.max(64, Math.min(4096, perfilCpuEfetivo.max_lado_trabalho_px || 1280));
    const escalaTrabalho = Math.min(1.0, maxLado / Math.max(origW, origH));
    const foiRedimensionada = escalaTrabalho < 0.999;
    const w = Math.max(1, Math.round(origW * escalaTrabalho));
    const h = Math.max(1, Math.round(origH * escalaTrabalho));

    const srcCanvas = document.createElement('canvas');
    srcCanvas.width = w;
    srcCanvas.height = h;
    const srcCtx = srcCanvas.getContext('2d');
    if (!srcCtx) {
      throw new Error('Contexto 2D indisponível para leitura dos pixels.');
    }
    srcCtx.drawImage(imageElement, 0, 0, w, h);
    const srcImage = srcCtx.getImageData(0, 0, w, h);
    const srcData = srcImage.data;

    operacoesExecutadas.push(
      `Normalização adaptativa (${origW}×${origH} -> ${w}×${h}, perfil ${perfilCpuEfetivo.id}, teto ${maxLado}px)`,
    );

    const bloqueadas = masks.filter((m) => m.bloqueada && (m.ativa || m.tracos.length > 0));
    const editaveis = masks.filter((m) => !m.bloqueada && m.ativa && m.tracos.length > 0);
    const jointsAtivas = joints.filter((j) => !j.excluido);

    onProgress(18, '4–5/15 Construindo mapas de proteção e segmentação YCbCr');
    const mapaProtecao = new Float32Array(w * h);
    for (const bloq of bloqueadas) {
      const mBloq = criarMapaInfluenciaMascara(bloq, w, h);
      for (let i = 0; i < mapaProtecao.length; i++) {
        if (mBloq[i] > mapaProtecao[i]) mapaProtecao[i] = mBloq[i];
      }
    }

    const mapasPorRegiao = new Map<string, Float32Array>();
    for (const m of editaveis) {
      mapasPorRegiao.set(m.id_regiao, criarMapaInfluenciaMascara(m, w, h));
    }

    const motorHabilitado = (id: string, padrao = true): boolean =>
      enginesConfig?.[id] ? Boolean(enginesConfig[id].habilitado) : padrao;

    const direcaoEtaria =
      sourceAge !== null
        ? targetAge < sourceAge
          ? 'rejuvenescimento'
          : targetAge > sourceAge
            ? 'envelhecimento'
            : 'neutra'
        : targetAge <= 32
          ? 'rejuvenescimento'
          : 'envelhecimento';

    const { sourceProfile } = params;
    const cfgProp = (enginesConfig?.proporcoes_corporais?.parametros || {}) as Record<string, unknown>;
    const protegerFundo = clamp(lerNum(cfgProp, 'proteger_fundo', 0.85), 0, 1);
    const protegerRoupas = clamp(lerNum(cfgProp, 'proteger_roupas', 0.35), 0, 1);
    const continuidadeJuntas = clamp(lerNum(cfgProp, 'preservacao_continuidade_juntas', 0.78), 0, 1);

    const ossosAtivosResumo: Array<{ regiao: string; osso: string; angulo_graus: number; comprimento_px: number }> = [];
    let totalOssosReais = 0;

    const transformacoes = editaveis
      .filter((m) => m.camada !== 'facial' && m.camada !== 'cabelo')
      .map((masc) => {
        const paramsGrupo = profile.regioes[masc.grupo_parametro];
        if (!paramsGrupo) return null;
        const origGrupo =
          sourceAge !== null && sourceAge !== targetAge ? sourceProfile?.regioes?.[masc.grupo_parametro] : undefined;
        const larguraAlvo = origGrupo ? paramsGrupo.largura / Math.max(0.35, origGrupo.largura) : paramsGrupo.largura;
        const alturaAlvo = origGrupo ? paramsGrupo.altura / Math.max(0.35, origGrupo.altura) : paramsGrupo.altura;
        const deslocAlvo = origGrupo ? paramsGrupo.deslocamento_y - origGrupo.deslocamento_y : paramsGrupo.deslocamento_y;
        const segOsso = resolverSegmentoOsseoWeb(masc, jointsAtivas, w, h);
        if (segOsso.temOssoReal) {
          totalOssosReais++;
          ossosAtivosResumo.push({
            regiao: masc.id_regiao,
            osso: `${segOsso.juntaA} -> ${segOsso.juntaB}`,
            angulo_graus: segOsso.anguloGraus,
            comprimento_px: Number(segOsso.comprimentoPx.toFixed(1)),
          });
        }
        const seg = aplicarRestricoesSeguranca(
          larguraAlvo,
          alturaAlvo,
          deslocAlvo,
          Math.min(masc.limite_deformacao, paramsGrupo.limite_deformacao),
          intensidadeGlobal * masc.intensidade,
        );
        avisos.push(...seg.avisos);
        redimensionamentos.push({
          regiao: masc.id_regiao,
          escala_x_aplicada: Number(seg.escalaX.toFixed(4)),
          escala_y_aplicada: Number(seg.escalaY.toFixed(4)),
          centro_px: [Number(segOsso.cx.toFixed(1)), Number(segOsso.cy.toFixed(1))],
        });
        return {
          masc,
          ehCorporal: masc.id_regiao === 'mascara_corporal',
          cx: segOsso.cx,
          cy: segOsso.cy,
          ux: segOsso.ux,
          uy: segOsso.uy,
          vx: segOsso.vx,
          vy: segOsso.vy,
          comprimentoPx: segOsso.comprimentoPx,
          temOssoReal: segOsso.temOssoReal,
          escalaX: seg.escalaX,
          escalaY: seg.escalaY,
          deslocY: seg.deslocY * h,
          mapa: mapasPorRegiao.get(masc.id_regiao)!,
        };
      })
      .filter((t): t is NonNullable<typeof t> => t !== null);

    const transformacoesEspecificas = transformacoes.filter((t) => !t.ehCorporal);
    const transformacaoCorporal = transformacoes.find((t) => t.ehCorporal) || null;

    const dstImage = srcCtx.createImageData(w, h);
    const dstData = dstImage.data;

    if (editaveis.length === 0) {
      operacoesExecutadas.push('Nenhuma máscara pintada ativa; fotografia original preservada');
      sequencia.push('Preservação integral sem alterações de pixels');
      onProgress(100, 'Concluído (sem máscaras editáveis pintadas)');
      const memoriaKb = Math.round((srcData.byteLength * 2) / 1024);
      return {
        sucesso: true,
        dataUrl: srcCanvas.toDataURL('image/png'),
        relatorioTecnico: {
          versao_motor: '2.0.0',
          bibliotecas_utilizadas: ['HTML5 Canvas ImageData CPU'],
          versoes_efetivas: { runtime_navegador: 'CPU Web ImageData 2D', motor_python: '2.0.0' },
          arquivos_executados: ['src/engine/browserCpuEngine.ts', 'models/age_profiles.json'],
          funcoes_executadas: funcoesExecutadas,
          mascaras_utilizadas: [],
          articulacoes_utilizadas: jointsAtivas.map((j) => j.id_ponto),
          idade_referencia: sourceAge,
          idade_selecionada: targetAge,
          parametros_aplicados: profile.regioes,
          operacoes_geometricas_realizadas: operacoesExecutadas,
          redimensionamentos_realizados: [],
          interpolacoes_realizadas: [],
          avisos_restricoes: avisos,
          sequencia_processamento: sequencia,
          resolucao_original: [origW, origH],
          resolucao_final: [w, h],
          tempo_processamento_ms: Number((performance.now() - inicio).toFixed(2)),
          motores_executados: [],
          pico_memoria_kb: memoriaKb,
          limitacoes_informacao: ['Nenhuma máscara editável pintada na fotografia.'],
        },
        relatorioErro: { ocorreu_erro: false, mensagem: 'Processamento concluído sem erros detectados.' },
      };
    }

    const blocoPx = Math.max(64, Math.min(512, perfilCpuEfetivo.tamanho_bloco_px || 192));
    const blocosTotais = Math.max(1, Math.ceil(h / blocoPx));

    let pixelsFundoProtegidos = 0;
    let campoDx: Float32Array | null = null;
    let campoDy: Float32Array | null = null;

    // ETAPA 6: Proporções Corporais Articuladas por Ossos + Remapeamento Inverso
    if (motorHabilitado('proporcoes_corporais', true) && transformacoes.length > 0) {
      onProgress(35, '6/15 Executando deformação corporal articulada por ossos e isolamento de fundo');
      motoresExecutados.push('proporcoes_corporais');
      funcoesExecutadas.push('resolverSegmentoOsseoWeb', 'construirMapaIsolamentoFundoWeb', 'aplicarRestricoesSeguranca');
      campoDx = new Float32Array(w * h);
      campoDy = new Float32Array(w * h);
      const { mapaIso, pixelsProtegidos } = construirMapaIsolamentoFundoWeb(
        srcData,
        w,
        h,
        transformacoes.map((t) => t.masc),
        mapasPorRegiao,
        protegerFundo,
        protegerRoupas,
      );
      pixelsFundoProtegidos = pixelsProtegidos;
      const blocos = blocosTotais;
      const linhasPorBloco = blocoPx;

      for (let b = 0; b < blocos; b++) {
        const yInicio = b * linhasPorBloco;
        const yFim = Math.min(h, yInicio + linhasPorBloco);
        for (let y = yInicio; y < yFim; y++) {
          const rowOffset = y * w;
          for (let x = 0; x < w; x++) {
            const idx = rowOffset + x;
            const prot = mapaProtecao[idx];
            let srcX = x;
            let srcY = y;

            if (prot < 0.99) {
              const isoPx = mapaIso[idx];
              let dxAcc = 0;
              let dyAcc = 0;
              let pesoSomaEsp = 0;

              for (const tr of transformacoesEspecificas) {
                const raw = tr.mapa[idx];
                const tol = clamp(tr.masc.tolerancia, 0, 0.8);
                if (raw <= tol) continue;
                const norm = clamp((raw - tol) / Math.max(1e-5, 1.0 - tol), 0, 1);
                const hermite = norm * norm * (3 - 2 * norm);
                const suav = clamp(tr.masc.suavizacao_borda, 0, 1);
                const pesoBase = (1 - suav) * norm + suav * hermite;

                const dxC = x - tr.cx;
                const dyC = y - tr.cy;
                const projV = dxC * tr.vx + dyC * tr.vy;
                const projU = dxC * tr.ux + dyC * tr.uy;

                let taper = 1.0;
                if (tr.temOssoReal && continuidadeJuntas > 0.01) {
                  const meioOsso = Math.max(6, tr.comprimentoPx * 0.55);
                  const distCap = clamp(Math.abs(projU) / meioOsso, 0, 1.25);
                  taper = clamp(1 - 0.35 * continuidadeJuntas * distCap * distCap, 0.55, 1);
                }

                const pesoFinal = pesoBase * (1 - prot) * isoPx * taper;
                if (pesoFinal > 0.001) {
                  const deslocU = tr.deslocY * tr.uy;
                  const alvoV = projV / tr.escalaX;
                  const alvoU = (projU - deslocU) / tr.escalaY;
                  const alvoX = tr.cx + alvoV * tr.vx + alvoU * tr.ux;
                  const alvoY = tr.cy + alvoV * tr.vy + alvoU * tr.uy;
                  dxAcc += pesoFinal * (alvoX - x);
                  dyAcc += pesoFinal * (alvoY - y);
                  pesoSomaEsp += pesoFinal;
                }
              }

              if (pesoSomaEsp > 1.0) {
                dxAcc /= pesoSomaEsp;
                dyAcc /= pesoSomaEsp;
              }
              const pesoEspCap = Math.min(1, pesoSomaEsp);

              if (transformacaoCorporal && pesoEspCap < 0.99) {
                const raw = transformacaoCorporal.mapa[idx];
                const tol = clamp(transformacaoCorporal.masc.tolerancia, 0, 0.8);
                if (raw > tol) {
                  const norm = clamp((raw - tol) / Math.max(1e-5, 1.0 - tol), 0, 1);
                  const hermite = norm * norm * (3 - 2 * norm);
                  const suav = clamp(transformacaoCorporal.masc.suavizacao_borda, 0, 1);
                  const pesoBase = (1 - suav) * norm + suav * hermite;
                  const pesoFinal = pesoBase * (1 - prot) * isoPx * (1 - pesoEspCap);
                  if (pesoFinal > 0.001) {
                    const dxC = x - transformacaoCorporal.cx;
                    const dyC = y - transformacaoCorporal.cy;
                    const projV = dxC * transformacaoCorporal.vx + dyC * transformacaoCorporal.vy;
                    const projU = dxC * transformacaoCorporal.ux + dyC * transformacaoCorporal.uy;
                    const deslocU = transformacaoCorporal.deslocY * transformacaoCorporal.uy;
                    const alvoV = projV / transformacaoCorporal.escalaX;
                    const alvoU = (projU - deslocU) / transformacaoCorporal.escalaY;
                    const alvoX = transformacaoCorporal.cx + alvoV * transformacaoCorporal.vx + alvoU * transformacaoCorporal.ux;
                    const alvoY = transformacaoCorporal.cy + alvoV * transformacaoCorporal.vy + alvoU * transformacaoCorporal.uy;
                    dxAcc += pesoFinal * (alvoX - x);
                    dyAcc += pesoFinal * (alvoY - y);
                  }
                }
              }
              campoDx[idx] = dxAcc;
              campoDy[idx] = dyAcc;
              srcX += dxAcc;
              srcY += dyAcc;
            }

            const sx = clamp(srcX, 0, w - 1);
            const sy = clamp(srcY, 0, h - 1);
            const x0 = Math.floor(sx);
            const y0 = Math.floor(sy);
            const x1 = Math.min(w - 1, x0 + 1);
            const y1 = Math.min(h - 1, y0 + 1);
            const fx = sx - x0;
            const fy = sy - y0;
            const i00 = (y0 * w + x0) * 4;
            const i10 = (y0 * w + x1) * 4;
            const i01 = (y1 * w + x0) * 4;
            const i11 = (y1 * w + x1) * 4;
            const outIdx = idx * 4;

            for (let c = 0; c < 3; c++) {
              const interp =
                (1 - fx) * (1 - fy) * srcData[i00 + c] +
                fx * (1 - fy) * srcData[i10 + c] +
                (1 - fx) * fy * srcData[i01 + c] +
                fx * fy * srcData[i11 + c];
              dstData[outIdx + c] = Math.max(0, Math.min(255, Math.round(interp)));
            }
            dstData[outIdx + 3] = 255;
          }
        }
        onProgress(35 + Math.round(((b + 1) / blocos) * 20), '6/15 Remapeamento geométrico articulado em blocos');
        await new Promise((r) => setTimeout(r, 8));
      }
      operacoesExecutadas.push(
        `Proporções corporais articuladas aplicadas em ${transformacoes.length} região(ões) (ossos_reais=${totalOssosReais}, px_fundo_protegidos=${pixelsFundoProtegidos})`,
      );
      sequencia.push('6. Proporções corporais articuladas por ossos, isolamento de fundo e interpolação bilinear');
    } else {
      dstData.set(srcData);
    }

    const mapaCabelo = combinarMapasPorIds(editaveis, mapasPorRegiao, IDS_CAPILARES, w * h);
    const mapaEditavelGeral = new Float32Array(w * h);
    for (const m of editaveis) {
      const mp = mapasPorRegiao.get(m.id_regiao);
      if (!mp) continue;
      for (let i = 0; i < w * h; i++) {
        if (mp[i] > mapaEditavelGeral[i]) mapaEditavelGeral[i] = mp[i];
      }
    }

    // Segmentação YCbCr para rosto e pele corporal (excluindo região capilar)
    const mapaFacialCombinado = combinarMapasPorIds(editaveis, mapasPorRegiao, IDS_FACIAIS, w * h);
    const mapaPeleAlvo = new Float32Array(w * h);
    let temPeleAlvo = false;
    for (let i = 0; i < w * h; i++) {
      const baseF = mapaFacialCombinado ? mapaFacialCombinado[i] : 0;
      const baseG = mapaEditavelGeral[i] * 0.88;
      const cab = mapaCabelo ? mapaCabelo[i] : 0;
      const val = Math.max(baseF, baseG) * (1 - cab);
      mapaPeleAlvo[i] = val;
      if (val > 0.02) temPeleAlvo = true;
    }

    let skinMap: Float32Array | null = null;
    if (temPeleAlvo && motorHabilitado('segmentacao', true)) {
      skinMap = gerarMapaPeleYCbCrWeb(dstData, w, h);
      motoresExecutados.push('segmentacao');
      funcoesExecutadas.push('gerarMapaPeleYCbCrWeb');
      sequencia.push('4. Segmentação YCbCr de pele facial e corporal executada');
    }

    // ETAPA 7: Processamento Facial Bidirecional
    const cfgRej = (enginesConfig?.rejuvenescimento_facial?.parametros || profile.motores?.rejuvenescimento_facial) as Record<string, unknown> | undefined;
    if (mapaFacialCombinado && skinMap && motorHabilitado('rejuvenescimento_facial', true)) {
      onProgress(64, `7/15 Executando processamento facial (${direcaoEtaria}, preservando poros)`);
      const resRej = executarRejuvenescimentoFacialWeb(dstData, w, h, mapaFacialCombinado, mapaProtecao, skinMap, {
        direcaoEtaria,
        reducaoRugas: lerNum(cfgRej, 'reducao_rugas', 0.65) * clamp(intensidadeGlobal, 0.2, 1.3),
        preservacaoPoros: lerNum(cfgRej, 'preservacao_poros', 0.8),
        correcaoManchas: lerNum(cfgRej, 'correcao_manchas', 0.48),
        ajusteContorno: lerNum(cfgRej, 'ajuste_contorno', 0.25),
        acentuacaoVincos: lerNum(cfgRej, 'acentuacao_vincos_envelhecimento', 0.32),
        profundidadeSulco: lerNum(cfgRej, 'profundidade_sulco_envelhecimento', 0.28),
      });
      motoresExecutados.push('rejuvenescimento_facial');
      funcoesExecutadas.push('executarRejuvenescimentoFacialWeb');
      operacoesExecutadas.push(`Processamento facial (${direcaoEtaria}) aplicado (${resRej.pixelsAlterados} pixels sem apagar poros)`);
      sequencia.push(`7. Processamento facial bidirecional (${direcaoEtaria}) e contorno`);
      await new Promise((r) => setTimeout(r, 8));
    }

    // ETAPA 8: Reconstrução e Tratamento de Pele (rosto e corpo)
    const cfgPele = (enginesConfig?.reconstrucao_pele?.parametros || profile.motores?.reconstrucao_pele) as Record<string, unknown> | undefined;
    let peleMultiescalaResumo: { harmonizacao_macro_px: number; poros_preservados: boolean; pixels_alterados: number } | null = null;
    if (temPeleAlvo && skinMap && motorHabilitado('reconstrucao_pele', true)) {
      onProgress(74, '8/15 Aplicando filtro bilateral e harmonização macro rosto↔corpo');
      const resPele = executarReconstrucaoPeleWeb(
        dstData,
        w,
        h,
        mapaPeleAlvo,
        mapaProtecao,
        skinMap,
        {
          uniformizacaoTom: lerNum(cfgPele, 'uniformizacao_tom', 0.55),
          suavizacaoBilateral: lerNum(cfgPele, 'suavizacao_bilateral', 0.45) * clamp(intensidadeGlobal, 0.2, 1.3),
          preservacaoTextura: lerNum(cfgPele, 'preservacao_textura', 0.82),
          equalizacaoIluminacao: lerNum(cfgPele, 'equalizacao_iluminacao', 0.38),
          harmonizacaoMacroTom: lerNum(cfgPele, 'harmonizacao_macro_tom', 0.45),
        },
        mapaFacialCombinado,
      );
      peleMultiescalaResumo = {
        harmonizacao_macro_px: resPele.harmonizacaoMacroPx,
        poros_preservados: resPele.porosPreservados,
        pixels_alterados: resPele.pixelsAlterados,
      };
      motoresExecutados.push('reconstrucao_pele');
      funcoesExecutadas.push('executarReconstrucaoPeleWeb');
      operacoesExecutadas.push(
        `Tratamento de pele bilateral e harmonização macro YCbCr aplicado (${resPele.pixelsAlterados} pixels, macro=${resPele.harmonizacaoMacroPx} px)`,
      );
      sequencia.push('8. Reconstrução da pele facial/corporal anti-plastificação e harmonização macro');
      await new Promise((r) => setTimeout(r, 8));
    }

    // ETAPA 9: Motor de Cabelo
    const cfgCab = (enginesConfig?.cabelo?.parametros || profile.motores?.cabelo) as Record<string, unknown> | undefined;
    let cabeloDirecionalResumo: { coerencia_direcional_media: number; angulo_dominante_graus: number; pixels_alterados: number } | null = null;
    if (mapaCabelo && motorHabilitado('cabelo', true)) {
      onProgress(84, '9/15 Executando motor capilar direcional (tensor de estrutura)');
      const resCab = executarMotorCabeloWeb(dstData, w, h, mapaCabelo, mapaProtecao, {
        direcaoEtaria,
        intensidadeCor: lerNum(cfgCab, 'intensidade_cor', 0.35) * clamp(intensidadeGlobal, 0.2, 1.3),
        reducaoFiosBrancos: lerNum(cfgCab, 'reducao_fios_brancos', 0.5) * clamp(intensidadeGlobal, 0.2, 1.3),
        prateamentoProgressivo: lerNum(cfgCab, 'prateamento_progressivo', 0) * clamp(intensidadeGlobal, 0.2, 1.3),
        definicaoFios: lerNum(cfgCab, 'definicao_fios', 0.45),
      });
      cabeloDirecionalResumo = {
        coerencia_direcional_media: resCab.coerenciaDirecionalMedia,
        angulo_dominante_graus: resCab.anguloDominanteGraus,
        pixels_alterados: resCab.pixelsAlterados,
      };
      motoresExecutados.push('cabelo');
      funcoesExecutadas.push('executarMotorCabeloWeb');
      operacoesExecutadas.push(
        `Motor capilar direcional (${direcaoEtaria}) aplicado (${resCab.pixelsAlterados} px, coerência=${resCab.coerenciaDirecionalMedia})`,
      );
      sequencia.push(`9. Motor capilar direcional (${direcaoEtaria}) com proteção especular`);
      await new Promise((r) => setTimeout(r, 8));
    }

    // ETAPA 10: Reconstrução Conservadora de Detalhes
    const mapaDetalhes = combinarMapasPorIds(editaveis, mapasPorRegiao, IDS_DETALHES, w * h);
    const cfgDet = (enginesConfig?.reconstrucao_detalhes?.parametros || profile.motores?.reconstrucao_detalhes) as Record<string, unknown> | undefined;
    let detalhesMultiescalaResumo: { escalas_aplicadas: string[]; pixels_alterados: number; motivo?: string } | null = null;
    if (mapaDetalhes && motorHabilitado('reconstrucao_detalhes', true)) {
      onProgress(92, '10/15 Auditando informação real para reconstrução multiescala de detalhes');
      const resDet = executarReconstrucaoDetalhesWeb(dstData, w, h, mapaDetalhes, mapaProtecao, {
        nitidezOlhosLabios: lerNum(cfgDet, 'nitidez_olhos_labios', 0.45),
        contrasteMicrodetalhes: lerNum(cfgDet, 'contraste_microdetalhes', 0.35),
      });
      detalhesMultiescalaResumo = {
        escalas_aplicadas: resDet.escalasAplicadas,
        pixels_alterados: resDet.pixelsAlterados,
        motivo: resDet.limitacao,
      };
      if (resDet.executado) {
        motoresExecutados.push('reconstrucao_detalhes');
        funcoesExecutadas.push('executarReconstrucaoDetalhesWeb');
        operacoesExecutadas.push(
          `Reconstrução multiescala conservadora (${resDet.pixelsAlterados} pixels reais, escalas=${resDet.escalasAplicadas.join('+')})`,
        );
        sequencia.push('10. Reconstrução multiescala de detalhes baseada em informação verificada');
      } else if (resDet.limitacao) {
        limitacoesInformacao.push(resDet.limitacao);
        avisos.push(resDet.limitacao);
      }
    }

    // ETAPA 12: Proteção absoluta dos pixels bloqueados e fora do contorno da seleção corporal
    if (bodySelection?.contorno_poligono && bodySelection.contorno_poligono.length >= 3) {
      const maskCanvas = document.createElement('canvas');
      maskCanvas.width = w;
      maskCanvas.height = h;
      const mCtx = maskCanvas.getContext('2d');
      if (mCtx) {
        const feather = Math.max(0, Math.min(12, Math.round(bodySelection.suavizacao_borda_px ?? 3)));
        if (feather > 0) mCtx.filter = `blur(${feather}px)`;
        mCtx.fillStyle = '#ffffff';
        mCtx.beginPath();
        bodySelection.contorno_poligono.forEach((pt, idx) => {
          const px = pt[0] * w;
          const py = pt[1] * h;
          if (idx === 0) mCtx.moveTo(px, py);
          else mCtx.lineTo(px, py);
        });
        mCtx.closePath();
        mCtx.fill();
        mCtx.filter = 'none';
        const mData = mCtx.getImageData(0, 0, w, h).data;
        for (let i = 0; i < w * h; i++) {
          const p = i * 4;
          const a = mData[p] / 255;
          if (a <= 0.002) {
            dstData[p] = srcData[p];
            dstData[p + 1] = srcData[p + 1];
            dstData[p + 2] = srcData[p + 2];
            dstData[p + 3] = 255;
          } else if (a < 0.998) {
            dstData[p] = Math.round(srcData[p] * (1 - a) + dstData[p] * a);
            dstData[p + 1] = Math.round(srcData[p + 1] * (1 - a) + dstData[p + 1] * a);
            dstData[p + 2] = Math.round(srcData[p + 2] * (1 - a) + dstData[p + 2] * a);
            dstData[p + 3] = 255;
          }
        }
        operacoesExecutadas.push(
          `Isolamento estrito pela seleção corporal (${bodySelection.contorno_poligono.length} vértices, suavização=${feather}px)`,
        );
      }
    }

    for (let i = 0; i < w * h; i++) {
      if (mapaProtecao[i] >= 0.99) {
        const p = i * 4;
        dstData[p] = srcData[p];
        dstData[p + 1] = srcData[p + 1];
        dstData[p + 2] = srcData[p + 2];
        dstData[p + 3] = 255;
      }
    }
    if (bloqueadas.length > 0) {
      operacoesExecutadas.push(`Preservação absoluta de ${bloqueadas.length} região(ões) bloqueada(s)`);
    }

    srcCtx.putImageData(dstImage, 0, 0);
    const tempoFinalMs = Number((performance.now() - inicio).toFixed(2));
    const buffersEstimadosKb = Math.round((srcData.byteLength * 3 + mapasPorRegiao.size * w * h * 4) / 1024);

    const jointsIdent = jointsAtivas.filter((j) => j.identificado !== false);
    const somaConf = editaveis.reduce((acc, m) => acc + (typeof m.confianca === 'number' ? m.confianca : 0.72), 0);
    const confiancaDet = editaveis.length > 0 ? somaConf / editaveis.length : 0.65;
    const temOrigemMp = editaveis.some((m) => (m.origem || '').includes('mediapipe'));

    const avaliacaoQualidade = avaliarQualidadeWeb(
      srcData,
      dstData,
      w,
      h,
      mapaEditavelGeral,
      mapaProtecao,
      tempoFinalMs,
      buffersEstimadosKb,
      {
        confiancaDeteccao: confiancaDet,
        origemDeteccao: temOrigemMp ? 'mediapipe_e_mascaras_web' : 'mascaras_manuais_e_heuristica_web',
        campoDx,
        campoDy,
        articulacoesAtivas: jointsAtivas.length,
        articulacoesIdentificadas: jointsIdent.length,
      },
    );
    funcoesExecutadas.push('avaliarQualidadeWeb');
    sequencia.push('12. Preservação absoluta das regiões bloqueadas e fora da máscara');
    sequencia.push('14. Avaliação objetiva de qualidade em 4 dimensões e integridade Jacobiana');
    onProgress(100, '15/15 Processamento concluído');

    return {
      sucesso: true,
      dataUrl: srcCanvas.toDataURL('image/png'),
      relatorioTecnico: {
        versao_motor: '2.0.0',
        bibliotecas_utilizadas: [
          'HTML5 Canvas ImageData (espelho CPU de engine/age_engine.py + módulos)',
        ],
        versoes_efetivas: {
          runtime_navegador: 'CPU Web ImageData 2D',
          motor_python_referencia: '2.0.0 (engine/age_engine.py)',
        },
        arquivos_executados: [
          'src/engine/browserCpuEngine.ts',
          'src/engine/advancedCpuModules.ts',
          'models/age_profiles.json',
        ],
        funcoes_executadas: funcoesExecutadas,
        mascaras_utilizadas: editaveis.map((m) => m.id_regiao),
        articulacoes_utilizadas: jointsAtivas.map((j) => j.id_ponto),
        idade_referencia: sourceAge,
        idade_selecionada: targetAge,
        direcao_etaria: direcaoEtaria,
        parametros_aplicados: profile.regioes,
        parametros_motores_aplicados: profile.motores,
        operacoes_geometricas_realizadas: operacoesExecutadas,
        redimensionamentos_realizados: redimensionamentos,
        interpolacoes_realizadas: ['Interpolação bilinear CPU com suavização Hermite nas margens'],
        avisos_restricoes: avisos,
        sequencia_processamento: sequencia,
        resolucao_original: [origW, origH],
        resolucao_final: [w, h],
        tempo_processamento_ms: tempoFinalMs,
        motores_executados: motoresExecutados,
        pico_memoria_kb: buffersEstimadosKb,
        perfil_cpu_aplicado: perfilCpuEfetivo,
        otimizacao_cpu: {
          blocos_processados: blocosTotais,
          tamanho_bloco_px: blocoPx,
          threads_configuradas: perfilCpuEfetivo.num_threads_cpu,
          foi_redimensionada_trabalho: foiRedimensionada,
          escala_trabalho: Number(escalaTrabalho.toFixed(4)),
          resolucao_original: [origW, origH],
          resolucao_trabalho: [w, h],
        },
        limitacoes_informacao: limitacoesInformacao,
        avaliacao_qualidade: avaliacaoQualidade,
        pele_multiescala_resumo: peleMultiescalaResumo,
        cabelo_direcional_resumo: cabeloDirecionalResumo,
        detalhes_multiescala_resumo: detalhesMultiescalaResumo,
        transformacao_corporal_resumo: {
          fonte_esqueleto: totalOssosReais > 0 ? 'articulacoes_reais' : 'fallback_centro_mascara',
          total_ossos_reais: totalOssosReais,
          ossos_ativos: ossosAtivosResumo,
          protecao_fundo_ativa: protegerFundo > 0.05,
          proteger_roupas: protegerRoupas,
          pixels_fundo_protegidos: pixelsFundoProtegidos,
          usou_contorno_pessoa: Boolean(visionAnalysis?.contorno_pessoa?.length),
        },
        mediapipe_resumo: visionAnalysis
          ? {
              detectado: visionAnalysis.detectado,
              metodo_principal: visionAnalysis.metodo_principal,
              modelos_utilizados: visionAnalysis.modelos_utilizados,
              pessoas_detectadas_count: visionAnalysis.pessoas_detectadas_count,
              pose_detectada: visionAnalysis.pose_detectada,
              confianca_media: visionAnalysis.confianca_media,
              face_landmarks_count: visionAnalysis.face_landmarks_count,
              maos_detectadas: visionAnalysis.maos_detectadas,
              dedos_landmarks_count: visionAnalysis.dedos_landmarks_count,
              postura_sugerida: visionAnalysis.postura_sugerida,
              subpostura_detalhada: visionAnalysis.subpostura_detalhada,
              enquadramento: visionAnalysis.enquadramento,
              articulacoes_identificadas_count: Object.keys(visionAnalysis.articulacoes_sugeridas || {}).length,
              articulacoes_nao_identificadas: visionAnalysis.articulacoes_nao_identificadas,
              regioes_nao_identificadas: visionAnalysis.regioes_nao_identificadas,
              alimentacao_automatica_motor: true,
              contorno_pontos_count: visionAnalysis.contorno_pessoa?.length ?? 0,
              esqueleto_conexoes_count: visionAnalysis.esqueleto_conexoes?.length ?? 0,
              tempo_ms: visionAnalysis.tempo_ms,
            }
          : null,
      },
      relatorioErro: {
        ocorreu_erro: false,
        mensagem: 'Processamento concluído sem erros detectados.',
      },
    };
  } catch (err) {
    return {
      sucesso: false,
      dataUrl: null,
      relatorioTecnico: {
        versao_motor: '2.0.0',
        bibliotecas_utilizadas: ['HTML5 Canvas ImageData'],
        versoes_efetivas: {},
        arquivos_executados: ['src/engine/browserCpuEngine.ts'],
        funcoes_executadas: funcoesExecutadas,
        mascaras_utilizadas: [],
        articulacoes_utilizadas: [],
        idade_referencia: params.sourceAge,
        idade_selecionada: params.targetAge,
        parametros_aplicados: {},
        operacoes_geometricas_realizadas: operacoesExecutadas,
        redimensionamentos_realizados: [],
        interpolacoes_realizadas: [],
        avisos_restricoes: avisos,
        sequencia_processamento: sequencia,
        resolucao_original: [0, 0],
        resolucao_final: [0, 0],
        tempo_processamento_ms: Number((performance.now() - inicio).toFixed(2)),
        motores_executados: motoresExecutados,
        limitacoes_informacao: limitacoesInformacao,
      },
      relatorioErro: {
        ocorreu_erro: true,
        nome_erro: err instanceof Error ? err.name : 'ErroExecucao',
        tipo_erro: 'ErroProcessamentoCPU',
        arquivo_envolvido: 'src/engine/browserCpuEngine.ts',
        funcao_envolvida: 'executarMotorGeometricoNavegador',
        etapa_processamento: 'pipeline_15_etapas',
        momento_ocorrencia: new Date().toLocaleString('pt-BR'),
        causa_identificada: err instanceof Error ? err.message : String(err),
        detalhes_tecnicos: err instanceof Error ? err.stack || err.message : String(err),
        possivel_solucao:
          'Verifique se a fotografia foi carregada, se a idade está entre 1 e 60 e se há memória disponível.',
      },
    };
  }
}
