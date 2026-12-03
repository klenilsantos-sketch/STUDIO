import type {
  AgeProfile,
  EngineModuleConfig,
  ErrorReport,
  JointPointState,
  MaskRegionState,
  TechnicalReport,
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

function resolverCentroRegiao(
  masc: MaskRegionState,
  jointsAtivas: JointPointState[],
  largura: number,
  altura: number,
): { cx: number; cy: number } {
  const candidatas = REGIAO_PARA_ARTICULACAO[masc.id_regiao] || [];
  for (const idArt of candidatas) {
    const art = jointsAtivas.find((j) => j.id_ponto === idArt);
    if (art) {
      return { cx: art.x * largura, cy: art.y * altura };
    }
  }
  const direta = jointsAtivas.find((j) => j.regiao_associada === masc.id_regiao);
  if (direta) {
    return { cx: direta.x * largura, cy: direta.y * altura };
  }
  return { cx: masc.centro_x * largura, cy: masc.centro_y * altura };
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
      onProgress,
    } = params;

    if (!imageElement || !imageElement.naturalWidth) {
      throw new Error('Nenhuma fotografia válida carregada no visualizador.');
    }
    if (targetAge < 1 || targetAge > 60) {
      throw new Error(`Idade desejada inválida (${targetAge}). O intervalo permitido é 1 a 60 anos.`);
    }

    onProgress(8, '1/15 Validando fotografia, máscaras e perfil de idade');
    sequencia.push('1. Recepção e validação de fotografia e idade (1–60)');
    sequencia.push('2. Validação de máscaras anatômicas, faciais, capilares e articulações');
    sequencia.push(`3. Carregamento do perfil independente para ${targetAge} ano(s)`);

    const origW = imageElement.naturalWidth;
    const origH = imageElement.naturalHeight;
    const maxLado = 1080;
    const escalaTrabalho = Math.min(1.0, maxLado / Math.max(origW, origH));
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

    operacoesExecutadas.push(`Normalização de entrada (${w}×${h}) na CPU local`);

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
        const { cx, cy } = resolverCentroRegiao(masc, jointsAtivas, w, h);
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
          centro_px: [Number(cx.toFixed(1)), Number(cy.toFixed(1))],
        });
        return {
          masc,
          ehCorporal: masc.id_regiao === 'mascara_corporal',
          cx,
          cy,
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

    // ETAPA 6: Proporções Corporais + Remapeamento Inverso
    if (motorHabilitado('proporcoes_corporais', true) && transformacoes.length > 0) {
      onProgress(35, '6/15 Executando proporções corporais e interpolação bilinear');
      motoresExecutados.push('proporcoes_corporais');
      funcoesExecutadas.push('aplicarRestricoesSeguranca');
      const blocos = 4;
      const linhasPorBloco = Math.ceil(h / blocos);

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
              let pesoEspecificoAcum = 0;
              for (const tr of transformacoesEspecificas) {
                const raw = tr.mapa[idx];
                const tol = clamp(tr.masc.tolerancia, 0, 0.8);
                if (raw <= tol) continue;
                const norm = clamp((raw - tol) / Math.max(1e-5, 1.0 - tol), 0, 1);
                const hermite = norm * norm * (3 - 2 * norm);
                const suav = clamp(tr.masc.suavizacao_borda, 0, 1);
                const pesoBase = (1 - suav) * norm + suav * hermite;
                const pesoFinal = pesoBase * (1 - prot);
                if (pesoFinal > 0.001) {
                  pesoEspecificoAcum = Math.min(1, pesoEspecificoAcum + pesoBase);
                  const alvoX = tr.cx + (x - tr.cx) / tr.escalaX;
                  const alvoY = tr.cy + (y - tr.cy - tr.deslocY) / tr.escalaY;
                  srcX += pesoFinal * (alvoX - x);
                  srcY += pesoFinal * (alvoY - y);
                }
              }
              if (transformacaoCorporal && pesoEspecificoAcum < 0.99) {
                const raw = transformacaoCorporal.mapa[idx];
                const tol = clamp(transformacaoCorporal.masc.tolerancia, 0, 0.8);
                if (raw > tol) {
                  const norm = clamp((raw - tol) / Math.max(1e-5, 1.0 - tol), 0, 1);
                  const hermite = norm * norm * (3 - 2 * norm);
                  const suav = clamp(transformacaoCorporal.masc.suavizacao_borda, 0, 1);
                  const pesoBase = (1 - suav) * norm + suav * hermite;
                  const pesoFinal = pesoBase * (1 - prot) * (1 - pesoEspecificoAcum);
                  if (pesoFinal > 0.001) {
                    const alvoX = transformacaoCorporal.cx + (x - transformacaoCorporal.cx) / transformacaoCorporal.escalaX;
                    const alvoY = transformacaoCorporal.cy + (y - transformacaoCorporal.cy - transformacaoCorporal.deslocY) / transformacaoCorporal.escalaY;
                    srcX += pesoFinal * (alvoX - x);
                    srcY += pesoFinal * (alvoY - y);
                  }
                }
              }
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
        onProgress(35 + Math.round(((b + 1) / blocos) * 20), '6/15 Remapeamento geométrico em blocos');
        await new Promise((r) => setTimeout(r, 8));
      }
      operacoesExecutadas.push(`Proporções corporais aplicadas em ${transformacoes.length} região(ões)`);
      sequencia.push('6. Proporções corporais expandidas e interpolação bilinear');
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
    if (temPeleAlvo && skinMap && motorHabilitado('reconstrucao_pele', true)) {
      onProgress(74, '8/15 Aplicando filtro bilateral e equalização luminosa de pele');
      const resPele = executarReconstrucaoPeleWeb(dstData, w, h, mapaPeleAlvo, mapaProtecao, skinMap, {
        uniformizacaoTom: lerNum(cfgPele, 'uniformizacao_tom', 0.55),
        suavizacaoBilateral: lerNum(cfgPele, 'suavizacao_bilateral', 0.45) * clamp(intensidadeGlobal, 0.2, 1.3),
        preservacaoTextura: lerNum(cfgPele, 'preservacao_textura', 0.82),
        equalizacaoIluminacao: lerNum(cfgPele, 'equalizacao_iluminacao', 0.38),
      });
      motoresExecutados.push('reconstrucao_pele');
      funcoesExecutadas.push('executarReconstrucaoPeleWeb');
      operacoesExecutadas.push(`Tratamento de pele bilateral YCbCr e luz aplicado (${resPele.pixelsAlterados} pixels)`);
      sequencia.push('8. Reconstrução da pele facial/corporal anti-plastificação');
      await new Promise((r) => setTimeout(r, 8));
    }

    // ETAPA 9: Motor de Cabelo
    const cfgCab = (enginesConfig?.cabelo?.parametros || profile.motores?.cabelo) as Record<string, unknown> | undefined;
    if (mapaCabelo && motorHabilitado('cabelo', true)) {
      onProgress(84, '9/15 Executando motor capilar (tonalidade e definição de fios)');
      const resCab = executarMotorCabeloWeb(dstData, w, h, mapaCabelo, mapaProtecao, {
        direcaoEtaria,
        intensidadeCor: lerNum(cfgCab, 'intensidade_cor', 0.35) * clamp(intensidadeGlobal, 0.2, 1.3),
        reducaoFiosBrancos: lerNum(cfgCab, 'reducao_fios_brancos', 0.5) * clamp(intensidadeGlobal, 0.2, 1.3),
        prateamentoProgressivo: lerNum(cfgCab, 'prateamento_progressivo', 0) * clamp(intensidadeGlobal, 0.2, 1.3),
        definicaoFios: lerNum(cfgCab, 'definicao_fios', 0.45),
      });
      motoresExecutados.push('cabelo');
      funcoesExecutadas.push('executarMotorCabeloWeb');
      operacoesExecutadas.push(`Motor capilar (${direcaoEtaria}) aplicado (${resCab.pixelsAlterados} pixels com brilho preservado)`);
      sequencia.push(`9. Motor capilar (${direcaoEtaria}) com preservação de brilho especular`);
      await new Promise((r) => setTimeout(r, 8));
    }

    // ETAPA 10: Reconstrução Conservadora de Detalhes
    const mapaDetalhes = combinarMapasPorIds(editaveis, mapasPorRegiao, IDS_DETALHES, w * h);
    const cfgDet = (enginesConfig?.reconstrucao_detalhes?.parametros || profile.motores?.reconstrucao_detalhes) as Record<string, unknown> | undefined;
    if (mapaDetalhes && motorHabilitado('reconstrucao_detalhes', true)) {
      onProgress(92, '10/15 Auditando informação real para reconstrução de detalhes');
      const resDet = executarReconstrucaoDetalhesWeb(dstData, w, h, mapaDetalhes, mapaProtecao, {
        nitidezOlhosLabios: lerNum(cfgDet, 'nitidez_olhos_labios', 0.45),
        contrasteMicrodetalhes: lerNum(cfgDet, 'contraste_microdetalhes', 0.35),
      });
      if (resDet.executado) {
        motoresExecutados.push('reconstrucao_detalhes');
        funcoesExecutadas.push('executarReconstrucaoDetalhesWeb');
        operacoesExecutadas.push(`Reconstrução conservadora de detalhes (${resDet.pixelsAlterados} pixels reais realçados)`);
        sequencia.push('10. Reconstrução de detalhes baseada em informação verificada');
      } else if (resDet.limitacao) {
        limitacoesInformacao.push(resDet.limitacao);
        avisos.push(resDet.limitacao);
      }
    }

    // ETAPA 12: Proteção absoluta dos pixels bloqueados (reforço final bit a bit)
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
    const avaliacaoQualidade = avaliarQualidadeWeb(
      srcData,
      dstData,
      w,
      h,
      mapaEditavelGeral,
      mapaProtecao,
      tempoFinalMs,
      buffersEstimadosKb,
    );
    funcoesExecutadas.push('avaliarQualidadeWeb');
    sequencia.push('12. Preservação absoluta das regiões bloqueadas e fora da máscara');
    sequencia.push('14. Avaliação objetiva de qualidade e geração do relatório técnico');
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
        limitacoes_informacao: limitacoesInformacao,
        avaliacao_qualidade: avaliacaoQualidade,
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
