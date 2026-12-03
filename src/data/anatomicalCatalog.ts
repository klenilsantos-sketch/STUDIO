import type { AnatomicalRegionDef, JointPointState, MaskRegionState } from '../types/studio';

export const SAMPLE_PHOTOS = [
  {
    id: 'frontal',
    nome: 'Frontal',
    posturaSugerida: 'frente',
    url: '/src/assets/images/sample_frontal_person_1796297154176.jpg',
  },
  {
    id: 'tres_quartos',
    nome: 'Três Quartos',
    posturaSugerida: 'tres_quartos',
    url: '/src/assets/images/sample_three_quarter_person_1796297154850.jpg',
  },
  {
    id: 'costas',
    nome: 'Costas',
    posturaSugerida: 'costas',
    url: '/src/assets/images/pose_costas_referencia_1796307321641.jpg',
  },
  {
    id: 'perfil',
    nome: 'Perfil',
    posturaSugerida: 'perfil',
    url: '/src/assets/images/pose_perfil_referencia_1796307323142.jpg',
  },
  {
    id: 'sentada',
    nome: 'Sentada',
    posturaSugerida: 'sentada',
    url: '/src/assets/images/pose_sentada_referencia_1796307322365.jpg',
  },
  {
    id: 'bracos_levantados',
    nome: 'Braços Levantados',
    posturaSugerida: 'bracos_levantados',
    url: '/src/assets/images/pose_bracos_levantados_1796307328210.jpg',
  },
];

export const POSTURAS_CORPORAIS = [
  { id: 'frente', nome: 'Pessoa de frente' },
  { id: 'costas', nome: 'Pessoa de costas' },
  { id: 'perfil', nome: 'Pessoa de perfil' },
  { id: 'tres_quartos', nome: 'Pessoa em três quartos' },
  { id: 'sentada', nome: 'Pessoa sentada' },
  { id: 'agachada', nome: 'Pessoa agachada' },
  { id: 'deitada', nome: 'Pessoa deitada' },
  { id: 'bracos_levantados', nome: 'Braços levantados' },
  { id: 'bracos_abaixados', nome: 'Braços abaixados' },
  { id: 'pernas_abertas', nome: 'Pernas abertas' },
  { id: 'pernas_fechadas', nome: 'Pernas fechadas' },
];

export const REGIOES_ESQUELETO_MEMBROS: AnatomicalRegionDef[] = [
  { id_regiao: 'cabeca', nome_exibicao: 'Cabeça', camada: 'esqueleto', cor_rgb: [239, 68, 68], lado: 'centro', grupo_parametro: 'cabeca', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['cranio', 'rosto', 'pescoco'] },
  { id_regiao: 'rosto', nome_exibicao: 'Rosto', camada: 'esqueleto', cor_rgb: [249, 115, 22], lado: 'centro', grupo_parametro: 'rosto', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['cabeca', 'cranio'] },
  { id_regiao: 'cranio', nome_exibicao: 'Crânio', camada: 'esqueleto', cor_rgb: [245, 158, 11], lado: 'centro', grupo_parametro: 'cabeca', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['cabeca', 'rosto'] },
  { id_regiao: 'pescoco', nome_exibicao: 'Pescoço', camada: 'esqueleto', cor_rgb: [234, 179, 8], lado: 'centro', grupo_parametro: 'pescoco', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['cabeca', 'tronco'] },
  { id_regiao: 'tronco', nome_exibicao: 'Tronco', camada: 'esqueleto', cor_rgb: [132, 204, 22], lado: 'centro', grupo_parametro: 'tronco', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['pescoco', 'regiao_toracica', 'regiao_abdominal', 'pelve'] },
  { id_regiao: 'ombro_esquerdo', nome_exibicao: 'Ombro esquerdo', camada: 'esqueleto', cor_rgb: [34, 197, 94], lado: 'esquerdo', grupo_parametro: 'ombros', visivel_em_posturas: ['frente', 'costas', 'tres_quartos', 'sentada', 'agachada', 'deitada', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['tronco', 'braco_esquerdo'] },
  { id_regiao: 'ombro_direito', nome_exibicao: 'Ombro direito', camada: 'esqueleto', cor_rgb: [16, 185, 129], lado: 'direito', grupo_parametro: 'ombros', visivel_em_posturas: ['frente', 'costas', 'tres_quartos', 'sentada', 'agachada', 'deitada', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['tronco', 'braco_direito'] },
  { id_regiao: 'braco_esquerdo', nome_exibicao: 'Braço esquerdo', camada: 'esqueleto', cor_rgb: [20, 184, 166], lado: 'esquerdo', grupo_parametro: 'bracos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['ombro_esquerdo', 'cotovelo_esquerdo'] },
  { id_regiao: 'braco_direito', nome_exibicao: 'Braço direito', camada: 'esqueleto', cor_rgb: [6, 182, 212], lado: 'direito', grupo_parametro: 'bracos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['ombro_direito', 'cotovelo_direito'] },
  { id_regiao: 'cotovelo_esquerdo', nome_exibicao: 'Cotovelo esquerdo', camada: 'esqueleto', cor_rgb: [14, 165, 233], lado: 'esquerdo', grupo_parametro: 'bracos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['braco_esquerdo', 'antebraco_esquerdo'] },
  { id_regiao: 'cotovelo_direito', nome_exibicao: 'Cotovelo direito', camada: 'esqueleto', cor_rgb: [59, 130, 246], lado: 'direito', grupo_parametro: 'bracos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['braco_direito', 'antebraco_direito'] },
  { id_regiao: 'antebraco_esquerdo', nome_exibicao: 'Antebraço esquerdo', camada: 'esqueleto', cor_rgb: [99, 102, 241], lado: 'esquerdo', grupo_parametro: 'antebracos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['cotovelo_esquerdo', 'punho_esquerdo'] },
  { id_regiao: 'antebraco_direito', nome_exibicao: 'Antebraço direito', camada: 'esqueleto', cor_rgb: [139, 92, 246], lado: 'direito', grupo_parametro: 'antebracos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['cotovelo_direito', 'punho_direito'] },
  { id_regiao: 'punho_esquerdo', nome_exibicao: 'Punho esquerdo', camada: 'esqueleto', cor_rgb: [168, 85, 247], lado: 'esquerdo', grupo_parametro: 'antebracos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['antebraco_esquerdo', 'mao_esquerda'] },
  { id_regiao: 'punho_direito', nome_exibicao: 'Punho direito', camada: 'esqueleto', cor_rgb: [217, 70, 239], lado: 'direito', grupo_parametro: 'antebracos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['antebraco_direito', 'mao_direita'] },
  { id_regiao: 'mao_esquerda', nome_exibicao: 'Mão esquerda', camada: 'esqueleto', cor_rgb: [236, 72, 153], lado: 'esquerdo', grupo_parametro: 'maos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['punho_esquerdo'] },
  { id_regiao: 'mao_direita', nome_exibicao: 'Mão direita', camada: 'esqueleto', cor_rgb: [244, 63, 94], lado: 'direito', grupo_parametro: 'maos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['punho_direito'] },
  { id_regiao: 'regiao_toracica', nome_exibicao: 'Região torácica', camada: 'esqueleto', cor_rgb: [220, 38, 38], lado: 'centro', grupo_parametro: 'tronco', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['pescoco', 'tronco', 'regiao_abdominal'] },
  { id_regiao: 'regiao_abdominal', nome_exibicao: 'Região abdominal', camada: 'esqueleto', cor_rgb: [234, 88, 12], lado: 'centro', grupo_parametro: 'tronco', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['regiao_toracica', 'pelve'] },
  { id_regiao: 'pelve', nome_exibicao: 'Pelve', camada: 'esqueleto', cor_rgb: [217, 119, 6], lado: 'centro', grupo_parametro: 'pelve', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['regiao_abdominal', 'quadril_esquerdo', 'quadril_direito'] },
  { id_regiao: 'quadril_esquerdo', nome_exibicao: 'Quadril esquerdo', camada: 'esqueleto', cor_rgb: [101, 163, 13], lado: 'esquerdo', grupo_parametro: 'quadris', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['pelve', 'coxa_esquerda'] },
  { id_regiao: 'quadril_direito', nome_exibicao: 'Quadril direito', camada: 'esqueleto', cor_rgb: [22, 163, 74], lado: 'direito', grupo_parametro: 'quadris', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['pelve', 'coxa_direita'] },
  { id_regiao: 'coxa_esquerda', nome_exibicao: 'Coxa esquerda', camada: 'esqueleto', cor_rgb: [5, 150, 105], lado: 'esquerdo', grupo_parametro: 'coxas', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada', 'pernas_abertas', 'pernas_fechadas'], conectada_com: ['quadril_esquerdo', 'joelho_esquerdo'] },
  { id_regiao: 'coxa_direita', nome_exibicao: 'Coxa direita', camada: 'esqueleto', cor_rgb: [13, 148, 136], lado: 'direito', grupo_parametro: 'coxas', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada', 'pernas_abertas', 'pernas_fechadas'], conectada_com: ['quadril_direito', 'joelho_direito'] },
  { id_regiao: 'joelho_esquerdo', nome_exibicao: 'Joelho esquerdo', camada: 'esqueleto', cor_rgb: [8, 145, 178], lado: 'esquerdo', grupo_parametro: 'joelhos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['coxa_esquerda', 'perna_esquerda'] },
  { id_regiao: 'joelho_direito', nome_exibicao: 'Joelho direito', camada: 'esqueleto', cor_rgb: [2, 132, 199], lado: 'direito', grupo_parametro: 'joelhos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['coxa_direita', 'perna_direita'] },
  { id_regiao: 'perna_esquerda', nome_exibicao: 'Perna esquerda', camada: 'esqueleto', cor_rgb: [37, 99, 235], lado: 'esquerdo', grupo_parametro: 'pernas', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada', 'pernas_abertas', 'pernas_fechadas'], conectada_com: ['joelho_esquerdo', 'tornozelo_esquerdo'] },
  { id_regiao: 'perna_direita', nome_exibicao: 'Perna direita', camada: 'esqueleto', cor_rgb: [79, 70, 229], lado: 'direito', grupo_parametro: 'pernas', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada', 'pernas_abertas', 'pernas_fechadas'], conectada_com: ['joelho_direito', 'tornozelo_direito'] },
  { id_regiao: 'tornozelo_esquerdo', nome_exibicao: 'Tornozelo esquerdo', camada: 'esqueleto', cor_rgb: [124, 58, 237], lado: 'esquerdo', grupo_parametro: 'tornozelos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['perna_esquerda', 'pe_esquerdo'] },
  { id_regiao: 'tornozelo_direito', nome_exibicao: 'Tornozelo direito', camada: 'esqueleto', cor_rgb: [147, 51, 234], lado: 'direito', grupo_parametro: 'tornozelos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['perna_direita', 'pe_direito'] },
  { id_regiao: 'pe_esquerdo', nome_exibicao: 'Pé esquerdo', camada: 'esqueleto', cor_rgb: [192, 38, 211], lado: 'esquerdo', grupo_parametro: 'pes', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['tornozelo_esquerdo'] },
  { id_regiao: 'pe_direito', nome_exibicao: 'Pé direito', camada: 'esqueleto', cor_rgb: [219, 39, 119], lado: 'direito', grupo_parametro: 'pes', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['tornozelo_direito'] },
];

export const REGIOES_MUSCULARES_EXTERNAS: AnatomicalRegionDef[] = [
  { id_regiao: 'peitoral_externa', nome_exibicao: 'Região peitoral externa', camada: 'muscular', cor_rgb: [251, 113, 133], lado: 'centro', grupo_parametro: 'tronco', visivel_em_posturas: ['frente', 'tres_quartos', 'sentada', 'deitada'], conectada_com: ['regiao_ombros', 'abdominal_superior'] },
  { id_regiao: 'abdominal_superior', nome_exibicao: 'Região abdominal superior', camada: 'muscular', cor_rgb: [251, 146, 60], lado: 'centro', grupo_parametro: 'tronco', visivel_em_posturas: ['frente', 'tres_quartos', 'sentada', 'deitada'], conectada_com: ['peitoral_externa', 'abdominal_inferior'] },
  { id_regiao: 'abdominal_inferior', nome_exibicao: 'Região abdominal inferior', camada: 'muscular', cor_rgb: [250, 204, 21], lado: 'centro', grupo_parametro: 'tronco', visivel_em_posturas: ['frente', 'tres_quartos', 'sentada', 'deitada'], conectada_com: ['abdominal_superior', 'regiao_quadris'] },
  { id_regiao: 'lateral_tronco', nome_exibicao: 'Região lateral do tronco', camada: 'muscular', cor_rgb: [163, 230, 53], lado: 'bilateral', grupo_parametro: 'tronco', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos'], conectada_com: ['peitoral_externa', 'dorsal_superior', 'regiao_quadris'] },
  { id_regiao: 'dorsal_superior', nome_exibicao: 'Região dorsal superior', camada: 'muscular', cor_rgb: [74, 222, 128], lado: 'centro', grupo_parametro: 'tronco', visivel_em_posturas: ['costas', 'perfil', 'tres_quartos'], conectada_com: ['regiao_ombros', 'dorsal_inferior'] },
  { id_regiao: 'dorsal_inferior', nome_exibicao: 'Região dorsal inferior', camada: 'muscular', cor_rgb: [52, 211, 153], lado: 'centro', grupo_parametro: 'tronco', visivel_em_posturas: ['costas', 'perfil', 'tres_quartos'], conectada_com: ['dorsal_superior', 'lombar'] },
  { id_regiao: 'lombar', nome_exibicao: 'Região lombar', camada: 'muscular', cor_rgb: [45, 212, 191], lado: 'centro', grupo_parametro: 'tronco', visivel_em_posturas: ['costas', 'perfil', 'tres_quartos'], conectada_com: ['dorsal_inferior', 'glutea_externa_esquerda', 'glutea_externa_direita'] },
  { id_regiao: 'regiao_ombros', nome_exibicao: 'Região dos ombros', camada: 'muscular', cor_rgb: [34, 211, 238], lado: 'bilateral', grupo_parametro: 'ombros', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['regiao_biceps'] },
  { id_regiao: 'regiao_biceps', nome_exibicao: 'Região dos bíceps', camada: 'muscular', cor_rgb: [56, 189, 248], lado: 'bilateral', grupo_parametro: 'bracos', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['regiao_ombros', 'regiao_antebracos'] },
  { id_regiao: 'regiao_triceps', nome_exibicao: 'Região dos tríceps', camada: 'muscular', cor_rgb: [96, 165, 250], lado: 'bilateral', grupo_parametro: 'bracos', visivel_em_posturas: ['costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['regiao_ombros', 'regiao_antebracos'] },
  { id_regiao: 'regiao_antebracos', nome_exibicao: 'Região dos antebraços', camada: 'muscular', cor_rgb: [129, 140, 248], lado: 'bilateral', grupo_parametro: 'antebracos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'bracos_levantados', 'bracos_abaixados'], conectada_com: ['regiao_biceps', 'regiao_triceps'] },
  { id_regiao: 'regiao_quadris', nome_exibicao: 'Região dos quadris', camada: 'muscular', cor_rgb: [167, 139, 250], lado: 'bilateral', grupo_parametro: 'quadris', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos'], conectada_com: ['abdominal_inferior', 'coxas_laterais'] },
  { id_regiao: 'glutea_externa_esquerda', nome_exibicao: 'Região glútea externa esquerda', camada: 'muscular', cor_rgb: [192, 132, 252], lado: 'esquerdo', grupo_parametro: 'quadris', visivel_em_posturas: ['costas', 'perfil', 'tres_quartos'], conectada_com: ['lombar', 'coxas_posteriores'] },
  { id_regiao: 'glutea_externa_direita', nome_exibicao: 'Região glútea externa direita', camada: 'muscular', cor_rgb: [232, 121, 249], lado: 'direito', grupo_parametro: 'quadris', visivel_em_posturas: ['costas', 'perfil', 'tres_quartos'], conectada_com: ['lombar', 'coxas_posteriores'] },
  { id_regiao: 'coxas_anteriores', nome_exibicao: 'Região das coxas anteriores', camada: 'muscular', cor_rgb: [244, 114, 182], lado: 'bilateral', grupo_parametro: 'coxas', visivel_em_posturas: ['frente', 'tres_quartos', 'sentada'], conectada_com: ['regiao_quadris', 'regiao_joelhos'] },
  { id_regiao: 'coxas_posteriores', nome_exibicao: 'Região das coxas posteriores', camada: 'muscular', cor_rgb: [248, 113, 113], lado: 'bilateral', grupo_parametro: 'coxas', visivel_em_posturas: ['costas', 'perfil', 'tres_quartos'], conectada_com: ['glutea_externa_esquerda', 'glutea_externa_direita'] },
  { id_regiao: 'coxas_laterais', nome_exibicao: 'Região das coxas laterais', camada: 'muscular', cor_rgb: [253, 186, 116], lado: 'bilateral', grupo_parametro: 'coxas', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos'], conectada_com: ['regiao_quadris', 'regiao_joelhos'] },
  { id_regiao: 'regiao_joelhos', nome_exibicao: 'Região dos joelhos', camada: 'muscular', cor_rgb: [253, 224, 71], lado: 'bilateral', grupo_parametro: 'joelhos', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada'], conectada_com: ['coxas_anteriores', 'pernas_anteriores'] },
  { id_regiao: 'regiao_panturrilhas', nome_exibicao: 'Região das panturrilhas', camada: 'muscular', cor_rgb: [190, 242, 100], lado: 'bilateral', grupo_parametro: 'pernas', visivel_em_posturas: ['costas', 'perfil', 'tres_quartos'], conectada_com: ['regiao_joelhos', 'pernas_posteriores'] },
  { id_regiao: 'pernas_anteriores', nome_exibicao: 'Região das pernas anteriores', camada: 'muscular', cor_rgb: [134, 239, 172], lado: 'bilateral', grupo_parametro: 'pernas', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada'], conectada_com: ['regiao_joelhos'] },
  { id_regiao: 'pernas_posteriores', nome_exibicao: 'Região das pernas posteriores', camada: 'muscular', cor_rgb: [103, 232, 249], lado: 'bilateral', grupo_parametro: 'pernas', visivel_em_posturas: ['costas', 'perfil', 'tres_quartos'], conectada_com: ['regiao_panturrilhas'] },
];

export const REGIOES_FACIAIS_DETALHES: AnatomicalRegionDef[] = [
  { id_regiao: 'pele_rosto', nome_exibicao: 'Pele geral do rosto', camada: 'facial', cor_rgb: [251, 146, 120], lado: 'centro', grupo_parametro: 'rosto', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['testa', 'bochechas', 'queixo_mandibula'] },
  { id_regiao: 'testa', nome_exibicao: 'Testa (linhas horizontais)', camada: 'facial', cor_rgb: [245, 158, 66], lado: 'centro', grupo_parametro: 'rosto', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['pele_rosto', 'sobrancelhas'] },
  { id_regiao: 'regiao_olhos', nome_exibicao: 'Região dos olhos e olheiras', camada: 'facial', cor_rgb: [56, 189, 248], lado: 'bilateral', grupo_parametro: 'rosto', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['sobrancelhas', 'bochechas'] },
  { id_regiao: 'sobrancelhas', nome_exibicao: 'Sobrancelhas', camada: 'facial', cor_rgb: [168, 85, 247], lado: 'bilateral', grupo_parametro: 'rosto', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['testa', 'regiao_olhos'] },
  { id_regiao: 'nariz', nome_exibicao: 'Nariz', camada: 'facial', cor_rgb: [249, 115, 22], lado: 'centro', grupo_parametro: 'rosto', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['regiao_olhos', 'bochechas', 'labios'] },
  { id_regiao: 'bochechas', nome_exibicao: 'Bochechas e sulco nasolabial', camada: 'facial', cor_rgb: [244, 114, 182], lado: 'bilateral', grupo_parametro: 'rosto', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['pele_rosto', 'nariz', 'queixo_mandibula'] },
  { id_regiao: 'labios', nome_exibicao: 'Lábios', camada: 'facial', cor_rgb: [225, 29, 72], lado: 'centro', grupo_parametro: 'rosto', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['nariz', 'queixo_mandibula'] },
  { id_regiao: 'queixo_mandibula', nome_exibicao: 'Queixo e mandíbula', camada: 'facial', cor_rgb: [234, 179, 8], lado: 'centro', grupo_parametro: 'rosto', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['bochechas', 'labios', 'contorno_facial'] },
  { id_regiao: 'orelhas', nome_exibicao: 'Orelhas', camada: 'facial', cor_rgb: [163, 230, 53], lado: 'bilateral', grupo_parametro: 'cabeca', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['contorno_facial'] },
  { id_regiao: 'contorno_facial', nome_exibicao: 'Contorno facial e transição', camada: 'facial', cor_rgb: [20, 184, 166], lado: 'centro', grupo_parametro: 'rosto', visivel_em_posturas: ['frente', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['pele_rosto', 'queixo_mandibula'] },
];

export const REGIOES_CAPILARES: AnatomicalRegionDef[] = [
  { id_regiao: 'cabelo_contorno', nome_exibicao: 'Cabelo inteiro / contorno capilar', camada: 'cabelo', cor_rgb: [120, 113, 108], lado: 'centro', grupo_parametro: 'cabeca', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['cabelo_volume_topo', 'cabelo_fios_laterais'] },
  { id_regiao: 'cabelo_volume_topo', nome_exibicao: 'Volume superior do cabelo', camada: 'cabelo', cor_rgb: [161, 98, 7], lado: 'centro', grupo_parametro: 'cabeca', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['cabelo_contorno'] },
  { id_regiao: 'cabelo_fios_laterais', nome_exibicao: 'Fios laterais e pontas do cabelo', camada: 'cabelo', cor_rgb: [180, 83, 9], lado: 'bilateral', grupo_parametro: 'cabeca', visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada'], conectada_com: ['cabelo_contorno'] },
];

export const MASCARA_CORPORAL_BASE: AnatomicalRegionDef = {
  id_regiao: 'mascara_corporal',
  nome_exibicao: 'Máscara corporal (onde está o corpo)',
  camada: 'corporal',
  cor_rgb: [37, 99, 235],
  lado: 'centro',
  grupo_parametro: 'tronco',
  visivel_em_posturas: ['frente', 'costas', 'perfil', 'tres_quartos', 'sentada', 'agachada', 'deitada', 'bracos_levantados', 'bracos_abaixados', 'pernas_abertas', 'pernas_fechadas'],
  conectada_com: ['cabeca', 'tronco', 'pelve'],
};

export const TODAS_REGIOES: AnatomicalRegionDef[] = [
  MASCARA_CORPORAL_BASE,
  ...REGIOES_ESQUELETO_MEMBROS,
  ...REGIOES_MUSCULARES_EXTERNAS,
  ...REGIOES_FACIAIS_DETALHES,
  ...REGIOES_CAPILARES,
];

export type EtapaSequenciaId = 'corpo_inteiro' | 'articulacoes' | 'muscular' | 'esqueleto' | 'facial_cabelo';

export interface EtapaSequenciaDef {
  id: EtapaSequenciaId;
  numero: number;
  titulo: string;
  tituloCurto: string;
  descricao: string;
}

export const ETAPAS_SEQUENCIA_GUIADA: EtapaSequenciaDef[] = [
  {
    id: 'corpo_inteiro',
    numero: 1,
    titulo: 'Máscara 1 — Corpo inteiro',
    tituloCurto: 'Corpo inteiro',
    descricao: 'Pinte sobre a fotografia onde está o corpo inteiro que será editado.',
  },
  {
    id: 'articulacoes',
    numero: 2,
    titulo: 'Máscara 2 — Articulações do corpo',
    tituloCurto: 'Articulações',
    descricao: 'Posicione cada ponto anatômico com nome sobre a foto (cabeça, ombro, cotovelo, quadril, joelho, tornozelo/pé).',
  },
  {
    id: 'muscular',
    numero: 3,
    titulo: 'Máscara 3 — Músculos (esquerdo e direito)',
    tituloCurto: 'Músculos',
    descricao: 'Pinte as regiões musculares visíveis: peito, músculo do braço (bíceps/tríceps), glúteo/bunda esquerdo e direito, coxas e pernas.',
  },
  {
    id: 'esqueleto',
    numero: 4,
    titulo: 'Máscara 4 — Membros e cabeça',
    tituloCurto: 'Membros e cabeça',
    descricao: 'Pinte cada membro individualmente (cabeça, braço esquerdo/direito, perna esquerda/direita, coxa, pé).',
  },
  {
    id: 'facial_cabelo',
    numero: 5,
    titulo: 'Máscara 5 — Rosto, Pele, Cabelo e Detalhes',
    tituloCurto: 'Rosto e Cabelo',
    descricao: 'Pinte pele do rosto, testa, região dos olhos, bochechas, lábios, mandíbula e cabelo para rejuvenescimento e reconstrução detalhada.',
  },
];

export function obterRegioesPorCamadaEPostura(
  camada: 'muscular' | 'esqueleto' | 'facial' | 'cabelo',
  posturaId: string,
): AnatomicalRegionDef[] {
  const base =
    camada === 'muscular'
      ? REGIOES_MUSCULARES_EXTERNAS
      : camada === 'esqueleto'
        ? REGIOES_ESQUELETO_MEMBROS
        : camada === 'facial'
          ? REGIOES_FACIAIS_DETALHES
          : REGIOES_CAPILARES;
  const filtradas = base.filter(
    (r) => r.visivel_em_posturas.length === 0 || r.visivel_em_posturas.includes(posturaId),
  );
  return filtradas.length > 0 ? filtradas : base;
}

export function obterSequenciaMascarasGuiada(posturaId: string): AnatomicalRegionDef[] {
  const especificas = [
    ...REGIOES_MUSCULARES_EXTERNAS,
    ...REGIOES_ESQUELETO_MEMBROS,
    ...REGIOES_FACIAIS_DETALHES,
    ...REGIOES_CAPILARES,
  ].filter(
    (r) => r.visivel_em_posturas.length === 0 || r.visivel_em_posturas.includes(posturaId),
  );
  return [MASCARA_CORPORAL_BASE, ...especificas];
}

export const ARTICULACOES_INICIAIS: JointPointState[] = [
  { id_ponto: 'centro_cabeca', nome_exibicao: 'Centro da cabeça', lado: 'centro', regiao_associada: 'cabeca', x: 0.50, y: 0.13, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'base_cabeca', nome_exibicao: 'Base da cabeça', lado: 'centro', regiao_associada: 'rosto', x: 0.50, y: 0.19, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'pescoco', nome_exibicao: 'Pescoço', lado: 'centro', regiao_associada: 'pescoco', x: 0.50, y: 0.23, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'ombro_esquerdo', nome_exibicao: 'Ombro esquerdo', lado: 'esquerdo', regiao_associada: 'ombro_esquerdo', x: 0.62, y: 0.28, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'ombro_direito', nome_exibicao: 'Ombro direito', lado: 'direito', regiao_associada: 'ombro_direito', x: 0.38, y: 0.28, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'cotovelo_esquerdo', nome_exibicao: 'Cotovelo esquerdo', lado: 'esquerdo', regiao_associada: 'cotovelo_esquerdo', x: 0.65, y: 0.40, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'cotovelo_direito', nome_exibicao: 'Cotovelo direito', lado: 'direito', regiao_associada: 'cotovelo_direito', x: 0.35, y: 0.40, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'punho_esquerdo', nome_exibicao: 'Punho esquerdo', lado: 'esquerdo', regiao_associada: 'punho_esquerdo', x: 0.67, y: 0.52, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'punho_direito', nome_exibicao: 'Punho direito', lado: 'direito', regiao_associada: 'punho_direito', x: 0.33, y: 0.52, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'centro_torax', nome_exibicao: 'Centro do tórax', lado: 'centro', regiao_associada: 'regiao_toracica', x: 0.50, y: 0.31, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'centro_tronco', nome_exibicao: 'Centro do tronco', lado: 'centro', regiao_associada: 'tronco', x: 0.50, y: 0.38, precisao: 1.0, bloqueado: false, excluido: false },
  { id_regiao: 'regiao_abdominal', id_ponto: 'regiao_abdominal', nome_exibicao: 'Região abdominal', lado: 'centro', regiao_associada: 'regiao_abdominal', x: 0.50, y: 0.45, precisao: 1.0, bloqueado: false, excluido: false } as JointPointState,
  { id_ponto: 'pelve', nome_exibicao: 'Pelve', lado: 'centro', regiao_associada: 'pelve', x: 0.50, y: 0.52, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'quadril_esquerdo', nome_exibicao: 'Quadril esquerdo', lado: 'esquerdo', regiao_associada: 'quadril_esquerdo', x: 0.57, y: 0.53, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'quadril_direito', nome_exibicao: 'Quadril direito', lado: 'direito', regiao_associada: 'quadril_direito', x: 0.43, y: 0.53, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'joelho_esquerdo', nome_exibicao: 'Joelho esquerdo', lado: 'esquerdo', regiao_associada: 'joelho_esquerdo', x: 0.56, y: 0.72, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'joelho_direito', nome_exibicao: 'Joelho direito', lado: 'direito', regiao_associada: 'joelho_direito', x: 0.44, y: 0.72, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'tornozelo_esquerdo', nome_exibicao: 'Tornozelo / Pé esquerdo', lado: 'esquerdo', regiao_associada: 'tornozelo_esquerdo', x: 0.56, y: 0.89, precisao: 1.0, bloqueado: false, excluido: false },
  { id_ponto: 'tornozelo_direito', nome_exibicao: 'Tornozelo / Pé direito', lado: 'direito', regiao_associada: 'tornozelo_direito', x: 0.44, y: 0.89, precisao: 1.0, bloqueado: false, excluido: false },
];

export function criarEstadoInicialMascaras(): Record<string, MaskRegionState> {
  const mapa: Record<string, MaskRegionState> = {};
  for (const def of TODAS_REGIOES) {
    mapa[def.id_regiao] = {
      id_regiao: def.id_regiao,
      nome_exibicao: def.nome_exibicao,
      camada: def.camada,
      cor_rgb: def.cor_rgb,
      lado: def.lado,
      grupo_parametro: def.grupo_parametro,
      ativa: false,
      bloqueada: false,
      visivel: true,
      modo_visualizacao: 'colorida',
      transparencia: 0.45,
      intensidade: 0.8,
      margem_px: 10,
      margem_proporcional: 0.015,
      suavizacao_borda: 0.6,
      tolerancia: 0.05,
      area_protecao: 0.25,
      limite_deformacao: 0.22,
      centro_x: 0.5,
      centro_y: 0.5,
      raio_x: 0.12,
      raio_y: 0.14,
      concluida: false,
      tracos: [],
    };
  }
  return mapa;
}
