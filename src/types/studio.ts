export type MaskLayerType = 'corporal' | 'esqueleto' | 'muscular' | 'facial' | 'cabelo';
export type MaskToolType = 'pincel_criacao' | 'pincel_remocao' | 'borracha';
export type MaskViewMode = 'colorida' | 'contorno' | 'sobreposta';
export type StudioMode = 'mascara' | 'articulacao';
export type OrientationMode = 'auto' | 'retrato' | 'paisagem';

export interface AnatomicalRegionDef {
  id_regiao: string;
  nome_exibicao: string;
  camada: MaskLayerType;
  cor_rgb: [number, number, number];
  lado: 'centro' | 'esquerdo' | 'direito' | 'bilateral';
  grupo_parametro: string;
  visivel_em_posturas: string[];
  conectada_com: string[];
}

export interface MaskStroke {
  x: number;
  y: number;
  r: number;
  tipo: 'adicionar';
}

export type MaskIdentificationStatus = 'identificada' | 'estimada' | 'parcialmente_visivel' | 'indisponivel';

export interface MaskRegionState {
  id_regiao: string;
  nome_exibicao: string;
  camada: MaskLayerType;
  cor_rgb: [number, number, number];
  lado: string;
  grupo_parametro: string;
  ativa: boolean;
  bloqueada: boolean;
  visivel: boolean;
  modo_visualizacao: MaskViewMode;
  transparencia: number;
  intensidade: number;
  margem_px: number;
  margem_proporcional: number;
  suavizacao_borda: number;
  tolerancia: number;
  area_protecao: number;
  limite_deformacao: number;
  centro_x: number;
  centro_y: number;
  raio_x: number;
  raio_y: number;
  concluida?: boolean;
  confianca?: number;
  origem?: string;
  status_identificacao?: MaskIdentificationStatus;
  motivo_status?: string;
  tracos: MaskStroke[];
}

export interface JointPointState {
  id_ponto: string;
  nome_exibicao: string;
  lado: string;
  regiao_associada: string;
  x: number;
  y: number;
  precisao: number;
  bloqueado: boolean;
  excluido: boolean;
  confianca?: number;
  identificado?: boolean;
  motivo_ausencia?: string;
}

export interface VisionOverlaySettings {
  mostrarContorno: boolean;
  mostrarSilhueta: boolean;
  mostrarEsqueleto: boolean;
  mostrarPontos: boolean;
  mostrarMusculos: boolean;
  mostrarFaciaisECabelo: boolean;
  mostrarMalhaFacial: boolean;
  mostrarRegioesSegmentadas: boolean;
}

export interface RegionAgeParams {
  largura: number;
  altura: number;
  proporcao: number;
  deslocamento_y: number;
  escala: number;
  intensidade: number;
  limite_deformacao: number;
  suavizacao: number;
  interpolacao: string;
}

export interface AgeProfile {
  idade: number;
  rotulo: string;
  personalizado: boolean;
  observacao: string;
  regioes: Record<string, RegionAgeParams>;
  motores?: Record<string, Record<string, unknown>>;
}

export interface QualityDimensionScores {
  confianca_deteccao: number;
  qualidade_segmentacao: number;
  qualidade_transformacao: number;
  preservacao_identidade: number;
  origem_deteccao?: string;
}

export interface MeshIntegrityReport {
  dobras_jacobiano_negativo: number;
  jacobiano_minimo: number;
  integridade_malha_nota: number;
  continuidade_contornos: number;
  consistencia_articular: number;
  vazamento_fora_mascara_px: number;
  metodo_jacobiano?: string;
}

export interface QualityEvaluationReport {
  pontuacao_geral: number;
  classificacao: 'alta_qualidade_cpu' | 'boa_com_ressalvas' | 'revisao_recomendada';
  preservacao_textura_poros: number;
  preservacao_identidade_estrutural: number;
  suavidade_transicoes: number;
  consistencia_iluminacao: number;
  pixels_bloqueados_alterados: number;
  invariancia_areas_bloqueadas: boolean;
  pixels_editados_avaliados: number;
  ssim_estrutural?: number | null;
  tempo_ms: number;
  pico_memoria_kb: number;
  observacoes_honestas: string[];
  pontuacao_dimensoes?: QualityDimensionScores;
  integridade_malha?: MeshIntegrityReport;
  alerta_qualidade_baixa?: boolean;
  motivos_alerta_qualidade?: string[];
}

export interface CapabilityStateMatrix {
  efetivamente_implementada: string[];
  implementada_parcialmente: string[];
  depende_de_modelos_adicionais: string[];
  incompativel_com_hardware_cpu_android: string[];
}

export interface CpuProfileConfig {
  id: 'rapido_cpu' | 'equilibrado_cpu' | 'alta_fidelidade_cpu' | string;
  perfil_ativo?: string;
  nome: string;
  descricao: string;
  max_lado_trabalho_px: number;
  tamanho_bloco_px: number;
  num_threads_cpu: number;
  modo_interpolacao: string;
  liberar_buffers_intermediarios: boolean;
  limite_ram_estimada_mb?: number;
}

export interface CpuOptimizationMetrics {
  blocos_processados: number;
  tamanho_bloco_px: number;
  threads_configuradas?: number;
  opencv_threads_ativo?: boolean;
  foi_redimensionada_trabalho?: boolean;
  escala_trabalho?: number;
  resolucao_original?: [number, number];
  resolucao_trabalho?: [number, number];
  buffers_liberados_total?: number;
  buffers_liberados_objetos?: number;
}

export interface CpuProfileTestResult {
  aprovado: boolean;
  perfil_ativo: string;
  resultados_perfis: Array<{
    perfil_id: string;
    nome: string;
    aprovado: boolean;
    tempo_ms: number;
    pico_memoria_kb: number;
    resolucao_entrada: [number, number];
    resolucao_trabalho: [number, number];
    redimensionamento_adaptativo_testado: boolean;
    escala_adaptativa: number;
    blocos_processados: number;
    tamanho_bloco_px: number;
    threads_configuradas: number;
    opencv_threads_ativo: boolean;
    buffers_liberados: number;
    area_bloqueada_inalterada: boolean;
  }>;
}

export interface TechnicalReport {
  versao_motor?: string;
  bibliotecas_utilizadas: string[];
  versoes_efetivas: Record<string, string>;
  arquivos_executados: string[];
  funcoes_executadas: string[];
  mascaras_utilizadas: string[];
  articulacoes_utilizadas: string[];
  idade_referencia: number | null;
  idade_selecionada: number;
  direcao_etaria?: string;
  parametros_aplicados: Record<string, RegionAgeParams>;
  operacoes_geometricas_realizadas: string[];
  redimensionamentos_realizados: Array<{
    regiao: string;
    escala_x_aplicada: number;
    escala_y_aplicada: number;
    centro_px: [number, number];
  }>;
  interpolacoes_realizadas: string[];
  avisos_restricoes: string[];
  sequencia_processamento: string[];
  resolucao_original: [number, number];
  resolucao_final: [number, number];
  tempo_processamento_ms: number;
  motores_executados?: string[];
  pico_memoria_kb?: number;
  perfil_cpu_aplicado?: CpuProfileConfig;
  otimizacao_cpu?: CpuOptimizationMetrics;
  limitacoes_informacao?: string[];
  parametros_motores_aplicados?: Record<string, unknown>;
  mediapipe_resumo?: {
    detectado: boolean;
    metodo_principal?: string;
    modelos_utilizados?: string[];
    pessoas_detectadas_count?: number;
    pose_detectada: boolean;
    confianca_media?: number;
    face_landmarks_count: number;
    maos_detectadas: number;
    dedos_landmarks_count?: number;
    postura_sugerida?: string | null;
    subpostura_detalhada?: string | null;
    enquadramento?: string;
    articulacoes_identificadas_count?: number;
    articulacoes_nao_identificadas?: Array<{ id_ponto: string; nome_exibicao: string; confianca: number; motivo: string }>;
    regioes_identificadas_count?: number;
    regioes_nao_identificadas?: Array<{ id_regiao: string; nome: string; confianca: number; motivo: string }>;
    regioes_ignoradas_por_ausencia?: string[];
    alimentacao_automatica_motor?: boolean;
    contorno_pontos_count?: number;
    esqueleto_conexoes_count?: number;
    tempo_ms: number;
  } | null;
  avaliacao_qualidade?: QualityEvaluationReport | null;
  transformacao_facial_resumo?: {
    executado: boolean;
    direcao_etaria?: string;
    fonte_ancoras?: string;
    zonas_processadas?: string[];
    pixels_processados?: number;
    pixels_deformados?: number;
    tempo_ms?: number;
  } | null;
  transformacao_corporal_resumo?: {
    fonte_esqueleto?: string;
    total_ossos_reais?: number;
    ossos_ativos?: Array<{
      regiao: string;
      osso: string;
      angulo_graus: number;
      comprimento_px: number;
    }>;
    protecao_fundo_ativa?: boolean;
    proteger_roupas?: number;
    pixels_fundo_protegidos?: number;
    usou_contorno_pessoa?: boolean;
    proporcoes_extra_executado?: boolean;
  } | null;
  pele_multiescala_resumo?: {
    harmonizacao_macro_px?: number;
    poros_preservados?: boolean;
    pixels_alterados?: number;
  } | null;
  cabelo_direcional_resumo?: {
    coerencia_direcional_media?: number;
    angulo_dominante_graus?: number;
    pixels_alterados?: number;
  } | null;
  detalhes_multiescala_resumo?: {
    escalas_aplicadas?: string[];
    pixels_alterados?: number;
    motivo?: string;
  } | null;
  matriz_capacidades?: CapabilityStateMatrix;
}

export interface VisionDetectResponse {
  detectado: boolean;
  mediapipe_ativo: boolean;
  metodo_principal?: string;
  modelos_utilizados?: string[];
  resolucao?: [number, number];
  resolucao_analise?: [number, number];
  pessoas_detectadas_count?: number;
  pessoas_identificadas?: Array<{
    indice: number;
    principal: boolean;
    confianca: number;
    marcos_pose_visiveis: number;
    postura?: string;
    enquadramento?: string;
  }>;
  pose_detectada: boolean;
  pose_visibilidade_media?: number;
  confianca_media?: number;
  face_landmarks_count: number;
  maos_detectadas: number;
  dedos_landmarks_count?: number;
  postura_sugerida?: string;
  subpostura_detalhada?: string;
  enquadramento?: string;
  observacoes_postura?: string[];
  articulacoes_sugeridas: Record<string, { x: number; y: number; confianca?: number; identificado?: boolean }>;
  articulacoes_nao_identificadas?: Array<{
    id_ponto: string;
    nome_exibicao: string;
    confianca: number;
    motivo: string;
  }>;
  mascaras_sugeridas: Record<
    string,
    {
      centro_x: number;
      centro_y: number;
      raio_x: number;
      raio_y: number;
      confianca?: number;
      origem?: string;
      status?: MaskIdentificationStatus;
      motivo_status?: string;
      tracos?: MaskStroke[];
    }
  >;
  regioes_nao_identificadas?: Array<{
    id_regiao: string;
    nome: string;
    confianca: number;
    motivo: string;
  }>;
  camadas_resumo?: Record<string, string[]>;
  esqueleto_conexoes?: Array<{ de: string; para: string; confianca: number }>;
  contorno_pessoa?: Array<[number, number]>;
  pontos_faciais?: {
    total_marcos?: number;
    confianca?: number;
    centro_rosto_norm?: [number, number];
    raios_rosto_norm?: [number, number];
    malha_polilinhas?: Record<string, Array<[number, number]>>;
  };
  tempo_ms: number;
  motivo: string;
}

export interface ErrorReport {
  ocorreu_erro: boolean;
  mensagem?: string;
  nome_erro?: string;
  tipo_erro?: string;
  arquivo_envolvido?: string;
  funcao_envolvida?: string;
  etapa_processamento?: string;
  momento_ocorrencia?: string;
  causa_identificada?: string;
  detalhes_tecnicos?: string;
  possivel_solucao?: string;
}

export interface HistoryConfigItem {
  id: string;
  origem_id: string | null;
  versao: number;
  titulo: string;
  criado_em: string;
  idade_utilizada: number;
  idade_referencia: number | null;
  postura: string;
  parametros: Record<string, RegionAgeParams>;
  mascaras: MaskRegionState[];
  identificacoes_regioes: string[];
  articulacoes: JointPointState[];
  opcoes: Record<string, unknown>;
  bibliotecas_versoes: Record<string, string>;
  sequencia_operacoes: string[];
  relatorio_tecnico: TechnicalReport;
}

export interface ProjectFileMeta {
  caminho: string;
  nome: string;
  categoria: string;
  finalidade: string;
  relacionados: string[];
  tipo_recarga: string;
  par_interface?: string | null;
  par_funcional?: string | null;
  tamanho_bytes: number;
  linhas: number;
  funcoes: string[];
  classes: string[];
  dependencias: string[];
}

export interface BackupEntry {
  id: string;
  categoria: string;
  origem: string;
  motivo: string;
  criado_em: string;
  arquivos: Array<{
    caminho: string;
    sha256: string;
    tamanho_bytes: number;
  }>;
}

export interface CustomFunctionRecord {
  slug: string;
  nome: string;
  descricao: string;
  area_destino: string;
  dependencias: string[];
  caminho_funcional: string;
  caminho_interface: string | null;
  requer_recompilacao_apk: boolean;
  criado_em: string;
  ativa: boolean;
}

export interface LibraryInfo {
  nome: string;
  versao_especificada: string;
  versao_instalada: string | null;
  estado: string;
  finalidade: string;
  arquivos: string[];
  compatibilidade_android: string;
  erros_conhecidos: string;
}

export interface EngineFunctionDoc {
  nome: string;
  nome_completo: string;
  classe_pai: string | null;
  assinatura: string;
  linha_inicio: number;
  linha_fim: number;
  docstring_completa: string;
  secoes_doc: Record<string, string>;
  codigo_funcao: string;
}

export interface EngineRestrictionRule {
  id: string;
  titulo: string;
  obrigatoria: boolean;
  o_que_impede: string;
  por_que_existe: string;
  funcao_que_aplica: string;
  parametros_modificaveis: string[];
  consequencia_ao_alterar: string;
  natureza: string;
}

export interface EngineFileInspection {
  caminho: string;
  linhas: number;
  cabecalho_comentarios: string[];
  versao_motor?: string | null;
  funcoes_detalhadas: EngineFunctionDoc[];
  classes: string[];
  dependencias: string[];
  restricoes?: EngineRestrictionRule[];
  regras_config?: Record<string, unknown>;
  componentes_afetados: Array<{ caminho: string; papel: string }>;
}

export interface EngineTestCheck {
  id: string;
  titulo: string;
  aprovado: boolean;
  detalhe: string;
}

export interface EngineTestResult {
  aprovado: boolean;
  versao_motor_testada: string;
  mensagem: string;
  checks: EngineTestCheck[];
  erros: string[];
  avisos: string[];
  metricas_demo?: {
    resolucao: string;
    tempo_ms: number;
    pixels_editados_alterados: number;
    pixels_bloqueados_alterados: number;
    redimensionamentos: Array<Record<string, unknown>>;
    versao_relatorio: string;
  };
}

export interface EngineVersionEntry {
  id: string;
  versao_motor: string;
  titulo: string;
  motivo: string;
  criado_em: string;
  backup_id?: string | null;
  arquivos_alterados: string[];
  hashes: Record<string, string>;
  diferenca_resumo?: string;
}

export interface EngineStatus {
  versao_ativa: string;
  hashes: Record<string, string>;
  confirmado_em: string;
  componentes_afetados: Array<{ caminho: string; papel: string }>;
  tem_original: boolean;
}

export interface LocalAiModelAuditItem {
  id: string;
  nome: string;
  arquivo_esperado?: string;
  caminho_esperado?: string;
  licenca?: string;
  formato: string;
  tamanho_estimado_mb: number;
  ram_estimada_mb: number;
  viavel_android_cpu: boolean;
  quantizacao_recomendada?: string;
  status_real?: string;
  estado_peso?: 'presente' | 'runtime_faltando' | 'ausente' | 'incompativel' | string;
  arquivo_detectado?: string | null;
  presente_em_disco?: boolean;
  tamanho_real_mb?: number;
  descricao: string;
}

export interface LocalAiDiagnostic {
  tem_onnxruntime: boolean;
  tem_tflite: boolean;
  pasta_modelos?: string;
  modelos_encontrados: Array<{ arquivo: string; formato?: string; tamanho_mb: number }>;
  modelos_avaliados?: LocalAiModelAuditItem[];
  disponivel_para_inferencia: boolean;
  estado: string;
  mensagem: string;
  matriz_capacidades?: CapabilityStateMatrix;
}

export interface EngineModuleConfig {
  id: string;
  nome: string;
  finalidade: string;
  estado: string;
  habilitado: boolean;
  tecnologia: string;
  biblioteca_modelo: string;
  compatibilidade_android: string;
  arquivo_codigo: string;
  aceleracao_atual?: string;
  parametros: Record<string, unknown>;
  diagnostico_ia_local?: LocalAiDiagnostic;
}

export interface EngineModuleTestResult {
  aprovado: boolean;
  motor_id: string;
  tempo_ms: number;
  pico_memoria_kb: number;
  detalhes: string;
  operacoes?: string[];
  limitacoes?: string[];
}

export interface MatrixAndroidCpuItem {
  categoria: string;
  exemplos: string;
  viabilidade_android_cpu: string;
  impacto_apk: string;
  ram_estimada: string;
  observacao: string;
}

export type CatalogExecutionMode =
  | 'executavel_local'
  | 'parcial_dependencia_opcional'
  | 'interface_web_vite'
  | 'config_apk_ou_servidor'
  | 'nao_implementada';

export interface CatalogFunctionSummary {
  id: string;
  categoria_id: string;
  categoria_titulo: string;
  nome: string;
  finalidade: string;
  caminho_relativo: string | null;
  caminho_completo: string | null;
  arquivo_nome: string | null;
  simbolo_real: string | null;
  tipo_codigo: string;
  modo_execucao: CatalogExecutionMode;
  observacao_execucao: string;
  implementada: boolean;
}

export interface CatalogFunctionDetail extends CatalogFunctionSummary {
  linha_inicio: number;
  linha_fim: number;
  total_linhas_arquivo: number;
  codigo_funcao: string;
  codigo_arquivo_completo: string;
  docstring: string;
  dependencias_necessarias: string[];
  dependencias_ausentes: string[];
  hash_arquivo: string;
}

export interface CatalogCategoryGroup {
  id: string;
  titulo: string;
  descricao: string;
  total: number;
  funcoes: CatalogFunctionSummary[];
}

export interface AppRestartStatus {
  reiniciado_em: string;
  sucesso: boolean;
  modulos_python_carregados: Array<{ caminho: string; modulo: string; carregado: boolean; erro: string | null }>;
  falhas_carregamento: Array<{ caminho: string; modulo: string; carregado: boolean; erro: string | null }>;
  arquivos_interface_recarregar: string[];
  servidor_node_alterado: boolean;
  alteracoes_carregadas_count: number;
  mensagem: string;
}

export interface CatalogManifest {
  aguardando_reinicializacao: boolean;
  ultimo_reinicio: string | null;
  alteracoes_pendentes: Array<{
    id: string;
    nome: string;
    caminho_relativo: string;
    modo_edicao: string;
    salvo_em: string;
    backup_id: string;
    dependencias_necessarias: string[];
    dependencias_ausentes: string[];
    executavel_no_ambiente: boolean;
  }>;
  status_ultimo_reinicio?: AppRestartStatus | null;
}

export interface CatalogSaveResponse {
  salvo: boolean;
  erro?: string;
  id?: string;
  caminho_relativo?: string;
  backup_id?: string;
  aguardando_reinicializacao?: boolean;
  dependencias_necessarias?: string[];
  dependencias_ausentes?: string[];
  executavel_no_ambiente?: boolean;
  aviso_dependencia?: string | null;
  funcao_atualizada?: CatalogFunctionDetail;
  mensagem?: string;
}

export interface BodySelectionConfidenceMetrics {
  coerencia_juntas: number;
  solidez: number;
  solidez_pontuada?: number;
  borda_cortada: number;
  concordancia_candidatos: number;
  cobertura_area: number;
  confianca_selecao: number;
  alerta_revisao_manual: boolean;
  recusada: boolean;
}

export interface BodySelectionJoint {
  id_ponto: string;
  nome_exibicao: string;
  lado?: string;
  regiao_associada?: string;
  x: number;
  y: number;
  confianca: number;
  visivel: boolean;
  excluido?: boolean;
  bloqueado?: boolean;
  baixa_confianca?: boolean;
  origem?: string;
}

export interface BodyBoneSegment {
  id_regiao: string;
  junta_a: string;
  junta_b: string;
  ax: number;
  ay: number;
  bx: number;
  by: number;
  comprimento_norm: number;
}

export interface BodyPartSummary {
  area_px: number;
  fracao_corpo: number;
  caixa_norm: {
    x_min: number;
    y_min: number;
    x_max: number;
    y_max: number;
  };
}

export interface BodySelectionPartStroke {
  id_regiao: string;
  x: number;
  y: number;
  r: number;
}

export interface BodySelectionReport {
  perfil_cpu?: Record<string, unknown>;
  resolucao_original?: [number, number];
  resolucao_trabalho?: [number, number];
  tempos_por_camada_ms?: Record<string, number>;
  tempo_total_ms?: number;
  ram_pico_por_camada_mb?: Record<string, number>;
  candidatos_rodados?: string[];
  candidatos_pulados?: Array<{ id: string; nome: string; motivo: string }>;
  bibliotecas_presentes?: string[];
  bibliotecas_ausentes?: string[];
  fallbacks_usados?: string[];
  concordancia_candidatos?: number;
  metricas_confianca?: BodySelectionConfidenceMetrics;
  esqueleto_diagnostico?: Record<string, unknown>;
  matting_metodo?: string;
  atribuicao_metodo?: string;
}

export interface BodySelectionResult {
  sucesso: boolean;
  recusada: boolean;
  motivo_recusa: string;
  alerta_revisao_manual: boolean;
  confianca_selecao: number;
  metricas_confianca: BodySelectionConfidenceMetrics;
  resolucao_original: [number, number];
  resolucao_trabalho?: [number, number];
  contorno_poligono: number[][];
  suavizacao_borda_px?: number;
  caixa_corpo?: {
    x: number;
    y: number;
    w: number;
    h: number;
    norm?: { x_min: number; y_min: number; x_max: number; y_max: number };
  };
  pessoas_detectadas?: number;
  pessoa_escolhida_idx?: number;
  articulacoes: BodySelectionJoint[];
  ossos_ativos: BodyBoneSegment[];
  vista_costas: boolean;
  partes_resumo: Record<string, BodyPartSummary>;
  partes_tracos?: BodySelectionPartStroke[];
  candidatos?: Array<Record<string, unknown>>;
  relatorio?: BodySelectionReport;
  hash_foto?: string;
  origem?: string;
}


