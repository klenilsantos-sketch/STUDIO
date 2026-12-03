import express from 'express';
import { spawn } from 'child_process';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname);
const PORT = 3000;

const ALLOWED_PROJECT_DIRS = new Set(['app', 'engine', 'models', 'storage', 'tests', 'docs', 'src']);
const ALLOWED_ROOT_FILES = new Set(['requirements.txt', 'buildozer.spec', 'server.ts']);

function resolveSafeProjectPath(relPath: string): string {
  const cleaned = String(relPath || '').replace(/\\/g, '/').replace(/^\/+/, '');
  if (!cleaned || cleaned.includes('..')) {
    throw new Error('Caminho relativo inválido.');
  }
  const topSegment = cleaned.split('/')[0];
  if (!ALLOWED_PROJECT_DIRS.has(topSegment) && !ALLOWED_ROOT_FILES.has(cleaned)) {
    throw new Error('Acesso restrito aos diretórios do aplicativo Python.');
  }
  const resolved = path.resolve(ROOT_DIR, cleaned);
  if (!resolved.startsWith(ROOT_DIR + path.sep)) {
    throw new Error('Caminho fora da raiz do projeto.');
  }
  return resolved;
}

function runPythonBridge<T = unknown>(acao: string, payload: Record<string, unknown> = {}): Promise<T> {
  return new Promise((resolve, reject) => {
    const bridgePath = path.join(ROOT_DIR, 'app', 'bridge_cli.py');
    const child = spawn('python3', [bridgePath], {
      cwd: ROOT_DIR,
      shell: false,
      stdio: ['pipe', 'pipe', 'pipe'],
    });

    let stdout = '';
    let stderr = '';

    child.stdout.on('data', (chunk) => {
      stdout += chunk.toString('utf-8');
    });
    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString('utf-8');
    });

    child.on('error', (err) => reject(err));
    child.on('close', (code) => {
      try {
        const parsed = JSON.parse(stdout || '{}');
        if (parsed.ok) {
          resolve(parsed.dados as T);
        } else {
          reject(new Error(parsed.erro || stderr || `Falha Python (código ${code})`));
        }
      } catch {
        reject(new Error(stderr || stdout || `Resposta inválida da ponte Python (código ${code})`));
      }
    });

    child.stdin.write(JSON.stringify({ acao, payload }));
    child.stdin.end();
  });
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '32mb' }));

  // Listar todos os arquivos reais do projeto Python
  app.get('/api/files', async (_req, res) => {
    try {
      const files = await runPythonBridge('listar_arquivos');
      res.json({ files });
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao listar arquivos' });
    }
  });

  // Catálogo funcional completo organizado por categorias (A..K) e função
  app.get('/api/catalog/functions', async (_req, res) => {
    try {
      const catalog = await runPythonBridge('catalogo_funcional');
      res.json(catalog);
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao listar catálogo funcional' });
    }
  });

  app.get('/api/catalog/function', async (req, res) => {
    try {
      const id = String(req.query.id || '');
      if (!id) {
        res.status(400).json({ error: 'Identificador da função não informado.' });
        return;
      }
      const detail = await runPythonBridge('detalhe_funcao_catalogo', { id });
      res.json(detail);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao carregar função' });
    }
  });

  app.post('/api/catalog/save', async (req, res) => {
    try {
      const { id, code, mode, reason } = req.body || {};
      const result = await runPythonBridge('salvar_funcao_catalogo', {
        id: String(id || ''),
        codigo: typeof code === 'string' ? code : '',
        modo: mode === 'arquivo_completo' ? 'arquivo_completo' : 'funcao',
        motivo: String(reason || 'Edição via Central de Personalização'),
      });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao salvar código da função' });
    }
  });

  app.post('/api/app/restart', async (_req, res) => {
    try {
      const status = await runPythonBridge('reiniciar_aplicativo');
      res.json(status);
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao reiniciar módulos do aplicativo' });
    }
  });

  // Ler conteúdo integral de um arquivo real do projeto Python
  app.get('/api/files/read', (req, res) => {
    try {
      const rel = String(req.query.path || '');
      const fullPath = resolveSafeProjectPath(rel);
      if (!fs.existsSync(fullPath) || !fs.statSync(fullPath).isFile()) {
        res.status(404).json({ error: 'Arquivo não encontrado.' });
        return;
      }
      const content = fs.readFileSync(fullPath, 'utf-8');
      res.json({ path: rel, content });
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Caminho inválido' });
    }
  });

  // Inspecionar documentação, funções (11 pontos), restrições e componentes afetados de qualquer arquivo
  app.post('/api/files/inspect', async (req, res) => {
    try {
      const { path: rel, code } = req.body || {};
      resolveSafeProjectPath(String(rel || ''));
      const result = await runPythonBridge('inspecionar_arquivo', {
        caminho: rel,
        codigo: typeof code === 'string' ? code : undefined,
      });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Falha na inspeção' });
    }
  });

  // Endpoints dedicados ao Editor e Processamento Real do Motor Python
  app.post('/api/vision/detect', async (req, res) => {
    try {
      const result = await runPythonBridge('detectar_visao_local', req.body || {});
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Falha na detecção local via MediaPipe' });
    }
  });

  app.post('/api/engine/process', async (req, res) => {
    try {
      const result = await runPythonBridge('processar_imagem_python', req.body || {});
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Falha ao processar imagem no motor Python' });
    }
  });

  app.get('/api/engine/status', async (_req, res) => {
    try {
      const status = await runPythonBridge('status_motor');
      res.json(status);
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao consultar status do motor' });
    }
  });

  app.post('/api/engine/splice-function', async (req, res) => {
    try {
      const { path: rel, functionName, functionCode, baseCode } = req.body || {};
      resolveSafeProjectPath(String(rel || ''));
      const result = await runPythonBridge('substituir_funcao', {
        caminho: rel,
        nome_funcao: String(functionName || ''),
        novo_codigo_funcao: String(functionCode || ''),
        codigo_base: typeof baseCode === 'string' ? baseCode : undefined,
      });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Falha ao atualizar função' });
    }
  });

  app.post('/api/engine/test', async (req, res) => {
    try {
      const { ageModelCode, ageEngineCode } = req.body || {};
      const result = await runPythonBridge('testar_motor', {
        codigo_age_model: typeof ageModelCode === 'string' ? ageModelCode : undefined,
        codigo_age_engine: typeof ageEngineCode === 'string' ? ageEngineCode : undefined,
      });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Falha ao testar motor' });
    }
  });

  app.post('/api/engine/apply', async (req, res) => {
    try {
      const { ageModelCode, ageEngineCode, reason } = req.body || {};
      const result = await runPythonBridge('aplicar_motor', {
        codigo_age_model: typeof ageModelCode === 'string' ? ageModelCode : undefined,
        codigo_age_engine: typeof ageEngineCode === 'string' ? ageEngineCode : undefined,
        motivo: String(reason || 'Alteração via Editor do Motor de Geração'),
      });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Falha ao aplicar motor' });
    }
  });

  app.get('/api/engine/versions', async (_req, res) => {
    try {
      const versions = await runPythonBridge('listar_versoes_motor');
      res.json({ versions });
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao listar versões do motor' });
    }
  });

  app.get('/api/engine/version-files', async (req, res) => {
    try {
      const versionId = String(req.query.id || '');
      const files = await runPythonBridge('ler_versao_motor', { versao_id: versionId });
      res.json({ files });
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao ler arquivos da versão' });
    }
  });

  app.post('/api/engine/diff', async (req, res) => {
    try {
      const { oldCode, newCode, oldLabel, newLabel } = req.body || {};
      const result = await runPythonBridge('comparar_motor', {
        codigo_anterior: String(oldCode || ''),
        codigo_novo: String(newCode || ''),
        rotulo_anterior: String(oldLabel || 'Versão anterior'),
        rotulo_novo: String(newLabel || 'Edição atual'),
      });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao comparar versões' });
    }
  });

  app.post('/api/engine/restore-version', async (req, res) => {
    try {
      const { versionId } = req.body || {};
      const result = await runPythonBridge('restaurar_versao_motor', { versao_id: String(versionId || '') });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao restaurar versão' });
    }
  });

  app.post('/api/engine/restore-original', async (_req, res) => {
    try {
      const result = await runPythonBridge('restaurar_motor_original');
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao restaurar motor original' });
    }
  });

  app.post('/api/engine/restart', async (_req, res) => {
    try {
      const status = await runPythonBridge('reiniciar_motor');
      res.json(status);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao reiniciar motor' });
    }
  });

  // Testar alteração de código antes de aplicar
  app.post('/api/files/test', async (req, res) => {
    try {
      const { path: rel, code } = req.body || {};
      resolveSafeProjectPath(String(rel || ''));
      const result = await runPythonBridge('testar_codigo', { caminho: rel, codigo: String(code || '') });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Falha no teste' });
    }
  });

  // Aplicar alteração após validação e backup automático
  app.post('/api/files/apply', async (req, res) => {
    try {
      const { path: rel, code, reason } = req.body || {};
      resolveSafeProjectPath(String(rel || ''));
      const result = await runPythonBridge('aplicar_codigo', {
        caminho: rel,
        codigo: String(code || ''),
        motivo: String(reason || 'Alteração pela Central de Personalização'),
      });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Falha ao aplicar' });
    }
  });

  // Salvar arquivo editado como nova versão versionada sem sobrescrever histórico
  app.post('/api/files/save-version', async (req, res) => {
    try {
      const { path: rel, code, title } = req.body || {};
      resolveSafeProjectPath(String(rel || ''));
      const result = await runPythonBridge('salvar_nova_versao_arquivo', {
        caminho: rel,
        codigo: String(code || ''),
        titulo: String(title || 'Nova versão personalizada'),
      });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Falha ao salvar versão' });
    }
  });

  // Aplicar código funcional e interface juntos após ambos passarem nos testes
  app.post('/api/files/apply-pair', async (req, res) => {
    try {
      const { functionalPath, functionalCode, interfacePath, interfaceCode } = req.body || {};
      resolveSafeProjectPath(String(functionalPath || ''));
      resolveSafeProjectPath(String(interfacePath || ''));
      const result = await runPythonBridge('aplicar_juntos', {
        caminho_funcional: functionalPath,
        codigo_funcional: String(functionalCode || ''),
        caminho_interface: interfacePath,
        codigo_interface: String(interfaceCode || ''),
      });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Falha ao aplicar em conjunto' });
    }
  });

  // Ler os 60 perfis de parâmetros por idade (1 a 60 anos)
  app.get('/api/profiles', (_req, res) => {
    try {
      const profilesPath = resolveSafeProjectPath('models/age_profiles.json');
      const raw = fs.readFileSync(profilesPath, 'utf-8');
      res.json(JSON.parse(raw));
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao carregar perfis' });
    }
  });

  // Atualizar somente uma idade específica sem afetar as outras 59
  app.put('/api/profiles/:age', (req, res) => {
    try {
      const age = Number(req.params.age);
      if (!Number.isInteger(age) || age < 1 || age > 60) {
        res.status(400).json({ error: 'A idade deve ser um número inteiro entre 1 e 60.' });
        return;
      }
      const profilesPath = resolveSafeProjectPath('models/age_profiles.json');
      const data = JSON.parse(fs.readFileSync(profilesPath, 'utf-8'));
      const regioes = req.body?.regioes;
      const motores = req.body?.motores;
      if (!regioes || typeof regioes !== 'object') {
        res.status(400).json({ error: 'Estrutura de regiões inválida.' });
        return;
      }
      data.perfis[String(age)] = {
        ...data.perfis[String(age)],
        personalizado: true,
        regioes,
        ...(motores && typeof motores === 'object' ? { motores } : {}),
      };
      fs.writeFileSync(profilesPath, JSON.stringify(data, null, 2), 'utf-8');
      res.json({ perfil: data.perfis[String(age)] });
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao atualizar perfil' });
    }
  });

  // Gerenciamento dos MOTORES DE TRANSFORMAÇÃO e Perfil CPU Android
  app.get('/api/engines', async (_req, res) => {
    try {
      const result = await runPythonBridge('listar_motores');
      res.json(result);
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao consultar motores' });
    }
  });

  app.put('/api/engines/cpu-profile', async (req, res) => {
    try {
      const {
        perfil_id,
        max_lado_trabalho_px,
        tamanho_bloco_px,
        num_threads_cpu,
        liberar_buffers_intermediarios,
      } = req.body || {};
      const result = await runPythonBridge('salvar_perfil_cpu', {
        perfil_id: String(perfil_id || 'equilibrado_cpu'),
        max_lado_trabalho_px,
        tamanho_bloco_px,
        num_threads_cpu,
        liberar_buffers_intermediarios,
      });
      res.json({ perfil_cpu_android: result });
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao salvar perfil CPU' });
    }
  });

  app.post('/api/engines/cpu-profile/test', async (req, res) => {
    try {
      const { perfil_id } = req.body || {};
      const result = await runPythonBridge('testar_otimizacao_cpu', {
        perfil_id: perfil_id ? String(perfil_id) : undefined,
      });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao testar otimização CPU' });
    }
  });

  app.put('/api/engines/:id', async (req, res) => {
    try {
      const motorId = String(req.params.id || '');
      const { habilitado, parametros } = req.body || {};
      const result = await runPythonBridge('salvar_motor', {
        motor_id: motorId,
        habilitado,
        parametros,
      });
      res.json({ motor: result });
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao atualizar motor' });
    }
  });

  app.post('/api/engines/:id/test', async (req, res) => {
    try {
      const motorId = String(req.params.id || '');
      const result = await runPythonBridge('testar_modulo', { motor_id: motorId });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao testar módulo' });
    }
  });

  // Restaurar somente a idade solicitada aos valores originais
  app.post('/api/profiles/:age/restore', async (req, res) => {
    try {
      const age = Number(req.params.age);
      const perfil = await runPythonBridge('restaurar_perfil_idade', { idade: age });
      res.json({ perfil });
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao restaurar perfil' });
    }
  });

  // Histórico técnico de configurações (sem fotos pessoais)
  app.get('/api/history', async (_req, res) => {
    try {
      const items = await runPythonBridge('listar_historico');
      res.json({ items });
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao listar histórico' });
    }
  });

  app.post('/api/history', async (req, res) => {
    try {
      const saved = await runPythonBridge('salvar_historico', req.body || {});
      res.json({ item: saved });
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao salvar histórico' });
    }
  });

  // Criar e gerenciar novas funções
  app.get('/api/functions', async (_req, res) => {
    try {
      const functions = await runPythonBridge('listar_funcoes');
      res.json({ functions });
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao listar funções' });
    }
  });

  app.post('/api/functions/test', async (req, res) => {
    try {
      const result = await runPythonBridge('testar_funcao', req.body || {});
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao testar função' });
    }
  });

  app.post('/api/functions/apply', async (req, res) => {
    try {
      const result = await runPythonBridge('aplicar_funcao', req.body || {});
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao aplicar função' });
    }
  });

  // Backups e restauração
  app.get('/api/backups', async (req, res) => {
    try {
      const categoria = req.query.categoria ? String(req.query.categoria) : undefined;
      const backups = await runPythonBridge('listar_backups', { categoria });
      const recoveryPath = resolveSafeProjectPath('storage/recovery_manifest.json');
      const recovery = fs.existsSync(recoveryPath)
        ? JSON.parse(fs.readFileSync(recoveryPath, 'utf-8'))
        : null;
      res.json({ backups, recovery });
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao listar backups' });
    }
  });

  app.post('/api/backups/create', async (req, res) => {
    try {
      const backup = await runPythonBridge('criar_backup', req.body || {});
      res.json({ backup });
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao criar backup' });
    }
  });

  app.post('/api/backups/restore', async (req, res) => {
    try {
      const { backup_id, caminho_arquivo_unico } = req.body || {};
      if (caminho_arquivo_unico) {
        resolveSafeProjectPath(String(caminho_arquivo_unico));
      }
      const result = await runPythonBridge('restaurar_backup', {
        backup_id,
        caminho_arquivo_unico,
      });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao restaurar backup' });
    }
  });

  app.post('/api/backups/recover-stable', async (_req, res) => {
    try {
      const result = await runPythonBridge('recuperar_estavel', {
        motivo: 'Recuperação solicitada pela tela de backup e recuperação',
      });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro na recuperação' });
    }
  });

  // Bibliotecas Python reais
  app.get('/api/libraries', async (_req, res) => {
    try {
      const result = await runPythonBridge('consultar_bibliotecas');
      res.json(result);
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao consultar bibliotecas' });
    }
  });

  // Executar suíte de testes unitários reais em Python
  app.post('/api/tests/run', async (_req, res) => {
    try {
      const result = await runPythonBridge('executar_testes');
      res.json(result);
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao executar testes' });
    }
  });

  // Gerar e baixar o Pacote Completo ZIP com códigos e documentação atualizada
  app.get('/api/export/zip', async (_req, res) => {
    try {
      const result = await runPythonBridge<{ caminho_zip: string }>('gerar_zip');
      const zipPath = path.resolve(result.caminho_zip);
      if (!zipPath.startsWith(ROOT_DIR + path.sep) || !fs.existsSync(zipPath)) {
        res.status(404).json({ error: 'Pacote ZIP não pôde ser gerado.' });
        return;
      }
      res.download(zipPath, 'studio_android_cpu_pacote_completo.zip');
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao exportar ZIP' });
    }
  });

  // Servir documentação técnica atual
  app.get('/api/docs', (_req, res) => {
    try {
      const docPath = resolveSafeProjectPath('docs/ARQUITETURA_E_LIMITACOES.md');
      const content = fs.readFileSync(docPath, 'utf-8');
      res.json({ content });
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Erro ao ler documentação' });
    }
  });

  // Seleção corporal automática + manual (Camadas A..G + persistência SHA-256)
  app.post('/api/body-selection/auto', async (req, res) => {
    try {
      const payload = req.body || {};
      if (payload.caminho_imagem) {
        resolveSafeProjectPath(String(payload.caminho_imagem));
      }
      const result = await runPythonBridge('selecionar_corpo_automatico', payload);
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro na seleção corporal automática' });
    }
  });

  app.put('/api/body-selection/manual', async (req, res) => {
    try {
      const payload = req.body || {};
      const hash = String(payload.hash_foto || '').trim();
      if (!/^[a-fA-F0-9]{16,64}$/.test(hash)) {
        res.status(400).json({ error: 'hash_foto inválido (esperado SHA-256 hexadecimal).' });
        return;
      }
      const acao = payload.apenas_juntas ? 'salvar_juntas_manuais' : 'salvar_mascara_corpo_manual';
      const result = await runPythonBridge(acao, payload);
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao salvar seleção corporal manual' });
    }
  });

  app.get('/api/body-selection/:hash', async (req, res) => {
    try {
      const hash = String(req.params.hash || '').trim();
      if (!/^[a-fA-F0-9]{16,64}$/.test(hash)) {
        res.status(400).json({ error: 'Hash da foto inválido.' });
        return;
      }
      const result = await runPythonBridge('carregar_selecao_foto', { hash_foto: hash });
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao carregar seleção salva' });
    }
  });

  app.post('/api/body-selection/refine', async (req, res) => {
    try {
      const payload = req.body || {};
      if (payload.caminho_imagem) {
        resolveSafeProjectPath(String(payload.caminho_imagem));
      }
      const result = await runPythonBridge('refinar_regiao_grabcut', payload);
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao refinar borda da seleção' });
    }
  });

  app.post('/api/body-selection/skeleton', async (req, res) => {
    try {
      const payload = req.body || {};
      if (payload.caminho_imagem) {
        resolveSafeProjectPath(String(payload.caminho_imagem));
      }
      const result = await runPythonBridge('detectar_esqueleto_fusao', payload);
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro na detecção do esqueleto unificado' });
    }
  });

  app.post('/api/body-selection/test', async (req, res) => {
    try {
      const payload = req.body || {};
      if (payload.caminho_imagem) {
        resolveSafeProjectPath(String(payload.caminho_imagem));
      }
      const result = await runPythonBridge('testar_selecao_corpo', payload);
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Erro ao testar seleção corporal' });
    }
  });

  // Servir arquivos locais do MediaPipe Tasks Vision (WASM e modelos .task) antes do fallback SPA
  const mediapipePublicDir = path.join(ROOT_DIR, 'public', 'mediapipe');
  if (fs.existsSync(mediapipePublicDir)) {
    app.use(
      '/mediapipe',
      express.static(mediapipePublicDir, {
        setHeaders: (res, filePath) => {
          if (filePath.endsWith('.wasm')) {
            res.setHeader('Content-Type', 'application/wasm');
          } else if (filePath.endsWith('.js')) {
            res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
          } else if (filePath.endsWith('.task')) {
            res.setHeader('Content-Type', 'application/octet-stream');
          }
        },
      }),
    );
  }

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`STUDIO ANDROID CPU ativo em http://localhost:${PORT}`);
  });
}

startServer();
