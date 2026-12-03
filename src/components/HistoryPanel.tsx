import React, { useState } from 'react';
import { CopyPlus, RotateCcw } from 'lucide-react';
import type { HistoryConfigItem } from '../types/studio';

interface HistoryPanelProps {
  items: HistoryConfigItem[];
  onReuseConfig: (item: HistoryConfigItem, createNewVersionFromId?: string) => void;
}

export const HistoryPanel: React.FC<HistoryPanelProps> = ({ items, onReuseConfig }) => {
  const [selectedId, setSelectedId] = useState<string | null>(items[0]?.id ?? null);
  const selected = items.find((i) => i.id === selectedId) || items[0] || null;

  return (
    <div className="space-y-4">
      <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-4">
        <h2 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
          Histórico de Configurações Técnicas
        </h2>
        <p className="text-xs text-neutral-500 dark:text-slate-400 mt-1">
          Armazena exclusivamente parâmetros, idades, máscaras, articulações, versões e relatórios técnicos.
          Nenhuma fotografia pessoal é salva aqui. Ao reutilizar em outra foto, revise máscaras e articulações conforme a nova postura.
        </p>
      </div>

      {items.length === 0 ? (
        <div className="border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-8 text-center text-sm text-neutral-500 dark:text-slate-400">
          Nenhuma configuração salva ainda. Processe uma imagem com sucesso no Estúdio e clique em
          &ldquo;Salvar configuração no histórico&rdquo;.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-5 border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 divide-y divide-neutral-100 dark:divide-slate-800">
            {items.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setSelectedId(item.id)}
                className={`w-full text-left p-3.5 transition-colors ${
                  selected?.id === item.id
                    ? 'bg-blue-50 dark:bg-blue-950/30'
                    : 'hover:bg-neutral-50 dark:hover:bg-slate-800/50'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-medium text-neutral-900 dark:text-slate-100 truncate">
                    {item.titulo}
                  </span>
                  <span className="font-mono text-xs text-neutral-500 dark:text-slate-400 shrink-0">
                    v{item.versao} · {item.idade_utilizada}a
                  </span>
                </div>
                <div className="text-xs text-neutral-500 dark:text-slate-400 mt-1">
                  {item.criado_em} · Postura: {item.postura} · {item.identificacoes_regioes.length} máscara(s)
                </div>
              </button>
            ))}
          </div>

          {selected && (
            <div className="lg:col-span-7 border border-neutral-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-base font-semibold text-neutral-900 dark:text-slate-100">
                    {selected.titulo} (v{selected.versao})
                  </h3>
                  <p className="text-xs text-neutral-500 dark:text-slate-400">
                    Criado em {selected.criado_em} · ID {selected.id}
                    {selected.origem_id ? ` · Derivado de ${selected.origem_id}` : ''}
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => onReuseConfig(selected)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg bg-blue-600 hover:bg-blue-700 text-white"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Reutilizar e revisar no Estúdio
                  </button>
                  <button
                    type="button"
                    onClick={() => onReuseConfig(selected, selected.origem_id || selected.id)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-neutral-200 dark:border-slate-700 hover:bg-neutral-50 dark:hover:bg-slate-800"
                  >
                    <CopyPlus className="w-3.5 h-3.5" />
                    Criar nova versão (preservar original)
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div className="p-2.5 rounded-lg border border-neutral-200 dark:border-slate-800">
                  <div className="text-neutral-500 dark:text-slate-400">Idade alvo</div>
                  <div className="font-mono font-semibold tabular-nums">{selected.idade_utilizada} anos</div>
                </div>
                <div className="p-2.5 rounded-lg border border-neutral-200 dark:border-slate-800">
                  <div className="text-neutral-500 dark:text-slate-400">Postura</div>
                  <div className="font-medium">{selected.postura}</div>
                </div>
                <div className="p-2.5 rounded-lg border border-neutral-200 dark:border-slate-800">
                  <div className="text-neutral-500 dark:text-slate-400">Máscaras</div>
                  <div className="font-mono tabular-nums">{selected.mascaras.length}</div>
                </div>
                <div className="p-2.5 rounded-lg border border-neutral-200 dark:border-slate-800">
                  <div className="text-neutral-500 dark:text-slate-400">Articulações</div>
                  <div className="font-mono tabular-nums">{selected.articulacoes.length}</div>
                </div>
              </div>

              <div className="space-y-2 text-xs">
                <div className="font-medium text-neutral-800 dark:text-slate-200">Regiões identificadas</div>
                <p className="text-neutral-600 dark:text-slate-400">
                  {selected.identificacoes_regioes.join(', ') || 'Nenhuma região registrada'}
                </p>
              </div>

              <div className="space-y-2 text-xs">
                <div className="font-medium text-neutral-800 dark:text-slate-200">Sequência de operações</div>
                <ul className="list-disc pl-4 space-y-1 text-neutral-600 dark:text-slate-400">
                  {selected.sequencia_operacoes.map((op, idx) => (
                    <li key={idx}>{op}</li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
