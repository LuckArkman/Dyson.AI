import React, { useState, useEffect } from 'react';
import { BrainCircuit, CheckCircle2, Clock, Activity, TerminalSquare, Plus } from 'lucide-react';
import { cn } from '../../lib/utils';
import { profileService } from '../../services/ProfileService';
import { useAuth } from '../../contexts/AuthContext';
import { CreateContractModal } from './CreateContractModal';

export function AiContractsView() {
  const { user } = useAuth();
  const [contracts, setContracts] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  const [isModalOpen, setIsModalOpen] = useState(false);

  const fetchContracts = () => {
    if (user?.walletAddress) {
      profileService.getAiContracts(user.walletAddress).then((data) => {
        setContracts(data);
        setLoading(false);
      });
    } else {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchContracts();
  }, [user?.walletAddress]);

  const totalContracts = contracts.length;
  const activeContracts = contracts.filter(c => c.status === 'active').length;
  const completeContracts = contracts.filter(c => c.status === 'complete').length;

  return (
    <div className="space-y-6 max-w-5xl">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-medium tracking-tight mb-1">AI Contracts</h2>
          <p className="text-sm text-zinc-500">Contratos baseados em Inteligência Artificial operados via prompts de comando.</p>
        </div>
        <button 
          onClick={() => setIsModalOpen(true)}
          className="flex items-center gap-2 bg-metallic-blue hover:bg-metallic-blue/80 text-black px-4 py-2 rounded-lg text-sm font-medium transition-colors shadow-[0_0_15px_var(--color-metallic-blue)]"
        >
          <Plus className="w-4 h-4" /> Criar Novo Contrato
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl p-5 flex flex-col">
          <div className="flex items-center gap-3 mb-2">
             <BrainCircuit className="w-4 h-4 text-metallic-violet" />
             <span className="text-xs font-medium text-zinc-400">Modelos AI Ativos</span>
          </div>
          <div className="text-2xl font-mono">{loading ? '-' : totalContracts}</div>
        </div>
        <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl p-5 flex flex-col">
          <div className="flex items-center gap-3 mb-2">
             <Activity className="w-4 h-4 text-metallic-blue" />
             <span className="text-xs font-medium text-zinc-400">Ativos / Completos</span>
          </div>
          <div className="text-2xl font-mono">{loading ? '-' : activeContracts} <span className="text-sm text-zinc-500">/ {loading ? '-' : completeContracts}</span></div>
        </div>
      </div>

      <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl overflow-hidden">
        <div className="p-6 border-b border-white/5">
          <h3 className="text-sm font-medium text-zinc-200">Meus AI Contracts</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm whitespace-nowrap">
            <thead className="bg-white/[0.02] border-b border-white/5 text-zinc-500 font-mono text-[10px] uppercase tracking-wider">
              <tr>
                <th className="px-6 py-4">ID do Contrato</th>
                <th className="px-6 py-4">Nome / Modelo</th>
                <th className="px-6 py-4">Prompt Base (Template)</th>
                <th className="px-6 py-4 border-none text-right">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5">
              {loading ? (
                <tr>
                  <td colSpan={4} className="px-6 py-8 text-center text-zinc-500 text-sm">Carregando contratos de IA...</td>
                </tr>
              ) : contracts.length === 0 ? (
                <tr>
                  <td colSpan={4} className="px-6 py-8 text-center text-zinc-500 text-sm">Nenhum AI Contract encontrado na carteira.</td>
                </tr>
              ) : (
                contracts.map((contract, i) => (
                  <tr key={i} className="hover:bg-white/[0.02] transition-colors">
                    <td className="px-6 py-4 font-mono text-zinc-400 text-xs">{contract.contractId || contract.id}</td>
                    <td className="px-6 py-4">
                      <div className="text-zinc-200 font-medium">{contract.name}</div>
                      <div className="text-[10px] text-zinc-500 font-mono mt-0.5">{contract.aiModel || contract.type}</div>
                    </td>
                    <td className="px-6 py-4">
                      <div className="flex items-center gap-2 text-zinc-400 text-xs truncate max-w-xs">
                        <TerminalSquare className="w-3.5 h-3.5 text-zinc-500 shrink-0" />
                        <span className="truncate">{contract.promptTemplate || 'N/A'}</span>
                      </div>
                    </td>
                    <td className="px-6 py-4 text-right">
                      <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] uppercase font-mono tracking-wider border">
                        {contract.status === 'active' && <><Activity className="w-3 h-3 text-metallic-blue"/> <span className="text-metallic-blue">Ativo</span></>}
                        {contract.status === 'pending' && <><Clock className="w-3 h-3 text-metallic-white"/> <span className="text-metallic-white">Pendente</span></>}
                        {contract.status === 'complete' && <><CheckCircle2 className="w-3 h-3 text-metallic-blue"/> <span className="text-metallic-blue">Completo</span></>}
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      <CreateContractModal 
        type="ai" 
        isOpen={isModalOpen} 
        onClose={() => setIsModalOpen(false)} 
        onSuccess={fetchContracts} 
      />
    </div>
  );
}
