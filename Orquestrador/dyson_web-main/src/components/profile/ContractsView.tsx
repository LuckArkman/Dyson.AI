import React, { useState, useEffect } from 'react';
import { Hexagon, CheckCircle2, Clock, Activity, ArrowRightLeft, Plus } from 'lucide-react';
import { cn } from '../../lib/utils';
import { profileService } from '../../services/ProfileService';
import { useAuth } from '../../contexts/AuthContext';
import { CreateContractModal } from './CreateContractModal';

export function ContractsView() {
  const { user } = useAuth();
  const [contracts, setContracts] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  const [isModalOpen, setIsModalOpen] = useState(false);

  const fetchContracts = () => {
    if (user?.walletAddress) {
      profileService.getContracts(user.walletAddress).then((data) => {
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
  
  // Exemplo de métricas genéricas - num caso real, viriam do backend consolidadas
  const transfRealizadas = totalContracts * 350; 
  const valorNegociado = totalContracts * 21.1;

  return (
    <div className="space-y-6 max-w-5xl">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-medium tracking-tight mb-1">Smart Contracts AI</h2>
          <p className="text-sm text-zinc-500">Gerencie todos os contratos inteligentes vinculados à sua carteira.</p>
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
             <Hexagon className="w-4 h-4 text-metallic-blue" />
             <span className="text-xs font-medium text-zinc-400">Total Possuídos</span>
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
        <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl p-5 flex flex-col">
          <div className="flex items-center gap-3 mb-2">
             <ArrowRightLeft className="w-4 h-4 text-metallic-violet" />
             <span className="text-xs font-medium text-zinc-400">Transf. Realizadas</span>
          </div>
          <div className="text-2xl font-mono">{loading ? '-' : `+${transfRealizadas}`}</div>
        </div>
        <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl p-5 flex flex-col">
          <div className="flex items-center gap-3 mb-2">
             <Hexagon className="w-4 h-4 text-metallic-white" />
             <span className="text-xs font-medium text-zinc-400">Valor Negociado</span>
          </div>
          <div className="text-2xl font-mono text-zinc-100">{loading ? '-' : `$${valorNegociado.toFixed(1)}`}<span className="text-sm text-zinc-500">k</span></div>
        </div>
      </div>

      <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl overflow-hidden">
        <div className="p-6 border-b border-white/5">
          <h3 className="text-sm font-medium text-zinc-200">Lista de Contratos</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm whitespace-nowrap">
            <thead className="bg-white/[0.02] border-b border-white/5 text-zinc-500 font-mono text-[10px] uppercase tracking-wider">
              <tr>
                <th className="px-6 py-4">ID do Contrato</th>
                <th className="px-6 py-4">Nome / Tipo</th>
                <th className="px-6 py-4 border-none text-right">Volume Processado</th>
                <th className="px-6 py-4 border-none text-right">Status de Deploy</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5">
              {loading ? (
                <tr>
                  <td colSpan={4} className="px-6 py-8 text-center text-zinc-500 text-sm">Carregando contratos...</td>
                </tr>
              ) : contracts.length === 0 ? (
                <tr>
                  <td colSpan={4} className="px-6 py-8 text-center text-zinc-500 text-sm">Nenhum contrato inteligente encontrado na carteira.</td>
                </tr>
              ) : (
                contracts.map((contract, i) => (
                  <tr key={i} className="hover:bg-white/[0.02] transition-colors">
                    <td className="px-6 py-4 font-mono text-zinc-400 text-xs">{contract.contractId || contract.id}</td>
                    <td className="px-6 py-4">
                      <div className="text-zinc-200">{contract.name}</div>
                      <div className="text-[10px] text-zinc-500 font-mono mt-0.5">{contract.type}</div>
                    </td>
                    <td className="px-6 py-4 text-right font-mono text-zinc-300">
                      {contract.volume !== '-' ? `$${contract.volume}` : '-'}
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
        type="smart" 
        isOpen={isModalOpen} 
        onClose={() => setIsModalOpen(false)} 
        onSuccess={fetchContracts} 
      />
    </div>
  );
}
