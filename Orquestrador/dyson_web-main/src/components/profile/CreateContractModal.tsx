import React, { useState } from 'react';
import { X, FileText, Code2, BrainCircuit } from 'lucide-react';
import { profileService } from '../../services/ProfileService';
import { useAuth } from '../../contexts/AuthContext';

interface CreateContractModalProps {
  type: 'ai' | 'smart';
  isOpen: boolean;
  onClose: () => void;
  onSuccess: () => void;
}

export function CreateContractModal({ type, isOpen, onClose, onSuccess }: CreateContractModalProps) {
  const { user } = useAuth();
  const [name, setName] = useState('');
  const [contractType, setContractType] = useState('');
  const [promptTemplate, setPromptTemplate] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  if (!isOpen) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user?.walletAddress) {
      setError('Carteira não conectada.');
      return;
    }

    setLoading(true);
    setError('');

    try {
      let success = false;
      if (type === 'ai') {
        success = await profileService.createAiContract(user.walletAddress, name, promptTemplate);
      } else {
        success = await profileService.createSmartContract(user.walletAddress, name, contractType);
      }

      if (success) {
        onSuccess();
        onClose();
        // Reset state
        setName('');
        setContractType('');
        setPromptTemplate('');
      } else {
        setError('Ocorreu um erro ao criar o contrato.');
      }
    } catch (err: any) {
      setError(err.message || 'Erro inesperado.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm">
      <div className="w-full max-w-md bg-[#0a0a0a] border border-white/10 rounded-2xl shadow-2xl overflow-hidden animate-in fade-in zoom-in duration-200">
        <div className="flex items-center justify-between p-5 border-b border-white/5">
          <div className="flex items-center gap-3">
            <div className="p-2 bg-metallic-blue/10 rounded-lg">
              {type === 'ai' ? (
                <BrainCircuit className="w-5 h-5 text-metallic-blue" />
              ) : (
                <Code2 className="w-5 h-5 text-metallic-blue" />
              )}
            </div>
            <h2 className="text-lg font-medium text-zinc-100">
              {type === 'ai' ? 'Novo AI Contract' : 'Novo Smart Contract'}
            </h2>
          </div>
          <button
            onClick={onClose}
            className="text-zinc-500 hover:text-zinc-300 transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-6 space-y-5">
          {error && (
            <div className="p-3 bg-red-500/10 border border-red-500/20 rounded-lg text-red-400 text-sm">
              {error}
            </div>
          )}

          <div className="space-y-2">
            <label className="text-sm font-medium text-zinc-400">Nome do Contrato</label>
            <input
              type="text"
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder={type === 'ai' ? 'Ex: Sentinel Agent' : 'Ex: Yield Farming SC'}
              className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-sm text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:ring-2 focus:ring-metallic-blue/50"
            />
          </div>

          {type === 'ai' ? (
            <div className="space-y-2">
              <label className="text-sm font-medium text-zinc-400">Prompt Base (Template)</label>
              <textarea
                required
                value={promptTemplate}
                onChange={(e) => setPromptTemplate(e.target.value)}
                placeholder="Ex: Analise a transação {tx_hash} e bloqueie se for suspeita."
                rows={3}
                className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-sm text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:ring-2 focus:ring-metallic-blue/50 resize-none"
              />
            </div>
          ) : (
            <div className="space-y-2">
              <label className="text-sm font-medium text-zinc-400">Tipo de Contrato</label>
              <input
                type="text"
                required
                value={contractType}
                onChange={(e) => setContractType(e.target.value)}
                placeholder="Ex: DeFi, Security, NFT"
                className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-sm text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:ring-2 focus:ring-metallic-blue/50"
              />
            </div>
          )}

          <div className="pt-2">
            <button
              type="submit"
              disabled={loading}
              className="w-full bg-metallic-blue hover:bg-metallic-blue/80 disabled:bg-metallic-blue/50 disabled:cursor-not-allowed text-black font-medium px-4 py-2.5 rounded-xl transition-all shadow-[0_0_20px_var(--color-metallic-blue)] flex items-center justify-center gap-2"
            >
              {loading ? (
                <span className="animate-pulse">Criando...</span>
              ) : (
                <>
                  <FileText className="w-4 h-4" />
                  Criar Contrato
                </>
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
