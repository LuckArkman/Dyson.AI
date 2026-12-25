import React, { useState, useEffect } from 'react';
import { Wallet, TrendingUp, Send, QrCode, Activity, ArrowRight, ArrowUpRight, ArrowDownRight, History } from 'lucide-react';
import { cn } from '../../lib/utils';
import { motion, AnimatePresence } from 'motion/react';
import { useAuth } from '../../contexts/AuthContext';
import { profileService } from '../../services/ProfileService';

export function WalletView() {
  const { user } = useAuth();
  const [balance, setBalance] = useState<number>(0);
  const [recentTrades, setRecentTrades] = useState<any[]>([]);
  
  // Tabs for Transfer and Pay
  const [activeTab, setActiveTab] = useState<'transfer' | 'pay'>('transfer');
  
  // Form States
  const [toAddress, setToAddress] = useState('');
  const [amount, setAmount] = useState('');
  const [notes, setNotes] = useState('');
  
  // UI States
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');

  const fetchWalletData = () => {
    if (user?.walletAddress) {
      profileService.getWalletBalance(user.walletAddress).then(setBalance);
      profileService.getWalletHistory(user.walletAddress).then(setRecentTrades);
    }
  };

  useEffect(() => {
    fetchWalletData();
  }, [user?.walletAddress]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user?.walletAddress) return;
    
    setLoading(true);
    setError('');
    setSuccess('');
    
    const transferAmount = parseFloat(amount);
    if (isNaN(transferAmount) || transferAmount <= 0) {
      setError('Quantia inválida.');
      setLoading(false);
      return;
    }
    
    if (transferAmount > balance) {
      setError('Saldo insuficiente.');
      setLoading(false);
      return;
    }
    
    // Add prefix if it's a payment
    const finalNotes = activeTab === 'pay' ? `Payment: ${notes}` : (notes || 'Transferência');

    try {
      const isSuccess = await profileService.transferDtc(user.walletAddress, toAddress, transferAmount, finalNotes);
      if (isSuccess) {
        setSuccess(activeTab === 'pay' ? 'Pagamento realizado com sucesso!' : 'Transferência realizada com sucesso!');
        setToAddress('');
        setAmount('');
        setNotes('');
        fetchWalletData(); // Refresh balance and history
      } else {
        setError('Falha ao processar a operação.');
      }
    } catch (err: any) {
      setError(err.message || 'Erro inesperado.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6 max-w-5xl">
      <div>
        <h2 className="text-xl font-medium tracking-tight mb-1">Minha Carteira</h2>
        <p className="text-sm text-zinc-500">Gerencie seus tokens DTC, staking e acompanhe o mercado.</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Total Wallet */}
        <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl p-6 relative overflow-hidden flex flex-col">
          <div className="flex items-center gap-3 mb-4">
            <div className="w-10 h-10 rounded-xl bg-blue-500/10 flex items-center justify-center">
              <Wallet className="w-5 h-5 text-metallic-blue" />
            </div>
            <span className="text-sm font-medium text-zinc-400">Saldo Total na Carteira</span>
          </div>
          <div className="text-3xl font-mono text-zinc-100 mb-1">
            {balance.toFixed(2)} <span className="text-metallic-blue text-sm">DTC</span>
          </div>
          <div className="text-xs text-zinc-500 font-mono">~ ${(balance * 1.45).toFixed(2)} USD</div>
        </div>

        {/* Staking */}
        <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl p-6 relative overflow-hidden flex flex-col">
          <div className="absolute inset-0 bg-metallic-blue/[0.02]"></div>
          <div className="flex items-center gap-3 mb-4 z-10">
            <div className="w-10 h-10 rounded-xl bg-metallic-blue/10 flex items-center justify-center">
              <Activity className="w-5 h-5 text-metallic-blue" />
            </div>
            <span className="text-sm font-medium text-zinc-400">Valor em Staking (Travado)</span>
          </div>
          <div className="text-3xl font-mono text-zinc-100 mb-1 z-10">
            0.00 <span className="text-metallic-blue text-sm">DTC</span>
          </div>
          <div className="text-xs text-zinc-500 font-mono z-10 flex items-center gap-2">
            Rendimento esperado: <span className="text-metallic-blue">8.5% APY</span>
          </div>
        </div>

        {/* Market Variation */}
        <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl p-6 relative overflow-hidden flex flex-col">
          <div className="flex items-center gap-3 mb-4">
            <div className="w-10 h-10 rounded-xl bg-violet-500/10 flex items-center justify-center">
              <TrendingUp className="w-5 h-5 text-metallic-violet" />
            </div>
            <span className="text-sm font-medium text-zinc-400">Variação de Mercado</span>
          </div>
          <div className="flex items-end gap-3 mb-1">
            <div className="text-3xl font-mono text-metallic-blue">+14.2%</div>
          </div>
          <div className="text-xs text-zinc-500 font-mono mt-1">Valorização dos DTCs em staking (30d)</div>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {/* Actions (Transfer/Pay) */}
        <div className="col-span-1 xl:col-span-2 bg-[#0c0c0c] border border-white/5 rounded-2xl flex flex-col overflow-hidden relative">
          
          {/* Tabs */}
          <div className="flex border-b border-white/5">
            <button
              onClick={() => { setActiveTab('transfer'); setError(''); setSuccess(''); }}
              className={cn(
                "flex-1 flex items-center justify-center gap-2 py-4 text-sm font-medium transition-colors border-b-2",
                activeTab === 'transfer' ? "border-metallic-blue text-metallic-blue bg-metallic-blue/5" : "border-transparent text-zinc-500 hover:text-zinc-300 hover:bg-white/5"
              )}
            >
              <Send className="w-4 h-4" /> Transferir DTC
            </button>
            <button
              onClick={() => { setActiveTab('pay'); setError(''); setSuccess(''); }}
              className={cn(
                "flex-1 flex items-center justify-center gap-2 py-4 text-sm font-medium transition-colors border-b-2",
                activeTab === 'pay' ? "border-metallic-violet text-metallic-violet bg-metallic-violet/5" : "border-transparent text-zinc-500 hover:text-zinc-300 hover:bg-white/5"
              )}
            >
              <QrCode className="w-4 h-4" /> Pagar com DTC
            </button>
          </div>

          <form onSubmit={handleSubmit} className="p-6 md:p-8 flex-1 flex flex-col justify-center">
            
            <AnimatePresence mode="wait">
              <motion.div
                key={activeTab}
                initial={{ opacity: 0, x: 10 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -10 }}
                className="space-y-6"
              >
                {error && (
                  <div className="p-3 bg-red-500/10 border border-red-500/20 rounded-lg text-red-400 text-sm">
                    {error}
                  </div>
                )}
                {success && (
                  <div className="p-3 bg-metallic-blue/10 border border-metallic-blue/20 rounded-lg text-metallic-white text-sm">
                    {success}
                  </div>
                )}

                <div className="space-y-4">
                  <div>
                    <label className="block text-sm font-medium text-zinc-400 mb-1">
                      {activeTab === 'transfer' ? 'Endereço de Destino' : 'Endereço do Lojista/Cobrador'}
                    </label>
                    <input
                      type="text"
                      required
                      value={toAddress}
                      onChange={(e) => setToAddress(e.target.value)}
                      placeholder="0x..."
                      className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-sm text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:ring-2 focus:ring-metallic-blue/50"
                    />
                  </div>
                  
                  <div>
                    <label className="block text-sm font-medium text-zinc-400 mb-1">Quantia (DTC)</label>
                    <div className="relative">
                      <input
                        type="number"
                        required
                        step="0.01"
                        min="0.01"
                        value={amount}
                        onChange={(e) => setAmount(e.target.value)}
                        placeholder="0.00"
                        className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-sm text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:ring-2 focus:ring-metallic-blue/50"
                      />
                      <button 
                        type="button"
                        onClick={() => setAmount(balance.toString())}
                        className="absolute right-3 top-1/2 -translate-y-1/2 text-[10px] uppercase font-mono bg-white/10 hover:bg-white/20 text-zinc-300 px-2 py-1 rounded transition-colors"
                      >
                        Máximo
                      </button>
                    </div>
                  </div>

                  <div>
                    <label className="block text-sm font-medium text-zinc-400 mb-1">
                      {activeTab === 'transfer' ? 'Nota (Opcional)' : 'Descrição do Pedido (Opcional)'}
                    </label>
                    <input
                      type="text"
                      value={notes}
                      onChange={(e) => setNotes(e.target.value)}
                      placeholder={activeTab === 'transfer' ? 'Ex: Pagamento do jantar' : 'Ex: Pedido #1234'}
                      className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-sm text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:ring-2 focus:ring-metallic-blue/50"
                    />
                  </div>
                </div>

                <button
                  type="submit"
                  disabled={loading}
                  className={cn(
                    "w-full flex items-center justify-center gap-2 py-3.5 rounded-xl font-medium transition-all",
                    activeTab === 'transfer' 
                      ? "bg-metallic-blue hover:bg-metallic-blue/80 text-black shadow-[0_0_15px_var(--color-metallic-blue)]" 
                      : "bg-metallic-violet hover:bg-metallic-violet/80 text-white shadow-[0_0_15px_var(--color-metallic-violet)]",
                    loading && "opacity-70 cursor-not-allowed"
                  )}
                >
                  {loading ? (
                    <span className="animate-pulse">Processando...</span>
                  ) : (
                    <>
                      {activeTab === 'transfer' ? 'Confirmar Transferência' : 'Confirmar Pagamento'} <ArrowRight className="w-4 h-4" />
                    </>
                  )}
                </button>
              </motion.div>
            </AnimatePresence>
          </form>
        </div>

        {/* Recent Trades */}
        <div className="col-span-1 bg-[#0c0c0c] border border-white/5 rounded-2xl p-6 flex flex-col">
          <h3 className="text-sm font-medium text-zinc-200 mb-6">Últimas Negociações</h3>
          <div className="flex-1 overflow-y-auto pr-2 space-y-3">
            {recentTrades.length === 0 ? (
              <div className="text-sm text-zinc-500 font-mono text-center mt-10">Nenhuma transação encontrada.</div>
            ) : (
              recentTrades.slice(0, 10).map((trade, i) => {
                const isIncoming = trade.toAddress === user?.walletAddress;
                return (
                  <div key={trade.id || i} className="flex justify-between items-center border-b border-white/5 pb-3 last:border-0 last:pb-0">
                    <div className="flex items-center gap-3">
                      {isIncoming ? (
                        <ArrowUpRight className="w-4 h-4 text-metallic-blue" />
                      ) : (
                        <ArrowDownRight className="w-4 h-4 text-red-400" />
                      )}
                      <div>
                        <div className="text-sm font-mono text-zinc-200">{trade.amount.toFixed(2)} DTC</div>
                        <div className="text-[10px] text-zinc-500 uppercase">{isIncoming ? 'Entrada' : 'Saída'}</div>
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="text-sm font-mono text-zinc-300 truncate max-w-[80px]" title={isIncoming ? trade.fromAddress : trade.toAddress}>
                        {isIncoming ? trade.fromAddress?.substring(0, 5) : trade.toAddress?.substring(0, 5)}...
                      </div>
                      <div className="text-[10px] text-zinc-500">
                        {new Date(trade.timestamp).toLocaleDateString()}
                      </div>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
