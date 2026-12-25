import React, { useState, useEffect } from 'react';
import { ShoppingCart, ArrowUpRight, ArrowDownRight, Activity, Zap, DollarSign } from 'lucide-react';
import { cn } from '../lib/utils';
import { CandlestickChart, CandleDataPoint } from './CandlestickChart';
import { NodeMetrics } from '../types';
import { MarketplaceService, MarketPrice, MarketTrade } from '../services/MarketplaceService';
import { useAuth } from '../contexts/AuthContext';

const marketplaceService = new MarketplaceService();

export function MarketplaceView({ metrics }: { metrics: NodeMetrics }) {
  const { user } = useAuth();
  const [buyAmount, setBuyAmount] = useState('');
  const [sellAmount, setSellAmount] = useState('');
  const [marketData, setMarketData] = useState<MarketPrice>({ price: 1.45, changePercent: 0 });
  const [trades, setTrades] = useState<MarketTrade[]>([]);
  const [candles, setCandles] = useState<CandleDataPoint[]>([]);
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    fetchMarketData();
    fetchCandles();
    const interval = setInterval(() => {
      fetchMarketData();
      fetchCandles();
    }, 10000);
    return () => clearInterval(interval);
  }, []);

  const fetchCandles = async () => {
    const data = await marketplaceService.getCandles(60);
    if (data.length > 0) {
      setCandles(data);
    }
  };

  const fetchMarketData = async () => {
    const price = await marketplaceService.getPrice();
    setMarketData(price);
    const recentTrades = await marketplaceService.getTrades();
    setTrades(recentTrades);
  };

  const dtcPrice = marketData.price; // USD per DTC

  const handleBuy = async () => {
    if (!user || !buyAmount || isNaN(Number(buyAmount))) return;
    setIsLoading(true);
    const success = await marketplaceService.buyDtc(user.walletAddress, Number(buyAmount));
    if (success) {
      setBuyAmount('');
      await fetchMarketData();
    }
    setIsLoading(false);
  };

  const handleSell = async () => {
    if (!user || !sellAmount || isNaN(Number(sellAmount))) return;
    setIsLoading(true);
    const success = await marketplaceService.sellDtc(user.walletAddress, Number(sellAmount));
    if (success) {
      setSellAmount('');
      await fetchMarketData();
    }
    setIsLoading(false);
  };

  return (
    <div className="h-full flex flex-col p-4 md:p-8 overflow-y-auto">
      <div className="max-w-6xl mx-auto w-full space-y-6">
        <div>
          <h2 className="text-2xl font-medium tracking-tight mb-1 flex items-center gap-2">
            <ShoppingCart className="w-6 h-6 text-metallic-blue" />
            Marketplace de Tokens DTC
          </h2>
          <p className="text-sm text-zinc-500">Compre, venda e analise o mercado em tempo real dos Tokens Dyson de Computação.</p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Main Chart Section */}
          <div className="lg:col-span-2 space-y-6">
            <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl p-6 flex flex-col">
              <div className="flex justify-between items-start mb-6">
                <div>
                  <h3 className="text-sm font-medium text-zinc-200">DTC/USD</h3>
                  <div className="text-3xl font-mono text-zinc-100 mt-1">
                    ${marketData.price.toFixed(2)} 
                    <span className={cn("text-sm ml-2", marketData.changePercent >= 0 ? "text-metallic-blue" : "text-red-400")}>
                      {marketData.changePercent > 0 ? '+' : ''}{marketData.changePercent.toFixed(2)}%
                    </span>
                  </div>
                </div>
                <span className="text-[10px] text-zinc-500 font-mono flex items-center gap-1 uppercase bg-white/5 px-2 py-1 rounded-md">
                  <span className="w-1.5 h-1.5 rounded-full bg-metallic-blue animate-pulse"></span>
                  Mercado Aberto
                </span>
              </div>
              <div className="h-[300px] w-full border-y border-white/5 py-4">
                {candles.length === 0 ? (
                  <div className="h-full flex items-center justify-center text-zinc-500 text-sm">
                    <span className="animate-pulse">Carregando dados do mercado…</span>
                  </div>
                ) : (
                  <CandlestickChart data={candles} />
                )}
              </div>
              <div className="flex justify-between mt-4 text-[10px] text-zinc-500 font-mono">
                <span>Vol 24h: {candles.reduce((sum, c) => sum + c.volume, 0).toFixed(0)} ticks</span>
                <span>
                  Max: ${candles.length > 0 ? Math.max(...candles.map(c => c.h)).toFixed(2) : '—'} / Min: ${candles.length > 0 ? Math.min(...candles.map(c => c.l)).toFixed(2) : '—'}
                </span>
              </div>
            </div>

            {/* Trading History */}
            <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl p-6 flex flex-col h-[300px]">
              <h3 className="text-sm font-medium text-zinc-200 mb-4 flex items-center gap-2">
                <Activity className="w-4 h-4 text-zinc-400" /> Histórico de Negociações
              </h3>
              <div className="flex-1 overflow-y-auto pr-2 space-y-2">
                {trades.length === 0 ? (
                  <div className="text-xs text-zinc-500 text-center py-4">Sem transações recentes</div>
                ) : trades.map((trade) => (
                  <div key={trade.id} className="flex justify-between items-center border-b border-white/5 pb-2 last:border-0 last:pb-0">
                    <div className="flex items-center gap-3">
                      {trade.type === 'buy' ? (
                        <ArrowUpRight className="w-4 h-4 text-metallic-blue" />
                      ) : (
                        <ArrowDownRight className="w-4 h-4 text-red-400" />
                      )}
                      <div>
                        <div className="text-sm font-mono text-zinc-200">{trade.amount.toFixed(2)} DTC</div>
                        <div className="text-[10px] text-zinc-500 uppercase">{trade.type === 'buy' ? 'Compra' : 'Venda'}</div>
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="text-sm font-mono text-zinc-300">${trade.price.toFixed(2)}</div>
                      <div className="text-[10px] text-zinc-500">{new Date(trade.time).toLocaleTimeString()}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Action Cards */}
          <div className="space-y-6">
            {/* Buy Form */}
            <div className="bg-[#0a0a0a] border border-metallic-blue/20 rounded-2xl p-6 relative overflow-hidden flex flex-col">
              <div className="absolute inset-0 bg-metallic-blue/[0.02]"></div>
              <div className="relative z-10">
                <div className="flex items-center gap-2 mb-4">
                  <div className="w-8 h-8 rounded-lg bg-metallic-blue/10 flex items-center justify-center">
                    <ArrowUpRight className="w-4 h-4 text-metallic-blue" />
                  </div>
                  <h3 className="font-medium text-zinc-200">Comprar DTC</h3>
                </div>
                
                <div className="space-y-4">
                  <div>
                    <label className="text-[10px] text-zinc-500 font-mono uppercase mb-1.5 block">Quantidade (DTC)</label>
                    <div className="relative">
                      <input 
                        type="number" 
                        value={buyAmount}
                        onChange={(e) => setBuyAmount(e.target.value)}
                        className="w-full bg-black/40 border border-white/10 rounded-lg px-4 py-2.5 text-white font-mono outline-none focus:border-metallic-blue/50 transition-colors"
                        placeholder="0.00"
                      />
                      <span className="absolute right-4 top-1/2 -translate-y-1/2 text-sm text-zinc-500 font-mono">DTC</span>
                    </div>
                  </div>

                  <div className="flex justify-between items-center bg-white/5 rounded-lg py-2 px-3">
                    <span className="text-xs text-zinc-500">Total USD:</span>
                    <span className="font-mono text-sm text-zinc-200">
                      ${buyAmount ? (Number(buyAmount) * dtcPrice).toFixed(2) : '0.00'}
                    </span>
                  </div>

                  <button 
                    onClick={handleBuy}
                    disabled={isLoading || !buyAmount || Number(buyAmount) <= 0}
                    className="w-full bg-metallic-blue hover:bg-metallic-blue/80 disabled:opacity-50 disabled:hover:bg-metallic-blue text-black font-medium py-3 rounded-lg transition-colors flex items-center justify-center gap-2 shadow-[0_0_15px_var(--color-metallic-blue)]"
                  >
                    <Zap className="w-4 h-4" /> {isLoading ? 'Processando...' : 'Recarregar Carteira'}
                  </button>
                </div>
              </div>
            </div>

            {/* Sell Form */}
            <div className="bg-[#0a0a0a] border border-red-500/20 rounded-2xl p-6 relative overflow-hidden flex flex-col">
              <div className="absolute inset-0 bg-red-500/[0.02]"></div>
              <div className="relative z-10">
                <div className="flex items-center justify-between mb-4">
                  <div className="flex items-center gap-2">
                    <div className="w-8 h-8 rounded-lg bg-red-500/10 flex items-center justify-center">
                      <ArrowDownRight className="w-4 h-4 text-red-400" />
                    </div>
                    <h3 className="font-medium text-zinc-200">Vender DTC</h3>
                  </div>
                  <div className="text-xs text-zinc-500 font-mono">
                    Saldo: <span className="text-zinc-300">{metrics.dtcBalance.toFixed(1)}</span>
                  </div>
                </div>
                
                <div className="space-y-4">
                  <div>
                    <label className="text-[10px] text-zinc-500 font-mono uppercase mb-1.5 block">Quantidade (DTC)</label>
                    <div className="relative">
                      <input 
                        type="number" 
                        value={sellAmount}
                        onChange={(e) => setSellAmount(e.target.value)}
                        className="w-full bg-black/40 border border-white/10 rounded-lg px-4 py-2.5 text-white font-mono outline-none focus:border-red-500/50 transition-colors"
                        placeholder="0.00"
                      />
                      <button 
                        onClick={() => setSellAmount(metrics.dtcBalance.toString())}
                        className="absolute right-3 top-1/2 -translate-y-1/2 text-[10px] text-metallic-blue font-mono bg-metallic-blue/10 px-2 py-0.5 rounded hover:bg-metallic-blue/20 transition-colors uppercase"
                      >
                        Max
                      </button>
                    </div>
                  </div>

                  <div className="flex justify-between items-center bg-white/5 rounded-lg py-2 px-3">
                    <span className="text-xs text-zinc-500">Receber USD:</span>
                    <span className="font-mono text-sm text-zinc-200">
                      ${sellAmount ? (Number(sellAmount) * dtcPrice).toFixed(2) : '0.00'}
                    </span>
                  </div>

                  <button 
                    onClick={handleSell}
                    disabled={isLoading || !sellAmount || Number(sellAmount) <= 0}
                    className="w-full bg-red-500/10 hover:bg-red-500/20 disabled:opacity-50 disabled:hover:bg-red-500/10 text-red-400 border border-red-500/20 font-medium py-3 rounded-lg transition-colors flex items-center justify-center gap-2"
                  >
                    <DollarSign className="w-4 h-4" /> {isLoading ? 'Processando...' : 'Vender Mercado'}
                  </button>
                </div>
              </div>
            </div>
            
            <div className="text-xs text-zinc-500 text-center leading-relaxed">
              Taxa de rede (0.1%) aplicável para ordens de venda a mercado. Recargas (Fiat para DTC) são isentas de taxas Dyson.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
