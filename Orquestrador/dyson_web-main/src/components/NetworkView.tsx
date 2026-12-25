import React, { useState } from 'react';
import { motion } from 'motion/react';
import { Network, CircleDollarSign, ArrowUpRight, ArrowDownRight, Server, Globe2, Activity } from 'lucide-react';
import { NodeMetrics } from '../types';
import { NetworkGraphView } from './NetworkGraph';

export function NetworkView({ metrics }: { metrics: NodeMetrics }) {
  const [showGraph, setShowGraph] = useState(false);

  if (showGraph) {
    return <NetworkGraphView onBack={() => setShowGraph(false)} />;
  }

  return (
    <div className="flex flex-col h-full bg-[#050505] overflow-y-auto p-4 md:p-8">
      <div className="max-w-5xl mx-auto w-full space-y-8">
        
        {/* Header */}
        <header className="flex flex-col gap-2 border-b border-white/5 pb-6">
          <div className="flex items-center justify-between">
            <h2 className="text-2xl md:text-3xl font-display text-white flex items-center gap-3">
              <Network className="text-metallic-violet w-6 h-6 md:w-8 md:h-8" />
              Economia Descentralizada
            </h2>
            <div className="flex items-center gap-2 px-3 py-1 bg-violet-500/10 border border-violet-500/20 rounded-full text-violet-300 text-xs font-mono">
              IP: 192.168.1.105:8472
            </div>
          </div>
          <p className="text-sm text-zinc-400 max-w-3xl mt-2">
            Dyson Token Coin (DTC) atua como combustível computacional. Stake seus recursos ociosos para ganhar DTC ou gaste DTC em inferências avançadas. A grade é peer-to-peer e auto-regulada.
          </p>
        </header>

        {/* Dashboard Grid */}
        <div className="grid grid-cols-1 md:grid-cols-12 gap-6">
          
          {/* Main Wallet Card */}
          <div className="md:col-span-8 bg-gradient-to-br from-[#0c0c0c] to-black border border-white/10 rounded-2xl p-6 md:p-8 relative overflow-hidden">
            <div className="absolute top-0 right-0 p-8 opacity-10">
              <CircleDollarSign className="w-48 h-48 text-metallic-violet" />
            </div>
            <div className="relative z-10">
              <span className="text-zinc-500 text-sm font-mono tracking-wider">SALDO ATUAL DTC</span>
              <h3 className="text-5xl md:text-7xl font-display font-medium text-white flex items-baseline gap-2 mt-2">
                {metrics.dtcBalance.toFixed(2)}
                <span className="text-xl md:text-2xl text-metallic-violet">DTC</span>
              </h3>
              
              <div className="flex gap-4 mt-8">
                <button className="flex items-center gap-2 bg-violet-600 hover:bg-violet-700 text-white px-5 py-2.5 rounded-lg text-sm font-medium transition">
                  <ArrowUpRight className="w-4 h-4" /> Transferir
                </button>
                <button className="flex items-center gap-2 bg-white/[0.05] border border-white/10 text-white hover:bg-white/[0.1] px-5 py-2.5 rounded-lg text-sm font-medium transition">
                  <ArrowDownRight className="w-4 h-4" /> Staking (Nó Validado)
                </button>
              </div>
            </div>
          </div>

          {/* Grid Stats */}
          <div className="md:col-span-4 flex flex-col gap-6">
            <button 
              onClick={() => setShowGraph(true)}
              className="flex-1 bg-white/[0.02] border border-white/5 rounded-2xl p-6 flex flex-col justify-center text-left hover:bg-white/[0.05] hover:border-metallic-blue/30 transition shadow-none hover:shadow-[0_0_15px_rgba(16,185,129,0.1)] group"
            >
              <div className="flex items-center gap-3 text-zinc-400 mb-2">
                <Globe2 className="w-5 h-5 group-hover:text-metallic-blue transition-colors" />
                <span className="text-sm group-hover:text-zinc-200 transition-colors border-b border-transparent group-hover:border-metallic-blue/30">Peers Conectados</span>
              </div>
              <div className="text-3xl font-mono text-metallic-blue flex items-center gap-3">
                {metrics.activePeers}
                <span className="relative flex h-3 w-3">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-metallic-blue opacity-75"></span>
                  <span className="relative inline-flex rounded-full h-3 w-3 bg-metallic-blue"></span>
                </span>
              </div>
            </button>
            
            <div className="flex-1 bg-white/[0.02] border border-white/5 rounded-2xl p-6 flex flex-col justify-center">
              <div className="flex items-center gap-3 text-zinc-400 mb-2">
                <Server className="w-5 h-5" />
                <span className="text-sm">Status do Nó (Grid)</span>
              </div>
              <div className="text-lg font-mono text-zinc-200">
                Ocioso / Minerando
              </div>
              <div className="text-xs text-zinc-500 mt-2">1500 DTC em Stake</div>
            </div>
          </div>

        </div>

        {/* Transaction History */}
        <div className="bg-white/[0.02] border border-white/5 rounded-2xl p-6">
          <h3 className="text-lg font-medium text-white mb-6 flex items-center gap-2">
            <Activity className="w-5 h-5 text-zinc-400" />
            Consumo e Recompensas (Gas)
          </h3>
          <div className="space-y-1">
            <TransactionRow type="reward" amount="+ 1.25 DTC" desc="Recompensa de Staking (Processamento Peer)" time="Há 10 min" />
            <TransactionRow type="expense" amount="- 0.05 DTC" desc="Inferência LLM (Motor Causal)" time="Há 12 min" />
            <TransactionRow type="expense" amount="- 0.12 DTC" desc="Indexação Semântica ValesDB" time="Há 2 horas" />
            <TransactionRow type="reward" amount="+ 0.80 DTC" desc="Recompensa de Staking (Processamento Peer)" time="Há 4 horas" />
          </div>
        </div>

      </div>
    </div>
  );
}

function TransactionRow({ type, amount, desc, time }: { type: 'reward' | 'expense'; amount: string; desc: string; time: string }) {
  return (
    <div className="flex items-center justify-between p-4 hover:bg-white/[0.03] rounded-xl transition border-b border-white/[0.02] last:border-0">
      <div className="flex flex-col">
        <span className="text-sm text-zinc-200">{desc}</span>
        <span className="text-xs text-zinc-500">{time}</span>
      </div>
      <span className={`font-mono text-sm ${type === 'reward' ? 'text-metallic-blue' : 'text-rose-400'}`}>
        {amount}
      </span>
    </div>
  );
}
