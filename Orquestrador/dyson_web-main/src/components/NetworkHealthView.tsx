import React, { useMemo } from 'react';
import { Network, Activity, Server, Radio, ShieldCheck, HeartPulse, Cpu, Orbit } from 'lucide-react';
import { NodeMetrics } from '../types';

export function NetworkHealthView({ metrics, onNavigateToNetwork }: { metrics: NodeMetrics, onNavigateToNetwork: () => void }) {
  const [healthData, setHealthData] = React.useState({
    totalNodes: 0,
    onlineNodes: 0,
    offlineNodes: 0,
    uptime: 99.98,
    latency: 42,
    churnRate: 1.2,
    packetDelivery: 99.99,
    globalThroughput: "1.4 PB/s",
    knowledgeAreasTotal: 0,
    specializedAreas: 0,
    ourSpecializedNodes: 0
  });

  React.useEffect(() => {
    const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:5001/api';
    const token = localStorage.getItem('dyson_auth_token');
    fetch(`${apiBase}/node/health`, {
      headers: token ? { Authorization: `Bearer ${token}` } : undefined
    })
      .then(res => res.json())
      .then(data => {
        if (data && data.totalNodes !== undefined) {
          setHealthData(data);
        }
      })
      .catch(console.error);
  }, []);

  return (
    <div className="flex flex-col h-full bg-[#050505] overflow-y-auto p-4 md:p-8">
      <div className="max-w-5xl mx-auto w-full space-y-8 pb-12">
        {/* Header */}
        <header className="flex flex-col gap-2 border-b border-white/5 pb-6">
          <div className="flex items-center justify-between">
            <h2 className="text-2xl md:text-3xl font-display text-white flex items-center gap-3">
              <HeartPulse className="text-metallic-blue w-6 h-6 md:w-8 md:h-8" />
              Saúde da Rede Dyson
            </h2>
            <div className="flex items-center gap-2 px-3 py-1 bg-metallic-blue/10 border border-metallic-blue/20 rounded-full text-metallic-white text-xs font-mono">
              Status: Saudável
            </div>
          </div>
          <p className="text-sm text-zinc-400 max-w-3xl mt-2">
            Supervisão e auditoria de qualidade global da grade de conhecimento Peer-to-Peer. Monitoramento em tempo real de latência, disponibilidade de nós e especialização de área de conhecimento.
          </p>
        </header>

        {/* Core Global Status */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
           <MetricsCard title="Nós Online (Ativos)" value={healthData.onlineNodes.toLocaleString('pt-BR')}  icon={<Server className="w-5 h-5 text-metallic-blue" />} trend="Estável" onClick={onNavigateToNetwork} />
           <MetricsCard title="Nós Offline (Inativos)" value={healthData.offlineNodes.toLocaleString('pt-BR')} icon={<Radio className="w-5 h-5 text-zinc-500" />} trend="Normal" muteValue />
           <MetricsCard title="Áreas de Conhecimento" value={healthData.knowledgeAreasTotal.toLocaleString('pt-BR')} icon={<Network className="w-5 h-5 text-metallic-blue" />} onClick={onNavigateToNetwork} />
           <MetricsCard title="Áreas c/ Especialização" value={healthData.specializedAreas.toLocaleString('pt-BR')} icon={<Orbit className="w-5 h-5 text-metallic-violet" />} onClick={onNavigateToNetwork} />
        </div>

        {/* Deeper Analysis */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Peer Availability */}
          <div className="lg:col-span-2 bg-[#0a0a0a] border border-white/10 rounded-2xl p-6">
             <h3 className="text-sm font-medium text-white mb-6 flex items-center gap-2">
               <Activity className="w-4 h-4 text-metallic-blue" />
               Métricas de Qualidade P2P
             </h3>
             <div className="grid grid-cols-2 gap-4">
                <div className="p-4 bg-white/[0.02] rounded-xl border border-white/5">
                  <div className="text-xs text-zinc-500 font-mono mb-1">LATÊNCIA MÉDIA GLOBAL</div>
                  <div className="text-2xl font-light text-white">{healthData.latency} <span className="text-sm text-zinc-400">ms</span></div>
                </div>
                <div className="p-4 bg-white/[0.02] rounded-xl border border-white/5">
                  <div className="text-xs text-zinc-500 font-mono mb-1">TAXA DE CHURN (ROTATIVIDADE)</div>
                  <div className="text-2xl font-light text-white">{healthData.churnRate} <span className="text-sm text-zinc-400">% / h</span></div>
                </div>
                <div className="p-4 bg-white/[0.02] rounded-xl border border-white/5">
                  <div className="text-xs text-zinc-500 font-mono mb-1">ENTREGA DE PACOTES (PDR)</div>
                  <div className="text-2xl font-light text-white">{healthData.packetDelivery} <span className="text-sm text-zinc-400">%</span></div>
                </div>
                <div className="p-4 bg-white/[0.02] rounded-xl border border-white/5">
                  <div className="text-xs text-zinc-500 font-mono mb-1">THROUGHPUT GLOBAL</div>
                  <div className="text-2xl font-light text-white">{healthData.globalThroughput}</div>
                </div>
             </div>
          </div>

          {/* Specialization Status */}
          <div className="bg-metallic-blue/5 border border-metallic-blue/20 rounded-2xl p-6 relative overflow-hidden">
            <div className="absolute top-0 right-0 p-6 opacity-5">
               <ShieldCheck className="w-32 h-32 text-metallic-blue" />
            </div>
            <div className="relative z-10 h-full flex flex-col">
              <h3 className="text-sm font-medium text-metallic-blue mb-6 flex items-center gap-2">
                <Cpu className="w-4 h-4" />
                Nossos Nós Especializados
              </h3>
              <div className="flex-1 flex flex-col justify-center">
                 <div className="text-4xl md:text-5xl font-display font-medium text-white mb-2">
                   {healthData.ourSpecializedNodes.toLocaleString('pt-BR')}
                 </div>
                 <p className="text-sm text-metallic-blue/80 leading-relaxed">
                   DySons atualmente dedicados e ancorados às {healthData.specializedAreas} áreas de conhecimento de alta especialização.
                 </p>
              </div>
            </div>
          </div>
        </div>

      </div>
    </div>
  );
}

function MetricsCard({ title, value, icon, trend, muteValue = false, onClick }: { title: string, value: string | number, icon: React.ReactNode, trend?: string, muteValue?: boolean, onClick?: () => void }) {
  return (
    <div 
      onClick={onClick}
      className={`bg-[#0a0a0a] border border-white/10 rounded-2xl p-5 flex flex-col gap-3 ${onClick ? 'cursor-pointer hover:bg-[#111] hover:border-metallic-blue/30 transition-colors' : ''}`}
    >
       <div className="flex justify-between items-start">
         <span className="text-zinc-500 text-xs font-mono tracking-wide">{title}</span>
         {icon}
       </div>
       <div>
         <span className={`text-3xl font-display font-medium ${muteValue ? 'text-zinc-400' : 'text-white'}`}>{value}</span>
       </div>
       {trend && (
         <div className="text-[10px] text-zinc-500 bg-white/[0.03] self-start px-2 py-1 rounded">
           {trend}
         </div>
       )}
    </div>
  );
}
