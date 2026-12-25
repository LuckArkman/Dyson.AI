import React, { createContext, useContext, useState, useEffect } from 'react';
import { api } from '../lib/api';
import { NodeMetrics } from '../types';

interface MetricsContextType {
  metrics: NodeMetrics;
  refreshMetrics: () => Promise<void>;
}

const MetricsContext = createContext<MetricsContextType | undefined>(undefined);

const defaultMetrics: NodeMetrics = {
  mcpContextUsed: 0,
  mcpContextTotal: 2048,
  dtcBalance: 0,
  valesDbSize: 0,
  activePeers: 0,
  ramUsage: 0
};

export function MetricsProvider({ children }: { children: React.ReactNode }) {
  const [metrics, setMetrics] = useState<NodeMetrics>(defaultMetrics);

  const refreshMetrics = async () => {
    try {
      const [statusData, walletData] = await Promise.all([
        api.getMetrics().catch(() => null),
        api.getWalletBalance().catch(() => null)
      ]);

      if (statusData || walletData) {
        setMetrics(prev => ({
          ...prev,
          ...(statusData ? {
            activePeers: statusData.activePeers ?? prev.activePeers,
            ramUsage: statusData.ramUsage ?? prev.ramUsage,
            mcpContextUsed: statusData.mcpContextUsed ?? prev.mcpContextUsed,
            valesDbSize: statusData.valesDbSize ?? prev.valesDbSize
          } : {}),
          ...(walletData ? {
            dtcBalance: walletData.balance ?? prev.dtcBalance
          } : {})
        }));
      }
    } catch (err) {
      console.error("Erro ao atualizar métricas:", err);
    }
  };

  useEffect(() => {
    // Polling inicial de métricas a cada 10 segundos
    refreshMetrics();
    const interval = setInterval(refreshMetrics, 10000);
    return () => clearInterval(interval);
  }, []);

  return (
    <MetricsContext.Provider value={{ metrics, refreshMetrics }}>
      {children}
    </MetricsContext.Provider>
  );
}

export function useMetrics() {
  const context = useContext(MetricsContext);
  if (context === undefined) {
    throw new Error('useMetrics must be used within a MetricsProvider');
  }
  return context;
}
