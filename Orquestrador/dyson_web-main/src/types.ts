export type TabId = 'chat' | 'network' | 'profile' | 'health' | 'graph' | 'marketplace';

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: Date;
  tokensConsumed?: number;
}

export interface NetworkPeer {
  id: string;
  ip: string;
  latency: number;
  status: 'active' | 'syncing' | 'idle';
  contributionScore: number;
}

export interface NodeMetrics {
  mcpContextUsed: number;
  mcpContextTotal: number;
  dtcBalance: number;
  valesDbSize: number;
  activePeers: number;
  ramUsage: number;
}
