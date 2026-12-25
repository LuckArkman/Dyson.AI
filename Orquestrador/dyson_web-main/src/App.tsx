import React, { useState } from 'react';
import { Cpu, Network, Shield, Menu, X, LogOut, MessageSquare, Plus, User, ChevronUp, Brain, ShoppingCart } from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import { TabId, NodeMetrics } from './types';
import { ChatView } from './components/ChatView';
import { NetworkView } from './components/NetworkView';
import { NetworkHealthView } from './components/NetworkHealthView';
import { NetworkGraphView } from './components/NetworkGraph';
import { AuthView } from './components/AuthView';
import { UserProfile } from './components/UserProfile';
import { MarketplaceView } from './components/MarketplaceView';
import { cn } from './lib/utils';
import { AuthProvider, useAuth } from './contexts/AuthContext';
import { MetricsProvider, useMetrics } from './contexts/MetricsContext';

function MainApp() {
  const { isAuthenticated, user, logout, checkAuth } = useAuth();
  const { metrics } = useMetrics();
  const [activeTab, setActiveTab] = useState<TabId>('chat');
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState(false);
  const [isUserMenuOpen, setIsUserMenuOpen] = useState(false);

  const [sessions, setSessions] = useState([
    { id: '1', title: 'Síntese de Topologia de Rede', date: 'Hoje' },
    { id: '2', title: 'Logs do Motor Semântico', date: 'Ontem' },
    { id: '3', title: 'Otimização de Custos DTC', date: '3 dias atrás' }
  ]);
  const [activeSession, setActiveSession] = useState('1');
  const [showAuth, setShowAuth] = useState(false);

  const handleNewSession = () => {
    const newSessionId = Date.now().toString();
    setSessions(prev => [{ id: newSessionId, title: 'Nova Síntese Semântica', date: 'Agora' }, ...prev]);
    setActiveSession(newSessionId);
    setActiveTab('chat');
    if (window.innerWidth < 768) setIsMobileMenuOpen(false);
  };

  const renderContent = () => {
    switch (activeTab) {
      case 'chat':
        return <ChatView 
          sessionId={activeSession} 
          metrics={metrics} 
          isAuthenticated={isAuthenticated} 
          onLoginClick={() => setShowAuth(true)} 
        />;
      case 'network':
        return <NetworkView metrics={metrics} />;
      case 'health':
        return <NetworkHealthView metrics={metrics} onNavigateToNetwork={() => setActiveTab('graph')} />;
      case 'graph':
        return <NetworkGraphView onBack={() => setActiveTab('health')} />;
      case 'marketplace':
        return <MarketplaceView metrics={metrics} />;
      case 'profile':
        return <UserProfile onClose={() => setActiveTab('chat')} />;
      default:
        return null;
    }
  };

  return (
    <div className="flex h-screen w-full bg-black text-white font-sans overflow-hidden">
      
      {/* Mobile Header Nav */}
      <div className="md:hidden absolute top-0 left-0 right-0 h-16 bg-black/80 backdrop-blur-md border-b border-white/10 z-50 flex items-center justify-between px-4">
        <div className="flex items-center gap-2 font-display font-medium text-lg tracking-tight">
          <div className="w-6 h-6 rounded-md bg-white flex items-center justify-center">
            <span className="text-black text-xs font-bold font-mono">D.</span>
          </div>
          <div className="flex items-center gap-2">
            Dyson.AI
            <button
              onClick={() => {
                setActiveTab('health');
                setIsMobileMenuOpen(false);
              }}
              className="p-1.5 hover:bg-white/10 rounded-md transition-colors text-zinc-400 hover:text-white"
              title="Saúde da Rede"
            >
              <Brain className="w-4 h-4" />
            </button>
          </div>
        </div>
        <button className="text-zinc-400 p-2" onClick={() => setIsMobileMenuOpen(!isMobileMenuOpen)}>
          {isMobileMenuOpen ? <X /> : <Menu />}
        </button>
      </div>

      {/* Sidebar Navigation */}
      <aside className={cn(
        "bg-[#0a0a0a] border-r border-white/5 w-64 md:flex flex-col z-40 transition-transform duration-300 absolute md:static inset-y-0 left-0",
        isMobileMenuOpen ? "translate-x-0 pt-16" : "-translate-x-full md:translate-x-0"
      )}>
        <div className="p-6 hidden md:flex items-center gap-3 border-b border-white/5">
          <div className="w-8 h-8 rounded-lg bg-white flex items-center justify-center shadow-[0_0_15px_rgba(255,255,255,0.2)]">
            <span className="text-black font-bold font-mono text-sm tracking-tighter">D.</span>
          </div>
          <div className="flex-1">
            <div className="flex items-center gap-2">
              <h1 className="font-display font-semibold tracking-tight text-lg leading-tight">Dyson.AI</h1>
              <button
                onClick={() => setActiveTab('health')}
                className="p-1.5 hover:bg-white/10 rounded-md transition-colors text-zinc-400 hover:text-white"
                title="Saúde da Rede"
              >
                <Brain className="w-4 h-4" />
              </button>
            </div>
            <span className="text-[10px] text-zinc-500 font-mono flex items-center gap-1">
              <Shield className="w-2.5 h-2.5" /> Edge Node Ativo
            </span>
          </div>
        </div>

        <nav className="flex-1 p-4 flex flex-col overflow-y-auto gap-2">
          <button
            onClick={() => {
              setActiveTab('chat');
              if (window.innerWidth < 768) setIsMobileMenuOpen(false);
            }}
            className={cn(
              "w-full flex items-center gap-3 px-4 py-3 rounded-xl text-sm font-medium transition-all duration-200 border border-transparent flex-none",
              activeTab === 'chat' 
                ? "text-white bg-metallic-blue/10 border-metallic-blue/20" 
                : "text-zinc-400 hover:bg-white/[0.03] hover:text-zinc-200"
            )}
          >
            <Cpu className={cn("w-5 h-5", activeTab === 'chat' ? "text-metallic-blue" : "text-zinc-500")} />
            Chat (Orquestrador)
          </button>

          <button
            onClick={() => {
              setActiveTab('marketplace');
              if (window.innerWidth < 768) setIsMobileMenuOpen(false);
            }}
            className={cn(
              "w-full flex items-center gap-3 px-4 py-3 rounded-xl text-sm font-medium transition-all duration-200 border border-transparent flex-none",
              activeTab === 'marketplace' 
                ? "text-white bg-metallic-blue/10 border-metallic-blue/20" 
                : "text-zinc-400 hover:bg-white/[0.03] hover:text-zinc-200"
            )}
          >
            <ShoppingCart className={cn("w-5 h-5", activeTab === 'marketplace' ? "text-metallic-blue" : "text-zinc-500")} />
            Marketplace DTC
          </button>

          <div className="mt-4 mb-4 flex-none">
            <button 
              onClick={handleNewSession}
              className="w-full flex items-center justify-center gap-2 bg-metallic-blue/10 hover:bg-metallic-blue/20 text-metallic-blue py-2.5 rounded-lg text-sm font-medium transition-colors border border-metallic-blue/20 shadow-[0_0_15px_var(--color-metallic-blue)]"
            >
              <Plus className="w-4 h-4" /> Nova Síntese Semântica
            </button>
          </div>

          <div className="text-[10px] text-zinc-500 font-mono tracking-widest px-2 mb-3 mt-2 flex-none uppercase">Histórico Local (Offline)</div>
          
          <div className="flex-1 overflow-y-auto space-y-1">
            {sessions.map((session) => (
              <button
                key={session.id}
                onClick={() => {
                  setActiveSession(session.id);
                  setActiveTab('chat');
                  if (window.innerWidth < 768) setIsMobileMenuOpen(false);
                }}
                className={cn(
                  "w-full flex flex-col items-start gap-1 p-3 rounded-xl transition-all border text-left",
                  activeSession === session.id && activeTab === 'chat'
                    ? "bg-white/[0.05] border-white/10 text-white"
                    : "bg-transparent border-transparent text-zinc-400 hover:bg-white/[0.02]"
                )}
              >
                <div className="flex items-center gap-2 w-full">
                  <MessageSquare className={cn("w-4 h-4 shrink-0", activeSession === session.id && activeTab === 'chat' ? "text-metallic-blue" : "text-zinc-600")} />
                  <span className="text-sm truncate font-medium">{session.title}</span>
                </div>
                <span className="text-[10px] text-zinc-500 font-mono pl-6">{session.date}</span>
              </button>
            ))}
          </div>
        </nav>

        <div className="p-4 border-t border-white/5 bg-black/20">
          <div className="rounded-xl border border-white/5 bg-white/[0.02] p-4 flex flex-col gap-3 mb-4">
            <div className="flex justify-between items-center text-xs">
              <span className="text-zinc-400">RAM Local Usage</span>
              <span className="font-mono text-zinc-200">{metrics.ramUsage} GB</span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-zinc-400">DTC Balance</span>
              <span className="font-mono text-metallic-violet">{metrics.dtcBalance.toFixed(1)}</span>
            </div>
            <div className="w-full bg-metallic-blue/10 text-metallic-blue text-[10px] uppercase font-mono text-center py-1.5 rounded-md mt-2 tracking-wider">
              Sistema Offline
            </div>
          </div>

          <div className="relative">
            {isAuthenticated ? (
              <>
                <AnimatePresence>
                  {isUserMenuOpen && (
                    <motion.div 
                      initial={{ opacity: 0, y: 10, scale: 0.95 }}
                      animate={{ opacity: 1, y: 0, scale: 1 }}
                      exit={{ opacity: 0, y: 10, scale: 0.95 }}
                      transition={{ duration: 0.15 }}
                      className="absolute bottom-full mb-2 left-0 w-full bg-[#0c0c0c] border border-white/10 rounded-xl shadow-xl overflow-hidden z-50 flex flex-col"
                    >
                      <button 
                        onClick={() => {
                          setIsUserMenuOpen(false);
                          setActiveTab('profile');
                          if (window.innerWidth < 768) setIsMobileMenuOpen(false);
                        }}
                        className="flex items-center gap-3 px-4 py-3 text-sm text-zinc-300 hover:text-white hover:bg-white/5 transition-colors text-left w-full"
                      >
                        <User className="w-4 h-4" /> Acessar Perfil
                      </button>
                      <div className="h-px bg-white/5 w-full"></div>
                      <button 
                        onClick={() => {
                          logout();
                          setIsUserMenuOpen(false);
                        }}
                        className="flex items-center gap-3 px-4 py-3 text-sm text-red-500 hover:bg-red-500/10 hover:text-red-400 transition-colors text-left w-full"
                      >
                        <LogOut className="w-4 h-4" /> Desconectar
                      </button>
                    </motion.div>
                  )}
                </AnimatePresence>

                <button 
                  onClick={() => setIsUserMenuOpen(!isUserMenuOpen)}
                  className="flex items-center justify-between w-full p-2 bg-white/[0.02] hover:bg-white/[0.05] border border-white/5 rounded-xl transition-colors text-left"
                >
                  <div className="flex items-center gap-3 min-w-0 pr-2">
                    <div className="w-8 h-8 rounded-full bg-metallic-blue/20 border border-metallic-blue/30 flex items-center justify-center shrink-0">
                      <User className="w-4 h-4 text-metallic-blue" />
                    </div>
                    <div className="flex flex-col min-w-0">
                      <span className="text-[13px] font-medium text-zinc-200 truncate">{user?.identity || 'Usuário'}</span>
                      <span className="text-[10px] text-zinc-500 font-mono truncate">Conta Pessoal</span>
                    </div>
                  </div>
                  <ChevronUp className="w-4 h-4 text-zinc-500 shrink-0" />
                </button>
              </>
            ) : (
              <button 
                onClick={() => setShowAuth(true)}
                className="w-full flex items-center justify-center gap-2 bg-metallic-blue/10 hover:bg-metallic-blue/20 text-metallic-blue p-3 rounded-xl text-sm font-medium transition-colors border border-metallic-blue/20"
              >
                <User className="w-4 h-4" /> Conectar à Rede
              </button>
            )}
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="flex-1 relative pt-16 md:pt-0 flex flex-col h-full overflow-hidden bg-[#050505]">
        <div className="flex-1 relative overflow-hidden">
          {renderContent()}
        </div>
      </main>
      
      {/* Mobile Overlay */}
      {isMobileMenuOpen && (
        <div 
          className="fixed inset-0 bg-black/60 backdrop-blur-sm z-30 md:hidden"
          onClick={() => setIsMobileMenuOpen(false)}
        />
      )}

      {/* Auth Modal Overlay */}
      <AnimatePresence>
        {showAuth && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm p-4"
          >
            <div className="relative w-full max-w-md">
              <button
                onClick={() => setShowAuth(false)}
                className="absolute -top-12 right-0 p-2 text-zinc-400 hover:text-white transition-colors"
              >
                <X className="w-6 h-6" />
              </button>
              <AuthView onLogin={() => {
                checkAuth();
                setShowAuth(false);
              }} />
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <MetricsProvider>
        <MainApp />
      </MetricsProvider>
    </AuthProvider>
  );
}
