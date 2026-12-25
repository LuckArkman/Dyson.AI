import React, { useState, useEffect } from 'react';
import { User, Mail, Activity, Calendar, Clock, Wallet, FileText, Settings, Shield, BookOpen, ArrowLeft, Hexagon, TerminalSquare, BrainCircuit } from 'lucide-react';
import { cn } from '../lib/utils';
import { motion } from 'motion/react';
import { WalletView } from './profile/WalletView';
import { ContractsView } from './profile/ContractsView';
import { SettingsView } from './profile/SettingsView';
import { SecurityView } from './profile/SecurityView';
import { DocsView } from './profile/DocsView';
import { AiContractsView } from './profile/AiContractsView';
import { EditProfileModal } from './profile/EditProfileModal';
import { useAuth } from '../contexts/AuthContext';
import { profileService, UserProfileData } from '../services/ProfileService';

type ProfileTab = 'overview' | 'wallet' | 'contracts' | 'ai-contracts' | 'settings' | 'security' | 'docs';

interface UserProfileProps {
  onClose: () => void;
}

export function UserProfile({ onClose }: UserProfileProps) {
  const [activeTab, setActiveTab] = useState<ProfileTab>('overview');
  const { user } = useAuth();
  const [balance, setBalance] = useState<number>(0);
  const [isEditingProfile, setIsEditingProfile] = useState(false);

  useEffect(() => {
    if (user?.walletAddress) {
      profileService.getWalletBalance(user.walletAddress).then(setBalance);
    }
  }, [user?.walletAddress]);

  const navItems = [
    { id: 'overview', label: 'Painel Geral', icon: User },
    { id: 'wallet', label: 'Minha Carteira', icon: Wallet },
    { id: 'contracts', label: 'Smart Contracts', icon: Hexagon },
    { id: 'ai-contracts', label: 'AI Contracts', icon: BrainCircuit },
    { id: 'settings', label: 'Configurações', icon: Settings },
    { id: 'security', label: 'Segurança', icon: Shield },
    { id: 'docs', label: 'Documentação', icon: BookOpen },
  ] as const;

  const renderContent = () => {
    switch (activeTab) {
      case 'overview':
        return (
          <div className="space-y-6 max-w-4xl">
            <div>
              <h2 className="text-xl font-medium tracking-tight mb-1">Visão Geral da Conta</h2>
              <p className="text-sm text-zinc-500">Métricas e detalhes do seu perfil Dyson.AI.</p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {/* Profile Card */}
              <div className="col-span-1 md:col-span-2 bg-[#0c0c0c] border border-white/5 rounded-2xl p-6 flex items-start gap-6 relative overflow-hidden">
                <div className="absolute top-0 right-0 w-64 h-64 bg-metallic-blue/5 rounded-full blur-3xl -translate-y-1/2 translate-x-1/2"></div>
                
                <button
                  onClick={() => setIsEditingProfile(true)}
                  className="absolute top-4 right-4 p-2 text-zinc-400 hover:text-white bg-white/5 hover:bg-white/10 rounded-lg transition-colors z-20"
                  title="Editar Perfil"
                >
                  <Settings className="w-5 h-5" />
                </button>

                <div className="w-16 h-16 rounded-2xl bg-zinc-800/50 border border-white/10 flex items-center justify-center shrink-0">
                  <span className="text-2xl font-bold font-mono text-metallic-blue">D.</span>
                </div>
                
                <div className="flex-1 z-10">
                  <div className="flex items-center gap-3 mb-1">
                    <h3 className="text-2xl font-medium tracking-tight">
                      {user?.personalName || user?.identity || 'Carregando...'}
                    </h3>
                    <span className="px-2 py-0.5 rounded-full bg-metallic-blue/10 text-metallic-blue text-[10px] font-mono border border-metallic-blue/20">
                      ATIVO
                    </span>
                  </div>
                  <div className="flex items-center gap-2 text-zinc-400 text-sm mb-4">
                    <Mail className="w-4 h-4" /> {user?.email || 'email@não.encontrado'}
                  </div>
                  
                  <div className="grid grid-cols-2 gap-y-4 gap-x-8 text-sm">
                    <div>
                      <span className="block text-xs text-zinc-500 font-mono mb-1">Membro desde</span>
                      <div className="flex items-center gap-2">
                        <Calendar className="w-4 h-4 text-metallic-blue" />
                        <span className="text-zinc-200">
                          {user?.createdAt 
                            ? new Date(user.createdAt).toLocaleDateString('pt-BR', { day: 'numeric', month: 'long', year: 'numeric' })
                            : 'Recuperando...'}
                        </span>
                      </div>
                    </div>
                    <div>
                      <span className="block text-xs text-zinc-500 font-mono mb-1">Tempo de conta</span>
                      <div className="flex items-center gap-2">
                        <Clock className="w-4 h-4 text-metallic-blue" />
                        <span className="text-zinc-200">Novato</span>
                      </div>
                    </div>
                    <div>
                      <span className="block text-xs text-zinc-500 font-mono mb-1">Último Acesso</span>
                      <div className="flex items-center gap-2">
                        <Activity className="w-4 h-4 text-metallic-blue" />
                        <span className="text-zinc-200">Agora mesmo</span>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Wallet Card */}
              <div className="bg-[#0c0c0c] border border-metallic-blue/20 rounded-2xl p-6 relative overflow-hidden flex flex-col">
                <div className="absolute inset-0 bg-metallic-blue/[0.02]"></div>
                <div className="relative z-10 flex-1">
                  <div className="flex items-center justify-between mb-4">
                    <div className="w-10 h-10 rounded-xl bg-metallic-blue/10 flex items-center justify-center">
                      <Wallet className="w-5 h-5 text-metallic-blue" />
                    </div>
                  </div>
                  <h4 className="text-sm font-medium text-zinc-400 mb-1">Carteira Web3 (DTC)</h4>
                  <div className="text-2xl font-mono text-zinc-100 mb-4">
                    {balance.toFixed(2)} <span className="text-metallic-blue text-sm">DTC</span>
                  </div>
                  <div className="bg-black/40 border border-white/5 rounded-lg p-3">
                    <div className="text-xs text-zinc-500 mb-1">Endereço Conectado</div>
                    <div className="text-xs font-mono text-zinc-300 truncate" title={user?.walletAddress}>
                      {user?.walletAddress 
                        ? `${user.walletAddress.substring(0, 6)}...${user.walletAddress.substring(user.walletAddress.length - 4)}`
                        : '0x000...0000'}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        );
      case 'wallet':
        return <WalletView />;
      case 'contracts':
        return <ContractsView />;
      case 'ai-contracts':
        return <AiContractsView />;
      case 'settings':
        return <SettingsView />;
      case 'security':
        return <SecurityView />;
      case 'docs':
        return <DocsView />;
      default:
        return null;
    }
  };

  return (
    <div className="flex h-full w-full bg-[#050505] text-white">
      {/* Profile Sidebar */}
      <div className="w-64 border-r border-white/5 bg-[#0a0a0a] flex flex-col h-full shrink-0">
        <div className="p-4 border-b border-white/5">
          <button 
            onClick={onClose}
            className="flex items-center gap-2 text-sm text-zinc-400 hover:text-white transition-colors py-2 group"
          >
            <ArrowLeft className="w-4 h-4 group-hover:-translate-x-1 transition-transform" />
            Voltar ao Motor
          </button>
        </div>
        <div className="p-6 pb-2">
            <h2 className="font-display font-medium text-lg tracking-tight">Perfil Dyson</h2>
        </div>
        <nav className="flex-1 p-4 space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={cn(
                  "w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all duration-200",
                  isActive
                    ? "text-metallic-blue bg-metallic-blue/10"
                    : "text-zinc-400 hover:text-zinc-200 hover:bg-white/5"
                )}
              >
                <Icon className="w-4 h-4" />
                {item.label}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Main Profile Content */}
      <div className="flex-1 h-full overflow-y-auto w-full p-8 md:p-12 relative">
        {/* Ambient Top Glow */}
        <div className="absolute top-0 left-0 w-full h-px bg-gradient-to-r from-transparent via-metallic-blue/20 to-transparent"></div>
        <div className="absolute top-0 left-1/2 -translate-x-1/2 w-[800px] h-[300px] bg-metallic-blue/5 rounded-[100%] blur-[100px] pointer-events-none"></div>
        
        <motion.div
           key={activeTab}
           initial={{ opacity: 0, y: 10 }}
           animate={{ opacity: 1, y: 0 }}
           transition={{ duration: 0.2 }}
           className="relative z-10 w-full"
        >
          {renderContent()}
        </motion.div>

        {/* Modal de Edição de Perfil */}
        {isEditingProfile && user && (
          <EditProfileModal
            user={user as unknown as UserProfileData}
            onClose={() => setIsEditingProfile(false)}
            onSaveSuccess={() => setIsEditingProfile(false)}
          />
        )}
      </div>
    </div>
  );
}
