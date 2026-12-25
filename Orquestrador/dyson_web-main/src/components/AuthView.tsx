import React, { useState } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { Terminal, Lock, Key, ChevronRight, Fingerprint, Wallet, Mail, AlertCircle } from 'lucide-react';
import { cn } from '../lib/utils';
import { useAuthController } from '../controllers/useAuthController';

type AuthMode = 'login' | 'register';

export function AuthView({ onLogin }: { onLogin: () => void }) {
  const [authMode, setAuthMode] = useState<AuthMode>('login');
  const [identity, setIdentity] = useState('');
  const [passphrase, setPassphrase] = useState('');
  const [isWeb3Connecting, setIsWeb3Connecting] = useState(false);
  const [successMessage, setSuccessMessage] = useState('');

  const { login, register, isLoading: isConnecting, error, clearError } = useAuthController();

  const handleConnect = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!identity || !passphrase) return;

    clearError();
    setSuccessMessage('');
    try {
      if (authMode === 'login') {
        await login(identity, passphrase);
        setSuccessMessage('Autenticação bem-sucedida! Sincronizando nó com a rede...');
        await new Promise(resolve => setTimeout(resolve, 1500));
      } else {
        await register(identity, passphrase);
        setSuccessMessage('Registro concluído! Sua chave foi ancorada na D.AI-Chain.');
        await new Promise(resolve => setTimeout(resolve, 1500));
      }
      onLogin();
    } catch (err: any) {
      // O erro já está sendo gerenciado pelo controller
    }
  };

  const handleWeb3Connect = () => {
    setIsWeb3Connecting(true);
    clearError();
    // Simulate Metamask connection delay (implementar Nethereum Web3 depois)
    setTimeout(() => {
      setIsWeb3Connecting(false);
      onLogin();
    }, 2000);
  };

  return (
    <div className="flex items-center justify-center min-h-screen w-full bg-[#050505] relative overflow-hidden">
      {/* Background glow effects */}
      <div className="absolute top-1/4 left-1/4 w-[500px] h-[500px] bg-metallic-blue/5 rounded-full blur-[120px] pointer-events-none" />
      <div className="absolute bottom-1/4 right-1/4 w-[400px] h-[400px] bg-violet-500/5 rounded-full blur-[100px] pointer-events-none" />

      <motion.div 
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, ease: "easeOut" }}
        className="w-full max-w-md p-8 relative z-10"
      >
        <div className="bg-black/60 border border-white/10 rounded-3xl p-8 backdrop-blur-xl shadow-2xl overflow-hidden relative">
          <div className="absolute top-0 left-0 w-full h-1 bg-gradient-to-r from-metallic-blue via-blue-500 to-violet-500" />
          
          <div className="flex flex-col items-center justify-center mb-8">
            <div className="w-16 h-16 rounded-2xl bg-white/[0.03] border border-white/10 flex items-center justify-center shadow-[0_0_30px_rgba(255,255,255,0.05)] mb-4">
               <Fingerprint className="w-8 h-8 text-metallic-blue" />
            </div>
            <h1 className="font-display text-2xl font-medium tracking-tight text-white">Dyson.AI Network</h1>
            <p className="text-zinc-500 text-sm font-mono mt-2 uppercase">
              {authMode === 'login' ? 'Autenticação de Nó' : 'Registro de Novo Nó'}
            </p>
          </div>

          <div className="flex bg-white/[0.03] p-1 rounded-xl mb-8 border border-white/5">
            <button
              onClick={() => setAuthMode('login')}
              className={cn(
                "flex-1 py-2 text-xs font-mono tracking-wider rounded-lg transition-all",
                authMode === 'login' ? "bg-white/[0.08] text-white shadow-sm" : "text-zinc-500 hover:text-zinc-300"
              )}
            >
              CONECTAR
            </button>
            <button
              onClick={() => setAuthMode('register')}
              className={cn(
                "flex-1 py-2 text-xs font-mono tracking-wider rounded-lg transition-all",
                authMode === 'register' ? "bg-white/[0.08] text-white shadow-sm" : "text-zinc-500 hover:text-zinc-300"
              )}
            >
              REGISTRAR
            </button>
          </div>

          {error && (
            <div className="mb-4 p-3 rounded-lg bg-red-500/10 border border-red-500/30 flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
              <p className="text-xs text-red-300 font-mono leading-tight">{error}</p>
            </div>
          )}

          {successMessage && (
            <div className="mb-4 p-3 rounded-lg bg-metallic-blue/10 border border-metallic-blue/30 flex items-start gap-2">
              <Fingerprint className="w-4 h-4 text-metallic-blue shrink-0 mt-0.5" />
              <p className="text-xs text-metallic-white font-mono leading-tight">{successMessage}</p>
            </div>
          )}

          <form onSubmit={handleConnect} className="space-y-5">
            <div className="space-y-1.5">
              <label className="text-xs font-mono text-zinc-400 pl-1 uppercase tracking-wider">Identidade do Nó / Email</label>
              <div className="relative">
                <div className="absolute inset-y-0 left-0 pl-4 flex items-center pointer-events-none">
                  <Mail className="w-4 h-4 text-zinc-500" />
                </div>
                <input
                  type="text"
                  value={identity}
                  onChange={(e) => setIdentity(e.target.value)}
                  className="w-full bg-[#0a0a0a] border border-white/10 rounded-xl py-3 pl-11 pr-4 text-white font-mono text-sm focus:outline-none focus:border-metallic-blue/50 focus:ring-1 focus:ring-metallic-blue/50 transition-all placeholder:text-zinc-700"
                  placeholder="node_id ou email"
                  required
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-mono text-zinc-400 pl-1 uppercase tracking-wider">Chave Criptográfica / Senha</label>
              <div className="relative group">
                <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
                  <Key className="w-4 h-4 text-metallic-blue/50 group-focus-within:text-metallic-blue transition-colors" />
                </div>
                <input
                  type="password"
                  value={passphrase}
                  onChange={(e) => setPassphrase(e.target.value)}
                  className="w-full bg-black/40 border border-white/10 rounded-xl py-3 pl-10 pr-4 text-sm text-zinc-200 placeholder-zinc-600 focus:outline-none focus:border-metallic-blue/50 focus:ring-1 focus:ring-metallic-blue/50 transition-all font-mono"
                  placeholder="••••••••••••"
                  required
                />
              </div>
            </div>


            <button
              type="submit"
              disabled={isConnecting || isWeb3Connecting || !identity || !passphrase}
              className={cn(
                "w-full mt-8 py-3.5 rounded-xl flex items-center justify-center gap-2 text-sm font-medium transition-all duration-300",
                isConnecting || !identity || !passphrase
                  ? "bg-white/5 text-zinc-500 cursor-not-allowed border border-white/5"
                  : "bg-metallic-blue/10 hover:bg-metallic-blue/20 text-metallic-blue border border-metallic-blue/30 hover:border-metallic-blue/50 hover:shadow-[0_0_20px_rgba(16,185,129,0.2)]"
              )}
            >
              {isConnecting ? (
                <>
                  <div className="w-4 h-4 border-2 border-zinc-500 border-t-metallic-blue rounded-full animate-spin" />
                  <span>NEGOCIANDO CONEXÃO MCP...</span>
                </>
              ) : (
                <>
                  <Lock className="w-4 h-4" />
                  <span>{authMode === 'login' ? 'INICIALIZAR NÓ' : 'CRIAR IDENTIDADE E INICIALIZAR NÓ'}</span>
                  <ChevronRight className="w-4 h-4 opacity-70" />
                </>
              )}
            </button>
          </form>

          <div className="relative my-8">
            <div className="absolute inset-0 flex items-center">
              <div className="w-full border-t border-white/10"></div>
            </div>
            <div className="relative flex justify-center text-[10px] font-mono tracking-widest text-zinc-500">
              <span className="bg-[#0b0b0b] px-4">OR</span>
            </div>
          </div>

          <button
            type="button"
            onClick={handleWeb3Connect}
            disabled={isConnecting || isWeb3Connecting}
            className={cn(
              "w-full py-3.5 rounded-xl flex items-center justify-center gap-3 text-sm font-medium transition-all duration-300 border",
              isWeb3Connecting
                ? "bg-[#161616] border-white/10 text-zinc-500 cursor-wait"
                : "bg-gradient-to-r from-[#F6851B]/10 to-[#E2761B]/10 hover:from-[#F6851B]/20 hover:to-[#E2761B]/20 border-[#F6851B]/30 hover:border-[#F6851B]/50 text-white"
            )}
          >
            {isWeb3Connecting ? (
              <>
                <div className="w-4 h-4 border-2 border-zinc-500 border-t-[#F6851B] rounded-full animate-spin" />
                <span className="font-mono text-xs">SOLICITANDO ASSINATURA...</span>
              </>
            ) : (
              <>
                <Wallet className="w-5 h-5 text-[#F6851B]" />
                <span className="font-mono text-xs tracking-wider">
                  {authMode === 'login' ? 'CONECTAR COM METAMASK' : 'REGISTRAR COM METAMASK'}
                </span>
              </>
            )}
          </button>

          <div className="mt-8 pt-6 border-t border-white/5 text-center">
            <p className="text-[10px] text-zinc-600 font-mono">
              CONEXÃO SEGURA END-TO-END • ZERO DADOS NA NUVEM
            </p>
          </div>
        </div>
      </motion.div>
    </div>
  );
}
