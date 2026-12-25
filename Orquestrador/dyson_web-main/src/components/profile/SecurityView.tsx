import React, { useState } from 'react';
import { Shield, Key, SmartphoneNfc, MailCheck, ShieldCheck } from 'lucide-react';
import { cn } from '../../lib/utils';

export function SecurityView() {
  const [securityOpts, setSecurityOpts] = useState({
    twoFactor: true,
    emailConfirm: true,
    appAuthenticator: false,
  });

  const toggleOpt = (key: keyof typeof securityOpts) => {
    setSecurityOpts(p => ({ ...p, [key]: !p[key] }));
  };

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h2 className="text-xl font-medium tracking-tight mb-1">Segurança</h2>
        <p className="text-sm text-zinc-500">Mecanismos de autenticação, força de senha e controle de acesso web3.</p>
      </div>

      <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl overflow-hidden mb-6">
        <div className="p-6 flex items-center justify-between border-b border-white/5">
          <div className="flex gap-4 items-center">
            <Key className="w-5 h-5 text-metallic-blue" />
            <div>
              <h3 className="text-sm font-medium text-zinc-200">Força da sua Senha</h3>
              <p className="text-xs text-zinc-500 mt-1">Última alteração: há 3 meses.</p>
            </div>
          </div>
          <button className="px-3 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-xs font-medium transition-colors">
            Alterar Senha
          </button>
        </div>
        <div className="p-6 bg-white/[0.01]">
          <div className="flex gap-2 mb-2 w-full max-w-md">
            <div className="h-1.5 flex-1 rounded-full bg-metallic-blue"></div>
            <div className="h-1.5 flex-1 rounded-full bg-metallic-blue"></div>
            <div className="h-1.5 flex-1 rounded-full bg-metallic-blue"></div>
            <div className="h-1.5 flex-1 rounded-full bg-zinc-700"></div>
          </div>
          <span className="text-xs font-mono text-metallic-blue">Senha considerada Forte</span>
        </div>
      </div>

      <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl overflow-hidden">
        <div className="p-6 border-b border-white/5 flex items-center gap-3">
          <Shield className="w-5 h-5 text-zinc-400" />
          <h3 className="text-sm font-medium text-zinc-200">Camadas de Autenticação (2FA)</h3>
        </div>
        <div className="divide-y divide-white/5">
          <div className="p-6 flex items-center justify-between hover:bg-white/[0.02] transition-colors">
            <div className="flex gap-4 items-start">
              <ShieldCheck className="w-5 h-5 text-zinc-500 mt-0.5" />
              <div>
                <h4 className="text-sm font-medium text-zinc-200">Acesso via Dupla Camada (2FA Global)</h4>
                <p className="text-xs text-zinc-500 mt-1 max-w-md">Exige confirmação extra ao fazer login em novos dispositivos ou ips desconhecidos.</p>
              </div>
            </div>
            <button 
              onClick={() => toggleOpt('twoFactor')}
              className={cn("w-11 h-6 rounded-full relative transition-colors", securityOpts.twoFactor ? "bg-metallic-blue" : "bg-zinc-700")}
            >
              <div className={cn("absolute top-1 w-4 h-4 rounded-full bg-white transition-all transform", securityOpts.twoFactor ? "left-6" : "left-1")} />
            </button>
          </div>

          <div className="p-6 flex items-center justify-between hover:bg-white/[0.02] transition-colors">
            <div className="flex gap-4 items-start">
              <MailCheck className="w-5 h-5 text-zinc-500 mt-0.5" />
              <div>
                <h4 className="text-sm font-medium text-zinc-200">Email de Confirmação no Login</h4>
                <p className="text-xs text-zinc-500 mt-1 max-w-md">Envia um código de validação para o e-mail antes de concluir o login com a senha.</p>
              </div>
            </div>
            <button 
              onClick={() => toggleOpt('emailConfirm')}
              className={cn("w-11 h-6 rounded-full relative transition-colors", securityOpts.emailConfirm ? "bg-metallic-blue" : "bg-zinc-700")}
            >
              <div className={cn("absolute top-1 w-4 h-4 rounded-full bg-white transition-all transform", securityOpts.emailConfirm ? "left-6" : "left-1")} />
            </button>
          </div>

          <div className="p-6 flex items-center justify-between hover:bg-white/[0.02] transition-colors">
            <div className="flex gap-4 items-start">
              <SmartphoneNfc className="w-5 h-5 text-zinc-500 mt-0.5" />
              <div>
                <h4 className="text-sm font-medium text-zinc-200">Autenticação via App (Authy, Google)</h4>
                <p className="text-xs text-zinc-500 mt-1 max-w-md">Utilize um app instalador no seu smartphone para gerar os códigos temporários do 2FA.</p>
              </div>
            </div>
            <button 
              onClick={() => toggleOpt('appAuthenticator')}
              className={cn("w-11 h-6 rounded-full relative transition-colors", securityOpts.appAuthenticator ? "bg-metallic-blue" : "bg-zinc-700")}
            >
              <div className={cn("absolute top-1 w-4 h-4 rounded-full bg-white transition-all transform", securityOpts.appAuthenticator ? "left-6" : "left-1")} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
