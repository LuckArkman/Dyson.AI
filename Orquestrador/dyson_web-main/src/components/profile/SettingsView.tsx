import React, { useState } from 'react';
import { Settings, Bell, Mail, MessageSquare, Smartphone, TrendingUp } from 'lucide-react';
import { cn } from '../../lib/utils';

export function SettingsView() {
  const [prefs, setPrefs] = useState({
    emailRules: true,
    whatsappAlerts: false,
    smsFinancial: true,
    marketFluctuation: true,
  });

  const togglePref = (key: keyof typeof prefs) => {
    setPrefs(p => ({ ...p, [key]: !p[key] }));
  };

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h2 className="text-xl font-medium tracking-tight mb-1">Configurações e Notificações</h2>
        <p className="text-sm text-zinc-500">Personalize os alertas, avisos financeiros e canais de contato da sua conta.</p>
      </div>

      <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl overflow-hidden">
        <div className="p-6 border-b border-white/5 flex items-center gap-3">
          <Bell className="w-5 h-5 text-zinc-400" />
          <h3 className="text-sm font-medium text-zinc-200">Alertas de Comunicação</h3>
        </div>
        <div className="divide-y divide-white/5">
          <div className="p-6 flex items-center justify-between hover:bg-white/[0.02] transition-colors">
            <div className="flex gap-4 items-start">
              <Mail className="w-5 h-5 text-zinc-500 mt-0.5" />
              <div>
                <h4 className="text-sm font-medium text-zinc-200">Notificações por E-mail</h4>
                <p className="text-xs text-zinc-500 mt-1 max-w-md">Receba resumos semanais de performance do MCP e avisos de segurança no email cadastrado.</p>
              </div>
            </div>
            <button 
              onClick={() => togglePref('emailRules')}
              className={cn("w-11 h-6 rounded-full relative transition-colors", prefs.emailRules ? "bg-metallic-blue" : "bg-zinc-700")}
            >
              <div className={cn("absolute top-1 w-4 h-4 rounded-full bg-white transition-all transform", prefs.emailRules ? "left-6" : "left-1")} />
            </button>
          </div>

          <div className="p-6 flex items-center justify-between hover:bg-white/[0.02] transition-colors">
            <div className="flex gap-4 items-start">
              <MessageSquare className="w-5 h-5 text-zinc-500 mt-0.5" />
              <div>
                <h4 className="text-sm font-medium text-zinc-200">Mensagens via WhatsApp/Telegram</h4>
                <p className="text-xs text-zinc-500 mt-1 max-w-md">Seja notificado pelos apps de mensagem instantânea vinculados sobre eventos do sistema.</p>
              </div>
            </div>
            <button 
              onClick={() => togglePref('whatsappAlerts')}
              className={cn("w-11 h-6 rounded-full relative transition-colors", prefs.whatsappAlerts ? "bg-metallic-blue" : "bg-zinc-700")}
            >
              <div className={cn("absolute top-1 w-4 h-4 rounded-full bg-white transition-all transform", prefs.whatsappAlerts ? "left-6" : "left-1")} />
            </button>
          </div>
        </div>
      </div>

      <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl overflow-hidden">
        <div className="p-6 border-b border-white/5 flex items-center gap-3">
          <Settings className="w-5 h-5 text-zinc-400" />
          <h3 className="text-sm font-medium text-zinc-200">Notificações Financeiras</h3>
        </div>
        <div className="divide-y divide-white/5">
          <div className="p-6 flex items-center justify-between hover:bg-white/[0.02] transition-colors">
            <div className="flex gap-4 items-start">
              <Smartphone className="w-5 h-5 text-zinc-500 mt-0.5" />
              <div>
                <h4 className="text-sm font-medium text-zinc-200">SMS de Movimentação Financeira</h4>
                <p className="text-xs text-zinc-500 mt-1 max-w-md">Receba um SMS imediato no seu celular configurado a cada transação ou implantação de contrato confirmada.</p>
              </div>
            </div>
            <button 
              onClick={() => togglePref('smsFinancial')}
              className={cn("w-11 h-6 rounded-full relative transition-colors", prefs.smsFinancial ? "bg-metallic-blue" : "bg-zinc-700")}
            >
              <div className={cn("absolute top-1 w-4 h-4 rounded-full bg-white transition-all transform", prefs.smsFinancial ? "left-6" : "left-1")} />
            </button>
          </div>

          <div className="p-6 flex items-center justify-between hover:bg-white/[0.02] transition-colors">
            <div className="flex gap-4 items-start">
              <TrendingUp className="w-5 h-5 text-zinc-500 mt-0.5" />
              <div>
                <h4 className="text-sm font-medium text-zinc-200">Alertas de Volatilidade do DTC</h4>
                <p className="text-xs text-zinc-500 mt-1 max-w-md">Avisos em tempo real ao identificar alta ou baixa expressiva no mercado de tokens DTC.</p>
              </div>
            </div>
            <button 
              onClick={() => togglePref('marketFluctuation')}
              className={cn("w-11 h-6 rounded-full relative transition-colors", prefs.marketFluctuation ? "bg-metallic-blue" : "bg-zinc-700")}
            >
              <div className={cn("absolute top-1 w-4 h-4 rounded-full bg-white transition-all transform", prefs.marketFluctuation ? "left-6" : "left-1")} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
