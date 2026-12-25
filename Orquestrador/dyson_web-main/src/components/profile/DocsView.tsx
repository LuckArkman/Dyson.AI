import React, { useState } from 'react';
import { BookOpen, TerminalSquare, ChevronDown, MessageCircleQuestion } from 'lucide-react';
import { cn } from '../../lib/utils';
import { motion, AnimatePresence } from 'motion/react';

const faqs = [
  {
    question: "O que é o token DTC e como usar minha carteira?",
    answer: "O Token Dyson de Computação (DTC) é a moeda da rede usada para financiar inferência e acessar contratos inteligentes dentro da Malha Peer-to-Peer Dyson. Você pode gerenciar seu saldo na guia 'Minha Carteira', acompanhando seus investimentos de stakings, rendimentos e variações do mercado com flutuação em tempo real."
  },
  {
    question: "Como funciona o rendimento dos DTCs em staking?",
    answer: "Colocar DTCs em staking (travar temporariamente na rede) provê liquidez para os nós operacionais. Em troca, a rede remunera quem está com os saldos travados através do mecanismo APY, cujo rendimento varia conforme as informações demonstradas graficamente e em sua aba Carteira."
  },
  {
    question: "O que significa 'Smart Contracts AI' na aba de contratos?",
    answer: "Contratos Inteligentes representam protocolos vinculados aos DySons. Você pode possuir contratos que negociam serviços específicos como oráculos, inferências e pools de processamento semântico. Todos os logs e histórico financeiro processado por eles ficam na sua aba Contratos."
  },
  {
    question: "A autenticação Dois Fatores (2FA) bloqueou a minha conta, e agora?",
    answer: "Caso perca o acesso ao seu e-mail ou app authenticator associado às chaves 2FA, você deverá entrar em contato com o conselho da rede ou utilizar as chaves mnemônicas providenciadas no seu onboarding da carteira para recuperação."
  },
  {
    question: "Posso configurar quais tipos de notificações chegam no meu celular?",
    answer: "Sim, acesse a aba 'Configurações' do perfil e certifique-se de marcar apenas as categorias desejadas, como 'SMS de movimentação financeira', ou notificações pelo WhatsApp referentes ao mercado de tokens DTC."
  }
];

export function DocsView() {
  const [openIndex, setOpenIndex] = useState<number | null>(0);

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h2 className="text-xl font-medium tracking-tight mb-1">Documentação e FAQ</h2>
        <p className="text-sm text-zinc-500">Manuais, referências da sua conta e dúvidas frequentes respondidas.</p>
      </div>
      
      <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl p-6 mb-8 flex items-start gap-4">
        <div className="p-3 bg-zinc-800/50 rounded-xl border border-white/10 shrink-0">
           <TerminalSquare className="w-6 h-6 text-metallic-blue" />
        </div>
        <div>
          <h3 className="text-sm font-medium text-zinc-200 mb-1">Wiki Oficial da Rede Dyson.AI</h3>
          <p className="text-xs text-zinc-400 leading-relaxed max-w-2xl">
            Este espaço abrange os principais dados que gerenciam todo o funcionamento da rede P2P, desde os painéis de chat da inferência direta, uso do Motor MCP, custódia e delegação local de contratos Web3 até as premissas de segurança sistêmica do dispositivo do usuário.
          </p>
        </div>
      </div>

      <div className="bg-[#0c0c0c] border border-white/5 rounded-2xl overflow-hidden">
         <div className="p-6 border-b border-white/5 flex items-center gap-3">
           <MessageCircleQuestion className="w-5 h-5 text-zinc-400" />
           <h3 className="text-sm font-medium text-zinc-200">Perguntas Frequentes (FAQ)</h3>
         </div>
         <div className="divide-y divide-white/5">
           {faqs.map((faq, idx) => (
             <div key={idx} className="flex flex-col">
               <button 
                 onClick={() => setOpenIndex(openIndex === idx ? null : idx)}
                 className="p-6 flex items-center justify-between text-left hover:bg-white/[0.02] transition-colors"
               >
                 <span className="text-sm font-medium text-zinc-300 pr-8">{faq.question}</span>
                 <ChevronDown className={cn("w-4 h-4 text-zinc-500 shrink-0 transition-transform duration-300", openIndex === idx && "rotate-180")} />
               </button>
               <AnimatePresence>
                 {openIndex === idx && (
                   <motion.div
                     initial={{ height: 0, opacity: 0 }}
                     animate={{ height: 'auto', opacity: 1 }}
                     exit={{ height: 0, opacity: 0 }}
                     className="overflow-hidden"
                   >
                     <div className="p-6 pt-0 text-sm text-zinc-500 leading-relaxed bg-[#0a0a0a]">
                       {faq.answer}
                     </div>
                   </motion.div>
                 )}
               </AnimatePresence>
             </div>
           ))}
         </div>
      </div>
    </div>
  );
}
