import React, { useState, useRef, useEffect } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { Send, Cpu, Activity, AlertTriangle, Fingerprint, MessageSquare, Plus } from 'lucide-react';
import { ChatMessage, NodeMetrics } from '../types';
import { cn } from '../lib/utils';
import { api } from '../lib/api';

export function ChatView({ metrics, sessionId, isAuthenticated, onLoginClick }: { metrics: NodeMetrics; sessionId?: string; isAuthenticated?: boolean; onLoginClick?: () => void }) {
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 'system-1',
      role: 'system',
      content: 'Bem-vindo a Dyson, o primeiro modelo de IA descentralizado e distribuído, onde a sua privacidade é o foco central.',
      timestamp: new Date(),
    }
  ]);
  const [inputValue, setInputValue] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setMessages([
      {
        id: `system-${sessionId || Date.now()}`,
        role: 'system',
        content: 'Bem-vindo a Dyson, o primeiro modelo de IA descentralizado e distribuído, onde a sua privacidade é o foco central.',
        timestamp: new Date(),
      }
    ]);
  }, [sessionId]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSend = async () => {
    if (!inputValue.trim()) return;

    const userMsg: ChatMessage = {
      id: Date.now().toString(),
      role: 'user',
      content: inputValue,
      timestamp: new Date(),
      tokensConsumed: Math.ceil(inputValue.length / 4)
    };

    setMessages(prev => [...prev, userMsg]);
    setInputValue('');
    setIsGenerating(true);

    try {
      // Chamada real para a API do Orquestrador
      const response = await api.sendPrompt(inputValue, sessionId || 'default');
      const responseText = response?.text || response?.message || response?.content || "Resposta processada pelo nó (formato desconhecido).";
      
      let currentLength = 0;
      const aiMsgId = (Date.now() + 1).toString();
      
      setMessages(prev => [...prev, {
        id: aiMsgId,
        role: 'assistant',
        content: '',
        timestamp: new Date(),
      }]);

      const interval = setInterval(() => {
        currentLength += 3;
        if (currentLength >= responseText.length) {
          clearInterval(interval);
          setIsGenerating(false);
          setMessages(prev => prev.map(m => m.id === aiMsgId ? {
            ...m, 
            content: responseText,
            tokensConsumed: response?.tokensConsumed || Math.floor(responseText.length / 3) 
          } : m));
        } else {
          setMessages(prev => prev.map(m => m.id === aiMsgId ? { ...m, content: responseText.slice(0, currentLength) } : m));
        }
      }, 20);
    } catch (err) {
      console.error('Falha na inferência:', err);
      setIsGenerating(false);
      setMessages(prev => [...prev, {
        id: Date.now().toString(),
        role: 'system',
        content: 'Erro de comunicação com o Orquestrador. Falha ao despachar pacote neural para a malha.',
        timestamp: new Date()
      }]);
    }
  };

  const mcpPercent = (metrics.mcpContextUsed / metrics.mcpContextTotal) * 100;

  return (
    <div className="flex h-full w-full bg-[#050505] relative overflow-hidden bg-grid-metallic">
      {/* Main Chat Area */}
      <div className="flex-1 flex flex-col h-full relative overflow-hidden">
        {/* Background glow effects */}
        <div className="absolute top-[-20%] right-[-10%] w-[500px] h-[500px] bg-metallic-blue/5 rounded-full blur-[120px] pointer-events-none" />
        <div className="absolute bottom-[-10%] left-[-10%] w-[300px] h-[300px] bg-violet-500/5 rounded-full blur-[100px] pointer-events-none" />

        {/* Top Context Indicators */}
        <div className="flex-none p-4 md:p-6 pb-2 border-b border-white/5 bg-black/40 backdrop-blur-md z-10 flex flex-col md:flex-row gap-4 items-start md:items-center justify-between">
          <div>
            <h2 className="text-xl md:text-2xl font-display text-white flex items-center gap-2">
              <Cpu className="text-metallic-blue w-5 h-5 md:w-6 md:h-6" />
              Motor Causal
            </h2>
            <p className="text-xs md:text-sm text-zinc-400 mt-1 flex items-center gap-1">
              <Fingerprint className="w-3 h-3" /> Inferência Local Segura (ONNX Edge)
            </p>
          </div>
          
          {/* MCP Status */}
          <div className="bg-white/[0.03] border border-white/10 rounded-lg p-3 min-w-[200px] md:min-w-[260px]">
            <div className="flex justify-between items-end mb-2">
              <span className="text-xs text-zinc-400 font-mono tracking-wider">MCP CONTEXT WINDOW</span>
              <span className="text-xs text-metallic-blue font-mono">{metrics.mcpContextUsed} / {metrics.mcpContextTotal} TKN</span>
            </div>
            <div className="h-1.5 w-full bg-zinc-800 rounded-full overflow-hidden">
              <motion.div 
                className={cn("h-full rounded-full", mcpPercent > 80 ? "bg-amber-400" : "bg-metallic-blue")}
                initial={{ width: 0 }}
                animate={{ width: `${mcpPercent}%` }}
                transition={{ duration: 1 }}
              />
            </div>
            <p className="text-[10px] text-zinc-500 mt-1.5 text-right font-mono">
              {mcpPercent > 80 ? 'Sliding Window ativada > poda iminente.' : 'Janela estabilizada.'}
            </p>
          </div>
        </div>

        {/* Chat History */}
        <div className="flex-1 overflow-y-auto p-4 md:p-6 space-y-6 z-10">
          <AnimatePresence initial={false}>
            {messages.map((msg) => (
              <motion.div
                key={msg.id}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                className={cn(
                  "flex flex-col max-w-[90%] md:max-w-[80%]",
                  msg.role === 'user' ? "ml-auto items-end" : "mr-auto items-start"
                )}
              >
                <div 
                  className={cn(
                    "p-4 rounded-2xl relative group",
                    msg.role === 'user' 
                      ? "bg-zinc-800/80 border border-white/5 text-white" 
                      : msg.role === 'system'
                        ? "bg-metallic-blue/10 border border-metallic-blue/20 text-metallic-white"
                        : "bg-white/[0.02] border border-white/10 text-zinc-200 backdrop-blur-md"
                  )}
                >
                  {msg.role === 'assistant' && (
                    <div className="absolute -left-3 -top-3 bg-black border border-white/10 p-1.5 rounded-md">
                      <Activity className="w-3 h-3 text-metallic-blue animate-pulse" />
                    </div>
                  )}
                  {/* Simulated rendering block style for assistant */}
                  <div className={cn(
                    "leading-relaxed whitespace-pre-wrap",
                    msg.role === 'system' ? "font-mono text-xs" : "text-sm md:text-base font-sans"
                  )}>
                    {msg.content}
                    {isGenerating && msg.role === 'assistant' && msg.content.length > 0 && (
                      <motion.span 
                        animate={{ opacity: [0, 1, 0] }} 
                        transition={{ repeat: Infinity, duration: 0.8 }}
                        className="inline-block w-2.5 h-4 ml-1 align-middle bg-metallic-blue"
                      />
                    )}
                  </div>
                </div>
                {msg.tokensConsumed && (
                  <span className="text-[10px] text-zinc-500 font-mono mt-1 opacity-0 group-hover:opacity-100 transition-opacity">
                    {msg.tokensConsumed} TKNS | -{(0.001 * msg.tokensConsumed).toFixed(3)} DTC
                  </span>
                )}
              </motion.div>
            ))}
          </AnimatePresence>
          <div ref={bottomRef} className="h-4" />
        </div>

        {/* Input Context */}
        <div className="px-4 pb-0 pt-10 md:px-6 md:pb-4 md:pt-12 z-10 relative">
          <div className="max-w-4xl mx-auto relative group">
            <div className="absolute -inset-0.5 bg-gradient-to-r from-metallic-blue/20 to-metallic-blue/0 rounded-xl blur opacity-30 group-hover:opacity-60 transition duration-500" />
            <div className="relative bg-black/40 backdrop-blur-md border border-white/10 rounded-xl p-2 flex flex-col sm:flex-row sm:items-end shadow-2xl">
              <textarea
                className="w-full bg-transparent text-white px-4 py-3 outline-none resize-none min-h-[56px] max-h-[200px] font-sans placeholder:text-zinc-600 disabled:opacity-50"
                placeholder={isAuthenticated ? "Inicie a sintese semântica..." : "Você precisa se conectar para enviar mensagens..."}
                value={inputValue}
                disabled={!isAuthenticated}
                onChange={(e) => setInputValue(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    if (isAuthenticated) handleSend();
                  }
                }}
              />
              {isAuthenticated ? (
                <button
                  disabled={!inputValue.trim() || isGenerating}
                  onClick={handleSend}
                  className="p-3 m-1 mt-2 sm:mt-1 rounded-lg bg-metallic-blue/10 text-metallic-blue hover:bg-metallic-blue/80/20 disabled:opacity-50 disabled:cursor-not-allowed transition-colors self-end"
                >
                  <Send className="w-5 h-5" />
                </button>
              ) : (
                <button
                  onClick={onLoginClick}
                  className="px-4 py-3 m-1 mt-2 sm:mt-1 rounded-lg bg-metallic-blue text-black font-medium hover:bg-metallic-blue/80 transition-colors self-end whitespace-nowrap text-sm"
                >
                  Conectar
                </button>
              )}
            </div>
            <div className="flex justify-center items-center px-2 py-3 text-center">
              <span className="text-[10px] text-zinc-500 font-sans max-w-3xl leading-relaxed">
                Apesar da Dyson AI ser um modelo distribuído que consulta múltiplos nós em rede a fim de produzir a resposta mais precisa possível, a resposta produzida pela rede ainda deve ser checada. Não deve ser tomada como uma verdade absoluta e a veracidade dos dados ainda devem ser checados.
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

