import React, { useEffect, useRef, useState, useMemo } from 'react';
import { ArrowLeft, Network, ChevronRight, ChevronDown, Brain, Layers } from 'lucide-react';
import * as d3 from 'd3';

interface GraphNode extends d3.SimulationNodeDatum {
  id: string;
  type: string;
  label: string;
  radius: number;
  color: string;
  targetX?: number;
  targetY?: number;
  parentPath: string[];
}

interface GraphLink extends d3.SimulationLinkDatum<GraphNode> {
  source: string | GraphNode;
  target: string | GraphNode;
  type: string;
}

interface WorkerNode {
  id: string;
  targetNodeId?: string;
  orbitTargetId?: string;
  structuralParentId: string;
  isSpecialized: boolean;
  angle: number;
  distance: number;
  speed: number;
  color: string;
  radius: number;
  x?: number;
  y?: number;
}

interface TreeItem {
  id: string;
  label: string;
  type: string;
  specializedCount: number;
  totalCount: number;
  children: TreeItem[];
}

export function NetworkGraphView({ onBack }: { onBack: () => void }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [expandedItems, setExpandedItems] = useState<Set<string>>(new Set());
  const [renderDensity, setRenderDensity] = useState(30);
  const densityRef = useRef(30);

  const handleDensityChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = parseInt(e.target.value, 10);
    setRenderDensity(val);
    densityRef.current = val;
  };

  // Generate data once
  const [graphData, setGraphData] = useState<{ nodes: GraphNode[], links: GraphLink[], tree: TreeItem[], workers: WorkerNode[], totalWorkers: number, totalSpecializedWorkers: number }>({
    nodes: [], links: [], tree: [], workers: [], totalWorkers: 0, totalSpecializedWorkers: 0
  });

  useEffect(() => {
    const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:5001/api';
    const token = localStorage.getItem('dyson_auth_token');
    fetch(`${apiBase}/node/graph-data`, {
      headers: token ? { Authorization: `Bearer ${token}` } : undefined
    })
      .then(res => res.json())
      .then((data: any) => {
        if (!data || !data.nodes) return;
        
        let width = 1000;
        let height = 1000;

        const nodes: GraphNode[] = [];
        const links: GraphLink[] = [];
        const tree: TreeItem[] = [];
        const workers: WorkerNode[] = [];
        let totalWorkers = 0;
        let totalSpecializedWorkers = 0;

        const orchestratorId = 'orchestrator';
        nodes.push({
          id: orchestratorId,
          type: 'orchestrator',
          label: 'Orquestrador Dyson',
          radius: 12,
          color: '#10b981',
          targetX: 0,
          targetY: 0,
          parentPath: [orchestratorId]
        });

        const orchestratorItem: TreeItem = {
          id: orchestratorId, label: 'Orquestrador Dyson', type: 'orchestrator', specializedCount: 0, totalCount: 0, children: []
        };
        tree.push(orchestratorItem);

        const aiNodes = data.nodes.filter((n: any) => n.type === 'AiNode');
        const skills = data.nodes.filter((n: any) => n.type === 'Skill');
        
        totalWorkers = aiNodes.length;
        totalSpecializedWorkers = data.links.length;

        // Create skill nodes
        skills.forEach((skill: any, i: number) => {
          const angle = (i / skills.length) * Math.PI * 2;
          const distance = 300;
          const lobeId = skill.id;
          
          nodes.push({
            id: lobeId, type: 'lobe', label: skill.id.toUpperCase(), radius: 8, color: '#34d399',
            targetX: Math.cos(angle) * distance, targetY: Math.sin(angle) * distance, parentPath: [orchestratorId, lobeId]
          });
          links.push({ source: orchestratorId, target: lobeId, type: 'core' });
          
          orchestratorItem.children.push({
            id: lobeId, label: skill.id.toUpperCase(), type: 'lobe', specializedCount: data.links.filter((l: any) => l.target === skill.id).length, totalCount: 0, children: []
          });
        });

        // Create workers (AiNodes)
        aiNodes.forEach((ai: any) => {
          const spec = data.links.find((l: any) => l.source === ai.id);
          const targetNodeId = spec ? spec.target : orchestratorId;
          const structuralParentId = targetNodeId;
          
          workers.push({
            id: ai.id,
            targetNodeId,
            orbitTargetId: undefined,
            structuralParentId,
            isSpecialized: !!spec,
            angle: Math.random() * Math.PI * 2,
            distance: 40 + Math.random() * 80,
            speed: (Math.random() - 0.5) * 0.02,
            color: spec ? '#1bdf96' : '#ffffff',
            radius: spec ? 2.5 : 1.5
          });
        });

        setGraphData({ nodes, links, tree, workers, totalWorkers, totalSpecializedWorkers });
      })
      .catch(console.error);
  }, []);

  const selectedNodePath = useMemo(() => {
    if (!selectedNodeId) return new Set<string>();
    const node = graphData.nodes.find(n => n.id === selectedNodeId);
    return new Set(node?.parentPath || []);
  }, [selectedNodeId, graphData]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;
    
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let width = container.clientWidth;
    let height = container.clientHeight;
    
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = width + 'px';
    canvas.style.height = height + 'px';
    ctx.scale(dpr, dpr);

    const transform = d3.zoomIdentity.translate(width / 2, height / 2).scale(1);
    let currentTransform = transform;

    const simulation = d3.forceSimulation<GraphNode>(graphData.nodes)
      .force('link', d3.forceLink<GraphNode, GraphLink>(graphData.links).id(d => d.id).distance(d => {
        if (d.type === 'core') return 120;
        if (d.type === 'category') return 70;
        if (d.type === 'subcategory') return 50;
        if (d.type === 'branch') return 30;
        if (d.type === 'subbranch') return 20;
        return 10;
      }).strength(d => d.type === 'cross' ? 0.05 : 0.5))
      .force('charge', d3.forceManyBody().strength(d => {
        const node = d as GraphNode;
        if (node.type === 'orchestrator') return -1200;
        if (node.type === 'lobe') return -500;
        if (node.type === 'category') return -200;
        if (node.type === 'subcategory') return -100;
        if (node.type === 'branch') return -50;
        return -20;
      }))
      .force('x', d3.forceX<GraphNode>().x(d => d.targetX ?? 0).strength(d => d.targetX !== undefined ? 0.2 : 0.01))
      .force('y', d3.forceY<GraphNode>().y(d => d.targetY ?? 0).strength(d => d.targetY !== undefined ? 0.2 : 0.01))
      .alphaDecay(0.01);

    const nodeMap = new Map<string, GraphNode>();
    graphData.nodes.forEach(n => nodeMap.set(n.id, n));

    let animationFrameId: number;

    const draw = () => {
      ctx.save();
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = '#050505';
      ctx.fillRect(0, 0, width, height);

      ctx.translate(currentTransform.x, currentTransform.y);
      ctx.scale(currentTransform.k, currentTransform.k);

      const hasSelection = selectedNodeId !== null;

      // Draw active/inactive core links
      ctx.lineWidth = 0.5;
      graphData.links.forEach(link => {
        const sourceData = typeof link.source === 'string' ? nodeMap.get(link.source) : (link.source as GraphNode);
        const targetData = typeof link.target === 'string' ? nodeMap.get(link.target) : (link.target as GraphNode);
        
        let inPath = false;
        if (hasSelection && sourceData && targetData && selectedNodeId) {
           const sourceActive = selectedNodePath.has(sourceData.id) || sourceData.parentPath.includes(selectedNodeId);
           const targetActive = selectedNodePath.has(targetData.id) || targetData.parentPath.includes(selectedNodeId);
           inPath = sourceActive && targetActive;
        }

        if (!sourceData || !targetData) return;

        ctx.beginPath();
        ctx.moveTo(sourceData.x ?? 0, sourceData.y ?? 0);
        ctx.lineTo(targetData.x ?? 0, targetData.y ?? 0);
        
        const opacityMultiplier = hasSelection ? (inPath ? 1 : 0.05) : 1;

        if (link.type === 'core') {
          ctx.strokeStyle = `rgba(16, 185, 129, ${0.4 * opacityMultiplier})`;
          ctx.lineWidth = 1.5;
        } else if (link.type === 'category' || link.type === 'subcategory') {
          ctx.strokeStyle = `rgba(52, 211, 153, ${0.3 * opacityMultiplier})`;
          ctx.lineWidth = 1;
        } else {
          ctx.strokeStyle = `rgba(167, 243, 208, ${0.2 * opacityMultiplier})`;
          ctx.lineWidth = 0.8;
        }
        ctx.stroke();
      });

      const workerMap = new Map<string, WorkerNode>();
      graphData.workers.forEach(w => workerMap.set(w.id, w));

      // Calculate active positions for ALL workers
      graphData.workers.forEach(w => {
         let parentX = 0;
         let parentY = 0;

         if (w.targetNodeId) {
             const parent = nodeMap.get(w.targetNodeId);
             if (parent) {
                 parentX = parent.x ?? 0;
                 parentY = parent.y ?? 0;
             }
         } else if (w.orbitTargetId) {
             const parentWorker = workerMap.get(w.orbitTargetId);
             if (parentWorker) {
                 parentX = parentWorker.x ?? 0;
                 parentY = parentWorker.y ?? 0;
             }
         }

         w.angle += w.speed;
         w.x = parentX + Math.cos(w.angle) * w.distance;
         w.y = parentY + Math.sin(w.angle) * w.distance;
      });

      const maxWorkersToDraw = Math.floor(graphData.workers.length * (densityRef.current / 100));
      
      for (let i = 0; i < maxWorkersToDraw; i++) {
         const w = graphData.workers[i];
         let structuralNode = nodeMap.get(w.structuralParentId);

         let inPath = false;
         if (hasSelection && selectedNodeId && structuralNode) {
            inPath = selectedNodePath.has(structuralNode.id) || structuralNode.parentPath.includes(selectedNodeId);
         }
         const isMuted = hasSelection && !inPath;
         const opacityMultiplier = hasSelection ? (inPath ? 1 : 0.05) : 1;

         // Node Line
         if (inPath || !hasSelection) {
           ctx.beginPath();
           let px = 0;
           let py = 0;
           if (w.targetNodeId) {
               const p = nodeMap.get(w.targetNodeId);
               if (p) { px = p.x ?? 0; py = p.y ?? 0; }
           } else if (w.orbitTargetId) {
               const p = workerMap.get(w.orbitTargetId);
               if (p) { px = p.x ?? 0; py = p.y ?? 0; }
           }
           
           ctx.moveTo(px, py);
           ctx.lineTo(w.x ?? 0, w.y ?? 0);
           if (w.orbitTargetId) {
              // Highlight ecosystems
              ctx.strokeStyle = `rgba(16, 185, 129, ${0.3 * opacityMultiplier})`;
           } else if (w.isSpecialized) {
              ctx.strokeStyle = `rgba(16, 185, 129, ${0.15 * opacityMultiplier})`;
           } else {
              ctx.strokeStyle = `rgba(255, 255, 255, ${0.02 * opacityMultiplier})`;
           }
           ctx.stroke();
         }

         // Node point
         ctx.beginPath();
         ctx.arc(w.x ?? 0, w.y ?? 0, w.radius, 0, Math.PI * 2);
         if (w.isSpecialized && !isMuted) {
            ctx.fillStyle = `rgba(16, 185, 129, 0.9)`;
         } else {
            ctx.fillStyle = isMuted ? 'rgba(255,255,255,0.05)' : `rgba(255, 255, 255, 0.4)`;
         }
         ctx.fill();
      }

      // Draw core nodes
      graphData.nodes.forEach(node => {
        let inPath = false;
        if (hasSelection && selectedNodeId) {
           inPath = selectedNodePath.has(node.id) || node.parentPath.includes(selectedNodeId);
        }
        
        const isMuted = hasSelection && !inPath;
        let nodeColor = node.color;
        if (isMuted) {
           nodeColor = 'rgba(16, 185, 129, 0.1)';
        }

        ctx.beginPath();
        ctx.arc(node.x ?? 0, node.y ?? 0, node.radius, 0, Math.PI * 2);
        
        if (node.type === 'orchestrator') {
          ctx.fillStyle = nodeColor;
          ctx.shadowColor = node.color;
          ctx.shadowBlur = isMuted ? 0 : 25;
          ctx.fill();
          ctx.shadowBlur = 0;
          ctx.lineWidth = 2;
          ctx.strokeStyle = `rgba(255,255,255,${isMuted ? 0.1 : 1})`;
          ctx.stroke();
        } else {
          ctx.fillStyle = nodeColor;
          if (!isMuted) {
             ctx.shadowColor = node.color;
             ctx.shadowBlur = 10;
          }
          ctx.fill();
          ctx.shadowBlur = 0;
        }
      });
      ctx.restore();

      animationFrameId = requestAnimationFrame(draw);
    };

    // Replace the old tick-based draw with our requestAnimationFrame loop
    draw();

    const zoom = d3.zoom<HTMLCanvasElement, unknown>()
      .scaleExtent([0.1, 5])
      .on('zoom', (event) => {
        currentTransform = event.transform;
      });

    d3.select(canvas).call(zoom).call(zoom.transform, transform);

    const resize = () => {
      width = container.clientWidth;
      height = container.clientHeight;
      canvas.width = width * dpr;
      canvas.height = height * dpr;
      canvas.style.width = width + 'px';
      canvas.style.height = height + 'px';
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.scale(dpr, dpr);
    };

    window.addEventListener('resize', resize);
    
    return () => {
      simulation.stop();
      cancelAnimationFrame(animationFrameId);
      window.removeEventListener('resize', resize);
    };
  }, [graphData, selectedNodeId, selectedNodePath]);

  const toggleExpand = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setExpandedItems(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleSelect = (item: TreeItem) => {
    if (selectedNodeId === item.id) {
       setSelectedNodeId(null);
    } else {
       setSelectedNodeId(item.id);
    }
  };

  const renderTreeItem = (item: TreeItem, level: number = 0) => {
    const isExpanded = expandedItems.has(item.id);
    const isSelected = selectedNodeId === item.id;
    const hasChildren = item.children && item.children.length > 0;
    
    const pct = graphData.totalWorkers > 0
      ? ((item.specializedCount / graphData.totalWorkers) * 100).toFixed(1)
      : '0.0';

    return (
      <div key={item.id} className="flex flex-col">
        <div 
          onClick={() => handleSelect(item)}
          className={`flex items-center gap-2 py-2 px-3 text-sm cursor-pointer rounded-md transition-colors ${
            isSelected ? 'bg-metallic-blue/20 text-metallic-blue' : 'hover:bg-white/5 text-zinc-300'
          }`}
          style={{ paddingLeft: `${level * 12 + 12}px` }}
        >
          {hasChildren ? (
            <button 
              onClick={(e) => toggleExpand(item.id, e)} 
              className="p-1 hover:bg-white/10 rounded-sm text-zinc-500 hover:text-zinc-300 focus:outline-none"
            >
              {isExpanded ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
            </button>
          ) : (
            <div className="w-5" />
          )}
          
          <div className="flex-1 flex flex-col items-start min-w-0">
             <span className="truncate w-full font-medium">{item.label}</span>
             <span className="text-[10px] text-zinc-500 font-mono">
                {item.specializedCount} mestres ({pct}%)
             </span>
          </div>
        </div>
        
        {isExpanded && hasChildren && (
          <div className="flex flex-col">
             {item.children.map(child => renderTreeItem(child, level + 1))}
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="flex flex-col md:flex-row w-full h-full bg-[#050505] overflow-hidden relative">
      <div className="w-full md:w-80 border-b md:border-b-0 md:border-r border-white/5 bg-[#0a0a0a] flex flex-col h-1/2 md:h-full overflow-hidden order-2 md:order-1">
        <div className="p-4 border-b border-white/5 flex flex-col gap-2">
           <div className="flex items-center gap-3">
             <Brain className="w-5 h-5 text-metallic-blue" />
             <h3 className="text-sm font-medium text-zinc-200">Matriz de Conhecimento</h3>
           </div>
           <p className="text-xs text-zinc-500">Selecione uma área para visualizar a malha ativa do núcleo orquestrador até os DySons especialistas.</p>
        </div>
        <div className="flex-1 overflow-y-auto p-2 scrollbar-thin scrollbar-thumb-white/10 scrollbar-track-transparent">
           {selectedNodeId && (
              <div className="px-3 py-2 mb-2">
                 <button 
                   onClick={() => setSelectedNodeId(null)}
                   className="text-xs text-zinc-400 hover:text-white transition flex items-center gap-1 bg-white/5 px-3 py-1.5 rounded-full hover:bg-white/10"
                 >
                    <ArrowLeft className="w-3 h-3" /> Limpar destaque
                 </button>
              </div>
           )}
           {graphData.tree.map(lobe => renderTreeItem(lobe))}
        </div>
      </div>

      <div className="flex-1 flex flex-col h-1/2 md:h-full overflow-hidden relative order-1 md:order-2">
        <header className="absolute top-0 left-0 right-0 p-4 md:p-6 z-10 flex items-center justify-between pointer-events-none">
          <button 
            onClick={onBack}
            className="pointer-events-auto flex items-center gap-2 text-zinc-400 hover:text-white transition group bg-black/40 px-3 py-2 rounded-lg border border-white/10 hover:bg-white/5"
          >
            <ArrowLeft className="w-4 h-4 group-hover:-translate-x-1 transition-transform" />
            <span>Voltar ao Painel</span>
          </button>
          <div className="flex items-center gap-2 px-3 py-1 bg-metallic-blue/10 border border-metallic-blue/20 rounded-full text-metallic-blue text-xs font-mono pointer-events-auto shadow-[0_0_15px_var(--color-metallic-blue)]">
            <Network className="w-3 h-3" />
            Topologia Neural Dyson
          </div>
        </header>

        <div ref={containerRef} className="flex-1 w-full h-full relative" style={{ minHeight: 0 }}>
          <canvas ref={canvasRef} className="absolute inset-0 w-full h-full cursor-grab active:cursor-grabbing" />
          
          <div 
             className="absolute bottom-6 right-6 z-10 hidden md:block"
             onPointerDown={(e) => e.stopPropagation()}
             onMouseDown={(e) => e.stopPropagation()}
             onWheel={(e) => e.stopPropagation()}
          >
             <div className="bg-black/60 border border-white/10 rounded-xl p-4 backdrop-blur-md max-w-xs space-y-3 shadow-2xl">
                <h4 className="text-white font-medium text-sm flex items-center gap-2">
                   <div className="w-2 h-2 rounded-full bg-metallic-blue animate-pulse shadow-[0_0_8px_#10b981]"></div>
                   Dyson Edge Network
                </h4>
                <p className="text-xs text-zinc-400 leading-relaxed">
                  {graphData.totalWorkers.toLocaleString('pt-BR')} DySons conectados às áreas de conhecimento em órbita ativa.
                </p>
                <div className="grid grid-cols-2 gap-2 mt-2">
                   <div className="bg-white/5 p-2 rounded-md border border-white/5">
                      <span className="block text-[10px] text-zinc-500 font-mono mb-1">Total (Nós)</span>
                      <span className="block text-white font-medium text-sm">{graphData.totalWorkers.toLocaleString('pt-BR')}</span>
                   </div>
                   <div className="bg-white/5 p-2 rounded-md border border-white/5">
                      <span className="block text-[10px] text-zinc-500 font-mono mb-1">Mestres</span>
                      <span className="block text-metallic-blue font-medium text-sm">{graphData.totalSpecializedWorkers.toLocaleString('pt-BR')}</span>
                   </div>
                </div>

                <div className="pt-2 border-t border-white/5 mt-3">
                   <div className="flex items-center justify-between mb-2">
                       <span className="text-[10px] text-zinc-400 flex items-center gap-1"><Layers className="w-3 h-3" /> Densidade Visual</span>
                       <span className="text-[10px] text-metallic-blue font-mono">{renderDensity}%</span>
                   </div>
                   <input 
                       type="range" 
                       min="0" 
                       max="100" 
                       value={renderDensity} 
                       onChange={handleDensityChange} 
                       className="w-full h-1 bg-white/10 rounded-lg appearance-none cursor-pointer accent-metallic-blue"
                   />
                   <p className="text-[9px] text-zinc-500 mt-2 text-center">Ajuste conforme a capacidade do seu dispositivo.</p>
                </div>
             </div>
          </div>
        </div>
      </div>
    </div>
  );
}
