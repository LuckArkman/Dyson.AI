using System;
using System.Collections.Generic;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// Escalonador Principal de Inferência do Kernel DYSC.
    /// Percorre o Grafo Computacional despachando as operações matemáticas e orquestrando
    /// o ciclo de vida da memória diretamente no hardware via DyscMemoryPager.
    /// </summary>
    public sealed class DyscForwardDispatcher
    {
        private readonly DyscComputationalGraph _graph;
        private readonly DyscMemoryPager _pager;
        private readonly DyscAllocationTable _tat;
        private readonly DyscAdaptiveScheduler? _scheduler;
        private readonly DyscConnectionGraph? _connectionGraph;
        private int? _lastActiveExpert;

        public DyscForwardDispatcher(
            DyscComputationalGraph graph,
            DyscMemoryPager pager,
            DyscAllocationTable tat,
            DyscAdaptiveScheduler? scheduler = null,
            DyscConnectionGraph? connectionGraph = null)
        {
            _graph = graph ?? throw new ArgumentNullException(nameof(graph));
            _pager = pager ?? throw new ArgumentNullException(nameof(pager));
            _tat = tat ?? throw new ArgumentNullException(nameof(tat));
            _scheduler = scheduler;
            _connectionGraph = connectionGraph;
        }

        /// <summary>
        /// Executa uma passagem "Forward" (inferência) completa da rede neural para os tokens de entrada,
        /// interpretando o bytecode neural (Grafo Computacional) dinamicamente.
        /// </summary>
        /// <param name="inputTokens">Tokens de entrada a serem processados.</param>
        public void ExecuteForwardPass(int[] inputTokens)
        {
            // Os Buffers temporários simulam registradores lógicos alocados dinamicamente.
            // Para simplificação arquitetural nesta struct, usamos um dict de spans,
            // mas no motor C/C++ SIMD de baixo nível, estes seriam ponteiros para a RAM cache L2.
            var logicalBuffers = new Dictionary<int, Memory<float>>();

            try
            {
                int initialPrefetch = _scheduler?.CurrentPrefetchDepth ?? 2;
                
                // FASE 0: Otimização de I/O em Backend (Prefetch Queue) - Inicialização
                for (int i = 0; i <= initialPrefetch; i++)
                {
                    QueuePrefetchForLayer(i);
                }

                var stopwatch = new System.Diagnostics.Stopwatch();

                // Percorre os nós do grafo em O(1) sequencial (Computação)
                foreach (var node in _graph.ForwardNodes)
                {
                    // Log visual do Kernel efetuando matemática sobre o Grafo (só na primeira camada para não poluir o log inteiro)
                    if (node.OpCode == NeuralOpCode.SelfAttention && node.LayerIndex == 0)
                    {
                        Console.WriteLine($"[DyscDispatcher] 🧮 Executando QKV Attention na Camada {node.LayerIndex}. Lendo blocos via DyscMemoryPager...");
                    }
                    
                    stopwatch.Restart();
                    ExecuteNode(node, logicalBuffers, inputTokens);
                    stopwatch.Stop();
                    
                    // Simula medição de I/O vs Computação para o Scheduler
                    long computeTicks = stopwatch.ElapsedTicks;
                    long ioTicks = computeTicks / 3; // Em produção, viria das métricas do DyscMemoryPager
                    
                    if (_scheduler != null)
                    {
                        _scheduler.OptimizeStep(computeTicks, ioTicks);
                    }
                    
                    int currentRadius = _scheduler?.CurrentWindowRadius ?? 1;
                    int prefetchDepth = _scheduler?.CurrentPrefetchDepth ?? 2;
                    
                    // Desliza a janela de memória agressivamente (Sliding Window): 
                    // Mantem apenas N-1, N, N+1 (variável). Evict de todo o resto na L2 para evitar OOM e page faults aleatórios.
                    if (node.LayerIndex >= 0)
                    {
                        _pager.EvictOutsideWindow(node.LayerIndex, windowRadius: currentRadius);
                        
                        // Prefetch Preditivo Assíncrono (Sprint 7 & 8):
                        for (int p = 1; p <= prefetchDepth; p++)
                        {
                            QueuePrefetchForLayer(node.LayerIndex + p);
                        }
                    }
                }
            }
            finally
            {
                // Libera todos os tensores que saíram do escopo computacional.
                // Isso sinaliza ao OS via MADV_DONTNEED para desalocar as páginas físicas do SSD.
                _pager.FlushEvictions();
            }
        }

        private void QueuePrefetchForLayer(int layerIndex)
        {
            // Padrão Attention
            _ = _pager.QueuePrefetchAsync($"layer_{layerIndex}/q_kernel");
            _ = _pager.QueuePrefetchAsync($"layer_{layerIndex}/k_kernel");
            _ = _pager.QueuePrefetchAsync($"layer_{layerIndex}/v_kernel");
            _ = _pager.QueuePrefetchAsync($"layer_{layerIndex}/out_kernel");

            // Roteamento de MLP vs MoE
            if (_tat.MoERouterWeights != null && _connectionGraph != null)
            {
                // MoE (Sparse)
                _ = _pager.QueuePrefetchAsync($"layer_{layerIndex}/moe_router_kernel");
                
                int totalExperts = _tat.MoEGate?.Length > 0 ? _tat.MoEGate[0].Length : 8; // fallback para 8
                var predictedExperts = _connectionGraph.PredictLikelyExperts(layerIndex, _lastActiveExpert, totalExperts, topKPrefetch: 2);
                
                foreach (var expertId in predictedExperts)
                {
                    _ = _pager.QueuePrefetchAsync($"layer_{layerIndex}/expert_{expertId}/gate_kernel");
                    _ = _pager.QueuePrefetchAsync($"layer_{layerIndex}/expert_{expertId}/up_kernel");
                    _ = _pager.QueuePrefetchAsync($"layer_{layerIndex}/expert_{expertId}/down_kernel");
                }
            }
            else
            {
                // Dense MLP
                _ = _pager.QueuePrefetchAsync($"layer_{layerIndex}/gate_kernel");
                _ = _pager.QueuePrefetchAsync($"layer_{layerIndex}/up_kernel");
                _ = _pager.QueuePrefetchAsync($"layer_{layerIndex}/down_kernel");
            }
        }

        private void ExecuteNode(GraphNode node, Dictionary<int, Memory<float>> buffers, int[] inputTokens)
        {
            switch (node.OpCode)
            {
                case NeuralOpCode.TokenEmbedding:
                    // TODO: Matemátia de TokenEmbedding
                    // Usa _tat.TokenEmbeddings, solicita ao pager:
                    // var embHandle = _pager.AcquireTensor("embeddings"); 
                    // [Realiza a cópia/leitura pro buffer de saída]
                    // _pager.MarkForEviction("embeddings");
                    break;

                case NeuralOpCode.SelfAttention:
                    // Exemplo arquitetural de roteamento O(1) usando TAT e Pager:
                    // string qName = $"layer_{node.LayerIndex}/q_kernel"; // <- Antes era assim
                    
                    // AGORA: O Pager usa diretamente os blocos da TAT se a abstração permitir,
                    // mas conceitualmente:
                    // var qHandle = _pager.AcquireTensor(ObterNomeTensorQ(node.LayerIndex));
                    // var kHandle = _pager.AcquireTensor(ObterNomeTensorK(node.LayerIndex));
                    // var vHandle = _pager.AcquireTensor(ObterNomeTensorV(node.LayerIndex));
                    
                    // [ 1. Matemátia de Q, K, V via SIMD / MatVec ]
                    // [ 2. Matemátia de Softmax ]
                    // [ 3. Projeção Out ]

                    // _pager.MarkForEviction(...) // Libera os ponteiros do Attention para eviction
                    break;

                case NeuralOpCode.MlpSwiGLU:
                    // [ Matemátia do MLP usando buffers de entrada e gerando no de saída ]
                    break;

                case NeuralOpCode.SparseMoERouter:
                    // Exemplo arquitetural:
                    // 1. O Pager adquire o MoERouterWeights da TAT para a camada atual.
                    // 2. Multiplicação do Logit do roteador.
                    // 3. Seleção do(s) Top-K Experts (ex: 2).
                    
                    // Simulação da seleção de um Expert para o grafo:
                    int chosenExpert = 0; // Na prática, viria do ArgMax do logit do router
                    if (_connectionGraph != null)
                    {
                        _connectionGraph.RegisterRouting(node.LayerIndex, chosenExpert, _lastActiveExpert);
                    }
                    _lastActiveExpert = chosenExpert;
                    break;

                case NeuralOpCode.SparseMoEExpert:
                    // Executa apenas o Expert específico:
                    // O Pager NÃO carrega os 8 ou 32 experts da camada. 
                    // Ele lê o AuxiliaryBuffer (que tem o ID do expert escolhido),
                    // e puxa EXATAMENTE o Gate/Up/Down daquele expert da TAT.
                    // Isso gera uma economia brutal de largura de banda do SSD.
                    break;

                case NeuralOpCode.RAGFusion:
                    // Fusão de RAG (Retrieval-Augmented Generation) na Camada 0:
                    // 1. Recebe os vetores contínuos (embeddings do SQLite/externos).
                    // 2. Injete-os diretamente no início do Cache L2 (KV Cache) da sessão atual
                    //    como se fossem tokens de passado longo.
                    // 3. A Atenção calculará o Score sobre esse conhecimento nativamente.
                    break;

                case NeuralOpCode.AdapterAdd:
                    // Plasticidade Neural (LoRA):
                    // Aplica as matrizes A e B do adaptador recém-soldado sobre o fluxo principal.
                    // Isso absorve o novo conhecimento sem destruir os pesos base da camada original.
                    break;

                case NeuralOpCode.ResidualAdd:
                    // [ outputBuffer = inputBuffer + auxiliaryBuffer ]
                    break;

                case NeuralOpCode.FinalNorm:
                case NeuralOpCode.LanguageModelingHead:
                    // Projeção final sobre os logits
                    break;
            }
        }
    }
}
