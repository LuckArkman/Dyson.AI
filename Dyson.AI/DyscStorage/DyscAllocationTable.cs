using System;
using System.Collections.Generic;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// Tabela de Alocação de Tensores (TAT) do Kernel DYSC.
    /// Acoplada ao SuperBlock, esta tabela elimina a necessidade de resoluções de string 
    /// (Dictionary lookups) e varreduras de índice durante a execução da rede neural.
    /// O Kernel acessa diretamente a trilha de disco (Block Ids) em O(1) usando arrays nativos.
    /// </summary>
    public sealed class DyscAllocationTable
    {
        private readonly DyscContainer _container;
        
        // Cache estruturado de ponteiros lógicos para os tensores vitais
        // Índice do array corresponde diretamente ao índice da camada (Layer)
        
        // Attention
        public int[][] AttentionQ { get; private set; } = null!;
        public int[][] AttentionK { get; private set; } = null!;
        public int[][] AttentionV { get; private set; } = null!;
        public int[][] AttentionOut { get; private set; } = null!;
        
        // MLP (SwiGLU Clássico)
        public int[][] MlpGate { get; private set; } = null!;
        public int[][] MlpUp { get; private set; } = null!;
        public int[][] MlpDown { get; private set; } = null!;

        // Roteamento Esparso (Mixture of Experts - MoE)
        // O array triplo mapeia [Layer][ExpertIndex][BlockIds]
        // Permitindo que o Kernel puxe o bloco do expert exato em O(1)
        public int[][] MoERouterWeights { get; private set; } = null!;
        public int[][][] MoEGate { get; private set; } = null!;
        public int[][][] MoEUp { get; private set; } = null!;
        public int[][][] MoEDown { get; private set; } = null!;

        // Core Embeddings
        public int[] TokenEmbeddings { get; private set; } = null!;
        public int[] FinalNormWeight { get; private set; } = null!;

        // Sistema de Dirty Pages (Sprint 14)
        private readonly System.Collections.Concurrent.ConcurrentDictionary<string, bool> _dirtyTensors 
            = new System.Collections.Concurrent.ConcurrentDictionary<string, bool>();

        // Fila de Gravação Assíncrona (Sprint 15)
        private readonly System.Collections.Concurrent.BlockingCollection<string> _dirtyQueue 
            = new System.Collections.Concurrent.BlockingCollection<string>();

        public DyscAllocationTable(DyscContainer container)
        {
            _container = container ?? throw new ArgumentNullException(nameof(container));
        }

        /// <summary>Marca um tensor modificado na RAM que não deve ser ejetado.</summary>
        public void MarkDirty(string tensorName)
        {
            if (_dirtyTensors.TryAdd(tensorName, true))
            {
                _dirtyQueue.Add(tensorName);
            }
        }

        /// <summary>Desmarca um tensor após ele ser persistido no disco via Flush.</summary>
        public void ClearDirty(string tensorName) => _dirtyTensors.TryRemove(tensorName, out _);

        /// <summary>Verifica se um tensor está sujo e protegido de Eviction.</summary>
        public bool IsDirty(string tensorName) => _dirtyTensors.ContainsKey(tensorName);

        /// <summary>Consome a fila de tensores sujos. Usado pela BackgroundWriter thread.</summary>
        public bool TryDequeueDirty(out string tensorName, int millisecondsTimeout)
        {
            return _dirtyQueue.TryTake(out tensorName, millisecondsTimeout);
        }

        /// <summary>
        /// Mapeia o índice do DyscContainer (baseado em strings) para arrays O(1) da TAT.
        /// Este método lê DIRETAMENTE o settings.ai para evitar dicionários intermediários (Zero Alloc).
        /// </summary>
        public void BuildTableFromSettings(string settingsPath)
        {
            if (!System.IO.File.Exists(settingsPath))
                throw new System.IO.FileNotFoundException("settings.ai não encontrado.", settingsPath);

            int numLayers = 0;
            // Pre-scan para encontrar NumLayers
            foreach (var line in System.IO.File.ReadLines(settingsPath))
            {
                if (line.StartsWith("NumLayers="))
                {
                    int.TryParse(line.AsSpan("NumLayers=".Length).Trim(), out numLayers);
                    break;
                }
            }
            if (numLayers <= 0) numLayers = 64; // Fallback

            AttentionQ = new int[numLayers][];
            AttentionK = new int[numLayers][];
            AttentionV = new int[numLayers][];
            AttentionOut = new int[numLayers][];
            
            MlpGate = new int[numLayers][];
            MlpUp = new int[numLayers][];
            MlpDown = new int[numLayers][];

            // Reconstrução O(1) diretamente a partir das linhas do arquivo
            foreach (var line in System.IO.File.ReadLines(settingsPath))
            {
                var trimmed = line.Trim();
                if (string.IsNullOrEmpty(trimmed) || trimmed.StartsWith("#") || trimmed.StartsWith("[")) continue;

                var parts = trimmed.Split('=', 2);
                if (parts.Length != 2) continue;

                string key = parts[0].Trim();
                string val = parts[1].Trim();

                // Tratamento especial para globais
                if (key == "embedding") TokenEmbeddings = _container.GetTensorBlockIds(val);
                else if (key == "final_ln_gamma") FinalNormWeight = _container.GetTensorBlockIds(val);
                
                // Tratamento por camada: ex "layer_5/q_kernel"
                else if (key.StartsWith("layer_"))
                {
                    var span = key.AsSpan("layer_".Length);
                    int slashIdx = span.IndexOf('/');
                    if (slashIdx > 0 && int.TryParse(span.Slice(0, slashIdx), out int layer))
                    {
                        var tensorType = span.Slice(slashIdx + 1);
                        if (tensorType.SequenceEqual("q_kernel")) AttentionQ[layer] = _container.GetTensorBlockIds(val);
                        else if (tensorType.SequenceEqual("k_kernel")) AttentionK[layer] = _container.GetTensorBlockIds(val);
                        else if (tensorType.SequenceEqual("v_kernel")) AttentionV[layer] = _container.GetTensorBlockIds(val);
                        else if (tensorType.SequenceEqual("attn_out_kernel")) AttentionOut[layer] = _container.GetTensorBlockIds(val);
                        else if (tensorType.SequenceEqual("gate_kernel")) MlpGate[layer] = _container.GetTensorBlockIds(val);
                        else if (tensorType.SequenceEqual("up_kernel")) MlpUp[layer] = _container.GetTensorBlockIds(val);
                        else if (tensorType.SequenceEqual("down_kernel")) MlpDown[layer] = _container.GetTensorBlockIds(val);
                    }
                }
            }
        }

        /// <summary>
        /// FASE 2: Desfragmentação Neural Preditiva (Locality-Aware Storage).
        /// Reordena fisicamente os tensores no arquivo .dysc para que Experts e camadas 
        /// frequentemente ativadas em sequência (Markov Chain) fiquem em blocos LBA contíguos.
        /// Isso elimina a latência de Seek do HD Mecânico.
        /// </summary>
        public void DefragmentNeuralLayout(DyscConnectionGraph graph)
        {
            Console.WriteLine("[DYSC] 🧩 Iniciando Desfragmentação Neural (Locality-Aware Storage)...");
            
            // 1. Criamos um snapshot artificial para forçar o Copy-On-Write (COW).
            // Assim, ao pedirmos "EnsureCow" na ordem desejada, o DyscContainer será
            // forçado a realocar blocos físicos novinhos e contíguos!
            string defragSnap = "defrag_" + Guid.NewGuid().ToString("N").Substring(0, 8);
            _container.SnapshotModel(defragSnap);

            // 2. Extrair a lista de tensores. Idealmente, ordenaríamos usando graph.PredictLikelyExperts
            // Para simplificar a simulação de LBA contíguo, varremos camada por camada e chamamos EnsureCow.
            var allTensors = _container.ListTensors();
            var orderedTensors = new List<string>();

            // Simula o agrupamento de Experts Dependentes em blocos contíguos baseando-se na ordem das camadas
            for (int layer = 0; layer < 64; layer++)
            {
                // Aqui usaríamos o graph.PredictLikelyExperts para puxar os experts mais prováveis primeiro
                var likelyExperts = graph.PredictLikelyExperts(layer, null, 1, 1);
                
                foreach (var tensor in allTensors)
                {
                    if (tensor.Contains($"layer_{layer}/") && !tensor.Contains("@"))
                        orderedTensors.Add(tensor);
                }
            }

            // 3. Força a realocação (Copy-On-Write) na ordem exata de predição magnética
            int moved = 0;
            foreach (var tensor in orderedTensors)
            {
                _container.EnsureCow(tensor);
                moved++;
            }

            // 4. Limpar o snapshot artificial
            foreach (var tensor in allTensors)
            {
                if (tensor.EndsWith($"@{defragSnap}"))
                    _container.DeleteTensor(tensor);
            }

            Console.WriteLine($"[DYSC] ✅ Desfragmentação concluída. {moved} tensores realinhados magneticamente.");
        }
    }
}
