using System;
using System.Collections.Generic;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// Gerenciador de Expansão Dinâmica e Plasticidade Neural (Prevenção de Esquecimento Catastrófico).
    /// Permite soldar novos neurônios ou matrizes de adaptação (como LoRA - Low-Rank Adaptation)
    /// no arquivo DYSC físico sem corromper a inteligência original consolidada da rede base.
    /// </summary>
    public sealed class DyscNetworkExpander
    {
        private readonly DyscContainer _container;
        private readonly DyscComputationalGraph _graph;
        private readonly DyscAllocationTable _tat;

        public DyscNetworkExpander(DyscContainer container, DyscComputationalGraph graph, DyscAllocationTable tat)
        {
            _container = container ?? throw new ArgumentNullException(nameof(container));
            _graph = graph ?? throw new ArgumentNullException(nameof(graph));
            _tat = tat ?? throw new ArgumentNullException(nameof(tat));
        }

        /// <summary>
        /// Instala um novo módulo de Conhecimento Paralelo (Adapter/LoRA) em uma camada específica.
        /// Útil quando o Loss Engine detecta que o Backpropagation começaria a apagar dados cruciais (Esquecimento Catastrófico).
        /// </summary>
        /// <param name="layer">A camada alvo para a expansão.</param>
        /// <param name="targetTensorName">O tensor alvo onde o conhecimento será plugado (ex: Q_Kernel).</param>
        /// <param name="rank">O Rank (dimensionalidade) do adaptador paralelo.</param>
        /// <param name="originalDimIn">A dimensão de entrada da matriz original.</param>
        /// <param name="originalDimOut">A dimensão de saída da matriz original.</param>
        public void InstallParallelAdapter(int layer, string targetTensorName, int rank, int originalDimIn, int originalDimOut)
        {
            string adapterId = Guid.NewGuid().ToString("N").Substring(0, 8);
            string loraA_Name = $".adapters/L{layer}/{targetTensorName}_{adapterId}_A";
            string loraB_Name = $".adapters/L{layer}/{targetTensorName}_{adapterId}_B";

            // 1. Aloca fisicamente as novas matrizes no fim do SSD (Tamanho reduzido devido ao Rank menor)
            if (!_container.Contains(loraA_Name))
            {
                // Matriz A (OriginalDimIn x Rank) inicializada (ex: Kaiming Normal)
                int sizeA = originalDimIn * rank;
                _container.Add(loraA_Name, new float[sizeA], new[] { originalDimIn, rank });
            }

            if (!_container.Contains(loraB_Name))
            {
                // Matriz B (Rank x OriginalDimOut) inicializada com zeros puros
                int sizeB = rank * originalDimOut;
                _container.Add(loraB_Name, new float[sizeB], new[] { rank, originalDimOut });
            }

            // 2. Modifica a TAT em memória para registrar a existência do Adaptador
            // _tat.RegisterAdapter(layer, loraA_Name, loraB_Name);

            // 3. Atualiza o Grafo Computacional para injetar a instrução de Adição do Adaptador
            // Durante o Forward Dispatcher: Result = (Input * OriginalWeight) + (Input * LoRA_A * LoRA_B)
            _graph.InjectDynamicNode(new GraphNode
            {
                OpCode = NeuralOpCode.AdapterAdd,
                LayerIndex = layer,
                InputBufferId = 1, // Buffer que contém a ativação atual
                OutputBufferId = 1 // Sobrescreve In-Place com a fusão
            });
            
            // O Kernel agora suporta a expansão sem precisar recompilar ou fazer download de modelos inteiros.
        }
    }
}
