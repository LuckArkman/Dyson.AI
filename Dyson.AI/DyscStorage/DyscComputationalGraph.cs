using System;
using System.Collections.Generic;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// Opcodes das operações neurais suportadas nativamente pelo Kernel DYSC.
    /// </summary>
    public enum NeuralOpCode : byte
    {
        TokenEmbedding = 1,
        AddPositionalEncoding = 2,
        LayerNorm = 3,
        SelfAttention = 4,
        MlpSwiGLU = 5,
        SparseMoERouter = 6,
        SparseMoEExpert = 7,
        RAGFusion = 8,
        AdapterAdd = 9,
        ResidualAdd = 10,
        FinalNorm = 11,
        LanguageModelingHead = 12
    }

    /// <summary>
    /// Um nó do Grafo Computacional. Representa uma operação matemática a ser
    /// despachada pelo Kernel (Forward Dispatcher) na passagem forward ou backward.
    /// </summary>
    public struct GraphNode
    {
        public NeuralOpCode OpCode;
        public int LayerIndex;          // Caso a operação seja específica de uma camada (-1 se global)
        public int InputBufferId;       // ID do buffer temporário de entrada (RAM cache)
        public int OutputBufferId;      // ID do buffer de destino
        public int AuxiliaryBufferId;   // Usado para Conexões Residuais ou KV Cache
        
        // Em um cenário final, esta struct seria gravada no cabeçalho (SuperBlock estendido).
    }

    /// <summary>
    /// Grafo Computacional de Leitura Rápida.
    /// Gravado no arquivo DYSC para que o Kernel saiba a topologia exata 
    /// (a ordem das multiplicações) sem precisar de if-elses hardcoded.
    /// </summary>
    public sealed class DyscComputationalGraph
    {
        // Matriz de ponteiros lógicos executada em O(1) sequencialmente
        public GraphNode[] ForwardNodes { get; private set; }

        public DyscComputationalGraph(GraphNode[] nodes)
        {
            ForwardNodes = nodes;
        }

        /// <summary>
        /// Injeta um nó dinamicamente no grafo. Usado por Network Expander (LoRA).
        /// </summary>
        public void InjectDynamicNode(GraphNode node)
        {
            var newList = new List<GraphNode>(ForwardNodes);
            newList.Add(node); // Na prática, deve ser injetado na posição correta da Layer.
            ForwardNodes = newList.ToArray();
        }

        /// <summary>
        /// Constrói um grafo computacional padrão (Transformer Decoder-Only clássico).
        /// Na versão final AOT (Compilador), este grafo será extraído do ONNX.
        /// </summary>
        public static DyscComputationalGraph BuildDefaultTransformer(int numLayers)
        {
            var nodes = new List<GraphNode>();

            // 1. Embeddings Iniciais (x = TokenEmbeddings[tokens])
            nodes.Add(new GraphNode { OpCode = NeuralOpCode.TokenEmbedding, LayerIndex = -1, InputBufferId = 0, OutputBufferId = 1 });

            // 2. Loop de Camadas
            for (int layer = 0; layer < numLayers; layer++)
            {
                // Atenção (Usa Buffer 1, guarda residual no 1, saída no 2)
                nodes.Add(new GraphNode { OpCode = NeuralOpCode.SelfAttention, LayerIndex = layer, InputBufferId = 1, OutputBufferId = 2 });
                nodes.Add(new GraphNode { OpCode = NeuralOpCode.ResidualAdd, LayerIndex = layer, InputBufferId = 2, AuxiliaryBufferId = 1, OutputBufferId = 1 });

                // MLP (Usa Buffer 1, saída no 2)
                nodes.Add(new GraphNode { OpCode = NeuralOpCode.MlpSwiGLU, LayerIndex = layer, InputBufferId = 1, OutputBufferId = 2 });
                nodes.Add(new GraphNode { OpCode = NeuralOpCode.ResidualAdd, LayerIndex = layer, InputBufferId = 2, AuxiliaryBufferId = 1, OutputBufferId = 1 });
            }

            // 3. Finalização
            nodes.Add(new GraphNode { OpCode = NeuralOpCode.FinalNorm, LayerIndex = -1, InputBufferId = 1, OutputBufferId = 1 });
            nodes.Add(new GraphNode { OpCode = NeuralOpCode.LanguageModelingHead, LayerIndex = -1, InputBufferId = 1, OutputBufferId = 2 });

            return new DyscComputationalGraph(nodes.ToArray());
        }
    }
}
