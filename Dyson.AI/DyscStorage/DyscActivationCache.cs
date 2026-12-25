using System;
using System.Collections.Concurrent;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// Gerencia o Cache de Ativação (KV Cache) nativamente em disco dentro da unidade DYSC.
    /// Em vez de alocar dezenas de Gigabytes na RAM (o que quebra limites de contexto), 
    /// o Kernel roteia o KV Cache temporário diretamente para blocos SSD.
    /// Suporta "Context Switching" ultrarrápido entre diferentes interações/sessões.
    /// </summary>
    public sealed class DyscActivationCache
    {
        private readonly DyscContainer _container;
        private readonly ConcurrentDictionary<string, string[]> _sessionKeys;

        public DyscActivationCache(DyscContainer container, int layers = 0, int hiddenDim = 0)
        {
            _container = container ?? throw new ArgumentNullException(nameof(container));
            _sessionKeys = new ConcurrentDictionary<string, string[]>();
        }

        /// <summary>
        /// Inicializa ou recupera o estado de um Cache KV para uma Sessão específica.
        /// O Dispatcher passará os tensores temporários do KV Cache aqui durante o Forward Pass.
        /// </summary>
        /// <param name="sessionId">Identificador único da conversa/sessão.</param>
        public void AllocateSessionCache(string sessionId, int layers, int maxContextLength, int hiddenDim)
        {
            // Na arquitetura Kernel, alocamos os tensores lógicos com um prefixo temporário
            // Ex: ".cache/sessãoXYZ/L0_K"
            var keys = new string[layers * 2]; // K e V por camada

            for (int layer = 0; layer < layers; layer++)
            {
                string kName = $".cache/{sessionId}/L{layer}_K";
                string vName = $".cache/{sessionId}/L{layer}_V";

                // Aloca os blocos fisicamente no arquivo Dysc, se ainda não existirem
                if (!_container.Contains(kName))
                {
                    // Aloca matriz de zero inicial
                    _container.Add(kName, new float[maxContextLength * hiddenDim], new[] { maxContextLength, hiddenDim });
                }
                
                if (!_container.Contains(vName))
                {
                    _container.Add(vName, new float[maxContextLength * hiddenDim], new[] { maxContextLength, hiddenDim });
                }

                keys[layer * 2] = kName;
                keys[layer * 2 + 1] = vName;
            }

            _sessionKeys[sessionId] = keys;
        }

        /// <summary>
        /// Destrói os tensores temporários de uma sessão que foi encerrada.
        /// Os blocos do disco são marcados como livres no Pool do DyscContainer.
        /// </summary>
        public void DestroySession(string sessionId)
        {
            if (_sessionKeys.TryRemove(sessionId, out var keys))
            {
                foreach (var key in keys)
                {
                    _container.DeleteTensor(key); // Remove do índice
                }
            }
        }

        /// <summary>
        /// Obtém o Handle Mapped (Zero-RAM) de um tensor de cache K ou V de uma camada específica
        /// para ser injetado no Forward Dispatcher sem tocar na RAM hospedeira.
        /// </summary>
        public DyscWeightHandle GetLayerCacheHandle(string sessionId, int layer, bool isKey)
        {
            if (!_sessionKeys.TryGetValue(sessionId, out _))
                throw new InvalidOperationException($"Sessão {sessionId} não alocada no Cache L2.");

            string tensorName = $".cache/{sessionId}/L{layer}_{(isKey ? "K" : "V")}";
            
            // O Forward Dispatcher recebe este handle que aponta DIRETAMENTE pro SSD.
            // Conforme novos tokens são gerados, os slices desse handle são sobrescritos in-place!
            return _container.GetWeightHandle(tensorName);
        }

        public static ulong ComputeContextHash(int[] context) => (ulong)context.GetHashCode();
        public bool HasFullForward(ulong contextHash) => false;
        public DyscSecureBuffer<float> GetActivation(ulong contextHash, int layer, string isKey) => throw new NotImplementedException();
        public void SaveActivation(ulong contextHash, int layer, string name, ReadOnlySpan<float> act, int[] shape) {}
        public void FreeStep(ulong sessionId) {}
        public void Dispose() {}
    }
}
