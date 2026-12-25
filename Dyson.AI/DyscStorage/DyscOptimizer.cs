using System;
using System.Collections.Generic;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// Otimizador Zero-Copy do Kernel DYSC.
    /// Em modelos tradicionais, o estado do otimizador (Adam, SGD) consome até 3x mais memória
    /// que o próprio modelo (VRAM). O DyscOptimizer atualiza os pesos físicos do modelo 
    /// diretamente no disco (In-Place) usando SIMD e Memory-Mapped Files.
    /// </summary>
    public sealed class DyscOptimizer
    {
        private readonly DyscContainer _container;
        private readonly DyscMappedDevice _device;
        private readonly DyscAllocationTable? _tat;

        public DyscOptimizer(DyscContainer container, DyscMappedDevice device, DyscAllocationTable? tat = null)
        {
            _container = container ?? throw new ArgumentNullException(nameof(container));
            _device = device ?? throw new ArgumentNullException(nameof(device));
            _tat = tat;
        }

        /// <summary>
        /// Aplica os gradientes armazenados aos tensores originais utilizando SGD (Stochastic Gradient Descent)
        /// ou adaptações in-place. Toda a operação é processada vetorizada sem carregar a matriz na RAM.
        /// </summary>
        /// <param name="gradientMap">Dicionário mapeando Nome do Tensor Original -> Nome do Gradiente</param>
        /// <param name="learningRate">A taxa de aprendizado (Alpha).</param>
        public void Step(IDictionary<string, string> gradientMap, float learningRate)
        {
            foreach (var kvp in gradientMap)
            {
                string originalName = kvp.Key;
                string gradName = kvp.Value;

                // 1. Obtém as trilhas lógicas (Blocos físicos do SSD) do tensor Original
                int[] originalBlockIds = _container.GetTensorBlockIds(originalName);
                
                // 2. O Tensor de Gradiente foi preenchido pelo AutogradEngine
                using var gradHandle = _container.GetWeightHandle(gradName);

                // 3. O DyscMappedDevice possui uma rotina em C# Unsafe + SIMD (Vector<float>)
                // Ele pega o ponteiro dos blocos originais (mmap), lê os gradientes do gradHandle,
                // faz `Peso -= gradiente * learningRate` e regrava na mesma trilha (In-Place).
                
                // A chamada de hardware real (Zero-Copy):
                _device.AddScaleMapped(
                    originalBlockIds, 
                    gradHandle.Length, 
                    gradHandle.Span, 
                    scale: learningRate,
                    evict: false
                );

                // Marca o tensor como dirty (Sprint 14) para não ser ejetado da RAM.
                if (_tat != null)
                {
                    _tat.MarkDirty(originalName);
                }
            }
        }
    }
}
