using System;
using System.Diagnostics;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// Escalonador Adaptativo de Recursos para o Kernel Neural (Sprint 8).
    /// Monitora o tempo de I/O e computação para autoajustar dinamicamente 
    /// a profundidade do prefetch e o raio da Sliding Window, otimizando o 
    /// uso da L2 (RAM) e ocultando latências de acordo com a mídia física.
    /// </summary>
    public sealed class DyscAdaptiveScheduler
    {
        private readonly DyscConfig _config;
        private readonly DyscMemoryPager _pager;
        
        // Estado atual
        private int _currentWindowRadius;
        private int _currentPrefetchDepth;
        
        public DyscAdaptiveScheduler(DyscConfig config, DyscMemoryPager pager)
        {
            _config = config ?? throw new ArgumentNullException(nameof(config));
            _pager = pager ?? throw new ArgumentNullException(nameof(pager));
            
            // Valores iniciais baseados no perfil de mídia detectado
            _currentWindowRadius = 1; 
            _currentPrefetchDepth = _config.PrefetchDepth; // Ex: 4 para SATA, 8 para NVMe
        }

        public int CurrentWindowRadius => _currentWindowRadius;
        public int CurrentPrefetchDepth => _currentPrefetchDepth;

        /// <summary>
        /// Chamado a cada passo do Forward Pass para ajustar os parâmetros
        /// dinamicamente com base na pressão de memória e tempos de resposta.
        /// </summary>
        public void OptimizeStep(long computeLatencyTicks, long ioLatencyTicks)
        {
            // Fator de pressão da L2 (OOM Prevention)
            double memoryPressure = _pager.GetMemoryPressure();
            
            // Se a memória está apertada (> 80%), reduzimos a janela de retenção imediatamente
            if (memoryPressure > 0.8)
            {
                _currentWindowRadius = Math.Max(0, _currentWindowRadius - 1);
            }
            // Se a memória tem folga (< 50%) e a latência de I/O for alta (HDD), aumentamos a janela
            // para fazer cache de mais camadas ao redor, se houver espaço seguro.
            else if (memoryPressure < 0.5 && ioLatencyTicks > computeLatencyTicks)
            {
                // Limite artificial para não deixar a janela crescer infinitamente
                _currentWindowRadius = Math.Min(3, _currentWindowRadius + 1); 
            }

            // O mesmo para Prefetch: Se I/O tá muito lento e a memória permite, puxa mais fundo.
            // Se o NVMe tá rápido demais, não precisa sobrecarregar a fila de I/O em background.
        }
    }
}
