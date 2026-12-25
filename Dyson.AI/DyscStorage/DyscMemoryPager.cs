using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Threading;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// Gerenciador de Memória Zero-RAM (Memory Pager) do Kernel DYSC.
    ///
    /// Hierarquia de Cache (Arquitetura Multinível):
    ///   L1: Kernel Structs e Registradores (Contexto de Thread na CPU, alocação imediata)
    ///   L2: RAM Física restrita (Gerenciada por este Pager sob um limite Strict Pool)
    ///   L3: VRAM / Cache transparente via Memory-Mapped (Kernel OS Page Cache)
    ///   L4: Armazenamento NVD local (SSDs NVMe, SATA, HDD)
    ///
    /// Controla o ciclo de vida dos tensores mapeados, acionando o MADV_DONTNEED
    /// sob demanda ou quando os tensores saem do escopo e o limite da L2 é atingido.
    /// </summary>
    public sealed class DyscMemoryPager : IDisposable
    {
        private readonly DyscContainer _container;
        private readonly DyscAllocationTable? _tat; // Sistema de Dirty Pages
        
        // Mantém referências fortes aos handles ativos e Tasks de prefetch
        private readonly ConcurrentDictionary<string, Task<DyscWeightHandle>> _activeTasks;
        
        // Fila de tensores pendentes de despejo (Eviction Queue)
        private readonly ConcurrentQueue<string> _evictionQueue;
        private int _evictionLock;
        
        // Controle do Pool Estrito da L2
        private long _currentL2Bytes;
        private readonly long _l2CapacityBytes;
        
        private bool _disposed;

        public DyscMemoryPager(DyscContainer container, DyscAllocationTable? tat = null, long l2CapacityBytes = 2L * 1024 * 1024 * 1024)
        {
            _container = container ?? throw new ArgumentNullException(nameof(container));
            _tat = tat;
            _l2CapacityBytes = l2CapacityBytes;
            _currentL2Bytes = 0;
            
            _activeTasks = new ConcurrentDictionary<string, Task<DyscWeightHandle>>();
            _evictionQueue = new ConcurrentQueue<string>();
        }

        /// <summary>
        /// Inicia o aquecimento de um tensor em background retornando uma Task (Promise).
        /// Força os Page Faults na thread de background para que a thread de CPU principal
        /// encontre a RAM já quente, eliminando gargalos de I/O.
        /// </summary>
        public Task<DyscWeightHandle> QueuePrefetchAsync(string tensorName)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(DyscMemoryPager));

            return _activeTasks.GetOrAdd(tensorName, name => 
                Task.Run(() => 
                {
                    var handle = _container.GetWeightHandle(name);
                    long bytes = handle.Length * sizeof(float);
                    
                    // Antes de efetivar, verifica se estourou a L2
                    EnforceL2StrictPool(bytes);
                    Interlocked.Add(ref _currentL2Bytes, bytes);
                    
                    // Dispara o MADV_WILLNEED no kernel
                    _container.PrefetchTensor(name);

                    // Força os Page Faults no background (materialização)
                    // Acessa uma página a cada 4KB para garantir que o kernel mapeie as PTEs
                    var span = handle.Span;
                    for (int i = 0; i < span.Length; i += 1024) 
                    {
                        _ = span[i];
                    }

                    return handle;
                })
            );
        }

        /// <summary>
        /// Solicita o mapeamento de um tensor ao Pager aguardando sua promessa.
        /// </summary>
        public DyscWeightHandle AcquireTensor(string tensorName)
        {
            // Puxa a task (que pode já estar rodando ou concluída) e bloqueia apenas se necessário
            return QueuePrefetchAsync(tensorName).GetAwaiter().GetResult();
        }
        
        /// <summary>
        /// Retorna a pressão de memória atual da L2 (de 0.0 a 1.0).
        /// Usado pelo AdaptiveScheduler para redimensionar a Sliding Window.
        /// </summary>
        public double GetMemoryPressure()
        {
            return (double)Interlocked.Read(ref _currentL2Bytes) / _l2CapacityBytes;
        }
        
        /// <summary>
        /// Aplica despejo forçado na L2 quando o limite estrito (Strict Pool) é excedido,
        /// garantindo que a aplicação não cause swapping (OOM) no SO.
        /// </summary>
        private void EnforceL2StrictPool(long neededBytes = 0)
        {
            // Tenta liberar espaço enquanto estiver acima do limite (com margem de 10%)
            long targetLimit = (long)(_l2CapacityBytes * 0.90);
            while ((Interlocked.Read(ref _currentL2Bytes) + neededBytes) > targetLimit && _evictionQueue.TryDequeue(out var evictName))
            {
                // Verifica se é uma Dirty Page (Sprint 14)
                if (_tat != null && _tat.IsDirty(evictName))
                {
                    continue; // Não podemos dar DONTNEED pois perderíamos as alterações
                }

                if (_activeTasks.TryRemove(evictName, out var task))
                {
                    var handle = task.GetAwaiter().GetResult();
                    long freedBytes = handle.Length * sizeof(float);
                    handle.Dispose(); // Libera páginas físicas do kernel OS (L3 -> L4)
                    Interlocked.Add(ref _currentL2Bytes, -freedBytes);
                }
            }
        }

        /// <summary>
        /// Marca um tensor para descarte futuro (Eviction). O tensor não é imediatamente 
        /// descartado para caso a próxima camada ou micro-batch exija reuso imediato.
        /// </summary>
        public void MarkForEviction(string tensorName)
        {
            if (_activeTasks.ContainsKey(tensorName))
            {
                _evictionQueue.Enqueue(tensorName);
            }
        }

        /// <summary>
        /// Varre a fila de descarte e aplica efetivamente o MADV_DONTNEED nos tensores,
        /// liberando as páginas físicas de volta ao Kernel do Sistema Operacional hospedeiro.
        /// Deve ser chamado no final de um ciclo de computação pesada (ex: fim do Forward Pass).
        /// </summary>
        public void FlushEvictions()
        {
            // Garante exclusão mútua na rotina de despejo
            if (Interlocked.CompareExchange(ref _evictionLock, 1, 0) == 0)
            {
                try
                {
                    while (_evictionQueue.TryDequeue(out var tensorName))
                    {
                        // Verifica se é uma Dirty Page (Sprint 14)
                        if (_tat != null && _tat.IsDirty(tensorName))
                        {
                            continue;
                        }

                        if (_activeTasks.TryRemove(tensorName, out var task))
                        {
                            var handle = task.GetAwaiter().GetResult();
                            long freedBytes = handle.Length * sizeof(float);
                            // O Dispose do Handle dispara internamente o MADV_DONTNEED (device.ReleasePages)
                            handle.Dispose();
                            Interlocked.Add(ref _currentL2Bytes, -freedBytes);
                        }
                    }
                }
                finally
                {
                    Interlocked.Exchange(ref _evictionLock, 0);
                }
            }
        }
        
        /// <summary>
        /// Política de Eviction Agressiva (Sliding Window): 
        /// Despeja imediatamente da RAM (L2) todos os tensores de camadas que estão fora da janela atual.
        /// Exemplo: currentLayer=5, windowRadius=1 -> Mantém apenas camadas 4, 5 e 6. As demais são ejetadas.
        /// </summary>
        public void EvictOutsideWindow(int currentLayerIndex, int windowRadius = 1)
        {
            var keysToRemove = new List<string>();

            foreach (var kvp in _activeTasks)
            {
                if (TryParseLayerIndex(kvp.Key, out int tLayer))
                {
                    if (tLayer < currentLayerIndex - windowRadius || tLayer > currentLayerIndex + windowRadius + 5) // +5 pra não evictar o prefetch em andamento
                    {
                        keysToRemove.Add(kvp.Key);
                    }
                }
            }

            foreach (var key in keysToRemove)
            {
                // Verifica se é uma Dirty Page (Sprint 14)
                if (_tat != null && _tat.IsDirty(key))
                {
                    continue; // Pula este tensor
                }

                if (_activeTasks.TryRemove(key, out var task))
                {
                    _evictionQueue.Enqueue(key);
                    
                    // Aguarda a task terminar caso ainda esteja lendo (prevenção de conflitos)
                    var handle = task.GetAwaiter().GetResult();
                    
                    long bytes = handle.Length * sizeof(float);
                    handle.Dispose(); // MADV_DONTNEED 
                    Interlocked.Add(ref _currentL2Bytes, -bytes);
                }
            }
        }

        private static bool TryParseLayerIndex(string tensorName, out int layerIndex)
        {
            layerIndex = -1;
            int offset = 0;
            if (tensorName.StartsWith("adam_m1_")) offset = 8;
            else if (tensorName.StartsWith("adam_m2_")) offset = 8;
            else if (tensorName.StartsWith("grad_")) offset = 5;

            var span = tensorName.AsSpan(offset);
            if (span.StartsWith("layer_"))
            {
                int slashIdx = span.IndexOf('/');
                if (slashIdx > 6)
                {
                    var numSpan = span.Slice(6, slashIdx - 6);
                    return int.TryParse(numSpan, out layerIndex);
                }
            }
            return false;
        }

        /// <summary>
        /// Evicta e destrói imediatamente todos os tensores na memória.
        /// </summary>
        public void EvictAll()
        {
            FlushEvictions();
            foreach (var task in _activeTasks.Values)
            {
                try { task.GetAwaiter().GetResult().Dispose(); } catch { }
            }
            _activeTasks.Clear();
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            
            EvictAll();
        }
    }
}
