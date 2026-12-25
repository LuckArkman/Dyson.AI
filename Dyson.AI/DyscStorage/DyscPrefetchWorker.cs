using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Threading;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// FASE 4: Async Branch Prefetching.
    /// Worker em background que prevê qual será o Expert usado na PRÓXIMA camada
    /// usando a Cadeia de Markov (DyscConnectionGraph) e envia comandos 
    /// madvise(MADV_WILLNEED) para o SO, engatilhando o I/O do HD antes mesmo da 
    /// CPU precisar dos dados.
    /// </summary>
    public class DyscPrefetchWorker : IDisposable
    {
        private readonly DyscContainer _container;
        private readonly DyscConnectionGraph _graph;
        private readonly DyscTensorManifest? _manifest;
        private readonly BlockingCollection<PrefetchRequest> _queue;
        private readonly CancellationTokenSource _cts;
        private readonly Thread _workerThread;
        private readonly int _numExperts;
        private readonly int _hiddenSize;
        private readonly int _expertDi;

        private record PrefetchRequest(int CurrentLayer, int CurrentExpertId);

        public DyscPrefetchWorker(DyscContainer container, DyscConnectionGraph graph, int numExperts, int hiddenSize, int expertDi = 1)
            : this(container, graph, null, numExperts, hiddenSize, expertDi) { }

        public DyscPrefetchWorker(DyscContainer container, DyscConnectionGraph graph, DyscTensorManifest? manifest, int numExperts, int hiddenSize, int expertDi = 1)
        {
            _container = container;
            _graph = graph;
            _manifest = manifest;
            _numExperts = numExperts;
            _hiddenSize = hiddenSize;
            _expertDi = expertDi;
            _queue = new BlockingCollection<PrefetchRequest>(new ConcurrentQueue<PrefetchRequest>());
            _cts = new CancellationTokenSource();
            
            _workerThread = new Thread(ProcessQueue)
            {
                IsBackground = true,
                Name = "DyscPrefetchWorker",
                Priority = ThreadPriority.AboveNormal
            };
            _workerThread.Start();
        }

        /// <summary>
        /// Informa ao worker que a camada atual usou um determinado expert.
        /// O worker usará isso para prever o da próxima camada e disparar o madvise.
        /// </summary>
        public void NotifyLayerActivated(int layer, int expertId)
        {
            if (!_queue.IsAddingCompleted)
                _queue.Add(new PrefetchRequest(layer, expertId));
        }

        private void ProcessQueue()
        {
            try
            {
                foreach (var request in _queue.GetConsumingEnumerable(_cts.Token))
                {
                    int nextLayer = request.CurrentLayer + 1;
                    var likelyExperts = _graph.PredictLikelyExperts(nextLayer, request.CurrentExpertId, _numExperts, topKPrefetch: 4);
                    PrefetchLayerSlices(nextLayer, likelyExperts);
                }
            }
            catch (OperationCanceledException)
            {
            }
        }

        private void PrefetchLayerSlices(int nextLayer, List<int> expertIds)
        {
            try
            {
                if (_manifest != null)
                {
                    TryPrefetch(_manifest.QKernel(nextLayer));
                    TryPrefetch(_manifest.KKernel(nextLayer));
                    TryPrefetch(_manifest.VKernel(nextLayer));
                    TryPrefetch(_manifest.O_ProjKernel(nextLayer) ?? _manifest.OutKernel(nextLayer));
                    TryPrefetch(_manifest.MoERouterKernel(nextLayer));
                    foreach (int expertId in expertIds)
                    {
                        TryPrefetch(_manifest.ExpertGateKernel(nextLayer, expertId));
                        TryPrefetch(_manifest.ExpertUpKernel(nextLayer, expertId));
                        TryPrefetch(_manifest.ExpertDownKernel(nextLayer, expertId));
                    }
                    return;
                }

                // Legacy nomes canônicos
                int d = _hiddenSize;
                foreach (int nextExpertId in expertIds)
                {
                    int inOffset = nextExpertId * _expertDi * d;
                    int floatCount = _expertDi * d;
                    _container.PrefetchTensorSlice($"layer_{nextLayer}/in_proj_kernel", nextExpertId * (_expertDi * 2) * d, (_expertDi * 2) * d);
                    _container.PrefetchTensorSlice($"layer_{nextLayer}/out_proj_kernel", inOffset, floatCount);
                    _container.PrefetchTensorSlice($"layer_{nextLayer}/gate_kernel", inOffset, floatCount);
                    _container.PrefetchTensorSlice($"layer_{nextLayer}/up_kernel", inOffset, floatCount);
                    _container.PrefetchTensorSlice($"layer_{nextLayer}/down_kernel", inOffset, floatCount);
                }
            }
            catch (KeyNotFoundException) { }
        }

        private void TryPrefetch(string? name)
        {
            if (string.IsNullOrEmpty(name)) return;
            try { _container.PrefetchTensor(name); }
            catch { /* tensor ausente — ignora */ }
        }

        public void Dispose()
        {
            _queue.CompleteAdding();
            _cts.Cancel();
            _workerThread.Join(1000);
            _queue.Dispose();
            _cts.Dispose();
        }
    }
}
