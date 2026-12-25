using System;
using System.Collections.Concurrent;
using System.Threading;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Janela deslizante de decode — espelho do princípio de janelas do fine-tuning,
/// mas cada janela produz exatamente 1 token da resposta e então cede o serviço
/// à próxima janela.
///
/// Dentro da janela:
///   • Fila assíncrona (Double Buffering) em background pré-carrega caminhos N+1 e N+2
///   • Páginas do modelo residem só durante a camada (epoch); EndLayerWindow → DONTNEED
///   • RAM permitida: ativações/KV do kernel — nunca cópia heap dos pesos
/// </summary>
public sealed class DyscSlidingDecodeWindow : IDisposable
{
    private readonly DyscContainer _nsf;
    private readonly DyscTensorManifest _manifest;
    private readonly int _numLayers;
    private readonly BlockingCollection<string> _prefetchQueue;
    private readonly Thread _prefetchThread;
    private readonly CancellationTokenSource _cts;
    private int _windowIndex;

    public int WindowIndex => _windowIndex;
    public bool IsOpen { get; private set; }

    public DyscSlidingDecodeWindow(DyscContainer nsf, DyscTensorManifest manifest, int numLayers)
    {
        _nsf = nsf;
        _manifest = manifest;
        _numLayers = numLayers;
        
        _cts = new CancellationTokenSource();
        _prefetchQueue = new BlockingCollection<string>(new ConcurrentQueue<string>());
        
        _prefetchThread = new Thread(ProcessQueue)
        {
            IsBackground = true,
            Name = "DyscPrefetchWindowWorker",
            Priority = ThreadPriority.AboveNormal
        };
        _prefetchThread.Start();
    }
    
    private void ProcessQueue()
    {
        try
        {
            foreach (var tensorName in _prefetchQueue.GetConsumingEnumerable(_cts.Token))
            {
                TryPrefetch(tensorName);
            }
        }
        catch (OperationCanceledException) { }
    }

    /// <summary>Abre a janela do próximo token (handoff da janela anterior).</summary>
    public void BeginTokenWindow()
    {
        _windowIndex++;
        IsOpen = true;
        
        if (!_nsf.MappedDevice.GenerationPinned)
        {
            // Enfileira camada atual e as duas seguintes para manter um pipeline contínuo (Look-ahead: 2)
            EnqueueLayer(0);
            if (_numLayers > 1) EnqueueLayer(1);
            if (_numLayers > 2) EnqueueLayer(2);
        }
    }

    /// <summary>Fecha a janela do token — DONTNEED residual + cancela prefetch pendente.</summary>
    public void EndTokenWindow()
    {
        if (!_nsf.MappedDevice.GenerationPinned)
            _nsf.MappedDevice.EndLayerWindow();
        IsOpen = false;
    }

    /// <summary>
    /// Inicia computação da camada: abre epoch de residência,
    /// e enfileira prefetch das próximas camadas na fila.
    /// </summary>
    public void EnterLayer(int layer)
    {
        // Geração pinada: a faixa linear já está no page cache. Abrir epoch
        // por camada só aloca listas e, se o pin falhar, dispara DONTNEED.
        if (!_nsf.MappedDevice.GenerationPinned)
            _nsf.MappedDevice.BeginLayerWindow();
        
        if (!_nsf.MappedDevice.GenerationPinned)
        {
            // Sempre mantém o look-ahead de 2 camadas futuras (layer + 2)
            if (layer + 2 < _numLayers)
            {
                EnqueueLayer(layer + 2);
            }
            else if (layer + 2 == _numLayers) 
            {
                EnqueueLmHead();
            }
        }
    }

    /// <summary>Fim da camada: devolve páginas do modelo ao kernel (Zero-RAM).</summary>
    public void ExitLayer(int layer)
    {
        if (!_nsf.MappedDevice.GenerationPinned)
            _nsf.MappedDevice.EndLayerWindow();
    }

    /// <summary>Após o router Top-K: WILLNEED só dos experts ativos (não o modelo inteiro).</summary>
    public void PrefetchExperts(int layer, ReadOnlySpan<int> expertIds)
    {
        if (_nsf.MappedDevice.GenerationPinned)
            return;
            
        foreach (int expertId in expertIds)
        {
            if (expertId < 0) continue;
            EnqueueName(_manifest.ExpertGateKernel(layer, expertId));
            EnqueueName(_manifest.ExpertUpKernel(layer, expertId));
            EnqueueName(_manifest.ExpertDownKernel(layer, expertId));
        }
    }

    private void EnqueueLayer(int layer)
    {
        EnqueueName(_manifest.Ln1Gamma(layer));
        EnqueueName(_manifest.Ln2Gamma(layer));
        EnqueueName(_manifest.QKernel(layer));
        EnqueueName(_manifest.KKernel(layer));
        EnqueueName(_manifest.VKernel(layer));
        EnqueueName(_manifest.O_ProjKernel(layer) ?? _manifest.OutKernel(layer));
        EnqueueName(_manifest.QNorm(layer));
        EnqueueName(_manifest.KNorm(layer));
        EnqueueName(_manifest.MoERouterKernel(layer));
        EnqueueName(_manifest.GateKernel(layer));
        EnqueueName(_manifest.UpKernel(layer));
        EnqueueName(_manifest.DownKernel(layer));
    }

    private void EnqueueLmHead()
    {
        EnqueueName(_manifest.FinalLnGamma());
        EnqueueName(_manifest.FinalLnBeta());
        if (_nsf.MappedDevice.GenerationPinned)
            EnqueueName(_manifest.LmHead());
    }

    private void EnqueueName(string? name)
    {
        if (!string.IsNullOrEmpty(name) && !_prefetchQueue.IsAddingCompleted)
        {
            _prefetchQueue.Add(name);
        }
    }

    private void TryPrefetch(string name)
    {
        try { _nsf.PrefetchTensor(name); }
        catch { /* tensor ausente */ }
    }
    
    public void Dispose()
    {
        _prefetchQueue.CompleteAdding();
        _cts.Cancel();
        _prefetchThread.Join(1000);
        _prefetchQueue.Dispose();
        _cts.Dispose();
    }
}
