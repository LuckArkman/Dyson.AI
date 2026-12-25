using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Grafo de conectividade persistente no DYSC.
///
/// Registra quais conexões (neurônios) se ativaram com maior intensidade
/// para cada contexto de entrada. Serve como mapa de roteamento para
/// acelerar inferência futura — apenas as Top-K conexões mais fortes
/// precisam ser calculadas para contextos conhecidos.
///
/// Algoritmo de atualização (EMA — Exponential Moving Average):
///   conn_strength[i] = (1 - α) × conn_strength[i]  +  α × |W[i,j] × act[j]|
///
/// Isso cria memória de longo prazo das conexões mais relevantes para
/// determinados padrões de entrada, sem nunca carregar o modelo na RAM.
///
/// Nomeação dos tensores no DYSC:
///   conn_strength_{layer}_{kernelType}  → força EMA de cada conexão [hiddenSize]
///   conn_topk_{layer}_{kernelType}      → índices Top-K compactados  [TopK × int32]
///   conn_context_{hash:X16}             → vetor de contexto médio    [hiddenSize]
/// </summary>
public sealed class DyscConnectionGraph : IDisposable
{
    // ─── Estado ────────────────────────────────────────────────────────────────

    private readonly DyscContainer _nsf;
    private readonly int _numLayers;
    private readonly int _hiddenSize;
    private readonly int _topK;
    private readonly float _ema;          // α para EMA (padrão 0.01)
    private bool _disposed;

    // MoE Branch Predictor: [LayerN-1_Expert] -> Frequências [LayerN_Expert]
    private readonly System.Collections.Concurrent.ConcurrentDictionary<long, System.Collections.Concurrent.ConcurrentDictionary<int, int>> _transitionMatrix 
        = new System.Collections.Concurrent.ConcurrentDictionary<long, System.Collections.Concurrent.ConcurrentDictionary<int, int>>();
    private readonly System.Collections.Concurrent.ConcurrentDictionary<long, int> _marginalFrequencies 
        = new System.Collections.Concurrent.ConcurrentDictionary<long, int>();

    // Tipos de kernel rastreados
    private static readonly string[] KernelTypes = { "q", "k", "v", "out", "gate", "up", "down" };

    // ─── Construtor ────────────────────────────────────────────────────────────

    /// <param name="nsf">DYSC onde o grafo será armazenado.</param>
    /// <param name="numLayers">Número de camadas do modelo.</param>
    /// <param name="hiddenSize">Dimensão do espaço oculto.</param>
    /// <param name="topK">Número de conexões Top-K a manter por camada/tipo.</param>
    /// <param name="emaAlpha">Taxa de atualização EMA (0.01 = memória longa).</param>
    public DyscConnectionGraph(DyscContainer nsf, int numLayers, int hiddenSize,
                               int topK = 256, float emaAlpha = 0.01f)
    {
        _nsf        = nsf ?? throw new ArgumentNullException(nameof(nsf));
        _numLayers  = numLayers;
        _hiddenSize = hiddenSize;
        _topK       = Math.Min(topK, hiddenSize);
        _ema        = emaAlpha;

        Console.WriteLine($"[DyscConnectionGraph] 🕸️  Inicializado. " +
                          $"{numLayers}L | H={hiddenSize} | Top-K={topK} | α={emaAlpha}");
    }

    // ─── Inicialização ─────────────────────────────────────────────────────────

    /// <summary>
    /// Inicializa os tensores de força de conexão no DYSC com zeros.
    /// Chame uma vez após criar o DyscConnectionGraph em um novo DYSC.
    /// </summary>
    public void Initialize()
    {
        ThrowIfDisposed();
        Console.WriteLine("[DyscConnectionGraph] 🔧 Inicializando tensores de conectividade (Multi-Thread)...");
        int count = 0;

        Parallel.For(0, _numLayers, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, layer =>
        {
            foreach (string kt in KernelTypes)
            {
                string strengthName = StrengthTensorName(layer, kt);
                if (!_nsf.TryGetMeta(strengthName, out _, out _))
                {
                    _nsf.AllocateTensor(strengthName,
                        new[] { _hiddenSize },
                        _hiddenSize);
                    Interlocked.Increment(ref count);
                }

                // Top-K: armazenado como int32 reinterpretado como float32
                string topkName = TopKTensorName(layer, kt);
                if (!_nsf.TryGetMeta(topkName, out _, out _))
                {
                    _nsf.AllocateTensor(topkName,
                        new[] { _topK },
                        _topK); // ocupa _topK floats = _topK × 4 bytes = _topK índices int32
                    Interlocked.Increment(ref count);
                }
            }
        });

        Console.WriteLine($"[DyscConnectionGraph] ✅ Conectividade pronta. {count} novos tensores alocados (restante reaproveitado).");
    }

    // ─── Atualização de força de conexão (EMA) ────────────────────────────────

    /// <summary>
    /// Atualiza a força das conexões de uma camada usando EMA.
    ///
    /// Para cada neurônio i:
    ///   strength[i] = (1 - α) × strength[i]  +  α × mean(|activation[i]|)
    ///
    /// Opera 100% via mmap no DYSC — zero cópia para RAM.
    /// </summary>
    /// <param name="layer">Índice da camada.</param>
    /// <param name="kernelType">Tipo do kernel ("q", "k", "v", "out", "gate", "up", "down").</param>
    /// <param name="activation">Vetor de ativação da camada (output do MatVec).</param>
    public void UpdateConnectionStrength(int layer, string kernelType,
                                          ReadOnlySpan<float> activation)
    {
        ThrowIfDisposed();
        string name = StrengthTensorName(layer, kernelType);

        if (!_nsf.TryGetMeta(name, out _, out _))
            return; // não inicializado — skip silencioso

        // Lê strength atual via mmap (zero-copy)
        using var strengthHandle = _nsf.GetWeightHandle(name);
        var strength = strengthHandle.MutableSpan;

        int n = Math.Min(strength.Length, activation.Length);
        float decay = 1f - _ema;
        int vLen    = Vector<float>.Count;
        var alphaVec = new Vector<float>(_ema);
        var decayVec = new Vector<float>(decay);

        // EMA com SIMD: strength[i] = decay × strength[i] + α × |act[i]|
        int i = 0;
        for (; i <= n - vLen; i += vLen)
        {
            var s   = new Vector<float>(strength.Slice(i));
            var a   = Vector.Abs(new Vector<float>(activation.Slice(i)));
            var upd = decayVec * s + alphaVec * a;
            upd.CopyTo(strength.Slice(i));
        }
        for (; i < n; i++)
            strength[i] = decay * strength[i] + _ema * MathF.Abs(activation[i]);

        // Após atualizar strength, recalcula Top-K
        RefreshTopK(layer, kernelType, strength);

        // strength vai para o disco ao sair do using (MADV_DONTNEED)
    }

    // ─── Vetor de contexto ────────────────────────────────────────────────────

    /// <summary>
    /// Atualiza o vetor de contexto médio para um hash de entrada via EMA.
    /// Permite calcular similaridade entre contextos futuros e passados.
    /// </summary>
    public void UpdateContextVector(ulong contextHash, ReadOnlySpan<float> hiddenState)
    {
        ThrowIfDisposed();
        string name = ContextVectorName(contextHash);

        if (!_nsf.TryGetMeta(name, out _, out _))
        {
            // Primeira vez: aloca e inicializa com o estado atual
            _nsf.WriteTensorSpan(name, hiddenState.Slice(0, _hiddenSize),
                new[] { _hiddenSize });
            return;
        }

        // EMA com o estado oculto existente
        using var ctxHandle = _nsf.GetWeightHandle(name);
        var ctx = ctxHandle.MutableSpan;

        float decay = 1f - _ema;
        int vLen    = Vector<float>.Count;
        var alphaVec = new Vector<float>(_ema);
        var decayVec = new Vector<float>(decay);

        int n = Math.Min(ctx.Length, hiddenState.Length);
        int i = 0;
        for (; i <= n - vLen; i += vLen)
        {
            var c   = new Vector<float>(ctx.Slice(i));
            var h   = new Vector<float>(hiddenState.Slice(i));
            var upd = decayVec * c + alphaVec * h;
            upd.CopyTo(ctx.Slice(i));
        }
        for (; i < n; i++)
            ctx[i] = decay * ctx[i] + _ema * hiddenState[i];
    }

    // ─── Consultas ────────────────────────────────────────────────────────────

    /// <summary>
    /// Retorna os índices das Top-K conexões mais ativas para uma camada/tipo.
    /// Usado para inferência esparsa — processa apenas as K conexões mais fortes.
    /// </summary>
    public int[] GetTopKConnections(int layer, string kernelType)
    {
        ThrowIfDisposed();
        string name = TopKTensorName(layer, kernelType);

        if (!_nsf.TryGetMeta(name, out _, out _))
            return Array.Empty<int>();

        // Lê os índices armazenados como floats reinterpretados (int32 → float32)
        using var handle = _nsf.GetWeightHandle(name);
        var span = handle.Span;

        var result = new int[span.Length];
        for (int i = 0; i < span.Length; i++)
            result[i] = (int)BitConverter.SingleToInt32Bits(span[i]);

        return result;
    }

    /// <summary>
    /// Retorna handle zero-cópia para o vetor de contexto de um hash.
    /// Permite calcular similaridade com novos inputs antes da inferência.
    /// </summary>
    public DyscWeightHandle? GetContextVector(ulong contextHash)
    {
        ThrowIfDisposed();
        string name = ContextVectorName(contextHash);
        return _nsf.TryGetMeta(name, out _, out _)
            ? _nsf.GetWeightHandle(name)
            : null;
    }

    /// <summary>
    /// Calcula similaridade de cosseno entre dois contextos persistidos.
    /// Retorna valor em [-1, 1]. Próximo de 1 = contextos muito similares.
    /// </summary>
    public float ContextSimilarity(ulong hashA, ulong hashB)
    {
        ThrowIfDisposed();
        using var hA = GetContextVector(hashA);
        using var hB = GetContextVector(hashB);

        if (hA == null || hB == null) return 0f;

        return CosineSimilarity(hA.Span, hB.Span);
    }

    /// <summary>
    /// Retorna handle para o vetor de força de conexão de uma camada/tipo.
    /// Permite inspecionar a intensidade de cada conexão no DYSC.
    /// </summary>
    public DyscWeightHandle? GetConnectionStrength(int layer, string kernelType)
    {
        ThrowIfDisposed();
        string name = StrengthTensorName(layer, kernelType);
        return _nsf.TryGetMeta(name, out _, out _)
            ? _nsf.GetWeightHandle(name)
            : null;
    }

    // ─── Top-K helpers ────────────────────────────────────────────────────────

    /// <summary>
    /// Recalcula e persiste os índices Top-K a partir do vetor de força atual.
    /// Usa seleção parcial O(n × k) — suficiente para k ≤ 512.
    /// </summary>
    private void RefreshTopK(int layer, string kernelType, ReadOnlySpan<float> strength)
    {
        string topkName = TopKTensorName(layer, kernelType);
        if (!_nsf.TryGetMeta(topkName, out _, out _))
            return;

        int k = _topK;
        int n = strength.Length;

        // Seleção parcial do Top-K (sem alocar array de saída além dos índices)
        var topIndices = new int[k];
        var topValues  = new float[k];
        for (int i = 0; i < k; i++) { topIndices[i] = i; topValues[i] = strength[i]; }

        // Heapify inicial (min-heap nos Top-K)
        float minVal = float.MaxValue;
        int minPos = 0;
        for (int i = 0; i < k; i++)
        {
            if (topValues[i] < minVal) { minVal = topValues[i]; minPos = i; }
        }

        for (int i = k; i < n; i++)
        {
            if (strength[i] > minVal)
            {
                topIndices[minPos] = i;
                topValues[minPos]  = strength[i];
                // Recalcula mínimo
                minVal = float.MaxValue;
                for (int j = 0; j < k; j++)
                    if (topValues[j] < minVal) { minVal = topValues[j]; minPos = j; }
            }
        }

        // Persiste os índices reinterpretados como float32 no DYSC
        using var handle = _nsf.GetWeightHandle(topkName);
        var span = handle.MutableSpan;
        for (int i = 0; i < k && i < span.Length; i++)
            span[i] = BitConverter.Int32BitsToSingle(topIndices[i]);
    }

    // ─── Helpers matemáticos ──────────────────────────────────────────────────

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int n    = Math.Min(a.Length, b.Length);
        int vLen = Vector<float>.Count;
        var dotAcc  = Vector<float>.Zero;
        var normAAcc = Vector<float>.Zero;
        var normBAcc = Vector<float>.Zero;
        int i = 0;

        for (; i <= n - vLen; i += vLen)
        {
            var va = new Vector<float>(a.Slice(i));
            var vb = new Vector<float>(b.Slice(i));
            dotAcc  += va * vb;
            normAAcc += va * va;
            normBAcc += vb * vb;
        }

        float dot   = Vector.Dot(dotAcc, Vector<float>.One);
        float normA = MathF.Sqrt(Vector.Dot(normAAcc, Vector<float>.One));
        float normB = MathF.Sqrt(Vector.Dot(normBAcc, Vector<float>.One));

        for (; i < n; i++)
        {
            dot   += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }

        float denom = MathF.Sqrt(normA) * MathF.Sqrt(normB);
        return denom < 1e-8f ? 0f : dot / denom;
    }

    // ─── Nomes de tensores ────────────────────────────────────────────────────

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static string StrengthTensorName(int layer, string kernelType)
        => $"conn_strength_{layer}_{kernelType}";

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static string TopKTensorName(int layer, string kernelType)
        => $"conn_topk_{layer}_{kernelType}";

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static string ContextVectorName(ulong hash)
        => $"conn_context_{hash:X16}";

    // ─── Diagnóstico ──────────────────────────────────────────────────────────

    /// <summary>
    /// Imprime as Top-5 conexões mais fortes de cada camada no console.
    /// Útil para auditar quais caminhos neurais dominam o modelo.
    /// </summary>
    public void PrintTopConnections(int layer, string kernelType, int showTop = 5)
    {
        var topK = GetTopKConnections(layer, kernelType);
        if (topK.Length == 0)
        {
            Console.WriteLine($"[DyscConnectionGraph] ℹ️ Sem Top-K para {layer}/{kernelType}");
            return;
        }

        using var strengthHandle = GetConnectionStrength(layer, kernelType);
        if (strengthHandle == null) return;

        var strength = strengthHandle.Span;
        Console.Write($"[DyscConnectionGraph] 🔗 Layer {layer}/{kernelType} Top-{showTop}: ");
        int show = Math.Min(showTop, topK.Length);
        for (int i = 0; i < show; i++)
        {
            var idx = topK[i];
            float val = idx < strength.Length ? strength[idx] : 0f;
            Console.Write($"[{idx}]={val:F4} ");
        }
        Console.WriteLine();
    }

    // ─── Predição de Roteamento MoE (Branch Predictor) ────────────────────────

    /// <summary>
    /// Registra no grafo que, para a camada atual, um determinado expert foi ativado.
    /// Se soubermos o expert ativado na camada anterior, criamos um link de transição.
    /// </summary>
    public void RegisterRouting(int currentLayer, int activeExpertId, int? previousLayerExpertId)
    {
        ThrowIfDisposed();
        long marginalKey = ((long)currentLayer << 32) | (uint)activeExpertId;
        _marginalFrequencies.AddOrUpdate(marginalKey, 1, (_, count) => count + 1);

        if (previousLayerExpertId.HasValue)
        {
            long stateKey = ((long)(currentLayer - 1) << 32) | (uint)previousLayerExpertId.Value;
            var transitions = _transitionMatrix.GetOrAdd(stateKey, _ => new System.Collections.Concurrent.ConcurrentDictionary<int, int>());
            transitions.AddOrUpdate(activeExpertId, 1, (_, count) => count + 1);
        }
    }

    /// <summary>
    /// Prevê quais Experts serão ativados na camada alvo (N), baseado no 
    /// Expert que acabou de ser ativado na camada anterior (N-1).
    /// Utilizado pelo Prefetcher Preditivo.
    /// </summary>
    public List<int> PredictLikelyExperts(int targetLayer, int? previousLayerExpertId, int totalExpertsInLayer, int topKPrefetch = 2)
    {
        ThrowIfDisposed();
        var predictions = new List<int>();

        if (previousLayerExpertId.HasValue)
        {
            long stateKey = ((long)(targetLayer - 1) << 32) | (uint)previousLayerExpertId.Value;
            if (_transitionMatrix.TryGetValue(stateKey, out var transitions))
            {
                var sorted = new List<KeyValuePair<int, int>>(transitions);
                sorted.Sort((a, b) => b.Value.CompareTo(a.Value));
                foreach (var pair in sorted)
                {
                    if (predictions.Count >= topKPrefetch) break;
                    predictions.Add(pair.Key);
                }
            }
        }

        if (predictions.Count < topKPrefetch)
        {
            var marginals = new List<KeyValuePair<int, int>>();
            for (int expertId = 0; expertId < totalExpertsInLayer; expertId++)
            {
                long marginalKey = ((long)targetLayer << 32) | (uint)expertId;
                if (_marginalFrequencies.TryGetValue(marginalKey, out int count))
                    marginals.Add(new KeyValuePair<int, int>(expertId, count));
            }
            marginals.Sort((a, b) => b.Value.CompareTo(a.Value));
            foreach (var pair in marginals)
            {
                if (predictions.Count >= topKPrefetch) break;
                if (!predictions.Contains(pair.Key)) predictions.Add(pair.Key);
            }
        }

        int fallbackId = 0;
        while (predictions.Count < topKPrefetch && predictions.Count < totalExpertsInLayer)
        {
            if (!predictions.Contains(fallbackId)) predictions.Add(fallbackId);
            fallbackId++;
        }

        return predictions;
    }

    // ─── Dispose ──────────────────────────────────────────────────────────────

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(DyscConnectionGraph));
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Console.WriteLine("[DyscConnectionGraph] 🔒 Grafo de conectividade fechado.");
    }
}
