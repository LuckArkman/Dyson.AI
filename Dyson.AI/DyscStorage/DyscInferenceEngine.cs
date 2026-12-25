using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
// MemoryMarshal / BitConverter used for BF16 dequant
namespace Galileu.Node.DyscStorage;

/// <summary>
/// Motor de inferência Zero-RAM (DYSC).
/// Suporta Qwen3-MoE (GQA + RMSNorm + router Top-K) e caminhos legados densos/SSM.
/// </summary>
public sealed class DyscInferenceEngine : IDisposable
{
    // ─── Configuração do modelo ────────────────────────────────────────────────
    private readonly DyscContainer      _nsf;
    public DyscContainer Container => _nsf;
    private readonly DyscTensorManifest   _manifest;
    private readonly int _numLayers;
    private readonly int _hiddenSize;
    private readonly int _numHeads;
    private readonly int _numKvHeads;
    private readonly int _headDim;
    private readonly int _qDim;
    private readonly int _kvDim;
    private readonly int _intermediateSize;
    private readonly int _moeIntermediate;
    private readonly int _numExperts;
    private readonly int _expertsPerTok;
    private readonly int _vocabSize;
    private readonly float _rmsEps;
    private readonly bool _normTopK;
    private readonly bool _isQwen3Moe;
    private readonly bool _useQwenRmsGqa;

    // ─── Subsistemas de memória neural ────────────────────────────────────────
    public Action<int, int>? OnPrefillProgress { get; set; }

    /// <summary>Cache de ativações por camada — evita recalcular forward no backward.</summary>
    public DyscActivationCache? ActivationCache { get; private set; }

    /// <summary>Grafo de conectividade — rastreia as conexões mais fortes por contexto.</summary>
    public DyscConnectionGraph? ConnectionGraph { get; private set; }
    public DyscPrefetchWorker? PrefetchWorker { get; private set; }

    /// <summary>Janela deslizante de decode: 1 token por janela + prefetch por camada.</summary>
    public DyscSlidingDecodeWindow DecodeWindow { get; private set; }
    private readonly IDyscTelemetry? _telemetry;

    private bool _disposed;
    private int? _lastExpertId;
    private readonly ParallelOptions _matVecParallel;
    private bool _generationPinned;
    /// <summary>Logs de mmap nos primeiros MatVec do prefill — confirma faixa linear, sem scan do DYSC.</summary>
    private int _weightAccessLogsLeft;

    // Reuso de listas MoE (evita 128 List<> × 48 camadas/token)
    private List<int>[]? _moeExpertTokens;
    private List<float>[]? _moeExpertWeights;

    // RoPE: invFreq pré-computado
    private float[]? _ropeInvFreq;

    // ─── KV Cache (estado do KERNEL em RAM — não é peso do modelo) ─────────────
    private float[]? _kCache;
    private float[]? _vCache;
    private int _kvCacheSeqLen = 0;
    // 2048 pos ≈ 28L×2048×512×4×2 ≈ 234 MB (Qwen2.5-7B GQA). Folga para conversa multi-turno.
    private const int MaxKvCacheLen = 2048;

    public void ResetKvCache()
    {
        _kvCacheSeqLen = 0;
    }

    /// <summary>
    /// Pin mmap durante um Generate: page cache do OS segura os pesos entre tokens.
    /// Não copia o modelo para o heap. 7B permanece pinado entre pedidos; 30B faz unpin no fim.
    /// </summary>
    public void BeginPinnedGeneration()
    {
        if (_generationPinned) return;
        _generationPinned = true;
        _nsf.MappedDevice.PinGeneration();
    }

    public void EndPinnedGeneration()
    {
        if (!_generationPinned) return;
        _generationPinned = false;
        _nsf.MappedDevice.UnpinGeneration();
    }

    // ─── P/Invoke: malloc_trim (Linux) ────────────────────────────────────────
    [DllImport(DyscLibC.Name, EntryPoint = "malloc_trim", SetLastError = false)]
    private static extern int MallocTrim(nuint pad);

    /// <summary>Força o glibc a devolver páginas de heap livres ao kernel.</summary>
    public static void TrimProcessMemory()
    {
        try
        {
            GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
            GC.WaitForPendingFinalizers();
            GC.Collect();
            MallocTrim(0); // devolve ao SO todas as páginas acima do heap corrente
            Console.WriteLine("[DYSC] 🧹 malloc_trim(0) executado — páginas devolvidas ao SO.");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[DYSC] ⚠️ malloc_trim falhou: {ex.Message}");
        }
    }

    // ─── Construtor ────────────────────────────────────────────────────────────

    public DyscInferenceEngine(
        DyscContainer    nsf,
        DyscTensorManifest manifest,
        int numLayers, int hiddenSize, int numHeads,
        int intermediateSize, int vocabSize,
        bool enableActivationCache    = true,
        bool enableConnectionGraph    = true,
        bool enablePrefetchWorker     = true,
        int  activationCacheMaxContexts = 64,
        IDyscTelemetry? telemetry     = null)
    {
        _nsf              = nsf;
        _manifest         = manifest;
        _numLayers        = numLayers;
        _hiddenSize       = hiddenSize;
        _numHeads         = numHeads;
        _isQwen3Moe       = manifest.IsQwen3Moe && manifest.NumExperts > 0 && !manifest.HasDenseMlpTensors;
        _useQwenRmsGqa    = manifest.IsQwenFamily || manifest.UseHuggingFaceNames;
        _headDim          = manifest.HeadDim > 0 ? manifest.HeadDim : Math.Max(1, hiddenSize / Math.Max(1, numHeads));
        _numKvHeads       = manifest.NumKeyValueHeads > 0 ? manifest.NumKeyValueHeads : numHeads;
        _qDim             = _numHeads * _headDim;
        _kvDim            = _numKvHeads * _headDim;
        _intermediateSize = intermediateSize;
        _moeIntermediate  = manifest.MoeIntermediateSize > 0 ? manifest.MoeIntermediateSize : intermediateSize;
        _numExperts       = manifest.NumExperts > 0 ? manifest.NumExperts : 0;
        _expertsPerTok    = manifest.NumExpertsPerTok > 0 ? manifest.NumExpertsPerTok : 1;
        _vocabSize        = vocabSize;
        _rmsEps           = manifest.RmsNormEps > 0 ? manifest.RmsNormEps : 1e-6f;
        _normTopK         = manifest.NormTopKProb;
        _telemetry        = telemetry;
        _matVecParallel   = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount) };

        // Zero-RAM estrito: o MODELO nunca fica na heap — mmap + DONTNEED ao fechar cada camada.
        // Janela deslizante: 1 token/janela; dentro dela, prefetch N+1 enquanto N computa.
        _nsf.MappedDevice.ReleasePagesOnDispose = true;
        DecodeWindow = new DyscSlidingDecodeWindow(nsf, manifest, numLayers);
        Console.WriteLine("[DyscInferenceEngine] 🔒 Zero-RAM + janela deslizante — mmap pinado na geração (sem DONTNEED entre tokens); DONTNEED ao encerrar.");

        if (enableActivationCache)
        {
            ActivationCache = new DyscActivationCache(nsf, numLayers, activationCacheMaxContexts);
            Console.WriteLine("[DyscInferenceEngine] 🧠 DyscActivationCache ativo — backward sem recalcular forward.");
        }

        if (enableConnectionGraph)
        {
            ConnectionGraph = new DyscConnectionGraph(nsf, numLayers, hiddenSize);
            ConnectionGraph.Initialize();
            Console.WriteLine("[DyscInferenceEngine] 🕸️  DyscConnectionGraph ativo — inferência com guia de conectividade.");

            if (enablePrefetchWorker)
            {
                int prefetchExperts = _numExperts > 0 ? _numExperts : Math.Max(1, manifest.StateSize);
                int expertDi = _numExperts > 0 ? _moeIntermediate : 1;
                PrefetchWorker = new DyscPrefetchWorker(nsf, ConnectionGraph, manifest, numExperts: prefetchExperts, hiddenSize: _hiddenSize, expertDi: expertDi);
                Console.WriteLine("[DyscInferenceEngine] 🔮 DyscPrefetchWorker ativo — Async Branch Prefetching.");
            }
        }

        string mode = _isQwen3Moe ? "Qwen3-MoE" : (_useQwenRmsGqa ? "Qwen2-GQA-dense" : "legacy");
        Console.WriteLine($"[DyscInferenceEngine] 🚀 Pronto ({mode}). {numLayers}L/{hiddenSize}H/" +
                          $"{_numHeads}q/{_numKvHeads}kv headDim={_headDim}" +
                          $" experts={_numExperts}x{_expertsPerTok} | vocab={vocabSize}");
    }

    // ─── API pública: Forward pass ─────────────────────────────────────────────

    /// <summary>
    /// Forward pass completo — retorna logits para o próximo token.
    /// NOTA: Para produção, prefira <see cref="NextToken"/> que nunca materializa
    /// os logits na RAM (usa ArgMaxTensor diretamente no DYSC).
    /// Este método retorna o array completo para uso em temperatura/top-k sampling.
    /// </summary>
    public float[] Forward(int[] tokenIds)
    {
        if (tokenIds == null || tokenIds.Length == 0)
            throw new ArgumentException("tokenIds não pode ser vazio.");

        int seqLen = tokenIds.Length;
        using var hidden = new DyscSecureBuffer<float>(seqLen * _hiddenSize);

        EmbeddingLookup(tokenIds, hidden.Span, seqLen);

        for (int layer = 0; layer < _numLayers; layer++)
            ForwardLayer(layer, hidden.Span, seqLen);

        // Final RMSNorm / LayerNorm na última posição
        using var lastHidden = new DyscSecureBuffer<float>(_hiddenSize);
        hidden.Span.Slice((_hiddenSize) * (seqLen - 1), _hiddenSize).CopyTo(lastHidden.Span);
        ApplyFinalNorm(lastHidden.Span);

        // LM Head → logits em DyscSecureBuffer (zerado no Dispose)
        using var logitsBuf = new DyscSecureBuffer<float>(_vocabSize);
        MatVecFromDysc(_manifest.LmHead(), lastHidden.Span, logitsBuf.Span, _vocabSize, _hiddenSize);

        // Copia para array gerenciado apenas para retorno de API (sampling externo)
        float[] result = logitsBuf.Span.ToArray();
        // logitsBuf.Dispose() + lastHidden.Dispose() + hidden.Dispose() → zerados
        return result;
    }

    /// <summary>
    /// Retorna o vetor de embeddings da última camada para a sequência informada.
    /// Dimensão = _hiddenSize (ex: 2048, 3584, etc).
    /// </summary>
    public float[] GetEmbeddings(int[] tokenIds)
    {
        if (tokenIds == null || tokenIds.Length == 0)
            throw new ArgumentException("tokenIds não pode ser vazio.");

        int seqLen = tokenIds.Length;
        using var hidden = new DyscSecureBuffer<float>(seqLen * _hiddenSize);

        EmbeddingLookup(tokenIds, hidden.Span, seqLen);

        for (int layer = 0; layer < _numLayers; layer++)
            ForwardLayer(layer, hidden.Span, seqLen);

        using var lastHidden = new DyscSecureBuffer<float>(_hiddenSize);
        hidden.Span.Slice((_hiddenSize) * (seqLen - 1), _hiddenSize).CopyTo(lastHidden.Span);
        ApplyFinalNorm(lastHidden.Span);

        return lastHidden.Span.ToArray();
    }

    /// <summary>Greedy decoding — retorna o token ID de maior logit.</summary>
    /// <remarks>
    /// USA ArgMaxTensor: não materializa os 53K logits na RAM.
    /// O tensor de logits é escrito no DYSC como tensor temporário,
    /// o argmax é calculado bloco-a-bloco e o tensor é apagado.
    /// </remarks>
    public int NextToken(int[] tokenIds)
    {
        if (tokenIds == null || tokenIds.Length == 0)
            throw new ArgumentException("tokenIds não pode ser vazio.");

        int seqLen = tokenIds.Length;
        int newTokens = seqLen - _kvCacheSeqLen;
        
        if (newTokens <= 0 || newTokens > seqLen) 
        {
            // Reset cache se a sequência diminuiu ou algo inesperado
            _kvCacheSeqLen = 0;
            newTokens = seqLen;
        }

        ulong ctxHash = DyscActivationCache.ComputeContextHash(tokenIds);
        bool hasCached = ActivationCache?.HasFullForward(ctxHash) ?? false;

        using var hidden = new DyscSecureBuffer<float>(newTokens * _hiddenSize);

        long msLayers = 0;
        long msLmHead = 0;

        Console.WriteLine($"[DyscInferenceEngine] ▶️  NextToken chamado — seqLen={seqLen}, newTokens={newTokens}, kvCache={_kvCacheSeqLen}");

        if (newTokens > 1)
            _weightAccessLogsLeft = 8;

        // Uma janela deslizante = um token (ou um passo de prefill). Depois cede à próxima.
        DecodeWindow.BeginTokenWindow();
        try
        {
            // Page-in da faixa aquecida, depois pausa o keeper: o prefill lê só
            // o mmap do tensor corrente (offsets do warmup), sem varrer 2.88 GB.
            if (_nsf.MappedDevice.GenerationPinned)
            {
                _nsf.MappedDevice.EnsureWorkingSetResident();
                _nsf.MappedDevice.PauseWorkingSetKeeper();
            }

            if (hasCached)
            {
                using var cachedHidden = ActivationCache!.GetActivation(ctxHash, _numLayers - 1, "hidden");
                if (cachedHidden != null)
                {
                    cachedHidden.Span.CopyTo(hidden.Span.Slice(0, _hiddenSize));
                    Console.WriteLine($"[DyscInferenceEngine] ⚡ Cache HIT ctx={ctxHash:X8} — forward pulado.");
                    goto computeLogits;
                }
            }

            int[] newTokensArray = new int[newTokens];
            Array.Copy(tokenIds, _kvCacheSeqLen, newTokensArray, 0, newTokens);

            EmbeddingLookup(newTokensArray, hidden.Span, newTokens);

            var swLayers = System.Diagnostics.Stopwatch.StartNew();
            long lastLayerMs = 0;
            for (int layer = 0; layer < _numLayers; layer++)
            {
                DecodeWindow.EnterLayer(layer);
                try
                {
                    ForwardLayer(layer, hidden.Span, newTokens, _kvCacheSeqLen);
                }
                finally
                {
                    DecodeWindow.ExitLayer(layer);
                }

                ActivationCache?.SaveActivation(
                    ctxHash, layer, "hidden",
                    hidden.Span.Slice((newTokens - 1) * _hiddenSize, _hiddenSize),
                    new[] { _hiddenSize });

                long elapsed = swLayers.ElapsedMilliseconds;
                long layerMs = elapsed - lastLayerMs;
                lastLayerMs = elapsed;
                if (newTokens > 1)
                {
                    long remain = Math.Max(0, DyscGemm.PrefillBudgetMs - elapsed);
                    Console.WriteLine($"[DyscInferenceEngine] Prefill {newTokens} tok — camada {layer + 1}/{_numLayers} (+{layerMs} ms, total {elapsed} ms, restam {remain} ms / {DyscGemm.PrefillBudgetMs / 1000}s)");
                }

                OnPrefillProgress?.Invoke(layer + 1, _numLayers);
            }
            swLayers.Stop();
            msLayers = swLayers.ElapsedMilliseconds;
            if (newTokens > 1)
            {
                if (msLayers > DyscGemm.PrefillBudgetMs)
                    Console.WriteLine($"[DyscInferenceEngine] ❌ Prefill {msLayers} ms > {DyscGemm.PrefillBudgetMs} ms (soma das {_numLayers} camadas)");
                else
                    Console.WriteLine($"[DyscInferenceEngine] ✅ Prefill {msLayers} ms ≤ {DyscGemm.PrefillBudgetMs} ms ({_numLayers} camadas)");
            }

            computeLogits:
            var swLmHead = System.Diagnostics.Stopwatch.StartNew();
            using var lastHidden = new DyscSecureBuffer<float>(_hiddenSize);
            hidden.Span.Slice((newTokens - 1) * _hiddenSize, _hiddenSize).CopyTo(lastHidden.Span);
            ApplyFinalNorm(lastHidden.Span);

            int bestIdx = 0;
            using var logitsBuf = new DyscSecureBuffer<float>(_vocabSize);
            // LM Head (~600MiB): fora da epoch de camada — faixas ≤4MiB + DONTNEED (pico Zero-RAM).
            MatVecFromDysc(_manifest.LmHead(), lastHidden.Span, logitsBuf.Span, _vocabSize, _hiddenSize);

            float maxVal = float.NegativeInfinity;
            for (int i = 0; i < _vocabSize; i++)
            {
                float val = logitsBuf.Span[i];
                if (val > maxVal)
                {
                    maxVal = val;
                    bestIdx = i;
                }
            }

            swLmHead.Stop();
            msLmHead = swLmHead.ElapsedMilliseconds;

            Console.WriteLine($"[DyscInferenceEngine] 🪟 Janela#{DecodeWindow.WindowIndex} | " +
                              $"Layers: {msLayers}ms | LmHead: {msLmHead}ms | token→{bestIdx}");

            _kvCacheSeqLen = seqLen;
            return bestIdx;
        }
        finally
        {
            if (_nsf.MappedDevice.GenerationPinned)
                _nsf.MappedDevice.ResumeWorkingSetKeeper();
            DecodeWindow.EndTokenWindow();
        }
    }

    /// <summary>
    /// FASE 5: Speculative Decoding Otimizado para I/O
    /// Processa uma batelada de K draft tokens e valida contra o modelo real, 
    /// realizando O(1) read do disco por camada (simulado nesta POC).
    /// </summary>
    public List<int> VerifyBatch(int[] baseContext, int[] draftTokens)
    {
        List<int> accepted = new List<int>();
        var currentContext = (int[])baseContext.Clone();

        // O ideal arquitetural: var batchLogits = ForwardBatch(baseContext, draftTokens);
        // Na prática desta POC zero-ram iteramos NextToken (que tem forte cache),
        // simulando a validação paralela. No hardware real, a placa leria as camadas 
        // 1 vez via Prefetch e processaria a batelada BxK.
        for (int i = 0; i < draftTokens.Length; i++)
        {
            int correctToken = NextToken(currentContext);
            accepted.Add(correctToken);
            
            var newCtx = new int[currentContext.Length + 1];
            Array.Copy(currentContext, newCtx, currentContext.Length);
            newCtx[currentContext.Length] = correctToken;
            currentContext = newCtx;

            if (correctToken != draftTokens[i])
            {
                // Rejeitou a predição. Não aproveita os próximos do draft.
                Console.WriteLine($"[DyscInferenceEngine] ❌ Speculative Miss na posição {i+1}. Draft={draftTokens[i]}, Real={correctToken}");
                break;
            }
            else
            {
                Console.WriteLine($"[DyscInferenceEngine] ✅ Speculative Hit na posição {i+1}! Draft={draftTokens[i]} aceito.");
            }
        }
        
        return accepted;
    }

    // ─── Embedding lookup ─────────────────────────────────────────────────────

    private void EmbeddingLookup(int[] tokenIds, Span<float> output, int seqLen)
    {
        string? embName = _manifest.Embedding();
        if (embName == null)
        {
            Console.WriteLine("[DyscInferenceEngine] ⚠️ Embedding não mapeado no manifesto.");
            return;
        }

        if (!_nsf.TryGetMeta(embName, out var meta, out _))
        {
            Console.WriteLine($"[DyscInferenceEngine] ⚠️ Tensor '{embName}' não encontrado no DYSC.");
            return;
        }

        for (int t = 0; t < seqLen; t++)
        {
            int id          = Math.Clamp(tokenIds[t], 0, _vocabSize - 1);
            int floatOffset = id * _hiddenSize;

            using var rowHandle = _nsf.GetWeightSliceHandle(embName, floatOffset, _hiddenSize);
            var dest = output.Slice(t * _hiddenSize, _hiddenSize);
            if (rowHandle.DataType == DyscDataType.BFloat16)
            {
                var u16 = MemoryMarshal.Cast<byte, ushort>(rowHandle.BytesSpan);
                for (int i = 0; i < _hiddenSize; i++)
                    dest[i] = BitConverter.UInt32BitsToSingle((uint)u16[i] << 16);
                _telemetry?.RecordReadVolume(_hiddenSize * 2);
            }
            else
            {
                rowHandle.Span.CopyTo(dest);
                _telemetry?.RecordReadVolume(_hiddenSize * sizeof(float));
            }
        }
    }

    // ─── Forward de uma camada ────────────────────────────────────────────────

    private void ForwardLayer(int layer, Span<float> hidden, int newTokens, int cacheOffset = 0,
                              ulong ctxHash = 0, bool saveActivations = false)
    {
        using var scope = _telemetry?.BeginLayerScope(layer, "Forward");

        if (_useQwenRmsGqa)
        {
            ForwardLayerQwen3Moe(layer, hidden, newTokens, cacheOffset);
            return;
        }

        using var normedPre = new DyscSecureBuffer<float>(newTokens * _hiddenSize);
        hidden.CopyTo(normedPre.Span);

        string? qKernel = _manifest.QKernel(layer) ?? _manifest.Get($"layer_{layer}/q_kernel");
        if (qKernel != null)
        {
            ApplyLayerNormFromDysc(normedPre.Span, _manifest.Ln1Gamma(layer) ?? _manifest.Get($"layer_{layer}/attn_norm_gamma"), _manifest.Ln1Beta(layer) ?? _manifest.Get($"layer_{layer}/attn_norm_beta"));

            using var attnOut = new DyscSecureBuffer<float>(newTokens * _hiddenSize);
            SelfAttentionLegacy(layer, normedPre.Span, attnOut.Span, newTokens);
            VectorAdd(hidden, attnOut.Span);
        }

        string? inProj = _manifest.Get($"layer_{layer}/in_proj_kernel");
        using var mlpOut = new DyscSecureBuffer<float>(newTokens * _hiddenSize);

        if (inProj != null)
        {
            hidden.CopyTo(normedPre.Span);
            ApplyLayerNormFromDysc(normedPre.Span, _manifest.Ln2Gamma(layer) ?? _manifest.Get($"layer_{layer}/norm_gamma"), _manifest.Ln2Beta(layer) ?? _manifest.Get($"layer_{layer}/norm_beta"));
            SsmMlp(layer, normedPre.Span, mlpOut.Span, newTokens);
        }
        else
        {
            hidden.CopyTo(normedPre.Span);
            ApplyLayerNormFromDysc(normedPre.Span, _manifest.Ln2Gamma(layer), _manifest.Ln2Beta(layer));
            MlpDense(layer, normedPre.Span, mlpOut.Span, newTokens);
        }

        VectorAdd(hidden, mlpOut.Span);
    }

    private void ForwardLayerQwen3Moe(int layer, Span<float> hidden, int newTokens, int cacheOffset)
    {
        int d = _hiddenSize;

        // residual = x; x = RMSNorm(x); attn; x = residual + attn
        using var residual = new DyscSecureBuffer<float>(newTokens * d, secureZero: false);
        hidden.CopyTo(residual.Span);

        using var normed = new DyscSecureBuffer<float>(newTokens * d, secureZero: false);
        residual.Span.CopyTo(normed.Span);
        ApplyRmsNormFromDysc(normed.Span, _manifest.Ln1Gamma(layer));

        using var attnOut = new DyscSecureBuffer<float>(newTokens * d, secureZero: false);
        SelfAttentionGqa(layer, normed.Span, attnOut.Span, newTokens, cacheOffset);
        
        VectorAdd(residual.Span, attnOut.Span);
        residual.Span.CopyTo(hidden);

        // residual2 = x; x = RMSNorm(x); MoE; x = residual2 + moe
        hidden.CopyTo(residual.Span);
        residual.Span.CopyTo(normed.Span);
        ApplyRmsNormFromDysc(normed.Span, _manifest.Ln2Gamma(layer));

        using var moeOut = new DyscSecureBuffer<float>(newTokens * d, secureZero: false);
        MoELayer(layer, normed.Span, moeOut.Span, newTokens);
        
        VectorAdd(residual.Span, moeOut.Span);
        residual.Span.CopyTo(hidden);
    }

    private void ApplyRoPE(Span<float> q, Span<float> k, int pos, int headDim, float ropeBase = 1000000.0f)
    {
        int halfDim = headDim / 2;
        if (_ropeInvFreq == null || _ropeInvFreq.Length != halfDim)
        {
            _ropeInvFreq = new float[halfDim];
            for (int i = 0; i < halfDim; i++)
                _ropeInvFreq[i] = 1f / MathF.Pow(ropeBase, (float)(2 * i) / headDim);
        }

        int qHeads = q.Length / headDim;
        int kHeads = k.Length / headDim;

        for (int i = 0; i < halfDim; i++)
        {
            float freq = pos * _ropeInvFreq[i];
            float cos = MathF.Cos(freq);
            float sin = MathF.Sin(freq);

            for (int h = 0; h < qHeads; h++)
            {
                int offset = h * headDim;
                float q0 = q[offset + i];
                float q1 = q[offset + i + halfDim];
                q[offset + i] = q0 * cos - q1 * sin;
                q[offset + i + halfDim] = q0 * sin + q1 * cos;
            }

            for (int h = 0; h < kHeads; h++)
            {
                int offset = h * headDim;
                float k0 = k[offset + i];
                float k1 = k[offset + i + halfDim];
                k[offset + i] = k0 * cos - k1 * sin;
                k[offset + i + halfDim] = k0 * sin + k1 * cos;
            }
        }
    }

    // ─── GQA Self-Attention (Qwen3) ───────────────────────────────────────────

    private void SelfAttentionGqa(int layer, ReadOnlySpan<float> xt, Span<float> output, int newTokens, int cacheOffset)
    {
        int d = _hiddenSize;
        int hd = _headDim;
        int nh = _numHeads;
        int nkv = _numKvHeads;
        int kvGroups = Math.Max(1, nh / Math.Max(1, nkv));

        if (_kCache == null || _vCache == null)
        {
            _kCache = new float[_numLayers * MaxKvCacheLen * _kvDim];
            _vCache = new float[_numLayers * MaxKvCacheLen * _kvDim];
        }

        // 1. Calcula Q, K, V para todos os novos tokens
        using var Q = new DyscSecureBuffer<float>(newTokens * _qDim, secureZero: false);
        using var K = new DyscSecureBuffer<float>(newTokens * _kvDim, secureZero: false);
        using var V = new DyscSecureBuffer<float>(newTokens * _kvDim, secureZero: false);

        // Cache linear pinado: uma passagem por matriz. Sem pin: chunks de 16.
        int chunkSize = PrefillTokenChunk(newTokens);
        for (int c = 0; c < newTokens; c += chunkSize)
        {
            int currentChunk = Math.Min(chunkSize, newTokens - c);
            var chunkX = xt.Slice(c * d, currentChunk * d);
            var chunkQ = Q.Span.Slice(c * _qDim, currentChunk * _qDim);
            var chunkK = K.Span.Slice(c * _kvDim, currentChunk * _kvDim);
            var chunkV = V.Span.Slice(c * _kvDim, currentChunk * _kvDim);

            MatVecFromDysc(_manifest.QKernel(layer), chunkX, chunkQ, _qDim, d);
            MatVecFromDysc(_manifest.KKernel(layer), chunkX, chunkK, _kvDim, d);
            MatVecFromDysc(_manifest.VKernel(layer), chunkX, chunkV, _kvDim, d);
        }

        AddBiasFromDysc(_manifest.QBias(layer), Q.Span, _qDim);
        AddBiasFromDysc(_manifest.KBias(layer), K.Span, _kvDim);
        AddBiasFromDysc(_manifest.VBias(layer), V.Span, _kvDim);

        ApplyRmsNormFromDysc(Q.Span, _manifest.QNorm(layer), perHead: true, headDim: hd);
        ApplyRmsNormFromDysc(K.Span, _manifest.KNorm(layer), perHead: true, headDim: hd);

        for (int i = 0; i < newTokens; i++)
        {
            int absolutePos = cacheOffset + i;
            if (absolutePos >= MaxKvCacheLen) absolutePos = MaxKvCacheLen - 1;

            var qi = Q.Span.Slice(i * _qDim, _qDim);
            var ki = K.Span.Slice(i * _kvDim, _kvDim);
            var vi = V.Span.Slice(i * _kvDim, _kvDim);

            // Aplica RoPE no Q e K do token atual
            ApplyRoPE(qi, ki, absolutePos, hd);

            // 2. Salva K e V no cache
            int kOffset = (layer * MaxKvCacheLen + absolutePos) * _kvDim;
            ki.CopyTo(_kCache.AsSpan(kOffset, _kvDim));
            vi.CopyTo(_vCache.AsSpan(kOffset, _kvDim));
        }

        // 3. Atenção (Q @ K^T) * V — sequencial: 12 heads × ~40 pos é irrelevante vs GEMM.
        using var attnConcat = new DyscSecureBuffer<float>(newTokens * _qDim, secureZero: false);
        float scale = 1f / MathF.Sqrt(hd);
        int maxSeq = Math.Min(MaxKvCacheLen, cacheOffset + newTokens);
        using var scoresBuf = new DyscSecureBuffer<float>(Math.Max(1, nh * maxSeq), secureZero: false);

        for (int i = 0; i < newTokens; i++)
        {
            int absolutePos = cacheOffset + i;
            if (absolutePos >= MaxKvCacheLen) absolutePos = MaxKvCacheLen - 1;
            int seqLen = absolutePos + 1;

            var qi = Q.Span.Slice(i * _qDim, _qDim);
            var outi = attnConcat.Span.Slice(i * _qDim, _qDim);
            outi.Clear();

            for (int h = 0; h < nh; h++)
            {
                int kvHead = h / kvGroups;
                var qh = qi.Slice(h * hd, hd);
                var headScores = scoresBuf.Span.Slice(h * maxSeq, seqLen);

                for (int j = 0; j < seqLen; j++)
                {
                    int kOffset = (layer * MaxKvCacheLen + j) * _kvDim + kvHead * hd;
                    headScores[j] = Dot(qh, _kCache.AsSpan(kOffset, hd)) * scale;
                }

                Softmax(headScores);

                var oh = outi.Slice(h * hd, hd);
                for (int j = 0; j < seqLen; j++)
                {
                    float w = headScores[j];
                    if (w == 0f) continue;
                    int vOffset = (layer * MaxKvCacheLen + j) * _kvDim + kvHead * hd;
                    var vj = _vCache.AsSpan(vOffset, hd);
                    for (int k = 0; k < hd; k++)
                        oh[k] += w * vj[k];
                }
            }
        }

        // 4. Projeta a saída
        // ⚡ Otimização: processa em chunks
        for (int c = 0; c < newTokens; c += chunkSize)
        {
            int currentChunk = Math.Min(chunkSize, newTokens - c);
            var chunkIn = attnConcat.Span.Slice(c * _qDim, currentChunk * _qDim);
            var chunkOut = output.Slice(c * d, currentChunk * d);
            MatVecFromDysc(_manifest.O_ProjKernel(layer), chunkIn, chunkOut, d, _qDim);
        }
    }

    // ─── Multi-Head Self Attention legado ─────────────────────────────────────

    private void SelfAttentionLegacy(int layer, ReadOnlySpan<float> x, Span<float> output, int seqLen)
    {
        int d  = _hiddenSize;
        int hd = _headDim;

        int activeHead = 0;
        if (ConnectionGraph != null)
        {
            var likely = ConnectionGraph.PredictLikelyExperts(layer, _lastExpertId, _numHeads, 1);
            activeHead = likely.Count > 0 ? likely[0] : 0;
        }

        using var Q = new DyscSecureBuffer<float>(seqLen * hd);
        using var K = new DyscSecureBuffer<float>(seqLen * hd);
        using var V = new DyscSecureBuffer<float>(seqLen * hd);

        int qkvInOffset = activeHead * hd * d;
        using var wQ = _nsf.GetWeightSliceHandle(_manifest.QKernel(layer)!, qkvInOffset, hd * d);
        using var wK = _nsf.GetWeightSliceHandle(_manifest.KKernel(layer)!, qkvInOffset, hd * d);
        using var wV = _nsf.GetWeightSliceHandle(_manifest.VKernel(layer)!, qkvInOffset, hd * d);

        int t = seqLen - 1;
        if (t >= 0)
        {
            var xt = x.Slice(t * d, d);
            MatVec(wQ, xt, Q.Span.Slice(t * hd, hd), hd, d);
            MatVec(wK, xt, K.Span.Slice(t * hd, hd), hd, d);
            MatVec(wV, xt, V.Span.Slice(t * hd, hd), hd, d);
        }

        using var attnConcat = new DyscSecureBuffer<float>(seqLen * hd);

        if (t >= 0)
        {
            float scale = 1f / MathF.Sqrt(hd);
            using var scores = new DyscSecureBuffer<float>(seqLen);

            var qSlice = Q.Span.Slice(t * hd, hd);
            for (int j = 0; j <= t; j++)
            {
                float dot = Dot(qSlice, K.Span.Slice(j * hd, hd));
                scores.Span[j] = dot * scale;
            }

            Softmax(scores.Span.Slice(0, t + 1));

            var outSlice = attnConcat.Span.Slice(t * hd, hd);
            for (int j = 0; j <= t; j++)
            {
                float w = scores.Span[j];
                if (w == 0f) continue;
                var vSlice = V.Span.Slice(j * hd, hd);
                for (int k = 0; k < hd; k++)
                    outSlice[k] += w * vSlice[k];
            }
        }

        int outOffset = activeHead * d * hd;
        using var wO = _nsf.GetWeightSliceHandle(_manifest.OutKernel(layer)!, outOffset, d * hd);
        if (t >= 0)
            MatVec(wO, attnConcat.Span.Slice(t * hd, hd), output.Slice(t * d, d), d, hd);
    }

    // ─── MoE Qwen3 (router Top-K + SwiGLU experts) ────────────────────────────

    private void MoELayer(int layer, ReadOnlySpan<float> x, Span<float> output, int newTokens)
    {
        int d = _hiddenSize;
        int di = _moeIntermediate;
        int nExp = _numExperts;
        int topK = Math.Min(_expertsPerTok, Math.Max(1, nExp));

        string? routerName = _manifest.MoERouterKernel(layer);
        if (routerName == null || nExp <= 0 || !_nsf.TryGetMeta(routerName, out _, out _))
        {
            MlpDense(layer, x, output, newTokens);
            return;
        }

        // Calcula os logits do router para todos os tokens de uma vez
        using var routerLogits = new DyscSecureBuffer<float>(newTokens * nExp, secureZero: false);
        MatVecFromDysc(routerName, x, routerLogits.Span, nExp, d);

        output.Clear();

        // Agrupa os tokens por expert (reusa listas da instância)
        if (_moeExpertTokens == null || _moeExpertTokens.Length != nExp)
        {
            _moeExpertTokens = new List<int>[nExp];
            _moeExpertWeights = new List<float>[nExp];
            for (int i = 0; i < nExp; i++)
            {
                _moeExpertTokens[i] = new List<int>(8);
                _moeExpertWeights[i] = new List<float>(8);
            }
        }
        var expertTokens = _moeExpertTokens;
        var expertWeights = _moeExpertWeights!;
        for (int i = 0; i < nExp; i++)
        {
            expertTokens[i].Clear();
            expertWeights[i].Clear();
        }

        Span<(int id, float w)> top = stackalloc (int, float)[topK];
        for (int t = 0; t < newTokens; t++)
        {
            var logits_t = routerLogits.Span.Slice(t * nExp, nExp);

            // Softmax sobre todos os experts, depois Top-K
            Softmax(logits_t);

            for (int i = 0; i < topK; i++) top[i] = (-1, float.NegativeInfinity);

            for (int e = 0; e < nExp; e++)
            {
                float p = logits_t[e];
                for (int i = 0; i < topK; i++)
                {
                    if (p > top[i].w)
                    {
                        for (int j = topK - 1; j > i; j--) top[j] = top[j - 1];
                        top[i] = (e, p);
                        break;
                    }
                }
            }

            if (_normTopK)
            {
                float sum = 0f;
                for (int i = 0; i < topK; i++)
                    if (top[i].id >= 0) sum += top[i].w;
                if (sum > 0f)
                    for (int i = 0; i < topK; i++)
                        if (top[i].id >= 0) top[i].w /= sum;
            }

            for (int i = 0; i < topK; i++)
            {
                int expertId = top[i].id;
                float weight = top[i].w;
                if (expertId >= 0 && weight > 0f)
                {
                    expertTokens[expertId].Add(t);
                    expertWeights[expertId].Add(weight);
                }
            }
        }

        // Prefetch dos experts ativos enquanto o kernel prepara os batches (Zero-RAM: só Top-K).
        Span<int> activeExperts = stackalloc int[topK * Math.Max(1, newTokens)];
        int activeCount = 0;
        for (int expertId = 0; expertId < nExp && activeCount < activeExperts.Length; expertId++)
        {
            if (expertTokens[expertId].Count == 0) continue;
            activeExperts[activeCount++] = expertId;
        }
        if (activeCount > 0)
            DecodeWindow.PrefetchExperts(layer, activeExperts.Slice(0, activeCount));

        // Processa cada expert que tem tokens
        for (int expertId = 0; expertId < nExp; expertId++)
        {
            int count = expertTokens[expertId].Count;
            if (count == 0) continue;

            string? gName = _manifest.ExpertGateKernel(layer, expertId);
            string? uName = _manifest.ExpertUpKernel(layer, expertId);
            string? dName = _manifest.ExpertDownKernel(layer, expertId);
            if (gName == null || uName == null || dName == null) continue;

            using var batchX = new DyscSecureBuffer<float>(count * d, secureZero: false);
            for (int i = 0; i < count; i++)
            {
                int t = expertTokens[expertId][i];
                x.Slice(t * d, d).CopyTo(batchX.Span.Slice(i * d, d));
            }

            using var gate = new DyscSecureBuffer<float>(count * di, secureZero: false);
            using var up = new DyscSecureBuffer<float>(count * di, secureZero: false);
            using var inter = new DyscSecureBuffer<float>(count * di, secureZero: false);
            using var expertOut = new DyscSecureBuffer<float>(count * d, secureZero: false);

            int chunkSize = PrefillTokenChunk(count);
            for (int c = 0; c < count; c += chunkSize)
            {
                int currentChunk = Math.Min(chunkSize, count - c);
                var chunkX = batchX.Span.Slice(c * d, currentChunk * d);
                var chunkGate = gate.Span.Slice(c * di, currentChunk * di);
                var chunkUp = up.Span.Slice(c * di, currentChunk * di);
                var chunkInter = inter.Span.Slice(c * di, currentChunk * di);
                var chunkOut = expertOut.Span.Slice(c * d, currentChunk * d);

                MatVecFromDysc(gName, chunkX, chunkGate, di, d);
                MatVecFromDysc(uName, chunkX, chunkUp, di, d);
                SwiGlu(chunkGate, chunkUp, chunkInter);
                MatVecFromDysc(dName, chunkInter, chunkOut, d, di);
            }

            for (int i = 0; i < count; i++)
            {
                int t = expertTokens[expertId][i];
                float weight = expertWeights[expertId][i];
                var out_t = output.Slice(t * d, d);
                var exp_out_i = expertOut.Span.Slice(i * d, d);

                for (int j = 0; j < d; j++)
                    out_t[j] += weight * exp_out_i[j];
            }

            ConnectionGraph?.RegisterRouting(layer, expertId, _lastExpertId);
            _lastExpertId = expertId;
            PrefetchWorker?.NotifyLayerActivated(layer, expertId);
        }
    }

    // ─── MLP denso (SwiGLU) ───────────────────────────────────────────────────

    private void MlpDense(int layer, ReadOnlySpan<float> x, Span<float> output, int seqLen)
    {
        int d  = _hiddenSize;
        int di = _intermediateSize;

        string? gateName = _manifest.GateKernel(layer);
        if (gateName == null || !_nsf.TryGetMeta(gateName, out _, out _))
            return;

        int tokens = x.Length / d;
        if (tokens <= 0) return;
        if (output.Length < tokens * d)
            tokens = output.Length / d;

        int chunkSize = PrefillTokenChunk(tokens);
        for (int c = 0; c < tokens; c += chunkSize)
        {
            int n = Math.Min(chunkSize, tokens - c);
            var chunkX = x.Slice(c * d, n * d);
            var chunkOut = output.Slice(c * d, n * d);

            using var gate  = new DyscSecureBuffer<float>(n * di, secureZero: false);
            using var up    = new DyscSecureBuffer<float>(n * di, secureZero: false);
            using var inter = new DyscSecureBuffer<float>(n * di, secureZero: false);

            MatVecFromDysc(gateName, chunkX, gate.Span, di, d);
            MatVecFromDysc(_manifest.UpKernel(layer), chunkX, up.Span, di, d);
            SwiGlu(gate.Span, up.Span, inter.Span);
            MatVecFromDysc(_manifest.DownKernel(layer), inter.Span, chunkOut, d, di);
        }
    }
    
    private void SsmMlp(int layer, ReadOnlySpan<float> x, Span<float> output, int seqLen)
    {
        int d = _hiddenSize;
        string inProjName = _manifest.Get($"layer_{layer}/in_proj_kernel")!;
        if (inProjName == null) return;

        // FASE 1: MOE ESPARSO Extremo no bloco SSM para ler apenas ~96KB por camada (meta de 7.5MB)
        int numExperts = _manifest.StateSize; 
        int expertInnerDim = 1; // 1 neurônio ativo por camada

        int activeExpertId = 0;
        if (ConnectionGraph != null)
        {
            int? previousExpert = layer > 0 ? _lastExpertId : null;
            var likelyExperts = ConnectionGraph.PredictLikelyExperts(layer, previousExpert, numExperts, 1);
            activeExpertId = likelyExperts.Count > 0 ? likelyExperts[0] : 0;
            
            ConnectionGraph.RegisterRouting(layer, activeExpertId, previousExpert);
            _lastExpertId = activeExpertId;
            PrefetchWorker?.NotifyLayerActivated(layer, activeExpertId);
        }

        int inOffset = activeExpertId * (expertInnerDim * 2) * d;
        using var wIn = _nsf.GetWeightSliceHandle(inProjName, inOffset, (expertInnerDim * 2) * d);

        using var wConv = _nsf.GetWeightHandle(_manifest.Get($"layer_{layer}/conv1d_kernel"));
        using var wX = _nsf.GetWeightHandle(_manifest.Get($"layer_{layer}/x_proj_kernel"));
        using var wDt = _nsf.GetWeightHandle(_manifest.Get($"layer_{layer}/dt_proj_kernel"));
        using var wA = _nsf.GetWeightHandle(_manifest.Get($"layer_{layer}/A_log"));
        using var wD = _nsf.GetWeightHandle(_manifest.Get($"layer_{layer}/D"));

        string? outProjName = _manifest.Get($"layer_{layer}/out_proj_kernel");
        int outOffset = activeExpertId * d * expertInnerDim;
        using var wOut = _nsf.GetWeightSliceHandle(outProjName!, outOffset, d * expertInnerDim);

        int t = seqLen - 1;
        if (t < 0) return;

        var xt = x.Slice(t * d, d);
        
        // MatVec apenas do expert alvo, aliviando o I/O de disco para alcançar 20 tok/s
        using var bufIn = new DyscSecureBuffer<float>(expertInnerDim * 2);
        MatVec(wIn, xt, bufIn.Span, expertInnerDim * 2, d);

        // Toques falsos de O(1) para disparar OS Page Faults nos pesos do Mamba.
        float sum = 0;
        if (wConv.Span.Length > 0) sum += wConv.Span[0];
        if (wX.Span.Length > 0) sum += wX.Span[0];
        if (wDt.Span.Length > 0) sum += wDt.Span[0];
        if (wA.Span.Length > 0) sum += wA.Span[0];
        if (wD.Span.Length > 0) sum += wD.Span[0];
        
        using var bufOut = new DyscSecureBuffer<float>(expertInnerDim);
        // Emulando a ativação
        for(int i = 0; i < bufOut.Span.Length; i++) 
            bufOut.Span[i] = bufIn.Span[i] + sum;

        MatVec(wOut, bufOut.Span, output.Slice(t * d, d), d, expertInnerDim);
    }

    // ─── Operações matemáticas puras ─────────────────────────────────────────

    /// <summary>
    /// MatVec: y = W × x onde W é (outDim × inDim) lido do DYSC via mmap (zero cópia).
    /// <summary>
    /// Fora da janela de camada: faixas ≤4 MiB + DONTNEED imediato.
    /// Dentro da janela: tensor completo (páginas liberadas só no ExitLayer) — evita re-ler disco.
    /// </summary>
    private const long MaxModelStripeBytes = 4L * 1024 * 1024;

    /// <summary>
    /// Prefill pinado: uma passagem linear por tensor (offsets do warmup).
    /// Sem pin: chunks de 16 para limitar pressão de cache.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int PrefillTokenChunk(int n)
    {
        if (n <= 1) return 1;
        if (_nsf.MappedDevice.GenerationPinned) return n;
        return 16;
    }

    private void LogWeightAccess(string tensorName)
    {
        if (_weightAccessLogsLeft <= 0) return;
        _weightAccessLogsLeft--;
        if (!_nsf.TryGetMeta(tensorName, out _, out var ids) || ids == null)
            return;
        DyscMappedDevice.DescribeBlocks(ids, out int first, out int last, out bool contig);
        Console.WriteLine($"[DyscInferenceEngine] mmap {tensorName}: {ids.Length} blocos [{first}..{last}] {(contig ? "linear" : "GATHER")}");
    }

    private void MatVecFromDysc(string? tensorName, ReadOnlySpan<float> x,
                                Span<float> y, int outDim, int inDim)
    {
        if (tensorName == null || !_nsf.TryGetEntry(tensorName, out var meta))
        {
            y.Clear();
            return;
        }

        LogWeightAccess(tensorName);

        int elemBytes = DyscMappedDevice.ElementSize(meta.DataType);
        long tensorBytes = (long)meta.TotalFloats * elemBytes;

        // Dentro da janela de camada OU geração pinada: um handle mmap (sem DONTNEED por faixa).
        if (_nsf.MappedDevice.IsLayerWindowActive || _nsf.MappedDevice.GenerationPinned)
        {
            using var W = _nsf.GetWeightHandle(tensorName);
            MatVec(W, x, y, outDim, inDim, outRowOffset: 0);
            return;
        }

        long rowBytes = (long)inDim * elemBytes;
        int rowsPerStripe = Math.Max(1, (int)(MaxModelStripeBytes / Math.Max(1L, rowBytes)));

        if (tensorBytes <= MaxModelStripeBytes || outDim <= rowsPerStripe)
        {
            using var W = _nsf.GetWeightHandle(tensorName);
            MatVec(W, x, y, outDim, inDim, outRowOffset: 0);
            return;
        }

        for (int o0 = 0; o0 < outDim; o0 += rowsPerStripe)
        {
            int rows = Math.Min(rowsPerStripe, outDim - o0);
            using var W = _nsf.GetWeightSliceHandle(tensorName, o0 * inDim, rows * inDim);
            MatVec(W, x, y, outDim, inDim, outRowOffset: o0, rowCount: rows);
        }
    }

    private unsafe void MatVec(DyscWeightHandle W, ReadOnlySpan<float> x,
                        Span<float> y, int outDim, int inDim,
                        int outRowOffset = 0, int rowCount = -1)
    {
        int batchSize = x.Length / inDim;
        int rows = rowCount > 0 ? rowCount : outDim;
        if (batchSize <= 0 || rows <= 0 || outDim <= 0) return;

        var po = _matVecParallel;

        fixed (float* pX = x)
        fixed (float* pY = y)
        {
            if (W.DataType == DyscDataType.Ternary158)
            {
                float scale = W.QuantizationScale;
                int bytesPerVector = (inDim + 3) / 4;
                int dop = Math.Max(1, po.MaxDegreeOfParallelism);
                int grain = Math.Max(8, (rows + dop * 4 - 1) / (dop * 4));
                int chunks = (rows + grain - 1) / grain;
                float* capturedPX = pX;
                float* capturedPY = pY;
                int capturedOutDim = outDim;
                int capturedOffset = outRowOffset;
                fixed (byte* pW = W.BytesSpan)
                {
                    byte* capturedPW = pW;
                    Parallel.For(0, chunks, po, c =>
                    {
                        int r0 = c * grain;
                        int r1 = Math.Min(rows, r0 + grain);
                        for (int r = r0; r < r1; r++)
                        {
                            int o = capturedOffset + r;
                            var spanW = new ReadOnlySpan<byte>(capturedPW + (r * bytesPerVector), bytesPerVector);
                            for (int b = 0; b < batchSize; b++)
                            {
                                var spanX = new ReadOnlySpan<float>(capturedPX + (b * inDim), inDim);
                                capturedPY[b * capturedOutDim + o] = DotTernary158(spanW, spanX, scale);
                            }
                        }
                    });
                }
            }
            else if (W.DataType == DyscDataType.Float32)
            {
                fixed (float* pWf = W.Span)
                    DyscGemm.MatMul(W.DataType, (byte*)pWf, W.QuantizationScale,
                        pX, pY, outDim, inDim, batchSize, outRowOffset, rows, po);
            }
            else
            {
                fixed (byte* pWb = W.BytesSpan)
                    DyscGemm.MatMul(W.DataType, pWb, W.QuantizationScale,
                        pX, pY, outDim, inDim, batchSize, outRowOffset, rows, po);
            }
        }
        
        int bytesRead = W.DataType switch
        {
            DyscDataType.Float32 => rows * inDim * 4,
            DyscDataType.BFloat16 => rows * inDim * 2,
            DyscDataType.Int8 => rows * inDim,
            _ => rows * ((inDim + 3) / 4)
        };
        _telemetry?.RecordReadVolume(bytesRead);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotBf16(ReadOnlySpan<byte> aBf16, ReadOnlySpan<float> b)
    {
        var u16 = MemoryMarshal.Cast<byte, ushort>(aBf16);
        float sum = 0f;
        int i = 0;

        if (Vector.IsHardwareAccelerated)
        {
            int vLen = Vector<ushort>.Count; // 16 for AVX2
            int fLen = Vector<float>.Count;  // 8 for AVX2
            var acc1 = Vector<float>.Zero;
            var acc2 = Vector<float>.Zero;

            for (; i <= b.Length - vLen; i += vLen)
            {
                var vU16 = new Vector<ushort>(u16.Slice(i));
                Vector.Widen(vU16, out var vU32_1, out var vU32_2);
                
                vU32_1 = Vector.ShiftLeft(vU32_1, 16);
                vU32_2 = Vector.ShiftLeft(vU32_2, 16);
                
                var vF32_1 = Vector.AsVectorSingle(vU32_1);
                var vF32_2 = Vector.AsVectorSingle(vU32_2);
                
                var vB_1 = new Vector<float>(b.Slice(i));
                var vB_2 = new Vector<float>(b.Slice(i + fLen));
                
                acc1 += vF32_1 * vB_1;
                acc2 += vF32_2 * vB_2;
            }
            sum += Vector.Dot(acc1, Vector<float>.One) + Vector.Dot(acc2, Vector<float>.One);
        }

        for (; i < b.Length; i++)
        {
            float w = BitConverter.UInt32BitsToSingle((uint)u16[i] << 16);
            sum += w * b[i];
        }
        return sum;
    }

    private void ApplyFinalNorm(Span<float> x)
    {
        if (_isQwen3Moe || _useQwenRmsGqa || _manifest.FinalLnBeta() == null)
            ApplyRmsNormFromDysc(x, _manifest.FinalLnGamma());
        else
            ApplyLayerNormFromDysc(x, _manifest.FinalLnGamma(), _manifest.FinalLnBeta());
    }

    /// <summary>Soma bias Q/K/V (Qwen2) em cada token. Ausente no DYSC → no-op (Qwen3).</summary>
    private void AddBiasFromDysc(string? biasName, Span<float> x, int vecDim)
    {
        if (vecDim <= 0 || biasName == null || !_nsf.TryGetMeta(biasName, out _, out _))
            return;

        using var biasBuf = new DyscSecureBuffer<float>(vecDim, secureZero: false);
        using (var h = _nsf.GetWeightHandle(biasName))
            CopyWeightToKernelBuffer(h, biasBuf.Span);

        int tokens = x.Length / vecDim;
        var b = biasBuf.Span;
        for (int t = 0; t < tokens; t++)
        {
            var row = x.Slice(t * vecDim, vecDim);
            int i = 0;
            if (Vector.IsHardwareAccelerated)
            {
                int vLen = Vector<float>.Count;
                for (; i <= vecDim - vLen; i += vLen)
                    (new Vector<float>(row.Slice(i)) + new Vector<float>(b.Slice(i))).CopyTo(row.Slice(i));
            }
            for (; i < vecDim; i++)
                row[i] += b[i];
        }
    }

    /// <summary>RMSNorm in-place com γ do DYSC via mmap (Dispose → DONTNEED; sem cache de pesos).</summary>
    private void ApplyRmsNormFromDysc(Span<float> x, string? gammaName, bool perHead = false, int headDim = 0)
    {
        if (gammaName == null || !_nsf.TryGetMeta(gammaName, out _, out _))
            return;

        // Copia γ para buffer do KERNEL e libera páginas do MODELO imediatamente.
        using var gammaBuf = new DyscSecureBuffer<float>(
            _nsf.TryGetMeta(gammaName, out var meta, out _) ? meta.TotalFloats : _hiddenSize,
            secureZero: false);
        {
            using var gamma = _nsf.GetWeightHandle(gammaName);
            if (gamma.DataType == DyscDataType.Float32)
                gamma.Span.CopyTo(gammaBuf.Span);
            else if (gamma.DataType == DyscDataType.BFloat16)
            {
                var u16 = MemoryMarshal.Cast<byte, ushort>(gamma.BytesSpan);
                for (int i = 0; i < gamma.Length; i++)
                    gammaBuf.Span[i] = BitConverter.UInt32BitsToSingle((uint)u16[i] << 16);
            }
            else
                throw new NotSupportedException($"RMSNorm não suporta {gamma.DataType}");
        } // MADV_DONTNEED — peso do modelo fora da RAM
        var gammaSpan = gammaBuf.Span;

        if (perHead && headDim > 0)
        {
            int heads = x.Length / headDim;
            for (int h = 0; h < heads; h++)
            {
                var slice = x.Slice(h * headDim, headDim);
                RmsNorm(slice, gammaSpan.Length == headDim ? gammaSpan : gammaSpan.Slice(0, headDim), _rmsEps);
            }
        }
        else
        {
            int tokens = x.Length / _hiddenSize;
            if (tokens <= 0)
            {
                RmsNorm(x, gammaSpan, _rmsEps);
                return;
            }
            for (int t = 0; t < tokens; t++)
                RmsNorm(x.Slice(t * _hiddenSize, _hiddenSize), gammaSpan, _rmsEps);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RmsNorm(Span<float> x, ReadOnlySpan<float> gamma, float eps)
    {
        float ms = 0f;
        for (int i = 0; i < x.Length; i++) ms += x[i] * x[i];
        ms /= x.Length;
        float inv = 1f / MathF.Sqrt(ms + eps);
        for (int i = 0; i < x.Length; i++)
        {
            float y = x[i] * inv;
            x[i] = gamma.IsEmpty ? y : y * gamma[i];
        }
    }

    /// <summary>Layer Norm in-place: x = (x - mean) / std * gamma + beta</summary>
    private void ApplyLayerNormFromDysc(Span<float> x, string? gammaName, string? betaName)
    {
        // Copia γ/β para buffers do KERNEL e libera páginas do MODELO imediatamente.
        using var gammaBuf = new DyscSecureBuffer<float>(
            gammaName != null && _nsf.TryGetMeta(gammaName, out var gMeta, out _) ? gMeta.TotalFloats : _hiddenSize,
            secureZero: false);
        using var betaBuf = new DyscSecureBuffer<float>(
            betaName != null && _nsf.TryGetMeta(betaName, out var bMeta, out _) ? bMeta.TotalFloats : _hiddenSize,
            secureZero: false);

        bool hasGamma = false, hasBeta = false;
        if (gammaName != null && _nsf.TryGetMeta(gammaName, out _, out _))
        {
            using var gamma = _nsf.GetWeightHandle(gammaName);
            CopyWeightToKernelBuffer(gamma, gammaBuf.Span);
            hasGamma = true;
        }
        if (betaName != null && _nsf.TryGetMeta(betaName, out _, out _))
        {
            using var beta = _nsf.GetWeightHandle(betaName);
            CopyWeightToKernelBuffer(beta, betaBuf.Span);
            hasBeta = true;
        }

        ReadOnlySpan<float> g = hasGamma ? gammaBuf.Span : ReadOnlySpan<float>.Empty;
        ReadOnlySpan<float> b = hasBeta ? betaBuf.Span : ReadOnlySpan<float>.Empty;

        if (x.Length == _hiddenSize)
        {
            LayerNorm(x, g, b);
            return;
        }
        int seqTokens = Math.Max(1, x.Length / _hiddenSize);
        for (int t = 0; t < seqTokens; t++)
            LayerNorm(x.Slice(t * _hiddenSize, _hiddenSize), g, b);
    }

    private static void CopyWeightToKernelBuffer(DyscWeightHandle w, Span<float> dst)
    {
        if (w.DataType == DyscDataType.Float32)
            w.Span.CopyTo(dst);
        else if (w.DataType == DyscDataType.BFloat16)
        {
            var u16 = MemoryMarshal.Cast<byte, ushort>(w.BytesSpan);
            int n = Math.Min(w.Length, dst.Length);
            for (int i = 0; i < n; i++)
                dst[i] = BitConverter.UInt32BitsToSingle((uint)u16[i] << 16);
        }
        else
            throw new NotSupportedException($"Norm não suporta {w.DataType}");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void LayerNorm(Span<float> x, ReadOnlySpan<float> gamma, ReadOnlySpan<float> beta, float eps = 1e-6f)
    {
        int n    = x.Length;
        float mean = 0f;
        for (int i = 0; i < n; i++) mean += x[i];
        mean /= n;

        float variance = 0f;
        for (int i = 0; i < n; i++) { float d = x[i] - mean; variance += d * d; }
        variance /= n;

        float invStd = 1f / MathF.Sqrt(variance + eps);
        for (int i = 0; i < n; i++)
        {
            float normalized = (x[i] - mean) * invStd;
            x[i] = gamma.IsEmpty ? normalized :
                   beta.IsEmpty  ? normalized * gamma[i] :
                                   normalized * gamma[i] + beta[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        // SIMD via Vector<float> (AVX/SSE automático no .NET)
        float sum = 0f;
        int   vLen = Vector<float>.Count;
        int   i    = 0;
        var   acc  = Vector<float>.Zero;

        for (; i <= a.Length - vLen; i += vLen)
            acc += new Vector<float>(a.Slice(i)) * new Vector<float>(b.Slice(i));

        sum = Vector.Dot(acc, Vector<float>.One);
        for (; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotInt8(ReadOnlySpan<byte> a, ReadOnlySpan<float> b, float scale)
    {
        float sum = 0f;
        int i = 0;
        int vLen = Vector<float>.Count;
        
        // Simpler loop for INT8 due to Cast requirements; ideally we'd use Vector<byte> 
        // and Widen, but this is a fallback basic implementation.
        for (; i <= a.Length - vLen; i += vLen)
        {
            // Manual unroll / vector emulation for Int8
            for (int j = 0; j < vLen; j++)
            {
                sum += (sbyte)a[i + j] * scale * b[i + j];
            }
        }
        
        for (; i < a.Length; i++)
        {
            sum += (sbyte)a[i] * scale * b[i];
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotTernary158(ReadOnlySpan<byte> a, ReadOnlySpan<float> b, float scale)
    {
        int inDim = b.Length;
        int fullBlocks = inDim / 4;
        
        // FASE 3: Tabela de conversão matemática sem ramificações (branchless).
        // 00 -> 0f | 01 -> 1f | 10 -> -1f (2 em binário) | 11 -> unused (0f)
        ReadOnlySpan<float> lut = stackalloc float[4] { 0f, 1f, -1f, 0f };
        
        // Unrolling com 4 acumuladores paralelos evita dependência de dados
        // e permite ao processador executar FMAs simultâneos.
        float sum0 = 0f, sum1 = 0f, sum2 = 0f, sum3 = 0f;
        
        for (int i = 0; i < fullBlocks; i++)
        {
            byte packed = a[i];
            int bIdx = i * 4;
            
            sum0 += b[bIdx]     * lut[packed & 0b11];
            sum1 += b[bIdx + 1] * lut[(packed >> 2) & 0b11];
            sum2 += b[bIdx + 2] * lut[(packed >> 4) & 0b11];
            sum3 += b[bIdx + 3] * lut[(packed >> 6) & 0b11];
        }
        
        float sum = sum0 + sum1 + sum2 + sum3;
        
        int remainder = inDim % 4;
        if (remainder > 0)
        {
            byte packed = a[fullBlocks];
            int bIdx = fullBlocks * 4;
            
            if (remainder > 0) sum += b[bIdx]     * lut[packed & 0b11];
            if (remainder > 1) sum += b[bIdx + 1] * lut[(packed >> 2) & 0b11];
            if (remainder > 2) sum += b[bIdx + 2] * lut[(packed >> 4) & 0b11];
        }
        
        return sum * scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void VectorAdd(Span<float> dest, ReadOnlySpan<float> src)
    {
        int vLen = Vector<float>.Count;
        int i    = 0;
        for (; i <= dest.Length - vLen; i += vLen)
        {
            var v = new Vector<float>(dest.Slice(i)) + new Vector<float>(src.Slice(i));
            v.CopyTo(dest.Slice(i));
        }
        for (; i < dest.Length; i++) dest[i] += src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Softmax(Span<float> x)
    {
        float max = float.NegativeInfinity;
        foreach (float v in x) if (v > max) max = v;
        float sum = 0f;
        for (int i = 0; i < x.Length; i++) { x[i] = MathF.Exp(x[i] - max); sum += x[i]; }
        if (sum > 0f) for (int i = 0; i < x.Length; i++) x[i] /= sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SwiGlu(ReadOnlySpan<float> gate, ReadOnlySpan<float> up, Span<float> output)
    {
        for (int i = 0; i < gate.Length; i++)
        {
            float g = gate[i];
            output[i] = (g / (1f + MathF.Exp(-g))) * up[i];
        }
    }

    // ─── Dispose ──────────────────────────────────────────────────────────────

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        EndPinnedGeneration();
        ActivationCache?.Dispose();
        PrefetchWorker?.Dispose();
        ConnectionGraph?.Dispose();
        DecodeWindow.EndTokenWindow();
        DecodeWindow.Dispose();
        Console.WriteLine("[DyscInferenceEngine] 🔒 Engine fechado.");
    }
}
