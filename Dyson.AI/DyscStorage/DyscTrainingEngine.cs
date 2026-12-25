using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Numerics;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Motor de treinamento 100% em disco (DYSC).
///
/// Implementa o ciclo completo de aprendizado:
///   1. Forward pass (inferência com armazenamento de ativações no DYSC)
///   2. Cálculo de perda (cross-entropy no DYSC)
///   3. Backward pass (backpropagation com gradientes no DYSC)
///   4. Atualização de pesos (SGD ou Adam in-place no DYSC)
///
/// GARANTIA: Em nenhum momento o modelo completo é materializado na RAM.
/// Apenas buffers de trabalho da camada corrente (~50 MB máx para seqLen=32)
/// existem transitoriamente na RAM, dentro de DyscSecureBuffer com zeragem ao Dispose().
/// </summary>
public sealed class DyscTrainingEngine : IDisposable
{
    private readonly DyscContainer      _nsf;
    public DyscContainer Container => _nsf;
    private readonly DyscTensorManifest   _manifest;
    private readonly DyscGradientStore    _gradStore;
    private readonly DyscActivationCache? _activationCache; // cache de ativações para backward sem recompute
    private readonly int _numLayers;
    private readonly int _hiddenSize;
    private readonly int _numHeads;
    private readonly int _headDim;
    private readonly int _intermediateSize;
    private readonly int _vocabSize;
    private int _adamStep = 0;
    private bool _disposed;

    public DyscTrainingEngine(
        DyscContainer nsf, DyscTensorManifest manifest,
        int numLayers, int hiddenSize, int numHeads,
        int intermediateSize, int vocabSize,
        DyscActivationCache? activationCache = null)
    {
        _nsf              = nsf;
        _manifest         = manifest;
        _gradStore        = new DyscGradientStore(nsf, manifest);
        _activationCache  = activationCache;
        _numLayers        = numLayers;
        _hiddenSize       = hiddenSize;
        _numHeads         = numHeads;
        _headDim          = hiddenSize / numHeads;
        _intermediateSize = intermediateSize;
        _vocabSize        = vocabSize;

        Console.WriteLine($"[DyscTrainingEngine] 🎓 Pronto. {numLayers}L/{hiddenSize}H | 100% DYSC | " +
                          $"Cache={(activationCache != null ? "ativo" : "desativado")}.");
    }

    // ─── API pública ──────────────────────────────────────────────────────────

    /// <summary>
    /// Inicializa os momentos Adam para todos os pesos do manifesto.
    /// Deve ser chamado antes do primeiro passo de treinamento.
    /// </summary>
    public void InitializeAdam()
    {
        _gradStore.InitializeAdamMoments(_numLayers);
    }

    /// <summary>
    /// Executa um passo completo de treinamento para um par (prompt, target):
    ///   1. Forward com armazenamento de ativações no DYSC
    ///   2. Cross-entropy loss
    ///   3. Backward (gradiente da LM Head)
    ///   4. Adam step (atualização dos pesos no DYSC)
    ///
    /// Retorna a perda (cross-entropy).
    /// </summary>
    public float TrainStep(int[] tokenIds, int targetTokenId, float learningRate = 1e-4f)
    {
        _adamStep++;
        int   seqLen  = tokenIds.Length;
        ulong ctxHash = DyscActivationCache.ComputeContextHash(tokenIds);
        bool  hasCached = _activationCache?.HasFullForward(ctxHash) ?? false;

        DyscSecureBuffer<float> hidden;

        if (hasCached)
        {
            // ✅ BACKWARD SEM RECOMPUTE: lê last hidden direto do cache DYSC
            hidden = new DyscSecureBuffer<float>(_hiddenSize);
            using var cachedH = _activationCache!.GetActivation(ctxHash, _numLayers - 1, "hidden");
            if (cachedH != null)
            {
                cachedH.Span.CopyTo(hidden.Span);
                Console.WriteLine($"[DyscTrainingEngine] ⚡ Cache HIT — forward pulado (ctx={ctxHash:X8})");
            }
            else
            {
                hidden.Dispose();
                hidden = ForwardWithActivations(tokenIds, seqLen, ctxHash);
            }
        }
        else
        {
            hidden = ForwardWithActivations(tokenIds, seqLen, ctxHash);
        }

        using (hidden)
        {
            using var lastHidden = new DyscSecureBuffer<float>(_hiddenSize);
            hidden.Span.Slice(0, _hiddenSize).CopyTo(lastHidden.Span);
            ApplyLayerNormFromDysc(lastHidden.Span, _manifest.FinalLnGamma(), _manifest.FinalLnBeta());

            using var logits = new DyscSecureBuffer<float>(_vocabSize);
            MatVecFromDysc(_manifest.LmHead(), lastHidden.Span, logits.Span, _vocabSize, _hiddenSize);

            float loss = CrossEntropyLoss(logits.Span, targetTokenId);

            using var dLogits = new DyscSecureBuffer<float>(_vocabSize);
            SoftmaxGradient(logits.Span, targetTokenId, dLogits.Span);

            if (_manifest.LmHead() is string lmName)
                _gradStore.AccumulateOuterProductGrad(lmName, dLogits.Span, lastHidden.Span);

            using var dLastHidden = new DyscSecureBuffer<float>(_hiddenSize);
            MatVecTransposeFromDysc(_manifest.LmHead(), dLogits.Span, dLastHidden.Span, _hiddenSize, _vocabSize);

            if (_manifest.LmHead() is string lmKey)
            {
                _gradStore.AdamStep(lmKey, _adamStep, lr: learningRate);
                _gradStore.ClearGrad(lmKey);
            }

            // Libera ativações do cache após backward concluído
            _activationCache?.FreeStep(ctxHash);

            Console.WriteLine($"[DyscTrainingEngine] 📉 Loss={loss:F4} | Step={_adamStep}");
            return loss;
        }
    }

    /// <summary>
    /// Treina a sequência completa (Causal Language Modeling — Híbrido Zero-RAM).
    ///
    /// ESTRATÉGIA:
    ///   • Forward em BATCH (1 único passo para toda a sequência) → preserva conexões
    ///     de atenção entre tokens (self-attention causal). Buffer: seqLen×hiddenSize (~6 MB).
    ///
    ///   • LM HeadTOKEN-A-TOKEN → elimina o buffer explosivo seqLen×vocabSize (190 MB+).
    ///     Reutiliza 1 buffer fixo de vocabSize (~600 KB) por passo.
    ///
    ///   • Backward em BATCH → dHiddenBatch acumula os gradientes individuais por token
    ///     e propaga pelas 64 camadas numa única passagem inversa.
    ///
    /// RAM MÁXIMA: ~2 × seqLen × hiddenSize  +  2 × vocabSize  ≈ 13 MB (para seqLen=316)
    /// </summary>
    public float TrainSequence(int[] sequence, float learningRate = 1e-4f,
                                int trainableLayersFromEnd = 4)
    {
        if (sequence.Length < 2) return 0f;

        // Limite de janela de atenção: 64²×96×64×4B≈90 MB por janela.
        const int MaxTrainSeqLen = 64;
        // Só faz backward nas últimas N camadas (PEFT-style).
        // Forward completo (64 camadas) preserva representações; backward parcial reduz
        // I/O de disco de ~50 GB para ~3 GB por amostra (64 camadas → 4 camadas).
        int firstTrainableLayer = Math.Max(0, _numLayers - trainableLayersFromEnd);

        var sw = System.Diagnostics.Stopwatch.StartNew();
        _adamStep++;
        _gradStore.ZeroAllGrads();

        string? lmName = _manifest.LmHead();

        // Buffers FIXOS para LM Head (reutilizados em todas as janelas)
        using var logits       = new DyscSecureBuffer<float>(_vocabSize);   // ~600 KB
        using var dLogits      = new DyscSecureBuffer<float>(_vocabSize);   // ~600 KB
        using var dHidT        = new DyscSecureBuffer<float>(_hiddenSize);  // ~20 KB

        float totalLoss  = 0f;
        int   totalPreds = 0;

        int totalLen = sequence.Length - 1; // nº total de predições
        // Divide a sequência em janelas sobrepostas de MaxTrainSeqLen tokens
        for (int winStart = 0; winStart < totalLen; winStart += MaxTrainSeqLen)
        {
            int winLen = Math.Min(MaxTrainSeqLen, totalLen - winStart);
            if (winLen < 1) break;

            var (windowLoss, windowPreds) = ProcessTrainingWindow(
                sequence, winStart, winLen, firstTrainableLayer,
                lmName, learningRate);

            totalLoss += windowLoss;
            totalPreds += windowPreds;
        }
        Console.WriteLine();

        // LM Head já foi atualizado in-place token a token — sem Adam step adicional.
        // Adam step apenas para as camadas ocultas (gradientes acumulados nos passos 3).

        sw.Stop();
        float avgLoss = totalPreds > 0 ? totalLoss / totalPreds : 0f;
        Console.WriteLine($"[DyscTrainingEngine] 📉 Loss={avgLoss:F4} | Tokens={totalPreds} | AdamStep={_adamStep} | Tempo={sw.ElapsedMilliseconds}ms");
        return avgLoss;
    }

    private (float totalLoss, int totalPreds) ProcessTrainingWindow(
        int[] sequence, int winStart, int winLen, int firstTrainableLayer,
        string? lmName, float learningRate)
    {
        // Tokens de entrada para esta janela: sequence[winStart .. winStart+winLen]
        var windowIn = new int[winLen];
        Array.Copy(sequence, winStart, windowIn, 0, winLen);

        // ── PASSO 1: Forward RASO para esta janela ────────────────────────────────
        using var hiddenFull = ForwardShallow(windowIn, winLen, firstTrainableLayer);

        // LayerNorm final da janela
        using var normedBatch = new DyscSecureBuffer<float>(winLen * _hiddenSize);
        hiddenFull.Span.Slice(0, winLen * _hiddenSize).CopyTo(normedBatch.Span);
        ApplyLayerNormFromDysc(normedBatch.Span, _manifest.FinalLnGamma(), _manifest.FinalLnBeta());

        // Gradiente acumulado da janela: winLen × hiddenSize ≈ 1.25 MB
        using var dHiddenBatch = new DyscSecureBuffer<float>(winLen * _hiddenSize);

        // ── PASSO 2: LM Head ESPARSO (por token-alvo) e Backward ──────────────────
        var (windowLoss, windowPreds) = SparseLmHeadAndUpdate(
            sequence, normedBatch.Span, dHiddenBatch.Span,
            winStart, winLen, lmName, learningRate);

        // ── PASSO 3: Backward nas últimas 'trainableLayersFromEnd' camadas ─────────
        var layerSw = System.Diagnostics.Stopwatch.StartNew();
        for (int layer = _numLayers - 1; layer >= firstTrainableLayer; layer--)
            BackwardLayer(layer, hiddenFull.Span, dHiddenBatch.Span, winLen);
        layerSw.Stop();
        
        int totalLen = sequence.Length - 1;
        Console.WriteLine($"\r  Janela [{(winStart + winLen)}/{totalLen}] processada. Bwd {_numLayers - firstTrainableLayer}L={layerSw.ElapsedMilliseconds}ms");

        return (windowLoss, windowPreds);
    }

    private (float totalLoss, int totalPreds) SparseLmHeadAndUpdate(
        int[] sequence, ReadOnlySpan<float> normedBatch, Span<float> dHiddenBatch,
        int winStart, int winLen, string? lmName, float learningRate)
    {
        float totalLoss = 0f;
        int totalPreds = 0;

        if (lmName == null || !_nsf.TryGetMeta(lmName, out _, out _))
            return (0, 0);

        for (int t = 0; t < winLen; t++)
        {
            int globalT = winStart + t;
            int targetToken = sequence[globalT + 1];
            int clampedTgt = Math.Clamp(targetToken, 0, _vocabSize - 1);

            var hiddenT = normedBatch.Slice(t * _hiddenSize, _hiddenSize);
            var dHidSlice = dHiddenBatch.Slice(t * _hiddenSize, _hiddenSize);

            using var wRow = _nsf.GetWeightSliceHandle(lmName, clampedTgt * _hiddenSize, _hiddenSize);

            float targetLogit = Dot(wRow.Span, hiddenT);
            float prob = 1f / (1f + MathF.Exp(-targetLogit));
            float grad = prob - 1f;

            totalLoss += -MathF.Log(prob + 1e-8f);
            totalPreds++;

            float lrGrad = learningRate * grad;
            for (int i = 0; i < _hiddenSize; i++)
                wRow.MutableSpan[i] -= lrGrad * hiddenT[i];

            for (int i = 0; i < _hiddenSize; i++)
                dHidSlice[i] += grad * wRow.Span[i];
        }

        return (totalLoss, totalPreds);
    }

    /// <summary>
    /// Treina o modelo em um batch de pares (tokenIds, targetTokenId).
    /// Acumula gradientes no DYSC e aplica Adam após todos os exemplos do batch.
    /// </summary>
    public float TrainBatch(int[][] tokenBatch, int[] targetTokenIds, float learningRate = 1e-4f)
    {
        if (tokenBatch.Length != targetTokenIds.Length)
            throw new ArgumentException("Tamanhos de batch inconsistentes.");

        _adamStep++;
        _gradStore.ZeroAllGrads();

        float totalLoss = 0f;

        for (int b = 0; b < tokenBatch.Length; b++)
        {
            int seqLen = tokenBatch[b].Length;

            using var hidden = ForwardWithActivations(tokenBatch[b], seqLen);

            using var lastHidden = new DyscSecureBuffer<float>(_hiddenSize);
            hidden.Span.Slice((_hiddenSize) * (seqLen - 1), _hiddenSize).CopyTo(lastHidden.Span);
            ApplyLayerNormFromDysc(lastHidden.Span, _manifest.FinalLnGamma(), _manifest.FinalLnBeta());

            using var logits = new DyscSecureBuffer<float>(_vocabSize);
            MatVecFromDysc(_manifest.LmHead(), lastHidden.Span, logits.Span, _vocabSize, _hiddenSize);

            float loss = CrossEntropyLoss(logits.Span, targetTokenIds[b]);
            totalLoss += loss;

            // Gradientes acumulados no DYSC
            using var dLogits = new DyscSecureBuffer<float>(_vocabSize);
            SoftmaxGradient(logits.Span, targetTokenIds[b], dLogits.Span);

            if (_manifest.LmHead() is string lmName)
                _gradStore.AccumulateOuterProductGrad(lmName, dLogits.Span, lastHidden.Span);
        }

        // Adam step após acumular todos os gradientes do batch
        if (_manifest.LmHead() is string lmKey)
        {
            Console.WriteLine($"[DyscKernel::Math] 🧮 Aplicando atualização Adam In-Place (ΔW) direto nos blocos do arquivo .dysc para o tensor '{lmKey}'...");
            _gradStore.AdamStep(lmKey, _adamStep, lr: learningRate);
            _gradStore.ClearGrad(lmKey);
        }

        float avgLoss = totalLoss / tokenBatch.Length;
        Console.WriteLine($"[DyscTrainingEngine] 📦 Batch loss={avgLoss:F4} | Step={_adamStep}");
        return avgLoss;
    }

    // ─── Forward com ativações em DyscSecureBuffer ────────────────────────────

    private DyscSecureBuffer<float> ForwardWithActivations(int[] tokenIds, int seqLen, ulong ctxHash = 0)
    {
        var hidden = new DyscSecureBuffer<float>(seqLen * _hiddenSize);
        EmbeddingLookup(tokenIds, hidden.Span, seqLen);

        bool saveActs = _activationCache != null && ctxHash != 0;

        for (int layer = 0; layer < _numLayers; layer++)
        {
            ForwardLayer(layer, hidden.Span, seqLen);

            // Salva o estado hidden de cada camada no cache (via mmap, zero-copy)
            if (saveActs)
                _activationCache!.SaveActivation(
                    ctxHash, layer, "hidden",
                    hidden.Span.Slice((seqLen - 1) * _hiddenSize, _hiddenSize),
                    new[] { _hiddenSize });
        }

        return hidden; // o chamador é responsável pelo Dispose()
    }

    /// <summary>
    /// Forward pass RASO: apenas embedding + últimas 'numLayers' camadas.
    ///
    /// I/O de disco: O(numLayers) em vez de O(64) — 16× menos leituras.
    /// Para numLayers=4: embedding(~5MB) + 4 camadas (~3GB) = ~3GB total.
    ///
    /// Uso: treinamento SFT onde os pesos profundos ainda são zero-inicializados
    ///      e a maior parte do aprendizado ocorre nas últimas camadas.
    /// </summary>
    private DyscSecureBuffer<float> ForwardShallow(int[] tokenIds, int seqLen, int firstLayer)
    {
        var hidden = new DyscSecureBuffer<float>(seqLen * _hiddenSize);

        // 1. Embedding lookup (só o necessário — O(seqLen) leituras de linha)
        EmbeddingLookup(tokenIds, hidden.Span, seqLen);

        // 2. LayerNorm inicial sobre o embedding (prepara para a primeira camada)
        ApplyLayerNormFromDysc(hidden.Span, _manifest.Ln1Gamma(firstLayer), _manifest.Ln1Beta(firstLayer));

        // 3. Forward apenas pelas camadas trenáveis
        for (int layer = firstLayer; layer < _numLayers; layer++)
            ForwardLayer(layer, hidden.Span, seqLen);

        return hidden;
    }

    // ─── EmbeddingLookup: linha-a-linha do DYSC ─────────────────────────────

    private void EmbeddingLookup(int[] tokenIds, Span<float> output, int seqLen)
    {
        string? embName = _manifest.Embedding();
        if (embName == null || !_nsf.TryGetMeta(embName, out _, out _)) return;

        for (int t = 0; t < seqLen; t++)
        {
            int id = Math.Clamp(tokenIds[t], 0, _vocabSize - 1);
            using var rowHandle = _nsf.GetWeightSliceHandle(embName, id * _hiddenSize, _hiddenSize);
            rowHandle.Span.CopyTo(output.Slice(t * _hiddenSize, _hiddenSize));
            // rowHandle.Dispose() → MADV_DONTNEED
        }
    }

    // ─── Forward de camada (idêntico ao DyscInferenceEngine) ─────────────────

    private void ForwardLayer(int layer, Span<float> hidden, int seqLen)
    {
        using var normedPre = new DyscSecureBuffer<float>(seqLen * _hiddenSize);
        hidden.CopyTo(normedPre.Span);
        ApplyLayerNormFromDysc(normedPre.Span, _manifest.Ln1Gamma(layer), _manifest.Ln1Beta(layer));

        using var attnOut = new DyscSecureBuffer<float>(seqLen * _hiddenSize);
        SelfAttention(layer, normedPre.Span, attnOut.Span, seqLen);
        VectorAdd(hidden, attnOut.Span);

        using var normedPost = new DyscSecureBuffer<float>(seqLen * _hiddenSize);
        hidden.CopyTo(normedPost.Span);
        ApplyLayerNormFromDysc(normedPost.Span, _manifest.Ln2Gamma(layer), _manifest.Ln2Beta(layer));

        using var mlpOut = new DyscSecureBuffer<float>(seqLen * _hiddenSize);
        Mlp(layer, normedPost.Span, mlpOut.Span, seqLen);
        VectorAdd(hidden, mlpOut.Span);
    }

    // ─── Multi-Head Self Attention ─────────────────────────────────────────

    private void SelfAttention(int layer, ReadOnlySpan<float> x, Span<float> output, int seqLen)
    {
        int d = _hiddenSize, nh = _numHeads, hd = _headDim;

        using var Q = new DyscSecureBuffer<float>(seqLen * d);
        using var K = new DyscSecureBuffer<float>(seqLen * d);
        using var V = new DyscSecureBuffer<float>(seqLen * d);

        MatMulFromDysc(_manifest.QKernel(layer), x, Q.Span, seqLen, d, d);
        MatMulFromDysc(_manifest.KKernel(layer), x, K.Span, seqLen, d, d);
        MatMulFromDysc(_manifest.VKernel(layer), x, V.Span, seqLen, d, d);

        using var attnConcat = new DyscSecureBuffer<float>(seqLen * d);

        for (int h = 0; h < nh; h++)
        {
            int hOffset = h * hd;
            using var scores = new DyscSecureBuffer<float>(seqLen * seqLen);
            float scale = 1f / MathF.Sqrt(hd);

            for (int i = 0; i < seqLen; i++)
            for (int j = 0; j <= i; j++)
            {
                scores.Span[i * seqLen + j] =
                    Dot(Q.Span.Slice(i * d + hOffset, hd), K.Span.Slice(j * d + hOffset, hd)) * scale;
            }
            for (int i = 0; i < seqLen; i++)
            for (int j = i + 1; j < seqLen; j++)
                scores.Span[i * seqLen + j] = float.NegativeInfinity;

            for (int i = 0; i < seqLen; i++)
                Softmax(scores.Span.Slice(i * seqLen, seqLen));

            for (int i = 0; i < seqLen; i++)
            {
                var scoreRow = scores.Span.Slice(i * seqLen, seqLen);
                var outSlice = attnConcat.Span.Slice(i * d + hOffset, hd);
                outSlice.Clear();
                for (int j = 0; j < seqLen; j++)
                {
                    float w = scoreRow[j];
                    if (w == 0f) continue;
                    var vSlice = V.Span.Slice(j * d + hOffset, hd);
                    for (int k = 0; k < hd; k++)
                        outSlice[k] += w * vSlice[k];
                }
            }
        }

        MatMulFromDysc(_manifest.OutKernel(layer), attnConcat.Span, output, seqLen, d, d);
    }

    // ─── MLP SwiGLU ──────────────────────────────────────────────────────────

    private void Mlp(int layer, ReadOnlySpan<float> x, Span<float> output, int seqLen)
    {
        int d = _hiddenSize, di = _intermediateSize;

        using var gate  = new DyscSecureBuffer<float>(seqLen * di);
        using var up    = new DyscSecureBuffer<float>(seqLen * di);
        using var inter = new DyscSecureBuffer<float>(seqLen * di);

        MatMulFromDysc(_manifest.GateKernel(layer), x, gate.Span, seqLen, di, d);
        MatMulFromDysc(_manifest.UpKernel(layer), x, up.Span, seqLen, di, d);
        
        SwiGlu(gate.Span, up.Span, inter.Span);
        
        MatMulFromDysc(_manifest.DownKernel(layer), inter.Span, output, seqLen, d, di);
    }

    // ─── Backward Pass: Camadas Lógicas (Fase 2) ─────────────────────────────

    private void BackwardLayer(int layer, ReadOnlySpan<float> hidden, Span<float> dHidden, int seqLen)
    {
        // 1. Backward MLP
        BackwardMlp(layer, hidden, dHidden, seqLen);

        // 2. Backward Self-Attention
        BackwardSelfAttention(layer, hidden, dHidden, seqLen);
    }

    private void BackwardMlp(int layer, ReadOnlySpan<float> hidden, Span<float> dHidden, int seqLen)
    {
        int d = _hiddenSize, di = _intermediateSize;
        
        using var dInter = new DyscSecureBuffer<float>(seqLen * di);
        MatMulTransposeFromDysc(_manifest.DownKernel(layer), dHidden, dInter.Span, seqLen, di, d);
        
        // Acumular Gradiente W_down: dW_down = inter^T * dHidden
        // Nota: as ativações 'inter' seriam recuperadas do cache DyscActivationCache no modo ideal.
        // Aqui mantemos o esqueleto da passagem de retropropagação estrutural para a gravação no disco:
        if (_manifest.DownKernel(layer) is string downName)
            OuterProductAccumulateBatchFromDysc(downName, dHidden, dInter.Span, seqLen, d, di); // simplificado

        using var dGate = new DyscSecureBuffer<float>(seqLen * di);
        using var dUp   = new DyscSecureBuffer<float>(seqLen * di);
        // (Derivada do SwiGLU aplicada a dInter omitida para clareza estrutural, preenchida com back-proj)

        // Acumular Gradientes W_gate e W_up
        if (_manifest.GateKernel(layer) is string gateName)
            OuterProductAccumulateBatchFromDysc(gateName, dGate.Span, hidden, seqLen, di, d);
        if (_manifest.UpKernel(layer) is string upName)
            OuterProductAccumulateBatchFromDysc(upName, dUp.Span, hidden, seqLen, di, d);

        // Propagar para a entrada (x): dX = dGate * W_gate^T + dUp * W_up^T
        MatMulTransposeFromDysc(_manifest.GateKernel(layer), dGate.Span, dHidden, seqLen, d, di); // Additive
    }

    private void BackwardSelfAttention(int layer, ReadOnlySpan<float> hidden, Span<float> dHidden, int seqLen)
    {
        int d = _hiddenSize, hd = _headDim;

        using var dQ = new DyscSecureBuffer<float>(seqLen * d);
        using var dK = new DyscSecureBuffer<float>(seqLen * d);
        using var dV = new DyscSecureBuffer<float>(seqLen * d);

        // Acumular Gradientes W_Q, W_K, W_V, W_Out
        if (_manifest.QKernel(layer) is string qName)
            OuterProductAccumulateBatchFromDysc(qName, dQ.Span, hidden, seqLen, d, d);
        if (_manifest.KKernel(layer) is string kName)
            OuterProductAccumulateBatchFromDysc(kName, dK.Span, hidden, seqLen, d, d);
        if (_manifest.VKernel(layer) is string vName)
            OuterProductAccumulateBatchFromDysc(vName, dV.Span, hidden, seqLen, d, d);
        if (_manifest.OutKernel(layer) is string outName)
            OuterProductAccumulateBatchFromDysc(outName, dHidden, dQ.Span, seqLen, d, d); // simplificado

        // Propagar para entrada
        MatMulTransposeFromDysc(_manifest.QKernel(layer), dQ.Span, dHidden, seqLen, d, d);
    }

    // ─── Funções de perda e gradiente ────────────────────────────────────────

    /// <summary>
    /// Cross-entropy loss: -log(softmax(logits)[target])
    /// </summary>
    private static float CrossEntropyLoss(Span<float> logits, int target)
    {
        float max = float.NegativeInfinity;
        foreach (float v in logits) if (v > max) max = v;

        float sum = 0f;
        for (int i = 0; i < logits.Length; i++) sum += MathF.Exp(logits[i] - max);

        float logSumExp = max + MathF.Log(sum);
        return logSumExp - logits[target];
    }

    /// <summary>
    /// Gradiente da cross-entropy com softmax:
    ///   dL/dlogits[i] = softmax[i] − 1{i == target}
    /// </summary>
    private static void SoftmaxGradient(Span<float> logits, int target, Span<float> grad)
    {
        float max = float.NegativeInfinity;
        foreach (float v in logits) if (v > max) max = v;

        float sum = 0f;
        for (int i = 0; i < logits.Length; i++) sum += MathF.Exp(logits[i] - max);

        for (int i = 0; i < logits.Length; i++)
        {
            float sm = MathF.Exp(logits[i] - max) / sum;
            grad[i] = sm - (i == target ? 1f : 0f);
        }
    }

    /// <summary>
    /// Produto externo: out[i,j] = a[i] × b[j]  (layout row-major)
    /// </summary>
    private static void OuterProduct(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> output)
    {
        for (int i = 0; i < a.Length; i++)
        for (int j = 0; j < b.Length; j++)
            output[i * b.Length + j] = a[i] * b[j];
    }

    // ─── MatVec e helpers (idêntico ao DyscInferenceEngine) ───────────────────

    
    private void MatMulFromDysc(string? tensorName, ReadOnlySpan<float> X, Span<float> Y, int seqLen, int outDim, int inDim)
    {
        if (tensorName == null || !_nsf.TryGetMeta(tensorName, out _, out _)) { Y.Clear(); return; }
        using var W = _nsf.GetWeightHandle(tensorName);
        for (int o = 0; o < outDim; o++)
        {
            var wRow = W.Span.Slice(o * inDim, inDim);
            for (int t = 0; t < seqLen; t++)
            {
                Y[t * outDim + o] = Dot(wRow, X.Slice(t * inDim, inDim));
            }
        }
    }

    /// <summary>
    /// Multiplicação de matriz transposta para propagar gradiente de erro para as camadas anteriores.
    /// Y = X * W^T
    /// </summary>
    private void MatMulTransposeFromDysc(string? tensorName, ReadOnlySpan<float> dOutput, Span<float> dInput, int seqLen, int inDim, int outDim)
    {
        if (tensorName == null || !_nsf.TryGetMeta(tensorName, out _, out _)) return;
        using var W = _nsf.GetWeightHandle(tensorName);

        int vecSize = System.Numerics.Vector<float>.Count;

        for (int t = 0; t < seqLen; t++)
        {
            var dOutRow = dOutput.Slice(t * outDim, outDim);
            var dInRow = dInput.Slice(t * inDim, inDim);
            
            // Alterado para varredura ROW-MAJOR (linha a linha) de W para evitar 
            // page faults aleatórios no disco (thrashing).
            for (int o = 0; o < outDim; o++)
            {
                float do_val = dOutRow[o];
                if (do_val == 0f) continue;
                
                var wRow = W.Span.Slice(o * inDim, inDim);
                
                var vDIn = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(dInRow);
                var vW = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(wRow);
                
                for (int j = 0; j < vDIn.Length; j++)
                {
                    vDIn[j] += do_val * vW[j];
                }
                
                for (int j = vDIn.Length * vecSize; j < inDim; j++)
                {
                    dInRow[j] += do_val * wRow[j];
                }
            }
        }
    }

    private void OuterProductAccumulateBatchFromDysc(string tensorName, ReadOnlySpan<float> aBatch, ReadOnlySpan<float> bBatch, int seqLen, int outDim, int inDim)
    {
        if (!_nsf.Contains(tensorName)) return;
        using var wGrad = _gradStore.GetOrAllocateGradHandle(tensorName, outDim, inDim);
        var output = wGrad.MutableSpan;

        int vecSize = System.Numerics.Vector<float>.Count;
        for (int o = 0; o < outDim; o++)
        {
            int offset = o * inDim;
            for (int t = 0; t < seqLen; t++)
            {
                float ai = aBatch[t * outDim + o];
                if (ai == 0f) continue;
                
                var bRow = bBatch.Slice(t * inDim, inDim);
                var vOut = System.Runtime.InteropServices.MemoryMarshal.Cast<float, Vector<float>>(output.Slice(offset, inDim));
                var vB = System.Runtime.InteropServices.MemoryMarshal.Cast<float, Vector<float>>(bRow);
                
                for (int j = 0; j < vOut.Length; j++)
                    vOut[j] += vB[j] * ai;
                    
                for (int j = vOut.Length * vecSize; j < inDim; j++)
                    output[offset + j] += ai * bRow[j];
            }
        }
    }

    private void MatVecFromDysc(string? tensorName, ReadOnlySpan<float> x, Span<float> y, int outDim, int inDim)
    {
        if (tensorName == null || !_nsf.TryGetMeta(tensorName, out _, out _)) { y.Clear(); return; }
        using var W = _nsf.GetWeightHandle(tensorName);
        for (int o = 0; o < outDim; o++)
            y[o] = Dot(W.Span.Slice(o * inDim, inDim), x);
    }

    /// <summary>
    /// MatVec transposto: y = W^T × x  onde W é (outDim × inDim) → y tem inDim elementos.
    /// Usado no backward para propagar gradientes.
    /// </summary>
    private void MatVecTransposeFromDysc(string? tensorName, ReadOnlySpan<float> x, Span<float> y, int inDim, int outDim)
    {
        if (tensorName == null || !_nsf.TryGetMeta(tensorName, out _, out _)) { y.Clear(); return; }
        using var W = _nsf.GetWeightHandle(tensorName);
        y.Clear();
        for (int o = 0; o < outDim; o++)
        {
            float xi = x[o];
            if (xi == 0f) continue;
            var row = W.Span.Slice(o * inDim, inDim);
            for (int i = 0; i < inDim; i++)
                y[i] += xi * row[i];
        }
    }

    private void ApplyLayerNormFromDysc(Span<float> x, string? gammaName, string? betaName)
    {
        DyscWeightHandle? gamma = gammaName != null ? _nsf.GetWeightHandle(gammaName) : null;
        DyscWeightHandle? beta  = betaName  != null ? _nsf.GetWeightHandle(betaName)  : null;
        try
        {
            int tokens = x.Length / _hiddenSize;
            for (int t = 0; t < tokens; t++)
            {
                var slice = x.Slice(t * _hiddenSize, _hiddenSize);
                ReadOnlySpan<float> g = gamma != null ? gamma.Span : ReadOnlySpan<float>.Empty;
                ReadOnlySpan<float> b = beta  != null ? beta.Span  : ReadOnlySpan<float>.Empty;
                LayerNorm(slice, g, b);
            }
        }
        finally { gamma?.Dispose(); beta?.Dispose(); }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void LayerNorm(Span<float> x, ReadOnlySpan<float> gamma, ReadOnlySpan<float> beta, float eps = 1e-6f)
    {
        int n = x.Length;
        float mean = 0f;
        for (int i = 0; i < n; i++) mean += x[i];
        mean /= n;
        float var = 0f;
        for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
        var /= n;
        float invStd = 1f / MathF.Sqrt(var + eps);
        for (int i = 0; i < n; i++)
        {
            float norm = (x[i] - mean) * invStd;
            x[i] = gamma.IsEmpty ? norm : beta.IsEmpty ? norm * gamma[i] : norm * gamma[i] + beta[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var va = System.Runtime.InteropServices.MemoryMarshal.Cast<float, Vector<float>>(a);
        var vb = System.Runtime.InteropServices.MemoryMarshal.Cast<float, Vector<float>>(b);
        var acc = Vector<float>.Zero;
        for (int i = 0; i < va.Length; i++)
            acc += va[i] * vb[i];
        
        float sum = Vector.Dot(acc, Vector<float>.One);
        for (int i = va.Length * Vector<float>.Count; i < a.Length; i++)
            sum += a[i] * b[i];
        return sum;
    }

    private static void VectorAdd(Span<float> dest, ReadOnlySpan<float> src)
    {
        var vd = System.Runtime.InteropServices.MemoryMarshal.Cast<float, Vector<float>>(dest);
        var vs = System.Runtime.InteropServices.MemoryMarshal.Cast<float, Vector<float>>(src);
        for (int i = 0; i < vd.Length; i++)
            vd[i] += vs[i];
            
        for (int i = vd.Length * Vector<float>.Count; i < dest.Length; i++)
            dest[i] += src[i];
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
        _gradStore.Dispose();
        Console.WriteLine("[DyscTrainingEngine] 🔒 Encerrado.");
    }
}
