using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Armazena gradientes e momentos do optimizer Adam como tensores nomeados no DYSC.
///
/// Todos os gradientes, momentos m₁ e m₂ do Adam são escritos e lidos
/// diretamente no arquivo DYSC — nunca ficam na RAM após o escopo de uso.
///
/// Nomeação dos tensores de gradiente e momentos no DYSC:
///   grad_{tensorName}       → ∂L/∂W para o tensor W
///   adam_m1_{tensorName}    → primeiro momento (média dos gradientes)
///   adam_m2_{tensorName}    → segundo momento (variância dos gradientes)
/// </summary>
public sealed class DyscGradientStore : IDisposable
{
    private readonly DyscContainer _nsf;
    private readonly DyscTensorManifest _manifest;
    private readonly DyscAllocationTable? _tat;
    private readonly DyscJournal _journal;
    private bool _disposed;

    // Prefixos de nomeação no DYSC
    private const string GradPrefix  = "grad_";
    private const string AdamM1Prefix = "adam_m1_";
    private const string AdamM2Prefix = "adam_m2_";

    public DyscGradientStore(DyscContainer nsf, DyscTensorManifest manifest, DyscAllocationTable? tat = null)
    {
        _nsf      = nsf;
        _manifest = manifest;
        _tat      = tat;
        _journal  = new DyscJournal(nsf);
        Console.WriteLine("[DyscGradientStore] 📂 Inicializado. Gradientes e momentos Adam persistidos no DYSC.");
    }

    // ─── Escrita de gradiente ─────────────────────────────────────────────────

    /// <summary>
    /// Escreve (ou sobrescreve) o gradiente de um tensor de peso no DYSC.
    /// </summary>
    public void WriteGrad(string weightName, ReadOnlySpan<float> grad)
    {
        string name = GradPrefix + weightName;
        _nsf.WriteTensor(name, grad.ToArray(), new[] { grad.Length });
    }

    /// <summary>
    /// Acumula (soma) um gradiente sobre um existente: grad += delta.
    /// Usado no gradiente de múltiplos tokens na mesma atualização de batch.
    /// Opera bloco a bloco — sem carregar o tensor completo na RAM.
    /// </summary>
    public void AccumulateGrad(string weightName, ReadOnlySpan<float> delta)
    {
        string name = GradPrefix + weightName;
        if (!_nsf.TryGetMeta(name, out _, out _))
        {
            // Primeiro acúmulo: cria com os valores do delta
            _nsf.WriteTensor(name, delta.ToArray(), new[] { delta.Length });
            return;
        }
        // Acumula in-place via mmap: grad = grad - (-1) * delta => grad += delta
        _nsf.UpdateWeightInPlace(name, delta, -1f);
    }

    /// <summary>
    /// Calcula A x B^T (outer product) e acumula o resultado DIRETAMENTE no DYSC,
    /// sem alocar a matriz completa na memória RAM.
    /// Usado para o gradiente de tensores colossais como lm_head (~933MB).
    /// </summary>
    public void AccumulateOuterProductGrad(string weightName, ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        string name = GradPrefix + weightName;
        int rows = a.Length;
        int cols = b.Length;
        int totalFloats = rows * cols;
        
        if (!_nsf.TryGetMeta(name, out _, out _))
        {
            using var initHandle = _nsf.AllocateTensor(name, totalFloats, new[] { rows, cols });
            initHandle.MutableSpan.Clear();
        }
        
        using var gradHandle = _nsf.GetWeightHandle(name);
        var gradSpan = gradHandle.MutableSpan;
        
        int vectorSize = System.Numerics.Vector<float>.Count;
        
        for (int i = 0; i < rows; i++)
        {
            float a_i = a[i];
            if (a_i == 0f) continue;
            
            var rowSpan = gradSpan.Slice(i * cols, cols);
            var bVecs = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(b);
            var rowVecs = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(rowSpan);

            var vA_i = new System.Numerics.Vector<float>(a_i);

            for (int j = 0; j < bVecs.Length; j++)
            {
                rowVecs[j] += vA_i * bVecs[j];
            }

            for (int j = bVecs.Length * vectorSize; j < cols; j++)
            {
                 rowSpan[j] += a_i * b[j];
            }
        }
    }

    /// <summary>
    /// Retorna o handle mmap para o gradiente de um tensor de peso.
    /// OBRIGATÓRIO: use em bloco `using`.
    /// </summary>
    public DyscWeightHandle ReadGrad(string weightName)
    {
        string name = GradPrefix + weightName;
        return _nsf.GetWeightHandle(name);
    }

    public DyscWeightHandle GetOrAllocateGradHandle(string weightName, int rows, int cols)
    {
        string name = GradPrefix + weightName;
        if (!_nsf.Contains(name))
        {
            int totalFloats = rows * cols;
            using var initHandle = _nsf.AllocateTensor(name, totalFloats, new[] { rows, cols });
            initHandle.MutableSpan.Clear();
        }
        return _nsf.GetWeightHandle(name);
    }

    /// <summary>
    /// Verifica se o gradiente para um tensor existe no DYSC.
    /// </summary>
    public bool HasGrad(string weightName)
        => _nsf.TryGetMeta(GradPrefix + weightName, out _, out _);

    /// <summary>
    /// Zera e remove o gradiente de um tensor de peso do DYSC.
    /// Chamado após cada passo de atualização.
    /// </summary>
    public void ClearGrad(string weightName)
        => _nsf.FreeTempTensor(GradPrefix + weightName);

    /// <summary>
    /// Zera todos os gradientes de todos os pesos do modelo.
    /// </summary>
    public void ZeroAllGrads()
    {
        foreach (var name in _nsf.ListTensors())
            if (name.StartsWith(GradPrefix, StringComparison.Ordinal))
                _nsf.FreeTempTensor(name);
    }

    // ─── Momentos Adam ────────────────────────────────────────────────────────

    /// <summary>
    /// Inicializa os momentos Adam (m₁=0, m₂=0) para todos os pesos do manifesto
    /// que ainda não tenham momentos no DYSC.
    /// Chamado uma vez no início do treinamento.
    /// </summary>
    public void InitializeAdamMoments(int numLayers)
    {
        var weightNames = CollectWeightNames(numLayers);
        int created = 0;

        Parallel.ForEach(weightNames, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, w =>
        {
            if (!_nsf.TryGetMeta(w, out var entry, out _)) return;
            int n = entry.TotalFloats;

            string m1 = AdamM1Prefix + w;
            string m2 = AdamM2Prefix + w;

            if (!_nsf.TryGetMeta(m1, out _, out _))
            {
                using var h1 = _nsf.AllocateTensor(m1, n, new[] { n });
                Interlocked.Increment(ref created);
            }
            if (!_nsf.TryGetMeta(m2, out _, out _))
            {
                using var h2 = _nsf.AllocateTensor(m2, n, new[] { n });
                Interlocked.Increment(ref created);
            }
        });

        Console.WriteLine($"[DyscGradientStore] 🧮 Memória Adam pronta. {created} novos tensores de momento criados (restante reaproveitado).");
    }

    /// <summary>
    /// Aplica um passo Adam in-place no DYSC para um tensor de peso:
    ///   m₁ ← β₁·m₁ + (1−β₁)·grad
    ///   m₂ ← β₂·m₂ + (1−β₂)·grad²
    ///   m̂₁ = m₁ / (1−β₁ᵗ)
    ///   m̂₂ = m₂ / (1−β₂ᵗ)
    ///   w  ← w − lr · m̂₁ / (√m̂₂ + ε)
    ///
    /// Todos os tensores (w, m₁, m₂, grad) são lidos/escritos no DYSC, nunca na RAM inteira.
    /// </summary>
    public void AdamStep(
        string weightName, int step,
        float lr = 1e-4f, float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f)
    {
        if (!HasGrad(weightName)) return;

        string m1Name = AdamM1Prefix + weightName;
        string m2Name = AdamM2Prefix + weightName;

        if (!_nsf.TryGetMeta(weightName, out var entry, out _)) return;
        int n = entry.TotalFloats;

        // Sprint 18: Quebra o compartilhamento de blocos (Copy-On-Write) se este tensor
        // pertencer a um Snapshot. Garante que não vamos corromper o checkpoint!
        _nsf.EnsureCow(weightName);
        _nsf.EnsureCow(m1Name);
        _nsf.EnsureCow(m2Name);

        // WAL: Gravar intenção de atualização e Undo Log antes de modificar in-place
        _journal.BeginTransaction(weightName, m1Name, m2Name);

        // Lê gradiente, m₁, m₂ e peso via mmap (zero cópia)
        using var grad = ReadGrad(weightName);
        using var m1   = _nsf.GetWeightHandle(m1Name);
        using var m2   = _nsf.GetWeightHandle(m2Name);
        using var w    = _nsf.GetWeightHandle(weightName);

        float b1Corr = 1f - MathF.Pow(beta1, step);
        float b2Corr = 1f - MathF.Pow(beta2, step);

        var m1Span = m1.MutableSpan;
        var m2Span = m2.MutableSpan;
        var wSpan  = w.MutableSpan;

        var vBeta1 = new System.Numerics.Vector<float>(beta1);
        var v1MBeta1 = new System.Numerics.Vector<float>(1f - beta1);
        var vBeta2 = new System.Numerics.Vector<float>(beta2);
        var v1MBeta2 = new System.Numerics.Vector<float>(1f - beta2);
        var vB1Corr = new System.Numerics.Vector<float>(b1Corr);
        var vB2Corr = new System.Numerics.Vector<float>(b2Corr);
        var vEps = new System.Numerics.Vector<float>(eps);
        var vLr = new System.Numerics.Vector<float>(lr);

        var gVecs = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(grad.Span);
        var m1Vecs = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(m1Span);
        var m2Vecs = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(m2Span);
        var wVecs = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(wSpan);

        for (int i = 0; i < gVecs.Length; i++)
        {
            var g = gVecs[i];
            var m1i = (vBeta1 * m1Vecs[i]) + (v1MBeta1 * g);
            var m2i = (vBeta2 * m2Vecs[i]) + (v1MBeta2 * g * g);

            var mHat = m1i / vB1Corr;
            var vHat = m2i / vB2Corr;

            m1Vecs[i] = m1i;
            m2Vecs[i] = m2i;
            wVecs[i] = wVecs[i] - ((vLr * mHat) / (System.Numerics.Vector.SquareRoot(vHat) + vEps));
        }

        int vecEnd = gVecs.Length * System.Numerics.Vector<float>.Count;
        for (int i = vecEnd; i < n; i++)
        {
            float g  = grad.Span[i];
            float m1i = beta1 * m1Span[i] + (1f - beta1) * g;
            float m2i = beta2 * m2Span[i] + (1f - beta2) * g * g;

            float mHat = m1i / b1Corr;
            float vHat = m2i / b2Corr;

            m1Span[i] = m1i;
            m2Span[i] = m2i;
            wSpan[i]  = wSpan[i] - lr * mHat / (MathF.Sqrt(vHat) + eps);
        }

        // Atualiza checksums pois modificamos diretamente os bytes via mmap
        _nsf.RecomputeChecksum(m1Name);
        _nsf.RecomputeChecksum(m2Name);
        _nsf.RecomputeChecksum(weightName);

        if (_tat != null)
        {
            _tat.MarkDirty(weightName);
            _tat.MarkDirty(m1Name);
            _tat.MarkDirty(m2Name);
        }

        // grad, m1, m2, w: páginas liberadas no Dispose()
    }

    // ─── Enumeração de pesos do manifesto ─────────────────────────────────────

    private IEnumerable<string> CollectWeightNames(int numLayers)
    {
        var names = new List<string>();
        if (_manifest.Embedding() is string emb) names.Add(emb);

        for (int l = 0; l < numLayers; l++)
        {
            void Add(string? n) { if (n != null) names.Add(n); }
            Add(_manifest.Ln1Gamma(l));
            Add(_manifest.Ln1Beta(l));
            Add(_manifest.Ln2Gamma(l));
            Add(_manifest.Ln2Beta(l));
            Add(_manifest.QKernel(l));
            Add(_manifest.KKernel(l));
            Add(_manifest.VKernel(l));
            Add(_manifest.OutKernel(l));
            Add(_manifest.GateKernel(l));
            Add(_manifest.UpKernel(l));
            Add(_manifest.DownKernel(l));
        }

        if (_manifest.FinalLnGamma() is string fg) names.Add(fg);
        if (_manifest.FinalLnBeta()  is string fb) names.Add(fb);
        if (_manifest.LmHead()       is string lm) names.Add(lm);

        return names;
    }

    // ─── Dispose ──────────────────────────────────────────────────────────────

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Console.WriteLine("[DyscGradientStore] 🔒 Fechado.");
    }
}
