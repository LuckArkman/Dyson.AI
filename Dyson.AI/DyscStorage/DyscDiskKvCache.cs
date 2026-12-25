using System;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// KV-cache das 28 layers no espaço de cache do disco virtual DYSC (mmap, sem float[] na heap).
/// Os pesos do modelo continuam Zero-RAM (DONTNEED por camada).
/// </summary>
public sealed class DyscDiskKvCache : IDisposable
{
    public const string TensorPrefix = ".cache/kv/";

    private readonly DyscWeightHandle[] _k;
    private readonly DyscWeightHandle[] _v;
    private readonly int _numLayers;
    private readonly int _maxLen;
    private readonly int _kvDim;
    private bool _disposed;

    public int NumLayers => _numLayers;
    public int MaxLen => _maxLen;
    public int KvDim => _kvDim;
    public long BytesReserved => (long)_numLayers * _maxLen * _kvDim * sizeof(float) * 2;

    public DyscDiskKvCache(DyscContainer dysc, int numLayers, int maxLen, int kvDim)
    {
        _numLayers = numLayers;
        _maxLen = maxLen;
        _kvDim = kvDim;
        _k = new DyscWeightHandle[numLayers];
        _v = new DyscWeightHandle[numLayers];

        int floats = maxLen * kvDim;
        var shape = new[] { maxLen, kvDim };
        var sw = System.Diagnostics.Stopwatch.StartNew();

        for (int layer = 0; layer < numLayers; layer++)
        {
            _k[layer] = OpenOrAlloc(dysc, KName(layer), floats, shape);
            _v[layer] = OpenOrAlloc(dysc, VName(layer), floats, shape);
            if ((layer + 1) % 4 == 0 || layer + 1 == numLayers)
            {
                Console.WriteLine($"[DyscDiskKvCache] layer {layer + 1}/{numLayers} " +
                                  $"({sw.ElapsedMilliseconds} ms, {BytesReserved / (1024.0 * 1024.0):F0} MiB em .cache/kv/)");
            }
        }
    }

    public Span<float> K(int layer) => _k[layer].MutableSpan;
    public Span<float> V(int layer) => _v[layer].MutableSpan;

    public static string KName(int layer) => $"{TensorPrefix}L{layer}_K";
    public static string VName(int layer) => $"{TensorPrefix}L{layer}_V";

    private static DyscWeightHandle OpenOrAlloc(DyscContainer dysc, string name, int floats, int[] shape)
    {
        DyscWeightHandle handle = dysc.Contains(name)
            ? dysc.GetWeightHandle(name)
            : dysc.AllocateTensor(name, floats, shape);
        handle.ReleaseOnDispose = false; // cache DYSC: não DONTNEED entre tokens
        return handle;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        for (int i = 0; i < _numLayers; i++)
        {
            if (_k[i] != null) { _k[i].ReleaseOnDispose = true; _k[i].Dispose(); }
            if (_v[i] != null) { _v[i].ReleaseOnDispose = true; _v[i].Dispose(); }
        }
    }
}
