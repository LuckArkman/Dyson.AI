using System;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Handle para um tensor mapeado diretamente do arquivo DYSC via mmap.
///
/// CICLO DE VIDA:
///   1. Obtido via DyscContainer.GetWeightHandle(name)
///   2. Span aponta DIRETAMENTE para a memória mapeada do arquivo (zero cópia)
///   3. Dispose() → madvise(MADV_DONTNEED) → kernel descarta páginas físicas
///
/// GARANTIA:
///   Após Dispose(), as páginas físicas são devolvidas ao kernel.
///   Os dados permanecem no arquivo DYSC em disco.
///   O processo exibe VmRSS próximo de zero para o modelo.
///
/// Uso obrigatório com `using`:
///   using var W = nsf.GetWeightHandle("layer_3/q_kernel");
///   // ... computar sobre W.Span ...
///   // W.Dispose() → kernel reclaim físico das páginas
/// </summary>
public sealed unsafe class DyscWeightHandle : IDisposable
{
    // ─── Estado interno ────────────────────────────────────────────────────────

    private readonly float*          _ptr;          // ponteiro mmap (null se gathered)
    private readonly float[]?        _backingArray; // array heap (apenas se gathered, Float32)
    private readonly byte[]?         _backingByteArray; // array heap (apenas se gathered, Int8)
    private readonly int             _length; // Number of elements
    private readonly int[]           _blockIds;
    private readonly DyscMappedDevice _device;
    public readonly DyscDataType DataType;
    public readonly float QuantizationScale;
    private bool _disposed;
    private bool _dirty;

    // ─── Construtores internos ────────────────────────────────────────────────

    /// <summary>Construtor de caminho rápido: span aponta direto para o mmap (zero cópia).</summary>
    internal DyscWeightHandle(void* ptr, int length, int[] blockIds, DyscMappedDevice device, DyscDataType dataType, float quantScale)
    {
        _ptr          = (float*)ptr;
        _length       = length;
        _blockIds     = blockIds;
        _device       = device;
        _backingArray = null;
        _backingByteArray = null;
        DataType      = dataType;
        QuantizationScale = quantScale;
    }

    /// <summary>Construtor de fallback: blocos não-contíguos (Float32).</summary>
    internal DyscWeightHandle(float[] gathered, int[] blockIds, DyscMappedDevice device)
    {
        _ptr          = null;
        _backingArray = gathered;
        _backingByteArray = null;
        _length       = gathered.Length;
        _blockIds     = blockIds;
        _device       = device;
        DataType      = DyscDataType.Float32;
        QuantizationScale = 1.0f;
    }

    /// <summary>Construtor de fallback: blocos não-contíguos (Int8).</summary>
    internal DyscWeightHandle(byte[] gathered, int[] blockIds, DyscMappedDevice device, float quantScale)
    {
        _ptr          = null;
        _backingArray = null;
        _backingByteArray = gathered;
        _length       = gathered.Length;
        _blockIds     = blockIds;
        _device       = device;
        DataType      = DyscDataType.Int8;
        QuantizationScale = quantScale;
    }

    // ─── Acesso ao conteúdo ────────────────────────────────────────────────────

    /// <summary>
    /// Span sobre os dados do tensor.
    /// Para blocos contíguos: aponta DIRETAMENTE para o arquivo mapeado (zero cópia).
    /// Para blocos não-contíguos: aponta para buffer coletado (heap).
    /// </summary>
    /// <summary>Span para floats. Falha se o tensor não for Float32.</summary>
    public ReadOnlySpan<float> Span
    {
        get
        {
            ThrowIfDisposed();
            if (DataType != DyscDataType.Float32) throw new InvalidOperationException("Tensor não é Float32.");
            return _backingArray != null
                ? _backingArray.AsSpan(0, _length)
                : new ReadOnlySpan<float>(_ptr, _length);
        }
    }

    /// <summary>Span mutável (Float32). Gathered: write-back só se este span foi usado.</summary>
    public Span<float> MutableSpan
    {
        get
        {
            ThrowIfDisposed();
            if (DataType != DyscDataType.Float32) throw new InvalidOperationException("Tensor não é Float32.");
            _dirty = true;
            return _backingArray != null
                ? _backingArray.AsSpan(0, _length)
                : new Span<float>(_ptr, _length);
        }
    }

    /// <summary>Span para os bytes brutos (útil para Int8/Int4 dequantização on-the-fly).</summary>
    public ReadOnlySpan<byte> BytesSpan
    {
        get
        {
            ThrowIfDisposed();
            if (_backingByteArray != null)
                return _backingByteArray.AsSpan(0, _length);
            else if (_backingArray != null)
                return MemoryMarshal.Cast<float, byte>(_backingArray.AsSpan(0, _length));
            else
            {
                int byteLen = DataType switch
                {
                    DyscDataType.Float32 => _length * sizeof(float),
                    DyscDataType.BFloat16 => _length * 2,
                    _ => _length // Int8 / packed
                };
                return new ReadOnlySpan<byte>(_ptr, byteLen);
            }
        }
    }

    public float[] GetAsFloatArray()
    {
        ThrowIfDisposed();
        float[] result = new float[_length];
        if (DataType == DyscDataType.Float32)
        {
            Span.CopyTo(result);
        }
        else if (DataType == DyscDataType.BFloat16)
        {
            var u16 = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(BytesSpan);
            for (int i = 0; i < _length; i++)
                result[i] = BitConverter.UInt32BitsToSingle((uint)u16[i] << 16);
        }
        else
        {
            throw new NotSupportedException($"GetAsFloatArray não suporta {DataType}");
        }
        return result;
    }

    public int Length => _length;

    /// <summary>
    /// Se false, Dispose não aplica DONTNEED (ex.: tensores de cache que têm de
    /// permanecer mapeados entre tokens). Omissão = true (pesos Zero-RAM).
    /// </summary>
    public bool ReleaseOnDispose { get; set; } = true;

    // ─── Dispose: libera páginas físicas ao kernel ────────────────────────────

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (_backingArray != null)
        {
            // Gathered Float32: write-back só se MutableSpan foi usado (treino).
            // Leitura de inferência não pode regravar o tensor — isso corrompia BF16.
            if (_dirty)
                _device.WriteWeightDirect(_blockIds, _backingArray.AsSpan(0, _length));
            CryptographicOperations.ZeroMemory(MemoryMarshal.AsBytes(_backingArray.AsSpan(0, _length)));
            System.Buffers.ArrayPool<float>.Shared.Return(_backingArray);
        }
        else if (_backingByteArray != null)
        {
            CryptographicOperations.ZeroMemory(_backingByteArray.AsSpan(0, _length));
            System.Buffers.ArrayPool<byte>.Shared.Return(_backingByteArray);
        }

        // Zero-RAM: libera agora, ou defere até EndLayerWindow (janela deslizante por camada).
        if (ReleaseOnDispose && _device.ReleasePagesOnDispose)
            _device.ScheduleReleasePages(_blockIds);
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(nameof(DyscWeightHandle),
                "Tentativa de acesso após liberação das páginas DYSC.");
    }
}
