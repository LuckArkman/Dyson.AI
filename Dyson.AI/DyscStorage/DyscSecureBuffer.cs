using System;
using System.Buffers;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Buffer seguro com zeragem criptográfica ao ser liberado.
///
/// GARANTIAS ANTI-LEAK:
///   • Ao fazer Dispose(), CryptographicOperations.ZeroMemory() zera todo o
///     conteúdo do buffer na memória física antes de devolvê-lo ao pool.
///   • O GC não move o buffer durante operações sensíveis (Pinned handle).
///   • Nenhum dado de rede neural escapa para a RAM após o bloco using.
///
/// Uso:
///   using var buf = new DyscSecureBuffer<float>(floatCount);
///   // ... operações com buf.Span ...
///   // Dispose() é chamado automaticamente → memória zerada.
/// </summary>
public sealed class DyscSecureBuffer<T> : IDisposable where T : unmanaged
{
    private T[]    _array;
    private GCHandle _pin;          // mantém o array ancorado (não movido pelo GC)
    private readonly int _length;
    private bool   _disposed;
    private readonly bool _secureZero;

    // ─── Acesso ao conteúdo ────────────────────────────────────────────────────

    /// <summary>Span sobre os dados válidos (índice 0 … _length-1).</summary>
    public Span<T> Span
    {
        get
        {
            ThrowIfDisposed();
            return _array.AsSpan(0, _length);
        }
    }

    /// <summary>Span de bytes raw sobre os dados (para I/O binária).</summary>
    public Span<byte> ByteSpan
    {
        get
        {
            ThrowIfDisposed();
            return MemoryMarshal.AsBytes(_array.AsSpan(0, _length));
        }
    }

    /// <summary>Ponteiro fixo no heap gerenciado para operações unsafe.</summary>
    public unsafe T* Ptr
    {
        get
        {
            ThrowIfDisposed();
            return (T*)_pin.AddrOfPinnedObject();
        }
    }

    public int Length     => _length;
    public int ByteLength => _length * Marshal.SizeOf<T>();

    // ─── Construtor ────────────────────────────────────────────────────────────

    /// <param name="length">Número de elementos T a alocar.</param>
    /// <param name="secureZero">
    ///   Se true (default), aplica zeragem criptográfica no Dispose.
    /// </param>
    public DyscSecureBuffer(int length, bool secureZero = true)
    {
        if (length <= 0) throw new ArgumentOutOfRangeException(nameof(length));
        _length     = length;
        _secureZero = secureZero;

        // Aloca do pool compartilhado (evita GC pressure)
        _array = ArrayPool<T>.Shared.Rent(length);

        // Ancora o array para não ser movido pelo GC enquanto operamos
        _pin = GCHandle.Alloc(_array, GCHandleType.Pinned);

        // Zera na alocação — nunca expõe dados residuais do pool
        _array.AsSpan(0, _length).Clear();
    }

    // ─── Dispose com zeragem criptográfica ────────────────────────────────────

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        try
        {
            if (_secureZero && _array != null)
            {
                // ZeroMemory usa operações de barreira de memória garantidas —
                // o compilador/JIT não pode otimizar para fora (ao contrário de Clear())
                var byteSpan = MemoryMarshal.AsBytes(_array.AsSpan(0, _length));
                CryptographicOperations.ZeroMemory(byteSpan);
            }
        }
        finally
        {
            if (_pin.IsAllocated) _pin.Free();
            if (_array != null)
            {
                ArrayPool<T>.Shared.Return(_array);
                _array = null!;
            }
        }
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(nameof(DyscSecureBuffer<T>),
                "Tentativa de acesso a um buffer seguro já liberado.");
    }
}
