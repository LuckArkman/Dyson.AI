using System;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Registrador virtual de tensor — análogo a um registrador de CPU,
/// mas para tensores residentes no DYSC em vez de na RAM.
///
/// Um registrador NÃO mantém os dados do tensor em memória.
/// Ele armazena apenas o "endereço" (block IDs + metadados) do tensor no DYSC.
///
/// Ciclo de vida:
///   1. Load(name)   → aponta o registrador para o tensor (sem I/O de dados)
///   2. Read()       → lê os blocos do disco → DyscSecureBuffer<float> (usar com `using`)
///   3. Write(data)  → escreve os dados de volta para os blocos no disco
///   4. Peek()       → retorna metadados sem nenhuma I/O de dados
///   5. Flush()      → garante sincronização se houver writes pendentes
///   6. Clear()      → zera pesos do bloco (para delete seguro)
///
/// ISOLAMENTO:
///   • Read() retorna DyscSecureBuffer<float> — ao fazer Dispose(), toda a
///     memória carregada é zerada via CryptographicOperations.ZeroMemory().
///   • O registrador em si nunca segura dados — apenas ponteiros de localização.
///
/// Uso durante inferência:
///   var reg = nsf.GetRegister("layer_5/dense_kernel");
///   using var weights = reg.Read();          // 64KB carregados do disco
///   MatMul(activations, weights.Span);       // operação em RAM com ~64KB
///   // weights.Dispose() → RAM zerada, nada persiste
/// </summary>
public sealed class DyscRegister : IDisposable
{
    private readonly DyscBlockDevice   _device;
    private readonly DyscTensorIndex   _index;
    private readonly bool             _secureZero;

    // Estado do registrador (sem dados — apenas localização)
    private string?  _tensorName;
    private int[]?   _blockIds;
    private DyscTensorEntry _entry;
    private bool     _loaded;
    private bool     _disposed;

    // ─── Construtor ────────────────────────────────────────────────────────────

    internal DyscRegister(DyscBlockDevice device, DyscTensorIndex index, bool secureZero)
    {
        _device     = device;
        _index      = index;
        _secureZero = secureZero;
    }

    // ─── Load: aponta o registrador para um tensor ────────────────────────────

    /// <summary>
    /// Aponta este registrador para o tensor especificado.
    /// Não realiza I/O de dados — apenas carrega os metadados e block IDs.
    /// </summary>
    public DyscRegister Load(string tensorName)
    {
        ThrowIfDisposed();

        if (!_index.TryGet(tensorName, out var entry, out var blockIds))
            throw new KeyNotFoundException($"Tensor '{tensorName}' não encontrado no DYSC.");

        _tensorName = tensorName;
        _blockIds   = blockIds;
        _entry      = entry;
        _loaded     = true;

        return this; // fluent
    }

    /// <summary>
    /// Tenta apontar o registrador. Retorna false se o tensor não existir.
    /// </summary>
    public bool TryLoad(string tensorName)
    {
        ThrowIfDisposed();
        if (!_index.TryGet(tensorName, out var entry, out var blockIds))
        {
            _loaded = false;
            return false;
        }
        _tensorName = tensorName;
        _blockIds   = blockIds;
        _entry      = entry;
        _loaded     = true;
        return true;
    }

    // ─── Peek: metadados sem I/O ──────────────────────────────────────────────

    /// <summary>
    /// Retorna os metadados do tensor (shape, floatCount, checksum)
    /// sem realizar nenhuma I/O de dados sobre os blocos.
    /// </summary>
    public DyscTensorEntry Peek()
    {
        ThrowIfLoaded();
        return _entry;
    }

    public int[]   Shape      => _entry.GetShape();
    public int     TotalFloats => _entry.TotalFloats;
    public string? TensorName  => _tensorName;
    public bool    IsLoaded    => _loaded;

    // ─── Read: leitura segura dos dados ───────────────────────────────────────

    /// <summary>
    /// Lê os dados do tensor do disco e retorna um <see cref="DyscSecureBuffer{float}"/>.
    ///
    /// OBRIGATÓRIO: use sempre em bloco `using` para garantir zeragem da RAM:
    ///   using var weights = reg.Read();
    ///   // ... usar weights.Span ...
    ///   // Dispose() → memória zerada automaticamente
    /// </summary>
    public DyscSecureBuffer<float> Read()
    {
        ThrowIfLoaded();
        return _device.ReadBlocksSecure(_blockIds!, _entry.TotalFloats);
    }

    /// <summary>
    /// Lê apenas uma fatia dos dados (por exemplo, uma linha da matriz de embedding).
    /// Evita carregar o tensor completo quando apenas um subconjunto é necessário.
    /// </summary>
    public DyscSecureBuffer<float> ReadSlice(int floatOffset, int floatCount)
    {
        ThrowIfLoaded();

        int blockSize   = _device.GetType()
            .GetField("_blockSize",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
            .GetValue(_device) is int bs ? bs : 65536;

        int floatsPerBlock = blockSize / sizeof(float);
        int startBlock     = floatOffset / floatsPerBlock;
        int endBlock       = (floatOffset + floatCount - 1) / floatsPerBlock;
        int sliceBlockCount = endBlock - startBlock + 1;

        if (startBlock >= _blockIds!.Length)
            throw new ArgumentOutOfRangeException(nameof(floatOffset));

        var sliceBlockIds = _blockIds.AsSpan(startBlock, Math.Min(sliceBlockCount, _blockIds.Length - startBlock)).ToArray();
        int sliceFloats   = Math.Min(floatCount + (floatOffset % floatsPerBlock), sliceBlockIds.Length * floatsPerBlock);

        var raw = _device.ReadBlocksSecure(sliceBlockIds, sliceFloats);
        // Retorna o buffer com offset interno (o chamador usa Span.Slice)
        return raw;
    }

    // ─── Write: escrita segura dos dados ──────────────────────────────────────

    /// <summary>
    /// Escreve dados de float32 nos blocos deste registrador.
    /// Os dados de <paramref name="data"/> são gravados no disco; o buffer de
    /// trabalho interno é zerado antes de ser devolvido ao pool.
    /// </summary>
    public void Write(ReadOnlySpan<float> data)
    {
        ThrowIfLoaded();
        if (data.Length > _entry.TotalFloats)
            throw new ArgumentException($"Dados maiores que o tensor. Max: {_entry.TotalFloats}.");

        _device.WriteBlocksSecure(_blockIds!, data);

        // Recalcula e atualiza checksum
        int checksum = _device.ComputeChecksum(_blockIds!, _entry.TotalFloats);
        _index.UpdateChecksum(_tensorName!, checksum);
    }

    // ─── Clear: zeragem segura dos dados no disco ─────────────────────────────

    /// <summary>
    /// Sobrescreve todos os blocos deste tensor com zeros no disco.
    /// Usado ao deletar um tensor para garantir que os pesos não permaneçam no arquivo.
    /// </summary>
    public void Clear()
    {
        ThrowIfLoaded();
        _device.ZeroBlocks(_blockIds!);
    }

    // ─── Guardas ──────────────────────────────────────────────────────────────

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(DyscRegister));
    }

    private void ThrowIfLoaded()
    {
        ThrowIfDisposed();
        if (!_loaded)
            throw new InvalidOperationException("Registrador não carregado. Chame Load() primeiro.");
    }

    // ─── Dispose ──────────────────────────────────────────────────────────────

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        // Zera o array de block IDs em RAM (são metadados, não dados de pesos, mas por rigor)
        if (_secureZero && _blockIds != null)
            Array.Clear(_blockIds, 0, _blockIds.Length);

        _blockIds   = null;
        _tensorName = null;
        _loaded     = false;
    }
}
