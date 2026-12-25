using System;
using System.IO;
using System.Threading;
using Microsoft.Win32.SafeHandles;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Gerenciador do bitmap de alocação de blocos.
///
/// Mantém 1 bit por bloco de dados do DYSC. Bit = 0 → livre. Bit = 1 → ocupado.
/// O bitmap é lido/escrito diretamente no arquivo, nunca em RAM de forma permanente.
/// Apenas os bytes necessários para a operação são carregados via window de 4 KB.
///
/// Layout no arquivo:
///   Offset: DyscConfig.BitmapOffset (4096)
///   Tamanho: DyscConfig.BitmapSize (131072 bytes = 1 MB de blocos)
/// </summary>
public sealed class DyscBlockBitmap : IDisposable
{
    private readonly SafeFileHandle    _handle;
    private readonly int               _bitmapBytes;
    private int                        _totalBlocks;
    private readonly bool              _secureZero;
    private readonly ReaderWriterLockSlim _lock = new(LockRecursionPolicy.NoRecursion);
    private bool _disposed;
    private int _nextFreeHint = 0; // ponteiro O(1) para próximo bloco provavelmente livre

    private readonly byte[] _bitmapCache;

    public int TotalBlocks => _totalBlocks;

    // ─── Construtor ────────────────────────────────────────────────────────────

    public DyscBlockBitmap(SafeFileHandle handle, int totalBlocks, bool secureZero = true, int bitmapBytes = DyscConfig.DefaultBitmapSize)
    {
        _handle      = handle;
        _totalBlocks = totalBlocks;
        _secureZero  = secureZero;
        _bitmapBytes = bitmapBytes > 0 ? bitmapBytes : DyscConfig.DefaultBitmapSize;
        _bitmapCache = new byte[_bitmapBytes];
    }

    /// <summary>
    /// Amplia o número de blocos endereçáveis após expansão do arquivo.
    /// Novos blocos nascem livres (bits já zerados no cache).
    /// </summary>
    public void SetTotalBlocks(int newTotalBlocks)
    {
        if (newTotalBlocks < _totalBlocks)
            throw new ArgumentException("SetTotalBlocks não pode reduzir a quantidade de blocos.");
        long maxBits = (long)_bitmapBytes * 8;
        if (newTotalBlocks > maxBits)
            throw new ArgumentOutOfRangeException(nameof(newTotalBlocks),
                $"Bitmap ({_bitmapBytes} bytes) suporta no máximo {maxBits} blocos (~{DyscConfig.FormatSize(maxBits * 65536)}).");

        _lock.EnterWriteLock();
        try { _totalBlocks = newTotalBlocks; }
        finally { _lock.ExitWriteLock(); }
    }

    // ─── Inicialização / carregamento ─────────────────────────────────────────

    /// <summary>Inicializa bitmap zerado (todos os blocos livres).</summary>
    public void Initialize()
    {
        _lock.EnterWriteLock();
        try
        {
            Array.Clear(_bitmapCache, 0, _bitmapCache.Length);
            _nextFreeHint = 0;
            // Grava apenas os primeiros 4KB (suficiente para indicar bitmap limpo)
            // O restante é gravado incrementalmente conforme os blocos são alocados
            int firstSector = Math.Min(4096, _bitmapCache.Length);
            RandomAccess.Write(_handle, _bitmapCache.AsSpan(0, firstSector), DyscConfig.BitmapOffset);
        }
        finally { _lock.ExitWriteLock(); }
    }

    /// <summary>Carrega o bitmap do arquivo para o cache.</summary>
    public void Load()
    {
        _lock.EnterWriteLock();
        try
        {
            RandomAccess.Read(_handle, _bitmapCache.AsSpan(), DyscConfig.BitmapOffset);
        }
        finally { _lock.ExitWriteLock(); }
    }

    // ─── Alocação / Liberação ──────────────────────────────────────────────────

    /// <summary>
    /// Aloca <paramref name="count"/> blocos contíguos ou dispersos.
    /// Retorna os IDs dos blocos alocados. Lança <see cref="InvalidOperationException"/> se
    /// não houver blocos livres suficientes.
    /// </summary>
    public int[] Allocate(int count)
    {
        if (count <= 0) throw new ArgumentOutOfRangeException(nameof(count));

        _lock.EnterWriteLock();
        try
        {
            var allocated = new int[count];
            int found = 0;

            // Busca a partir do hint O(1) — evita re-scan do inicio a cada alocação
            int startHint = _nextFreeHint;
            for (int blockId = startHint; blockId < _totalBlocks && found < count; blockId++)
            {
                if (!IsAllocatedUnsafe(blockId))
                {
                    SetAllocatedUnsafe(blockId, true);
                    allocated[found++] = blockId;
                }
            }

            // Se não encontrou suficiente a partir do hint, tenta desde o início
            if (found < count)
            {
                for (int blockId = 0; blockId < startHint && found < count; blockId++)
                {
                    if (!IsAllocatedUnsafe(blockId))
                    {
                        SetAllocatedUnsafe(blockId, true);
                        allocated[found++] = blockId;
                    }
                }
            }

            if (found < count)
            {
                // Rollback
                for (int i = 0; i < found; i++)
                    SetAllocatedUnsafe(allocated[i], false);
                throw new InvalidOperationException(
                    $"DYSC sem blocos livres suficientes. Necessário: {count}, disponível: {FreeBlocksUnsafe()}");
            }

            // Avança o hint para depois do último bloco alocado
            _nextFreeHint = allocated[found - 1] + 1;
            if (_nextFreeHint >= _totalBlocks) _nextFreeHint = 0;

            // Flush incremental: só os setores de 4KB que foram modificados
            FlushModifiedSectors(allocated);
            return allocated;
        }
        finally { _lock.ExitWriteLock(); }
    }

    /// <summary>
    /// Aloca <paramref name="count"/> blocos com IDs consecutivos (leitura linear no disco).
    /// Devolve null se não houver uma faixa livre contígua o bastante.
    /// </summary>
    public int[]? TryAllocateContiguous(int count)
    {
        if (count <= 0) throw new ArgumentOutOfRangeException(nameof(count));

        _lock.EnterWriteLock();
        try
        {
            int runStart = -1;
            int run = 0;
            for (int blockId = 0; blockId < _totalBlocks; blockId++)
            {
                if (!IsAllocatedUnsafe(blockId))
                {
                    if (run == 0) runStart = blockId;
                    run++;
                    if (run == count) break;
                }
                else
                {
                    runStart = -1;
                    run = 0;
                }
            }

            if (run != count || runStart < 0)
                return null;

            var allocated = new int[count];
            for (int i = 0; i < count; i++)
            {
                int id = runStart + i;
                SetAllocatedUnsafe(id, true);
                allocated[i] = id;
            }

            _nextFreeHint = allocated[count - 1] + 1;
            if (_nextFreeHint >= _totalBlocks) _nextFreeHint = 0;
            FlushModifiedSectors(allocated);
            return allocated;
        }
        finally { _lock.ExitWriteLock(); }
    }

    /// <summary>True se existe uma faixa livre de <paramref name="count"/> IDs consecutivos.</summary>
    public bool HasContiguousFree(int count)
    {
        if (count <= 0) return true;
        _lock.EnterReadLock();
        try
        {
            int run = 0;
            for (int blockId = 0; blockId < _totalBlocks; blockId++)
            {
                if (!IsAllocatedUnsafe(blockId))
                {
                    run++;
                    if (run >= count) return true;
                }
                else run = 0;
            }
            return false;
        }
        finally { _lock.ExitReadLock(); }
    }

    /// <summary>
    /// Recria o bitmap só com os blocos dos tensores vivos (reclaim de .cache órfão).
    /// </summary>
    public void RebuildFromLiveBlocks(IEnumerable<int[]> liveBlockGroups)
    {
        _lock.EnterWriteLock();
        try
        {
            Array.Clear(_bitmapCache, 0, _bitmapCache.Length);
            _nextFreeHint = 0;
            foreach (var ids in liveBlockGroups)
            {
                if (ids == null) continue;
                foreach (int id in ids)
                {
                    if (id < 0 || id >= _totalBlocks) continue;
                    SetAllocatedUnsafe(id, true);
                }
            }
            Flush();
        }
        finally { _lock.ExitWriteLock(); }
    }

    /// <summary>Libera os blocos especificados, marcando-os como livres.</summary>
    public void Free(int[] blockIds)
    {
        if (blockIds == null || blockIds.Length == 0) return;
        _lock.EnterWriteLock();
        try
        {
            foreach (int id in blockIds)
            {
                if (id < 0 || id >= _totalBlocks)
                    throw new ArgumentOutOfRangeException(nameof(blockIds), $"Block ID inválido: {id}");
                SetAllocatedUnsafe(id, false);
                // Retrocede o hint para que blocos liberados sejam reaproveitados
                if (id < _nextFreeHint) _nextFreeHint = id;
            }
            FlushModifiedSectors(blockIds);
        }
        finally { _lock.ExitWriteLock(); }
    }

    // ─── Consultas ─────────────────────────────────────────────────────────────

    public bool IsAllocated(int blockId)
    {
        _lock.EnterReadLock();
        try { return IsAllocatedUnsafe(blockId); }
        finally { _lock.ExitReadLock(); }
    }

    public int FreeBlocks()
    {
        _lock.EnterReadLock();
        try { return FreeBlocksUnsafe(); }
        finally { _lock.ExitReadLock(); }
    }

    public int UsedBlocks() => _totalBlocks - FreeBlocks();

    // ─── Helpers internos (sem lock — chamados dentro do lock já adquirido) ────

    private bool IsAllocatedUnsafe(int blockId)
    {
        int byteIdx = blockId >> 3;
        int bitIdx  = blockId & 7;
        return (_bitmapCache[byteIdx] & (1 << bitIdx)) != 0;
    }

    private void SetAllocatedUnsafe(int blockId, bool value)
    {
        int byteIdx = blockId >> 3;
        int bitIdx  = blockId & 7;
        if (value)
            _bitmapCache[byteIdx] |= (byte)(1 << bitIdx);
        else
            _bitmapCache[byteIdx] &= (byte)~(1 << bitIdx);
    }

    private int FreeBlocksUnsafe()
    {
        int free = 0;
        int fullBytes = _totalBlocks / 8;
        int remainderBits = _totalBlocks % 8;

        for (int i = 0; i < fullBytes; i++)
        {
            // Conta bits zero em cada byte (Kernighan's bit count para livres)
            byte b = (byte)~_bitmapCache[i];
            while (b != 0) { b &= (byte)(b - 1); free++; }
        }

        if (remainderBits > 0)
        {
            byte mask = (byte)((1 << remainderBits) - 1);
            byte b = (byte)(~_bitmapCache[fullBytes] & mask);
            while (b != 0) { b &= (byte)(b - 1); free++; }
        }

        return free;
    }

    // ─── Persistência ─────────────────────────────────────────────────────────

    private void Flush()
    {
        RandomAccess.Write(_handle, _bitmapCache.AsSpan(), DyscConfig.BitmapOffset);
    }

    /// <summary>
    /// Flush incremental: grava apenas os setores de 4KB do bitmap que foram
    /// modificados pelos blockIds especificados. Muito mais rápido que Flush() completo.
    /// </summary>
    private void FlushModifiedSectors(int[] blockIds)
    {
        const int SectorSize = 4096; // 4 KB por setor
        const int BitsPerSector = SectorSize * 8;

        // Descobre quais setores foram tocados
        int minSector = int.MaxValue;
        int maxSector = int.MinValue;
        foreach (int id in blockIds)
        {
            int sector = id / BitsPerSector;
            if (sector < minSector) minSector = sector;
            if (sector > maxSector) maxSector = sector;
        }

        if (minSector == int.MaxValue) return;

        // Grava somente o range de setores modificados
        int startByte = minSector * SectorSize;
        int endByte   = Math.Min((maxSector + 1) * SectorSize, _bitmapCache.Length);
        int length    = endByte - startByte;

        RandomAccess.Write(_handle,
            _bitmapCache.AsSpan(startByte, length),
            DyscConfig.BitmapOffset + startByte);
    }

    // ─── Dispose ──────────────────────────────────────────────────────────────

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (_secureZero)
        {
            // Zera o cache em RAM (o bitmap é metadado, não pesos — mas por rigor)
            System.Security.Cryptography.CryptographicOperations.ZeroMemory(_bitmapCache.AsSpan());
        }

        _lock.Dispose();
    }
}
