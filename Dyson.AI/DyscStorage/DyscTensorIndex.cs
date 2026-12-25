using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using Microsoft.Win32.SafeHandles;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Mapa do kernel neural: ONDE cada tensor vive no disco virtual.
///
/// Layout persistido:
///   Entries: offset=135168, 8192 entradas × 256 bytes = 2 MB
///   BlockIds Pool: offset=2232320, 16 MB
///
/// Os PESOS permanecem no mmap (nunca copiados para o heap).
/// As LOCALIZAÇÕES (lista de blocos) ficam em RAM depois do Load/Add —
/// reler o pool a cada GetWeightHandle força seek USB do índice (início do
/// ficheiro) para a faixa linear aquecida (~14 GB à frente) e destrói o
/// pré-aquecimento.
/// </summary>
public sealed class DyscTensorIndex : IDisposable
{
    private readonly SafeFileHandle       _handle;
    private readonly ReaderWriterLockSlim _lock = new(LockRecursionPolicy.NoRecursion);
    private readonly bool _secureZero;
    private readonly int _indexSlotCount;
    private readonly int _indexBytes;
    private readonly long _indexOffset;
    private readonly long _blockIdsPoolOffset;
    private readonly int _poolCapacityInts;

    private readonly Dictionary<string, (int Slot, DyscTensorEntry Entry, int[] BlockIds)> _cache
        = new(StringComparer.Ordinal);

    private int _poolNextFreeOffset = 0; // próximo int32 livre no pool de block IDs

    private bool _disposed;

    // ─── Construtor ────────────────────────────────────────────────────────────

    public DyscTensorIndex(SafeFileHandle handle, bool secureZero = true, DyscConfig? cfg = null)
    {
        _handle     = handle;
        _secureZero = secureZero;
        cfg ??= new DyscConfig();
        _indexSlotCount = cfg.IndexSlotCount;
        _indexBytes = cfg.IndexBytes;
        _indexOffset = cfg.IndexRegionOffset;
        _blockIdsPoolOffset = cfg.BlockIdsPoolRegionOffset;
        _poolCapacityInts = DyscConfig.BlockIdsPoolSize / sizeof(int);
    }

    // ─── Inicialização ────────────────────────────────────────────────────────

    /// <summary>Zera toda a região de índice e pool no arquivo (novo DYSC).</summary>
    public void Initialize()
    {
        _lock.EnterWriteLock();
        try
        {
            // Zera a região de índice
            var zeroBuf = new byte[_indexBytes];
            RandomAccess.Write(_handle, zeroBuf.AsSpan(), _indexOffset);

            // Zera a região do pool de block IDs
            var zeroPool = new byte[DyscConfig.BlockIdsPoolSize];
            RandomAccess.Write(_handle, zeroPool.AsSpan(), _blockIdsPoolOffset);

            _poolNextFreeOffset = 0;
            _cache.Clear();
        }
        finally { _lock.ExitWriteLock(); }
    }

    /// <summary>Carrega todas as entradas ativas do arquivo para o cache de metadados.</summary>
    public void Load(int poolUsed)
    {
        _lock.EnterWriteLock();
        try
        {
            _cache.Clear();
            _poolNextFreeOffset = poolUsed;
            var buf = new byte[DyscConfig.IndexEntrySize];

            for (int slot = 0; slot < _indexSlotCount; slot++)
            {
                long offset = _indexOffset + (long)slot * DyscConfig.IndexEntrySize;
                RandomAccess.Read(_handle, buf.AsSpan(), offset);
                var entry = DyscTensorEntry.FromBytes(buf.AsSpan());

                if (entry.IsActive == 1)
                {
                    string name = entry.GetName();
                    int[] ids = ReadBlockIdsFromPool(entry.BlockIdsPoolOffset, entry.BlockCount);
                    _cache[name] = (slot, entry, ids);
                }
            }

            int mappedBlocks = 0;
            foreach (var kvp in _cache)
                mappedBlocks += kvp.Value.BlockIds.Length;
            Console.WriteLine($"[DyscTensorIndex] Mapa do kernel em RAM: {_cache.Count} tensores, " +
                              $"{mappedBlocks} block IDs ({mappedBlocks * 4 / 1024.0:F1} KB) — decode sem I/O no índice.");
        }
        finally { _lock.ExitWriteLock(); }
    }

    // ─── Escrita de nova entrada ───────────────────────────────────────────────

    /// <summary>
    /// Registra um tensor novo no índice, alocando espaço no pool de block IDs.
    /// </summary>
    public void Add(string name, int[] blockIds, int totalFloats, int[] shape, int checksum, DyscDataType dataType = DyscDataType.Float32, float quantScale = 1.0f)
    {
        if (string.IsNullOrEmpty(name)) throw new ArgumentException("Nome vazio.");
        if (blockIds == null || blockIds.Length == 0) throw new ArgumentException("BlockIds vazio.");

        _lock.EnterWriteLock();
        try
        {
            if (_cache.ContainsKey(name))
                throw new InvalidOperationException($"Tensor '{name}' já existe. Use Update() ou Delete() primeiro.");

            // Encontra slot livre no índice
            int slot = FindFreeSlot();
            if (slot < 0)
                throw new InvalidOperationException("Índice DYSC cheio. Limite de tensores atingido.");

            // Aloca espaço no pool de block IDs (compacta buracos do .cache antes de falhar)
            int poolOffset = AllocatePoolSpaceUnlocked(blockIds.Length);
            WriteBlockIdsToPool(poolOffset, blockIds);

            // Monta a entrada
            var entry = new DyscTensorEntry();
            entry.IsActive           = 1;
            entry.TotalFloats        = totalFloats;
            entry.BlockCount         = blockIds.Length;
            entry.BlockIdsPoolOffset = poolOffset;
            entry.Checksum           = checksum;
            entry.DataType           = dataType;
            entry.QuantizationScale  = quantScale;
            entry.SetName(name);
            entry.SetShape(shape);

            // Persiste no arquivo
            WriteEntry(slot, entry);

            _cache[name] = (slot, entry, blockIds);
        }
        finally { _lock.ExitWriteLock(); }
    }

    // ─── Leitura de entradas ───────────────────────────────────────────────────

    public bool TryGet(string name, out DyscTensorEntry entry, out int[] blockIds)
    {
        _lock.EnterReadLock();
        try
        {
            if (!_cache.TryGetValue(name, out var cached))
            {
                entry    = default;
                blockIds = Array.Empty<int>();
                return false;
            }
            entry    = cached.Entry;
            blockIds = cached.BlockIds;
            return true;
        }
        finally { _lock.ExitReadLock(); }
    }

    /// <summary>Metadados sem a lista de blocos (sem I/O, sem alocação).</summary>
    public bool TryGetEntry(string name, out DyscTensorEntry entry)
    {
        _lock.EnterReadLock();
        try
        {
            if (!_cache.TryGetValue(name, out var cached))
            {
                entry = default;
                return false;
            }
            entry = cached.Entry;
            return true;
        }
        finally { _lock.ExitReadLock(); }
    }

    public bool Contains(string name)
    {
        _lock.EnterReadLock();
        try { return _cache.ContainsKey(name); }
        finally { _lock.ExitReadLock(); }
    }

    public IReadOnlyCollection<string> ListTensorNames()
    {
        _lock.EnterReadLock();
        try { return new List<string>(_cache.Keys); }
        finally { _lock.ExitReadLock(); }
    }

    public int Count
    {
        get
        {
            _lock.EnterReadLock();
            try { return _cache.Count; }
            finally { _lock.ExitReadLock(); }
        }
    }

    public int PoolUsed
    {
        get
        {
            _lock.EnterReadLock();
            try { return _poolNextFreeOffset; }
            finally { _lock.ExitReadLock(); }
        }
    }

    /// <summary>
    /// Recua o cursor do pool para o fim das entradas ainda ativas (após purgar .cache).
    /// Não recupera buracos no meio — use <see cref="CompactPool"/>.
    /// </summary>
    public void RewindPoolToLiveMax()
    {
        _lock.EnterWriteLock();
        try { RewindPoolToLiveMaxUnlocked(); }
        finally { _lock.ExitWriteLock(); }
    }

    /// <summary>
    /// Reescreve as listas de blocos vivas de forma densa a partir do offset 0.
    /// Recupera o espaço deixado por tensores .cache apagados sem expandir metadados.
    /// </summary>
    public int CompactPool()
    {
        _lock.EnterWriteLock();
        try
        {
            CompactPoolUnlocked();
            return _poolNextFreeOffset;
        }
        finally { _lock.ExitWriteLock(); }
    }

    private void RewindPoolToLiveMaxUnlocked()
    {
        int max = 0;
        foreach (var kvp in _cache)
        {
            var e = kvp.Value.Entry;
            int end = e.BlockIdsPoolOffset + e.BlockCount;
            if (end > max) max = end;
        }
        if (max > _poolCapacityInts) max = _poolCapacityInts;
        _poolNextFreeOffset = max;
    }

    private int AllocatePoolSpaceUnlocked(int count)
    {
        if (_poolNextFreeOffset > _poolCapacityInts - count)
            CompactPoolUnlocked();
        if (_poolNextFreeOffset > _poolCapacityInts - count)
            throw new InvalidOperationException(
                $"Pool de block IDs DYSC cheio ({_poolNextFreeOffset}+{count} ints, " +
                $"capacidade {_poolCapacityInts}) mesmo após compactar. " +
                "O warmup deve retargetar in-place ou reutilizar o cache linear residual.");
        int offset = _poolNextFreeOffset;
        _poolNextFreeOffset += count;
        return offset;
    }

    private void CompactPoolUnlocked()
    {
        var unique = new Dictionary<int, int[]>();
        foreach (var kvp in _cache)
        {
            int old = kvp.Value.Entry.BlockIdsPoolOffset;
            if (!unique.ContainsKey(old))
                unique[old] = kvp.Value.BlockIds;
        }

        var remap = new Dictionary<int, int>(unique.Count);
        int cursor = 0;
        foreach (var kvp in unique)
        {
            int[] ids = kvp.Value;
            if (cursor > _poolCapacityInts - ids.Length)
                throw new InvalidOperationException(
                    $"Compactação do pool DYSC excede a capacidade ({cursor}+{ids.Length} > {_poolCapacityInts}).");
            WriteBlockIdsToPool(cursor, ids);
            remap[kvp.Key] = cursor;
            cursor += ids.Length;
        }

        var names = new List<string>(_cache.Keys);
        foreach (var name in names)
        {
            var cached = _cache[name];
            var entry = cached.Entry;
            if (!remap.TryGetValue(entry.BlockIdsPoolOffset, out int neu) || neu == entry.BlockIdsPoolOffset)
                continue;
            entry.BlockIdsPoolOffset = neu;
            WriteEntry(cached.Slot, entry);
            _cache[name] = (cached.Slot, entry, cached.BlockIds);
        }

        _poolNextFreeOffset = cursor;
    }

    // ─── Remoção ──────────────────────────────────────────────────────────────

    /// <summary>Marca o slot como inativo (espaço no pool não é recuperado — use Defragment).</summary>
    public void Remove(string name)
    {
        _lock.EnterWriteLock();
        try
        {
            if (!_cache.TryGetValue(name, out var cached)) return;

            // Escreve entrada zerada no slot
            var empty = new DyscTensorEntry { IsActive = 0 };
            WriteEntry(cached.Slot, empty);

            _cache.Remove(name);
        }
        finally { _lock.ExitWriteLock(); }
    }

    // ─── Atualização de checksum ───────────────────────────────────────────────

    public void UpdateChecksum(string name, int checksum)
    {
        _lock.EnterWriteLock();
        try
        {
            if (!_cache.TryGetValue(name, out var cached)) return;
            var entry = cached.Entry;
            entry.Checksum = checksum;
            WriteEntry(cached.Slot, entry);
            _cache[name] = (cached.Slot, entry, cached.BlockIds);
        }
        finally { _lock.ExitWriteLock(); }
    }

    // ─── Sprint 18: Copy-on-Write (COW) e Snapshotting ─────────────────────────

    public bool IsBlockShared(int poolOffset)
    {
        _lock.EnterReadLock();
        try
        {
            return IsBlockSharedUnlocked(poolOffset);
        }
        finally { _lock.ExitReadLock(); }
    }

    private bool IsBlockSharedUnlocked(int poolOffset)
    {
        int count = 0;
        foreach (var kvp in _cache)
        {
            if (kvp.Value.Entry.BlockIdsPoolOffset == poolOffset)
                count++;
            if (count > 1) return true;
        }
        return false;
    }

    public void CloneEntry(string sourceName, string cloneName)
    {
        if (string.IsNullOrEmpty(cloneName)) throw new ArgumentException("Nome do clone vazio.");

        _lock.EnterWriteLock();
        try
        {
            if (!_cache.TryGetValue(sourceName, out var sourceCached))
                throw new KeyNotFoundException($"Tensor origem '{sourceName}' não encontrado.");
            
            if (_cache.ContainsKey(cloneName))
                throw new InvalidOperationException($"Clone '{cloneName}' já existe.");

            int slot = FindFreeSlot();
            if (slot < 0)
                throw new InvalidOperationException("Índice DYSC cheio. Limite de tensores atingido.");

            // Copia todos os dados da entrada origem, incluindo o BlockIdsPoolOffset!
            var clonedEntry = sourceCached.Entry;
            clonedEntry.SetName(cloneName);
            
            WriteEntry(slot, clonedEntry);
            _cache[cloneName] = (slot, clonedEntry, sourceCached.BlockIds);
        }
        finally { _lock.ExitWriteLock(); }
    }

    public void UpdateBlockIdsPoolOffset(string name, int[] newBlockIds)
    {
        if (newBlockIds == null || newBlockIds.Length == 0)
            throw new ArgumentException("newBlockIds vazio.", nameof(newBlockIds));

        _lock.EnterWriteLock();
        try
        {
            if (!_cache.TryGetValue(name, out var cached))
                throw new KeyNotFoundException($"Tensor '{name}' não encontrado.");

            var entry = cached.Entry;
            bool shared = IsBlockSharedUnlocked(entry.BlockIdsPoolOffset);
            bool fitsInPlace = !shared
                && entry.BlockIdsPoolOffset >= 0
                && newBlockIds.Length <= entry.BlockCount;

            int poolOffset;
            if (fitsInPlace)
            {
                // Reutiliza o slot do próprio tensor. O warmup do swap cache
                // retargeta 339 tensores (~232k IDs) — append sempre enche o
                // pool de 1 048 576 ints e corrompe embed_tokens.
                poolOffset = entry.BlockIdsPoolOffset;
                WriteBlockIdsToPool(poolOffset, newBlockIds);
            }
            else
            {
                poolOffset = AllocatePoolSpaceUnlocked(newBlockIds.Length);
                WriteBlockIdsToPool(poolOffset, newBlockIds);
            }

            entry.BlockIdsPoolOffset = poolOffset;
            entry.BlockCount = newBlockIds.Length;

            WriteEntry(cached.Slot, entry);
            _cache[name] = (cached.Slot, entry, newBlockIds);
        }
        finally { _lock.ExitWriteLock(); }
    }

    // ─── I/O interna ──────────────────────────────────────────────────────────

    private void WriteEntry(int slot, DyscTensorEntry entry)
    {
        long offset = _indexOffset + (long)slot * DyscConfig.IndexEntrySize;
        RandomAccess.Write(_handle, entry.ToBytes().AsSpan(), offset);
    }

    private int FindFreeSlot()
    {
        var buf = new byte[DyscConfig.IndexEntrySize];
        for (int slot = 0; slot < _indexSlotCount; slot++)
        {
            long offset = _indexOffset + (long)slot * DyscConfig.IndexEntrySize;
            RandomAccess.Read(_handle, buf.AsSpan(), offset);
            if (buf[0] == 0) return slot; // IsActive == 0 → livre
        }
        return -1;
    }

    private void WriteBlockIdsToPool(int poolOffset, int[] blockIds)
    {
        if (poolOffset < 0 || blockIds.Length > _poolCapacityInts - poolOffset)
            throw new InvalidOperationException(
                $"Pool de block IDs DYSC cheio ({poolOffset}+{blockIds.Length} ints, " +
                $"capacidade {_poolCapacityInts}). Overflow nesta região corrompe embed_tokens.");

        long fileOffset = _blockIdsPoolOffset + (long)poolOffset * sizeof(int);
        var  raw        = new byte[blockIds.Length * sizeof(int)];
        Buffer.BlockCopy(blockIds, 0, raw, 0, raw.Length);
        RandomAccess.Write(_handle, raw.AsSpan(), fileOffset);
    }

    private int[] ReadBlockIdsFromPool(int poolOffset, int blockCount)
    {
        long   fileOffset = _blockIdsPoolOffset + (long)poolOffset * sizeof(int);
        var    raw        = new byte[blockCount * sizeof(int)];
        RandomAccess.Read(_handle, raw.AsSpan(), fileOffset);
        var ids = new int[blockCount];
        Buffer.BlockCopy(raw, 0, ids, 0, raw.Length);
        return ids;
    }

    // ─── Dispose ──────────────────────────────────────────────────────────────

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _cache.Clear();
        _lock.Dispose();
    }
}
