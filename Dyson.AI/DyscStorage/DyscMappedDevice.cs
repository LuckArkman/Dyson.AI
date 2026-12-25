using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Threading;
using Microsoft.Win32.SafeHandles;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Dispositivo de acesso ao DYSC baseado em Memory-Mapped File (mmap Linux).
///
/// ═══════════════════════════════════════════════════════════════════════════
/// PRINCÍPIO: O modelo NUNCA é copiado para a RAM gerenciada do processo.
///
///   RandomAccess.Read() → copia blocos para byte[] na heap do .NET (RAM)
///   MemoryMappedFile    → o CPU acessa o endereço virtual mapeado para o
///                         arquivo. O kernel carrega apenas as páginas de
///                         4 KB necessárias (page fault), e as descarta ao
///                         receber MADV_DONTNEED.
///
/// CICLO DE UMA OPERAÇÃO DE TENSOR:
///   1. GetWeightHandle()  → Span aponta para endereço mmap do arquivo
///   2. CPU opera          → page faults carregam páginas de 4 KB do disco
///   3. handle.Dispose()   → ReleasePages() → madvise(MADV_DONTNEED)
///   4. Kernel reclaim      → páginas físicas devolvidas ao SO
///   5. VmRSS próximo de zero para pesos do modelo
/// ═══════════════════════════════════════════════════════════════════════════
/// </summary>
public sealed unsafe class DyscMappedDevice : IDisposable
{
    // ─── Estado ───────────────────────────────────────────────────────────────

    private readonly SafeFileHandle _fileHandle;
    private MemoryMappedFile           _mmf;
    private MemoryMappedViewAccessor   _view;
    private SafeMemoryMappedViewHandle _viewHandle;
    private byte*  _basePtr;
    private long   _capacityBytes;
    private readonly int    _blockSize;
    private readonly long   _dataOffset;
    private bool _disposed;

    public long CapacityBytes => _capacityBytes;

    /// <summary>
    /// Se true (padrão), Dispose libera páginas do modelo via MADV_DONTNEED imediato.
    /// </summary>
    public bool ReleasePagesOnDispose { get; set; } = true;

    /// <summary>
    /// Geração pinada: pesos ficam no page cache do OS (mmap, sem cópia no heap).
    /// Sem isso, DONTNEED por camada relê o modelo inteiro a cada token (~0.01 tok/s no 7B).
    /// Unpin no fim da geração devolve as páginas.
    /// </summary>
    public bool GenerationPinned { get; private set; }

    /// <summary>
    /// Janela deslizante de camada: durante a epoch, Dispose apenas registra blocos;
    /// <see cref="EndLayerWindow"/> faz MADV_DONTNEED de uma vez (modelo não fica na heap).
    /// Permite sobrepor compute da camada N com prefetch (WILLNEED) da N+1.
    /// </summary>
    private List<int[]>? _layerWindowBlocks;
    private long _layerWindowBytes;

    public bool IsLayerWindowActive => _layerWindowBlocks != null;
    public long LayerWindowResidentBytes => _layerWindowBytes;

    // ─── P/Invoke Linux ───────────────────────────────────────────────────────

    [DllImport(DyscLibC.Name, SetLastError = true, EntryPoint = "madvise")]
    private static extern int Madvise(void* addr, nuint length, int advice);

    [DllImport(DyscLibC.Name, SetLastError = true, EntryPoint = "msync")]
    private static extern int Msync(void* addr, nuint length, int flags);

    [DllImport(DyscLibC.Name, SetLastError = true, EntryPoint = "ftruncate")]
    private static extern int Ftruncate(int fd, long length);

    [DllImport(DyscLibC.Name, SetLastError = true, EntryPoint = "posix_fadvise")]
    private static extern int PosixFadvise(int fd, long offset, long len, int advice);

    [DllImport(DyscLibC.Name, SetLastError = true, EntryPoint = "mincore")]
    private static extern int Mincore(void* addr, nuint length, byte* vec);

    [DllImport(DyscLibC.Name, SetLastError = true, EntryPoint = "mlock")]
    private static extern int Mlock(void* addr, nuint len);

    [DllImport(DyscLibC.Name, SetLastError = true, EntryPoint = "munlock")]
    private static extern int Munlock(void* addr, nuint len);

    [DllImport(DyscLibC.Name, SetLastError = true, EntryPoint = "setrlimit")]
    private static extern int SetRlimit(int resource, in RLimit rlim);

    [StructLayout(LayoutKind.Sequential)]
    private struct RLimit
    {
        public ulong Cur;
        public ulong Max;
    }

    private const int MS_ASYNC = 1;
    private const int MS_SYNC  = 4;

    private const int MADV_NORMAL     = 0;
    private const int MADV_DONTNEED  = 4;
    private const int MADV_WILLNEED  = 3;
    private const int MADV_SEQUENTIAL = 2;
    private const int MADV_HUGEPAGE   = 14;
    private const int MADV_POPULATE_READ = 22;
    private const int POSIX_FADV_NORMAL = 0;
    private const int RLIMIT_MEMLOCK = 8;
    private const ulong RLIM_INFINITY = ~0UL;
    private const long PrefaultChunkBytes = 256L * 1024 * 1024;

    /// <summary>Evita que o JIT elimine as leituras de PrefaultResident (fallback).</summary>
    private volatile byte _prefaultSink;
    private int[]? _workingSetBlocks;
    private readonly object _keeperLock = new();
    private CancellationTokenSource? _keeperCts;
    private Thread? _keeperThread;
    private bool _workingSetMlocked;
    /// <summary>1 = NextToken em curso: o keeper não deve varrer os 2.88 GB em paralelo com o GEMM.</summary>
    private int _keeperPaused;
    private const int MaxGatherBytes = 64 * 1024 * 1024;
    /// <summary>True após o working set já ter sido medido ≥95% — evita mincore de 2.88 GB no prefill.</summary>
    private bool _workingSetResidentOk;

    // ─── Construtor ────────────────────────────────────────────────────────────

    public DyscMappedDevice(SafeFileHandle fileHandle, DyscConfig cfg)
    {
        _fileHandle = fileHandle;
        _blockSize  = cfg.BlockSizeBytes;
        _dataOffset = cfg.DataRegionOffset;
        _capacityBytes = cfg.CapacityBytes;
        Map(_capacityBytes);
        Console.WriteLine($"[DyscMappedDevice] 🗂️  mmap ativo | {DyscConfig.FormatSize(_capacityBytes)} | " +
                          $"blocos dados≈{(_capacityBytes - _dataOffset) / _blockSize}");
    }

    /// <summary>Expande o arquivo mapeado para <paramref name="newCapacityBytes"/> (somente crescimento).</summary>
    public void ExpandTo(long newCapacityBytes)
    {
        if (newCapacityBytes <= _capacityBytes) return;
        if (_disposed) throw new ObjectDisposedException(nameof(DyscMappedDevice));

        long previous = _capacityBytes;
        try
        {
            // Unmap ANTES de estender: escrever além do mmap (esp. NTFS3) gera EINVAL.
            Unmap();
            ExtendFile(newCapacityBytes);
            Map(newCapacityBytes);
            Console.WriteLine($"[DyscMappedDevice] 📈 mmap expandido: {DyscConfig.FormatSize(previous)} → {DyscConfig.FormatSize(newCapacityBytes)}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[DyscMappedDevice] ❌ Falha ao expandir mmap {DyscConfig.FormatSize(previous)} → {DyscConfig.FormatSize(newCapacityBytes)}: {ex}");
            // Tenta recuperar o mapa anterior se o remap falhou
            if (_mmf == null || _basePtr == null)
            {
                try { Map(previous); }
                catch (Exception recoverEx)
                {
                    throw new InvalidOperationException(
                        $"ExpandTo falhou e não foi possível remapear a capacidade anterior ({DyscConfig.FormatSize(previous)}).",
                        recoverEx);
                }
            }
            throw;
        }
    }

    /// <summary>Estende o arquivo no FS (ftruncate; fallback write-at-end).</summary>
    private void ExtendFile(long newCapacityBytes)
    {
        if (!_fileHandle.IsInvalid && Ftruncate(_fileHandle.DangerousGetHandle().ToInt32(), newCapacityBytes) == 0)
            return;

        Span<byte> pad = stackalloc byte[1] { 0 };
        RandomAccess.Write(_fileHandle, pad, newCapacityBytes - 1);
    }

    private void Map(long capacityBytes)
    {
        _mmf = MemoryMappedFile.CreateFromFile(
            fileHandle:     _fileHandle,
            mapName:        null,
            capacity:       capacityBytes,
            access:         MemoryMappedFileAccess.ReadWrite,
            inheritability: HandleInheritability.None,
            leaveOpen:      true);

        _view       = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.ReadWrite);
        _viewHandle = _view.SafeMemoryMappedViewHandle;

        byte* ptr = null;
        _viewHandle.AcquirePointer(ref ptr);
        _basePtr = ptr;
        _capacityBytes = capacityBytes;
        // Sem MADV_HUGEPAGE aqui: em volumes grandes/USB pode derrubar o processo.
    }

    private void Unmap()
    {
        StopWorkingSetKeeper();
        if (_workingSetMlocked && _workingSetBlocks != null && _basePtr != null)
        {
            ForEachContiguousRun(_workingSetBlocks, (start, run) =>
                Munlock(BlockPtr(start), (nuint)((long)run * _blockSize)));
            _workingSetMlocked = false;
        }
        try
        {
            if (_viewHandle != null && !_viewHandle.IsInvalid)
                _viewHandle.ReleasePointer();
        }
        catch { /* ignore */ }

        try { _view?.Dispose(); } catch { /* ignore */ }
        try { _mmf?.Dispose(); } catch { /* ignore */ }

        _view = null!;
        _mmf = null!;
        _viewHandle = null!;
        _basePtr = null;
    }

    // ─── Ponteiro de bloco ────────────────────────────────────────────────────

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private byte* BlockPtr(int blockId)
        => _basePtr + _dataOffset + (long)blockId * _blockSize;

    // ─── GetWeightHandle: acesso ZERO CÓPIA ao tensor ────────────────────────

    /// <summary>
    /// Retorna um <see cref="DyscWeightHandle"/> cujo Span aponta DIRETAMENTE
    /// para a região mapeada do arquivo DYSC — zero cópia para blocos contíguos.
    ///
    /// O kernel carrega as páginas de 4 KB necessárias sob demanda (page fault).
    /// Após Dispose(), as páginas são liberadas via MADV_DONTNEED.
    /// </summary>
    public DyscWeightHandle GetWeightHandle(int[] blockIds, int totalElements, DyscDataType dataType = DyscDataType.Float32, float quantScale = 1.0f)
    {
        if (blockIds == null || blockIds.Length == 0)
            throw new ArgumentException("blockIds vazio — o tensor não tem faixa no cache linear.", nameof(blockIds));

        if (IsContiguous(blockIds))
        {
            // Prefill: ponteiro no primeiro bloco + comprimento. Sem varrer o DYSC.
            void* ptr = BlockPtr(blockIds[0]);
            return new DyscWeightHandle(ptr, totalElements, blockIds, this, dataType, quantScale);
        }

        int nbytes = totalElements * ElementSize(dataType);
        if (nbytes > MaxGatherBytes)
        {
            throw new InvalidOperationException(
                $"[DyscMappedDevice] Tensor não-contíguo: {blockIds.Length} blocos, " +
                $"{DyscConfig.FormatSize(nbytes)}, first={blockIds[0]} last={blockIds[^1]}. " +
                "O prefill deve ler o cache linear (offsets do warmup), sem gather do disco virtual.");
        }

        // Só tensores pequenos (bias/norm). BF16/Int8 não passam pelo gather F32.
        if (dataType == DyscDataType.Float32)
            return new DyscWeightHandle(GatherBlocks(blockIds, totalElements), blockIds, this);
        return new DyscWeightHandle(GatherBlocksInt8(blockIds, nbytes), blockIds, this, quantScale);
    }

    /// <summary>first/last block ID e se a faixa é linear no cache aquecido.</summary>
    public static void DescribeBlocks(int[] blockIds, out int first, out int last, out bool contiguous)
    {
        if (blockIds == null || blockIds.Length == 0)
        {
            first = last = -1;
            contiguous = false;
            return;
        }
        first = blockIds[0];
        last = blockIds[^1];
        contiguous = IsContiguous(blockIds);
    }

    /// <summary>
    /// Retorna handle para uma fatia de tensor (ex: uma linha da tabela de embeddings).
    /// Zero cópia se a fatia está dentro de blocos contíguos (caso comum).
    /// </summary>
    public DyscWeightHandle GetWeightSliceHandle(int[] blockIds, int floatOffset, int floatCount, DyscDataType dataType = DyscDataType.Float32, float quantScale = 1.0f)
    {
        int elemSize = ElementSize(dataType);
        long byteOffset    = (long)floatOffset * elemSize;
        int  startBlockIdx = (int)(byteOffset / _blockSize);
        int  intraOffset   = (int)(byteOffset % _blockSize);
        int  bytesNeeded   = floatCount * elemSize;

        // Verifica contiguidade dos blocos necessários para a fatia
        int blocksNeeded = (intraOffset + bytesNeeded + _blockSize - 1) / _blockSize;
        bool contiguous  = true;
        for (int i = 1; i < blocksNeeded && (startBlockIdx + i) < blockIds.Length; i++)
            if (blockIds[startBlockIdx + i] != blockIds[startBlockIdx + i - 1] + 1)
                { contiguous = false; break; }

        // Só os blocos da fatia — Dispose → DONTNEED não toca o resto do tensor.
        int sliceBlockCount = Math.Min(blocksNeeded, Math.Max(0, blockIds.Length - startBlockIdx));
        int[] sliceBlockIds = new int[sliceBlockCount];
        Array.Copy(blockIds, startBlockIdx, sliceBlockIds, 0, sliceBlockCount);

        if (contiguous && startBlockIdx < blockIds.Length)
        {
            void* ptr = (void*)(BlockPtr(blockIds[startBlockIdx]) + intraOffset);
            return new DyscWeightHandle(ptr, floatCount, sliceBlockIds, this, dataType, quantScale);
        }

        // Fallback gather para o caso não-contíguo — só fatias pequenas.
        if (bytesNeeded > MaxGatherBytes)
        {
            throw new InvalidOperationException(
                $"[DyscMappedDevice] Fatia não-contígua: {sliceBlockCount} blocos, " +
                $"{DyscConfig.FormatSize(bytesNeeded)}. O prefill deve ler o cache linear.");
        }

        if (dataType == DyscDataType.Float32)
            return new DyscWeightHandle(GatherSlice(blockIds, floatOffset, floatCount), sliceBlockIds, this);
        else
            return new DyscWeightHandle(GatherSliceInt8(blockIds, floatOffset, floatCount), sliceBlockIds, this, quantScale);
    }

    // ─── Escrita direta no mmap ────────────────────────────────────────────────

    /// <summary>
    /// Escreve dados nos blocos do tensor diretamente via memória mapeada.
    /// Para blocos contíguos: cópia única e sem intermediários.
    /// </summary>
    public void WriteWeightDirect(int[] blockIds, ReadOnlySpan<float> data)
    {
        if (IsContiguous(blockIds))
        {
            var dst = new Span<float>((float*)BlockPtr(blockIds[0]), data.Length);
            data.CopyTo(dst);
            return;
        }
        ScatterBlocks(blockIds, data);
    }

    /// <summary>Escreve bytes brutos a partir de um offset (em bytes) nos blocos do tensor.</summary>
    public void WriteBytesDirect(int[] blockIds, long byteOffset, ReadOnlySpan<byte> data)
    {
        int written = 0;
        while (written < data.Length)
        {
            long abs = byteOffset + written;
            int blockIdx = (int)(abs / _blockSize);
            int intra = (int)(abs % _blockSize);
            if (blockIdx < 0 || blockIdx >= blockIds.Length)
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            int can = Math.Min(data.Length - written, _blockSize - intra);
            var dst = new Span<byte>(BlockPtr(blockIds[blockIdx]) + intra, can);
            data.Slice(written, can).CopyTo(dst);
            written += can;
        }
    }

    public static int ElementSize(DyscDataType dataType) => dataType switch
    {
        DyscDataType.Float32 => 4,
        DyscDataType.BFloat16 => 2,
        _ => 1
    };

    /// <summary>
    /// Escreve dados quantizados (Int8) nos blocos do tensor diretamente via memória mapeada.
    /// </summary>
    public void WriteWeightDirectInt8(int[] blockIds, ReadOnlySpan<byte> data)
    {
        if (IsContiguous(blockIds))
        {
            var dst = new Span<byte>((byte*)BlockPtr(blockIds[0]), data.Length);
            data.CopyTo(dst);
            return;
        }
        ScatterBlocksInt8(blockIds, data);
    }

    // ─── Zeragem de blocos ────────────────────────────────────────────────────

    public void ZeroBlocks(int[] blockIds)
    {
        foreach (int blockId in blockIds)
            new Span<byte>(BlockPtr(blockId), _blockSize).Clear();
    }

    // ─── Liberar páginas (MADV_DONTNEED) ─────────────────────────────────────

    /// <summary>Cópia mmap bloco-a-bloco (BF16/F32) sem materializar float[] na heap.</summary>
    public void CopyBlocksRaw(int[] sourceBlockIds, int[] targetBlockIds, int byteCount)
    {
        if (sourceBlockIds == null || targetBlockIds == null)
            throw new ArgumentNullException(sourceBlockIds == null ? nameof(sourceBlockIds) : nameof(targetBlockIds));
        if (byteCount <= 0) return;

        bool srcContig = IsContiguous(sourceBlockIds);
        bool tgtContig = IsContiguous(targetBlockIds);

        if (srcContig && tgtContig)
        {
            int chunkSize = 256 * 1024 * 1024; // 256 MB para máxima velocidade de I/O contíguo no hardware
            int copied = 0;
            while (copied < byteCount)
            {
                int currentChunk = Math.Min(chunkSize, byteCount - copied);
                byte* pSrc = BlockPtr(sourceBlockIds[0]) + copied;
                byte* pDst = BlockPtr(targetBlockIds[0]) + copied;
                
                var src = new ReadOnlySpan<byte>(pSrc, currentChunk);
                var dst = new Span<byte>(pDst, currentChunk);
                src.CopyTo(dst);
                copied += currentChunk;

                // MS_SYNC = 4 para garantir o flush. Em 256MB o disco atinge velocidade máxima.
                Msync(pDst, (nuint)currentChunk, 4);
                // Libera a RAM das páginas de origem
                Madvise(pSrc, (nuint)currentChunk, 4);

                Thread.Sleep(1);
            }
            return;
        }

        int written = 0;
        int si = 0, di = 0;
        int sIntra = 0, dIntra = 0;
        long lastLog = 0;
        int syncAccumulator = 0;
        byte* syncStartPtr = BlockPtr(targetBlockIds[0]); 

        while (written < byteCount)
        {
            if (si >= sourceBlockIds.Length || di >= targetBlockIds.Length)
                throw new ArgumentOutOfRangeException(nameof(byteCount), "Cópia excede os blocos de origem ou destino.");
            int canS = _blockSize - sIntra;
            int canD = _blockSize - dIntra;
            int n = Math.Min(byteCount - written, Math.Min(canS, canD));
            
            byte* pSrc = BlockPtr(sourceBlockIds[si]) + sIntra;
            byte* pDst = BlockPtr(targetBlockIds[di]) + dIntra;

            new ReadOnlySpan<byte>(pSrc, n).CopyTo(new Span<byte>(pDst, n));
            
            written += n;
            sIntra += n;
            dIntra += n;
            syncAccumulator += n;

            Madvise(pSrc, (nuint)n, 4);

            if (syncAccumulator >= 256 * 1024 * 1024 || written == byteCount)
            {
                Msync(syncStartPtr, (nuint)syncAccumulator, 4);
                syncAccumulator = 0;
                if (written < byteCount && di < targetBlockIds.Length)
                {
                    syncStartPtr = BlockPtr(targetBlockIds[di]) + dIntra;
                }
            }

            if (sIntra >= _blockSize) { si++; sIntra = 0; }
            if (dIntra >= _blockSize) { di++; dIntra = 0; }

            if (written - lastLog >= 64 * 1024 * 1024)
            {
                lastLog = written;
                Thread.Sleep(1);
            }
        }
    }

    public void ReleasePages(int[] blockIds)
    {
        if (GenerationPinned) return;
        AdviseBlocks(blockIds, MADV_DONTNEED);
    }

    /// <summary>
    /// Mantém as páginas mmap no cache do kernel durante um Generate (Zero-RAM:
    /// Span continua apontando ao arquivo; nada é copiado para float[] do heap).
    /// </summary>
    public void PinGeneration()
    {
        if (GenerationPinned) return;
        GenerationPinned = true;
        // Não usar MADV_SEQUENTIAL: o kernel descarta páginas já lidas e o decode
        // relê o modelo do disco. Os pesos ficam no page cache (mmap, sem heap).
        Console.WriteLine("[DyscMappedDevice] 📌 Geração pinada — page cache mmap entre tokens (sem heap dos pesos).");
    }

    /// <summary>Fim da geração: DONTNEED da região de dados (RSS do modelo cai).</summary>
    public void UnpinGeneration()
    {
        if (!GenerationPinned) return;
        GenerationPinned = false;
        EndLayerWindow();
        StopWorkingSetKeeper();
        AdviseDataRegion(MADV_DONTNEED);
        Console.WriteLine("[DyscMappedDevice] 📌 Geração encerrada — páginas do modelo devolvidas ao kernel.");
    }

    private void AdviseDataRegion(int advice)
    {
        long len = _capacityBytes - _dataOffset;
        if (len <= 0 || _basePtr == null) return;
        Madvise(_basePtr + _dataOffset, (nuint)len, advice);
    }

    /// <summary>madvise em runs contíguos (1 syscall por faixa, não por bloco de 64 KB).</summary>
    private void AdviseBlocks(int[] blockIds, int advice)
    {
        AdviseBlocksChunked(blockIds, advice, maxChunkBytes: 0);
    }

    private static void ForEachContiguousRun(int[] blockIds, Action<int, int> onRun)
    {
        if (blockIds == null || blockIds.Length == 0) return;
        int start = blockIds[0];
        int run = 1;
        for (int i = 1; i < blockIds.Length; i++)
        {
            if (blockIds[i] == start + run)
            {
                run++;
                continue;
            }
            onRun(start, run);
            start = blockIds[i];
            run = 1;
        }
        onRun(start, run);
    }

    /// <returns>false se algum madvise falhou (ex.: POPULATE_READ não suportado).</returns>
    private bool AdviseBlocksChunked(int[] blockIds, int advice, long maxChunkBytes)
    {
        if (blockIds == null || blockIds.Length == 0 || _basePtr == null) return false;
        int maxBlocks = maxChunkBytes > 0
            ? Math.Max(1, (int)(maxChunkBytes / _blockSize))
            : int.MaxValue;
        bool ok = true;
        int start = blockIds[0];
        int run = 1;
        for (int i = 1; i < blockIds.Length; i++)
        {
            if (blockIds[i] == start + run)
            {
                run++;
                continue;
            }
            if (!AdviseRun(start, run, advice, maxBlocks)) ok = false;
            start = blockIds[i];
            run = 1;
        }
        if (!AdviseRun(start, run, advice, maxBlocks)) ok = false;
        return ok;
    }

    private bool AdviseRun(int startBlock, int runBlocks, int advice, int maxBlocks)
    {
        int remaining = runBlocks;
        int at = startBlock;
        bool ok = true;
        while (remaining > 0)
        {
            int n = Math.Min(remaining, maxBlocks);
            if (Madvise(BlockPtr(at), (nuint)((long)n * _blockSize), advice) != 0)
                ok = false;
            at += n;
            remaining -= n;
        }
        return ok;
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.NoOptimization)]
    private void TouchPages(int[] blockIds)
    {
        const int page = 4096;
        byte acc = 0;
        int start = blockIds[0];
        int run = 1;
        for (int i = 1; i < blockIds.Length; i++)
        {
            if (blockIds[i] == start + run)
            {
                run++;
                continue;
            }
            acc ^= TouchRun(start, run, page);
            start = blockIds[i];
            run = 1;
        }
        acc ^= TouchRun(start, run, page);
        _prefaultSink = acc;
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.NoOptimization)]
    private byte TouchRun(int startBlock, int runBlocks, int page)
    {
        byte* p = BlockPtr(startBlock);
        long len = (long)runBlocks * _blockSize;
        byte acc = 0;
        for (long off = 0; off < len; off += page)
            acc ^= p[off];
        return acc;
    }

    /// <summary>Abre epoch de residência da camada (janela deslizante).</summary>
    public void BeginLayerWindow()
    {
        EndLayerWindow(); // segurança: fecha epoch anterior
        _layerWindowBlocks = new List<int[]>(64);
        _layerWindowBytes = 0;
    }

    /// <summary>
    /// Agenda ou libera páginas. Dentro da janela de camada: defere até EndLayerWindow.
    /// </summary>
    public void ScheduleReleasePages(int[] blockIds)
    {
        if (blockIds == null || blockIds.Length == 0) return;
        if (GenerationPinned) return;
        if (_layerWindowBlocks != null)
        {
            _layerWindowBlocks.Add(blockIds);
            _layerWindowBytes += (long)blockIds.Length * _blockSize;
            return;
        }
        ReleasePages(blockIds);
    }

    /// <summary>Fecha a janela da camada: MADV_DONTNEED de todos os blocos tocados.</summary>
    public void EndLayerWindow()
    {
        var blocks = _layerWindowBlocks;
        _layerWindowBlocks = null;
        _layerWindowBytes = 0;
        if (blocks == null) return;
        if (GenerationPinned) return;
        foreach (var ids in blocks)
            ReleasePages(ids);
    }

    /// <summary>
    /// Sincroniza fisicamente as páginas modificadas na RAM com o arquivo em disco.
    /// Utilizado pelo Background Writer para garantir a persistência dos pesos atualizados.
    /// </summary>
    public void FlushPages(int[] blockIds, bool async = false)
    {
        int flag = async ? MS_ASYNC : MS_SYNC;
        foreach (int blockId in blockIds)
        {
            Msync(BlockPtr(blockId), (nuint)_blockSize, flag);
        }
    }

    /// <summary>Pré-carrega blocos na RAM física antes do uso (otimização de latência).</summary>
    public void Prefetch(int[] blockIds)
    {
        AdviseBlocks(blockIds, MADV_WILLNEED);
    }

    /// <summary>
    /// Page-in bloqueante: o kernel espera as páginas no page cache.
    /// <see cref="Prefetch"/> usa MADV_WILLNEED, que é assíncrono — o primeiro
    /// prefill ainda faz major fault se o copy do warmup tiver expulsado o dest.
    /// Linux ≥5.14: MADV_POPULATE_READ; senão toca 1 byte por página de 4 KiB.
    /// </summary>
    /// <returns>true se POPULATE_READ cobriu a faixa; false se usou touch.</returns>
    public bool PrefaultResident(int[] blockIds)
    {
        if (blockIds == null || blockIds.Length == 0 || _basePtr == null) return true;
        AdviseBlocks(blockIds, MADV_WILLNEED);
        if (AdviseBlocksChunked(blockIds, MADV_POPULATE_READ, PrefaultChunkBytes))
            return true;
        TouchPages(blockIds);
        return false;
    }

    /// <summary>
    /// Marca a faixa aquecida como working set: tenta mlock; se o ulimit não
    /// deixar, um keeper toca 1 byte/página para o MGLRU não evictar a cauda
    /// enquanto o prefill percorre 0–8. Não usar MADV_RANDOM — no USB isso
    /// transforma cada token da 1ª resposta em faults 4 KiB sem readahead.
    /// </summary>
    public void MarkWorkingSetStable(int[] blockIds)
    {
        if (blockIds == null || blockIds.Length == 0 || _basePtr == null) return;
        _workingSetBlocks = blockIds;
        AdviseBlocks(blockIds, MADV_NORMAL);
        int fd = (int)_fileHandle.DangerousGetHandle();
        if (fd >= 0)
        {
            ForEachContiguousRun(blockIds, (start, run) =>
            {
                long offset = _dataOffset + (long)start * _blockSize;
                long len = (long)run * _blockSize;
                PosixFadvise(fd, offset, len, POSIX_FADV_NORMAL);
            });
        }

        if (TryMlockWorkingSet(blockIds))
        {
            StopWorkingSetKeeper();
            _workingSetResidentOk = true;
            Console.WriteLine("[DyscMappedDevice] 📌 working set mlock — páginas não podem ser evictadas.");
            return;
        }

        StartWorkingSetKeeper(blockIds);
    }

    /// <summary>
    /// Se o working set caiu, page-in sequencial ANTES do MatVec.
    /// Evita que cada token da 1ª resposta faça major fault no USB.
    /// </summary>
    public void EnsureWorkingSetResident(double minFraction = 0.95)
    {
        if (_workingSetBlocks == null || _workingSetBlocks.Length == 0 || _basePtr == null) return;
        if (_workingSetMlocked || _workingSetResidentOk) return;
        double frac = MeasureResidency(_workingSetBlocks);
        if (frac < 0) return;
        if (frac >= minFraction)
        {
            _workingSetResidentOk = true;
            return;
        }
        var sw = Stopwatch.StartNew();
        Console.WriteLine($"[DyscMappedDevice] working-set {frac * 100:0.0}% — page-in de reposição (sequencial, não por token)...");
        PrefaultResident(_workingSetBlocks);
        sw.Stop();
        double after = MeasureResidency(_workingSetBlocks);
        if (after >= minFraction)
            _workingSetResidentOk = true;
        Console.WriteLine($"[DyscMappedDevice] reposição {sw.ElapsedMilliseconds} ms | residente {after * 100:0.0}%");
    }

    private bool TryMlockWorkingSet(int[] blockIds)
    {
        try
        {
            var inf = new RLimit { Cur = RLIM_INFINITY, Max = RLIM_INFINITY };
            SetRlimit(RLIMIT_MEMLOCK, inf);
            bool ok = true;
            ForEachContiguousRun(blockIds, (start, run) =>
            {
                if (Mlock(BlockPtr(start), (nuint)((long)run * _blockSize)) != 0)
                    ok = false;
            });
            _workingSetMlocked = ok;
            if (!ok)
            {
                ForEachContiguousRun(blockIds, (start, run) =>
                    Munlock(BlockPtr(start), (nuint)((long)run * _blockSize)));
            }
            return ok;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[DyscMappedDevice] mlock indisponível: {ex.GetType().Name}: {ex.Message}");
            _workingSetMlocked = false;
            return false;
        }
    }

    public void StartWorkingSetKeeper(int[] blockIds)
    {
        StopWorkingSetKeeper();
        if (blockIds == null || blockIds.Length == 0) return;
        _workingSetBlocks = blockIds;
        Volatile.Write(ref _keeperPaused, 0);
        var cts = new CancellationTokenSource();
        _keeperCts = cts;
        var token = cts.Token;
        var thread = new Thread(() => KeeperLoop(blockIds, token))
        {
            IsBackground = true,
            Name = "DyscWorkingSetKeeper",
            Priority = ThreadPriority.BelowNormal
        };
        _keeperThread = thread;
        thread.Start();
        Console.WriteLine("[DyscMappedDevice] 🔄 Keeper do working set ativo — toca a faixa aquecida para não envelhecer no MGLRU.");
    }

    /// <summary>
    /// Pausa o keeper sem Join: o prefill lê só o mmap do tensor corrente.
    /// Não usar Stop/Start a cada token (Join de até 2 s).
    /// </summary>
    public void PauseWorkingSetKeeper()
        => Volatile.Write(ref _keeperPaused, 1);

    public void ResumeWorkingSetKeeper()
        => Volatile.Write(ref _keeperPaused, 0);

    public void StopWorkingSetKeeper()
    {
        Volatile.Write(ref _keeperPaused, 0);
        CancellationTokenSource? cts;
        Thread? thread;
        lock (_keeperLock)
        {
            cts = _keeperCts;
            _keeperCts = null;
            thread = _keeperThread;
            _keeperThread = null;
        }
        if (cts == null && thread == null) return;
        try { cts?.Cancel(); } catch { /* ignore */ }
        if (thread != null && thread.IsAlive && thread != Thread.CurrentThread)
            thread.Join(2000);
        cts?.Dispose();
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.NoOptimization)]
    private void KeeperLoop(int[] blockIds, CancellationToken token)
    {
        const int page = 4096;
        const int pauseCheckMask = (1 << 18) - 1; // a cada 256 KiB
        byte acc = 0;
        while (!token.IsCancellationRequested && !_disposed)
        {
            while (Volatile.Read(ref _keeperPaused) != 0
                   && !token.IsCancellationRequested && !_disposed)
            {
                try { token.WaitHandle.WaitOne(20); }
                catch (ObjectDisposedException) { return; }
            }
            if (token.IsCancellationRequested || _disposed) break;

            byte* basePtr = _basePtr;
            if (basePtr == null) break;
            ForEachContiguousRun(blockIds, (start, run) =>
            {
                if (token.IsCancellationRequested || _basePtr == null
                    || Volatile.Read(ref _keeperPaused) != 0)
                    return;
                byte* p = BlockPtr(start);
                long len = (long)run * _blockSize;
                for (long off = 0; off < len; off += page)
                {
                    acc ^= p[off];
                    if ((off & pauseCheckMask) == 0
                        && (token.IsCancellationRequested || Volatile.Read(ref _keeperPaused) != 0))
                        return;
                }
            });
            _prefaultSink = acc;
            try { token.WaitHandle.WaitOne(15); }
            catch (ObjectDisposedException) { break; }
        }
    }

    /// <summary>Fração de páginas de 4 KiB residentes (mincore). -1 se falhar.</summary>
    public double MeasureResidency(int[] blockIds)
    {
        if (blockIds == null || blockIds.Length == 0 || _basePtr == null) return -1;
        const int page = 4096;
        long total = 0, resident = 0;
        bool any = false;
        ForEachContiguousRun(blockIds, (start, run) =>
        {
            long len = (long)run * _blockSize;
            int pages = (int)(len / page);
            if (pages <= 0) return;
            var vec = new byte[pages];
            fixed (byte* p = vec)
            {
                if (Mincore(BlockPtr(start), (nuint)len, p) != 0)
                    return;
            }
            any = true;
            total += pages;
            for (int i = 0; i < pages; i++)
            {
                if ((vec[i] & 1) != 0)
                    resident++;
            }
        });
        if (!any || total == 0) return -1;
        return (double)resident / total;
    }

    public double MeasureWorkingSetResidency()
        => _workingSetBlocks == null ? -1 : MeasureResidency(_workingSetBlocks);

    public void PrefetchSlice(int[] blockIds, int floatOffset, int floatCount, DyscDataType dataType = DyscDataType.Float32)
    {
        long byteOffset    = (long)floatOffset * (dataType == DyscDataType.Float32 ? sizeof(float) : 1);
        int  startBlockIdx = (int)(byteOffset / _blockSize);
        int  intraOffset   = (int)(byteOffset % _blockSize);
        int  bytesNeeded   = floatCount * (dataType == DyscDataType.Float32 ? sizeof(float) : 1);
        int  blocksNeeded  = (intraOffset + bytesNeeded + _blockSize - 1) / _blockSize;

        for (int i = 0; i < blocksNeeded && (startBlockIdx + i) < blockIds.Length; i++)
        {
            Madvise(BlockPtr(blockIds[startBlockIdx + i]), (nuint)_blockSize, MADV_WILLNEED);
        }
    }

    // ─── ArgMax sem buffer na RAM ─────────────────────────────────────────────

    /// <summary>
    /// Calcula argmax diretamente nas páginas mapeadas, bloco a bloco.
    /// Nunca aloca um buffer do tamanho do vetor completo.
    /// Após processar cada bloco, libera as páginas fisicamente.
    /// </summary>
    public (int Index, float Value) ArgMaxMapped(int[] blockIds, int totalFloats)
    {
        int   globalIdx = 0;
        int   bestIdx   = 0;
        float bestVal   = float.NegativeInfinity;

        foreach (int blockId in blockIds)
        {
            if (globalIdx >= totalFloats) break;
            int floatsInBlock = Math.Min(_blockSize / sizeof(float), totalFloats - globalIdx);

            var span = new ReadOnlySpan<float>((float*)BlockPtr(blockId), floatsInBlock);
            for (int i = 0; i < floatsInBlock; i++)
            {
                if (span[i] > bestVal) { bestVal = span[i]; bestIdx = globalIdx + i; }
            }
            globalIdx += floatsInBlock;

            // Libera página logo após — não precisamos mais dela
            Madvise(BlockPtr(blockId), (nuint)_blockSize, MADV_DONTNEED);
        }

        return (bestIdx, bestVal);
    }

    // ─── SGD in-place com SIMD diretamente no mmap ───────────────────────────

    /// <summary>
    /// Aplica w[i] -= scale × grad[i] diretamente nas páginas mapeadas.
    /// Usa SIMD (Vector&lt;float&gt;) para máxima eficiência.
    /// Libera páginas após a atualização.
    /// </summary>
    public void AddScaleMapped(int[] blockIds, int totalFloats,
                               ReadOnlySpan<float> grad, float scale, bool evict = true)
    {
        int gradOffset = 0;
        int processed  = 0;
        int vLen       = Vector<float>.Count;
        var scaleVec   = new Vector<float>(scale);

        foreach (int blockId in blockIds)
        {
            if (processed >= totalFloats) break;
            int count  = Math.Min(_blockSize / sizeof(float), totalFloats - processed);
            var wSpan  = new Span<float>((float*)BlockPtr(blockId), count);
            var gSlice = grad.Slice(gradOffset, Math.Min(count, grad.Length - gradOffset));

            // SIMD loop
            int i = 0;
            for (; i <= count - vLen && i <= gSlice.Length - vLen; i += vLen)
            {
                var wv = new Vector<float>(wSpan.Slice(i));
                var gv = new Vector<float>(gSlice.Slice(i));
                (wv - scaleVec * gv).CopyTo(wSpan.Slice(i));
            }
            for (; i < gSlice.Length; i++)
                wSpan[i] -= scale * gSlice[i];

            // Libera a página após a atualização apenas se evict = true
            if (evict)
                Madvise(BlockPtr(blockId), (nuint)_blockSize, MADV_DONTNEED);
            processed  += count;
            gradOffset += count;
        }
    }

    // ─── Checksum ────────────────────────────────────────────────────────────

    public int ComputeChecksum(int[] blockIds, int totalFloats)
    {
        int totalBytes = totalFloats * sizeof(float);
        int processed  = 0;
        unchecked
        {
            int checksum = 0;
            foreach (int blockId in blockIds)
            {
                if (processed >= totalBytes) break;
                int toRead = Math.Min(_blockSize, totalBytes - processed);
                var span   = new ReadOnlySpan<byte>(BlockPtr(blockId), toRead);
                for (int i = 0; i < toRead; i++) checksum = checksum * 31 + span[i];
                processed += toRead;
            }
            return checksum;
        }
    }

    // ─── ReadSlice: para leitura de metadados (bitmap, índice, superblock) ───

    /// <summary>
    /// Lê bytes da região de metadados (fora da área de dados de blocos).
    /// Usado internamente pelo DyscBlockBitmap, DyscTensorIndex e DyscSuperBlock.
    /// </summary>
    public void ReadMetadata(long offset, Span<byte> dest)
        => new ReadOnlySpan<byte>(_basePtr + offset, dest.Length).CopyTo(dest);

    public void WriteMetadata(long offset, ReadOnlySpan<byte> src)
        => src.CopyTo(new Span<byte>(_basePtr + offset, src.Length));

    // ─── Helpers privados ─────────────────────────────────────────────────────

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsContiguous(int[] blockIds)
    {
        for (int i = 1; i < blockIds.Length; i++)
            if (blockIds[i] != blockIds[i - 1] + 1) return false;
        return true;
    }

    private float[] GatherBlocks(int[] blockIds, int totalFloats)
    {
        var buf = System.Buffers.ArrayPool<float>.Shared.Rent(totalFloats);
        var dst = MemoryMarshal.AsBytes(buf.AsSpan());
        int written = 0, totalBytes = totalFloats * sizeof(float);
        foreach (int blockId in blockIds)
        {
            if (written >= totalBytes) break;
            int toCopy = Math.Min(_blockSize, totalBytes - written);
            new ReadOnlySpan<byte>(BlockPtr(blockId), toCopy).CopyTo(dst.Slice(written));
            written += toCopy;
        }
        return buf;
    }

    private float[] GatherSlice(int[] blockIds, int floatOffset, int floatCount)
    {
        var buf = System.Buffers.ArrayPool<float>.Shared.Rent(floatCount);
        var dst = MemoryMarshal.AsBytes(buf.AsSpan());
        long byteOffset = (long)floatOffset * sizeof(float);
        int  bytesNeeded = floatCount * sizeof(float);
        int  startBlockIdx = (int)(byteOffset / _blockSize);
        int  intraOffset   = (int)(byteOffset % _blockSize);
        int  dstWritten = 0;
        for (int bi = startBlockIdx; bi < blockIds.Length && dstWritten < bytesNeeded; bi++)
        {
            int srcStart = (bi == startBlockIdx) ? intraOffset : 0;
            int toCopy   = Math.Min(_blockSize - srcStart, bytesNeeded - dstWritten);
            new ReadOnlySpan<byte>(BlockPtr(blockIds[bi]) + srcStart, toCopy).CopyTo(dst.Slice(dstWritten));
            dstWritten += toCopy;
        }
        return buf;
    }

    private byte[] GatherSliceInt8(int[] blockIds, int elementOffset, int elementCount)
    {
        var buf = System.Buffers.ArrayPool<byte>.Shared.Rent(elementCount);
        var dst = buf.AsSpan();
        long byteOffset = (long)elementOffset;
        int  bytesNeeded = elementCount;
        int  startBlockIdx = (int)(byteOffset / _blockSize);
        int  intraOffset   = (int)(byteOffset % _blockSize);
        int  dstWritten = 0;
        for (int bi = startBlockIdx; bi < blockIds.Length && dstWritten < bytesNeeded; bi++)
        {
            int srcStart = (bi == startBlockIdx) ? intraOffset : 0;
            int toCopy   = Math.Min(_blockSize - srcStart, bytesNeeded - dstWritten);
            new ReadOnlySpan<byte>(BlockPtr(blockIds[bi]) + srcStart, toCopy).CopyTo(dst.Slice(dstWritten));
            dstWritten += toCopy;
        }
        return buf;
    }

    private void ScatterBlocks(int[] blockIds, ReadOnlySpan<float> data)
    {
        var src = MemoryMarshal.AsBytes(data);
        int totalBytes = src.Length, written = 0;
        foreach (int blockId in blockIds)
        {
            if (written >= totalBytes) break;
            int toWrite = Math.Min(_blockSize, totalBytes - written);
            src.Slice(written, toWrite).CopyTo(new Span<byte>(BlockPtr(blockId), _blockSize));
            written += toWrite;
        }
    }

    private byte[] GatherBlocksInt8(int[] blockIds, int totalElements)
    {
        var buf = System.Buffers.ArrayPool<byte>.Shared.Rent(totalElements);
        var dst = buf.AsSpan();
        int written = 0, totalBytes = totalElements; // 1 byte per element
        foreach (int blockId in blockIds)
        {
            if (written >= totalBytes) break;
            int toCopy = Math.Min(_blockSize, totalBytes - written);
            new ReadOnlySpan<byte>(BlockPtr(blockId), toCopy).CopyTo(dst.Slice(written));
            written += toCopy;
        }
        return buf;
    }

    private void ScatterBlocksInt8(int[] blockIds, ReadOnlySpan<byte> src)
    {
        int totalBytes = src.Length, written = 0;
        foreach (int blockId in blockIds)
        {
            if (written >= totalBytes) break;
            int toWrite = Math.Min(_blockSize, totalBytes - written);
            src.Slice(written, toWrite).CopyTo(new Span<byte>(BlockPtr(blockId), _blockSize));
            written += toWrite;
        }
    }

    // ─── Dispose ──────────────────────────────────────────────────────────────

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        StopWorkingSetKeeper();
        Unmap();
        Console.WriteLine("[DyscMappedDevice] 🔒 mmap fechado e sincronizado.");
    }
}
