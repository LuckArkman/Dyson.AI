using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using Microsoft.Win32.SafeHandles;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Fachada principal do Neural Swap File (DYSC).
///
/// Orquestra todos os subsistemas:
///   SuperBlock → DyscBlockBitmap → DyscTensorIndex → DyscBlockDevice → DyscRegister
///
/// ARQUITETURA ANÁLOGA AO SWAP DO LINUX:
///   • O arquivo DYSC é o swap device
///   • Os blocos (64 KB cada) são as páginas swap
///   • O bitmap é o swap map (blocos livres/ocupados)
///   • O índice é a tabela de páginas (tensor → blocos)
///   • O registrador é o TLB (cache de localização sem dados)
///   • RandomAccess.Read/Write é o device I/O sem seek global
///
/// ISOLAMENTO DE INFERÊNCIA:
///   Toda a inferência ocorre dentro do DYSC. Pesos, ativações intermediárias e
///   logits de saída são lidos/escritos nos blocos do arquivo. Nada persiste
///   na RAM gerenciada após o scope de cada operação de camada.
///
/// Uso:
///   using var nsf = DyscContainer.Create(config);
///   nsf.WriteTensor("embedding", data, shape);
///   using var reg = nsf.GetRegister("embedding");
///   reg.Load("embedding");
///   using var buf = reg.Read();   // apenas este tensor, desta camada, neste momento
///   // ... computar ...
///   // buf.Dispose() → RAM zerada
/// </summary>
public sealed class DyscContainer : IDisposable
{
    // ─── Estado ────────────────────────────────────────────────────────────────

    private readonly DyscConfig          _cfg;
    private readonly SafeFileHandle     _handle;
    private readonly DyscBlockBitmap     _bitmap;
    private readonly DyscTensorIndex     _index;
    private readonly DyscBlockDevice     _device;
    private readonly DyscMappedDevice    _mapped;  // ← mmap: acesso ZERO CÓPIA aos tensores
    public DyscMappedDevice MappedDevice => _mapped;
    private DyscSuperBlock               _superBlock;
    private readonly ReaderWriterLockSlim _sbLock = new(LockRecursionPolicy.NoRecursion);
    private readonly object              _expandLock = new();
    private bool _disposed;

    // Pool de registradores reutilizáveis (evita alocação por operação de inferência)
    private readonly Stack<DyscRegister> _registerPool = new();
    private readonly object             _poolLock     = new();
    private const int RegisterPoolSize = 64; // 64 registradores disponíveis simultaneamente

    // ─── Factory: Create / Open ────────────────────────────────────────────────

    /// <summary>
    /// Cria um DYSC novo no caminho especificado pela configuração.
    /// Se o arquivo já existir, lança <see cref="IOException"/>.
    /// </summary>
    public static DyscContainer Create(DyscConfig config)
    {
        config.Validate();

        if (File.Exists(config.FilePath))
            throw new IOException($"DYSC já existe: {config.FilePath}. Use Open() para abrir.");

        Console.WriteLine($"[DYSC] 🆕 Criando Neural Swap File: {config.FilePath}");
        Console.WriteLine($"[DYSC]     Capacidade inicial: {DyscConfig.FormatSize(config.CapacityBytes)} | " +
                          $"Blocos: {config.TotalBlocks} × {config.BlockSizeBytes / 1024} KB | AutoExpand={config.AutoExpand}");

        var handle = File.OpenHandle(
            config.FilePath,
            FileMode.CreateNew,
            FileAccess.ReadWrite,
            FileShare.ReadWrite,
            FileOptions.RandomAccess);

        var nsf = new DyscContainer(config, handle);
        nsf.InitializeNew();
        return nsf;
    }

    /// <summary>
    /// Abre um DYSC existente. Valida o magic number e carrega os metadados.
    /// </summary>
    public static DyscContainer Open(DyscConfig config)
    {
        if (!File.Exists(config.FilePath))
            throw new FileNotFoundException($"DYSC não encontrado: {config.FilePath}");

        Console.WriteLine($"[DYSC] 📂 Abrindo Neural Swap File: {config.FilePath}");

        var handle = File.OpenHandle(
            config.FilePath,
            FileMode.Open,
            FileAccess.ReadWrite,
            FileShare.ReadWrite,
            FileOptions.RandomAccess);

        // Warm start: CapacityBytes do config (ex. inicial) NÃO pode ser menor que o arquivo.
        // MemoryMappedFile exige capacity >= file size. Layout vem do SuperBlock (v1/v2).
        long fileSize = RandomAccess.GetLength(handle);
        var peekBuf = new byte[DyscConfig.SuperBlockSize];
        RandomAccess.Read(handle, peekBuf.AsSpan(), DyscConfig.SuperBlockOffset);
        var peekSb = DyscSuperBlock.FromBytes(peekBuf);

        config.ApplyLayoutFromSuperBlock(peekSb.DataOffset, peekSb.FormatVersion);

        long onDiskCapacity = Math.Max(fileSize, peekSb.CapacityBytes);
        if (config.CapacityBytes < onDiskCapacity)
            config.CapacityBytes = onDiskCapacity;

        Console.WriteLine($"[DYSC] Layout: bitmap={DyscConfig.FormatSize(config.BitmapBytes)} | " +
                          $"indexSlots={config.IndexSlotCount} | dataOffset={DyscConfig.FormatSize(config.DataRegionOffset)} | " +
                          $"capacidade={DyscConfig.FormatSize(config.CapacityBytes)}");

        var nsf = new DyscContainer(config, handle);
        nsf.LoadExisting();
        return nsf;
    }

    /// <summary>
    /// Abre o DYSC se existir; caso contrário, cria um novo.
    /// </summary>
    public static DyscContainer OpenOrCreate(DyscConfig config)
        => File.Exists(config.FilePath) ? Open(config) : Create(config);

    // ─── Construtor privado ────────────────────────────────────────────────────

    private DyscContainer(DyscConfig config, SafeFileHandle handle)
    {
        _cfg    = config;
        _handle = handle;
        _device = new DyscBlockDevice(handle, config);
        _bitmap = new DyscBlockBitmap(handle, config.TotalBlocks, config.SecureZeroOnRelease, config.BitmapBytes);
        _index  = new DyscTensorIndex(handle, config.SecureZeroOnRelease, config);

        // DyscMappedDevice: abre o mesmo arquivo via mmap para acesso zero-cópia aos tensores
        _mapped = new DyscMappedDevice(_handle, config);

        // Pré-aloca pool de registradores
        for (int i = 0; i < RegisterPoolSize; i++)
            _registerPool.Push(new DyscRegister(_device, _index, config.SecureZeroOnRelease));
    }

    // ─── Inicialização ────────────────────────────────────────────────────────

    private void InitializeNew()
    {
        // Escreve SuperBlock
        _superBlock = DyscSuperBlock.Create(_cfg);
        FlushSuperBlock();

        // Inicializa bitmap (todos os blocos livres)
        _bitmap.Initialize();

        // Inicializa tabela de índice
        _index.Initialize();

        Console.WriteLine($"[DYSC] ✅ Novo DYSC inicializado. {_cfg.TotalBlocks} blocos disponíveis.");
    }

    /// <summary>
    /// Formata o arquivo DYSC existente, apagando logicamente todos os dados de execuções anteriores.
    /// Reseta o SuperBlock, o Bitmap e a Tabela de Índice.
    /// </summary>
    public void Format()
    {
        ThrowIfDisposed();
        Console.WriteLine("[DYSC] 🧹 Formatando DYSC (apagando logicamente tensores anteriores)...");
        InitializeNew();
    }

    private void LoadExisting()
    {
        // Lê e valida SuperBlock
        var sbBuf = new byte[DyscConfig.SuperBlockSize];
        RandomAccess.Read(_handle, sbBuf.AsSpan(), DyscConfig.SuperBlockOffset);
        _superBlock = DyscSuperBlock.FromBytes(sbBuf);

        if (!_superBlock.IsValidMagic())
            throw new InvalidDataException("DYSC inválido: magic number incorreto.");

        if (_superBlock.FormatVersion != DyscConfig.FormatVersionLegacy &&
            _superBlock.FormatVersion != DyscConfig.FormatVersionCurrent)
            throw new InvalidDataException(
                $"Versão do DYSC incompatível. Esperado: {DyscConfig.FormatVersionLegacy}/{DyscConfig.FormatVersionCurrent}, encontrado: {_superBlock.FormatVersion}.");

        // Sincroniza TotalBlocks do SuperBlock com a capacidade real do ficheiro
        if (_superBlock.TotalBlocks != _cfg.TotalBlocks || _superBlock.CapacityBytes != _cfg.CapacityBytes)
        {
            UpdateSuperBlock(sb =>
            {
                sb.TotalBlocks = _cfg.TotalBlocks;
                sb.CapacityBytes = _cfg.CapacityBytes;
                return sb;
            });
        }

        Console.WriteLine($"[DYSC] 📋 {_superBlock}");

        // Carrega bitmap e índice do arquivo
        _bitmap.Load();
        _index.Load(_superBlock.BlockIdsPoolUsed);

        Console.WriteLine($"[DYSC] ✅ DYSC carregado: {_index.Count} tensores | " +
                          $"{_bitmap.FreeBlocks()} blocos livres / {_cfg.TotalBlocks} total.");

        // Sprint 17: Journal Transacional - Crash Recovery
        var journal = new DyscJournal(this);
        journal.RecoverIfPending();
    }

    // ─── API pública: escrita e leitura de tensores ────────────────────────────

    /// <summary>
    /// Aloca espaço no contêiner para um tensor e retorna o handle (ponteiro mmap)
    /// permitindo a escrita direta no disco sem array intermediário (Zero-RAM).
    /// </summary>
    public static int BytesPerElement(DyscDataType dataType) => dataType switch
    {
        DyscDataType.Float32 => 4,
        DyscDataType.BFloat16 => 2,
        DyscDataType.Int8 => 1,
        DyscDataType.Int4 => 1,
        DyscDataType.Ternary158 => 1,
        _ => 4
    };

    /// <summary>
    /// Garante espaço (em blocos de dados) suficientes, expandindo o arquivo DYSC se AutoExpand=true.
    /// Sem teto fixo de aplicação: cresce em quanta até o espaço endereçável pelo bitmap / disco.
    /// </summary>
    public void EnsureCapacityForBlocks(int additionalBlocksNeeded)
    {
        ThrowIfDisposed();
        if (additionalBlocksNeeded <= 0) return;

        lock (_expandLock)
        {
            while (_bitmap.FreeBlocks() < additionalBlocksNeeded)
            {
                int free = _bitmap.FreeBlocks();
                int missing = additionalBlocksNeeded - free;
                int beforeBlocks = _cfg.TotalBlocks;
                Console.WriteLine($"[DYSC] 📈 Cache a esgotar-se: {free} blocos livres, precisa {additionalBlocksNeeded} " +
                                  $"(faltam {missing}) — expansão automática do disco virtual...");
                if (!GrowUnlocked(missing))
                    throw new InvalidOperationException(
                        $"DYSC sem espaço após expansão ({_bitmap.FreeBlocks()} livres, precisa {additionalBlocksNeeded}). " +
                        $"Capacidade {DyscConfig.FormatSize(_cfg.CapacityBytes)}.");
                if (_cfg.TotalBlocks <= beforeBlocks)
                    throw new InvalidOperationException(
                        $"DYSC não aumentou a capacidade ao expandir (continua com {beforeBlocks} blocos, " +
                        $"precisa {additionalBlocksNeeded} livres).");
            }
        }
    }

    /// <summary>
    /// Garante uma faixa <b>linear</b> de blocos livres. Enquanto o cache estiver
    /// esgotado ou fragmentado, o disco virtual cresce no fim do ficheiro até a
    /// faixa caber (pré-aquecimento contínuo).
    /// </summary>
    public void EnsureContiguousCapacity(int count)
    {
        ThrowIfDisposed();
        if (count <= 0) return;

        lock (_expandLock)
        {
            while (!_bitmap.HasContiguousFree(count))
            {
                int free = _bitmap.FreeBlocks();
                int beforeBlocks = _cfg.TotalBlocks;
                Console.WriteLine($"[DYSC] 📈 Cache sem faixa linear de {count} blocos " +
                                  $"(livres fragmentados={free}) — expansão automática do disco virtual...");
                if (!GrowUnlocked(count))
                    throw new InvalidOperationException(
                        $"DYSC não criou faixa contígua de {count} blocos após AutoExpand " +
                        $"(capacidade {DyscConfig.FormatSize(_cfg.CapacityBytes)}).");
                if (_cfg.TotalBlocks <= beforeBlocks)
                    throw new InvalidOperationException(
                        $"DYSC não aumentou a capacidade ao expandir (continua com {beforeBlocks} blocos).");
            }
        }
    }

    /// <returns>false se a capacidade não pôde crescer (teto do bitmap / AutoExpand off).</returns>
    private bool GrowUnlocked(int extraBlocks)
    {
        if (extraBlocks <= 0) return true;

        if (!_cfg.AutoExpand)
            throw new InvalidOperationException(
                $"DYSC sem espaço (precisa +{extraBlocks} blocos) e AutoExpand=false.");

        long growBytes = (long)extraBlocks * _cfg.BlockSizeBytes;
        long quantum = Math.Max(_cfg.ExpandQuantumBytes, growBytes);
        long newCapacity = _cfg.CapacityBytes + quantum;

        long dataBytes = newCapacity - _cfg.DataRegionOffset;
        long alignedData = ((dataBytes + _cfg.BlockSizeBytes - 1) / _cfg.BlockSizeBytes) * _cfg.BlockSizeBytes;
        newCapacity = _cfg.DataRegionOffset + alignedData;

        long maxAddressable = _cfg.MaxAddressableBytes;
        if (newCapacity > maxAddressable)
            newCapacity = maxAddressable;

        if (newCapacity <= _cfg.CapacityBytes)
            return false;

        int oldBlocks = _cfg.TotalBlocks;
        int newBlocks = (int)((newCapacity - _cfg.DataRegionOffset) / _cfg.BlockSizeBytes);
        Console.WriteLine($"[DYSC] 📈 Expandindo disco virtual: {DyscConfig.FormatSize(_cfg.CapacityBytes)} → {DyscConfig.FormatSize(newCapacity)} " +
                          $"(+{extraBlocks} blocos pedidos, {oldBlocks} → {newBlocks} blocos)");

        _mapped.ExpandTo(newCapacity);
        _cfg.CapacityBytes = newCapacity;
        _bitmap.SetTotalBlocks(_cfg.TotalBlocks);
        UpdateSuperBlock(sb =>
        {
            sb.CapacityBytes = newCapacity;
            sb.TotalBlocks = _cfg.TotalBlocks;
            return sb;
        });
        return true;
    }

    public DyscWeightHandle AllocateTensor(string name, int elementsNeeded, int[] shape, DyscDataType dataType = DyscDataType.Float32, float quantScale = 1.0f)
    {
        ThrowIfDisposed();
        int bytesPerElement = BytesPerElement(dataType);
        int blocksNeeded = (int)Math.Ceiling(((double)elementsNeeded * bytesPerElement) / _cfg.BlockSizeBytes);

        if (blocksNeeded > _cfg.MaxBlocksPerTensor)
            throw new ArgumentException($"Tensor muito grande: {blocksNeeded} blocos > máximo {_cfg.MaxBlocksPerTensor}.");

        if (_index.Contains(name))
            DeleteTensor(name);

        EnsureCapacityForBlocks(blocksNeeded);
        int[] blockIds = _bitmap.Allocate(blocksNeeded);
        
        // Checksum será atualizado depois, assumimos 0 por enquanto.
        _index.Add(name, blockIds, elementsNeeded, shape, 0, dataType, quantScale);
        UpdateSuperBlock(sb => { sb.TensorCount++; sb.BlockIdsPoolUsed = _index.PoolUsed; return sb; });

        return GetWeightHandle(name);
    }

    /// <summary>
    /// Persiste um tensor no DYSC, quantizando para INT8 se dataType == Int8.
    /// </summary>
    public void WriteTensor(string name, float[] data, int[] shape, DyscDataType dataType = DyscDataType.Float32)
    {
        ThrowIfDisposed();
        if (data == null || data.Length == 0) throw new ArgumentException("Data vazio.");

        int elementsNeeded = data.Length;
        int bytesPerElement = dataType == DyscDataType.Float32 ? sizeof(float) : 1;
        int blocksNeeded = (int)Math.Ceiling(((double)elementsNeeded * bytesPerElement) / _cfg.BlockSizeBytes);

        if (blocksNeeded > _cfg.MaxBlocksPerTensor)
            throw new ArgumentException($"Tensor muito grande: {blocksNeeded} blocos > máximo {_cfg.MaxBlocksPerTensor}.");

        // Remove existente se já houver
        if (_index.Contains(name))
            DeleteTensor(name);

        EnsureCapacityForBlocks(blocksNeeded);
        int[] blockIds = _bitmap.Allocate(blocksNeeded);

        float quantScale = 1.0f;
        int checksum = 0;

        if (dataType == DyscDataType.Float32)
        {
            _mapped.WriteWeightDirect(blockIds, data.AsSpan());
            checksum = _mapped.ComputeChecksum(blockIds, elementsNeeded);
        }
        else if (dataType == DyscDataType.Int8)
        {
            // Symmetric quantization
            float maxAbs = 0f;
            for (int i = 0; i < data.Length; i++)
            {
                float abs = Math.Abs(data[i]);
                if (abs > maxAbs) maxAbs = abs;
            }
            quantScale = maxAbs / 127f;
            if (quantScale == 0) quantScale = 1f; // Prevent div by zero

            byte[] quantized = new byte[data.Length];
            for (int i = 0; i < data.Length; i++)
            {
                quantized[i] = (byte)(sbyte)Math.Clamp(Math.Round(data[i] / quantScale), -127, 127);
            }
            
            _mapped.WriteWeightDirectInt8(blockIds, quantized.AsSpan());
            checksum = 0; // Simple checksum not implemented for INT8 yet
        }

        // Registra no índice
        _index.Add(name, blockIds, elementsNeeded, shape, checksum, dataType, quantScale);

        // Atualiza SuperBlock
        UpdateSuperBlock(sb => { sb.TensorCount++; sb.BlockIdsPoolUsed = _index.PoolUsed; return sb; });

        Console.WriteLine($"[DYSC] 💾 Tensor '{name}' gravado: {elementsNeeded:N0} elementos | " +
                          $"{blocksNeeded} blocos | {elementsNeeded * bytesPerElement / 1024.0:F1} KB");
    }

    /// <summary>
    /// Persiste um tensor a partir de ReadOnlySpan&lt;float&gt; — zero alocação de array intermediário.
    /// Escreve diretamente via mmap nos blocos do arquivo DYSC.
    /// Usado pelo DyscActivationCache para ativações e DyscConnectionGraph para contextos.
    /// </summary>
    public void WriteTensorSpan(string name, ReadOnlySpan<float> data, int[] shape, DyscDataType dataType = DyscDataType.Float32)
    {
        ThrowIfDisposed();
        if (data.IsEmpty) throw new ArgumentException("Data vazio.");

        int elementsNeeded = data.Length;
        int bytesPerElement = dataType == DyscDataType.Float32 ? sizeof(float) : 1;
        int blocksNeeded = (int)Math.Ceiling(((double)elementsNeeded * bytesPerElement) / _cfg.BlockSizeBytes);

        if (blocksNeeded > _cfg.MaxBlocksPerTensor)
            throw new ArgumentException($"Tensor muito grande: {blocksNeeded} blocos > máximo {_cfg.MaxBlocksPerTensor}.");

        if (_index.Contains(name))
            DeleteTensor(name);

        EnsureCapacityForBlocks(blocksNeeded);
        int[] blockIds = _bitmap.Allocate(blocksNeeded);

        float quantScale = 1.0f;
        int checksum = 0;

        if (dataType == DyscDataType.Float32)
        {
            _mapped.WriteWeightDirect(blockIds, data);
            checksum = _mapped.ComputeChecksum(blockIds, elementsNeeded);
        }
        else if (dataType == DyscDataType.Int8)
        {
            float maxAbs = 0f;
            for (int i = 0; i < data.Length; i++)
            {
                float abs = Math.Abs(data[i]);
                if (abs > maxAbs) maxAbs = abs;
            }
            quantScale = maxAbs / 127f;
            if (quantScale == 0) quantScale = 1f;

            byte[] quantized = new byte[data.Length];
            for (int i = 0; i < data.Length; i++)
            {
                quantized[i] = (byte)(sbyte)Math.Clamp(Math.Round(data[i] / quantScale), -127, 127);
            }
            
            _mapped.WriteWeightDirectInt8(blockIds, quantized.AsSpan());
        }

        _index.Add(name, blockIds, elementsNeeded, shape, checksum, dataType, quantScale);
        UpdateSuperBlock(sb => { sb.TensorCount++; sb.BlockIdsPoolUsed = _index.PoolUsed; return sb; });
    }

    /// <summary>
    /// Aloca um tensor Float32 e escreve <paramref name="data"/> a partir de <paramref name="floatOffset"/>.
    /// Se o tensor ainda não existir, aloca o espaço completo com <paramref name="totalElements"/> / <paramref name="shape"/>.
    /// </summary>
    public void WriteTensorChunk(string name, int floatOffset, ReadOnlySpan<float> data, int totalElements, int[] shape)
    {
        ThrowIfDisposed();
        if (data.IsEmpty) throw new ArgumentException("Data vazio.");
        if (floatOffset < 0 || floatOffset + data.Length > totalElements)
            throw new ArgumentOutOfRangeException(nameof(floatOffset));

        if (!_index.Contains(name))
        {
            using var alloc = AllocateTensor(name, totalElements, shape, DyscDataType.Float32);
        }

        using var slice = GetWeightSliceHandle(name, floatOffset, data.Length);
        data.CopyTo(slice.MutableSpan);
    }

    /// <summary>
    /// Escrita chunked de tensores BF16/bytes (elementOffset em elementos; data em bytes = n * bpe).
    /// </summary>
    public void WriteTensorBytesChunk(
        string name, int elementOffset, ReadOnlySpan<byte> data,
        int totalElements, int[] shape, DyscDataType dataType)
    {
        ThrowIfDisposed();
        int bpe = BytesPerElement(dataType);
        if (data.Length % bpe != 0)
            throw new ArgumentException("Tamanho do buffer incompatível com o DataType.");
        int elementCount = data.Length / bpe;
        if (elementOffset < 0 || elementOffset + elementCount > totalElements)
            throw new ArgumentOutOfRangeException(nameof(elementOffset));

        if (!_index.Contains(name))
        {
            using var alloc = AllocateTensor(name, totalElements, shape, dataType);
        }

        if (!_index.TryGet(name, out _, out var blockIds))
            throw new KeyNotFoundException(name);

        long byteOffset = (long)elementOffset * bpe;
        _mapped.WriteBytesDirect(blockIds, byteOffset, data);
    }

    /// <summary>
    /// Aloca espaço no DYSC para um tensor, registrando-o no índice.
    /// Retorna os blocos alocados. Ideal para inicialização ZERO-RAM direto no mmap.
    /// </summary>
    public void AllocateTensor(string name, int[] shape, int floatsNeeded)
    {
        ThrowIfDisposed();
        int blocksNeeded = (int)Math.Ceiling(((double)floatsNeeded * sizeof(float)) / _cfg.BlockSizeBytes);

        if (blocksNeeded > _cfg.MaxBlocksPerTensor)
            throw new ArgumentException($"Tensor muito grande: {blocksNeeded} blocos > máximo {_cfg.MaxBlocksPerTensor}.");

        if (_index.Contains(name))
            DeleteTensor(name);

        EnsureCapacityForBlocks(blocksNeeded);
        int[] blockIds = _bitmap.Allocate(blocksNeeded);
        
        // Zera os blocos recém-alocados para evitar lixo
        _mapped.ZeroBlocks(blockIds);
        
        _index.Add(name, blockIds, floatsNeeded, shape, checksum: 0);

        UpdateSuperBlock(sb => { sb.TensorCount++; sb.BlockIdsPoolUsed = _index.PoolUsed; return sb; });
    }

    /// <summary>
    /// [LEGADO] Lê um tensor do DYSC copiando para um DyscSecureBuffer na RAM.
    /// Prefira <see cref="GetWeightHandle"/> para acesso zero-cópia via mmap.
    /// </summary>
    public DyscSecureBuffer<float> ReadTensor(string name)
    {
        ThrowIfDisposed();
        if (!_index.TryGet(name, out var entry, out var blockIds))
            throw new KeyNotFoundException($"Tensor '{name}' não encontrado no DYSC.");
        return _device.ReadBlocksSecure(blockIds, entry.TotalFloats);
    }

    // ─── Acesso aos Ids dos Blocos Físicos (Usado pela Tabela de Alocação TAT) ───

    public int[] GetTensorBlockIds(string name)
    {
        _sbLock.EnterReadLock();
        try
        {
            if (!_index.TryGet(name, out var entry, out var blockIds))
                throw new KeyNotFoundException($"Tensor não encontrado: {name}");
            return blockIds;
        }
        finally { _sbLock.ExitReadLock(); }
    }

    // ─── Acesso a Handles (Zero-RAM Memory Mapped) ────────────────────────────

    /// <summary>
    /// Retorna um <see cref="DyscWeightHandle"/> cujo Span aponta DIRETAMENTE
    /// para a memória mapeada do arquivo DYSC (zero cópia para blocos contíguos).
    ///
    /// OBRIGATÓRIO: usar em bloco `using` para garantir MADV_DONTNEED no Dispose:
    ///   using var W = nsf.GetWeightHandle("layer_3/q_kernel");
    ///   // ... computar sobre W.Span ...
    ///   // W.Dispose() → kernel reclaim páginas físicas → VmRSS cai
    /// </summary>
    public DyscWeightHandle GetWeightHandle(string name)
    {
        if (name == null)
        {
            throw new ArgumentNullException(nameof(name), "O nome do tensor não pode ser nulo. Verifique se o DyscTensorManifest possui o mapeamento correto e se settings.ai foi carregado com sucesso.");
        }
        
        if (!_index.TryGet(name, out var entry, out var blockIds))
        {
            throw new KeyNotFoundException($"Tensor '{name}' não encontrado no DYSC.");
        }return _mapped.GetWeightHandle(blockIds, entry.TotalFloats, entry.DataType, entry.QuantizationScale);
    }

    /// <summary>
    /// Retorna handle para uma fatia de tensor (ex: linha da tabela de embeddings).
    /// Zero cópia para fatias dentro de blocos contíguos.
    ///
    /// Exemplo — EmbeddingLookup para token ID=42:
    ///   using var row = nsf.GetWeightSliceHandle(embName, 42 * hiddenSize, hiddenSize);
    ///   row.Span.CopyTo(hiddenState);
    ///   // row.Dispose() → MADV_DONTNEED
    /// </summary>
    public DyscWeightHandle GetWeightSliceHandle(string name, int floatOffset, int floatCount)
    {
        ThrowIfDisposed();
        if (!_index.TryGet(name, out var entry, out var blockIds))
            throw new KeyNotFoundException($"Tensor '{name}' não encontrado no DYSC.");
        if (floatOffset + floatCount > entry.TotalFloats)
            throw new ArgumentOutOfRangeException(nameof(floatOffset),
                $"Fatia [{floatOffset}..{floatOffset + floatCount}] fora do tensor ({entry.TotalFloats} floats).");
        return _mapped.GetWeightSliceHandle(blockIds, floatOffset, floatCount, entry.DataType, entry.QuantizationScale);
    }

    /// <summary>
    /// Lê shape e metadados de um tensor sem carregar os dados.
    /// </summary>
    public bool TryGetMeta(string name, out DyscTensorEntry meta, out int[] blockIds)
        => _index.TryGet(name, out meta, out blockIds);

    /// <summary>Só metadados (sem lista de blocos). Caminho quente da inferência.</summary>
    public bool TryGetEntry(string name, out DyscTensorEntry meta)
        => _index.TryGetEntry(name, out meta);

    /// <summary>
    /// Informa ao SO para pré-carregar as páginas do tensor na RAM física (MADV_WILLNEED).
    /// </summary>
    public void PrefetchTensor(string name)
    {
        ThrowIfDisposed();
        if (_index.TryGet(name, out _, out var blockIds))
            _mapped.Prefetch(blockIds);
    }

    public void PrefetchTensorSlice(string name, int floatOffset, int floatCount)
    {
        ThrowIfDisposed();
        if (_index.TryGet(name, out var entry, out var blockIds))
            _mapped.PrefetchSlice(blockIds, floatOffset, floatCount, entry.DataType);
    }

    // ─── API pública: registradores ───────────────────────────────────────────

    /// <summary>
    /// Obtém um registrador apontando para o tensor especificado.
    /// O registrador retornado deve ser liberado com <see cref="ReleaseRegister"/> após uso.
    ///
    /// Uso em inferência:
    ///   using var reg = nsf.AcquireRegister("layer_3/kernel");
    ///   using var buf = reg.Read();
    ///   // ...
    /// </summary>
    public DyscRegister AcquireRegister(string tensorName)
    {
        ThrowIfDisposed();
        DyscRegister reg;
        lock (_poolLock)
        {
            reg = _registerPool.Count > 0
                ? _registerPool.Pop()
                : new DyscRegister(_device, _index, _cfg.SecureZeroOnRelease);
        }
        reg.Load(tensorName);
        return reg;
    }

    /// <summary>
    /// Devolve o registrador ao pool (sem destruí-lo) para reuso.
    /// </summary>
    public void ReleaseRegister(DyscRegister reg)
    {
        if (reg == null) return;
        lock (_poolLock)
        {
            if (_registerPool.Count < RegisterPoolSize)
                _registerPool.Push(reg);
            else
                reg.Dispose();
        }
    }

    // ─── Tensores temporários (ativações de inferência) ───────────────────────

    /// <summary>
    /// Aloca espaço no DYSC para um tensor temporário de ativação.
    /// Retorna o nome interno usado para referenciar este tensor no DYSC.
    /// Use <see cref="FreeTempTensor"/> ao final da inferência.
    /// </summary>
    public string AllocateTempTensor(string nameHint, int floatCount, int[] shape)
    {
        ThrowIfDisposed();
        string name = $"__temp_{nameHint}_{Guid.NewGuid():N}";
        // Aloca com zeros
        var zeros = new float[floatCount];
        WriteTensor(name, zeros, shape);
        return name;
    }

    /// <summary>
    /// Zera e libera os blocos de um tensor temporário de ativação.
    /// Garante que ativações não permaneçam no arquivo após a inferência.
    /// </summary>
    public void FreeTempTensor(string tempName)
    {
        if (!_index.TryGet(tempName, out _, out var blockIds)) return;
        _device.ZeroBlocks(blockIds);   // sobrescreve blocos com zeros no disco
        DeleteTensor(tempName);         // libera no bitmap e índice
    }

    // ─── Deleção segura de tensor ─────────────────────────────────────────────

    /// <summary>
    /// Remove um tensor do DYSC. <paramref name="secureZero"/> grava zeros nos blocos
    /// (omitir no purge de .cache — são dezenas de GB).
    /// </summary>
    public void DeleteTensor(string name, bool secureZero = true)
    {
        ThrowIfDisposed();
        if (!_index.TryGet(name, out var entry, out var blockIds)) return;

        if (!_index.IsBlockShared(entry.BlockIdsPoolOffset))
        {
            if (secureZero && _cfg.SecureZeroOnRelease)
                _device.ZeroBlocks(blockIds);

            _bitmap.Free(blockIds);
        }
        else
        {
            Console.WriteLine($"[DYSC] COW: Blocos do tensor '{name}' mantidos (pertencem a um Snapshot).");
        }

        _index.Remove(name);

        UpdateSuperBlock(sb => { sb.TensorCount = Math.Max(0, sb.TensorCount - 1); return sb; });
    }

    public void PurgeTensorsWithPrefix(string prefix)
    {
        ThrowIfDisposed();
        var names = _index.ListTensorNames().Where(n => n.StartsWith(prefix, StringComparison.Ordinal)).ToList();
        foreach (var name in names)
            DeleteTensor(name, secureZero: false);
        if (names.Count > 0)
            Console.WriteLine($"[DYSC] 🧹 Purgados {names.Count} tensores '{prefix}*'.");
    }

    public void RebuildBitmapFromLiveTensors()
    {
        ThrowIfDisposed();
        var groups = new List<int[]>();
        foreach (var name in _index.ListTensorNames())
        {
            if (_index.TryGet(name, out _, out var ids))
                groups.Add(ids);
        }
        _bitmap.RebuildFromLiveBlocks(groups);
        Console.WriteLine($"[DYSC] Bitmap reconstruído a partir de {_index.Count} tensores vivos | " +
                          $"{_bitmap.FreeBlocks()} blocos livres / {_cfg.TotalBlocks}.");
    }

    public void RewindBlockIdPool()
    {
        ThrowIfDisposed();
        int used = _index.CompactPool();
        UpdateSuperBlock(sb => { sb.BlockIdsPoolUsed = used; sb.TensorCount = _index.Count; return sb; });
        Console.WriteLine($"[DYSC] Pool de block IDs compactado para {used} ints.");
    }

    public int[] AllocateDataBlocks(int count, bool preferContiguous = true)
    {
        ThrowIfDisposed();
        if (count <= 0) throw new ArgumentOutOfRangeException(nameof(count));

        InvalidOperationException? last = null;
        for (int attempt = 1; ; attempt++)
        {
            if (preferContiguous)
            {
                EnsureContiguousCapacity(count);
                var contig = _bitmap.TryAllocateContiguous(count);
                if (contig != null) return contig;
                Console.WriteLine($"[DYSC] ⚠️ Sem faixa contígua de {count} blocos após expansão " +
                                  $"(tentativa {attempt}) — a crescer o disco e repetir.");
            }

            try
            {
                EnsureCapacityForBlocks(count);
                return _bitmap.Allocate(count);
            }
            catch (InvalidOperationException ex)
            {
                last = ex;
                lock (_expandLock)
                {
                    int beforeBlocks = _cfg.TotalBlocks;
                    Console.WriteLine($"[DYSC] 📈 Alocação falhou com cache esgotado — expansão {attempt}...");
                    if (!GrowUnlocked(count) || _cfg.TotalBlocks <= beforeBlocks)
                        throw last;
                }
            }
        }
    }

    /// <summary>Devolve blocos de dados ao bitmap (ex.: origem fria após o cache linear estar gravado).</summary>
    public void ReleaseDataBlocks(int[] blockIds)
    {
        ThrowIfDisposed();
        if (blockIds == null || blockIds.Length == 0) return;
        _bitmap.Free(blockIds);
    }

    public void RegisterTensor(string name, int[] blockIds, int totalElements, int[] shape,
        DyscDataType dataType, float quantScale = 1f)
    {
        ThrowIfDisposed();
        if (_index.Contains(name))
            DeleteTensor(name, secureZero: false);
        _index.Add(name, blockIds, totalElements, shape, checksum: 0, dataType, quantScale);
        UpdateSuperBlock(sb => { sb.TensorCount++; sb.BlockIdsPoolUsed = _index.PoolUsed; return sb; });
    }

    /// <summary>
    /// Aponta um tensor já registado para outra lista de blocos (ex.: faixa linear
    /// do swap cache). O mapa em RAM é atualizado; o próximo GetWeightHandle
    /// não volta aos blocos frios da origem.
    /// </summary>
    public void RetargetTensorBlocks(string name, int[] newBlockIds)
    {
        ThrowIfDisposed();
        _index.UpdateBlockIdsPoolOffset(name, newBlockIds);
        UpdateSuperBlock(sb => { sb.BlockIdsPoolUsed = _index.PoolUsed; return sb; });
    }

    public void CopyTensorBytes(string sourceName, int[] destBlockIds)
    {
        ThrowIfDisposed();
        if (!_index.TryGet(sourceName, out var entry, out var srcIds))
            throw new KeyNotFoundException($"Tensor '{sourceName}' não encontrado no DYSC.");
        int bytes = entry.TotalFloats * BytesPerElement(entry.DataType);
        _mapped.CopyBlocksRaw(srcIds, destBlockIds, bytes);
    }

    // ─── Sprint 18: Snapshotting O(1) e Copy-On-Write (COW) ─────────────────

    /// <summary>
    /// Cria um Snapshot instantâneo (O(1)) do modelo.
    /// Todos os pesos originais ganham um clone no índice apontando para os mesmos blocos físicos.
    /// Ex: "layer_0/q_kernel" ganha um clone "layer_0/q_kernel@snapshotId".
    /// </summary>
    public void SnapshotModel(string snapshotId)
    {
        ThrowIfDisposed();
        var allTensors = _index.ListTensorNames();
        int count = 0;
        foreach (var name in allTensors)
        {
            // Pula variáveis de controle, temporárias ou snapshots anteriores
            if (name.Contains("@") || name.StartsWith("__temp_") || name == "__journal__") continue;
            
            _index.CloneEntry(name, $"{name}@{snapshotId}");
            count++;
        }
        
        UpdateSuperBlock(sb => { sb.TensorCount += count; return sb; });
        Console.WriteLine($"[DYSC] 📸 Snapshot '{snapshotId}' criado instantaneamente! {count} tensores espelhados via COW.");
    }

    /// <summary>
    /// Garante que o tensor especificado possua blocos exclusivos.
    /// Se os blocos estiverem sendo compartilhados com um Snapshot,
    /// aloca novos blocos, copia os dados via mmap e atualiza o tensor.
    /// Deve ser chamado ANTES de qualquer modificação in-place!
    /// </summary>
    public void EnsureCow(string name)
    {
        ThrowIfDisposed();
        if (!_index.TryGet(name, out var entry, out var blockIds)) return;

        // Se ninguém compartilha os blocos (IsBlockShared = false), a modificação in-place é segura.
        if (!_index.IsBlockShared(entry.BlockIdsPoolOffset)) return;

        Console.WriteLine($"[DYSC] COW: Quebrando compartilhamento do tensor '{name}' para escrita in-place...");

        int blocksNeeded = blockIds.Length;
        EnsureCapacityForBlocks(blocksNeeded);
        int[] newBlockIds = _bitmap.Allocate(blocksNeeded);

        // Copia rápida (zero-RAM no user space) direto pelo arquivo
        _device.CopyBlocksSecure(blockIds, newBlockIds, entry.TotalFloats);

        // Atualiza a entrada original (name) para apontar para os NOVOS blocos.
        // O Snapshot (@v1) continuará apontando para os antigos (blockIds).
        _index.UpdateBlockIdsPoolOffset(name, newBlockIds);
        
        UpdateSuperBlock(sb => { sb.BlockIdsPoolUsed = _index.PoolUsed; return sb; });
    }

    // ─── Leitura parcial / ArgMax / Atualização in-place ─────────────────────

    /// <summary>
    /// Lê apenas <paramref name="floatCount"/> floats a partir de <paramref name="floatOffset"/>
    /// sem carregar o tensor completo na RAM.
    /// Ideal para EmbeddingLookup linha-a-linha.
    /// </summary>
    public DyscSecureBuffer<float> ReadTensorSlice(string name, int floatOffset, int floatCount)
    {
        ThrowIfDisposed();
        if (!_index.TryGet(name, out var entry, out var blockIds))
            throw new KeyNotFoundException($"Tensor '{name}' não encontrado no DYSC.");
        if (floatOffset + floatCount > entry.TotalFloats)
            throw new ArgumentOutOfRangeException(nameof(floatOffset),
                $"Fatia [{floatOffset}..{floatOffset + floatCount}] fora do tensor ({entry.TotalFloats} floats).");
        return _device.ReadSliceSecure(blockIds, floatOffset, floatCount);
    }

    /// <summary>
    /// Calcula argmax de um tensor diretamente nas páginas mapeadas do DYSC,
    /// sem materializar o vetor completo na RAM.
    /// Retorna (índice do máximo, valor máximo).
    /// </summary>
    public (int Index, float Value) ArgMaxTensor(string name)
    {
        ThrowIfDisposed();
        if (!_index.TryGet(name, out var entry, out var blockIds))
            throw new KeyNotFoundException($"Tensor '{name}' não encontrado no DYSC.");
        return _mapped.ArgMaxMapped(blockIds, entry.TotalFloats);
    }

    /// <summary>
    /// Atualiza um tensor de peso in-place via mmap:
    ///   w[i] -= learningRate × grad[i]
    ///
    /// Opera bloco a bloco com SIMD diretamente na memória mapeada.
    /// Após cada bloco: MADV_DONTNEED libera as páginas físicas.
    /// </summary>
    public void UpdateWeightInPlace(string name, ReadOnlySpan<float> grad, float learningRate)
    {
        ThrowIfDisposed();
        if (!_index.TryGet(name, out var entry, out var blockIds))
            throw new KeyNotFoundException($"Tensor '{name}' não encontrado no DYSC.");
        if (grad.Length != entry.TotalFloats)
            throw new ArgumentException(
                $"Gradiente com {grad.Length} floats ≠ tensor '{name}' com {entry.TotalFloats} floats.");
        _mapped.AddScaleMapped(blockIds, entry.TotalFloats, grad, learningRate);
        // Atualiza checksum
        int checksum = _mapped.ComputeChecksum(blockIds, entry.TotalFloats);
        _index.UpdateChecksum(name, checksum);
    }

    /// <summary>
    /// Recalcula e atualiza o checksum de um tensor no índice.
    /// Útil quando o tensor foi modificado in-place através do MutableSpan do mmap.
    /// </summary>
    public void RecomputeChecksum(string name)
    {
        ThrowIfDisposed();
        if (!_index.TryGet(name, out var entry, out var blockIds))
            throw new KeyNotFoundException($"Tensor '{name}' não encontrado no DYSC.");
        int checksum = _mapped.ComputeChecksum(blockIds, entry.TotalFloats);
        _index.UpdateChecksum(name, checksum);
    }

    // ─── Métodos Wrapper de Compatibilidade ──────────────────────────────────
    
    public int BlockSizeBytes => _cfg.BlockSizeBytes;
    
    public bool Contains(string name) => _index.Contains(name);
    
    public void Add(string name, float[] data, int[] shape) => WriteTensor(name, data, shape);

    // ─── Estatísticas ─────────────────────────────────────────────────────────

    public DyscStats GetStats() => new()
    {
        TotalBlocks     = _cfg.TotalBlocks,
        FreeBlocks      = _bitmap.FreeBlocks(),
        UsedBlocks      = _bitmap.UsedBlocks(),
        TensorCount     = _index.Count,
        CapacityGB      = _cfg.CapacityBytes / (1024.0 * 1024 * 1024),
        BlockSizeKB     = _cfg.BlockSizeBytes / 1024,
        PoolUsed        = _index.PoolUsed,
        SecureZeroEnabled = _cfg.SecureZeroOnRelease
    };

    public IReadOnlyCollection<string> ListTensors() => _index.ListTensorNames();

    public string GetFilePath() => _cfg.FilePath;

    // ─── Helpers internos ─────────────────────────────────────────────────────

    private void FlushSuperBlock()
    {
        RandomAccess.Write(_handle, _superBlock.ToBytes().AsSpan(), DyscConfig.SuperBlockOffset);
    }

    private void UpdateSuperBlock(Func<DyscSuperBlock, DyscSuperBlock> update)
    {
        _sbLock.EnterWriteLock();
        try
        {
            _superBlock = update(_superBlock);
            _superBlock.LastUpdatedUtcTicks = DateTime.UtcNow.Ticks;
            FlushSuperBlock();
        }
        finally { _sbLock.ExitWriteLock(); }
    }

    // ─── API do Journal Transacional (Sprint 17) ──────────────────────────────

    public unsafe void SetJournalPending(string tensorName)
    {
        UpdateSuperBlock(sb => 
        {
            sb.JournalPending = 1;
            var bytes = System.Text.Encoding.UTF8.GetBytes(tensorName);
            int len = Math.Min(bytes.Length, 63);
            for (int i = 0; i < len; i++) sb.JournalTensorName[i] = bytes[i];
            sb.JournalTensorName[len] = 0; // null terminator
            return sb;
        });
    }

    public unsafe void ClearJournalPending()
    {
        UpdateSuperBlock(sb => 
        {
            sb.JournalPending = 0;
            return sb;
        });
    }

    public unsafe bool IsJournalPending(out string tensorName)
    {
        tensorName = string.Empty;
        if (_superBlock.JournalPending == 0) return false;
        
        int len = 0;
        fixed (byte* pName = _superBlock.JournalTensorName)
        {
            while (len < 64 && pName[len] != 0) len++;
            var span = new ReadOnlySpan<byte>(pName, len);
            tensorName = System.Text.Encoding.UTF8.GetString(span);
        }
        return true;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(DyscContainer));
    }

    // ─── Dispose ──────────────────────────────────────────────────────────────

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        // Flush final do SuperBlock
        try { FlushSuperBlock(); } catch { /* best effort */ }

        // Descarta registradores do pool
        lock (_poolLock)
        {
            while (_registerPool.Count > 0)
                _registerPool.Pop().Dispose();
        }

        _index.Dispose();
        _bitmap.Dispose();
        _mapped.Dispose();   // fecha o mmap
        _handle.Dispose();
        _sbLock.Dispose();

        Console.WriteLine("[DYSC] 🔒 Neural Swap File fechado e sincronizado.");
    }
}

/// <summary>Estatísticas de uso do DYSC.</summary>
public sealed record DyscStats
{
    public int    TotalBlocks     { get; init; }
    public int    FreeBlocks      { get; init; }
    public int    UsedBlocks      { get; init; }
    public int    TensorCount     { get; init; }
    public double CapacityGB      { get; init; }
    public int    BlockSizeKB     { get; init; }
    public int    PoolUsed        { get; init; }
    public bool   SecureZeroEnabled { get; init; }

    public double UsedPercent  => TotalBlocks > 0 ? (double)UsedBlocks / TotalBlocks * 100 : 0;
    public double FreeGB       => (double)FreeBlocks  * BlockSizeKB / (1024 * 1024);
    public double UsedGB       => (double)UsedBlocks  * BlockSizeKB / (1024 * 1024);

    public override string ToString() =>
        $"DYSC Stats: {TensorCount} tensores | {UsedGB:F2} GB usados / {CapacityGB:F0} GB total " +
        $"({UsedPercent:F1}%) | secureZero={SecureZeroEnabled}";
}
