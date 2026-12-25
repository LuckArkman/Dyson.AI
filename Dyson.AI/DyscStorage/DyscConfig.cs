using System;
using System.IO;

namespace Galileu.Node.DyscStorage;

public enum DyscMediaProfile
{
    HDD,
    SATA_SSD,
    NVME_SSD
}

/// <summary>
/// Configuração do Neural Swap File (DYSC).
///
/// Capacidade NÃO é um teto fixo de aplicação: o arquivo nasce pequeno e cresce
/// via AutoExpand até o espaço livre do volume (limitado só pelo bitmap físico).
///
/// Layout (offsets derivados de BitmapBytes + IndexSlotCount):
/// ┌────────────────────────────────────────────────────────────┐
/// │  SuperBlock     4 KB                                       │
/// │  BlockBitmap    BitmapBytes                                │
/// │  TensorIndex    IndexSlotCount × 256 B                     │
/// │  BlockIdsPool   4 MB                                       │
/// │  DataBlocks     restante (cresce sob demanda)              │
/// └────────────────────────────────────────────────────────────┘
/// </summary>
public sealed record DyscConfig
{
    public const int SuperBlockOffset = 0;
    public const int SuperBlockSize   = 4_096;
    public const int BitmapOffset     = SuperBlockOffset + SuperBlockSize; // 4096

    public const int IndexEntrySize = 256;
    public const int BlockIdsPoolSize = 4 * 1024 * 1024;

    // ─── Layout legado (ficheiros já ingeridos, ex. Qwen3) ─────────────────────
    public const int LegacyBitmapSize     = 256 * 1024;
    public const int LegacyIndexCapacity  = 20_480;

    // ─── Layout atual (ficheiros novos — MoE/Coi de capacidades distintas) ─────
    /// <summary>32 MB de bitmap ≈ 268M blocos ≈ 16 TB @ 64 KB (endereçamento, não teto de app).</summary>
    public const int DefaultBitmapSize    = 32 * 1024 * 1024;
    public const int DefaultIndexCapacity = 65_536;

    public const uint FormatVersionLegacy  = 1u;
    public const uint FormatVersionCurrent = 2u;
    public const uint FormatVersion = FormatVersionCurrent;

    public static readonly byte[] MagicBytes = new byte[] { (byte)'N', (byte)'S', (byte)'F', (byte)'!' };

    public static long ComputeDataOffset(int bitmapBytes, int indexCapacity)
        => BitmapOffset + (long)bitmapBytes + (long)indexCapacity * IndexEntrySize + BlockIdsPoolSize;

    public static readonly long LegacyDataOffset =
        ComputeDataOffset(LegacyBitmapSize, LegacyIndexCapacity);

    public static readonly long DefaultDataOffset =
        ComputeDataOffset(DefaultBitmapSize, DefaultIndexCapacity);

    /// <summary>Capacidade inicial = metadados do layout atual + 64 MB de dados.</summary>
    public static long DefaultInitialCapacityBytes => DefaultDataOffset + 64L * 1024 * 1024;

    public string FilePath { get; init; } =
        "/run/media/mplopes/Novo volume/AIswap/galileu.nsf";

    /// <summary>Capacidade atual do arquivo (sincronizada no Open; cresce no Expand).</summary>
    public long CapacityBytes { get; set; } = DefaultInitialCapacityBytes;

    public bool AutoExpand { get; init; } = true;

    public long ExpandQuantumBytes { get; init; } = 2L * 1024 * 1024 * 1024;

    public int BlockSizeBytes { get; init; } = 65536;

    public DyscMediaProfile MediaProfile { get; set; } = DyscMediaProfile.NVME_SSD;
    public int MaxConcurrentReaders { get; set; } = 16;
    public int PrefetchDepth { get; set; } = 4;

    public int BitmapBytes { get; set; } = DefaultBitmapSize;
    public int IndexSlotCount { get; set; } = DefaultIndexCapacity;
    public long DataRegionOffset { get; set; } = DefaultDataOffset;

    public int IndexBytes => IndexSlotCount * IndexEntrySize;
    public int IndexRegionOffset => BitmapOffset + BitmapBytes;
    public int BlockIdsPoolRegionOffset => IndexRegionOffset + IndexBytes;

    /// <summary>Offset da região de dados neste ficheiro.</summary>
    public long DataOffset => DataRegionOffset;

    public int MaxTensors { get; init; } = DefaultIndexCapacity;
    public int MaxBlocksPerTensor { get; init; } = 16_777_216;
    public bool SecureZeroOnRelease { get; init; } = true;

    public int TotalBlocks =>
        CapacityBytes <= DataRegionOffset
            ? 0
            : (int)((CapacityBytes - DataRegionOffset) / BlockSizeBytes);

    public long MaxAddressableBytes =>
        DataRegionOffset + (long)BitmapBytes * 8 * BlockSizeBytes;

    public void ApplyLegacyLayout()
    {
        BitmapBytes = LegacyBitmapSize;
        IndexSlotCount = LegacyIndexCapacity;
        DataRegionOffset = LegacyDataOffset;
    }

    public void ApplyCurrentLayout()
    {
        BitmapBytes = DefaultBitmapSize;
        IndexSlotCount = DefaultIndexCapacity;
        DataRegionOffset = DefaultDataOffset;
    }

    /// <summary>Deriva layout a partir do SuperBlock (compatível com v1 e v2).</summary>
    public void ApplyLayoutFromSuperBlock(long dataOffset, uint formatVersion)
    {
        if (formatVersion <= FormatVersionLegacy || dataOffset == LegacyDataOffset)
        {
            ApplyLegacyLayout();
            if (dataOffset > 0)
                DataRegionOffset = dataOffset;
            return;
        }

        ApplyCurrentLayout();
        if (dataOffset > 0)
            DataRegionOffset = dataOffset;
    }

    public void AutoDetectMediaProfile()
    {
        try
        {
            if (FilePath.Contains("nvme", StringComparison.OrdinalIgnoreCase))
            {
                MediaProfile = DyscMediaProfile.NVME_SSD;
                MaxConcurrentReaders = 32;
                PrefetchDepth = 8;
                Console.WriteLine("[DyscConfig] 🚀 Mídia NVMe detectada. Paralelismo máximo (32 leitores).");
            }
            else
            {
                MediaProfile = DyscMediaProfile.SATA_SSD;
                MaxConcurrentReaders = 16;
                PrefetchDepth = 4;
                Console.WriteLine("[DyscConfig] 💽 Mídia padrão SSD (SATA). Paralelismo ajustado (16 leitores).");
            }
        }
        catch
        {
            MediaProfile = DyscMediaProfile.SATA_SSD;
        }
    }

    public void Validate()
    {
        if (BlockSizeBytes <= 0 || (BlockSizeBytes & (BlockSizeBytes - 1)) != 0)
            throw new ArgumentException("BlockSizeBytes deve ser potência de 2.");
        if (IndexSlotCount <= 0 || IndexSlotCount > DefaultIndexCapacity)
            throw new ArgumentException($"IndexSlotCount deve ser entre 1 e {DefaultIndexCapacity}.");
        if (MaxTensors <= 0 || MaxTensors > IndexSlotCount)
            throw new ArgumentException($"MaxTensors deve ser entre 1 e {IndexSlotCount}.");
        if (BitmapBytes <= 0)
            throw new ArgumentException("BitmapBytes inválido.");
        if (CapacityBytes < DataRegionOffset + (long)BlockSizeBytes * 2)
            throw new ArgumentException(
                $"Capacidade insuficiente ({CapacityBytes} bytes). Mínimo: {DataRegionOffset + BlockSizeBytes * 2} bytes.");

        var dir = Path.GetDirectoryName(FilePath);
        if (dir != null && !Directory.Exists(dir))
            Directory.CreateDirectory(dir);
    }

    public static string FormatSize(long bytes)
    {
        if (bytes >= 1L << 30) return $"{bytes / (double)(1L << 30):F2} GB";
        if (bytes >= 1L << 20) return $"{bytes / (double)(1L << 20):F2} MB";
        if (bytes >= 1L << 10) return $"{bytes / (double)(1L << 10):F1} KB";
        return $"{bytes} B";
    }
}
