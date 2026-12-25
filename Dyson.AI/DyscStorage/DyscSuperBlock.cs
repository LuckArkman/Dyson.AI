using System;
using System.Runtime.InteropServices;
using System.Text;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Cabeçalho binário do arquivo DYSC (Neural Swap File).
/// Ocupa exatamente os primeiros 4096 bytes do arquivo.
///
/// Estrutura em disco:
///   [0-3]    Magic: "DYSC!"
///   [4-7]    FormatVersion (uint32)
///   [8-11]   BlockSizeBytes (int32)
///   [12-15]  TotalBlocks (int32)
///   [16-23]  DataOffset (int64)
///   [24-27]  TensorCount (int32) — número de tensores armazenados atualmente
///   [28-35]  CapacityBytes (int64)
///   [36-43]  CreatedAtUtcTicks (int64)
///   [44-51]  LastUpdatedUtcTicks (int64)
///   [52-55]  BlockIdsPoolUsed (int32) — entradas usadas no pool
///   [56-59]  Flags (uint32) — bit0=secureZero, bit1=compressEnabled
///   [60]     JournalPending (byte) — 1 se há um crash recovery pendente
///   [61-124] JournalTensorName (64 bytes) — nome do tensor base no journal
///   [125-4095] Padding (zeros)
/// </summary>
[StructLayout(LayoutKind.Sequential, Pack = 1, Size = 4096)]
public unsafe struct DyscSuperBlock
{
    // ─── Identificação ────────────────────────────────────────────────────────

    private fixed byte _magic[4];          // "DYSC!"
    public  uint  FormatVersion;           // versão do formato
    public  int   BlockSizeBytes;          // tamanho de cada bloco (64 KB)
    public  int   TotalBlocks;             // total de blocos de dados disponíveis
    public  long  DataOffset;             // offset onde blocos de dados começam
    public  int   TensorCount;            // tensores registrados no índice
    public  long  CapacityBytes;          // capacidade máxima em bytes
    public  long  CreatedAtUtcTicks;       // DateTime.UtcNow.Ticks no momento da criação
    public  long  LastUpdatedUtcTicks;     // DateTime.UtcNow.Ticks na última escrita
    public  int   BlockIdsPoolUsed;        // número de int32 usados no pool de block IDs
    public  uint  Flags;                   // bit0=secureZero, bit1=compressão habilitada
    public  byte  JournalPending;          // 1 = transação pendente (Crash Recovery necessário)
    public  fixed byte JournalTensorName[64]; // nome do tensor em backup (UTF-8)

    // ─── Inicialização ────────────────────────────────────────────────────────

    public static unsafe DyscSuperBlock Create(DyscConfig cfg)
    {
        var sb = new DyscSuperBlock();
        sb.SetMagic();
        sb.FormatVersion         = DyscConfig.FormatVersion;
        sb.BlockSizeBytes        = cfg.BlockSizeBytes;
        sb.TotalBlocks           = cfg.TotalBlocks;
        sb.DataOffset            = cfg.DataRegionOffset;
        sb.TensorCount           = 0;
        sb.CapacityBytes         = cfg.CapacityBytes;
        sb.CreatedAtUtcTicks     = DateTime.UtcNow.Ticks;
        sb.LastUpdatedUtcTicks   = DateTime.UtcNow.Ticks;
        sb.BlockIdsPoolUsed      = 0;
        sb.Flags                 = cfg.SecureZeroOnRelease ? 1u : 0u;
        sb.JournalPending        = 0;
        return sb;
    }

    // ─── Magic ────────────────────────────────────────────────────────────────

    public unsafe void SetMagic()
    {
        fixed (byte* p = _magic)
        {
            p[0] = (byte)'N';
            p[1] = (byte)'S';
            p[2] = (byte)'F';
            p[3] = (byte)'!';
        }
    }

    public unsafe bool IsValidMagic()
    {
        fixed (byte* p = _magic)
            return p[0] == 'N' && p[1] == 'S' && p[2] == 'F' && p[3] == '!';
    }

    // ─── Flags ────────────────────────────────────────────────────────────────

    public bool SecureZeroEnabled   => (Flags & 1u) != 0;
    public bool CompressionEnabled  => (Flags & 2u) != 0;

    // ─── Serialização ─────────────────────────────────────────────────────────

    /// <summary>Serializa o SuperBlock em um buffer de 4096 bytes.</summary>
    public unsafe byte[] ToBytes()
    {
        var buf = new byte[DyscConfig.SuperBlockSize];
        fixed (DyscSuperBlock* pSb = &this)
        fixed (byte* pBuf = buf)
        {
            Buffer.MemoryCopy(pSb, pBuf, DyscConfig.SuperBlockSize, sizeof(DyscSuperBlock));
        }
        return buf;
    }

    /// <summary>Desserializa um SuperBlock a partir de um buffer de 4096 bytes.</summary>
    public static unsafe DyscSuperBlock FromBytes(byte[] buf)
    {
        if (buf.Length < DyscConfig.SuperBlockSize)
            throw new InvalidOperationException($"Buffer deve ter ao menos {DyscConfig.SuperBlockSize} bytes.");
        DyscSuperBlock sb;
        fixed (byte* pBuf = buf)
        {
            Buffer.MemoryCopy(pBuf, &sb, sizeof(DyscSuperBlock), sizeof(DyscSuperBlock));
        }
        return sb;
    }

    public override string ToString() =>
        $"DYSC v{FormatVersion} | blocks={TotalBlocks} ({BlockSizeBytes/1024}KB each) | " +
        $"tensors={TensorCount} | capacity={CapacityBytes / (1024L*1024*1024)}GB | " +
        $"secureZero={SecureZeroEnabled}";
}
