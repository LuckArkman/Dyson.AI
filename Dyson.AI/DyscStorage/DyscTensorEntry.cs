using System;
using System.Runtime.InteropServices;
using System.Text;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Entrada do índice de tensores no DYSC.
/// Tamanho fixo: 256 bytes por entrada, layout binário exato.
///
/// Estrutura em disco (256 bytes):
///   [0]      IsActive (byte) — 1 = ativo, 0 = livre/deletado
///   [1]      Rank (byte) — número de dimensões (max 8)
///   [2-3]    Padding
///   [4-7]    NameHash (int32) — hash rápido para busca sem comparar strings
///   [8-11]   TotalFloats (int32) — total de elementos float32 no tensor
///   [12-15]  Checksum (int32) — validação de integridade dos dados
///   [16-19]  BlockCount (int32) — número de blocos alocados
///   [20-23]  BlockIdsPoolOffset (int32) — índice no pool de block IDs
///   [24-55]  Shape (8 × int32) — dimensões do tensor (max rank 8)
///   [56-247] Name (192 bytes UTF-8, null-padded)
///   [248-255] Reserved (8 bytes)
/// </summary>
[StructLayout(LayoutKind.Sequential, Pack = 1, Size = DyscConfig.IndexEntrySize)]
public unsafe struct DyscTensorEntry
{
    public byte  IsActive;
    public byte  Rank;
    public DyscDataType DataType;
    private byte _pad1;
    public int   NameHash;
    public int   TotalFloats;
    public int   Checksum;
    public int   BlockCount;
    public int   BlockIdsPoolOffset;   // offset (in int32 units) into block IDs pool

    // Shape — 8 dimensões fixas (não usadas são 0)
    public int Dim0, Dim1, Dim2, Dim3, Dim4, Dim5, Dim6, Dim7;

    // Nome do tensor (192 bytes = até 192 caracteres ASCII ou ~64 caracteres UTF-8 multibyte)
    private fixed byte _name[192];

    // Reservado para escala de quantização simétrica (INT8)
    public float QuantizationScale;
    private int _reserved;

    // ─── Helpers de nome ──────────────────────────────────────────────────────

    public unsafe void SetName(string name)
    {
        byte[] nameBytes = Encoding.UTF8.GetBytes(name);
        int    len       = Math.Min(nameBytes.Length, 191);
        fixed (byte* pName = _name)
        {
            for (int i = 0; i < len; i++)
                pName[i] = nameBytes[i];
            for (int i = len; i < 192; i++)
                pName[i] = 0; // null-pad
        }
        NameHash = ComputeHash(name);
    }

    public unsafe string GetName()
    {
        fixed (byte* pName = _name)
        {
            int len = 0;
            while (len < 192 && pName[len] != 0) len++;
            return Encoding.UTF8.GetString(pName, len);
        }
    }

    // ─── Helpers de shape ─────────────────────────────────────────────────────

    public void SetShape(int[] shape)
    {
        if (shape.Length > 8)
            throw new ArgumentException("Shape máximo: rank 8.");
        Rank = (byte)shape.Length;
        Dim0 = shape.Length > 0 ? shape[0] : 0;
        Dim1 = shape.Length > 1 ? shape[1] : 0;
        Dim2 = shape.Length > 2 ? shape[2] : 0;
        Dim3 = shape.Length > 3 ? shape[3] : 0;
        Dim4 = shape.Length > 4 ? shape[4] : 0;
        Dim5 = shape.Length > 5 ? shape[5] : 0;
        Dim6 = shape.Length > 6 ? shape[6] : 0;
        Dim7 = shape.Length > 7 ? shape[7] : 0;
    }

    public int[] GetShape()
    {
        var s = new int[Rank];
        if (Rank > 0) s[0] = Dim0;
        if (Rank > 1) s[1] = Dim1;
        if (Rank > 2) s[2] = Dim2;
        if (Rank > 3) s[3] = Dim3;
        if (Rank > 4) s[4] = Dim4;
        if (Rank > 5) s[5] = Dim5;
        if (Rank > 6) s[6] = Dim6;
        if (Rank > 7) s[7] = Dim7;
        return s;
    }

    // ─── Hash rápido ──────────────────────────────────────────────────────────

    public static int ComputeHash(string name)
    {
        unchecked
        {
            int h = 0;
            foreach (char c in name)
                h = h * 31 + c;
            return h;
        }
    }

    // ─── Serialização ─────────────────────────────────────────────────────────

    public unsafe byte[] ToBytes()
    {
        var buf = new byte[DyscConfig.IndexEntrySize];
        fixed (DyscTensorEntry* pEntry = &this)
        fixed (byte* pBuf = buf)
        {
            Buffer.MemoryCopy(pEntry, pBuf, DyscConfig.IndexEntrySize, sizeof(DyscTensorEntry));
        }
        return buf;
    }

    public static unsafe DyscTensorEntry FromBytes(ReadOnlySpan<byte> buf)
    {
        if (buf.Length < DyscConfig.IndexEntrySize)
            throw new ArgumentException("Buffer muito pequeno para DyscTensorEntry.");
        DyscTensorEntry entry;
        fixed (byte* pBuf = buf)
        {
            Buffer.MemoryCopy(pBuf, &entry, sizeof(DyscTensorEntry), DyscConfig.IndexEntrySize);
        }
        return entry;
    }

    public override string ToString() =>
        $"[{GetName()}] elements={TotalFloats} type={DataType} blocks={BlockCount} rank={Rank} " +
        $"shape=[{Dim0},{Dim1},{Dim2},{Dim3}] active={IsActive}";
}
