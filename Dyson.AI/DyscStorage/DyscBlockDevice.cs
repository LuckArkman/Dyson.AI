using System;
using System.Buffers;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.Win32.SafeHandles;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Camada de I/O física do DYSC — lê e escreve blocos individuais de 64 KB
/// diretamente no arquivo, sem manter posição compartilhada (thread-safe por design).
///
/// Usa <see cref="RandomAccess.Read"/> / <see cref="RandomAccess.Write"/> do .NET 6+
/// que operam com um SafeFileHandle e um offset absoluto — sem lock de posição,
/// sem buffer de usuário permanente.
///
/// ISOLAMENTO ANTI-LEAK:
///   • Buffers de trabalho são sempre do ArrayPool e zerados antes de retornar.
///   • Nenhum float[] persistente além do scope da chamada.
///   • Para operações de inferência, use ReadBlocksSecure() que retorna
///     DyscSecureBuffer<float> com garantia de zeragem no Dispose().
/// </summary>
public sealed class DyscBlockDevice
{
    private readonly SafeFileHandle _handle;
    private readonly int  _blockSize;
    private readonly long _dataOffset;
    private readonly bool _secureZero;

    // ─── Construtor ────────────────────────────────────────────────────────────

    public DyscBlockDevice(SafeFileHandle handle, DyscConfig cfg)
    {
        _handle     = handle;
        _blockSize  = cfg.BlockSizeBytes;
        _dataOffset = cfg.DataRegionOffset;
        _secureZero = cfg.SecureZeroOnRelease;
    }

    // ─── Offset de bloco ──────────────────────────────────────────────────────

    /// <summary>Offset absoluto de um block ID no arquivo.</summary>
    private long BlockOffset(int blockId) => _dataOffset + (long)blockId * _blockSize;

    // ─── Leitura de bloco único (uso interno) ─────────────────────────────────

    /// <summary>
    /// Lê um bloco para um buffer externo já alocado.
    /// O chamador é responsável por zerar o buffer após uso.
    /// </summary>
    public void ReadBlockRaw(int blockId, Span<byte> dest)
    {
        if (dest.Length < _blockSize)
            throw new ArgumentException($"Buffer muito pequeno. Necessário: {_blockSize} bytes.");
        RandomAccess.Read(_handle, dest.Slice(0, _blockSize), BlockOffset(blockId));
    }

    /// <summary>
    /// Escreve um bloco a partir de um span de bytes.
    /// Se o span for menor que o tamanho do bloco, o restante é preenchido com zeros.
    /// </summary>
    public void WriteBlockRaw(int blockId, ReadOnlySpan<byte> src)
    {
        if (src.Length == _blockSize)
        {
            RandomAccess.Write(_handle, src, BlockOffset(blockId));
            return;
        }

        // Padding com zeros até o tamanho exato do bloco
        using var paddedBuf = new DyscSecureBuffer<byte>(_blockSize, _secureZero);
        src.CopyTo(paddedBuf.Span);
        RandomAccess.Write(_handle, paddedBuf.ByteSpan, BlockOffset(blockId));
    }

    // ─── LZ4 Helpers Internos ──────────────────────────────────────────────────
    
    private void ReadBlockDecompressed(int blockId, int uncompressedSize, Span<byte> dst)
    {
        long offset = BlockOffset(blockId);
        
        using var headerBuf = new DyscSecureBuffer<byte>(4, _secureZero);
        RandomAccess.Read(_handle, headerBuf.Span, offset);
        int compSize = BitConverter.ToInt32(headerBuf.Span);
        
        if (compSize == -1 || compSize == 0)
        {
            RandomAccess.Read(_handle, dst, offset + 4);
        }
        else
        {
            using var compBuf = new DyscSecureBuffer<byte>(compSize, _secureZero);
            RandomAccess.Read(_handle, compBuf.Span, offset + 4);
            K4os.Compression.LZ4.LZ4Codec.Decode(compBuf.Span, dst);
        }
    }
    
    private void WriteBlockCompressed(int blockId, ReadOnlySpan<byte> uncompressedData)
    {
        long offset = BlockOffset(blockId);
        int maxCompSize = K4os.Compression.LZ4.LZ4Codec.MaximumOutputSize(uncompressedData.Length);
        
        using var compBuf = new DyscSecureBuffer<byte>(_blockSize, _secureZero);
        
        if (maxCompSize + 4 > _blockSize)
        {
            // Fallback uncompressed
            BitConverter.TryWriteBytes(compBuf.Span.Slice(0, 4), -1);
            uncompressedData.CopyTo(compBuf.Span.Slice(4));
            RandomAccess.Write(_handle, compBuf.ByteSpan.Slice(0, uncompressedData.Length + 4), offset);
        }
        else
        {
            int compSize = K4os.Compression.LZ4.LZ4Codec.Encode(
                uncompressedData,
                compBuf.Span.Slice(4),
                K4os.Compression.LZ4.LZ4Level.L00_FAST);
                
            BitConverter.TryWriteBytes(compBuf.Span.Slice(0, 4), compSize);
            RandomAccess.Write(_handle, compBuf.ByteSpan.Slice(0, compSize + 4), offset);
        }
    }

    // ─── Leitura segura de múltiplos blocos → float[] ─────────────────────────

    public unsafe DyscSecureBuffer<float> ReadBlocksSecure(int[] blockIds, int totalFloats)
    {
        var result = new DyscSecureBuffer<float>(totalFloats, _secureZero);
        int totalBytes = totalFloats * sizeof(float);

        System.Threading.Tasks.Parallel.For(0, blockIds.Length, new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, i =>
        {
            int blockId = blockIds[i];
            int written = i * _blockSize;
            if (written >= totalBytes) return;
            
            int toRead = Math.Min(_blockSize, totalBytes - written);
            
            // Extrai ponteiro e recria o Span na thread local,
            // pois Span<> (ref struct) não pode ser capturado pelo closure do lambda.
            byte* dstPtr = (byte*)result.Ptr + written;
            var slice = new Span<byte>(dstPtr, toRead);
            
            ReadBlockDecompressed(blockId, toRead, slice);
        });

        return result;
    }

    // ─── Escrita segura de float[] em múltiplos blocos ────────────────────────

    public unsafe void WriteBlocksSecure(int[] blockIds, ReadOnlySpan<float> data)
    {
        int totalBytes = data.Length * sizeof(float);

        // Fixa a referência de memória para uso no lambda (Parallel.For)
        fixed (float* pData = &MemoryMarshal.GetReference(data))
        {
            byte* pBytes = (byte*)pData;

            System.Threading.Tasks.Parallel.For(0, blockIds.Length, new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, i =>
            {
                int blockId = blockIds[i];
                int written = i * _blockSize;
                if (written >= totalBytes) return;
                
                int toWrite = Math.Min(_blockSize, totalBytes - written);
                var slice = new ReadOnlySpan<byte>(pBytes + written, toWrite);
                
                WriteBlockCompressed(blockId, slice);
            });
        }
    }

    // ─── Cópia rápida (Copy-on-Write) ─────────────────────────────────────────
    
    public void CopyBlocksSecure(int[] sourceBlockIds, int[] targetBlockIds, int totalFloats)
    {
        if (sourceBlockIds.Length != targetBlockIds.Length)
            throw new ArgumentException("Origem e destino devem ter o mesmo número de blocos.");

        int totalBytes = totalFloats * sizeof(float);
        
        using var blockBuf = new DyscSecureBuffer<byte>(_blockSize, _secureZero);
        int processed = 0;

        for (int i = 0; i < sourceBlockIds.Length; i++)
        {
            if (processed >= totalBytes) break;
            int toCopy = Math.Min(_blockSize, totalBytes - processed);
            
            ReadBlockDecompressed(sourceBlockIds[i], toCopy, blockBuf.Span.Slice(0, toCopy));
            WriteBlockCompressed(targetBlockIds[i], blockBuf.Span.Slice(0, toCopy));
            
            processed += toCopy;
        }
    }

    // ─── Leitura de fatia de tensor (sem carregar o tensor completo) ───────────

    /// <summary>
    /// Lê apenas <paramref name="floatCount"/> floats a partir de <paramref name="floatOffset"/>
    /// dentro dos blocos especificados, sem carregar o tensor completo na RAM.
    ///
    /// Fundamental para EmbeddingLookup: em vez de carregar 309 MB inteiros,
    /// lê apenas as linhas das embeddings dos tokens presentes na sequência.
    /// </summary>
    public DyscSecureBuffer<float> ReadSliceSecure(int[] blockIds, int floatOffset, int floatCount)
    {
        var result     = new DyscSecureBuffer<float>(floatCount, _secureZero);
        var dst        = MemoryMarshal.AsBytes(result.Span);
        int floatsPerBlock = _blockSize / sizeof(float);

        int byteOffset  = floatOffset * sizeof(float);
        int bytesNeeded = floatCount  * sizeof(float);
        int dstWritten  = 0;

        // Determina qual bloco e offset interno inicial
        int startBlockIdx = byteOffset / _blockSize;
        int intraOffset   = byteOffset % _blockSize;

        using var blockBuf = new DyscSecureBuffer<byte>(_blockSize, _secureZero);

        for (int bi = startBlockIdx; bi < blockIds.Length && dstWritten < bytesNeeded; bi++)
        {
            int srcStart  = (bi == startBlockIdx) ? intraOffset : 0;
            int available = _blockSize - srcStart;
            int toCopy    = Math.Min(available, bytesNeeded - dstWritten);

            ReadBlockDecompressed(blockIds[bi], _blockSize, blockBuf.Span.Slice(0, _blockSize));
            blockBuf.Span.Slice(srcStart, toCopy).CopyTo(dst.Slice(dstWritten));
            dstWritten += toCopy;
        }

        return result;
    }

    // ─── ArgMax sem materializar o vetor completo ─────────────────────────────

    /// <summary>
    /// Calcula o argmax dos floats nos blocos especificados, processando bloco a bloco.
    /// Nunca aloca um buffer do tamanho do vetor inteiro na RAM.
    /// Retorna (índice do máximo, valor máximo).
    /// </summary>
    public (int Index, float Value) ArgMaxInBlocks(int[] blockIds, int totalFloats)
    {
        int   totalBytes   = totalFloats * sizeof(float);
        int   processed    = 0;
        int   globalIdx    = 0;
        int   bestIdx      = 0;
        float bestVal      = float.NegativeInfinity;

        using var blockBuf = new DyscSecureBuffer<byte>(_blockSize, _secureZero);

        foreach (int blockId in blockIds)
        {
            if (processed >= totalBytes) break;

            int toRead   = Math.Min(_blockSize, totalBytes - processed);
            ReadBlockDecompressed(blockId, toRead, blockBuf.Span.Slice(0, toRead));

            // Interpreta bytes como floats
            var floatSpan = MemoryMarshal.Cast<byte, float>(blockBuf.Span.Slice(0, toRead));
            for (int i = 0; i < floatSpan.Length; i++)
            {
                if (floatSpan[i] > bestVal)
                {
                    bestVal = floatSpan[i];
                    bestIdx = globalIdx;
                }
                globalIdx++;
            }
            processed += toRead;
        }

        return (bestIdx, bestVal);
    }

    // ─── SGD in-place: w -= lr * grad (sem buffer completo do tensor) ─────────

    /// <summary>
    /// Aplica SGD in-place sobre os blocos de um tensor de peso:
    ///   w[i] -= learningRate × grad[i]
    ///
    /// Opera bloco a bloco — nunca materializa o tensor completo na RAM.
    /// Usado por DyscTrainingEngine para atualizar pesos diretamente no DYSC.
    /// </summary>
    public void AddScaleInBlocks(int[] weightBlockIds, int totalFloats,
                                  ReadOnlySpan<float> grad, float scale)
    {
        int totalBytes     = totalFloats * sizeof(float);
        int gradOffset     = 0;
        int processed      = 0;

        using var blockBuf = new DyscSecureBuffer<byte>(_blockSize, _secureZero);

        foreach (int blockId in weightBlockIds)
        {
            if (processed >= totalBytes) break;

            int toProcess = Math.Min(_blockSize, totalBytes - processed);
            ReadBlockDecompressed(blockId, toProcess, blockBuf.Span.Slice(0, toProcess));

            var wSpan = MemoryMarshal.Cast<byte, float>(blockBuf.Span.Slice(0, toProcess));
            int count = wSpan.Length;

            // w[i] -= scale * grad[i]
            var gSlice = grad.Slice(gradOffset, Math.Min(count, grad.Length - gradOffset));
            for (int i = 0; i < gSlice.Length; i++)
                wSpan[i] -= scale * gSlice[i];

            WriteBlockCompressed(blockId, blockBuf.Span.Slice(0, toProcess));
            processed  += toProcess;
            gradOffset += count;
        }
    }

    // ─── Zeragem segura de blocos (durante Free/Delete) ───────────────────────

    /// <summary>
    /// Zera o conteúdo dos blocos no arquivo (sobrescreve com zeros físicos).
    /// Garante que pesos liberados não permaneçam no disco.
    /// </summary>
    public void ZeroBlocks(int[] blockIds)
    {
        using var zeroBuf = new DyscSecureBuffer<byte>(_blockSize, false); // já é zero
        foreach (int blockId in blockIds)
            RandomAccess.Write(_handle, zeroBuf.ByteSpan, BlockOffset(blockId));
    }

    // ─── Cálculo de checksum ──────────────────────────────────────────────────

    /// <summary>
    /// Calcula checksum dos dados de float sem os carregar todos na RAM simultaneamente.
    /// Lê bloco a bloco e acumula o checksum.
    /// </summary>
    public int ComputeChecksum(int[] blockIds, int totalFloats)
    {
        int totalBytes = totalFloats * sizeof(float);
        int processed  = 0;
        unchecked
        {
            int checksum = 0;
            using var blockBuf = new DyscSecureBuffer<byte>(_blockSize, _secureZero);

            foreach (int blockId in blockIds)
            {
                if (processed >= totalBytes) break;
                int toRead = Math.Min(_blockSize, totalBytes - processed);
                ReadBlockDecompressed(blockId, toRead, blockBuf.Span.Slice(0, toRead));

                for (int i = 0; i < toRead; i++)
                    checksum = checksum * 31 + blockBuf.Span[i];
                processed += toRead;
            }
            return checksum;
        }
    }
}
