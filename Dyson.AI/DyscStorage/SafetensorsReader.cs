using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// Metadados de um tensor específico dentro do arquivo .safetensors.
    /// </summary>
    public class SafetensorMeta
    {
        public string Name { get; set; } = "";
        public string DType { get; set; } = "";
        public long[] Shape { get; set; } = Array.Empty<long>();
        public long DataOffsetStart { get; set; }
        public long DataOffsetEnd { get; set; }
        public long NumElements
        {
            get
            {
                long n = 1;
                foreach (var d in Shape) n *= d;
                return Shape.Length == 0 ? 0 : n;
            }
        }

        public int BytesPerElement()
        {
            return DType switch
            {
                "F32" => 4,
                "F16" => 2,
                "BF16" => 2,
                "I32" => 4,
                "I64" => 8,
                "I8" => 1,
                "U8" => 1,
                _ => throw new Exception($"DType desconhecido: {DType}")
            };
        }
    }

    /// <summary>
    /// Lê e extrai tensores de arquivos .safetensors.
    /// Safetensors: [8 bytes u64 tamanho JSON] [JSON] [Dados Binários].
    /// </summary>
    public class SafetensorsReader : IDisposable
    {
        private readonly FileStream _fs;
        private readonly long _dataBlockStart;
        public Dictionary<string, SafetensorMeta> Tensors { get; } = new();
        public string FilePath { get; }

        public SafetensorsReader(string filePath)
        {
            FilePath = filePath;
            _fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);

            byte[] headerBytes = new byte[8];
            if (_fs.Read(headerBytes, 0, 8) != 8)
                throw new Exception("Falha ao ler cabeçalho Safetensors.");

            long jsonSize = BitConverter.ToInt64(headerBytes, 0);
            if (jsonSize <= 0 || jsonSize > 100 * 1024 * 1024)
                throw new Exception($"Tamanho JSON suspeito: {jsonSize} bytes");

            byte[] jsonBytes = new byte[jsonSize];
            if (_fs.Read(jsonBytes, 0, (int)jsonSize) != (int)jsonSize)
                throw new Exception("Falha ao ler JSON Safetensors.");

            _dataBlockStart = 8 + jsonSize;

            using var doc = JsonDocument.Parse(jsonBytes);
            foreach (var prop in doc.RootElement.EnumerateObject())
            {
                if (prop.Name == "__metadata__") continue;

                var el = prop.Value;
                var meta = new SafetensorMeta { Name = prop.Name };

                if (el.TryGetProperty("dtype", out var dtypeEl))
                    meta.DType = dtypeEl.GetString() ?? "";

                if (el.TryGetProperty("shape", out var shapeEl))
                {
                    int len = shapeEl.GetArrayLength();
                    meta.Shape = new long[len];
                    int i = 0;
                    foreach (var s in shapeEl.EnumerateArray())
                        meta.Shape[i++] = s.GetInt64();
                }

                if (el.TryGetProperty("data_offsets", out var offsetsEl))
                {
                    meta.DataOffsetStart = offsetsEl[0].GetInt64();
                    meta.DataOffsetEnd = offsetsEl[1].GetInt64();
                }

                Tensors[prop.Name] = meta;
            }
        }

        /// <summary>Carrega o tensor inteiro em bytes (pode ser grande).</summary>
        public byte[] ReadTensorBytes(string tensorName)
        {
            if (!Tensors.TryGetValue(tensorName, out var meta))
                throw new KeyNotFoundException($"Tensor {tensorName} não encontrado no arquivo.");

            long length = meta.DataOffsetEnd - meta.DataOffsetStart;
            byte[] buffer = new byte[length];
            ReadRaw(meta.DataOffsetStart, buffer.AsSpan());
            return buffer;
        }

        /// <summary>Lê bytes brutos de um intervalo de elementos (sem conversão).</summary>
        public int ReadTensorRawChunk(SafetensorMeta meta, long elementOffset, Span<byte> destination)
        {
            int bpe = meta.BytesPerElement();
            if (destination.Length % bpe != 0)
                throw new ArgumentException("destination deve ser múltiplo do tamanho do elemento.");
            int elementCount = destination.Length / bpe;
            long totalElements = meta.NumElements;
            if (elementOffset < 0 || elementOffset >= totalElements)
                throw new ArgumentOutOfRangeException(nameof(elementOffset));
            if (elementOffset + elementCount > totalElements)
                elementCount = (int)(totalElements - elementOffset);

            long byteOffset = meta.DataOffsetStart + elementOffset * bpe;
            int byteCount = elementCount * bpe;
            ReadRaw(byteOffset, destination.Slice(0, byteCount));
            return elementCount;
        }

        /// <summary>
        /// Lê um intervalo de elementos do tensor e converte para Float32 no buffer de destino.
        /// elementOffset/elementCount são em elementos (não bytes).
        /// </summary>
        public int ReadTensorFloatChunk(SafetensorMeta meta, long elementOffset, Span<float> destination)
        {
            int elementCount = destination.Length;
            if (elementCount == 0) return 0;

            long totalElements = meta.NumElements;
            if (elementOffset < 0 || elementOffset >= totalElements)
                throw new ArgumentOutOfRangeException(nameof(elementOffset));

            if (elementOffset + elementCount > totalElements)
                elementCount = (int)(totalElements - elementOffset);

            int bpe = meta.BytesPerElement();
            long byteOffset = meta.DataOffsetStart + elementOffset * bpe;
            int byteCount = elementCount * bpe;

            if (meta.DType == "F32")
            {
                var byteSpan = MemoryMarshal.AsBytes(destination.Slice(0, elementCount));
                ReadRaw(byteOffset, byteSpan.Slice(0, byteCount));
                return elementCount;
            }

            byte[] raw = new byte[byteCount];
            ReadRaw(byteOffset, raw);

            if (meta.DType == "BF16")
            {
                var src = MemoryMarshal.Cast<byte, ushort>(raw);
                for (int i = 0; i < elementCount; i++)
                {
                    uint u32 = (uint)src[i] << 16;
                    destination[i] = BitConverter.UInt32BitsToSingle(u32);
                }
            }
            else if (meta.DType == "F16")
            {
                var src = MemoryMarshal.Cast<byte, Half>(raw);
                for (int i = 0; i < elementCount; i++)
                    destination[i] = (float)src[i];
            }
            else
            {
                throw new NotSupportedException($"DType {meta.DType} não suportado para conversão Float32.");
            }

            return elementCount;
        }

        private void ReadRaw(long dataOffsetRelative, Span<byte> buffer)
        {
            _fs.Seek(_dataBlockStart + dataOffsetRelative, SeekOrigin.Begin);
            int total = 0;
            while (total < buffer.Length)
            {
                int r = _fs.Read(buffer.Slice(total));
                if (r == 0)
                    throw new EndOfStreamException($"EOF inesperado ao ler safetensors ({FilePath}).");
                total += r;
            }
        }

        public void Dispose() => _fs.Dispose();
    }
}
