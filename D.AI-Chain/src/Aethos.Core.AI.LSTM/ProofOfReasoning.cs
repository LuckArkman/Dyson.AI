using HashLib4CSharp.Interfaces;
using HashLib4CSharp.Base;
using Aethos.Math.FixedPoint;
using Aethos.Domain.ValueObjects;
using System;
using System.Buffers.Binary;
using System.Globalization;
using System.Text;

namespace Aethos.Core.AI.LSTM;

/// <summary>
/// Sprint 21: Proof of Reasoning - Compactação e Hash determinístico da prova auditável.
/// </summary>
public class ProofOfReasoning
{
    public ResultHash Hash { get; }

    private ProofOfReasoning(ResultHash hash)
    {
        Hash = hash;
    }

    /// <summary>
    /// Gera o ResultHash determinístico em Keccak-256 sobre o vetor softmax final e as trilhas de ativação.
    /// Exclui timestamps de relógio local e usa CultureInfo.InvariantCulture / big-endian para consenso estrito entre nós.
    /// </summary>
    public static ProofOfReasoning Generate(FixedPointVector finalSoftmax, ActivationTrace[] traces)
    {
        var keccak = HashFactory.Crypto.CreateKeccak_256();

        for (int i = 0; i < finalSoftmax.Length; i++)
        {
            var val = finalSoftmax[i];
            var b = Encoding.UTF8.GetBytes(val.ToDouble().ToString("F8", CultureInfo.InvariantCulture));
            keccak.TransformBytes(b);
        }

        byte[] layerIndexBuf = new byte[4];
        foreach (var trace in traces)
        {
            if (trace.CompressedState != null)
                keccak.TransformBytes(trace.CompressedState);

            BinaryPrimitives.WriteInt32BigEndian(layerIndexBuf, trace.LayerIndex);
            keccak.TransformBytes(layerIndexBuf);
        }

        var result = keccak.TransformFinal();
        string hex = "0x" + result.ToString().ToLowerInvariant();

        return new ProofOfReasoning(ResultHash.Create(hex));
    }
}
