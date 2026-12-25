using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Nethereum.Util;
using Nethereum.Hex.HexConvertors.Extensions;

namespace Aethos.Infrastructure.Bridge;

/// <summary>
/// Gerador e verificador de provas de Merkle compatível byte-a-byte com EscapeHatch.sol:
/// leaf = keccak256(abi.encodePacked(address(20 bytes), uint256(32 bytes big-endian)))
/// e combinação de nós em ordem lexicográfica (sorted-pair).
/// </summary>
public class MerkleProofGenerator
{
    private static byte[] Keccak256(byte[] data) => Sha3Keccack.Current.CalculateHash(data);

    public static byte[] ComputeSolidityLeaf(string address, decimal amount)
    {
        var addrHex = address.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? address.Substring(2) : address;
        if (addrHex.Length != 40)
            throw new ArgumentException("Ethereum address must be 20 bytes (40 hex chars).", nameof(address));

        var addrBytes = addrHex.HexToByteArray();
        var bigAmount = new BigInteger(decimal.Truncate(amount));
        if (bigAmount < 0)
            throw new ArgumentOutOfRangeException(nameof(amount), "Amount must be non-negative.");

        var amountBe = bigAmount.ToByteArray(isUnsigned: true, isBigEndian: true);
        var uint256Bytes = new byte[32];
        Buffer.BlockCopy(amountBe, 0, uint256Bytes, 32 - amountBe.Length, amountBe.Length);

        var packed = new byte[52];
        Buffer.BlockCopy(addrBytes, 0, packed, 0, 20);
        Buffer.BlockCopy(uint256Bytes, 0, packed, 20, 32);

        return Keccak256(packed);
    }

    private static byte[] HashSortedPair(byte[] a, byte[] b)
    {
        int cmp = CompareBytesUnsigned(a, b);
        var combined = new byte[a.Length + b.Length];
        if (cmp <= 0)
        {
            Buffer.BlockCopy(a, 0, combined, 0, a.Length);
            Buffer.BlockCopy(b, 0, combined, a.Length, b.Length);
        }
        else
        {
            Buffer.BlockCopy(b, 0, combined, 0, b.Length);
            Buffer.BlockCopy(a, 0, combined, b.Length, a.Length);
        }
        return Keccak256(combined);
    }

    private static int CompareBytesUnsigned(byte[] a, byte[] b)
    {
        int len = Math.Min(a.Length, b.Length);
        for (int i = 0; i < len; i++)
        {
            if (a[i] != b[i]) return a[i].CompareTo(b[i]);
        }
        return a.Length.CompareTo(b.Length);
    }

    public string ComputeRoot(List<string> addresses, List<decimal> amounts)
    {
        if (addresses.Count == 0 || addresses.Count != amounts.Count)
            return "0x" + new string('0', 64);

        var currentLevel = new List<byte[]>(addresses.Count);
        for (int i = 0; i < addresses.Count; i++)
            currentLevel.Add(ComputeSolidityLeaf(addresses[i], amounts[i]));

        while (currentLevel.Count > 1)
        {
            var nextLevel = new List<byte[]>();
            for (int i = 0; i < currentLevel.Count; i += 2)
            {
                if (i + 1 < currentLevel.Count)
                    nextLevel.Add(HashSortedPair(currentLevel[i], currentLevel[i + 1]));
                else
                    nextLevel.Add(currentLevel[i]);
            }
            currentLevel = nextLevel;
        }

        return currentLevel[0].ToHex(true);
    }

    public string[] GenerateUserProof(List<string> addresses, List<decimal> amounts, string targetAddress)
    {
        if (addresses.Count == 0 || addresses.Count != amounts.Count)
            return Array.Empty<string>();

        int targetIdx = addresses.FindIndex(a => string.Equals(a, targetAddress, StringComparison.OrdinalIgnoreCase));
        if (targetIdx == -1) return Array.Empty<string>();

        var currentLevel = new List<byte[]>(addresses.Count);
        for (int i = 0; i < addresses.Count; i++)
            currentLevel.Add(ComputeSolidityLeaf(addresses[i], amounts[i]));

        var proof = new List<string>();
        while (currentLevel.Count > 1)
        {
            var nextLevel = new List<byte[]>();
            for (int i = 0; i < currentLevel.Count; i += 2)
            {
                if (i + 1 < currentLevel.Count)
                {
                    if (i == targetIdx) proof.Add(currentLevel[i + 1].ToHex(true));
                    else if (i + 1 == targetIdx) proof.Add(currentLevel[i].ToHex(true));

                    nextLevel.Add(HashSortedPair(currentLevel[i], currentLevel[i + 1]));
                }
                else
                {
                    nextLevel.Add(currentLevel[i]);
                }
            }
            currentLevel = nextLevel;
            targetIdx /= 2;
        }

        return proof.ToArray();
    }

    public static bool VerifySolidityProof(string[] proof, string rootHex, string address, decimal amount)
    {
        var computed = ComputeSolidityLeaf(address, amount);
        foreach (var elementHex in proof)
        {
            var proofElement = elementHex.HexToByteArray();
            computed = HashSortedPair(computed, proofElement);
        }
        return string.Equals(computed.ToHex(true), rootHex, StringComparison.OrdinalIgnoreCase);
    }
}
