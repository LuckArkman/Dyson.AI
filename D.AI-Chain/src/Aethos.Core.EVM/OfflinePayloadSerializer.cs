using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Aethos.Domain.Entities;

namespace Aethos.Core.EVM;

/// <summary>
/// Serializa/deserializa payloads offline em JSON canônico (UTF-8 bytes).
/// </summary>
public class OfflinePayloadSerializer
{
    private static readonly JsonSerializerOptions CanonicalOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        WriteIndented = false
    };

    public byte[] SerializePayerPayload(OfflinePayerPayload payload)
    {
        var dto = ToPayerDto(payload);
        var json = JsonSerializer.Serialize(dto, CanonicalOptions);
        return Encoding.UTF8.GetBytes(json);
    }

    public OfflinePayerPayload DeserializePayerPayload(byte[] data)
    {
        if (data == null || data.Length == 0)
            throw new FormatException("Empty payer payload");

        var json = Encoding.UTF8.GetString(data);
        var dto = JsonSerializer.Deserialize<PayerPayloadDto>(json, CanonicalOptions)
                  ?? throw new FormatException("Invalid payer payload JSON");

        var payloadHash = string.IsNullOrWhiteSpace(dto.PayloadHash)
            ? ComputePayloadHash(dto)
            : dto.PayloadHash;

        return new OfflinePayerPayload
        {
            Timestamp = dto.Timestamp,
            TxNonce = dto.TxNonce,
            SenderAddress = dto.SenderAddress ?? string.Empty,
            ReceiverAddress = dto.ReceiverAddress ?? string.Empty,
            SerialNumbers = dto.SerialNumbers?.ToList() ?? new List<string>(),
            AssetHashes = dto.AssetHashes?.ToList() ?? new List<string>(),
            PayerSignature = dto.PayerSignature ?? string.Empty,
            Amount = dto.Amount ?? 0m,
            PayloadHash = payloadHash
        };
    }

    public byte[] SerializeReceiverPayload(OfflineReceiverPayload payload)
    {
        var dto = new ReceiverPayloadDto
        {
            ReceiverAddress = payload.ReceiverAddress,
            ReferencedPayerHash = payload.ReferencedPayerHash,
            ReceiverSignature = payload.ReceiverSignature
        };
        var json = JsonSerializer.Serialize(dto, CanonicalOptions);
        return Encoding.UTF8.GetBytes(json);
    }

    public OfflineReceiverPayload DeserializeReceiverPayload(byte[] data)
    {
        if (data == null || data.Length == 0)
            throw new FormatException("Empty receiver payload");

        var json = Encoding.UTF8.GetString(data);
        var dto = JsonSerializer.Deserialize<ReceiverPayloadDto>(json, CanonicalOptions)
                  ?? throw new FormatException("Invalid receiver payload JSON");

        return new OfflineReceiverPayload
        {
            ReceiverAddress = dto.ReceiverAddress ?? string.Empty,
            ReferencedPayerHash = dto.ReferencedPayerHash ?? string.Empty,
            ReceiverSignature = dto.ReceiverSignature ?? string.Empty
        };
    }

    /// <summary>
    /// Hash canônico do conteúdo assinável (sem a própria assinatura).
    /// </summary>
    public static string ComputePayloadHash(OfflinePayerPayload payload)
    {
        return ComputePayloadHash(ToPayerDto(payload));
    }

    private static PayerPayloadDto ToPayerDto(OfflinePayerPayload payload) => new()
    {
        Timestamp = payload.Timestamp,
        TxNonce = payload.TxNonce,
        SenderAddress = payload.SenderAddress,
        ReceiverAddress = payload.ReceiverAddress,
        SerialNumbers = payload.SerialNumbers,
        AssetHashes = payload.AssetHashes,
        PayerSignature = payload.PayerSignature,
        Amount = payload.Amount,
        PayloadHash = payload.PayloadHash
    };

    private static string ComputePayloadHash(PayerPayloadDto dto)
    {
        var signable = new
        {
            timestamp = dto.Timestamp,
            txNonce = dto.TxNonce,
            senderAddress = dto.SenderAddress,
            receiverAddress = dto.ReceiverAddress,
            serialNumbers = dto.SerialNumbers,
            assetHashes = dto.AssetHashes,
            amount = dto.Amount ?? 0m
        };
        var bytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(signable, CanonicalOptions));
        var hash = SHA256.HashData(bytes);
        return "0x" + Convert.ToHexString(hash).ToLowerInvariant();
    }

    private sealed class PayerPayloadDto
    {
        public long Timestamp { get; set; }
        public long TxNonce { get; set; }
        public string? SenderAddress { get; set; }
        public string? ReceiverAddress { get; set; }
        public List<string>? SerialNumbers { get; set; }
        public List<string>? AssetHashes { get; set; }
        public string? PayerSignature { get; set; }
        public decimal? Amount { get; set; }
        public string? PayloadHash { get; set; }
    }

    private sealed class ReceiverPayloadDto
    {
        public string? ReceiverAddress { get; set; }
        public string? ReferencedPayerHash { get; set; }
        public string? ReceiverSignature { get; set; }
    }
}
