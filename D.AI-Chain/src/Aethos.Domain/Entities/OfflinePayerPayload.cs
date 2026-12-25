using System.Collections.Generic;

namespace Aethos.Domain.Entities;

/// <summary>
/// Estrutura criptográfica do bloco local gerado pelo Pagador durante a transação offline.
/// </summary>
public record OfflinePayerPayload
{
    public long Timestamp { get; init; }
    public long TxNonce { get; init; }
    public string SenderAddress { get; init; } = string.Empty;
    public string ReceiverAddress { get; init; } = string.Empty;
    public List<string> SerialNumbers { get; init; } = new();
    public List<string> AssetHashes { get; init; } = new();
    public string PayerSignature { get; init; } = string.Empty;
    public decimal Amount { get; init; } = 0m;
    
    /// <summary>
    /// Hash unívoca deste payload, gerada ANTES da assinatura.
    /// </summary>
    public string PayloadHash { get; init; } = string.Empty;
}
