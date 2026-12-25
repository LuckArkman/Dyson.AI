namespace Aethos.Domain.Entities;

/// <summary>
/// Estrutura criptográfica do bloco local gerado pelo Recebedor, confirmando a intenção do Pagador.
/// </summary>
public record OfflineReceiverPayload
{
    public string ReceiverAddress { get; init; } = string.Empty;
    
    /// <summary>
    /// Hash referencial do bloco do pagador (OfflinePayerPayload.PayloadHash), 
    /// que emparelha matematicamente os dois dispositivos.
    /// </summary>
    public string ReferencedPayerHash { get; init; } = string.Empty;
    
    public string ReceiverSignature { get; init; } = string.Empty;
}
