namespace Dtos;

public class CreatePaymentRequestDto
{
    public string PayeeAddress { get; set; } = string.Empty;
    public decimal Amount { get; set; }
    public string? Memo { get; set; }
    public string? Currency { get; set; }
}

public class PaymentRequestDocument
{
    public string Id { get; set; } = string.Empty;
    public string PayeeAddress { get; set; } = string.Empty;
    public string? PayerAddress { get; set; }
    public decimal Amount { get; set; }
    public string Currency { get; set; } = "DTC";
    public string? Memo { get; set; }
    public string Status { get; set; } = "pending";
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
    public DateTime? UpdatedAt { get; set; }
}

public class CreatePaymentKeyDto
{
    public string? Label { get; set; }
    public string? DestinationAddress { get; set; }
    public decimal? MaxAmount { get; set; }
}

public class PaymentKeyDocument
{
    public string Id { get; set; } = string.Empty;
    public string Key { get; set; } = string.Empty;
    public string? Label { get; set; }
    public string DestinationAddress { get; set; } = string.Empty;
    public decimal? MaxAmount { get; set; }
    public bool Redeemed { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
    public DateTime? RedeemedAt { get; set; }
}

public class OfflineSyncRequest
{
    public string PayloadHash { get; set; } = string.Empty;
    public decimal? Amount { get; set; }
    public string? PayerPayloadJson { get; set; }
    public string? ReceiverPayloadJson { get; set; }
}

public class OfflineLockRequest
{
    public string WalletAddress { get; set; } = string.Empty;
    public string SerialNumber { get; set; } = string.Empty;
    public long TimeoutBlocks { get; set; } = 100;
}
