using System.Collections.Concurrent;
using System.Security.Cryptography;
using Dtos;

namespace Services;

public class PaymentKeyService
{
    private readonly ConcurrentDictionary<string, PaymentKeyDocument> _byKey = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, PaymentKeyDocument> _byId = new();

    public PaymentKeyDocument Create(CreatePaymentKeyDto dto, string destinationAddress)
    {
        var keyBytes = RandomNumberGenerator.GetBytes(24);
        var oneTimeKey = Convert.ToHexString(keyBytes).ToLowerInvariant();

        var doc = new PaymentKeyDocument
        {
            Id = Guid.NewGuid().ToString("N"),
            Key = oneTimeKey,
            Label = dto.Label,
            DestinationAddress = string.IsNullOrWhiteSpace(dto.DestinationAddress)
                ? destinationAddress
                : dto.DestinationAddress!,
            MaxAmount = dto.MaxAmount,
            Redeemed = false,
            CreatedAt = DateTime.UtcNow
        };

        _byId[doc.Id] = doc;
        _byKey[doc.Key] = doc;
        return doc;
    }

    public PaymentKeyDocument? Resolve(string key)
    {
        if (!_byKey.TryGetValue(key, out var doc)) return null;
        if (doc.Redeemed) return doc;

        doc.Redeemed = true;
        doc.RedeemedAt = DateTime.UtcNow;
        _byKey[key] = doc;
        _byId[doc.Id] = doc;
        return doc;
    }

    public PaymentKeyDocument? GetById(string id) =>
        _byId.TryGetValue(id, out var doc) ? doc : null;
}
