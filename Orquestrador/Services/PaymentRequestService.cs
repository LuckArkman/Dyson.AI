using System.Collections.Concurrent;
using Dtos;

namespace Services;

public class PaymentRequestService
{
    private readonly ConcurrentDictionary<string, PaymentRequestDocument> _store = new();

    public PaymentRequestDocument Create(CreatePaymentRequestDto dto)
    {
        var doc = new PaymentRequestDocument
        {
            Id = Guid.NewGuid().ToString("N"),
            PayeeAddress = dto.PayeeAddress,
            Amount = dto.Amount,
            Currency = string.IsNullOrWhiteSpace(dto.Currency) ? "DTC" : dto.Currency!,
            Memo = dto.Memo,
            Status = "pending",
            CreatedAt = DateTime.UtcNow
        };
        _store[doc.Id] = doc;
        return doc;
    }

    public PaymentRequestDocument? Get(string id) =>
        _store.TryGetValue(id, out var doc) ? doc : null;

    public PaymentRequestDocument? Cancel(string id)
    {
        if (!_store.TryGetValue(id, out var doc)) return null;
        if (doc.Status is "completed" or "cancelled") return doc;
        doc.Status = "cancelled";
        doc.UpdatedAt = DateTime.UtcNow;
        _store[id] = doc;
        return doc;
    }

    public object Status(string id)
    {
        var doc = Get(id);
        if (doc == null) return new { found = false };
        return new { found = true, id = doc.Id, status = doc.Status, amount = doc.Amount, currency = doc.Currency };
    }
}
