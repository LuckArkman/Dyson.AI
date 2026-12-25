using System.Collections.Concurrent;
using System.Threading.Tasks;
using Aethos.Domain.Entities;

namespace Aethos.Core.Persistence;

/// <summary>
/// Mempool dedicada a transações offline baseada na integração com RocksDB (simulada em RAM para o exemplo).
/// Indexa metades de transações pelos hashes para facilitar a reconciliação P2P (Matching).
/// </summary>
public class OfflineMempoolDb
{
    // Armazena temporariamente os blocos isolados. Chave = PayloadHash ou ReferencedPayerHash
    private readonly ConcurrentDictionary<string, OfflinePayerPayload> _payerPayloads = new();
    private readonly ConcurrentDictionary<string, OfflineReceiverPayload> _receiverPayloads = new();

    public Task AddPayerPayloadAsync(OfflinePayerPayload payload)
    {
        _payerPayloads.TryAdd(payload.PayloadHash, payload);
        return Task.CompletedTask;
    }

    public Task AddReceiverPayloadAsync(OfflineReceiverPayload payload)
    {
        _receiverPayloads.TryAdd(payload.ReferencedPayerHash, payload);
        return Task.CompletedTask;
    }

    public Task<OfflinePayerPayload?> GetPayerPayloadAsync(string hash)
    {
        _payerPayloads.TryGetValue(hash, out var payload);
        return Task.FromResult(payload);
    }
    
    public Task<OfflineReceiverPayload?> GetReceiverPayloadAsync(string hash)
    {
        _receiverPayloads.TryGetValue(hash, out var payload);
        return Task.FromResult(payload);
    }
    
    public Task RemoveMatchedTransactionAsync(string hash)
    {
        _payerPayloads.TryRemove(hash, out _);
        _receiverPayloads.TryRemove(hash, out _);
        return Task.CompletedTask;
    }

    /// <summary>
    /// Returns all payload hashes currently present on either side of the mempool.
    /// </summary>
    public Task<IReadOnlyList<string>> GetPendingPayloadHashesAsync()
    {
        var hashes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var key in _payerPayloads.Keys)
            hashes.Add(key);
        foreach (var key in _receiverPayloads.Keys)
            hashes.Add(key);
        return Task.FromResult<IReadOnlyList<string>>(hashes.ToList());
    }
}
