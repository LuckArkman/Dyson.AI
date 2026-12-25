using System;
using System.Linq;
using System.Collections.Generic;

namespace Aethos.Presentation.RPC.Data;

public static class MongoDbService
{
    public static FakeCollection<WalletData> Wallets { get; } = new();
    public static FakeCollection<AssetData> Assets { get; } = new();
    public static FakeCollection<NftData> Nfts { get; } = new();
    /// <summary>Used transfer nonces keyed as "{fromAddress}:{nonce}" for replay protection.</summary>
    public static HashSet<string> UsedTransferNonces { get; } = new(StringComparer.OrdinalIgnoreCase);
}

public class FakeCollection<T>
{
    private readonly List<T> _items = new();

    public void InsertOne(T item)
    {
        _items.Add(item);
    }

    public IEnumerable<T> Find(Func<T, bool> predicate)
    {
        return _items.Where(predicate);
    }

    public void ReplaceOne(Func<T, bool> predicate, T item)
    {
        // Operação in-memory: a referência do objeto já foi atualizada na lista.
    }
}

public class WalletData
{
    public string? InternalId { get; set; }
    public string Address { get; set; } = string.Empty;
    public string Balance { get; set; } = "0";
    public string Currency { get; set; } = "DTC";
    public Dictionary<string, decimal> TokenBalances { get; set; } = new();
    public Dictionary<string, int> NftBalances { get; set; } = new();
}

public class AssetData
{
    public string? InternalId { get; set; }
    public string ContractAddress { get; set; } = string.Empty;
    public string Name { get; set; } = string.Empty;
    public string Symbol { get; set; } = string.Empty;
    public decimal MaxSupply { get; set; }
    public decimal CurrentMinted { get; set; }
}

public class NftData
{
    public string? InternalId { get; set; }
    public string TokenId { get; set; } = string.Empty;
    public string Name { get; set; } = string.Empty;
    public string Description { get; set; } = string.Empty;
    public string MetadataUri { get; set; } = string.Empty;
    public string CreatorAddress { get; set; } = string.Empty;
    public int MaxSupply { get; set; }
    public int CurrentMinted { get; set; }
}
