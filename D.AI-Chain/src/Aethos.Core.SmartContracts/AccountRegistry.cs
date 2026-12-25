using System.Collections.Concurrent;
using System.Threading.Tasks;

namespace Aethos.Core.SmartContracts;

/// <summary>
/// Tipos de Contas nativas indexadas no State Root da Aethos L2.
/// </summary>
public enum AccountType
{
    ExternallyOwnedAccount = 0, // Metamask user com chaves Criptográficas EC normais
    SmartWallet = 1,            // MultiSig ou abstração básica (ERC-4337 standard)
    AiWallet = 2                // Carteira acoplada ao Motor LSTM Determinístico (Transações autônomas)
}

/// <summary>
/// Representa o estado do ativo para operações offline.
/// </summary>
public enum AssetState
{
    Free,
    PendingTransfer,
    Confirmed,
    Canceled,
    Expired
}

public record OfflineAssetDto(
    string SerialNumber, 
    string CryptoHash, 
    string Owner, 
    AssetState State,
    long LockTimeoutBlock = 0);

/// <summary>
/// Sprint 32: Account Registry.
/// Indexador global de carteiras do ledger, separando Contas Ocas de Contratos Autônomos.
/// </summary>
public class AccountRegistry
{
    private readonly ConcurrentDictionary<string, AccountType> _registry;
    private readonly ConcurrentDictionary<string, List<OfflineAssetDto>> _assetRegistry;
    private readonly object _assetLock = new();

    public AccountRegistry()
    {
        _registry = new ConcurrentDictionary<string, AccountType>();
        _assetRegistry = new ConcurrentDictionary<string, List<OfflineAssetDto>>();
        
        // Bootstrapping mock da Genesis Block
        _registry.TryAdd("0xvalidator01", AccountType.SmartWallet);
        _registry.TryAdd("0xaigenesisroot", AccountType.AiWallet);
    }

    public Task RegisterAccountAsync(string address, AccountType type)
    {
        _registry.AddOrUpdate(address.ToLowerInvariant(), type, (key, old) => type);
        return Task.CompletedTask;
    }

    public Task<AccountType> GetAccountTypeAsync(string address)
    {
        if (_registry.TryGetValue(address.ToLowerInvariant(), out var type))
        {
            return Task.FromResult(type);
        }

        return Task.FromResult(AccountType.ExternallyOwnedAccount);
    }

    public Task RegisterOrUpdateAssetAsync(string ownerAddress, OfflineAssetDto asset)
    {
        var address = ownerAddress.ToLowerInvariant();
        lock (_assetLock)
        {
            if (!_assetRegistry.TryGetValue(address, out var list))
            {
                list = new List<OfflineAssetDto>();
                _assetRegistry[address] = list;
            }
            list.RemoveAll(a => a.SerialNumber == asset.SerialNumber);
            list.Add(asset);
        }
        return Task.CompletedTask;
    }

    public Task<OfflineAssetDto?> GetAssetAsync(string serialNumber)
    {
        if (string.IsNullOrWhiteSpace(serialNumber))
            return Task.FromResult<OfflineAssetDto?>(null);

        lock (_assetLock)
        {
            foreach (var assets in _assetRegistry.Values)
            {
                var found = assets.FirstOrDefault(a => a.SerialNumber == serialNumber);
                if (found != null)
                    return Task.FromResult<OfflineAssetDto?>(found);
            }
        }
        return Task.FromResult<OfflineAssetDto?>(null);
    }

    public Task<List<OfflineAssetDto>> GetAvailableAssetsAsync(string ownerAddress)
    {
        var address = ownerAddress.ToLowerInvariant();
        lock (_assetLock)
        {
            if (_assetRegistry.TryGetValue(address, out var assets))
            {
                var available = assets.Where(a => a.State == AssetState.Free).ToList();
                return Task.FromResult(available);
            }
        }

        return Task.FromResult(new List<OfflineAssetDto>());
    }

    public Task<bool> ChangeAssetStateAsync(string serialNumber, AssetState newState, string? newOwner = null)
    {
        if (string.IsNullOrWhiteSpace(serialNumber))
            return Task.FromResult(false);

        lock (_assetLock)
        {
            foreach (var kvp in _assetRegistry.ToList())
            {
                var assets = kvp.Value;
                var assetIndex = assets.FindIndex(a => a.SerialNumber == serialNumber);
                if (assetIndex != -1)
                {
                    var asset = assets[assetIndex];
                    var finalOwner = string.IsNullOrWhiteSpace(newOwner) ? asset.Owner : newOwner;
                    var updatedAsset = asset with { State = newState, Owner = finalOwner };

                    if (!string.Equals(finalOwner, kvp.Key, StringComparison.OrdinalIgnoreCase))
                    {
                        assets.RemoveAt(assetIndex);
                        var targetKey = finalOwner.ToLowerInvariant();
                        if (!_assetRegistry.TryGetValue(targetKey, out var targetList))
                        {
                            targetList = new List<OfflineAssetDto>();
                            _assetRegistry[targetKey] = targetList;
                        }
                        targetList.RemoveAll(a => a.SerialNumber == serialNumber);
                        targetList.Add(updatedAsset);
                    }
                    else
                    {
                        assets[assetIndex] = updatedAsset;
                    }
                    return Task.FromResult(true);
                }
            }
        }

        return Task.FromResult(false);
    }

    public Task<List<OfflineAssetDto>> GetLockedAssetsAsync(long currentBlock)
    {
        var expired = new List<OfflineAssetDto>();
        lock (_assetLock)
        {
            foreach (var assets in _assetRegistry.Values)
            {
                expired.AddRange(assets.Where(a => a.State == AssetState.PendingTransfer && a.LockTimeoutBlock > 0 && currentBlock > a.LockTimeoutBlock));
            }
        }
        return Task.FromResult(expired);
    }
}
