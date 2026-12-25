using System;
using System.Threading.Tasks;
using System.Collections.Generic;
using Aethos.Core.SmartContracts;
using Microsoft.Extensions.Logging;

namespace Aethos.Core.EVM;

/// <summary>
/// Exceção RPC customizada para propagar erros EIP padrões para a Metamask.
/// </summary>
public class RpcException : Exception
{
    public int Code { get; }
    public RpcException(int code, string message) : base(message)
    {
        Code = code;
    }
}

public class TransactionResult
{
    public bool IsSuccess { get; set; }
    public string RevertReason { get; set; } = string.Empty;
}

/// <summary>
/// Processador principal das transações EVM padrão (online).
/// (Sprint 8): Ganha a responsabilidade de consultar ativos bloqueados antes de estimar Gas.
/// </summary>
public class EvmTransactionProcessor
{
    private readonly AccountRegistry _accountRegistry;
    private readonly ILogger<EvmTransactionProcessor>? _logger;

    public EvmTransactionProcessor(AccountRegistry accountRegistry, ILogger<EvmTransactionProcessor>? logger = null)
    {
        _accountRegistry = accountRegistry;
        _logger = logger;
    }

    public Task<TransactionResult> ProcessTransactionAsync(Aethos.Domain.Entities.TransactionEntity transaction)
    {
        return Task.FromResult(new TransactionResult { IsSuccess = true, RevertReason = string.Empty });
    }

    /// <summary>
    /// Roteia e executa métodos chamados no contrato L2 interno.
    /// </summary>
    public async Task<TransactionResult> ProcessContractCallAsync(string methodName, object[]? parameters)
    {
        if (parameters == null || parameters.Length == 0)
        {
            return new TransactionResult { IsSuccess = false, RevertReason = "No parameters provided" };
        }

        try
        {
            if (methodName == "settleOfflineTransfer")
            {
                if (parameters.Length < 2)
                    return new TransactionResult { IsSuccess = false, RevertReason = "Missing serialNumber or toAddress" };

                var serial = parameters[0]?.ToString() ?? string.Empty;
                var toAddress = parameters[1]?.ToString() ?? string.Empty;
                if (string.IsNullOrWhiteSpace(serial) || string.IsNullOrWhiteSpace(toAddress))
                    return new TransactionResult { IsSuccess = false, RevertReason = "Invalid serialNumber or toAddress" };

                var existing = await _accountRegistry.GetAssetAsync(serial);
                if (existing == null || existing.State != AssetState.PendingTransfer)
                    return new TransactionResult { IsSuccess = false, RevertReason = "Asset not found or not in PendingTransfer state" };

                decimal reconciliationFee = 0m;
                if (parameters.Length > 2 && decimal.TryParse(parameters[2]?.ToString(), System.Globalization.NumberStyles.Number, System.Globalization.CultureInfo.InvariantCulture, out var parsedFee))
                {
                    reconciliationFee = parsedFee;
                }

                _logger?.LogInformation($"[EVM Exec] Executando settleOfflineTransfer para Ativo: {serial} -> {toAddress} | Taxa de Reconciliação DAI Chain (0.2%): {reconciliationFee:F4}");
                var updated = await _accountRegistry.ChangeAssetStateAsync(serial, AssetState.Confirmed, toAddress);
                return new TransactionResult { IsSuccess = updated, RevertReason = updated ? string.Empty : "Failed to update asset state" };
            }
            else if (methodName == "revertExpiredTransfer")
            {
                var serial = parameters[0]?.ToString() ?? string.Empty;
                if (string.IsNullOrWhiteSpace(serial))
                    return new TransactionResult { IsSuccess = false, RevertReason = "Invalid serialNumber" };

                _logger?.LogInformation($"[EVM Exec] Executando revertExpiredTransfer para Ativo: {serial}. Retornando para Free.");
                var updated = await _accountRegistry.ChangeAssetStateAsync(serial, AssetState.Free);
                return new TransactionResult { IsSuccess = updated, RevertReason = updated ? string.Empty : "Asset not found" };
            }

            return new TransactionResult { IsSuccess = false, RevertReason = "Method not found or supported" };
        }
        catch (Exception ex)
        {
            _logger?.LogError(ex, $"[EVM Exec] Erro fatal executando o método {methodName}");
            return new TransactionResult { IsSuccess = false, RevertReason = ex.Message };
        }
    }

    public async Task<long> EstimateGasAsync(string fromAddress, string toAddress, string inputData, List<string> requestedSerialNumbers)
    {
        var availableAssets = await _accountRegistry.GetAvailableAssetsAsync(fromAddress);
        
        foreach (var serial in requestedSerialNumbers)
        {
            if (!availableAssets.Exists(a => a.SerialNumber == serial))
            {
                _logger?.LogWarning($"[Hybrid Filter] Tentativa de transação online bloqueada. Ativo {serial} está offline.");
                throw new RpcException(-32001, "Asset locked for offline transaction");
            }
        }

        _logger?.LogInformation($"[Hybrid Filter] Transação permitida. Estimando gas para {fromAddress} -> {toAddress}");
        return 21000;
    }
}
