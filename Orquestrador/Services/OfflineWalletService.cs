using System.Collections.Concurrent;
using Dtos;
using Microsoft.Extensions.Logging;

namespace Services;

/// <summary>
/// Orchestrator-side offline sync/lock staging (pairs with D.AI-Chain OfflineSyncWorker).
/// </summary>
public class OfflineWalletService
{
    private readonly ConcurrentDictionary<string, OfflineSyncRequest> _pendingSync = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, OfflineLockRequest> _locks = new(StringComparer.OrdinalIgnoreCase);
    private readonly ILogger<OfflineWalletService> _logger;

    /// <summary>
    /// Taxa mandatória de reconciliação de operações offline da DAI Chain: 0.2% (0.002 / 20 basis points).
    /// </summary>
    public const decimal ReconciliationFeeRate = 0.002m;
    public const decimal ReconciliationFeePercent = 0.2m;

    public OfflineWalletService(ILogger<OfflineWalletService> logger)
    {
        _logger = logger;
    }

    public object Sync(OfflineSyncRequest request)
    {
        if (string.IsNullOrWhiteSpace(request.PayloadHash))
            throw new ArgumentException("PayloadHash is required");

        decimal amount = request.Amount ?? 0m;
        decimal fee = amount * ReconciliationFeeRate;
        decimal netAmount = amount - fee;

        _pendingSync[request.PayloadHash] = request;
        _logger.LogInformation("Offline sync staged for hash {Hash} com taxa de reconciliação DAI Chain 0.2% (Bruto: {Amount}, Taxa: {Fee}, Líquido: {Net})", 
            request.PayloadHash, amount, fee, netAmount);

        return new
        {
            success = true,
            payloadHash = request.PayloadHash,
            status = "queued",
            reconciliationFeePercent = ReconciliationFeePercent,
            reconciliationFeeRate = ReconciliationFeeRate,
            amount = amount,
            reconciliationFee = fee,
            netAmount = netAmount,
            hasPayer = !string.IsNullOrWhiteSpace(request.PayerPayloadJson),
            hasReceiver = !string.IsNullOrWhiteSpace(request.ReceiverPayloadJson)
        };
    }

    public object Lock(OfflineLockRequest request)
    {
        if (string.IsNullOrWhiteSpace(request.WalletAddress) || string.IsNullOrWhiteSpace(request.SerialNumber))
            throw new ArgumentException("WalletAddress and SerialNumber are required");

        var key = $"{request.WalletAddress}:{request.SerialNumber}";
        _locks[key] = request;
        _logger.LogInformation("Offline lock for asset {Serial} by {Wallet}", request.SerialNumber, request.WalletAddress);

        return new
        {
            success = true,
            walletAddress = request.WalletAddress,
            serialNumber = request.SerialNumber,
            timeoutBlocks = request.TimeoutBlocks,
            status = "locked"
        };
    }
}
