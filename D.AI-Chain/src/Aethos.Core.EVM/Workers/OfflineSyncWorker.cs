using System;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Aethos.Core.Persistence;
using Aethos.Domain.Entities;
using Aethos.Core.SmartContracts;

namespace Aethos.Core.EVM.Workers;

/// <summary>
/// Worker de Fundo que varre a Mempool Offline em busca de pareamentos entre Pagador e Recebedor.
/// </summary>
public class OfflineSyncWorker : BackgroundService
{
    private readonly OfflineMempoolDb _mempool;
    private readonly OfflineSignatureValidator _signatureValidator;
    private readonly AntiFraudEngine _antiFraudEngine;
    private readonly ILogger<OfflineSyncWorker> _logger;
    private readonly EvmTransactionProcessor _evmProcessor;
    private readonly AccountRegistry _accountRegistry;

    /// <summary>
    /// Taxa de reconciliação mandatória da DAI Chain para operações offline: 0.2% (0.002 / 20 basis points).
    /// </summary>
    public const decimal ReconciliationFeeRate = 0.002m;
    public const decimal ReconciliationFeePercent = 0.2m;

    public OfflineSyncWorker(
        OfflineMempoolDb mempool, 
        OfflineSignatureValidator signatureValidator,
        AntiFraudEngine antiFraudEngine,
        ILogger<OfflineSyncWorker> logger,
        EvmTransactionProcessor evmProcessor,
        AccountRegistry accountRegistry)
    {
        _mempool = mempool;
        _signatureValidator = signatureValidator;
        _antiFraudEngine = antiFraudEngine;
        _logger = logger;
        _evmProcessor = evmProcessor;
        _accountRegistry = accountRegistry;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        _logger.LogInformation("OfflineSyncWorker iniciado. Aguardando blocos offline...");

        while (!stoppingToken.IsCancellationRequested)
        {
            await CleanupExpiredTransactionsAsync(stoppingToken);

            var pendingHashes = await _mempool.GetPendingPayloadHashesAsync();
            foreach (var payloadHash in pendingHashes)
            {
                if (stoppingToken.IsCancellationRequested) break;
                await ProcessPendingBlocksAsync(payloadHash, stoppingToken);
            }
            
            await Task.Delay(5000, stoppingToken);
        }
    }

    /// <summary>
    /// Varre a Mempool e descarta payloads órfãos cujo prazo (Time-Lock) na blockchain já expirou.
    /// </summary>
    private async Task CleanupExpiredTransactionsAsync(CancellationToken token)
    {
        _logger.LogDebug("[MEMPOOL CLEANUP] Varrendo transações expiradas...");
        long currentSimulatedBlock = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        
        var expiredAssets = await _accountRegistry.GetLockedAssetsAsync(currentSimulatedBlock);
        foreach (var asset in expiredAssets)
        {
            _logger.LogWarning($"[MEMPOOL CLEANUP] Ativo {asset.SerialNumber} expirado. Revertendo para estado Free.");
            
            await _evmProcessor.ProcessContractCallAsync("revertExpiredTransfer", new object[] { asset.SerialNumber });
        }
    }

    private async Task ProcessPendingBlocksAsync(string payloadHash, CancellationToken token)
    {
        var payerBlock = await _mempool.GetPayerPayloadAsync(payloadHash);
        var receiverBlock = await _mempool.GetReceiverPayloadAsync(payloadHash);

        if (payerBlock == null && receiverBlock == null) return;

        if (payerBlock != null && receiverBlock == null)
        {
            _logger.LogInformation($"[Primeira Validação] Bloco Pagador {payloadHash} registrado. Aguardando Recebedor.");
            return;
        }
        if (receiverBlock != null && payerBlock == null)
        {
            _logger.LogInformation($"[Primeira Validação] Bloco Recebedor {payloadHash} registrado. Aguardando Pagador.");
            return;
        }

        if (payerBlock != null && receiverBlock != null)
        {
            _logger.LogInformation($"[MATCH ENGINE] Emparelhamento detectado para Hash {payloadHash}! Iniciando conciliação.");

            bool payerValid = await _signatureValidator.ValidatePayerSignatureAsync(payerBlock.PayloadHash, payerBlock.PayerSignature, payerBlock.SenderAddress);
            bool receiverValid = await _signatureValidator.ValidateReceiverSignatureAsync(receiverBlock.ReferencedPayerHash, receiverBlock.ReceiverSignature, receiverBlock.ReceiverAddress);

            if (!payerValid || !receiverValid)
            {
                _logger.LogWarning($"[MATCH ENGINE] Assinaturas Inválidas para {payloadHash}. Descartando transação (Anti-Fraude).");
                await _mempool.RemoveMatchedTransactionAsync(payloadHash);
                return;
            }

            bool integrityValid = await _antiFraudEngine.ValidateTransactionIntegrityAsync(payerBlock, receiverBlock);
            if (!integrityValid)
            {
                _logger.LogCritical($"[MATCH ENGINE] Falha de Integridade/Gasto Duplo para {payloadHash}. Rejeitando!");
                OfflineTelemetry.RecordMatchFailure();
                await _mempool.RemoveMatchedTransactionAsync(payloadHash);
                return;
            }

            // Cálculo da Taxa de Reconciliação DAI Chain (0.2%)
            decimal transactionAmount = payerBlock.Amount > 0 
                ? payerBlock.Amount 
                : (payerBlock.SerialNumbers.Count > 0 ? payerBlock.SerialNumbers.Count : 1m);
            decimal reconciliationFee = transactionAmount * ReconciliationFeeRate;
            decimal netAmount = transactionAmount - reconciliationFee;

            _logger.LogInformation($"[RECONCILIAÇÃO DAI CHAIN] Operação Offline {payloadHash}: Bruto={transactionAmount:F4}, Taxa DAI Chain (0.2%)={reconciliationFee:F4}, Líquido={netAmount:F4} para {receiverBlock.ReceiverAddress}");

            _logger.LogInformation($"[EVM INJECTOR] Iniciando transação on-chain para {payloadHash} com taxa de 0.2%");
            bool evmSuccess = await SubmitSyntheticEvmTransactionAsync(payerBlock, receiverBlock, reconciliationFee);

            if (evmSuccess)
            {
                _logger.LogInformation($"[MATCH ENGINE] SUCESSO. Transação {payloadHash} validada e liquidada na EVM com taxa DAI Chain de 0.2% ({reconciliationFee:F4})!");
                OfflineTelemetry.RecordMatchSuccess();
                OfflineTelemetry.RecordReconciliationFee(reconciliationFee);
                await _mempool.RemoveMatchedTransactionAsync(payloadHash);
            }
            else
            {
                _logger.LogError($"[EVM INJECTOR] Falha ao executar settleOfflineTransfer no Smart Contract.");
                OfflineTelemetry.RecordMatchFailure();
            }
        }
    }

    /// <summary>
    /// Simula o disparo de um ProcessTransactionCommand para o Nó Aethos.
    /// </summary>
    private async Task<bool> SubmitSyntheticEvmTransactionAsync(OfflinePayerPayload payer, OfflineReceiverPayload receiver, decimal reconciliationFee)
    {
        if (payer.SerialNumbers == null || payer.SerialNumbers.Count == 0)
            return false;

        bool allSuccess = true;
        decimal feePerAsset = reconciliationFee / payer.SerialNumbers.Count;

        foreach (var serial in payer.SerialNumbers)
        {
            var result = await _evmProcessor.ProcessContractCallAsync("settleOfflineTransfer", new object[] { serial, receiver.ReceiverAddress, feePerAsset });
            if (!result.IsSuccess) allSuccess = false;
        }

        return allSuccess;
    }
}
