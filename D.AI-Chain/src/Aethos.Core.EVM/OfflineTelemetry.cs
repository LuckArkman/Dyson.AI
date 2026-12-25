using System.Diagnostics.Metrics;

namespace Aethos.Core.EVM;

/// <summary>
/// Provedor de métricas para a Prometheus, medindo a saúde da rede P2P Offline.
/// (Sprint 10 - Auditoria Node-Side)
/// </summary>
public static class OfflineTelemetry
{
    private static readonly Meter Meter = new Meter("Aethos.Offline.Mempool");
    
    // Contadores Exportados para o Grafana / Prometheus
    public static readonly Counter<long> OfflineTransactionsMatched 
        = Meter.CreateCounter<long>("offline_transactions_matched");
        
    public static readonly Counter<long> OfflineTransactionsFailed 
        = Meter.CreateCounter<long>("offline_transactions_failed");

    public static readonly Counter<double> OfflineReconciliationFeesCollected 
        = Meter.CreateCounter<double>("offline_reconciliation_fees_collected");

    public static void RecordMatchSuccess()
    {
        OfflineTransactionsMatched.Add(1);
    }

    public static void RecordMatchFailure()
    {
        OfflineTransactionsFailed.Add(1);
    }

    public static void RecordReconciliationFee(decimal feeAmount)
    {
        OfflineReconciliationFeesCollected.Add((double)feeAmount);
    }
}
