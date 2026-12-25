using System.Linq;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using Aethos.Domain.Entities;
using Aethos.Core.SmartContracts;

namespace Aethos.Core.EVM;

/// <summary>
/// Motor Anti-Fraude (Sprint 5) que impede o gasto duplo (Double Spend)
/// e tentativas de repúdio (Chargeback) após transações offline.
/// </summary>
public class AntiFraudEngine
{
    private readonly AccountRegistry _accountRegistry;
    private readonly ILogger<AntiFraudEngine> _logger;

    public AntiFraudEngine(AccountRegistry accountRegistry, ILogger<AntiFraudEngine> logger)
    {
        _accountRegistry = accountRegistry;
        _logger = logger;
    }

    /// <summary>
    /// Verifica bit-a-bit o emparelhamento, o Double Spend e impõe a rejeição de divergências.
    /// Retorna TRUE se a transação for matematicamente legítima e à prova de balas.
    /// </summary>
    public async Task<bool> ValidateTransactionIntegrityAsync(OfflinePayerPayload payer, OfflineReceiverPayload receiver)
    {
        // 1. Matching Bit-a-Bit de Segunda Etapa
        if (string.IsNullOrWhiteSpace(payer.PayloadHash) || payer.PayloadHash != receiver.ReferencedPayerHash)
        {
            _logger.LogWarning($"[Anti-Fraude] HashMismatch: Recebedor referenciou {receiver.ReferencedPayerHash} mas Pagador enviou {payer.PayloadHash}");
            return false;
        }

        // 2. Exigir ao menos um ativo serializado
        if (payer.SerialNumbers == null || payer.SerialNumbers.Count == 0)
        {
            _logger.LogWarning("[Anti-Fraude] Payload offline sem SerialNumbers rejeitado.");
            return false;
        }

        // 3. Prevenção de Gasto Duplo (Double Spend): cada serial deve existir, pertencer ao SenderAddress e estar em PendingTransfer
        foreach (var serial in payer.SerialNumbers)
        {
            var asset = await _accountRegistry.GetAssetAsync(serial);
            if (asset == null)
            {
                _logger.LogCritical($"[Anti-Fraude] Ativo inexistente rejeitado: {serial}.");
                return false;
            }

            if (!string.Equals(asset.Owner, payer.SenderAddress, System.StringComparison.OrdinalIgnoreCase))
            {
                _logger.LogCritical($"[Anti-Fraude] Divergência de proprietário para {serial}: dono={asset.Owner}, pagador={payer.SenderAddress}.");
                return false;
            }

            if (asset.State != AssetState.PendingTransfer)
            {
                _logger.LogCritical($"[Anti-Fraude] Gasto Duplo Detectado! O ativo {serial} está em estado {asset.State}, e não PendingTransfer.");
                return false;
            }
        }

        _logger.LogInformation("[Anti-Fraude] Transação Offline verificada com sucesso. Nenhuma fraude detectada.");
        return true;
    }
}
