using System;
using System.Threading.Tasks;
using Nethereum.Signer;

namespace Aethos.Core.EVM;

/// <summary>
/// Valida assinaturas ECDSA dos blocos locais (offline) via ecrecover (Nethereum).
/// </summary>
public class OfflineSignatureValidator
{
    /// <summary>
    /// Valida se a assinatura do Pagador confere com o endereço do remetente (SenderAddress).
    /// </summary>
    public Task<bool> ValidatePayerSignatureAsync(string payloadHash, string signature, string expectedSenderAddress)
    {
        return Task.FromResult(RecoverAndMatch(payloadHash, signature, expectedSenderAddress));
    }

    /// <summary>
    /// Valida se a assinatura do Recebedor confere e se amarra ao hash original do Pagador.
    /// </summary>
    public Task<bool> ValidateReceiverSignatureAsync(string referencedPayerHash, string signature, string expectedReceiverAddress)
    {
        return Task.FromResult(RecoverAndMatch(referencedPayerHash, signature, expectedReceiverAddress));
    }

    private static bool RecoverAndMatch(string message, string signature, string expectedAddress)
    {
        if (string.IsNullOrWhiteSpace(message) ||
            string.IsNullOrWhiteSpace(signature) ||
            string.IsNullOrWhiteSpace(expectedAddress))
        {
            return false;
        }

        try
        {
            var signer = new EthereumMessageSigner();
            var recovered = signer.EncodeUTF8AndEcRecover(message, signature);
            return string.Equals(recovered, expectedAddress, StringComparison.OrdinalIgnoreCase);
        }
        catch
        {
            return false;
        }
    }
}
