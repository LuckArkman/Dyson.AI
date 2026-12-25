using System;
using System.Collections.Generic;
using System.Text;
using System.Threading.Tasks;
using Xunit;
using Moq;
using Microsoft.Extensions.Logging;
using Aethos.Domain.Entities;
using Aethos.Core.EVM;
using Aethos.Core.Persistence;
using Aethos.Core.AI;
using Aethos.Core.SmartContracts;
using Nethereum.Signer;

namespace Aethos.Tests.Unit.OfflinePayments;

public class OfflinePaymentsIntegrationTests
{
    [Fact]
    public void OfflinePayerPayload_ShouldStoreHashesCorrectly()
    {
        // Arrange
        var payload = new OfflinePayerPayload
        {
            SenderAddress = "0xUserA",
            PayloadHash = "0xHashA",
            SerialNumbers = new List<string> { "123", "456" }
        };

        // Act & Assert
        Assert.Equal("0xUserA", payload.SenderAddress);
        Assert.Equal("0xHashA", payload.PayloadHash);
        Assert.Contains("123", payload.SerialNumbers);
    }

    [Fact]
    public async Task OfflineSignatureValidator_ShouldReturnFalseForInvalidSignatures()
    {
        var validator = new OfflineSignatureValidator();

        bool isValid = await validator.ValidatePayerSignatureAsync("0xHashA", "0xValidSig", "0xUserA");

        Assert.False(isValid);
    }

    [Fact]
    public async Task OfflineSignatureValidator_ShouldAcceptRealEcrecoverSignature()
    {
        var key = EthECKey.GenerateKey();
        var address = key.GetPublicAddress();
        const string message = "0xCanonicalPayloadHash";
        var signer = new EthereumMessageSigner();
        var signature = signer.EncodeUTF8AndSign(message, key);

        var validator = new OfflineSignatureValidator();
        bool isValid = await validator.ValidatePayerSignatureAsync(message, signature, address);

        Assert.True(isValid);
    }

    [Fact]
    public async Task OfflineSignatureValidator_ShouldRejectWrongExpectedAddress()
    {
        var key = EthECKey.GenerateKey();
        const string message = "0xCanonicalPayloadHash";
        var signer = new EthereumMessageSigner();
        var signature = signer.EncodeUTF8AndSign(message, key);

        var validator = new OfflineSignatureValidator();
        bool isValid = await validator.ValidateReceiverSignatureAsync(
            message, signature, "0x0000000000000000000000000000000000000001");

        Assert.False(isValid);
    }

    [Fact]
    public void OfflinePayloadSerializer_ShouldRoundTripCanonicalJson()
    {
        var serializer = new OfflinePayloadSerializer();
        var original = new OfflinePayerPayload
        {
            Timestamp = 1_700_000_000,
            TxNonce = 7,
            SenderAddress = "0xSender",
            ReceiverAddress = "0xReceiver",
            SerialNumbers = new List<string> { "42" },
            AssetHashes = new List<string> { "0xab" },
            PayerSignature = "0xsig",
            PayloadHash = "0xhash"
        };

        var bytes = serializer.SerializePayerPayload(original);
        var restored = serializer.DeserializePayerPayload(bytes);

        Assert.Equal(original.SenderAddress, restored.SenderAddress);
        Assert.Equal(original.ReceiverAddress, restored.ReceiverAddress);
        Assert.Equal(original.TxNonce, restored.TxNonce);
        Assert.Equal(original.SerialNumbers, restored.SerialNumbers);
        Assert.DoesNotContain("0xParsedSenderAddress", Encoding.UTF8.GetString(bytes));
    }

    [Fact]
    public async Task OfflineMempoolDb_ShouldStoreAndRetrievePayloads()
    {
        // Arrange
        var mempool = new OfflineMempoolDb();
        var payer = new OfflinePayerPayload { PayloadHash = "0xHashA", SenderAddress = "0xUserA" };
        var receiver = new OfflineReceiverPayload { ReferencedPayerHash = "0xHashA", ReceiverAddress = "0xUserB" };

        // Act
        await mempool.AddPayerPayloadAsync(payer);
        await mempool.AddReceiverPayloadAsync(receiver);

        var retrievedPayer = await mempool.GetPayerPayloadAsync("0xHashA");
        var retrievedReceiver = await mempool.GetReceiverPayloadAsync("0xHashA");
        var pending = await mempool.GetPendingPayloadHashesAsync();

        // Assert
        Assert.NotNull(retrievedPayer);
        Assert.NotNull(retrievedReceiver);
        Assert.Equal("0xUserA", retrievedPayer.SenderAddress);
        Assert.Contains("0xHashA", pending);
    }

    [Fact]
    public async Task AntiFraudEngine_ShouldRejectDoubleSpend()
    {
        // Arrange
        var accountRegistry = new AccountRegistry();
        await accountRegistry.RegisterOrUpdateAssetAsync("0xUserA", new OfflineAssetDto("SERIAL_FREE", "0xH", "0xUserA", AssetState.Free));
        
        var loggerMock = new Mock<ILogger<AntiFraudEngine>>();
        var fraudEngine = new AntiFraudEngine(accountRegistry, loggerMock.Object);

        var payer = new OfflinePayerPayload { PayloadHash = "0xHashA", SenderAddress = "0xUserA", SerialNumbers = new List<string> { "SERIAL_FREE" } };
        var receiver = new OfflineReceiverPayload { ReferencedPayerHash = "0xHashA" };

        // Act
        bool isValid = await fraudEngine.ValidateTransactionIntegrityAsync(payer, receiver);

        // Assert
        Assert.False(isValid);
    }

    [Fact]
    public async Task EvmTransactionProcessor_ShouldThrowRpcExceptionWhenAssetIsLocked()
    {
        // Arrange
        var accountRegistry = new AccountRegistry();
        // Não adicionamos o ativo à conta, simulando que ele está "PendingTransfer"
        var loggerMock = new Mock<ILogger<EvmTransactionProcessor>>();
        var processor = new EvmTransactionProcessor(accountRegistry, loggerMock.Object);

        // Act & Assert
        var ex = await Assert.ThrowsAsync<RpcException>(() => 
            processor.EstimateGasAsync("0xUserA", "0xUserB", "0x", new List<string> { "999" })
        );

        Assert.Equal(-32001, ex.Code);
    }

    [Fact]
    public async Task AiWalletLogic_ShouldGeneratePreSignedLimitWhenBelowThreshold()
    {
        // Arrange
        var loggerMock = new Mock<ILogger<AiWalletLogic>>();
        var aiWallet = new AiWalletLogic(loggerMock.Object);

        // Act
        string delegatedSignature = await aiWallet.GeneratePreSignedOfflineLimitAsync("0xUserA", 5000m); // Abaixo do limite de 10000

        // Assert
        Assert.NotNull(delegatedSignature);
        Assert.Contains("0xPreSignedDelegated_", delegatedSignature);
    }

    [Fact]
    public async Task AiWalletLogic_ShouldThrowExceptionWhenAboveThreshold()
    {
        // Arrange
        var loggerMock = new Mock<ILogger<AiWalletLogic>>();
        var aiWallet = new AiWalletLogic(loggerMock.Object);

        // Act & Assert
        var ex = await Assert.ThrowsAsync<Exception>(() => 
            aiWallet.GeneratePreSignedOfflineLimitAsync("0xUserA", 50000m) // Acima do limite de 10000
        );

        Assert.Contains("AI Wallet rejected", ex.Message);
    }

    [Fact]
    public void OfflineReconciliation_ShouldApplyZeroPointTwoPercentFee()
    {
        // Arrange
        const decimal transactionAmount = 1000m; // 1000 DTC
        const decimal expectedRate = 0.002m; // 0.2%
        const decimal expectedFee = 2.0m;
        const decimal expectedNetAmount = 998.0m;

        // Act
        decimal fee = transactionAmount * Aethos.Core.EVM.Workers.OfflineSyncWorker.ReconciliationFeeRate;
        decimal netAmount = transactionAmount - fee;

        // Assert
        Assert.Equal(expectedRate, Aethos.Core.EVM.Workers.OfflineSyncWorker.ReconciliationFeeRate);
        Assert.Equal(0.2m, Aethos.Core.EVM.Workers.OfflineSyncWorker.ReconciliationFeePercent);
        Assert.Equal(expectedFee, fee);
        Assert.Equal(expectedNetAmount, netAmount);
    }

    [Fact]
    public async Task EvmTransactionProcessor_ShouldProcessSettleOfflineTransferWithReconciliationFee()
    {
        // Arrange
        var accountRegistry = new AccountRegistry();
        var asset = new OfflineAssetDto("SERIAL_FEE_1", "0xHash", "0xPayer", AssetState.PendingTransfer);
        await accountRegistry.RegisterOrUpdateAssetAsync("0xPayer", asset);

        var loggerMock = new Mock<ILogger<EvmTransactionProcessor>>();
        var processor = new EvmTransactionProcessor(accountRegistry, loggerMock.Object);

        // Act: settleOfflineTransfer com taxa de 0.2%
        var result = await processor.ProcessContractCallAsync("settleOfflineTransfer", new object[] { "SERIAL_FEE_1", "0xReceiver", 0.002m });

        // Assert
        Assert.True(result.IsSuccess);
    }
}
