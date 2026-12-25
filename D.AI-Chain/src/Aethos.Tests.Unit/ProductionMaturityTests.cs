using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Threading;
using System.Threading.Tasks;
using Aethos.Core.AI.LSTM;
using Aethos.Core.EVM;
using Aethos.Core.Governance;
using Aethos.Core.SmartContracts;
using Aethos.Domain.Entities;
using Aethos.Domain.ValueObjects;
using Aethos.Infrastructure.Bridge;
using Aethos.Math.FixedPoint;
using Aethos.Presentation.RPC;
using Aethos.Presentation.RPC.Controllers;
using Aethos.Presentation.RPC.Data;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging;
using Moq;
using Nethereum.Hex.HexConvertors.Extensions;
using Nethereum.Signer;
using Nethereum.Util;
using Xunit;

namespace Aethos.Tests.Unit;

public class ProductionMaturityTests
{
    // --- 1. Value Objects Validation ---

    [Fact]
    public void ContractAddress_ShouldRejectNonHexCharactersWithWordBoundaries()
    {
        var invalid = "0x1234!@#$" + new string('a', 32);
        Assert.Equal(42, invalid.Length);
        Assert.Throws<ArgumentException>(() => ContractAddress.Create(invalid));
    }

    [Fact]
    public void BlockHash_And_ResultHash_ShouldRejectNonHexCharacters()
    {
        var invalid = "0x" + new string('z', 64);
        Assert.Throws<ArgumentException>(() => BlockHash.Create(invalid));
        Assert.Throws<ArgumentException>(() => ResultHash.Create(invalid));
    }

    // --- 2. Proof of Reasoning Determinism ---

    [Fact]
    public void ProofOfReasoning_ShouldBeDeterministicAcrossTimestampsAndCultures()
    {
        var softmax = new FixedPointVector(new[] { FixedPointInt128.FromDouble(0.75), FixedPointInt128.FromDouble(0.25) });
        var trace1 = new[] { new ActivationTrace { LayerIndex = 0, CompressedState = new byte[] { 1, 2, 3 }, Timestamp = 1000 } };
        var trace2 = new[] { new ActivationTrace { LayerIndex = 0, CompressedState = new byte[] { 1, 2, 3 }, Timestamp = 999999 } };

        var prevCulture = Thread.CurrentThread.CurrentCulture;
        try
        {
            Thread.CurrentThread.CurrentCulture = new CultureInfo("pt-BR");
            var porPtBr = ProofOfReasoning.Generate(softmax, trace1);

            Thread.CurrentThread.CurrentCulture = new CultureInfo("en-US");
            var porEnUs = ProofOfReasoning.Generate(softmax, trace2);

            Assert.Equal(porPtBr.Hash, porEnUs.Hash);
        }
        finally
        {
            Thread.CurrentThread.CurrentCulture = prevCulture;
        }
    }

    // --- 3. Offline Payload Hash Security ---

    [Fact]
    public void OfflinePayloadSerializer_ComputePayloadHash_MustBindAmount()
    {
        var basePayload = new OfflinePayerPayload
        {
            Timestamp = 1700000000,
            TxNonce = 1,
            SenderAddress = "0x1111111111111111111111111111111111111111",
            ReceiverAddress = "0x2222222222222222222222222222222222222222",
            SerialNumbers = new List<string> { "SER-1" },
            AssetHashes = new List<string> { "0xabc" },
            Amount = 10m
        };

        var tamperedPayload = basePayload with { Amount = 99999m };

        var hash1 = OfflinePayloadSerializer.ComputePayloadHash(basePayload);
        var hash2 = OfflinePayloadSerializer.ComputePayloadHash(tamperedPayload);

        Assert.NotEqual(hash1, hash2);
    }

    // --- 4. AntiFraudEngine Strict Ownership & PendingTransfer ---

    [Fact]
    public async Task AntiFraudEngine_ShouldRejectEmptySerials_AndNonExistentSerials_AndFreeAssets()
    {
        var registry = new AccountRegistry();
        var logger = new Mock<ILogger<AntiFraudEngine>>();
        var engine = new AntiFraudEngine(registry, logger.Object);

        const string sender = "0x1111111111111111111111111111111111111111";
        const string receiver = "0x2222222222222222222222222222222222222222";
        const string hash = "0xhash123";

        // 4a. Empty serials must fail
        var emptyPayer = new OfflinePayerPayload { PayloadHash = hash, SenderAddress = sender, SerialNumbers = new List<string>() };
        var recv = new OfflineReceiverPayload { ReferencedPayerHash = hash, ReceiverAddress = receiver };
        Assert.False(await engine.ValidateTransactionIntegrityAsync(emptyPayer, recv));

        // 4b. Non-existent serial must fail
        var fakePayer = new OfflinePayerPayload { PayloadHash = hash, SenderAddress = sender, SerialNumbers = new List<string> { "NON_EXISTENT" } };
        Assert.False(await engine.ValidateTransactionIntegrityAsync(fakePayer, recv));

        // 4c. Free asset (not locked) must fail
        await registry.RegisterOrUpdateAssetAsync(sender, new OfflineAssetDto("FREE_1", "0xh", sender, AssetState.Free));
        var freePayer = new OfflinePayerPayload { PayloadHash = hash, SenderAddress = sender, SerialNumbers = new List<string> { "FREE_1" } };
        Assert.False(await engine.ValidateTransactionIntegrityAsync(freePayer, recv));

        // 4d. PendingTransfer owned by sender must succeed
        await registry.RegisterOrUpdateAssetAsync(sender, new OfflineAssetDto("LOCKED_1", "0xh", sender, AssetState.PendingTransfer));
        var validPayer = new OfflinePayerPayload { PayloadHash = hash, SenderAddress = sender, SerialNumbers = new List<string> { "LOCKED_1" } };
        Assert.True(await engine.ValidateTransactionIntegrityAsync(validPayer, recv));
    }

    // --- 5. EvmTransactionProcessor Null Logger & State Enforcement ---

    [Fact]
    public async Task EvmTransactionProcessor_ShouldHandleNullLogger_AndRejectUnregisteredAsset()
    {
        var registry = new AccountRegistry();
        var processor = new EvmTransactionProcessor(registry, logger: null);

        var result = await processor.ProcessContractCallAsync("settleOfflineTransfer", new object[] { "MISSING_SERIAL", "0x2222222222222222222222222222222222222222", 0.2m });
        Assert.False(result.IsSuccess);
    }

    // --- 6. GovernanceVoting Anti-Double-Vote & Positive Stake ---

    [Fact]
    public async Task GovernanceVoting_ShouldPreventDoubleVote_AndRejectNonPositiveStake()
    {
        var logger = new Mock<ILogger<GovernanceVoting>>();
        var voting = new GovernanceVoting(logger.Object);

        await voting.CastVoteAsync("prop-1", "0xVal1", 60m, true);
        await voting.CastVoteAsync("prop-1", "0xVal1", 60m, true); // duplicate vote must be ignored
        await voting.CastVoteAsync("prop-1", "0xVal2", -100m, true); // negative stake must be ignored

        Assert.False(voting.IsProposalApproved("prop-1", 100m));
        Assert.True(voting.IsProposalApproved("prop-1", 60m));
    }

    // --- 7. MerkleProofGenerator Solidity Compatibility (EscapeHatch.sol) ---

    [Fact]
    public void MerkleProofGenerator_ShouldMatchSolidityEscapeHatchSortedPairVerification()
    {
        var gen = new MerkleProofGenerator();
        var addr1 = "0x1111111111111111111111111111111111111111";
        var addr2 = "0x2222222222222222222222222222222222222222";
        var addr3 = "0x3333333333333333333333333333333333333333";
        var addresses = new List<string> { addr1, addr2, addr3 };
        var amounts = new List<decimal> { 100m, 250m, 50m };

        var proof = gen.GenerateUserProof(addresses, amounts, addr2);
        var root = gen.ComputeRoot(addresses, amounts);

        Assert.NotEmpty(proof);
        Assert.True(MerkleProofGenerator.VerifySolidityProof(proof, root, addr2, 250m));
        Assert.False(MerkleProofGenerator.VerifySolidityProof(proof, root, addr2, 999m));
    }

    // --- 8. JSON-RPC ChainId Unification ---

    [Fact]
    public void EthMethodRouter_ChainId_ShouldBeCanonical0xAE7()
    {
        var router = new EthMethodRouter();
        Assert.Equal("0xAE7", router.ChainId());
    }

    // --- 9. AiWalletController Transfer Security ---

    [Fact]
    public void AiWalletController_Transfer_ShouldEnforcePositiveAmount_SufficientBalance_AndBoundMessage()
    {
        var key = EthECKey.GenerateKey();
        var from = key.GetPublicAddress();
        var to = EthECKey.GenerateKey().GetPublicAddress();
        var signer = new EthereumMessageSigner();

        MongoDbService.Wallets.InsertOne(new WalletData { Address = from, Balance = "50" });
        MongoDbService.Wallets.InsertOne(new WalletData { Address = to, Balance = "10" });

        var controller = new AiWalletController();

        // 9a. Negative amount must be rejected
        var negNonce = Guid.NewGuid().ToString("N");
        var negMsg = AiWalletController.BuildCanonicalTransferMessage(from, to, "-10", negNonce);
        var negRes = controller.Transfer(new TransferRequest
        {
            From = from,
            To = to,
            Amount = "-10",
            Nonce = negNonce,
            Message = negMsg,
            Signature = signer.EncodeUTF8AndSign(negMsg, key)
        });
        Assert.IsType<BadRequestObjectResult>(negRes);

        // 9b. Arbitrary unbound message must be rejected
        var unboundNonce = Guid.NewGuid().ToString("N");
        var unboundRes = controller.Transfer(new TransferRequest
        {
            From = from,
            To = to,
            Amount = "10",
            Nonce = unboundNonce,
            Message = "hello world",
            Signature = signer.EncodeUTF8AndSign("hello world", key)
        });
        Assert.IsType<BadRequestObjectResult>(unboundRes);

        // 9c. Insufficient balance must be rejected
        var overNonce = Guid.NewGuid().ToString("N");
        var overMsg = AiWalletController.BuildCanonicalTransferMessage(from, to, "100", overNonce);
        var overRes = controller.Transfer(new TransferRequest
        {
            From = from,
            To = to,
            Amount = "100",
            Nonce = overNonce,
            Message = overMsg,
            Signature = signer.EncodeUTF8AndSign(overMsg, key)
        });
        Assert.IsType<BadRequestObjectResult>(overRes);

        // 9d. Valid transfer succeeds and updates both balances accurately
        var okNonce = Guid.NewGuid().ToString("N");
        var okMsg = AiWalletController.BuildCanonicalTransferMessage(from, to, "20", okNonce);
        var okRes = controller.Transfer(new TransferRequest
        {
            From = from,
            To = to,
            Amount = "20",
            Nonce = okNonce,
            Message = okMsg,
            Signature = signer.EncodeUTF8AndSign(okMsg, key)
        });
        Assert.IsType<OkObjectResult>(okRes);

        var senderWallet = MongoDbService.Wallets.Find(w => w.Address == from).First();
        var receiverWallet = MongoDbService.Wallets.Find(w => w.Address == to).First();
        Assert.Equal("30", senderWallet.Balance);
        Assert.Equal("30", receiverWallet.Balance);
    }
}
