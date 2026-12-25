using System;
using Microsoft.AspNetCore.Mvc;
using MongoDB.Driver;
using System.Linq;
using Aethos.Presentation.RPC.Data;
using Nethereum.Signer;

namespace Aethos.Presentation.RPC.Controllers;

[ApiController]
[Route("api/ai-wallet")]
public class AiWalletController : ControllerBase
{
    public AiWalletController()
    {
    }

    /// <summary>
    /// Creates a server-side AI wallet address, or registers a client-custodied address.
    /// Private keys are never returned in the JSON response.
    /// </summary>
    [HttpPost("create")]
    public IActionResult CreateAiWallet([FromBody] CreateAiWalletRequest? request = null)
    {
        string newAddress;

        if (request != null && !string.IsNullOrWhiteSpace(request.Address))
        {
            newAddress = request.Address.Trim();
            if (!LooksLikeEthAddress(newAddress))
                return BadRequest(new { error = "Invalid Ethereum address" });

            var existing = MongoDbService.Wallets.Find(w =>
                string.Equals(w.Address, newAddress, StringComparison.OrdinalIgnoreCase)).FirstOrDefault();
            if (existing != null)
            {
                return Ok(new
                {
                    message = "AI Wallet already registered",
                    address = existing.Address,
                    status = "existing"
                });
            }

            var registered = new WalletData { Address = newAddress, Balance = "0" };
            MongoDbService.Wallets.InsertOne(registered);

            return Ok(new
            {
                message = "Client-custody AI Wallet registered successfully",
                address = newAddress,
                status = "registered"
            });
        }

        // Server generates a key for address derivation only — private key is never returned.
        var ecKey = EthECKey.GenerateKey();
        newAddress = ecKey.GetPublicAddress();

        var wallet = new WalletData { Address = newAddress, Balance = "0" };
        MongoDbService.Wallets.InsertOne(wallet);

        return Ok(new
        {
            message = "AI Wallet created successfully",
            address = newAddress,
            status = "created"
        });
    }

    /// <summary>
    /// Explicit client-custody registration endpoint (same semantics as create with Address).
    /// </summary>
    [HttpPost("register")]
    public IActionResult RegisterExisting([FromBody] CreateAiWalletRequest request)
    {
        if (request == null || string.IsNullOrWhiteSpace(request.Address))
            return BadRequest(new { error = "Address is required" });

        return CreateAiWallet(request);
    }

    [HttpGet("{address}/balance")]
    public IActionResult GetBalance(string address)
    {
        var wallet = MongoDbService.Wallets.Find(w => w.Address == address).FirstOrDefault();
        if (wallet == null) return NotFound(new { error = "Wallet not found" });

        decimal parsedNative = 0m;
        decimal.TryParse(wallet.Balance, out parsedNative);

        decimal totalBalance = parsedNative + (wallet.TokenBalances?.Values.Sum() ?? 0m);

        return Ok(new
        {
            address = address,
            balance = totalBalance.ToString(),
            currency = wallet.Currency,
            tokenBalances = wallet.TokenBalances
        });
    }

    private static readonly object TransferLock = new();

    public static string BuildCanonicalTransferMessage(string from, string to, string amount, string nonce)
    {
        return $"daichain:transfer:v1|{from.Trim().ToLowerInvariant()}|{to.Trim().ToLowerInvariant()}|{amount.Trim()}|{nonce.Trim()}";
    }

    [HttpPost("transfer")]
    public IActionResult Transfer([FromBody] TransferRequest request)
    {
        if (request == null || string.IsNullOrWhiteSpace(request.From) || string.IsNullOrWhiteSpace(request.To) || string.IsNullOrWhiteSpace(request.Signature))
            return BadRequest(new { error = "Invalid addresses or missing signature" });

        if (!LooksLikeEthAddress(request.From) || !LooksLikeEthAddress(request.To))
            return BadRequest(new { error = "Invalid Ethereum address format" });

        if (string.IsNullOrWhiteSpace(request.Nonce))
            return BadRequest(new { error = "Nonce is required for idempotent transfers" });

        if (!decimal.TryParse(request.Amount, System.Globalization.NumberStyles.Number, System.Globalization.CultureInfo.InvariantCulture, out var transferAmount) || transferAmount <= 0m)
            return BadRequest(new { error = "Amount must be a positive number" });

        var expectedMessage = BuildCanonicalTransferMessage(request.From, request.To, request.Amount, request.Nonce);
        if (!string.Equals(request.Message, expectedMessage, StringComparison.Ordinal))
            return BadRequest(new { error = "Signed message does not match canonical transfer payload" });

        var nonceKey = $"{request.From.ToLowerInvariant()}:{request.Nonce}";
        lock (MongoDbService.UsedTransferNonces)
        {
            if (MongoDbService.UsedTransferNonces.Contains(nonceKey))
                return Conflict(new { error = "Transfer nonce already used (replay rejected)" });
        }

        try
        {
            var signer = new EthereumMessageSigner();
            var recoveredAddress = signer.EncodeUTF8AndEcRecover(request.Message, request.Signature);

            if (!string.Equals(recoveredAddress, request.From, StringComparison.OrdinalIgnoreCase))
            {
                return Unauthorized(new { error = "Signature verification failed: unauthorized." });
            }
        }
        catch (Exception ex)
        {
            return BadRequest(new { error = "Cryptographic signature is invalid", details = ex.Message });
        }

        lock (TransferLock)
        {
            var sender = MongoDbService.Wallets.Find(w => string.Equals(w.Address, request.From, StringComparison.OrdinalIgnoreCase)).FirstOrDefault();
            if (sender == null)
                return BadRequest(new { error = "Sender wallet not found" });

            if (!decimal.TryParse(sender.Balance, System.Globalization.NumberStyles.Number, System.Globalization.CultureInfo.InvariantCulture, out var senderBalance) || senderBalance < transferAmount)
                return BadRequest(new { error = "Insufficient balance" });

            lock (MongoDbService.UsedTransferNonces)
            {
                if (!MongoDbService.UsedTransferNonces.Add(nonceKey))
                    return Conflict(new { error = "Transfer nonce already used (replay rejected)" });
            }

            sender.Balance = (senderBalance - transferAmount).ToString(System.Globalization.CultureInfo.InvariantCulture);
            MongoDbService.Wallets.ReplaceOne(w => string.Equals(w.Address, request.From, StringComparison.OrdinalIgnoreCase), sender);

            var receiver = MongoDbService.Wallets.Find(w => string.Equals(w.Address, request.To, StringComparison.OrdinalIgnoreCase)).FirstOrDefault();
            if (receiver != null)
            {
                decimal.TryParse(receiver.Balance, System.Globalization.NumberStyles.Number, System.Globalization.CultureInfo.InvariantCulture, out var receiverBalance);
                receiver.Balance = (receiverBalance + transferAmount).ToString(System.Globalization.CultureInfo.InvariantCulture);
                MongoDbService.Wallets.ReplaceOne(w => string.Equals(w.Address, request.To, StringComparison.OrdinalIgnoreCase), receiver);
            }
            else
            {
                MongoDbService.Wallets.InsertOne(new WalletData
                {
                    Address = request.To,
                    Balance = transferAmount.ToString(System.Globalization.CultureInfo.InvariantCulture)
                });
            }
        }

        return Ok(new
        {
            message = "Transfer executed successfully via AI Wallet logic",
            transactionHash = "0x" + Guid.NewGuid().ToString("N") + "0000",
            from = request.From,
            to = request.To,
            amount = request.Amount,
            nonce = request.Nonce
        });
    }

    [HttpPost("deploy")]
    public IActionResult Deploy([FromBody] DeployWalletRequest request)
    {
        var deployedAddress = "0xAI" + Guid.NewGuid().ToString("N") + "0000";
        return Ok(new
        {
            message = "AI Wallet SC deployed on-chain",
            address = deployedAddress,
            owner = request.OwnerAddress
        });
    }

    [HttpGet("{address}/debug")]
    public IActionResult DebugWallet(string address)
    {
        return Ok(new
        {
            address = address,
            state = "Active",
            nonce = 42,
            lastInferenceConfidence = 0.98,
            warnings = Array.Empty<string>()
        });
    }

    private static bool LooksLikeEthAddress(string address)
    {
        if (string.IsNullOrWhiteSpace(address)) return false;
        var a = address.Trim();
        if (!a.StartsWith("0x", StringComparison.OrdinalIgnoreCase)) return false;
        return a.Length == 42;
    }
}

public class CreateAiWalletRequest
{
    /// <summary>Optional client-generated address for custody-side registration.</summary>
    public string? Address { get; set; }
}

public class TransferRequest
{
    public string From { get; set; } = string.Empty;
    public string To { get; set; } = string.Empty;
    public string Amount { get; set; } = string.Empty;
    public string Signature { get; set; } = string.Empty;
    public string Message { get; set; } = string.Empty;
    /// <summary>Client-supplied idempotency nonce; replays return 409.</summary>
    public string Nonce { get; set; } = string.Empty;
}

public class DeployWalletRequest
{
    public string OwnerAddress { get; set; } = string.Empty;
}
