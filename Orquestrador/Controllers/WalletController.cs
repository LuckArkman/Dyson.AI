using System.Text;
using Dtos;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging;
using Services;

namespace Controllers;

[ApiController]
[Route("api/[controller]")]
public class WalletController : ControllerBase
{
    private readonly WalletService _walletService;
    private readonly OfflineWalletService _offlineWalletService;
    private readonly ILogger<WalletController> _logger;

    public WalletController(
        WalletService walletService,
        OfflineWalletService offlineWalletService,
        ILogger<WalletController> logger)
    {
        _walletService = walletService;
        _offlineWalletService = offlineWalletService;
        _logger = logger;
    }

    [HttpPost("create")]
    [Authorize]
    public async Task<IActionResult> CreateWallet()
    {
        // Delega para D.AI-Chain a criação e abstração da chave privada
        var address = await _walletService.CreateWalletAsync();

        // Retorna a chave pública. A privada agora é null pois é gerenciada pelo Ledger.
        return Ok(new { PublicKey = address, PrivateKey = (string)null });
    }
    
    [HttpPost("balance")]
    public async Task<IActionResult> GetBalance([FromBody] WalletRequest request)
    {
        try
        {
            
            if (request == null || string.IsNullOrWhiteSpace(request.WalletAddress))
                return BadRequest(new { Message = "Endereço da carteira é obrigatório." });

            var balance = await _walletService.GetBalanceAsync(request.WalletAddress);

            return Ok(new
            {
                address = request.WalletAddress,
                balance
            });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao processar saldo da carteira.");
            return StatusCode(500, new { Message = "Erro inesperado ao processar sua solicitação." });
        }
    }

    /// <summary>Web-compat GET alias for balance (?address=0x...).</summary>
    [HttpGet("balance")]
    public async Task<IActionResult> GetBalanceByQuery([FromQuery] string address)
    {
        return await GetBalance(new WalletRequest { WalletAddress = address ?? string.Empty });
    }
    
    /// <summary>
    /// Consulta o histórico de transações de uma carteira.
    /// </summary>
    [HttpPost("history")]
    public async Task<IActionResult> GetHistory([FromBody] WalletRequest request)
    {
        try
        {
            // Use diretamente, sem decodificação
            if (string.IsNullOrWhiteSpace(request.WalletAddress))
                return BadRequest(new { Message = "O endereço da carteira não pode ser vazio." });

            var history = await _walletService.GetHistoryAsync(request.WalletAddress);
            return Ok(history);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao processar histórico da carteira.");
            return StatusCode(500, new { Message = "Erro inesperado ao processar sua solicitação." });
        }
    }

    /// <summary>Web-compat GET alias for history (?address=0x...).</summary>
    [HttpGet("history")]
    public async Task<IActionResult> GetHistoryByQuery([FromQuery] string address)
    {
        return await GetHistory(new WalletRequest { WalletAddress = address ?? string.Empty });
    }

    [HttpPost("offline-sync")]
    [Authorize]
    public IActionResult OfflineSync([FromBody] OfflineSyncRequest request)
    {
        try
        {
            if (request == null)
                return BadRequest(new { Message = "Payload de sync é obrigatório." });

            return Ok(_offlineWalletService.Sync(request));
        }
        catch (ArgumentException ex)
        {
            return BadRequest(new { Message = ex.Message });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro no offline-sync.");
            return StatusCode(500, new { Message = "Erro inesperado no offline-sync." });
        }
    }

    [HttpPost("offline-lock")]
    [Authorize]
    public IActionResult OfflineLock([FromBody] OfflineLockRequest request)
    {
        try
        {
            if (request == null)
                return BadRequest(new { Message = "Payload de lock é obrigatório." });

            return Ok(_offlineWalletService.Lock(request));
        }
        catch (ArgumentException ex)
        {
            return BadRequest(new { Message = ex.Message });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro no offline-lock.");
            return StatusCode(500, new { Message = "Erro inesperado no offline-lock." });
        }
    }
    
    [HttpPost("contracts")]
    public async Task<IActionResult> GetContracts([FromBody] WalletRequest request)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(request.WalletAddress))
                return BadRequest(new { Message = "O endereço da carteira não pode ser vazio." });

            var contracts = await _walletService.GetSmartContractsAsync(request.WalletAddress);
            return Ok(contracts);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao processar contratos da carteira.");
            return StatusCode(500, new { Message = "Erro inesperado ao processar sua solicitação." });
        }
    }
    
    [HttpPost("ai-contracts")]
    public async Task<IActionResult> GetAiContracts([FromBody] WalletRequest request)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(request.WalletAddress))
                return BadRequest(new { Message = "O endereço da carteira não pode ser vazio." });

            var contracts = await _walletService.GetAiContractsAsync(request.WalletAddress);
            return Ok(contracts);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao processar ai contracts da carteira.");
            return StatusCode(500, new { Message = "Erro inesperado ao processar sua solicitação." });
        }
    }
    
    [HttpPost("create-smart-contract")]
    [Authorize]
    public async Task<IActionResult> CreateSmartContract([FromBody] CreateSmartContractRequest request)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(request.WalletAddress) || string.IsNullOrWhiteSpace(request.Name) || string.IsNullOrWhiteSpace(request.Type))
                return BadRequest(new { Message = "Endereço, Nome e Tipo são obrigatórios." });

            await _walletService.CreateSmartContractAsync(request.WalletAddress, request.Name, request.Type);
            return Ok(new { Success = true });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao criar smart contract.");
            return StatusCode(500, new { Message = "Erro inesperado ao criar o contrato." });
        }
    }

    [HttpPost("create-ai-contract")]
    [Authorize]
    public async Task<IActionResult> CreateAiContract([FromBody] CreateAiContractRequest request)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(request.WalletAddress) || string.IsNullOrWhiteSpace(request.Name) || string.IsNullOrWhiteSpace(request.PromptTemplate))
                return BadRequest(new { Message = "Endereço, Nome e Prompt são obrigatórios." });

            await _walletService.CreateAiContractAsync(request.WalletAddress, request.Name, request.PromptTemplate);
            return Ok(new { Success = true });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao criar ai contract.");
            return StatusCode(500, new { Message = "Erro inesperado ao criar o contrato." });
        }
    }
    [HttpPost("transfer")]
    [Authorize]
    public async Task<IActionResult> Transfer([FromBody] TransferRequest request)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(request.FromAddress) || string.IsNullOrWhiteSpace(request.ToAddress) || request.Amount <= 0)
                return BadRequest(new { Message = "Endereços de origem e destino e quantia válida são obrigatórios." });

            var callerWallet = User.FindFirst("wallet_address")?.Value;
            if (!User.IsInRole("Admin") && !string.IsNullOrWhiteSpace(callerWallet) &&
                !string.Equals(callerWallet, request.FromAddress, StringComparison.OrdinalIgnoreCase))
            {
                return Forbid();
            }

            await _walletService.CreateTransactionAsync(request.FromAddress, request.ToAddress, request.Amount, request.Notes ?? "Transferência");
            return Ok(new { Success = true });
        }
        catch (InvalidOperationException ex)
        {
            return BadRequest(new { Message = ex.Message });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao processar transferência.");
            return StatusCode(500, new { Message = "Erro inesperado ao processar a transferência." });
        }
    }
    
    [HttpGet("encode/{value}")]
    [AllowAnonymous]
    public IActionResult EncodeForUrl(string value) => Ok(new { encoded = EncodeBase64Url(value) });
    
    private static string DecodeBase64Url(string input)
    {
        string output = input;
        output = output.Replace('-', '+'); // 62nd char of encoding
        output = output.Replace('_', '/'); // 63rd char of encoding
        switch (output.Length % 4) // Pad with trailing '='s
        {
            case 0: break; // No pad chars in this case
            case 2: output += "=="; break; // Two pad chars
            case 3: output += "="; break; // One pad char
            default: throw new FormatException("Formato Base64Url ilegal.");
        }
        var converted = Convert.FromBase64String(output);
        return Encoding.UTF8.GetString(converted);
    }
    
    private static string EncodeBase64Url(string input)
    {
        var bytes = Encoding.UTF8.GetBytes(input);
        return Convert.ToBase64String(bytes)
            .Replace('+', '-')
            .Replace('/', '_')
            .TrimEnd('=');
    }
}

public class WalletRequest
{
    public string WalletAddress { get; set; } = string.Empty;
}

public class CreateSmartContractRequest
{
    public string WalletAddress { get; set; } = string.Empty;
    public string Name { get; set; } = string.Empty;
    public string Type { get; set; } = string.Empty;
}

public class CreateAiContractRequest
{
    public string WalletAddress { get; set; } = string.Empty;
    public string Name { get; set; } = string.Empty;
    public string PromptTemplate { get; set; } = string.Empty;
}

public class TransferRequest
{
    public string FromAddress { get; set; } = string.Empty;
    public string ToAddress { get; set; } = string.Empty;
    public decimal Amount { get; set; }
    public string? Notes { get; set; }
}