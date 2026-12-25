using Dtos;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Services;

namespace Controllers;

[ApiController]
[Route("api/payment-keys")]
[Authorize]
public class PaymentKeysController : ControllerBase
{
    private readonly PaymentKeyService _service;
    private readonly AuthService _authService;

    public PaymentKeysController(PaymentKeyService service, AuthService authService)
    {
        _service = service;
        _authService = authService;
    }

    [HttpPost]
    public async Task<IActionResult> Create([FromBody] CreatePaymentKeyDto request)
    {
        var destination = request?.DestinationAddress;
        if (string.IsNullOrWhiteSpace(destination))
        {
            var userIdStr = User.FindFirst(System.Security.Claims.ClaimTypes.NameIdentifier)?.Value
                            ?? User.FindFirst("userId")?.Value
                            ?? User.FindFirst("sub")?.Value;
            if (!string.IsNullOrEmpty(userIdStr) && Guid.TryParse(userIdStr, out var userId))
            {
                var account = await _authService.GetAccount(userId) as User;
                destination = account?.WalletAddress;
            }
        }

        if (string.IsNullOrWhiteSpace(destination))
            return BadRequest(new { message = "DestinationAddress é obrigatório." });

        var doc = _service.Create(request ?? new CreatePaymentKeyDto(), destination);
        return Ok(new
        {
            doc.Id,
            doc.Key,
            doc.Label,
            doc.DestinationAddress,
            doc.MaxAmount,
            doc.CreatedAt
        });
    }

    [HttpPost("resolve")]
    [AllowAnonymous]
    public IActionResult Resolve([FromBody] ResolvePaymentKeyRequest request)
    {
        if (request == null || string.IsNullOrWhiteSpace(request.Key))
            return BadRequest(new { message = "Key é obrigatória." });

        var doc = _service.Resolve(request.Key.Trim());
        if (doc == null) return NotFound(new { message = "Payment key não encontrada." });

        return Ok(new
        {
            doc.Id,
            doc.DestinationAddress,
            doc.MaxAmount,
            doc.Redeemed,
            doc.RedeemedAt,
            doc.Label
        });
    }

    [HttpGet("{id}")]
    public IActionResult Get(string id)
    {
        var doc = _service.GetById(id);
        if (doc == null) return NotFound(new { message = "Payment key não encontrada." });

        var callerWallet = User.FindFirst("wallet_address")?.Value;
        if (!User.IsInRole("Admin") && !string.IsNullOrWhiteSpace(callerWallet) &&
            !string.Equals(callerWallet, doc.DestinationAddress, StringComparison.OrdinalIgnoreCase))
        {
            return Forbid();
        }

        return Ok(new
        {
            doc.Id,
            doc.DestinationAddress,
            doc.MaxAmount,
            doc.Redeemed,
            doc.Label,
            doc.CreatedAt
        });
    }
}

public class ResolvePaymentKeyRequest
{
    public string Key { get; set; } = string.Empty;
}
