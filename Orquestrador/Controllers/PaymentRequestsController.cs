using Dtos;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Services;

namespace Controllers;

[ApiController]
[Route("api/payment-requests")]
[Authorize]
public class PaymentRequestsController : ControllerBase
{
    private readonly PaymentRequestService _service;

    public PaymentRequestsController(PaymentRequestService service)
    {
        _service = service;
    }

    [HttpPost]
    public IActionResult Create([FromBody] CreatePaymentRequestDto request)
    {
        if (request == null || string.IsNullOrWhiteSpace(request.PayeeAddress) || request.Amount <= 0)
            return BadRequest(new { message = "PayeeAddress e Amount válidos são obrigatórios." });

        var doc = _service.Create(request);
        return Ok(doc);
    }

    private bool CanAccess(string payeeAddress)
    {
        if (User.IsInRole("Admin")) return true;
        var callerWallet = User.FindFirst("wallet_address")?.Value;
        return !string.IsNullOrWhiteSpace(callerWallet) &&
               string.Equals(callerWallet, payeeAddress, StringComparison.OrdinalIgnoreCase);
    }

    [HttpGet("{id}")]
    public IActionResult Get(string id)
    {
        var doc = _service.Get(id);
        if (doc == null) return NotFound(new { message = "Payment request não encontrado." });
        if (!CanAccess(doc.PayeeAddress)) return Forbid();
        return Ok(doc);
    }

    [HttpPost("{id}/cancel")]
    public IActionResult Cancel(string id)
    {
        var existing = _service.Get(id);
        if (existing == null) return NotFound(new { message = "Payment request não encontrado." });
        if (!CanAccess(existing.PayeeAddress)) return Forbid();
        var doc = _service.Cancel(id);
        return Ok(doc);
    }

    [HttpGet("{id}/status")]
    public IActionResult Status(string id)
    {
        var existing = _service.Get(id);
        if (existing != null && !CanAccess(existing.PayeeAddress)) return Forbid();
        return Ok(_service.Status(id));
    }
}
