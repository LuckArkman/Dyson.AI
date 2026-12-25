using Dtos;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Services;

namespace Controllers;

[ApiController]
[Route("api/[controller]")]
public class MarketplaceController : ControllerBase
{
    private readonly WalletService _walletService;
    private static readonly object _priceLock = new();
    private static decimal _lastPrice = 1.45m;
    private static readonly List<(DateTime Time, decimal Price)> _priceHistory = new() { (DateTime.UtcNow, 1.45m) };
    private const int MaxPriceHistoryEntries = 2000;

    public MarketplaceController(WalletService walletService)
    {
        _walletService = walletService;
    }

    [HttpGet("price")]
    public IActionResult GetPrice()
    {
        decimal currentPrice;
        decimal changePercent;
        lock (_priceLock)
        {
            var isUp = Random.Shared.NextDouble() > 0.45;
            var change = (decimal)(Random.Shared.NextDouble() * 0.05);
            currentPrice = isUp ? _lastPrice + change : _lastPrice - change;

            if (currentPrice < 1.0m) currentPrice = 1.0m;
            if (currentPrice > 3.0m) currentPrice = 3.0m;

            changePercent = ((currentPrice - _lastPrice) / _lastPrice) * 100;
            _lastPrice = currentPrice;
            _priceHistory.Add((DateTime.UtcNow, _lastPrice));
            if (_priceHistory.Count > MaxPriceHistoryEntries)
                _priceHistory.RemoveRange(0, _priceHistory.Count - MaxPriceHistoryEntries);
        }

        return Ok(new
        {
            price = Math.Round(currentPrice, 2),
            changePercent = Math.Round(changePercent, 2)
        });
    }

    [HttpGet("candles")]
    public IActionResult GetCandles([FromQuery] int minutes = 60)
    {
        var startTime = DateTime.UtcNow.AddMinutes(-minutes);
        List<(DateTime Time, decimal Price)> relevantHistory;
        lock (_priceLock)
        {
            relevantHistory = _priceHistory.Where(x => x.Time >= startTime).ToList();
        }

        if (!relevantHistory.Any()) return Ok(new List<object>());

        var candles = relevantHistory
            .GroupBy(x => new { x.Time.Year, x.Time.Month, x.Time.Day, x.Time.Hour, x.Time.Minute })
            .Select(g => new
            {
                time = g.First().Time.ToString("o"),
                open = g.First().Price,
                close = g.Last().Price,
                high = g.Max(x => x.Price),
                low = g.Min(x => x.Price),
                volume = g.Count()
            });

        return Ok(candles);
    }

    [HttpGet("trades")]
    public async Task<IActionResult> GetTrades()
    {
        var trades = await _walletService.GetRecentGlobalTradesAsync(20);
        return Ok(trades.Select(t => new {
            id = t.Id,
            type = t.notes == "Marketplace Buy" ? "buy" : "sell",
            amount = t.amount,
            price = _lastPrice,
            time = t.timestamp.ToString("o")
        }));
    }

    [HttpPost("buy")]
    [Authorize]
    public async Task<IActionResult> BuyDtc([FromBody] TradeRequest request)
    {
        try
        {
            await _walletService.ExecuteTradeAsync(request.WalletAddress, request.Amount, "buy");
            return Ok(new { success = true });
        }
        catch (Exception ex)
        {
            return BadRequest(new { Message = ex.Message });
        }
    }

    [HttpPost("sell")]
    [Authorize]
    public async Task<IActionResult> SellDtc([FromBody] TradeRequest request)
    {
        try
        {
            await _walletService.ExecuteTradeAsync(request.WalletAddress, request.Amount, "sell");
            return Ok(new { success = true });
        }
        catch (Exception ex)
        {
            return BadRequest(new { Message = ex.Message });
        }
    }
}

public class TradeRequest
{
    public string WalletAddress { get; set; } = string.Empty;
    public decimal Amount { get; set; }
}
