using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.WebSockets;
using System.Reflection;
using System.Security.Claims;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Controllers;
using Dtos;
using Interfaces;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Identity;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Configuration;
using Middlewares;
using Moq;
using Services;
using Xunit;

namespace Orquestrador.Tests;

public class OrquestradorMaturityTests
{
    private static IConfiguration BuildTestConfig() =>
        new ConfigurationBuilder()
            .AddInMemoryCollection(new Dictionary<string, string?>
            {
                ["Jwt:SecretKey"] = "SuperSecretUnitTestKey_AtLeast_32_Bytes_Long_2026!",
                ["Jwt:Issuer"] = "GalileuAPI",
                ["Jwt:UserAudience"] = "GalileuUsers",
                ["Jwt:NodeAudience"] = "GalileuNodes",
                ["Jwt:ExpiryHours"] = "8",
                ["SessionConnection"] = "Data Source=:memory:"
            })
            .Build();

    [Fact]
    public void TokenService_GenerateAndValidateToken_ShouldWorkWithJwtSecretKey_AndPutUserIdInNameIdentifier()
    {
        var cfg = BuildTestConfig();
        var svc = new TokenService(cfg);
        var userId = Guid.NewGuid().ToString();
        var wallet = "0x1111111111111111111111111111111111111111";

        var user = new User { Id = userId, Email = "alice@dyson.ai", WalletAddress = wallet };
        var jwt = svc.GenerateToken(user);

        var principal = svc.ValidateToken(jwt);
        Assert.NotNull(principal);
        Assert.Equal(userId, principal!.FindFirst(ClaimTypes.NameIdentifier)?.Value);
        Assert.Equal(wallet, principal.FindFirst("wallet_address")?.Value);
    }

    [Fact]
    public void SessionController_GenerateFallbackWalletAddress_ShouldBeValid42CharHexAddress()
    {
        var addr = SessionController.GenerateFallbackWalletAddress();
        Assert.StartsWith("0x", addr);
        Assert.Equal(42, addr.Length);
        Assert.Matches("^0x[0-9a-fA-F]{40}$", addr);
    }

    [Fact]
    public void NodeClient_ShouldNotThrowOnNullSession_ForNodeConnections()
    {
        var wsMock = new Mock<WebSocket>();
        var client = new NodeClient(Guid.NewGuid(), session: null, wsMock.Object, chatService: null!);
        Assert.NotNull(client);
        // Dispose must not throw or recurse infinitely
        client.Dispose();
        client.Dispose();
    }

    [Fact]
    public async Task ErrorHandlingMiddleware_ShouldReturnValidJsonForApiErrors()
    {
        var middleware = new ErrorHandlingMiddleware(_ => throw new InvalidOperationException("Boom"));
        var ctx = new DefaultHttpContext();
        ctx.Request.Path = "/api/wallet/balance";
        ctx.Response.Body = new MemoryStream();

        await middleware.Invoke(ctx);

        Assert.Equal(500, ctx.Response.StatusCode);
        Assert.StartsWith("application/json", ctx.Response.ContentType);

        ctx.Response.Body.Position = 0;
        var body = await new StreamReader(ctx.Response.Body).ReadToEndAsync();
        using var doc = JsonDocument.Parse(body);
        Assert.True(doc.RootElement.TryGetProperty("error", out _));
    }

    [Fact]
    public void SecurityAttributes_ShouldProtectCriticalEndpoints()
    {
        // TokenController must have [Authorize] at class level
        Assert.NotNull(typeof(TokenController).GetCustomAttribute<AuthorizeAttribute>());

        // MintTestTokens must NOT be [AllowAnonymous]
        var mintMethod = typeof(TokenController).GetMethod(nameof(TokenController.MintTestTokens))!;
        Assert.Null(mintMethod.GetCustomAttribute<AllowAnonymousAttribute>());
        var mintAuth = mintMethod.GetCustomAttribute<AuthorizeAttribute>();
        Assert.NotNull(mintAuth);
        Assert.Contains("Admin", mintAuth!.Roles ?? "");

        // WalletController write endpoints must have [Authorize]
        Assert.NotNull(typeof(WalletController).GetMethod(nameof(WalletController.Transfer))!.GetCustomAttribute<AuthorizeAttribute>());
        Assert.NotNull(typeof(WalletController).GetMethod(nameof(WalletController.CreateWallet))!.GetCustomAttribute<AuthorizeAttribute>());
        Assert.NotNull(typeof(WalletController).GetMethod(nameof(WalletController.CreateSmartContract))!.GetCustomAttribute<AuthorizeAttribute>());
        Assert.NotNull(typeof(WalletController).GetMethod(nameof(WalletController.CreateAiContract))!.GetCustomAttribute<AuthorizeAttribute>());

        // MarketplaceController buy/sell must have [Authorize]
        Assert.NotNull(typeof(MarketplaceController).GetMethod(nameof(MarketplaceController.BuyDtc))!.GetCustomAttribute<AuthorizeAttribute>());
        Assert.NotNull(typeof(MarketplaceController).GetMethod(nameof(MarketplaceController.SellDtc))!.GetCustomAttribute<AuthorizeAttribute>());

        // NodeController.RegisterNode must have [Authorize]
        Assert.NotNull(typeof(NodeController).GetMethod(nameof(NodeController.RegisterNode))!.GetCustomAttribute<AuthorizeAttribute>());
    }

    [Fact]
    public void PaymentRequestsController_ShouldBlockIdorAccessFromOtherWallets()
    {
        var service = new PaymentRequestService();
        var controller = new PaymentRequestsController(service);

        const string aliceWallet = "0x1111111111111111111111111111111111111111";
        const string bobWallet = "0x2222222222222222222222222222222222222222";

        var created = service.Create(new CreatePaymentRequestDto { PayeeAddress = aliceWallet, Amount = 25m });

        // Simulate Bob authenticated
        controller.ControllerContext = new ControllerContext
        {
            HttpContext = new DefaultHttpContext
            {
                User = new ClaimsPrincipal(new ClaimsIdentity(new[]
                {
                    new Claim("wallet_address", bobWallet),
                    new Claim(ClaimTypes.NameIdentifier, Guid.NewGuid().ToString())
                }, "TestAuth"))
            }
        };

        Assert.IsType<ForbidResult>(controller.Get(created.Id));
        Assert.IsType<ForbidResult>(controller.Cancel(created.Id));
    }

    [Fact]
    public void OfflineWalletService_Sync_ShouldComputeExactZeroPointTwoPercentFee()
    {
        var loggerMock = new Mock<Microsoft.Extensions.Logging.ILogger<OfflineWalletService>>();
        var service = new OfflineWalletService(loggerMock.Object);
        var res = service.Sync(new OfflineSyncRequest { PayloadHash = "0xabc123", Amount = 500m });

        var json = JsonSerializer.Serialize(res);
        using var doc = JsonDocument.Parse(json);
        Assert.Equal(1.0m, doc.RootElement.GetProperty("reconciliationFee").GetDecimal());
        Assert.Equal(499.0m, doc.RootElement.GetProperty("netAmount").GetDecimal());
    }
}
