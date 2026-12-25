using Dtos;
using Microsoft.AspNetCore.Mvc;
using Services;

namespace Controllers;

[ApiController]
[Route("api/[controller]")]
public class SessionController : ControllerBase
{
    private readonly AuthService _authService;
    private readonly DAIChainServiceClient _daiChainClient;

    public SessionController(
        AuthService authService,
        DAIChainServiceClient daiChainClient)
    {
        _authService = authService;
        _daiChainClient = daiChainClient;
    }

    public static string GenerateFallbackWalletAddress()
    {
        var bytes = System.Security.Cryptography.RandomNumberGenerator.GetBytes(20);
        return "0x" + Convert.ToHexString(bytes).ToLowerInvariant();
    }

    [HttpPost("register")]
    public async Task<IActionResult> Register([FromBody] RegisterRequest req)
    {
        if (req == null || string.IsNullOrWhiteSpace(req.Email) || string.IsNullOrWhiteSpace(req.Password))
        {
            return BadRequest(new { message = "Nome, e-mail e senha são obrigatórios." });
        }

        try
        {
            string walletAddress;

            if (!string.IsNullOrWhiteSpace(req.WalletAddress))
            {
                // Client-custody: register the provided address; do not create/return private keys.
                walletAddress = await _daiChainClient.RegisterAiWalletAsync(req.WalletAddress.Trim());
            }
            else
            {
                try
                {
                    // Server creates an address-only wallet record (no privateKey in chain response).
                    walletAddress = await _daiChainClient.CreateAiWalletAsync();
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Aviso: Não foi possível obter carteira do nó DAI Chain: {ex.Message}. Gerando endereço de fallback.");
                    walletAddress = GenerateFallbackWalletAddress();
                }
            }

            var result = await _authService.RegisterAsync(req.Name, req.Email, req.Password, walletAddress);
            if (!result)
            {
                return Conflict(new { message = "O e-mail informado já está em uso." });
            }

            Console.WriteLine($"{nameof(Register)} >> Usuario Criado com Sucesso ! {req.Email}");
            return Ok(new { success = true, walletAddress });
        }
        catch (Microsoft.Data.Sqlite.SqliteException ex) when (ex.SqliteErrorCode == 19)
        {
            return Conflict(new { message = "O e-mail informado já está em uso." });
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Erro inesperado no cadastro: {ex.Message}");
            return StatusCode(500, new { message = "Erro interno ao processar cadastro.", error = ex.Message });
        }
    }
    
    [HttpPost("login")]
    public async Task<IActionResult> Login([FromBody] LoginRequest req)
    {
        if (req == null || string.IsNullOrWhiteSpace(req.Email) || string.IsNullOrWhiteSpace(req.Password))
        {
            return BadRequest(new { message = "E-mail e senha são obrigatórios." });
        }

        try
        {
            var token = await _authService.AuthenticateAsync(req.Email, req.Password);
            if (token == null)
            {
                Console.WriteLine($"{nameof(Login)} >> Credenciais inválidas: {req.Email}");
                return StatusCode(401, new { message = "Credenciais inválidas." });
            }

            Console.WriteLine($"{nameof(Login)} >> Usuario Logado com Sucesso ! {req.Email}");
            return Ok(token);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Erro ao autenticar usuário: {ex.Message}");
            return StatusCode(500, new { message = "Erro ao processar autenticação.", error = ex.Message });
        }
    }

    [HttpGet("me")]
    [Microsoft.AspNetCore.Authorization.Authorize]
    public async Task<IActionResult> GetMe()
    {
        try
        {
            var userIdStr = User.FindFirst(System.Security.Claims.ClaimTypes.NameIdentifier)?.Value
                            ?? User.FindFirst("userId")?.Value
                            ?? User.FindFirst("sub")?.Value;

            if (string.IsNullOrEmpty(userIdStr) || !Guid.TryParse(userIdStr, out var userId))
                return StatusCode(401, new { message = "Token inválido ou ID de usuário não encontrado." });

            var accountObj = await _authService.GetAccount(userId);
            if (accountObj == null)
                return NotFound(new { message = "Usuário não encontrado." });

            // O GetAccount retorna a entidade User completa, mas precisamos omitir os dados sensíveis
            var user = accountObj as Dtos.User;
            if (user == null)
                return StatusCode(500, new { message = "Erro interno ao mapear o usuário." });

            return Ok(new
            {
                user.Id,
                user.PersonalName,
                user.UserName,
                user.Nickname,
                user.Email,
                user.WalletAddress,
                user.AuthMethod,
                user.CreatedAt
            });
        }
        catch (Exception ex)
        {
            return StatusCode(500, new { message = "Erro ao buscar perfil.", error = ex.Message });
        }
    }

    [HttpPut("me")]
    [Microsoft.AspNetCore.Authorization.Authorize]
    public async Task<IActionResult> UpdateMe([FromBody] UpdateProfileRequest request)
    {
        try
        {
            var userIdStr = User.FindFirst(System.Security.Claims.ClaimTypes.NameIdentifier)?.Value
                            ?? User.FindFirst("userId")?.Value
                            ?? User.FindFirst("sub")?.Value;

            if (string.IsNullOrEmpty(userIdStr) || !Guid.TryParse(userIdStr, out var userId))
                return StatusCode(401, new { message = "Token inválido ou ID de usuário não encontrado." });

            var success = await _authService.UpdateAccountAsync(userId, request);
            if (!success)
                return NotFound(new { message = "Usuário não encontrado." });

            return Ok(new { success = true });
        }
        catch (Exception ex)
        {
            return StatusCode(500, new { message = "Erro ao atualizar perfil.", error = ex.Message });
        }
    }
}
