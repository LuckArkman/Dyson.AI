using System.IdentityModel.Tokens.Jwt;
using System.Security.Claims;
using System.Text;
using Dtos;
using Microsoft.Extensions.Configuration;
using Microsoft.IdentityModel.Tokens;

namespace Services;

public class TokenService
{
    private readonly IConfiguration _cfg;
    public TokenService(IConfiguration cfg) => _cfg = cfg;
    

    public string GenerateToken(User user)
    {
        var secret = _cfg["Jwt:SecretKey"] ?? throw new InvalidOperationException("Jwt:SecretKey não configurada.");
        var key = Encoding.UTF8.GetBytes(secret);
        var creds = new SigningCredentials(new SymmetricSecurityKey(key), SecurityAlgorithms.HmacSha256);
        var claims = new[]
        {
            new Claim(JwtRegisteredClaimNames.Sub, user.Id.ToString()),
            new Claim(JwtRegisteredClaimNames.Email, user.Email ?? ""),
            new Claim("userId", user.Id.ToString()),
            new Claim(ClaimTypes.NameIdentifier, user.Id.ToString()),
            new Claim("wallet_address", user.WalletAddress ?? "")
        };

        var expiry = DateTime.UtcNow.AddHours(int.Parse(_cfg["Jwt:ExpiryHours"] ?? "8"));

        var token = new JwtSecurityToken(
            issuer: _cfg["Jwt:Issuer"] ?? "GalileuAPI",
            audience: _cfg["Jwt:UserAudience"] ?? _cfg["Jwt:Audience"] ?? "GalileuUsers",
            claims: claims,
            expires: expiry,
            signingCredentials: creds
        );

        return new JwtSecurityTokenHandler().WriteToken(token);
    }

    public ClaimsPrincipal? ValidateToken(string token)
    {
        try
        {
            var secret = _cfg["Jwt:SecretKey"] ?? _cfg["Jwt:Key"];
            if (string.IsNullOrWhiteSpace(secret)) return null;

            var handler = new JwtSecurityTokenHandler();
            var key = Encoding.UTF8.GetBytes(secret);
            var parameters = new TokenValidationParameters
            {
                ValidateIssuerSigningKey = true,
                IssuerSigningKey = new SymmetricSecurityKey(key),
                ValidateIssuer = true,
                ValidIssuer = _cfg["Jwt:Issuer"] ?? "GalileuAPI",
                ValidateAudience = true,
                ValidAudience = _cfg["Jwt:UserAudience"] ?? _cfg["Jwt:Audience"] ?? "GalileuUsers",
                ClockSkew = TimeSpan.Zero
            };
            return handler.ValidateToken(token, parameters, out _);
        }
        catch { return null; }
    }
}