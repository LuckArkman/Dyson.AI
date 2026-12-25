namespace Dtos;

public class TokenRequest
{
    public string token { get; set; } = string.Empty;
    public string? walletAddress { get; set; }
    public string? email { get; set; }
    public string? personalName { get; set; }
}