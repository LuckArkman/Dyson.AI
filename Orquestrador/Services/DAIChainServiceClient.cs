using System.Net.Http.Json;
using System.Text.Json.Serialization;

namespace Services;

public class DAIChainServiceClient
{
    private readonly HttpClient _httpClient;

    public DAIChainServiceClient(HttpClient httpClient)
    {
        _httpClient = httpClient;
    }

    /// <summary>
    /// Creates a chain wallet address. Private keys are never returned by the chain API.
    /// </summary>
    public async Task<string> CreateAiWalletAsync()
    {
        var response = await _httpClient.PostAsync("/api/ai-wallet/create", null);
        response.EnsureSuccessStatusCode();

        var result = await response.Content.ReadFromJsonAsync<CreateWalletResponse>();
        if (result == null || string.IsNullOrEmpty(result.Address))
        {
            throw new Exception("Falha ao criar a carteira na D.AI-Chain. Endereço não recebido.");
        }

        return result.Address;
    }

    /// <summary>
    /// Registers a client-custodied address on the chain without generating keys.
    /// </summary>
    public async Task<string> RegisterAiWalletAsync(string address)
    {
        var response = await _httpClient.PostAsJsonAsync("/api/ai-wallet/register", new { address });
        response.EnsureSuccessStatusCode();

        var result = await response.Content.ReadFromJsonAsync<CreateWalletResponse>();
        if (result == null || string.IsNullOrEmpty(result.Address))
        {
            throw new Exception("Falha ao registrar a carteira na D.AI-Chain.");
        }

        return result.Address;
    }

    public async Task<bool> TransferFundsAsync(string fromAddress, string toAddress, string amount, string? nonce = null, string? message = null, string? signature = null)
    {
        var request = new
        {
            From = fromAddress,
            To = toAddress,
            Amount = amount,
            Nonce = nonce ?? Guid.NewGuid().ToString("N"),
            Message = message ?? string.Empty,
            Signature = signature ?? string.Empty
        };

        var response = await _httpClient.PostAsJsonAsync("/api/ai-wallet/transfer", request);
        return response.IsSuccessStatusCode;
    }
}

public class CreateWalletResponse
{
    [JsonPropertyName("message")]
    public string Message { get; set; } = string.Empty;

    [JsonPropertyName("address")]
    public string Address { get; set; } = string.Empty;

    [JsonPropertyName("status")]
    public string Status { get; set; } = string.Empty;
}
