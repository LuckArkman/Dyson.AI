using System.Net.Http.Json;
using System.Text.Json;

namespace Dyson.AI.Services;

public class OrchestratorAuthClient
{
    private readonly HttpClient _httpClient;
    
    // A URL base agora é buscada das preferências do usuário ou usa um template padrão de VPS
    // Isso permite que o aplicativo se comunique externamente via Wi-Fi/4G com seu servidor
    private readonly string _baseUrl = Preferences.Default.Get("OrchestratorVpsUrl", DeviceInfo.Platform == DevicePlatform.Android ? "http://192.168.1.105:5002" : "http://localhost:5002");

    public OrchestratorAuthClient(HttpClient httpClient)
    {
        _httpClient = httpClient;
        _httpClient.BaseAddress = new Uri(_baseUrl);
    }

    public async Task<string> LoginAsync(string email, string password)
    {
        var request = new { Email = email, Password = password };
        var response = await _httpClient.PostAsJsonAsync("/api/Session/login", request);

        if (response.IsSuccessStatusCode)
        {
            var content = await response.Content.ReadAsStringAsync();
            var result = JsonSerializer.Deserialize<JsonElement>(content);
            
            if (result.TryGetProperty("token", out var tokenProp))
            {
                return tokenProp.GetString() ?? string.Empty;
            }
        }

        throw new Exception("Falha na autenticação. Verifique suas credenciais.");
    }

    public async Task<bool> RegisterAsync(string name, string email, string password, string walletAddress)
    {
        var request = new { Name = name, Email = email, Password = password, WalletAddress = walletAddress };
        var response = await _httpClient.PostAsJsonAsync("/api/Session/register", request);

        if (response.IsSuccessStatusCode)
        {
            return true;
        }

        if (response.StatusCode == System.Net.HttpStatusCode.Conflict)
        {
            throw new Exception("O e-mail informado já está em uso.");
        }

        throw new Exception("Erro ao criar a conta no Orquestrador.");
    }
}
