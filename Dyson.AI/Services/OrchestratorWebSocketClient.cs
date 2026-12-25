using System.Net.WebSockets;
using System.Text.Json;
using System.Text.Json.Serialization;
using Dyson.AI.Models;

namespace Dyson.AI.Services;

public class OrchestratorWebSocketClient : IDisposable
{
    private ClientWebSocket _webSocket;
    private CancellationTokenSource _cts;
    private readonly JsonSerializerOptions _jsonOptions;
    
    // Configuração Dinâmica ou de Preferences
    private string _wsBaseUrl;

    public event Action<string> OnMessageLogged;
    public event Action<_Message> OnMessageReceived;

    public OrchestratorWebSocketClient()
    {
        _jsonOptions = new JsonSerializerOptions
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
            Converters = { new JsonStringEnumConverter() }
        };
    }

    public async Task ConnectAsync()
    {
        var token = Preferences.Default.Get("AuthToken", "");
        if (string.IsNullOrEmpty(token))
        {
            Log("Falha ao conectar: Nenhum token de autenticação encontrado.");
            return;
        }

        // Pega a URL do VPS ou Local e converte http para ws
        var httpUrl = Preferences.Default.Get("OrchestratorVpsUrl", DeviceInfo.Platform == DevicePlatform.Android ? "http://192.168.1.105:5002" : "http://localhost:5002");
        _wsBaseUrl = httpUrl.Replace("http://", "ws://").Replace("https://", "wss://");

        _webSocket = new ClientWebSocket();
        _cts = new CancellationTokenSource();

        // O Orquestrador espera o token no header X-User-Auth para usuários do App
        _webSocket.Options.SetRequestHeader("X-User-Auth", token);

        try
        {
            Log($"Conectando a {_wsBaseUrl}/ws...");
            await _webSocket.ConnectAsync(new Uri($"{_wsBaseUrl}/ws"), _cts.Token);
            Log("Conectado ao Orquestrador com sucesso!");

            // Inicia o processo de escuta em background
            _ = ReceiveLoopAsync();
        }
        catch (Exception ex)
        {
            Log($"Erro ao conectar ao WebSocket: {ex.Message}");
        }
    }

    private async Task ReceiveLoopAsync()
    {
        var token = Preferences.Default.Get("AuthToken", "");
        var encryptionKey = WebSocketCrypto.GetEncryptionKey(token);
        var buffer = new byte[1024 * 16];

        try
        {
            while (_webSocket.State == WebSocketState.Open && !_cts.Token.IsCancellationRequested)
            {
                using var ms = new MemoryStream();
                WebSocketReceiveResult result;

                do
                {
                    result = await _webSocket.ReceiveAsync(new ArraySegment<byte>(buffer), _cts.Token);
                    if (result.MessageType == WebSocketMessageType.Close)
                    {
                        await _webSocket.CloseAsync(WebSocketCloseStatus.NormalClosure, "Fechado pelo Servidor", CancellationToken.None);
                        Log("Conexão WebSocket fechada pelo servidor.");
                        return;
                    }
                    ms.Write(buffer, 0, result.Count);
                } while (!result.EndOfMessage);

                var encryptedData = ms.ToArray();
                if (encryptedData.Length == 0) continue; // Pode ser pacote de Keep-Alive

                try
                {
                    // Descriptografa
                    var jsonMessage = WebSocketCrypto.Decrypt(encryptedData, encryptionKey);
                    
                    var message = JsonSerializer.Deserialize<_Message>(jsonMessage, _jsonOptions);
                    if (message != null)
                    {
                        Log($"Mensagem recebida: {message.GetType().Name}");
                        OnMessageReceived?.Invoke(message);

                        // Resposta automática a Ping com Pong
                        if (message is PingRequest ping)
                        {
                            var pong = new PongResponse(ping.CorrelationId, "pong");
                            await SendMessageAsync(pong);
                        }
                    }
                }
                catch (Exception ex)
                {
                    Log($"Erro ao processar pacote recebido: {ex.Message}");
                }
            }
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            Log($"Loop de recebimento encerrado com erro: {ex.Message}");
        }
    }

    public async Task SendMessageAsync(_Message message)
    {
        if (_webSocket == null || _webSocket.State != WebSocketState.Open)
        {
            Log("Tentativa de enviar mensagem com WebSocket fechado.");
            return;
        }

        try
        {
            var token = Preferences.Default.Get("AuthToken", "");
            var encryptionKey = WebSocketCrypto.GetEncryptionKey(token);

            var json = JsonSerializer.Serialize(message, message.GetType(), _jsonOptions);
            var encryptedBytes = WebSocketCrypto.Encrypt(json, encryptionKey);

            await _webSocket.SendAsync(
                new ArraySegment<byte>(encryptedBytes),
                WebSocketMessageType.Binary,
                endOfMessage: true,
                _cts.Token
            );
        }
        catch (Exception ex)
        {
            Log($"Erro ao enviar mensagem: {ex.Message}");
        }
    }

    public async Task DisconnectAsync()
    {
        if (_webSocket != null && _webSocket.State == WebSocketState.Open)
        {
            _cts?.Cancel();
            await _webSocket.CloseAsync(WebSocketCloseStatus.NormalClosure, "Desconectado pelo Usuário", CancellationToken.None);
            _webSocket.Dispose();
        }
    }

    private void Log(string message)
    {
        Console.WriteLine($"[WebSocket Client] {message}");
        OnMessageLogged?.Invoke(message);
    }

    public void Dispose()
    {
        _cts?.Cancel();
        _cts?.Dispose();
        _webSocket?.Dispose();
    }
}
