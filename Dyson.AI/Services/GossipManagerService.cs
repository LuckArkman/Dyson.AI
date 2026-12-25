using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using Dyson.AI.Models;

namespace Dyson.AI.Services;

public class GossipManagerService
{
    private static string ComputeDeterministicNodeId()
    {
        var token = Preferences.Default.Get("AuthToken", "unknown_node");
        var hash = SHA256.HashData(Encoding.UTF8.GetBytes(token));
        return Convert.ToHexString(hash, 0, 8);
    }
    // Armazena a malha da rede viva: Key = NodeId, Value = Dados de Especialização e Carga
    private readonly ConcurrentDictionary<string, GossipMetadataResponse> _knownLiveNodes = new();
    
    // Timer para disparar ondas de Gossip
    private Timer _gossipTimer;
    private readonly OrchestratorWebSocketClient _wsClient;

    public GossipManagerService(OrchestratorWebSocketClient wsClient)
    {
        _wsClient = wsClient;
        _wsClient.OnMessageReceived += HandleIncomingMessage;
    }

    private async void HandleIncomingMessage(_Message message)
    {
        if (message is GossipMetadataRequest req)
        {
            // Salva o nó que nos descobriu
            RegisterNodeFromRequest(req);

            // Responde para que ele também nos conheça
            var myNodeId = ComputeDeterministicNodeId();
            // Evita loop infinito de broadcast de nós próprios
            if (req.NodeId != myNodeId)
            {
                var response = new GossipMetadataResponse(req.CorrelationId, myNodeId, "Mobile_LLM_Inferencer", 0);
                await _wsClient.SendMessageAsync(response);
            }
        }
        else if (message is GossipMetadataResponse res)
        {
            var myNodeId = ComputeDeterministicNodeId();
            if (res.NodeId != myNodeId)
            {
                RegisterNode(res);
            }
        }
    }

    /// <summary>
    /// Inicia o ciclo de Gossip na malha.
    /// </summary>
    public void StartGossipCycle()
    {
        // Dispara a cada 60 segundos
        _gossipTimer = new Timer(async _ => await BroadcastLocalMetadata(), null, TimeSpan.FromSeconds(5), TimeSpan.FromSeconds(60));
        Console.WriteLine("[Gossip] Ciclo de Gossip iniciado.");
    }

    public void StopGossipCycle()
    {
        _gossipTimer?.Change(Timeout.Infinite, 0);
        _gossipTimer?.Dispose();
        Console.WriteLine("[Gossip] Ciclo de Gossip parado.");
    }

    /// <summary>
    /// Dispara nossas informações para a rede via Relay (Orquestrador).
    /// </summary>
    private async Task BroadcastLocalMetadata()
    {
        try
        {
            var myNodeId = ComputeDeterministicNodeId();
            // Especialização hipotética baseada nas capabilities do app
            var request = new GossipMetadataRequest(
                Guid.NewGuid(),
                myNodeId,
                "Mobile_LLM_Inferencer",
                0 // Active tasks
            );

            await _wsClient.SendMessageAsync(request);
            Console.WriteLine($"[Gossip] Propagando meu estado para a malha. NodeId: {myNodeId}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Gossip] Falha ao propagar estado: {ex.Message}");
        }
    }

    /// <summary>
    /// Registra ou atualiza um nó que acabamos de conhecer através do Gossip.
    /// </summary>
    public void RegisterNode(GossipMetadataResponse nodeData)
    {
        _knownLiveNodes[nodeData.NodeId] = nodeData;
        Console.WriteLine($"[Gossip] Nó atualizado na malha local: {nodeData.NodeId} ({nodeData.Specialization}) | Total de nós conhecidos: {_knownLiveNodes.Count}");
    }

    public void RegisterNodeFromRequest(GossipMetadataRequest req)
    {
        var nodeData = new GossipMetadataResponse(req.CorrelationId, req.NodeId, req.Specialization, req.ActiveTasks);
        _knownLiveNodes[req.NodeId] = nodeData;
        Console.WriteLine($"[Gossip] Novo nó descoberto: {req.NodeId} ({req.Specialization}) | Total de nós conhecidos: {_knownLiveNodes.Count}");
    }

    /// <summary>
    /// Retorna todos os nós ativos.
    /// </summary>
    public List<GossipMetadataResponse> GetLiveNodes()
    {
        return _knownLiveNodes.Values.ToList();
    }
}
