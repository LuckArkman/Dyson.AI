using System.Text.Json.Serialization;

namespace Dyson.AI.Models;

[JsonDerivedType(typeof(JoinRequest), typeDiscriminator: "join_request")]
[JsonDerivedType(typeof(JoinResponse), typeDiscriminator: "join_response")]
[JsonDerivedType(typeof(ForwardJoinRequest), typeDiscriminator: "forward_join_request")]
[JsonDerivedType(typeof(PingRequest), typeDiscriminator: "ping_request")]
[JsonDerivedType(typeof(PongResponse), typeDiscriminator: "pong_response")]
[JsonDerivedType(typeof(GossipSyncRequest), typeDiscriminator: "gossip_sync_request")]
[JsonDerivedType(typeof(GossipSyncResponse), typeDiscriminator: "gossip_sync_response")]
[JsonDerivedType(typeof(AuthRequest), typeDiscriminator: "auth_request")]
[JsonDerivedType(typeof(AuthResponse), typeDiscriminator: "auth_response")]
[JsonDerivedType(typeof(HelloRequest), typeDiscriminator: "hello_request")]
[JsonDerivedType(typeof(GossipMetadataRequest), typeDiscriminator: "gossip_meta_request")]
[JsonDerivedType(typeof(GossipMetadataResponse), typeDiscriminator: "gossip_meta_response")]
public abstract record _Message
{
    [JsonConstructor] 
    public _Message() {} 
    public _Message(Guid correlationId)
    {
        CorrelationId = correlationId;
    }

    public Guid CorrelationId { get; set; } 
}

// --- Messages ---
public record JoinRequest : _Message
{
    [JsonConstructor]
    public JoinRequest(Guid correlationId) : base(correlationId) { }
}

public record JoinResponse : _Message
{
    [JsonConstructor]
    public JoinResponse(Guid correlationId) : base(correlationId) { }
}

public record ForwardJoinRequest : _Message
{
    [JsonConstructor]
    public ForwardJoinRequest(Guid correlationId) : base(correlationId) { }
}

public record PingRequest : _Message
{
    public string FromNodeId { get; set; }
    public string AuthToken { get; set; }

    [JsonConstructor]
    public PingRequest(Guid correlationId, string fromNodeId, string authToken) : base(correlationId)
    {
        FromNodeId = fromNodeId;
        AuthToken = authToken;
    }
}

public record PongResponse : _Message
{
    public string Message { get; set; }

    [JsonConstructor]
    public PongResponse(Guid correlationId, string message) : base(correlationId)
    {
        Message = message;
    }
}

public record GossipSyncRequest : _Message
{
    public List<string> KnownPeers { get; set; }
    public string AuthToken { get; set; }

    [JsonConstructor]
    public GossipSyncRequest(Guid correlationId, List<string> knownPeers, string authToken) : base(correlationId)
    {
        KnownPeers = knownPeers;
        AuthToken = authToken;
    }
}

public record GossipSyncResponse : _Message
{
    public List<string> KnownPeers { get; set; }

    [JsonConstructor]
    public GossipSyncResponse(Guid correlationId, List<string> knownPeers) : base(correlationId)
    {
        KnownPeers = knownPeers;
    }
}

public record AuthRequest : _Message
{
    public string NodeJwt { get; set; }

    [JsonConstructor]
    public AuthRequest(Guid correlationId, string nodeJwt) : base(correlationId)
    {
        NodeJwt = nodeJwt;
    }
}

public record AuthResponse : _Message
{
    public bool Success { get; set; }
    public string Message { get; set; }

    [JsonConstructor]
    public AuthResponse(Guid correlationId, bool success, string message) : base(correlationId)
    {
        Success = success;
        Message = message;
    }
}

public record HelloRequest : _Message
{
    public string Content { get; set; }
    
    [JsonConstructor]
    public HelloRequest(Guid correlationId, string content) : base(correlationId)
    {
        Content = content;
    }
    
    public HelloRequest(string content) : base(Guid.NewGuid())
    {
        Content = content;
    }
}

// --- Gossip Metadata ---
public record GossipMetadataRequest : _Message
{
    public string NodeId { get; set; }
    public string Specialization { get; set; }
    public int ActiveTasks { get; set; }
    
    [JsonConstructor]
    public GossipMetadataRequest(Guid correlationId, string nodeId, string specialization, int activeTasks) : base(correlationId)
    {
        NodeId = nodeId;
        Specialization = specialization;
        ActiveTasks = activeTasks;
    }
}

public record GossipMetadataResponse : _Message
{
    public string NodeId { get; set; }
    public string Specialization { get; set; }
    public int ActiveTasks { get; set; }
    
    [JsonConstructor]
    public GossipMetadataResponse(Guid correlationId, string nodeId, string specialization, int activeTasks) : base(correlationId)
    {
        NodeId = nodeId;
        Specialization = specialization;
        ActiveTasks = activeTasks;
    }
}
