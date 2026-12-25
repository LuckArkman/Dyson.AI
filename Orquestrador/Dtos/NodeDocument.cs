using MongoDB.Bson;
using MongoDB.Bson.Serialization.Attributes;
using System.Collections.Generic;
using System;

namespace Dtos;

public class NodeDocument
{
    [BsonId]
    [BsonRepresentation(BsonType.ObjectId)]
    public string Id { get; set; } = string.Empty;

    public string WalletAddress { get; set; } = string.Empty;
    public string NetworkAddress { get; set; } = string.Empty;
    
    // Especializações e seus respectivos níveis de conhecimento (ex: "PLN" -> Nível 5)
    public Dictionary<string, int> Specializations { get; set; } = new();
    
    public bool IsWhitelisted { get; set; } = true;
    public bool IsActive { get; set; } = true;
    public decimal Reputation { get; set; } = 100m; // Pontuação base
    
    public DateTime LastActivity { get; set; }
    public DateTime CreatedAt { get; set; }
}
