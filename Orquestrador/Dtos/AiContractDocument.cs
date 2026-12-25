using MongoDB.Bson;
using MongoDB.Bson.Serialization.Attributes;

namespace Dtos;

public class AiContractDocument
{
    [BsonId]
    [BsonRepresentation(BsonType.ObjectId)]
    public string Id { get; set; }

    public string WalletAddress { get; set; }
    public string ContractId { get; set; }
    public string Name { get; set; }
    public string Status { get; set; } // active, pending, complete
    public string Volume { get; set; }
    public string Type { get; set; }
    
    // Novas colunas especificas de AI Contract
    public string AiModel { get; set; }
    public string PromptTemplate { get; set; }

    public DateTime CreatedAt { get; set; }
}
