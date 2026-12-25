using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Dyson.AI.Services
{
    /// <summary>
    /// Model Context Protocol (MCP) Service.
    /// Standardizes resource access (SQLite, ValesDb via RagService) and handles context window pruning
    /// to ensure the local Qwen model never exceeds its token capacity or loses context.
    /// </summary>
    public class McpService
    {
        private readonly RagService? _ragService;
        private readonly ChatHistoryService? _chatHistoryService;

        // Qwen local standard target safe character limit (approx 2048 tokens ~ 7500 characters)
        private const int MaxSafeContextChars = 7500;

        public McpService(RagService ragService, ChatHistoryService chatHistoryService)
        {
            _ragService = ragService;
            _chatHistoryService = chatHistoryService;
        }

        /// <summary>
        /// Orchestrates the entire Model Context Protocol pipeline to construct a token-safe,
        /// semantically enriched ChatML prompt combined with SQLite logs and ValesDb vectors.
        /// </summary>
        public async Task<McpContextResult> ResolveContextAsync(string conversationId, string userQuery)
        {
            var result = new McpContextResult();

            // 1. MCP Tool: Vector DB Query Resource (ValesDb via RagService)
            string semanticContext = string.Empty;
            float highestSimilarity = 0f;
            string matchedSource = "Nenhum";

            if (_ragService != null)
            {
                var matches = _ragService.SearchKnowledge(userQuery, topK: 2);
                if (matches != null && matches.Count > 0)
                {
                    var bestMatch = matches[0];
                    highestSimilarity = bestMatch.Similarity;
                    matchedSource = "Cérebro Vetorial Local (ValesDB)";
                    
                    var sb = new StringBuilder();
                    sb.AppendLine("--- RESOURCE: ValesDB Vector Store (Semantic Match) ---");
                    foreach (var match in matches)
                    {
                        sb.AppendLine($"[Similarity Score: {match.Similarity:P0}]");
                        sb.AppendLine(match.Item.Text);
                        sb.AppendLine();
                    }
                    semanticContext = sb.ToString();
                }
            }

            // 2. MCP Tool: Retrieve Chat Logs Resource (SQLite)
            List<DbChatMessage> recentHistory = new();
            if (_chatHistoryService != null)
            {
                recentHistory = await _chatHistoryService.GetMessagesAsync(conversationId);
            }

            // 3. Token-Safe Sliding Window Context Pruner (Model Context Protocol Safeguard)
            // Dynamically trims older conversation threads to ensure Qwen never overflows its context window
            var historyBuilder = new StringBuilder();
            
            int currentLength = semanticContext.Length + userQuery.Length + 500; // system prompt offset
            var prunedHistory = new List<DbChatMessage>();

            for (int i = recentHistory.Count - 1; i >= 0; i--)
            {
                var msg = recentHistory[i];
                string formattedMsg = $"<|im_start|>{msg.Role}\n{msg.Content}\n<|im_end|>\n";
                
                if (currentLength + formattedMsg.Length > MaxSafeContextChars)
                {
                    result.WasPruned = true;
                    break; 
                }

                prunedHistory.Insert(0, msg);
                currentLength += formattedMsg.Length;
            }

            foreach (var msg in prunedHistory)
            {
                historyBuilder.AppendLine($"<|im_start|>{msg.Role}\n{msg.Content}\n<|im_end|>");
            }

            // 4. Construct MCP final synthesized ChatML prompt
            var promptBuilder = new StringBuilder();
            
            promptBuilder.AppendLine("<|im_start|>system");
            promptBuilder.AppendLine("Você é Dyson AI, uma inteligência artificial local operando com Model Context Protocol (MCP).");
            promptBuilder.AppendLine("Exiba respostas profissionais, baseando-se no histórico e nos recursos semânticos locais.");
            
            if (!string.IsNullOrWhiteSpace(semanticContext))
            {
                promptBuilder.AppendLine("\n[MCP Resource: ValesDB Local Vector Store]");
                promptBuilder.AppendLine(semanticContext);
            }
            promptBuilder.AppendLine("<|im_end|>");

            string historyText = historyBuilder.ToString();
            if (!string.IsNullOrWhiteSpace(historyText))
            {
                promptBuilder.Append(historyText);
            }

            promptBuilder.AppendLine("<|im_start|>user");
            promptBuilder.AppendLine(userQuery);
            promptBuilder.AppendLine("<|im_end|>");
            promptBuilder.AppendLine("<|im_start|>assistant");

            result.FinalPrompt = promptBuilder.ToString();
            result.SemanticContext = semanticContext;
            result.Metadata = $"MCP Source: {matchedSource} (Similarity: {highestSimilarity:P0})";

            return result;
        }
    }

    public class McpContextResult
    {
        public string FinalPrompt { get; set; } = string.Empty;
        public string SemanticContext { get; set; } = string.Empty;
        public string Metadata { get; set; } = string.Empty;
        public bool WasPruned { get; set; } = false;
    }
}
