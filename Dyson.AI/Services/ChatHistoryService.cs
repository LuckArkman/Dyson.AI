using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using SQLite;

namespace Dyson.AI.Services
{
    public class ChatHistoryService
    {
        private SQLiteAsyncConnection? _db;
        private readonly string _dbPath;

        public ChatHistoryService()
        {
            _dbPath = Path.Combine(FileSystem.AppDataDirectory, "dyson_chat_history.db3");
        }

        public async Task InitializeAsync()
        {
            if (_db != null) return;

            try
            {
                _db = new SQLiteAsyncConnection(_dbPath);
                await _db.CreateTableAsync<DbChatMessage>();
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"[SQLite Error] Initialization failed: {ex.Message}");
            }
        }

        public async Task SaveMessageAsync(string conversationId, string title, string content, string role)
        {
            await InitializeAsync();
            if (_db == null) return;

            var msg = new DbChatMessage
            {
                ConversationId = conversationId,
                ConversationTitle = title,
                Content = content,
                Role = role,
                Timestamp = DateTime.Now.ToString("HH:mm"),
                CreatedAt = DateTime.UtcNow
            };

            await _db.InsertAsync(msg);
        }

        public async Task<List<DbChatMessage>> GetMessagesAsync(string conversationId)
        {
            await InitializeAsync();
            if (_db == null) return new();

            return await _db.Table<DbChatMessage>()
                            .Where(m => m.ConversationId == conversationId)
                            .OrderBy(m => m.CreatedAt)
                            .ToListAsync();
        }

        public async Task<List<Views.ConversationItem>> GetConversationsAsync()
        {
            await InitializeAsync();
            if (_db == null) return new();

            var messages = await _db.Table<DbChatMessage>().ToListAsync();

            var conversations = messages
                .GroupBy(m => m.ConversationId)
                .Select(g =>
                {
                    var firstMsg = g.OrderBy(m => m.CreatedAt).FirstOrDefault();
                    var lastMsg = g.OrderByDescending(m => m.CreatedAt).FirstOrDefault();
                    string title = firstMsg?.ConversationTitle ?? "Conversa Dyson";
                    if (string.IsNullOrWhiteSpace(title) || title == "Conversa Dyson")
                    {
                        var userMsg = g.FirstOrDefault(m => m.Role == "user");
                        if (userMsg != null && !string.IsNullOrWhiteSpace(userMsg.Content))
                        {
                            title = userMsg.Content.Length > 28 ? userMsg.Content.Substring(0, 25) + "..." : userMsg.Content;
                        }
                    }

                    string dateStr = "Hoje, " + lastMsg?.CreatedAt.ToLocalTime().ToString("HH:mm");
                    if (lastMsg != null && (DateTime.UtcNow - lastMsg.CreatedAt).TotalDays >= 1)
                    {
                        dateStr = lastMsg.CreatedAt.ToLocalTime().ToString("dd/MM/yyyy HH:mm");
                    }

                    return (LastActivity: lastMsg?.CreatedAt ?? DateTime.MinValue, Item: new Views.ConversationItem
                    {
                        ConversationId = g.Key,
                        Title = title,
                        Date = dateStr,
                        MessageCount = g.Count()
                    });
                })
                .OrderByDescending(x => x.LastActivity)
                .Select(x => x.Item)
                .ToList();

            return conversations;
        }

        public async Task DeleteConversationAsync(string conversationId)
        {
            await InitializeAsync();
            if (_db == null) return;

            await _db.ExecuteAsync("DELETE FROM DbChatMessage WHERE ConversationId = ?", conversationId);
        }
    }

    public class DbChatMessage
    {
        [PrimaryKey, AutoIncrement]
        public int Id { get; set; }
        public string ConversationId { get; set; } = string.Empty;
        public string ConversationTitle { get; set; } = string.Empty;
        public string Content { get; set; } = string.Empty;
        public string Role { get; set; } = string.Empty; // "user" or "assistant"
        public string Timestamp { get; set; } = string.Empty;
        public DateTime CreatedAt { get; set; }
    }
}
