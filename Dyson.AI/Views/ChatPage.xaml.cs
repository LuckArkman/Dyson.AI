using System;
using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Dyson.AI.Services;
using Microsoft.Maui.Controls;

namespace Dyson.AI.Views
{
    [QueryProperty(nameof(ConversationId), "conversationId")]
    public partial class ChatPage : ContentPage
    {
        private readonly RagService? _ragService;
        private readonly LlmService? _llmService;
        private readonly ChatHistoryService? _chatHistoryService;
        private readonly McpService? _mcpService;
        private string _activeConversationId = Guid.NewGuid().ToString();
        private string _activeConversationTitle = "Conversa Dyson";

        public ObservableCollection<ChatMessage> Messages { get; set; } = new();

        public string ConversationId
        {
            get => _activeConversationId;
            set
            {
                _activeConversationId = value;
                LoadConversationMessagesAsync(value);
            }
        }

        public ChatPage()
        {
            InitializeComponent();
            
            _ragService = Application.Current?.Handler?.MauiContext?.Services.GetService<RagService>();
            _llmService = Application.Current?.Handler?.MauiContext?.Services.GetService<LlmService>();
            _chatHistoryService = Application.Current?.Handler?.MauiContext?.Services.GetService<ChatHistoryService>();
            _mcpService = Application.Current?.Handler?.MauiContext?.Services.GetService<McpService>();

            BindingContext = this;

            Messages.Add(new ChatMessage 
            { 
                Content = "Olá! Eu sou Dyson, uma IA Generativa e estou aqui para te Auxiliar! qual a dúvida de Hoje? 🚀", 
                Role = "assistant",
                Timestamp = DateTime.Now.ToString("HH:mm")
            });
        }

        protected override async void OnAppearing()
        {
            base.OnAppearing();

            if (_ragService != null) await _ragService.InitializeAsync();
            if (_llmService != null) await _llmService.InitializeAsync();
            if (_chatHistoryService != null) await _chatHistoryService.InitializeAsync();
        }

        private async void LoadConversationMessagesAsync(string conversationId)
        {
            if (_chatHistoryService == null) return;
            var dbMessages = await _chatHistoryService.GetMessagesAsync(conversationId);
            
            MainThread.BeginInvokeOnMainThread(() =>
            {
                Messages.Clear();
                foreach (var dbMsg in dbMessages)
                {
                    Messages.Add(new ChatMessage
                    {
                        Content = dbMsg.Content,
                        Role = dbMsg.Role,
                        Timestamp = dbMsg.Timestamp
                    });
                }

                if (Messages.Count > 0)
                {
                    MessagesList.ScrollTo(Messages.Count - 1, position: ScrollToPosition.MakeVisible, animate: false);
                    var firstUser = dbMessages.FirstOrDefault(m => m.Role == "user");
                    if (firstUser != null)
                    {
                        _activeConversationTitle = firstUser.ConversationTitle;
                    }
                }
            });
        }

        private void OnNewChatTapped(object sender, TappedEventArgs e)
        {
            _activeConversationId = Guid.NewGuid().ToString();
            _activeConversationTitle = "Conversa Dyson";
            Messages.Clear();
            Messages.Add(new ChatMessage 
            { 
                Content = "Olá! Eu sou Dyson, uma IA Generativa e estou aqui para te Auxiliar! qual a dúvida de Hoje? 🚀", 
                Role = "assistant",
                Timestamp = DateTime.Now.ToString("HH:mm")
            });
        }

        private void OnSendTapped(object sender, TappedEventArgs e)
        {
            OnSendClicked(sender, e);
        }

        private void OnSuggestionTapped(object sender, TappedEventArgs e)
        {
            if (e.Parameter is string suggestionText)
            {
                MessageEntry.Text = suggestionText;
                OnSendClicked(this, EventArgs.Empty);
            }
        }

        private async void OnSendClicked(object sender, EventArgs e)
        {
            var queryText = MessageEntry.Text;
            if (string.IsNullOrWhiteSpace(queryText)) return;

            if (_activeConversationTitle == "Conversa Dyson")
            {
                _activeConversationTitle = queryText.Length > 28 ? queryText.Substring(0, 25) + "..." : queryText;
            }

            Messages.Add(new ChatMessage 
            { 
                Content = queryText, 
                Role = "user",
                Timestamp = DateTime.Now.ToString("HH:mm")
            });

            MessageEntry.Text = string.Empty;

            if (_chatHistoryService != null)
            {
                await _chatHistoryService.SaveMessageAsync(_activeConversationId, _activeConversationTitle, queryText, "user");
            }

            MainThread.BeginInvokeOnMainThread(() =>
            {
                if (Messages.Count > 0)
                {
                    MessagesList.ScrollTo(Messages.Count - 1, position: ScrollToPosition.MakeVisible, animate: true);
                }
            });

            var assistantMsg = new ChatMessage
            {
                Content = "🧠 Pensando...",
                Role = "assistant",
                Timestamp = DateTime.Now.ToString("HH:mm")
            };
            Messages.Add(assistantMsg);

            MainThread.BeginInvokeOnMainThread(() =>
            {
                if (Messages.Count > 0)
                {
                    MessagesList.ScrollTo(Messages.Count - 1, position: ScrollToPosition.MakeVisible, animate: true);
                }
            });

            try
            {
                string context = "";
                string finalPrompt = string.Empty;

                if (_mcpService != null)
                {
                    // Run the Model Context Protocol (MCP) orchestrator!
                    // This resolves both ValesDb semantic matches and SQLite histories,
                    // and prunes context using a safe sliding window so Qwen never overflows.
                    var mcpResult = await _mcpService.ResolveContextAsync(_activeConversationId, queryText);
                    finalPrompt = mcpResult.FinalPrompt;
                    context = mcpResult.SemanticContext;

                    System.Diagnostics.Debug.WriteLine($"[MCP Processed] {mcpResult.Metadata} | Was Pruned: {mcpResult.WasPruned}");
                }
                else
                {
                    if (_ragService != null)
                    {
                        var matches = _ragService.SearchKnowledge(queryText, topK: 2);
                        if (matches.Any())
                        {
                            context = string.Join("\n", matches.Select(m => m.Item.Text));
                        }
                    }
                }

                if (_llmService != null)
                {
                    bool isFirstToken = true;

                    void OnPrefillProgress(object? sender, string msg)
                    {
                        MainThread.BeginInvokeOnMainThread(() =>
                        {
                            assistantMsg.Content = msg;
                        });
                    }

                    _llmService.OnPrefillProgress += OnPrefillProgress;

                    Console.WriteLine("[ChatPage] Iniciando await foreach sobre tokenSource");
                    var tokenSource = !string.IsNullOrWhiteSpace(finalPrompt)
                        ? _llmService.GenerateMcpStreamAsync(finalPrompt, queryText, context)
                        : _llmService.GenerateStreamAsync(queryText, context);
                    Console.WriteLine($"[ChatPage] tokenSource criado (MCP={!string.IsNullOrWhiteSpace(finalPrompt)})");
                    await foreach (var token in tokenSource.ConfigureAwait(false))
                    {
                        MainThread.BeginInvokeOnMainThread(() =>
                        {
                            if (isFirstToken)
                            {
                                assistantMsg.Content = "";
                                isFirstToken = false;
                            }
                            assistantMsg.Content += token;

                            if (Messages.Count > 0)
                            {
                                MessagesList.ScrollTo(Messages.Count - 1, position: ScrollToPosition.MakeVisible, animate: false);
                            }
                        });
                    }
                    Console.WriteLine("[ChatPage] await foreach concluído.");

                    _llmService.OnPrefillProgress -= OnPrefillProgress;

                    if (_chatHistoryService != null)
                    {
                        await _chatHistoryService.SaveMessageAsync(_activeConversationId, _activeConversationTitle, assistantMsg.Content, "assistant");
                    }
                }
                else
                {
                    assistantMsg.Content = "Desculpe, o motor de inferência local não está disponível no momento.";
                }
            }
            catch (Exception ex)
            {
                assistantMsg.Content = $"Erro ao gerar resposta local: {ex.Message}";
            }
        }

        private async void NavigateToChat(object sender, TappedEventArgs e)
        {
            await Shell.Current.GoToAsync("//ChatPage");
        }

        private async void NavigateToBank(object sender, TappedEventArgs e)
        {
            await Shell.Current.GoToAsync("//BankPage");
        }

        private async void NavigateToHistory(object sender, TappedEventArgs e)
        {
            await Shell.Current.GoToAsync("//HistoryPage");
        }

        private async void NavigateToRag(object sender, TappedEventArgs e)
        {
            await Shell.Current.GoToAsync("//RagPage");
        }

        private async void NavigateToNode(object sender, TappedEventArgs e)
        {
            await Shell.Current.GoToAsync("//NodeSettingsPage");
        }
    }

    public class ChatMessage : INotifyPropertyChanged
    {
        private string _content = string.Empty;

        public string Content 
        { 
            get => _content; 
            set
            {
                if (_content != value)
                {
                    _content = value;
                    OnPropertyChanged();
                }
            }
        }

        public string Role { get; set; } = string.Empty;
        public string Timestamp { get; set; } = string.Empty;

        public bool IsAssistant => Role == "assistant";
        public bool IsUser => Role == "user";
        public LayoutOptions HorizontalOptions => Role == "user" ? LayoutOptions.End : LayoutOptions.Start;

        public Style Style => Application.Current?.Resources[Role == "user" ? "UserMessageBorder" : "AssistantMessageBorder"] as Style 
                              ?? new Style(typeof(Border));

        public event PropertyChangedEventHandler? PropertyChanged;

        protected void OnPropertyChanged([CallerMemberName] string? propertyName = null)
        {
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
        }
    }
}
