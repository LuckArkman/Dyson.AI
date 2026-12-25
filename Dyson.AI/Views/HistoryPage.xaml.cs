using System;
using System.Collections.ObjectModel;
using System.Threading.Tasks;
using Dyson.AI.Services;

namespace Dyson.AI.Views;

public partial class HistoryPage : ContentPage
{
	private readonly ChatHistoryService? _chatHistoryService;
	public ObservableCollection<ConversationItem> Conversations { get; set; } = new();

	public HistoryPage()
	{
		InitializeComponent();
		_chatHistoryService = Application.Current?.Handler?.MauiContext?.Services.GetService<ChatHistoryService>();
		BindingContext = this;
		HistoryList.ItemsSource = Conversations;
	}

	protected override async void OnAppearing()
	{
		base.OnAppearing();
		await LoadConversationsAsync();
	}

	private async Task LoadConversationsAsync()
	{
		if (_chatHistoryService == null) return;
		
		var list = await _chatHistoryService.GetConversationsAsync();
		Conversations.Clear();
		foreach (var item in list)
		{
			Conversations.Add(item);
		}

		if (Conversations.Count == 0)
		{
			string seedId = Guid.NewGuid().ToString();
			await _chatHistoryService.SaveMessageAsync(seedId, "Análise Financeira Q1 2026", "Olá Dyson! Como posso analisar o Q1?", "user");
			await _chatHistoryService.SaveMessageAsync(seedId, "Análise Financeira Q1 2026", "Você pode importar dados e iniciar o RAG para analisar as receitas locais.", "assistant");

			var updatedList = await _chatHistoryService.GetConversationsAsync();
			foreach (var item in updatedList)
			{
				Conversations.Add(item);
			}
		}
	}

	private async void OnConversationTapped(object sender, TappedEventArgs e)
	{
		if (e.Parameter is ConversationItem conversation)
		{
			await Shell.Current.GoToAsync($"//ChatPage?conversationId={conversation.ConversationId}");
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

	private async void NavigateToNode(object sender, TappedEventArgs e)
	{
		await Shell.Current.GoToAsync("//NodeSettingsPage");
	}

	private async void NavigateToRag(object sender, TappedEventArgs e)
	{
		await Shell.Current.GoToAsync("//RagPage");
	}
}

public class ConversationItem
{
	public string ConversationId { get; set; } = string.Empty;
	public string Title { get; set; } = string.Empty;
	public string Date { get; set; } = string.Empty;
	public int MessageCount { get; set; }
}
