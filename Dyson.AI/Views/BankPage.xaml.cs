using System.Collections.ObjectModel;

namespace Dyson.AI.Views;

public partial class BankPage : ContentPage
{
	public ObservableCollection<TransactionItem> Transactions { get; set; } = new();

	public BankPage()
	{
		InitializeComponent();
		BindingContext = this;

		// Populate transactions history from Image 3
		Transactions.Add(new TransactionItem { Title = "Chat DysonAI — Consulta", Timestamp = "Hoje, 09:38", ValueText = "-3.50 DTC", ValueColor = "#EF4444", Icon = "↗️", IconBgColor = "#26EF4444" });
		Transactions.Add(new TransactionItem { Title = "Recarga via Pix", Timestamp = "Hoje, 08:10", ValueText = "+50.00 DTC", ValueColor = "#10B981", Icon = "↖️", IconBgColor = "#2610B981" });
		Transactions.Add(new TransactionItem { Title = "Chat DysonAI — Análise", Timestamp = "Ontem, 22:15", ValueText = "-5.00 DTC", ValueColor = "#EF4444", Icon = "↗️", IconBgColor = "#26EF4444" });
		Transactions.Add(new TransactionItem { Title = "Geração de Imagem", Timestamp = "Ontem, 20:00", ValueText = "-10.00 DTC", ValueColor = "#EF4444", Icon = "↗️", IconBgColor = "#26EF4444" });
		Transactions.Add(new TransactionItem { Title = "Bônus de Indicação", Timestamp = "21/03, 14:30", ValueText = "+15.00 DTC", ValueColor = "#10B981", Icon = "↖️", IconBgColor = "#2610B981" });
		Transactions.Add(new TransactionItem { Title = "Chat DysonAI — Suporte", Timestamp = "20/03, 11:00", ValueText = "-1.50 DTC", ValueColor = "#EF4444", Icon = "↗️", IconBgColor = "#26EF4444" });
		Transactions.Add(new TransactionItem { Title = "Recarga Automática", Timestamp = "18/03, 00:00", ValueText = "+100.00 DTC", ValueColor = "#10B981", Icon = "↖️", IconBgColor = "#2610B981" });

		TransactionsList.ItemsSource = Transactions;
	}

	private void OnSaldoTabTapped(object sender, TappedEventArgs e)
	{
		SetActiveTab("saldo");
	}

	private void OnTransferirTabTapped(object sender, TappedEventArgs e)
	{
		SetActiveTab("transferir");
	}

	private void OnExtratoTabTapped(object sender, TappedEventArgs e)
	{
		SetActiveTab("extrato");
	}

	private void SetActiveTab(string activeTab)
	{
		// Toggle visibility of the container views
		ViewSaldo.IsVisible = activeTab == "saldo";
		ViewTransferir.IsVisible = activeTab == "transferir";
		ViewExtrato.IsVisible = activeTab == "extrato";

		// Update Button and Text styling dynamically
		TabSaldoBtn.BackgroundColor = activeTab == "saldo" ? Color.Parse("#2A7C3AED") : Colors.Transparent;
		TabSaldoTxt.TextColor = activeTab == "saldo" ? Colors.White : Colors.Gray;
		TabSaldoTxt.FontAttributes = activeTab == "saldo" ? FontAttributes.Bold : FontAttributes.None;

		TabTransferirBtn.BackgroundColor = activeTab == "transferir" ? Color.Parse("#2A7C3AED") : Colors.Transparent;
		TabTransferirTxt.TextColor = activeTab == "transferir" ? Colors.White : Colors.Gray;
		TabTransferirTxt.FontAttributes = activeTab == "transferir" ? FontAttributes.Bold : FontAttributes.None;

		TabExtratoBtn.BackgroundColor = activeTab == "extrato" ? Color.Parse("#2A7C3AED") : Colors.Transparent;
		TabExtratoTxt.TextColor = activeTab == "extrato" ? Colors.White : Colors.Gray;
		TabExtratoTxt.FontAttributes = activeTab == "extrato" ? FontAttributes.Bold : FontAttributes.None;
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

public class TransactionItem
{
	public string Title { get; set; } = string.Empty;
	public string Timestamp { get; set; } = string.Empty;
	public string ValueText { get; set; } = string.Empty;
	public string ValueColor { get; set; } = string.Empty;
	public string Icon { get; set; } = string.Empty;
	public string IconBgColor { get; set; } = string.Empty;
}
