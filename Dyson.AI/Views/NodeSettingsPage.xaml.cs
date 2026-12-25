namespace Dyson.AI.Views;

public partial class NodeSettingsPage : ContentPage
{
	public NodeSettingsPage()
	{
		InitializeComponent();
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
