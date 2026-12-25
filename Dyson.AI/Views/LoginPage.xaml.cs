namespace Dyson.AI.Views;

public partial class LoginPage : ContentPage
{
    private readonly Services.OrchestratorAuthClient _authClient;
    private readonly Services.OrchestratorWebSocketClient _wsClient;
    private readonly Services.GossipManagerService _gossipManager;

    public LoginPage(
        Services.OrchestratorAuthClient authClient, 
        Services.OrchestratorWebSocketClient wsClient,
        Services.GossipManagerService gossipManager)
    {
        InitializeComponent();
        NavigationPage.SetHasNavigationBar(this, false);
        _authClient = authClient;
        _wsClient = wsClient;
        _gossipManager = gossipManager;
    }

    private async void OnLoginSubmitClicked(object sender, EventArgs e)
    {
        if (string.IsNullOrWhiteSpace(EmailEntry.Text) || string.IsNullOrWhiteSpace(PasswordEntry.Text))
        {
            await DisplayAlert("Erro", "Por favor, preencha todos os campos.", "OK");
            return;
        }

        try
        {
            // Aciona o Backend Real do Orquestrador
            string token = await _authClient.LoginAsync(EmailEntry.Text, PasswordEntry.Text);
            
            // Salva o Token de Sessão localmente
            Preferences.Default.Set("AuthToken", token);

            // Inicia a Conexão WebSocket Segura (Background)
            await _wsClient.ConnectAsync();

            // Inicia a malha Gossip P2P
            _gossipManager.StartGossipCycle();

            // Redireciona para o AppShell
            if (Application.Current?.Windows.Count > 0)
                Application.Current.Windows[0].Page = new AppShell();
            else
                Application.Current.MainPage = new AppShell();
        }
        catch (Exception ex)
        {
            await DisplayAlert("Falha no Login", ex.Message, "OK");
        }
    }

    private async void OnRegisterTap(object sender, TappedEventArgs e)
    {
        var registerPage = Handler.MauiContext.Services.GetService<RegisterPage>();
        await Navigation.PushAsync(registerPage);
        // Remove a página atual da pilha se desejado, mas Navigation.PushAsync mantém histórico
    }
}
