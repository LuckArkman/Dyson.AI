namespace Dyson.AI.Views;

public partial class RegisterPage : ContentPage
{
    private readonly Services.OrchestratorAuthClient _authClient;
    private readonly Services.WalletManagerService _walletManager;

    public RegisterPage(Services.OrchestratorAuthClient authClient, Services.WalletManagerService walletManager)
    {
        InitializeComponent();
        NavigationPage.SetHasNavigationBar(this, false);
        _authClient = authClient;
        _walletManager = walletManager;
    }

    private async void OnRegisterSubmitClicked(object sender, EventArgs e)
    {
        if (string.IsNullOrWhiteSpace(NameEntry.Text) || 
            string.IsNullOrWhiteSpace(EmailEntry.Text) || 
            string.IsNullOrWhiteSpace(PasswordEntry.Text) ||
            string.IsNullOrWhiteSpace(ConfirmPasswordEntry.Text))
        {
            await DisplayAlert("Erro", "Preencha todos os campos para continuar.", "OK");
            return;
        }

        if (PasswordEntry.Text != ConfirmPasswordEntry.Text)
        {
            await DisplayAlert("Erro", "As senhas não coincidem.", "OK");
            return;
        }

        try
        {
            // 1. Gera ou recupera a carteira criptográfica local (Autocustódia)
            var walletResult = await _walletManager.GenerateWalletAsync();

            // 2. Cria a conta no Orquestrador passando o endereço gerado
            await _authClient.RegisterAsync(NameEntry.Text, EmailEntry.Text, PasswordEntry.Text, walletResult.Address);
            
            await DisplayAlert("Sucesso", "Sua conta e AI Wallet de Autocustódia foram criadas com sucesso!", "Fazer Login");
            
            // 3. Mostra a Seed Phrase para backup (opcional/importante)
            if (walletResult.Mnemonic != "Already Exists")
            {
                await DisplayAlert("BACKUP DA SUA CARTEIRA", $"Anote estas 12 palavras em um local seguro. Elas são a única forma de recuperar seus fundos:\n\n{walletResult.Mnemonic}", "Entendi e Anotei");
            }
            
            // Retorna para a tela de Login
            await Navigation.PopAsync();
        }
        catch (Exception ex)
        {
            await DisplayAlert("Falha no Cadastro", ex.Message, "OK");
        }
    }

    private async void OnLoginTap(object sender, TappedEventArgs e)
    {
        await Navigation.PopAsync();
    }
}
