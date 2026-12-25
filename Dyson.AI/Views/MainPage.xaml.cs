namespace Dyson.AI.Views;

public partial class MainPage : ContentPage
{
    public MainPage()
    {
        InitializeComponent();
        NavigationPage.SetHasNavigationBar(this, false);
    }

    protected override async void OnAppearing()
    {
        base.OnAppearing();

#if WINDOWS || ANDROID || IOS || MACCATALYST
        var llmService = IPlatformApplication.Current?.Services.GetService<Dyson.AI.Services.LlmService>();
#else
        var llmService = Handler?.MauiContext?.Services.GetService<Dyson.AI.Services.LlmService>();
#endif

        if (llmService != null && !llmService.IsLoaded)
        {
            LoadingContainer.IsVisible = true;
            ButtonsContainer.IsVisible = false;

            var progress = new Progress<double>(p => 
            {
                MainThread.BeginInvokeOnMainThread(() => 
                {
                    WarmupProgress.Progress = p;
                });
            });

            await llmService.InitializeAsync(progress);

            if (llmService.IsLoaded)
            {
                MainThread.BeginInvokeOnMainThread(() => 
                {
                    Application.Current.MainPage = new AppShell();
                });
            }
            else
            {
                MainThread.BeginInvokeOnMainThread(async () => 
                {
                    await DisplayAlert("Motor Zero-RAM Ausente", 
                        $"Falha ao baixar/carregar o Dayson.dysc:\n{llmService.LastError}\n\nO Cérebro Dyson usará respostas mockadas no chat.", 
                        "OK");
                    Application.Current.MainPage = new AppShell();
                });
            }
        }
        else
        {
            // Se já estiver carregado, vai direto pro Dashboard
            Application.Current.MainPage = new AppShell();
        }
    }

    private async void OnLoginClicked(object sender, EventArgs e)
    {
        try
        {
#if WINDOWS || ANDROID || IOS || MACCATALYST
            var loginPage = IPlatformApplication.Current?.Services.GetService<LoginPage>();
#else
            var loginPage = Handler?.MauiContext?.Services.GetService<LoginPage>();
#endif
            if (loginPage != null)
            {
                await Navigation.PushAsync(loginPage);
            }
            else
            {
                await DisplayAlert("Erro", "LoginPage não está registrada no DI.", "OK");
            }
        }
        catch (Exception ex)
        {
            await DisplayAlert("Erro", $"Falha ao abrir Login: {ex.Message}", "OK");
        }
    }

    private async void OnRegisterClicked(object sender, EventArgs e)
    {
        try
        {
#if WINDOWS || ANDROID || IOS || MACCATALYST
            var registerPage = IPlatformApplication.Current?.Services.GetService<RegisterPage>();
#else
            var registerPage = Handler?.MauiContext?.Services.GetService<RegisterPage>();
#endif
            if (registerPage != null)
            {
                await Navigation.PushAsync(registerPage);
            }
            else
            {
                await DisplayAlert("Erro", "RegisterPage não está registrada no DI.", "OK");
            }
        }
        catch (Exception ex)
        {
            await DisplayAlert("Erro", $"Falha ao abrir Cadastro: {ex.Message}", "OK");
        }
    }
}
