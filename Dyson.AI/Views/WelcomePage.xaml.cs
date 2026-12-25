namespace Dyson.AI.Views;

public class OnboardingSlide
{
    public string Title { get; set; }
    public string Description { get; set; }
    public string Icon { get; set; }
}

public partial class WelcomePage : ContentPage
{
    public WelcomePage()
    {
        InitializeComponent();
        NavigationPage.SetHasNavigationBar(this, false);

        var slides = new List<OnboardingSlide>
        {
            new OnboardingSlide 
            { 
                Title = "A Malha Cognitiva Descentralizada", 
                Description = "O Dyson.AI não roda em servidores centralizados. Ele é alimentado pela sua rede e pelos Nódulos Galileu, transformando dispositivos comuns em supercomputadores de IA.",
                Icon = "🌐"
            },
            new OnboardingSlide 
            { 
                Title = "Prova de Raciocínio (PoR)", 
                Description = "Cada raciocínio gerado pelo seu dispositivo cria uma Prova Criptográfica na D.AI-Chain, validando matematicamente o esforço cognitivo da rede.",
                Icon = "🧠"
            },
            new OnboardingSlide 
            { 
                Title = "Recompensas Web3 & Tokenômica", 
                Description = "Colabore expandindo o conhecimento do Cérebro RAG ou emprestando processamento e seja recompensado com Dyson Tokens (DTC).",
                Icon = "💎"
            },
            new OnboardingSlide 
            { 
                Title = "Soberania e AI Wallets", 
                Description = "Com abstração de contas (ERC-4337), seus dados, tokens e conversas pertencem exclusivamente a você e não a corporações. Privacidade total.",
                Icon = "🛡️"
            },
            new OnboardingSlide 
            { 
                Title = "O Futuro é Agora", 
                Description = "Prepare-se para experienciar a fusão perfeita entre Inteligência Artificial generativa e o ecossistema Web3. Bem-vindo à revolução.",
                Icon = "🚀"
            }
        };

        Carousel.ItemsSource = slides;
    }

    private async void OnStartButtonClicked(object sender, EventArgs e)
    {
        // Salva a preferência de que já viu o onboarding
        Preferences.Default.Set("HasSeenOnboarding", true);

        // Navega para a MainPage
        await Navigation.PushAsync(new MainPage());
    }
}
