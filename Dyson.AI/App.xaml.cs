namespace Dyson.AI;

public partial class App : Application
{
    public App()
    {
        InitializeComponent();

        bool hasSeenOnboarding = Preferences.Default.Get("HasSeenOnboarding", false);

        if (!hasSeenOnboarding)
        {
            MainPage = new NavigationPage(new Views.WelcomePage());
        }
        else
        {
            MainPage = new NavigationPage(new Views.MainPage());
        }
    }
}