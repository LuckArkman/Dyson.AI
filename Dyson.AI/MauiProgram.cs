using Microsoft.Extensions.Logging;
using CommunityToolkit.Maui;
using Dyson.AI.Services;

namespace Dyson.AI;

public static class MauiProgram
{
    public static MauiApp CreateMauiApp()
    {
        var builder = MauiApp.CreateBuilder();
        builder
            .UseMauiApp<App>()
            .UseMauiCommunityToolkit()
            .ConfigureFonts(fonts =>
            {
                fonts.AddFont("OpenSans-Regular.ttf", "OpenSansRegular");
                fonts.AddFont("OpenSans-Semibold.ttf", "OpenSansSemibold");
            });

        // Register RAG, ValesDB, MCP, and LLM Core Services as Singletons
        builder.Services.AddSingleton<ValesDb>();
        builder.Services.AddSingleton<RagService>();
        builder.Services.AddSingleton<LlmService>();
        builder.Services.AddSingleton<ChatHistoryService>();
        builder.Services.AddSingleton<McpService>();

        // Registrando Serviços de Comunicação com Orquestrador
        builder.Services.AddSingleton<HttpClient>();
        builder.Services.AddSingleton<Services.OrchestratorAuthClient>();
        builder.Services.AddSingleton<Services.OrchestratorWebSocketClient>();
        builder.Services.AddSingleton<Services.GossipManagerService>();
        builder.Services.AddSingleton<Services.WalletManagerService>();

        // Registrando as Views que precisarão do OrchestratorAuthClient
        builder.Services.AddTransient<Views.LoginPage>();
        builder.Services.AddTransient<Views.RegisterPage>();

#if DEBUG
        builder.Logging.AddDebug();
#endif

        return builder.Build();
    }
}