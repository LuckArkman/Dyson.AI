using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Galileu.Node.DyscStorage;

namespace Dyson.AI.Services
{
    public class LlmService : IDisposable
    {
        private DyscContainer? _dyscContainer;
        private DyscInferenceEngine? _dyscEngine;
        private VocabularyManager? _vocab;
        private bool _isInitialized = false;
        private int _tokensGenerated = 0;

        public event EventHandler<string>? OnPrefillProgress;

        public bool IsLoaded => _dyscEngine != null;
        public string LastError { get; private set; } = "";

        public async Task InitializeAsync(IProgress<double>? progress = null)
        {
            if (_isInitialized) return;

            try
            {
                string baseDir = FileSystem.AppDataDirectory;
                
                string dyscPath = Path.Combine(baseDir, "Coder-0.5B-Instruct", "Dayson.dysc");
                string manifestPath = Path.Combine(baseDir, "Coder-0.5B-Instruct", "settings.ai");
                string dbPath = Path.Combine(baseDir, "Models", "GalileoNode.db");

                string host = "localhost";
#if ANDROID
                // O emulador mapeia 10.0.2.2 para o localhost (127.0.0.1) da máquina física
                host = "10.0.2.2";
#endif

                await DownloadFileIfMissingAsync($"http://{host}:8080/Coder-0.5B-Instruct/settings.ai", manifestPath, null);
                
                // Valida o GalileoNode.db: se existir mas estiver vazio (< 1 MB), apaga e re-baixa.
                // Isso evita que execuções anteriores (que criavam um DB vazio) bloqueiem o download real.
                if (File.Exists(dbPath) && new FileInfo(dbPath).Length < 1_000_000)
                {
                    Console.WriteLine($"[LlmService] GalileoNode.db vazio/corrompido ({new FileInfo(dbPath).Length} bytes) — apagando para re-baixar.");
                    File.Delete(dbPath);
                }
                // GalileoNode.db disponível no servidor HTTP (13 MB com vocab Qwen 151k tokens)
                await DownloadFileIfMissingAsync($"http://{host}:8080/Coder-0.5B-Instruct/GalileoNode.db", dbPath, null);
                // Para o arquivo de 2GB, repassamos o IProgress para a barra encher durante o download!
                await DownloadFileIfMissingAsync($"http://{host}:8080/Coder-0.5B-Instruct/Dayson.dysc", dyscPath, progress);

                await Task.Run(async () =>
                {
                    // Initialize Vocabulary (Tokenizer)
                    _vocab = new VocabularyManager(dbPath);
                    _vocab.LoadVocabulary();

                    // Initialize DyscConfig and DyscContainer
                    var dyscConfig = new DyscConfig
                    {
                        FilePath = dyscPath,
                        CapacityBytes = DyscConfig.DefaultInitialCapacityBytes,
                        AutoExpand = true,
                        ExpandQuantumBytes = 2L * 1024 * 1024 * 1024,
                        SecureZeroOnRelease = true
                    };
                    dyscConfig.AutoDetectMediaProfile();

                    _dyscContainer = DyscContainer.OpenOrCreate(dyscConfig);
                    var manifest = DyscTensorManifest.Load(manifestPath);

                    if (manifest == null)
                    {
                        throw new FileNotFoundException($"Manifest {manifestPath} not found.");
                    }

                    // Run Warmup using DyscSwapCache
                    var swapCache = new DyscSwapCache(_dyscContainer, manifest);
                    await swapCache.ResetAndWarmupAsync(progress);

                    // Initialize Dysc Inference Engine
                    _dyscEngine = new DyscInferenceEngine(
                        _dyscContainer, manifest,
                        numLayers: manifest.NumLayers > 0 ? manifest.NumLayers : 24,
                        hiddenSize: manifest.HiddenSize > 0 ? manifest.HiddenSize : 896,
                        numHeads: manifest.NumHeads > 0 ? manifest.NumHeads : 14,
                        intermediateSize: manifest.IntermediateSize > 0 ? manifest.IntermediateSize : 4864,
                        vocabSize: manifest.VocabSize > 0 ? manifest.VocabSize : _vocab.VocabSize,
                        enableActivationCache: false,
                        enableConnectionGraph: false,
                        enablePrefetchWorker: true);

                    _dyscEngine.OnPrefillProgress = (layer, total) => 
                    {
                        Console.WriteLine($"[DyscInferenceEngine] PROGRESS layer={layer}/{total}");
                        OnPrefillProgress?.Invoke(this, layer < total ? $"🧠 Inferindo: processando camada {layer}/{total} na memória RAM..." : $"✅ Rede neural pronta! Gerando resposta...");
                    };

                    _dyscEngine.BeginPinnedGeneration();
                });
                
                _isInitialized = true;
            }
            catch (Exception ex)
            {
                LastError = ex.Message;
                AndroidLog($"[LLM Service Error] Failed to load local causal model via DyscStorage: {ex.Message}");
            }
        }

        public async IAsyncEnumerable<string> GenerateStreamAsync(string query, string context = "")
        {
            await InitializeAsync();

            StringBuilder promptBuilder = new();
            promptBuilder.AppendLine("<|im_start|>system");
            promptBuilder.AppendLine("Você é a inteligência artificial Dyson. Responda à pergunta do usuário de forma clara e profissional.");
            if (!string.IsNullOrWhiteSpace(context))
            {
                promptBuilder.AppendLine("Use as seguintes informações contextuais para elaborar sua resposta:");
                promptBuilder.AppendLine(context);
            }
            promptBuilder.AppendLine("<|im_end|>");
            promptBuilder.AppendLine("<|im_start|>user");
            promptBuilder.AppendLine(query);
            promptBuilder.AppendLine("<|im_end|>");
            promptBuilder.AppendLine("<|im_start|>assistant");

            string fullPrompt = promptBuilder.ToString();
            int promptTokenCount = fullPrompt.Length; // aprox

            AndroidLog($"[LlmService] GenerateStreamAsync — engine={_dyscEngine != null}, vocab={_vocab != null}, promptLen={promptTokenCount}");

            bool anyToken = false;
            if (_dyscEngine != null && _vocab != null)
            {
                Console.WriteLine("[LlmService] Roteando para RunDyscCausalLoopAsync");
                await foreach (var token in RunDyscCausalLoopAsync(fullPrompt))
                {
                    anyToken = true;
                    yield return token;
                }
                Console.WriteLine($"[LlmService] RunDyscCausalLoopAsync CONCLUIDO. anyToken={anyToken}");
            }

            if (!anyToken)
            {
                // Motor não produziu tokens: mostra erro real ao usuário em vez de resposta mockada.
                Console.WriteLine($"[LlmService] Motor neural sem saída — LastError='{LastError}'");
                yield return $"⚠️ O motor neural não produziu resposta.{(string.IsNullOrEmpty(LastError) ? "" : $" Erro: {LastError}")}";
            }
        }

        public async IAsyncEnumerable<string> GenerateMcpStreamAsync(string mcpPrompt, string query, string context)
        {
            Console.WriteLine($"[LlmService] GenerateMcpStreamAsync ENTRADA — prompt={mcpPrompt.Length} chars, thread={System.Threading.Thread.CurrentThread.ManagedThreadId}");
            await InitializeAsync();

            AndroidLog($"[LlmService] GenerateMcpStreamAsync — engine={_dyscEngine != null}, vocab={_vocab != null}");

            bool anyToken = false;
            if (_dyscEngine != null && _vocab != null)
            {
                Console.WriteLine("[LlmService] Roteando MCP para RunDyscCausalLoopAsync");
                await foreach (var token in RunDyscCausalLoopAsync(mcpPrompt))
                {
                    anyToken = true;
                    yield return token;
                }
                Console.WriteLine($"[LlmService] RunDyscCausalLoopAsync (MCP) CONCLUIDO. anyToken={anyToken}");
            }

            if (!anyToken)
            {
                // Motor não produziu tokens: mostra erro real ao usuário em vez de resposta mockada.
                Console.WriteLine($"[LlmService] Motor neural sem saída (MCP) — LastError='{LastError}'");
                yield return $"⚠️ O motor neural não produziu resposta.{(string.IsNullOrEmpty(LastError) ? "" : $" Erro: {LastError}")}";
            }
        }

        private async Task DownloadFileIfMissingAsync(string url, string destinationPath, IProgress<double>? progress)
        {
            if (!File.Exists(destinationPath))
            {
                var dir = Path.GetDirectoryName(destinationPath);
                if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
                    Directory.CreateDirectory(dir);

                using var httpClient = new HttpClient();
                httpClient.Timeout = TimeSpan.FromMinutes(30); // 2GB takes time
                
                using var response = await httpClient.GetAsync(url, HttpCompletionOption.ResponseHeadersRead);
                response.EnsureSuccessStatusCode();

                var totalBytes = response.Content.Headers.ContentLength ?? -1L;
                using var contentStream = await response.Content.ReadAsStreamAsync();
                
                // Write with a large buffer for speed
                using var fileStream = new FileStream(destinationPath, FileMode.Create, FileAccess.Write, FileShare.None, 81920, true);
                var buffer = new byte[81920];
                long totalRead = 0;
                int bytesRead;

                while ((bytesRead = await contentStream.ReadAsync(buffer, 0, buffer.Length)) > 0)
                {
                    await fileStream.WriteAsync(buffer, 0, bytesRead);
                    totalRead += bytesRead;

                    if (totalBytes != -1 && progress != null)
                    {
                        // O progresso vai de 0.0 a 1.0 para a barra de carregamento do app
                        progress.Report((double)totalRead / totalBytes);
                    }
                }
            }
        }

        private async IAsyncEnumerable<string> RunDyscCausalLoopAsync(string prompt)
        {
            if (_vocab == null || _dyscEngine == null)
            {
                Console.WriteLine("[RunDyscCausalLoopAsync] ABORTANDO: vocab ou engine é null");
                yield break;
            }

            int vocabSize = _vocab.VocabSize;
            if (vocabSize <= 2)
            {
                Console.WriteLine($"[RunDyscCausalLoopAsync] ABORTANDO: vocab vazio (VocabSize={vocabSize}). GalileoNode.db não carregado.");
                yield break;
            }

            Console.WriteLine($"[RunDyscCausalLoopAsync] Tokenizando prompt (len={prompt.Length}, vocab={vocabSize})");
            _dyscEngine.ResetKvCache();
            var inputTokens = _vocab.Tokenize(prompt);
            var currentContext = _vocab.GetTokenIndices(inputTokens).ToList();
            Console.WriteLine($"[RunDyscCausalLoopAsync] Prompt tokenizado: {currentContext.Count} tokens.");

            int maxTokens = 512;
            _tokensGenerated = 0;

            for (int i = 0; i < maxTokens; i++)
            {
                int nextTokenId = 0;

                bool isFirstToken = (i == 0);
                Action<int, int>? prevProgress = null;
                if (!isFirstToken)
                {
                    prevProgress = _dyscEngine.OnPrefillProgress;
                    _dyscEngine.OnPrefillProgress = null;
                }

                Console.WriteLine($"[RunDyscCausalLoopAsync] Token {i}: chamando NextToken (ctx={currentContext.Count} tokens)");

                try
                {
                    // SEM timeout — deixa o motor neural correr até concluir.
                    // No emulador x86_64 sem GPU, o prefill pode levar vários minutos.
                    await Task.Run(() =>
                    {
                        nextTokenId = _dyscEngine.NextToken(currentContext.ToArray());
                    });
                }
                catch (Exception ex)
                {
                    LastError = ex.Message;
                    Console.WriteLine($"[RunDyscCausalLoopAsync] ERRO em NextToken[{i}]: {ex}");
                    yield break;
                }

                if (!isFirstToken && prevProgress != null)
                    _dyscEngine.OnPrefillProgress = prevProgress;

                _tokensGenerated++;
                currentContext.Add(nextTokenId);

                string tokenText = _vocab.GetToken(nextTokenId);
                Console.WriteLine($"[RunDyscCausalLoopAsync] Token {i}: id={nextTokenId} text='{tokenText}'");

                // Parada por ID (generation_config.json): eos_token_id=[151645, 151643]
                bool isEos = nextTokenId == 151643 || nextTokenId == 151645
                             || tokenText.Contains("<|im_end|>") || tokenText.Contains("<|endoftext|>");
                if (isEos)
                    break;

                yield return tokenText;
                await Task.Delay(1);
            }
            Console.WriteLine($"[RunDyscCausalLoopAsync] Loop encerrado. Total tokens: {_tokensGenerated}");
        }

        private async IAsyncEnumerable<string> RunFallbackContextCausalGeneratorAsync(string query, string context)
        {
            string response = "";
            bool hasContext = !string.IsNullOrWhiteSpace(context);
            string queryLower = query.ToLowerInvariant();

            if (hasContext)
            {
                response = $"Com base nas informações do cérebro Dyson que localizei:\n\n" +
                           $"🤖 \"{ExtractCoreContextPhrase(context)}\"\n\n" +
                           $"Isso se conecta diretamente com a sua dúvida. Posso ajudar a aprofundar nessa análise se precisar! 🚀";
            }
            else
            {
                if (queryLower.Contains("financeir") || queryLower.Contains("finanç") || queryLower.Contains("q1"))
                {
                    response = "Olá! Analisando os dados financeiros locais de 2026, vejo um crescimento sólido de DysonTokenCoin (DTC). A maioria das despesas foi alocada em consultas de IA e recargas. Recomendo converter uma parte em liquidez local.";
                }
                else if (queryLower.Contains("node") || queryLower.Contains("ip") || queryLower.Contains("porta"))
                {
                    response = "Para configurar o seu nó local da rede Dyson AI, certifique-se de que a porta 8472 esteja liberada em seu roteador. O endereço padrão é 192.168.1.105. Após aplicar, clique no botão BUSCAR para sincronizar.";
                }
                else if (queryLower.Contains("ajuda") || queryLower.Contains("olá") || queryLower.Contains("dyson"))
                {
                    response = "Olá! Eu sou a inteligência artificial Dyson local. Estou pronta para processar dados locais sem internet. Você pode alimentar meu cérebro adicionando documentos na aba Cérebro RAG, verificar seu saldo DTC ou consultar logs!";
                }
                else
                {
                    response = "Entendi sua dúvida. Como estou rodando de forma 100% local e segura em seu dispositivo, posso processar essa informação rapidamente. Caso tenha adicionado documentos na aba de RAG, utilizarei eles para responder com total precisão.";
                }
            }

            var words = response.Split(new[] { ' ' }, StringSplitOptions.None);
            for (int i = 0; i < words.Length; i++)
            {
                yield return words[i] + (i == words.Length - 1 ? "" : " ");
                int delay = words[i].Length > 6 ? 150 : 80;
                await Task.Delay(delay);
            }
        }

        private string ExtractCoreContextPhrase(string context)
        {
            if (string.IsNullOrWhiteSpace(context)) return "";
            var lines = context.Split(new[] { '\n', '.', '?' }, StringSplitOptions.RemoveEmptyEntries);
            foreach (var line in lines)
            {
                var clean = line.Trim();
                if (clean.Length > 20) return clean;
            }
            return context.Trim();
        }

        /// <summary>
        /// Log visível em Release E Debug no Android via Android.Util.Log, e via Console nas demais plataformas.
        /// </summary>
        private static void AndroidLog(string message)
        {
            Console.WriteLine(message);
        }

        public void Dispose()
        {
            (_dyscContainer as IDisposable)?.Dispose();
            _vocab?.Dispose();
        }
    }
}
