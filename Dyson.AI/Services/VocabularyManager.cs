using System;
using System.Collections.Generic;
using System.Data;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.Data.Sqlite;

namespace Dyson.AI.Services
{
    public class VocabularyManager : IDisposable
    {
        private readonly string _dbPath;
        private readonly string _connectionString;
        private SqliteConnection _connection = null!;

        // Cache L1 para tokens frequentes
        private readonly Dictionary<string, int> _hotCacheWordToId;
        private readonly Dictionary<int, string> _hotCacheIdToWord;
        private readonly HashSet<int> _corruptedTokenIds; // IDs de tokens marcados como corrompidos
        private const int CACHE_SIZE = 500000;
        private readonly System.Threading.SemaphoreSlim _dbLock = new System.Threading.SemaphoreSlim(1, 1);

        // ── Frequency Buffer (controle de qualidade do vocabulário) ──────────────────────
        // Tokens candidatos são acumulados aqui em memória. Só são promovidos ao vocab.db
        // quando atingem MinFrequencyThreshold ocorrências.
        // Isso evita que ruído, erros tipográficos e hapax legomena (tokens únicos) inflom o vocab.
        private static readonly Dictionary<string, int> _frequencyBuffer
            = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        private static readonly object _freqLock = new object();

        /// <summary>
        /// Limiar mínimo de frequência para um token ser absorvido pelo vocabulário.
        /// Um token precisa aparecer pelo menos <c>MinFrequencyThreshold</c> vezes
        /// (em qualquer chamada a <see cref="GetTokenIndices"/> ou <see cref="GetTokenIndex"/>)
        /// antes de ser inserido no vocab.db.
        /// <para>Valor padrão: <b>5</b>. Aumente para vocabulários mais conservadores.</para>
        /// </summary>
        public static int MinFrequencyThreshold { get; set; } = 5;

        /// <summary>IDs de tokens que devem ser bloqueados durante a geração (corrompidos, PAD, etc.).</summary>
        public IReadOnlySet<int> BlockedTokenIds => _corruptedTokenIds;

        public VocabularyManager(string? dbPath = null)
        {
            _dbPath = dbPath ?? Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "Models", "GalileoNode.db");
            _connectionString = SqliteUtil.ConnectionString(_dbPath);
            
            _hotCacheWordToId = new Dictionary<string, int>();
            _hotCacheIdToWord = new Dictionary<int, string>();
            _corruptedTokenIds = new HashSet<int>();

            var dir = Path.GetDirectoryName(_dbPath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

            InitializeConnection();
        }

        private void InitializeConnection()
        {
            _connection = SqliteUtil.Open(_dbPath);
            CreateSchema();
        }

        private void CreateSchema()
        {
            SqliteUtil.Exec(_connection, @"
                CREATE TABLE IF NOT EXISTS vocab (
                    id INTEGER PRIMARY KEY,
                    text TEXT NOT NULL UNIQUE
                );");
            SqliteUtil.Exec(_connection, "CREATE UNIQUE INDEX IF NOT EXISTS idx_vocab_text ON vocab(text);");
        }

        public int BuildVocabulary(string datasetPath)
        {
            Console.WriteLine($"[VocabularyManager] Atualizando vocabulário a partir de: {datasetPath}");
            
            if (!File.Exists(datasetPath))
                throw new FileNotFoundException("Dataset não encontrado.", datasetPath);

            // 1. Contagem de Frequência (Streaming)
            var tempCounts = new Dictionary<string, int>();
            
            using (var stream = File.OpenRead(datasetPath))
            using (var reader = new StreamReader(stream, Encoding.UTF8))
            {
                string? line;
                while ((line = reader.ReadLine()) != null)
                {
                    // Tokenização aprimorada: 
                    // 1. Grupos de Letras Puras (incluindo acentos PT)
                    // 2. Grupos de Números
                    // 3. Pontuação individual
                    var tokens = Regex.Matches(line.ToLower(), @"([a-zà-ÿ]+|[0-9]+|[.,!?;:'""/\-@#$])")
                                      .Select(m => m.Value);
                    
                    foreach (var token in tokens)
                    {
                        if (token.Length > 30) continue; // Ignora tokens excessivamente longos (ruído)
                        if (!tempCounts.TryAdd(token, 1))
                            tempCounts[token]++;
                    }
                }
            }

            // 2. DEFINIÇÃO DE SORTED TOKENS
            // Seleciona os tokens mais frequentes para garantir qualidade do vocabulário.
            // Agora respeita o MinFrequencyThreshold para evitar absorver lixo/ruído.
            var sortedTokens = tempCounts
                .Where(x => x.Value >= MinFrequencyThreshold)
                .OrderByDescending(x => x.Value)
                .Select(x => x.Key)
                .ToList();

            // Limpa a memória da contagem
            tempCounts.Clear();
            GC.Collect();

            // 3. Inserção no SQLite (Auto-incremento)
            using (var transaction = _connection.BeginTransaction())
            {
                // --- Passo A: Garantir Tokens Especiais ---
                var cmdSpecial = _connection.CreateCommand();
                cmdSpecial.Transaction = transaction;
                cmdSpecial.CommandText = "INSERT OR IGNORE INTO vocab (id, text) VALUES (@id, @text)";
                
                cmdSpecial.Parameters.AddWithValue("@id", 0);
                cmdSpecial.Parameters.AddWithValue("@text", "<PAD>");
                cmdSpecial.ExecuteNonQuery();

                cmdSpecial.Parameters["@id"].Value = 1;
                cmdSpecial.Parameters["@text"].Value = "<UNK>";
                cmdSpecial.ExecuteNonQuery();

                // --- Passo B: Inserir Tokens do Dataset ---
                var cmdInsert = _connection.CreateCommand();
                cmdInsert.Transaction = transaction;
                cmdInsert.CommandText = "INSERT OR IGNORE INTO vocab (text) VALUES (@text)";
                
                var pText = cmdInsert.CreateParameter();
                pText.ParameterName = "@text";
                cmdInsert.Parameters.Add(pText);

                // Loop usando a variável sortedTokens definida acima
                foreach (var token in sortedTokens)
                {
                    if (token == "<pad>" || token == "<unk>") continue;

                    pText.Value = token;
                    cmdInsert.ExecuteNonQuery();
                }

            transaction.Commit();
            }

            CleanVocabulary(); // Limpa tokens corrompidos legados ou inseridos indevidamente
            LoadHotCache();
            int total = GetVocabCount();
            Console.WriteLine($"[VocabularyManager] Vocabulário atualizado. Total de tokens: {total}");
            return total;
        }

        public void CleanVocabulary()
        {
            Console.WriteLine("[VocabularyManager] Executando limpeza detalhada do vocabulário...");
            
            // Regex para identificar tokens "corrompidos":
            // - Encoding quebrado (ex: гў, ãº no meio de letras)
            // - Símbolos indesejados no meio de letras
            // - Caracteres invisíveis ou de controle
            var corruptedRegex = new Regex(@"([a-zà-ÿ]{1,}[^a-zà-ÿ0-9\s]{1,}[a-zà-ÿ]{1,})", RegexOptions.Compiled);
            
            using var cmd = _connection.CreateCommand();
            cmd.CommandText = "SELECT id, text FROM vocab";
            
            var toDelete = new List<int>();
            using (var reader = cmd.ExecuteReader())
            {
                while (reader.Read())
                {
                    int id = reader.GetInt32(0);
                    string text = reader.GetString(1);

                    if (id < 2) continue; // Protege <PAD> e <UNK>

                    if (corruptedRegex.IsMatch(text) || IsActuallyCorrupted(text))
                    {
                        toDelete.Add(id);
                    }
                }
            }

            if (toDelete.Count > 0)
            {
                Console.WriteLine($"[VocabularyManager] Identificados {toDelete.Count} tokens corrompidos. Marcando como inválidos...");
                using var transaction = _connection.BeginTransaction();
                using var delCmd = _connection.CreateCommand();
                delCmd.Transaction = transaction;
                delCmd.CommandText = "UPDATE vocab SET text = @text WHERE id = @id";
                var pId = delCmd.CreateParameter();
                pId.ParameterName = "@id";
                delCmd.Parameters.Add(pId);
                
                var pText = delCmd.CreateParameter();
                pText.ParameterName = "@text";
                delCmd.Parameters.Add(pText);

                foreach (var id in toDelete)
                {
                    pId.Value = id;
                    pText.Value = $"<CORRUPTED_{id}>";
                    delCmd.ExecuteNonQuery();
                }
                transaction.Commit();
                Console.WriteLine("[VocabularyManager] Limpeza concluída.");
            }
        }

        private bool IsActuallyCorrupted(string text)
        {
            // Filtros adicionais manuais
            if (text.Any(c => char.IsControl(c))) return true;
            if (text.Contains("")) return true;
            // Bloqueia sequências de acentos sem letras
            if (text.Length > 2 && text.All(c => !char.IsLetterOrDigit(c) && !".!,?".Contains(c))) return true;
            
            return false;
        }

        // --- Métodos de Compatibilidade e Acesso ---

        public int VocabSize => GetMaxId() + 1;

        /// <summary>Retorna o número atual de tokens no vocab.db (incluindo expansões em tempo real).</summary>
        public int GetCurrentCount() => GetVocabCount();

        public int LoadVocabulary()
        {
            if (_connection.State != ConnectionState.Open) InitializeConnection();
            LoadHotCache();
            return VocabSize;
        }

        public int GetTokenIndex(string token)
        {
            if (string.IsNullOrWhiteSpace(token)) return 0;
            return _hotCacheWordToId.TryGetValue(token, out int id) ? id : 1;
        }

        /// <summary>
        /// Busca o ID de um token sem disparar promoções ou incrementos de frequência.
        /// Retorna o ID se o token já for "oficial" no vocab.db, senão retorna 1 (<UNK>).
        /// </summary>
        public int GetExistingId(string token)
        {
            if (string.IsNullOrWhiteSpace(token)) return 0;
            return _hotCacheWordToId.TryGetValue(token, out int id) ? id : 1;
        }

        /// <summary>
        /// Busca o ID de um token APENAS no cache de memória (O(1)).
        /// Extremamente rápido para loops de treino massivo.
        /// </summary>
        public int GetCachedId(string token)
        {
            if (string.IsNullOrWhiteSpace(token)) return 0;
            return _hotCacheWordToId.TryGetValue(token, out int id) ? id : 1;
        }

        /// <summary>
        /// Converte uma lista de tokens em índices do vocabulário.
        /// Como o vocabulário já está completo (conforme instruído pelo usuário),
        /// não há promoção de novos tokens ou incremento do frequency buffer.
        /// Retorna os IDs correspondentes em cache rápida O(1).
        /// </summary>
        public List<int> GetTokenIndices(IEnumerable<string> tokens)
        {
            var result = new List<int>();
            foreach (var t in tokens)
            {
                if (string.IsNullOrWhiteSpace(t))
                {
                    result.Add(0);
                }
                else
                {
                    result.Add(_hotCacheWordToId.TryGetValue(t, out int id) ? id : 1);
                }
            }
            return result;
        }

        /// <summary>
        /// Retorna o estado atual do frequency buffer (tokens candidatos ainda abaixo do limiar).
        /// Útil para diagnóstico e monitoramento.
        /// </summary>
        public IReadOnlyDictionary<string, int> GetFrequencyBuffer()
        {
            lock (_freqLock)
            {
                return new Dictionary<string, int>(_frequencyBuffer, StringComparer.OrdinalIgnoreCase);
            }
        }

        /// <summary>Retorna quantos tokens candidatos estão aguardando no frequency buffer.</summary>
        public int FrequencyBufferSize { get { lock (_freqLock) return _frequencyBuffer.Count; } }

        private int AddToken(string token)
        {
            try
            {
                using var cmd = _connection.CreateCommand();
                cmd.CommandText = "INSERT INTO vocab (text) VALUES (@text); SELECT last_insert_rowid();";
                cmd.Parameters.AddWithValue("@text", token);
                
                var result = cmd.ExecuteScalar();
                if (result != null)
                {
                    int newId = Convert.ToInt32(result);
                    if (_hotCacheWordToId.Count < CACHE_SIZE)
                    {
                        _hotCacheWordToId[token] = newId;
                        _hotCacheIdToWord[newId] = token;
                    }
                    return newId;
                }
            }
            catch
            {
                // Em caso de raca (UNIQUE constraint), tentamos buscar de novo
                return GetTokenIndex(token);
            }
            return 1; // <UNK> fallback
        }

        public string GetToken(int id)
        {
            string raw;
            if (_hotCacheIdToWord.TryGetValue(id, out string? token) && token != null)
                raw = token;
            else
            {
                using var cmd = _connection.CreateCommand();
                cmd.CommandText = "SELECT text FROM vocab WHERE id = @id LIMIT 1";
                cmd.Parameters.AddWithValue("@id", id);
                raw = cmd.ExecuteScalar()?.ToString() ?? "<UNK>";
            }

            return QwenByteLevel.Decode(raw);
        }

        public void LoadHotCache()
        {
            _hotCacheWordToId.Clear();
            _hotCacheIdToWord.Clear();
            _corruptedTokenIds.Clear();

            using var cmd = _connection.CreateCommand();
            cmd.CommandText = $"SELECT id, text FROM vocab ORDER BY id ASC LIMIT {CACHE_SIZE}";
            
            using var reader = cmd.ExecuteReader();
            while (reader.Read())
            {
                int id = reader.GetInt32(0);
                string text = reader.GetString(1);
                _hotCacheWordToId[text] = id;
                _hotCacheIdToWord[id] = text;
                
                // Pré-computa o set de IDs corrompidos — lookup O(1) durante geração
                if (text.StartsWith("<CORRUPTED_") || text == "<PAD>")
                    _corruptedTokenIds.Add(id);
            }
            Console.WriteLine($"[VocabularyManager] HotCache carregado. Tokens bloqueados na geração: {_corruptedTokenIds.Count}");
        }

        private int GetVocabCount()
        {
            try
            {
                using var cmd = _connection.CreateCommand();
                cmd.CommandText = "SELECT COUNT(*) FROM vocab";
                var result = cmd.ExecuteScalar();
                return result != null ? Convert.ToInt32(result) : 0;
            }
            catch { return 0; }
        }

        private int GetMaxId()
        {
            try
            {
                using var cmd = _connection.CreateCommand();
                cmd.CommandText = "SELECT MAX(id) FROM vocab";
                var result = cmd.ExecuteScalar();
                return result != DBNull.Value && result != null ? Convert.ToInt32(result) : 0;
            }
            catch { return 0; }
        }

        public void Reindex()
        {
            Console.WriteLine("[VocabularyManager] Invocando Reindexação total para consolidar IDs...");
            using var transaction = _connection.BeginTransaction();
            try
            {
                using var cmd = _connection.CreateCommand();
                cmd.Transaction = transaction;
                
                // 1. Criar tabela temporária com ids contíguos
                cmd.CommandText = @"
                    CREATE TABLE vocab_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        text TEXT NOT NULL UNIQUE COLLATE NOCASE
                    );
                    INSERT INTO vocab_new (text) SELECT text FROM vocab ORDER BY id ASC;
                    DROP TABLE vocab;
                    ALTER TABLE vocab_new RENAME TO vocab;
                    CREATE UNIQUE INDEX idx_vocab_text ON vocab(text);
                ";
                cmd.ExecuteNonQuery();
                transaction.Commit();
                
                _hotCacheWordToId.Clear();
                _hotCacheIdToWord.Clear();
                LoadHotCache();
                
                Console.WriteLine($"[VocabularyManager] Reindexação concluída. Novo VocabSize: {VocabSize}");
            }
            catch (Exception ex)
            {
                transaction.Rollback();
                Console.WriteLine($"[VocabularyManager] FALHA NA REINDEXAÇÃO: {ex.Message}");
            }
        }

        /// <summary>Tokens especiais Qwen/ChatML que devem ser emitidos atomicamente (nunca BPE-split).</summary>
        private static readonly string[] QwenSpecialTokens =
        {
            "<|endoftext|>", "<|im_start|>", "<|im_end|>",
            "<|object_ref_start|>", "<|object_ref_end|>",
            "<|box_start|>", "<|box_end|>",
            "<|quad_start|>", "<|quad_end|>",
            "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
            "<|image_pad|>", "<|video_pad|>",
            "<tool_call>", "</tool_call>",
            "<tool_response>", "</tool_response>",
            "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
            "<|repo_name|>", "<|file_sep|>",
            "<think>", "</think>",
        };

        public string[] Tokenize(string text)
        {
            if (string.IsNullOrEmpty(text)) return Array.Empty<string>();

            var tokens = new List<string>();
            int i = 0;
            while (i < text.Length)
            {
                // 1) Tokens especiais ChatML/Qwen (longest-match)
                string? special = null;
                foreach (var sp in QwenSpecialTokens)
                {
                    if (i + sp.Length <= text.Length &&
                        string.CompareOrdinal(text, i, sp, 0, sp.Length) == 0)
                    {
                        if (special == null || sp.Length > special.Length)
                            special = sp;
                    }
                }
                if (special != null)
                {
                    tokens.Add(special);
                    i += special.Length;
                    continue;
                }

                // 2) Newline → token Ċ (Qwen/GPT-2 BPE)
                if (text[i] == '\n')
                {
                    tokens.Add("Ċ");
                    i++;
                    continue;
                }
                if (text[i] == '\r')
                {
                    i++;
                    continue;
                }

                // 3) Segmento até próximo especial/newline; BPE guloso no trecho
                int segEnd = text.Length;
                for (int j = i; j < text.Length; j++)
                {
                    if (text[j] == '\n' || text[j] == '\r') { segEnd = j; break; }
                    bool hitSpecial = false;
                    foreach (var sp in QwenSpecialTokens)
                    {
                        if (j + sp.Length <= text.Length &&
                            string.CompareOrdinal(text, j, sp, 0, sp.Length) == 0)
                        {
                            segEnd = j;
                            hitSpecial = true;
                            break;
                        }
                    }
                    if (hitSpecial) break;
                }

                string segment = text[i..segEnd];
                TokenizeBpeSegment(segment, tokens);
                i = segEnd;
            }

            return tokens.ToArray();
        }

        private void TokenizeBpeSegment(string segment, List<string> tokens)
        {
            if (string.IsNullOrEmpty(segment)) return;

            // Regex para capturar palavras e pontuações (\p{L} = letras de qualquer idioma)
            var matches = Regex.Matches(segment, @"( ?[\p{L}0-9]+| ?[^\s\p{L}0-9]+)");

            foreach (Match match in matches)
            {
                string rawWord = match.Value;
                if (string.IsNullOrEmpty(rawWord)) continue;

                // UTF-8 → alfabeto ByteLevel do Qwen (Ġ, Ċ, CJK como åĨ°æ·ĩ, …)
                string word = QwenByteLevel.Encode(rawWord);

                int start = 0;
                while (start < word.Length)
                {
                    int end = word.Length;
                    string? foundSubword = null;

                    while (end > start)
                    {
                        string sub = word[start..end];
                        if (_hotCacheWordToId.ContainsKey(sub))
                        {
                            foundSubword = sub;
                            break;
                        }
                        end--;
                    }

                    if (foundSubword != null)
                    {
                        tokens.Add(foundSubword);
                        start = end;
                    }
                    else
                    {
                        tokens.Add(word[start].ToString());
                        start++;
                    }
                }
            }
        }

        public void Dispose()
        {
            _connection?.Close();
            _connection?.Dispose();
        }
    }
}
