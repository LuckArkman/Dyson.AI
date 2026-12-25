using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Manifesto de mapeamento semântico de tensores no DYSC.
///
/// Converte nomes gerados automaticamente pelo Keras (ex: "multi_head_attention_3/query/kernel:0")
/// em chaves semânticas independentes de versão (ex: "layer_3/q_kernel").
///
/// Persiste em disco junto ao DYSC para que o DyscInferenceEngine possa
/// reconstruir o mapa sem precisar carregar o modelo TF.NET na RAM.
/// </summary>
public sealed class DyscTensorManifest
{
    [JsonInclude]
    public Dictionary<string, string> Map { get; set; } = new(StringComparer.Ordinal);

    [JsonInclude]
    public int NumLayers { get; set; }

    [JsonInclude]
    public int HiddenSize { get; set; }

    [JsonInclude]
    public int NumHeads { get; set; }

    [JsonInclude]
    public int IntermediateSize { get; set; }

    [JsonInclude]
    public int VocabSize { get; set; }

    // Hiperparâmetros do SSM (legado)
    [JsonInclude]
    public int StateSize { get; set; } = 128; // N
    [JsonInclude]
    public int ExpandFactor { get; set; } = 2; // E
    [JsonInclude]
    public int DConv { get; set; } = 4; // d_conv

    // Hiperparâmetros Qwen3-MoE / GQA
    [JsonInclude]
    public string Architecture { get; set; } = "";

    [JsonInclude]
    public int NumKeyValueHeads { get; set; }

    [JsonInclude]
    public int HeadDim { get; set; }

    [JsonInclude]
    public int NumExperts { get; set; }

    [JsonInclude]
    public int NumExpertsPerTok { get; set; }

    [JsonInclude]
    public int MoeIntermediateSize { get; set; }

    [JsonInclude]
    public float RmsNormEps { get; set; } = 1e-6f;

    [JsonInclude]
    public bool NormTopKProb { get; set; } = true;

    public bool IsQwen3Moe =>
        NumExperts > 0
        || string.Equals(Architecture, "qwen3_moe", StringComparison.OrdinalIgnoreCase)
        || (Architecture?.Contains("moe", StringComparison.OrdinalIgnoreCase) ?? false);

    public bool IsQwenFamily =>
        UseHuggingFaceNames
        || IsQwen3Moe
        || (!string.IsNullOrEmpty(Architecture)
            && Architecture.StartsWith("qwen", StringComparison.OrdinalIgnoreCase));

    /// <summary>True quando os tensores no DYSC usam nomes HuggingFace originais.</summary>
    [JsonInclude]
    public bool UseHuggingFaceNames { get; set; }

    // ─── Getters (HF original se UseHuggingFaceNames / qwen3_moe; senão canônico) ─

    public string? Embedding() =>
        HfOr("model.embed_tokens.weight", "embedding");

    public string? Ln1Gamma(int layer) =>
        HfOr($"model.layers.{layer}.input_layernorm.weight", $"layer_{layer}/ln1_gamma");

    public string? Ln1Beta(int layer) => Get($"layer_{layer}/ln1_beta");

    public string? Ln2Gamma(int layer) =>
        HfOr($"model.layers.{layer}.post_attention_layernorm.weight", $"layer_{layer}/ln2_gamma");

    public string? Ln2Beta(int layer) => Get($"layer_{layer}/ln2_beta");

    public string? QNorm(int layer) =>
        HfOr($"model.layers.{layer}.self_attn.q_norm.weight", $"layer_{layer}/q_norm");

    public string? KNorm(int layer) =>
        HfOr($"model.layers.{layer}.self_attn.k_norm.weight", $"layer_{layer}/k_norm");

    public string? QKernel(int layer) =>
        HfOr($"model.layers.{layer}.self_attn.q_proj.weight", $"layer_{layer}/q_kernel");

    public string? KKernel(int layer) =>
        HfOr($"model.layers.{layer}.self_attn.k_proj.weight", $"layer_{layer}/k_kernel");

    public string? VKernel(int layer) =>
        HfOr($"model.layers.{layer}.self_attn.v_proj.weight", $"layer_{layer}/v_kernel");

    public string? QBias(int layer) =>
        HfOr($"model.layers.{layer}.self_attn.q_proj.bias", $"layer_{layer}/q_bias");

    public string? KBias(int layer) =>
        HfOr($"model.layers.{layer}.self_attn.k_proj.bias", $"layer_{layer}/k_bias");

    public string? VBias(int layer) =>
        HfOr($"model.layers.{layer}.self_attn.v_proj.bias", $"layer_{layer}/v_bias");

    public string? O_ProjKernel(int layer) =>
        HfOr($"model.layers.{layer}.self_attn.o_proj.weight", $"layer_{layer}/out_kernel")
        ?? Get($"layer_{layer}/attn_out_kernel");

    public string? OutKernel(int layer) => O_ProjKernel(layer);

    public string? GateKernel(int layer) =>
        HfOr($"model.layers.{layer}.mlp.gate_proj.weight", $"layer_{layer}/gate_kernel");

    public string? UpKernel(int layer) =>
        HfOr($"model.layers.{layer}.mlp.up_proj.weight", $"layer_{layer}/up_kernel");

    public string? DownKernel(int layer) =>
        HfOr($"model.layers.{layer}.mlp.down_proj.weight", $"layer_{layer}/down_kernel");

    public string? MoERouterKernel(int layer)
    {
        string hf = $"model.layers.{layer}.mlp.gate.weight";
        string denseGate = $"model.layers.{layer}.mlp.gate_proj.weight";
        if (UseHuggingFaceNames || IsQwen3Moe)
        {
            if (Map.TryGetValue(hf, out var phys)) return phys;
            // Qwen2 denso usa gate_proj, não o router MoE `mlp.gate`.
            if (Map.ContainsKey(denseGate) || HasDenseMlpTensors)
                return null;
            return hf;
        }
        return Get($"layer_{layer}/moe_router_kernel");
    }

    public string? ExpertGateKernel(int layer, int expertId) =>
        HfOr($"model.layers.{layer}.mlp.experts.{expertId}.gate_proj.weight",
             $"layer_{layer}/expert_{expertId}/gate_kernel");

    public string? ExpertUpKernel(int layer, int expertId) =>
        HfOr($"model.layers.{layer}.mlp.experts.{expertId}.up_proj.weight",
             $"layer_{layer}/expert_{expertId}/up_kernel");

    public string? ExpertDownKernel(int layer, int expertId) =>
        HfOr($"model.layers.{layer}.mlp.experts.{expertId}.down_proj.weight",
             $"layer_{layer}/expert_{expertId}/down_kernel");

    public string? FinalLnGamma() =>
        HfOr("model.norm.weight", "final_ln_gamma") ?? Get("final_norm_gamma");

    public string? FinalLnBeta() => Get("final_ln_beta") ?? Get("final_norm_beta");

    public string? LmHead() =>
        HfOr("lm_head.weight", "lm_head");

    /// <summary>
    /// Em modo HF: retorna o nome original (presente no Map ou sintetizado).
    /// Caso contrário: chave canônica do Map.
    /// </summary>
    private string? HfOr(string hfName, string canonical)
    {
        if (UseHuggingFaceNames || IsQwen3Moe)
        {
            if (Map.TryGetValue(hfName, out var phys)) return phys;
            // Nome físico = HF (import raw); getters sintetizam mesmo sem entrada no Map
            return hfName;
        }
        return Get(canonical);
    }

    public bool HasDenseMlpTensors =>
        Map.Keys.Any(k => k.Contains(".mlp.gate_proj.weight", StringComparison.Ordinal));

    public bool HasMoeExpertTensors =>
        Map.Keys.Any(k => k.Contains(".mlp.experts.", StringComparison.Ordinal));

    /// <summary>
    /// Corrige manifesto gravado como qwen3_moe sobre um Qwen2 denso (gate_proj, sem experts).
    /// </summary>
    public bool NormalizeArchitectureFromTensors()
    {
        if (Map.Comparer != StringComparer.Ordinal)
            Map = new Dictionary<string, string>(Map, StringComparer.Ordinal);

        bool dense = HasDenseMlpTensors;
        bool experts = HasMoeExpertTensors;
        bool router = Map.Keys.Any(k =>
            k.Contains(".mlp.gate.weight", StringComparison.Ordinal)
            && !k.Contains("gate_proj", StringComparison.Ordinal));

        if (!dense || experts || router)
            return false;

        bool changed = false;
        if (string.IsNullOrEmpty(Architecture)
            || Architecture.Contains("moe", StringComparison.OrdinalIgnoreCase))
        {
            Architecture = "qwen2";
            changed = true;
        }
        if (NumExperts != 0 || NumExpertsPerTok != 0)
        {
            NumExperts = 0;
            NumExpertsPerTok = 0;
            changed = true;
        }
        if (changed)
        {
            Console.WriteLine($"[Manifest] Tensores densos (mlp.gate_proj) — Architecture={Architecture}, experts=0.");
        }
        return changed;
    }

    // /// <summary>
    // /// Manifesto para ingestão RAW: tensores no DYSC com nomes HuggingFace originais.
    // /// </summary>
    // public static DyscTensorManifest BuildFromQwen3RawImport(
    //     dynamic cfg,
    //     IDictionary<string, string> hfNameIdentityMap)
    // {
    //     throw new NotImplementedException("Importing is not supported on Mobile.");
    // }
    //
    // /// <summary>Compat: alias do import raw.</summary>
    // public static DyscTensorManifest BuildFromQwen3Import(
    //     dynamic cfg,
    //     IDictionary<string, string> nameMap)
    //     => BuildFromQwen3RawImport(cfg, nameMap);

    public string? Get(string key) => Map.TryGetValue(key, out var v) ? v : null;

    // ─── Builder ──────────────────────────────────────────────────────────────

    /// <summary>
    /// Constrói o manifesto analisando os nomes reais dos tensores no DYSC.
    /// Aplica padrões de nomeação do Keras (Keras numera camadas globalmente).
    /// </summary>
    public static DyscTensorManifest Build(
        IEnumerable<string> nsfTensorNames,
        int numLayers, int hiddenSize, int numHeads,
        int intermediateSize, int vocabSize)
    {
        var names = nsfTensorNames.ToList();
        var m     = new DyscTensorManifest
        {
            NumLayers        = numLayers,
            HiddenSize       = hiddenSize,
            NumHeads         = numHeads,
            IntermediateSize = intermediateSize,
            VocabSize        = vocabSize
        };

        // Embedding
        var emb = names.FirstOrDefault(n => n.Contains("embedding", StringComparison.OrdinalIgnoreCase));
        if (emb != null) m.Map["embedding"] = emb;

        // Por camada: Keras numera os LNs globalmente, MHAs globalmente, Dense globalmente
        // LN global index: layer i → norm1 = 2i, norm2 = 2i+1
        // MHA global index: layer i → i
        // Dense global index: layer i → gate=3i, up=3i+1, down=3i+2
        // Final LN: global index = numLayers * 2
        // LM Head Dense: global index = numLayers * 3

        for (int layer = 0; layer < numLayers; layer++)
        {
            string ln1Seg  = KerasLnSeg(layer * 2);
            string ln2Seg  = KerasLnSeg(layer * 2 + 1);
            string mhaSeg  = KerasMhaSeg(layer);
            string gateSeg = KerasDenseSeg(layer * 3);
            string upSeg   = KerasDenseSeg(layer * 3 + 1);
            string downSeg = KerasDenseSeg(layer * 3 + 2);

            SetIfFound(m, $"layer_{layer}/ln1_gamma",  names, ln1Seg,  "gamma");
            SetIfFound(m, $"layer_{layer}/ln1_beta",   names, ln1Seg,  "beta");
            SetIfFound(m, $"layer_{layer}/ln2_gamma",  names, ln2Seg,  "gamma");
            SetIfFound(m, $"layer_{layer}/ln2_beta",   names, ln2Seg,  "beta");
            SetIfFound(m, $"layer_{layer}/q_kernel",   names, mhaSeg,  "query",            "kernel");
            SetIfFound(m, $"layer_{layer}/k_kernel",   names, mhaSeg,  "key",              "kernel");
            SetIfFound(m, $"layer_{layer}/v_kernel",   names, mhaSeg,  "value",            "kernel");
            SetIfFound(m, $"layer_{layer}/out_kernel", names, mhaSeg,  "attention_output", "kernel");
            SetIfFound(m, $"layer_{layer}/gate_kernel",names, gateSeg, "kernel");
            SetIfFound(m, $"layer_{layer}/up_kernel",  names, upSeg,   "kernel");
            SetIfFound(m, $"layer_{layer}/down_kernel",names, downSeg, "kernel");
        }

        string finalLnSeg = KerasLnSeg(numLayers * 2);
        SetIfFound(m, "final_ln_gamma", names, finalLnSeg, "gamma");
        SetIfFound(m, "final_ln_beta",  names, finalLnSeg, "beta");

        string lmHeadSeg = KerasDenseSeg(numLayers * 3);
        SetIfFound(m, "lm_head", names, lmHeadSeg, "kernel");

        int mapped   = m.Map.Count;
        int expected = 1 + numLayers * 11 + 3; // emb + 11 per layer + finalLN(2) + lmHead
        Console.WriteLine($"[Manifest] 🗺️  {mapped}/{expected} tensores mapeados semanticamente.");

        return m;
    }

    private static void SetIfFound(DyscTensorManifest m, string key, List<string> names, params string[] segments)
    {
        var found = names.FirstOrDefault(n =>
            segments.All(s => n.Contains(s, StringComparison.OrdinalIgnoreCase)));
        if (found != null) m.Map[key] = found;
    }

    // Keras global naming helpers
    private static string KerasLnSeg(int idx)    => idx == 0 ? "layer_normalization/" : $"layer_normalization_{idx}/";
    private static string KerasMhaSeg(int idx)   => idx == 0 ? "multi_head_attention/" : $"multi_head_attention_{idx}/";
    private static string KerasDenseSeg(int idx) => idx == 0 ? "dense/" : $"dense_{idx}/";

    // ─── Inicialização Direta Zero-RAM ────────────────────────────────────────

    /// <summary>
    /// Constrói a rede neural do zero diretamente no disco, alocando os blocos mmap
    /// e preenchendo-os com pesos aleatórios sem instanciar grafos ou arrays na RAM.
    /// </summary>
    public static DyscTensorManifest BuildAndInitializeDirectlyToDysc(
        DyscContainer nsf, int numLayers, int hiddenSize, int numHeads,
        int intermediateSize, int vocabSize)
    {
        Console.WriteLine("[Manifest] 🆕 Gerando tensores iniciais DIRETAMENTE nos blocos (Zero-RAM Cold Start)...");
        var m = new DyscTensorManifest
        {
            NumLayers = numLayers,
            HiddenSize = hiddenSize,
            NumHeads = numHeads,
            IntermediateSize = intermediateSize,
            VocabSize = vocabSize
        };

        object _mapLock = new();

        // FASE 4: Bloco Estocástico Replicável (Tiling) para saturar NVMe
        float[] noiseBuffer = new float[1024 * 1024]; // 4 MB de ruído branco
        float noiseScale = 0.02f;
        for (int i = 0; i < noiseBuffer.Length; i++)
        {
            noiseBuffer[i] = (Random.Shared.NextSingle() * 2f - 1f) * noiseScale;
        }

        void Allocate(string name, int[] shape, bool isGamma = false)
        {
            long size = 1L;
            foreach (var s in shape) size *= s;

            if (size > int.MaxValue)
                throw new OverflowException($"Tensor '{name}' tem {size} elementos (> 2^31). Reduza o tamanho do modelo.");

            // Aloca e mapeia direto pro disco (Zero RAM alloc)
            using var handle = nsf.AllocateTensor(name, (int)size, shape);
            var span = handle.MutableSpan;

            // Preenche matrizes em alta velocidade
            if (isGamma)
            {
                span.Fill(1f);
            }
            else
            {
                ReadOnlySpan<float> noiseSpan = noiseBuffer;
                int remaining = (int)size;
                int offset = 0;
                while (remaining > 0)
                {
                    int toCopy = Math.Min(remaining, noiseSpan.Length);
                    noiseSpan.Slice(0, toCopy).CopyTo(span.Slice(offset, toCopy));
                    offset += toCopy;
                    remaining -= toCopy;
                }
            }
            
            lock (_mapLock)
            {
                m.Map[name] = name; // Em modo direto, o nome físico é igual ao nome semântico
            }
        }

        Console.WriteLine($"[Manifest] ⏳ Alocando embedding ({vocabSize}×{hiddenSize} = {(long)vocabSize*hiddenSize*4/1024/1024} MB)... (pode levar 1-2 min em SSD SATA)");
        Allocate("embedding", new[] { vocabSize, hiddenSize });
        int completedLayers = 0;

        Parallel.For(0, numLayers, new ParallelOptions { MaxDegreeOfParallelism = Math.Min(2, Environment.ProcessorCount) }, i =>
        {
            Allocate($"layer_{i}/ln1_gamma", new[] { hiddenSize }, isGamma: true);
            Allocate($"layer_{i}/ln1_beta", new[] { hiddenSize });
            Allocate($"layer_{i}/ln2_gamma", new[] { hiddenSize }, isGamma: true);
            Allocate($"layer_{i}/ln2_beta", new[] { hiddenSize });

            Allocate($"layer_{i}/q_kernel", new[] { hiddenSize, hiddenSize });
            Allocate($"layer_{i}/k_kernel", new[] { hiddenSize, hiddenSize });
            Allocate($"layer_{i}/v_kernel", new[] { hiddenSize, hiddenSize });
            Allocate($"layer_{i}/out_kernel", new[] { hiddenSize, hiddenSize });

            Allocate($"layer_{i}/gate_kernel", new[] { hiddenSize, intermediateSize });
            Allocate($"layer_{i}/up_kernel", new[] { hiddenSize, intermediateSize });
            Allocate($"layer_{i}/down_kernel", new[] { intermediateSize, hiddenSize });

            int currentCompleted = Interlocked.Increment(ref completedLayers);
            double percent = (double)currentCompleted / numLayers * 100.0;
            Console.Write($"\r[Manifest] ⏳ Gerando tensores (Multi-Thread): {percent:F1}% concluído...     ");
            Console.Out.Flush();
        });

        Allocate("final_ln_gamma", new[] { hiddenSize }, isGamma: true);
        Allocate("final_ln_beta", new[] { hiddenSize });
        Allocate("lm_head", new[] { hiddenSize, vocabSize });

        Console.WriteLine($"[Manifest] ✅ Inicialização Zero-RAM concluída. {m.Map.Count} tensores gerados nativamente.");
        return m;
    }

    /// <summary>
    /// Constrói a rede neural SSM do zero diretamente no disco (30B Parâmetros).
    /// </summary>
    public static DyscTensorManifest BuildAndInitializeSSMDirectlyToDysc(
        DyscContainer nsf, int numLayers, int hiddenSize, int stateSize, 
        int expandFactor, int dConv, int vocabSize, int numHeads)
    {
        Console.WriteLine($"[Manifest] 🆕 Gerando tensores iniciais SSM+Attention DIRETAMENTE nos blocos (Zero-RAM Cold Start)... Heads={numHeads}");
        var m = new DyscTensorManifest
        {
            NumLayers = numLayers,
            HiddenSize = hiddenSize,
            NumHeads = numHeads,
            StateSize = stateSize,
            ExpandFactor = expandFactor,
            DConv = dConv,
            VocabSize = vocabSize
        };

        object _mapLock = new();

        // FASE 4: Bloco Estocástico Replicável (Tiling) para saturar NVMe
        float[] noiseBuffer = new float[1024 * 1024]; // 4 MB de ruído branco
        float noiseScale = 0.02f;
        for (int i = 0; i < noiseBuffer.Length; i++)
        {
            noiseBuffer[i] = (Random.Shared.NextSingle() * 2f - 1f) * noiseScale;
        }

        void Allocate(string name, int[] shape, bool isGamma = false)
        {
            long size = 1L;
            foreach (var s in shape) size *= s;

            if (size > int.MaxValue)
                throw new OverflowException($"Tensor '{name}' tem {size} elementos (> 2^31). Reduza o tamanho do modelo.");

            // Aloca e mapeia direto pro disco (Zero RAM alloc)
            using var handle = nsf.AllocateTensor(name, (int)size, shape);
            var span = handle.MutableSpan;

            // Preenche matrizes em alta velocidade
            if (isGamma)
            {
                span.Fill(1f);
            }
            else
            {
                ReadOnlySpan<float> noiseSpan = noiseBuffer;
                int remaining = (int)size;
                int offset = 0;
                while (remaining > 0)
                {
                    int toCopy = Math.Min(remaining, noiseSpan.Length);
                    noiseSpan.Slice(0, toCopy).CopyTo(span.Slice(offset, toCopy));
                    offset += toCopy;
                    remaining -= toCopy;
                }
            }
            
            lock (_mapLock)
            {
                m.Map[name] = name;
            }
        }

        Console.WriteLine($"[Manifest] ⏳ Alocando embedding SSM ({vocabSize}×{hiddenSize} = {(long)vocabSize*hiddenSize*4/1024/1024} MB)... (pode levar 1-2 min em SSD SATA)");
        Allocate("embedding", new[] { vocabSize, hiddenSize });

        int innerDim = hiddenSize * expandFactor;
        int dtRank = Math.Max(hiddenSize / 16, 1);
        int completedLayers = 0;

        Parallel.For(0, numLayers, new ParallelOptions { MaxDegreeOfParallelism = Math.Min(2, Environment.ProcessorCount) }, i =>
        {
            // 1. Attention (Executado antes do SSM no Forward Pass)
            // Alocá-los primeiro elimina a necessidade de seek do disco físico
            if (numHeads > 0)
            {
                Allocate($"layer_{i}/attn_norm_gamma", new[] { hiddenSize }, isGamma: true);
                Allocate($"layer_{i}/attn_norm_beta", new[] { hiddenSize });
                Allocate($"layer_{i}/q_kernel", new[] { hiddenSize, hiddenSize });
                Allocate($"layer_{i}/k_kernel", new[] { hiddenSize, hiddenSize });
                Allocate($"layer_{i}/v_kernel", new[] { hiddenSize, hiddenSize });
                Allocate($"layer_{i}/attn_out_kernel", new[] { hiddenSize, hiddenSize });
            }

            // 2. State Space Model (SSM / FFN)
            Allocate($"layer_{i}/norm_gamma", new[] { hiddenSize }, isGamma: true);
            Allocate($"layer_{i}/norm_beta", new[] { hiddenSize });
            
            Allocate($"layer_{i}/in_proj_kernel", new[] { hiddenSize, innerDim * 2 });
            Allocate($"layer_{i}/conv1d_kernel", new[] { dConv, innerDim });
            Allocate($"layer_{i}/conv1d_bias", new[] { innerDim });
            
            Allocate($"layer_{i}/x_proj_kernel", new[] { innerDim, dtRank + stateSize * 2 });
            Allocate($"layer_{i}/dt_proj_kernel", new[] { dtRank, innerDim });
            Allocate($"layer_{i}/dt_proj_bias", new[] { innerDim });
            
            Allocate($"layer_{i}/A_log", new[] { innerDim, stateSize });
            Allocate($"layer_{i}/D", new[] { innerDim }, isGamma: true); // Initialize to 1
            
            Allocate($"layer_{i}/out_proj_kernel", new[] { innerDim, hiddenSize });

            int currentCompleted = Interlocked.Increment(ref completedLayers);
            double percent = (double)currentCompleted / numLayers * 100.0;
            int barWidth = 50;
            int progressChars = (int)(percent / 100.0 * barWidth);
            string pString = $"{percent:F3}%";
            
            // Build visual bar
            int pLen = pString.Length;
            int leftPad = (barWidth - pLen) / 2;
            int rightPad = barWidth - pLen - leftPad;

            string leftBar = new string('=', Math.Max(0, Math.Min(leftPad, progressChars)));
            string leftSpace = new string(' ', Math.Max(0, leftPad - leftBar.Length));
            string rightBar = new string('=', Math.Max(0, progressChars - leftPad));
            string rightSpace = new string(' ', Math.Max(0, rightPad - rightBar.Length));
            
            // Combine with brackets
            string visualBar = $"[{leftBar}{leftSpace}{pString}{rightBar}{rightSpace}]";
            
            Console.Write($"\r[Manifest] ⏳ Gerando tensores (Multi-Thread): {visualBar}");
        });
        
        string fullBar = new string('=', 50 / 2 - 4) + "100.000%" + new string('=', 50 / 2 - 4);
        Console.Write($"\r[Manifest] ⏳ Gerando tensores: [{fullBar}]\n");

        Allocate("final_norm_gamma", new[] { hiddenSize }, isGamma: true);
        Allocate("final_norm_beta", new[] { hiddenSize });
        Allocate("lm_head", new[] { hiddenSize, vocabSize });

        Console.WriteLine($"[Manifest] ✅ Inicialização SSM Zero-RAM concluída. {m.Map.Count} tensores gerados nativamente no arquivo DYSC.");
        return m;
    }

    // ─── Persistência ─────────────────────────────────────────────────────────

    public void Save(string path)
    {
        var options = new JsonSerializerOptions { WriteIndented = true };
        string jsonString = JsonSerializer.Serialize(this, options);
        File.WriteAllText(path, jsonString);
        Console.WriteLine($"[Manifest] 💾 Manifesto (settings.ai) salvo: {path}");
    }

    public static DyscTensorManifest? Load(string path)
    {
        if (!File.Exists(path)) return null;

        // Tentativa de carregar via JSON primeiro
        try
        {
            string jsonString = File.ReadAllText(path);
            var manifest = JsonSerializer.Deserialize<DyscTensorManifest>(jsonString);
            if (manifest != null)
            {
                Console.WriteLine($"[Manifest] 📂 Manifesto carregado via JSON ({manifest.Map.Count} entradas).");
                if (manifest.NormalizeArchitectureFromTensors())
                    manifest.Save(path);
                return manifest;
            }
        }
        catch (JsonException)
        {
            Console.WriteLine("[Manifest] 📜 Formato JSON falhou. Tentando carregar formato legado (linha por linha)...");
        }

        // Fallback para o formato legado
        try
        {
            var m = new DyscTensorManifest();
            bool readingMappings = false;
            foreach (var line in File.ReadLines(path))
            {
                var trimmed = line.Trim();
                if (string.IsNullOrEmpty(trimmed) || trimmed.StartsWith("#")) continue;

                if (trimmed == "[Mappings]")
                {
                    readingMappings = true;
                    continue;
                }

                var parts = trimmed.Split('=', 2);
                if (parts.Length != 2) continue;
                
                string key = parts[0].Trim();
                string val = parts[1].Trim();

                if (!readingMappings)
                {
                    if (key == "NumLayers") m.NumLayers = int.Parse(val);
                    else if (key == "HiddenSize") m.HiddenSize = int.Parse(val);
                    else if (key == "NumHeads") m.NumHeads = int.Parse(val);
                    else if (key == "IntermediateSize") m.IntermediateSize = int.Parse(val);
                    else if (key == "VocabSize") m.VocabSize = int.Parse(val);
                    else if (key == "StateSize") m.StateSize = int.Parse(val);
                    else if (key == "ExpandFactor") m.ExpandFactor = int.Parse(val);
                    else if (key == "DConv") m.DConv = int.Parse(val);
                }
                else
                {
                    m.Map[key] = val;
                }
            }
            Console.WriteLine($"[Manifest] 📂 Manifesto legado carregado com sucesso ({m.Map.Count} entradas).");
            return m;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Manifest] ⚠️ Falha ao carregar manifesto em ambos os formatos (JSON e legado): {ex.Message}");
            return null;
        }
    }
}
