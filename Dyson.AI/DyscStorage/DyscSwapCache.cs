using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Pré-aquecimento linear no espaço <c>.cache/swap</c> do disco virtual.
///
/// Em cada boot: limpa o cache da sessão anterior, copia atenção + MLP de
/// todas as camadas (e embed / lm_head) para uma faixa contígua, remapeia o
/// manifesto, liberta as páginas das cópias originais e faz page-in bloqueante
/// do dest. MADV_WILLNEED sozinho é assíncrono — sem PrefaultResident o
/// primeiro prefill ainda relê o disco. A REST API só abre depois disto.
/// </summary>
public sealed class DyscSwapCache
{
    public const string Prefix = ".cache/swap/";
    public const string WeightPrefix = Prefix + "w/";

    private readonly DyscContainer _nsf;
    private readonly DyscTensorManifest _manifest;

    public DyscSwapCache(DyscContainer nsf, DyscTensorManifest manifest)
    {
        _nsf = nsf ?? throw new ArgumentNullException(nameof(nsf));
        _manifest = manifest ?? throw new ArgumentNullException(nameof(manifest));
    }

    private int[]? _packedIds;

    public static string PackedName(string original) => WeightPrefix + original;

    /// <summary>
    /// Limpa <c>.cache/swap</c> (e leftovers kv/mcp), reconstrói o bitmap,
    /// grava o cache sequencial e aponta o manifesto para ele.
    /// </summary>
    public async Task ResetAndWarmupAsync(IProgress<double>? progress = null)
    {
        var sw = Stopwatch.StartNew();
        Console.WriteLine("[DyscSwapCache] 🧹 A limpar .cache da sessão anterior...");
        _nsf.PurgeTensorsWithPrefix(Prefix);
        _nsf.PurgeTensorsWithPrefix(".cache/kv/");
        _nsf.PurgeTensorsWithPrefix(".cache/mcp/");
        _nsf.RebuildBitmapFromLiveTensors();
        _nsf.RewindBlockIdPool();

        var sources = CollectInferenceTensors();
        if (sources.Count == 0)
        {
            Console.WriteLine("[DyscSwapCache] ⚠️ Nenhum tensor de inferência para aquecer.");
            return;
        }

        int blockSize = _nsf.BlockSizeBytes;
        long totalBytes = 0;
        var plan = new List<(string Orig, DyscTensorEntry Meta, int[] SrcIds, int Blocks, int Bytes)>(sources.Count);
        foreach (var name in sources)
        {
            if (!_nsf.TryGetMeta(name, out var meta, out var srcIds))
                continue;
            int bytes = meta.TotalFloats * DyscContainer.BytesPerElement(meta.DataType);
            int blocks = Math.Max(1, (int)Math.Ceiling(bytes / (double)blockSize));
            if (srcIds.Length != blocks)
                blocks = srcIds.Length;
            totalBytes += bytes;
            plan.Add((name, meta, srcIds, blocks, bytes));
        }

        int totalBlocks = 0;
        foreach (var p in plan) totalBlocks += p.Blocks;

        bool alreadyLinear = plan.Count > 0 && plan.TrueForAll(p => IsContiguous(p.SrcIds));
        if (alreadyLinear)
        {
            var reuse = new List<int>(totalBlocks);
            foreach (var p in plan)
            {
                reuse.AddRange(p.SrcIds);
                _manifest.Map[p.Orig] = p.Orig;
            }

            Console.WriteLine($"[DyscSwapCache] Cache residual da sessão anterior ainda linear " +
                              $"({plan.Count} tensores, {DyscConfig.FormatSize(totalBytes)}) — a reutilizar, sem recópia.");
            FinishWarmup(reuse.ToArray(), plan.Count, totalBytes, blockSize, sw);
            return;
        }

        int freeBlocks = _nsf.GetStats().FreeBlocks;
        if (freeBlocks < totalBlocks)
        {
            Console.WriteLine($"[DyscSwapCache] Cache de dados insuficiente ({freeBlocks} livres, precisa {totalBlocks}) — " +
                              "o disco virtual vai expandir automaticamente.");
        }

        Console.WriteLine($"[DyscSwapCache] 🔥 Pré-aquecimento: {plan.Count} tensores | " +
                          $"{DyscConfig.FormatSize(totalBytes)} → {totalBlocks} blocos " +
                          $"(o disco expande sozinho se o cache linear se esgotar).");

        int remainingBlocks = totalBlocks;
        try
        {
            _nsf.EnsureContiguousCapacity(remainingBlocks);
        }
        catch (InvalidOperationException ex)
        {
            Console.WriteLine($"[DyscSwapCache] Sem faixa única de {remainingBlocks} blocos ({ex.Message}) — " +
                              "a expandir o disco por faixa até o pré-aquecimento caber.");
        }

        var packedAll = new List<int>(totalBlocks);
        int packedCount = 0;
        var groups = GroupForWarmup(plan);
        int totalGroups = groups.Count;
        int groupIndex = 0;

        foreach (var group in groups)
        {
            groupIndex++;
            progress?.Report((double)groupIndex / totalGroups);
            await Task.Yield();

            int groupBlocks = 0;
            foreach (var p in group) groupBlocks += p.Blocks;
            if (groupBlocks <= 0) continue;

            string label = group[0].Orig;
            if (group.Count > 1)
                label = $"{group[0].Orig} … +{group.Count - 1}";
            Console.WriteLine($"[DyscSwapCache]   faixa {label} ({groupBlocks} blocos, restam {remainingBlocks} no pré-aquecimento)");

            int[] packed = AllocateWarmupBlocks(groupBlocks, remainingBlocks);
            packedAll.AddRange(packed);
            remainingBlocks -= groupBlocks;

            int cursor = 0;
            foreach (var p in group)
            {
                var slice = new int[p.Blocks];
                Array.Copy(packed, cursor, slice, 0, p.Blocks);
                cursor += p.Blocks;

                _nsf.CopyTensorBytes(p.Orig, slice);
                string dest = PackedName(p.Orig);
                _nsf.RegisterTensor(dest, slice, p.Meta.TotalFloats, p.Meta.GetShape(),
                    p.Meta.DataType, p.Meta.QuantizationScale);
                _manifest.Map[p.Orig] = dest;
                _nsf.RetargetTensorBlocks(p.Orig, slice);
                packedCount++;
                _nsf.MappedDevice.ReleasePages(p.SrcIds);
                if (!SameBlocks(p.SrcIds, slice))
                    _nsf.ReleaseDataBlocks(p.SrcIds);
            }
        }

        bool sequential = packedAll.Count > 1 && packedAll[packedAll.Count - 1] == packedAll[0] + packedAll.Count - 1;
        Console.WriteLine(sequential
            ? $"[DyscSwapCache] Faixa linear blocos {packedAll[0]}..{packedAll[packedAll.Count - 1]}."
            : "[DyscSwapCache] Faixas por camada gravadas (expansão pode ter aberto novos segmentos no fim do disco).");

        _nsf.RebuildBitmapFromLiveTensors();
        _nsf.RewindBlockIdPool();
        FinishWarmup(packedAll.ToArray(), packedCount, totalBytes, blockSize, sw);
    }

    private void FinishWarmup(int[] packedIds, int packedCount, long totalBytes, int blockSize, Stopwatch sw)
    {
        _manifest.UseHuggingFaceNames = true;
        _packedIds = packedIds;
        _nsf.MappedDevice.PinGeneration();

        var prefaultSw = Stopwatch.StartNew();
        Console.WriteLine("[DyscSwapCache] 📥 Page-in bloqueante da faixa aquecida (o primeiro pedido não deve reler o disco)...");
        bool populate = _nsf.MappedDevice.PrefaultResident(packedIds);
        _nsf.MappedDevice.MarkWorkingSetStable(packedIds);
        prefaultSw.Stop();
        string rss = TryReadVmRss();
        string res = FormatResidency(_nsf.MappedDevice.MeasureResidency(packedIds));
        Console.WriteLine($"[DyscSwapCache] Page-in {(populate ? "MADV_POPULATE_READ" : "touch 4KiB")} " +
                          $"{DyscConfig.FormatSize((long)packedIds.Length * blockSize)} em {prefaultSw.ElapsedMilliseconds} ms" +
                          $" | {res}" +
                          (string.IsNullOrEmpty(rss) ? "." : $" | {rss}"));

        sw.Stop();
        Console.WriteLine($"[DyscSwapCache] ✅ Cache linear residente ({packedCount} tensores, " +
                          $"{DyscConfig.FormatSize(totalBytes)}, {sw.ElapsedMilliseconds} ms). " +
                          "Mapa do kernel em RAM + faixa pinada — decode não relê o índice no USB.");
    }

    /// <summary>
    /// Aloca a faixa corrente e, se o cache linear se esgotar, expande o disco
    /// até haver espaço para o que ainda falta inserir no pré-aquecimento.
    /// </summary>
    private int[] AllocateWarmupBlocks(int groupBlocks, int remainingBlocks)
    {
        int need = Math.Max(groupBlocks, remainingBlocks);
        const int maxAttempts = 32;
        InvalidOperationException? last = null;
        for (int attempt = 1; attempt <= maxAttempts; attempt++)
        {
            try
            {
                _nsf.EnsureCapacityForBlocks(need);
                _nsf.EnsureContiguousCapacity(groupBlocks);
                return _nsf.AllocateDataBlocks(groupBlocks, preferContiguous: true);
            }
            catch (InvalidOperationException ex)
            {
                last = ex;
                Console.WriteLine($"[DyscSwapCache] Cache esgotado ({groupBlocks} blocos nesta faixa, " +
                                  $"faltam {remainingBlocks} no pré-aquecimento) — expansão {attempt}/{maxAttempts}...");
                _nsf.EnsureCapacityForBlocks(need);
            }
        }

        throw last ?? new InvalidOperationException(
            $"DYSC não alocou {groupBlocks} blocos com {remainingBlocks} ainda por aquecer.");
    }

    private static bool SameBlocks(int[] a, int[] b)
    {
        if (ReferenceEquals(a, b)) return true;
        if (a == null || b == null || a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    private static bool IsContiguous(int[] ids)
    {
        if (ids == null || ids.Length <= 1) return ids is { Length: > 0 };
        int first = ids[0];
        for (int i = 1; i < ids.Length; i++)
        {
            if (ids[i] != first + i)
                return false;
        }
        return true;
    }

    /// <summary>
    /// Revalida residência após o motor de inferência arrancar (alocações podem
    /// ter envelhecido o cache). Re-page-in só se tiver caído abaixo de 95%.
    /// </summary>
    public void KeepResident()
    {
        if (_packedIds == null || _packedIds.Length == 0) return;
        double frac = _nsf.MappedDevice.MeasureResidency(_packedIds);
        string rss = TryReadVmRss();
        if (frac >= 0 && frac < 0.95)
        {
            Console.WriteLine($"[DyscSwapCache] ⚠️ Residência {FormatResidency(frac)} após init do motor — a repor page-in...");
            var sw = Stopwatch.StartNew();
            _nsf.MappedDevice.PrefaultResident(_packedIds);
            _nsf.MappedDevice.MarkWorkingSetStable(_packedIds);
            sw.Stop();
            frac = _nsf.MappedDevice.MeasureResidency(_packedIds);
            rss = TryReadVmRss();
            Console.WriteLine($"[DyscSwapCache] Page-in de reposição {sw.ElapsedMilliseconds} ms | {FormatResidency(frac)}" +
                              (string.IsNullOrEmpty(rss) ? "." : $" | {rss}"));
            return;
        }
        _nsf.MappedDevice.MarkWorkingSetStable(_packedIds);
        Console.WriteLine($"[DyscSwapCache] Residência após init do motor: {FormatResidency(frac)}" +
                          (string.IsNullOrEmpty(rss) ? "." : $" | {rss}"));
    }

    private static string FormatResidency(double frac)
        => frac < 0 ? "mincore n/d" : $"residente {frac * 100:0.0}%";

    private List<string> CollectInferenceTensors()
    {
        var names = new List<string>();
        var seen = new HashSet<string>(StringComparer.Ordinal);

        void Add(string? name)
        {
            if (string.IsNullOrEmpty(name)) return;
            if (name.StartsWith(".cache/", StringComparison.Ordinal)) return;
            if (!seen.Add(name)) return;
            if (_nsf.Contains(name))
                names.Add(name);
        }

        Add(_manifest.Embedding());

        int layers = Math.Max(0, _manifest.NumLayers);
        for (int layer = 0; layer < layers; layer++)
        {
            Add(_manifest.Ln1Gamma(layer));
            Add(_manifest.Ln1Beta(layer));
            Add(_manifest.QKernel(layer));
            Add(_manifest.QBias(layer));
            Add(_manifest.KKernel(layer));
            Add(_manifest.KBias(layer));
            Add(_manifest.VKernel(layer));
            Add(_manifest.VBias(layer));
            Add(_manifest.QNorm(layer));
            Add(_manifest.KNorm(layer));
            Add(_manifest.O_ProjKernel(layer));
            Add(_manifest.Ln2Gamma(layer));
            Add(_manifest.Ln2Beta(layer));
            Add(_manifest.GateKernel(layer));
            Add(_manifest.UpKernel(layer));
            Add(_manifest.DownKernel(layer));
            Add(_manifest.MoERouterKernel(layer));

            if (_manifest.HasMoeExpertTensors && _manifest.NumExperts > 0)
            {
                for (int e = 0; e < _manifest.NumExperts; e++)
                {
                    Add(_manifest.ExpertGateKernel(layer, e));
                    Add(_manifest.ExpertUpKernel(layer, e));
                    Add(_manifest.ExpertDownKernel(layer, e));
                }
            }
        }

        Add(_manifest.FinalLnGamma());
        Add(_manifest.FinalLnBeta());
        Add(_manifest.LmHead());

        foreach (var name in _nsf.ListTensors())
            Add(name);

        return names;
    }

    private static List<List<(string Orig, DyscTensorEntry Meta, int[] SrcIds, int Blocks, int Bytes)>> GroupForWarmup(
        List<(string Orig, DyscTensorEntry Meta, int[] SrcIds, int Blocks, int Bytes)> plan)
    {
        var embed = new List<(string Orig, DyscTensorEntry Meta, int[] SrcIds, int Blocks, int Bytes)>();
        var byLayer = new SortedDictionary<int, List<(string Orig, DyscTensorEntry Meta, int[] SrcIds, int Blocks, int Bytes)>>();
        var tail = new List<(string Orig, DyscTensorEntry Meta, int[] SrcIds, int Blocks, int Bytes)>();

        foreach (var p in plan)
        {
            int layer = TryParseLayerIndex(p.Orig);
            if (p.Orig.Contains("embed", StringComparison.OrdinalIgnoreCase))
                embed.Add(p);
            else if (layer >= 0)
            {
                if (!byLayer.TryGetValue(layer, out var g))
                {
                    g = new List<(string Orig, DyscTensorEntry Meta, int[] SrcIds, int Blocks, int Bytes)>();
                    byLayer[layer] = g;
                }
                g.Add(p);
            }
            else
                tail.Add(p);
        }

        var groups = new List<List<(string Orig, DyscTensorEntry Meta, int[] SrcIds, int Blocks, int Bytes)>>();
        if (embed.Count > 0) groups.Add(embed);
        foreach (var g in byLayer.Values)
            groups.Add(g);
        if (tail.Count > 0) groups.Add(tail);
        return groups;
    }

    private static int TryParseLayerIndex(string name)
    {
        foreach (var marker in new[] { "model.layers.", "layer_" })
        {
            int i = name.IndexOf(marker, StringComparison.Ordinal);
            if (i < 0) continue;
            i += marker.Length;
            int j = i;
            while (j < name.Length && char.IsDigit(name[j])) j++;
            if (j > i && int.TryParse(name.AsSpan(i, j - i), out int n))
                return n;
        }
        return -1;
    }

    private static string TryReadVmRss()
    {
        try
        {
            string rss = "";
            string swap = "";
            foreach (var line in File.ReadLines("/proc/self/status"))
            {
                if (line.StartsWith("VmRSS:", StringComparison.Ordinal))
                    rss = line.Trim();
                else if (line.StartsWith("VmSwap:", StringComparison.Ordinal))
                    swap = line.Trim();
            }
            if (rss.Length == 0) return swap;
            if (swap.Length == 0) return rss;
            return rss + " | " + swap;
        }
        catch
        {
            // não-Linux ou /proc indisponível
        }
        return "";
    }
}
