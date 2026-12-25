using System;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// Sistema de Write-Ahead Logging (WAL) e Crash Recovery do DYSC.
    /// Funciona fazendo backup dos tensores originais antes de atualizações in-place
    /// do otimizador (Adam). Caso haja queda de energia (Crash), ele detecta a intenção
    /// pendente via SuperBlock e restaura os blocos intactos.
    /// </summary>
    public sealed class DyscJournal
    {
        private readonly DyscContainer _nsf;
        private const string JournalName = "__journal__";

        public DyscJournal(DyscContainer nsf)
        {
            _nsf = nsf ?? throw new ArgumentNullException(nameof(nsf));
        }

        /// <summary>
        /// Inicia uma transação fazendo backup dos valores originais para o journal.
        /// Após salvar fisicamente no NVD, registra a intenção no SuperBlock.
        /// </summary>
        public void BeginTransaction(string weightName, string m1Name, string m2Name)
        {
            if (!_nsf.TryGetMeta(weightName, out var entry, out _)) return;
            int n = entry.TotalFloats;

            // Aloca ou reaproveita o tensor de journal
            int totalJournalFloats = n * 3;
            if (!_nsf.Contains(JournalName))
            {
                _nsf.AllocateTensor(JournalName, new[] { totalJournalFloats }, totalJournalFloats);
            }
            else if (_nsf.GetTensorBlockIds(JournalName).Length * (_nsf.BlockSizeBytes / sizeof(float)) < totalJournalFloats)
            {
                _nsf.DeleteTensor(JournalName);
                _nsf.AllocateTensor(JournalName, new[] { totalJournalFloats }, totalJournalFloats);
            }

            // Backup rápido via mmap (O(N) sem alocar arrays gerenciados pesados na RAM)
            using var jHandle = _nsf.GetWeightHandle(JournalName);
            using var wHandle = _nsf.GetWeightHandle(weightName);
            using var m1Handle = _nsf.GetWeightHandle(m1Name);
            using var m2Handle = _nsf.GetWeightHandle(m2Name);

            var jSpan = jHandle.MutableSpan;
            wHandle.Span.CopyTo(jSpan.Slice(0, n));
            m1Handle.Span.CopyTo(jSpan.Slice(n, n));
            m2Handle.Span.CopyTo(jSpan.Slice(2 * n, n));

            // Flush físico imediato do journal para garantir o WAL no disco
            _nsf.MappedDevice.FlushPages(_nsf.GetTensorBlockIds(JournalName));

            // Registra a intenção atômica
            _nsf.SetJournalPending(weightName);
        }

        /// <summary>
        /// Finaliza a transação apagando a intenção no SuperBlock.
        /// Chamado APÓS o Flush dos dados reais ser consolidado.
        /// </summary>
        public void CommitTransaction()
        {
            _nsf.ClearJournalPending();
        }

        /// <summary>
        /// Verifica o SuperBlock. Se houver transação pendente, houve Crash.
        /// Restaura fisicamente os blocos a partir do Journal, anulando a corrupção parcial.
        /// </summary>
        public void RecoverIfPending()
        {
            if (_nsf.IsJournalPending(out string weightName))
            {
                Console.WriteLine($"[DYSC] ⚠️ CRASH DETECTADO: Transação inacabada em '{weightName}'.");
                Console.WriteLine($"[DYSC] 🔄 Restaurando blocos a partir do Undo Log (Journal)...");

                string m1Name = "adam_m1_" + weightName;
                string m2Name = "adam_m2_" + weightName;

                if (!_nsf.TryGetMeta(weightName, out var entry, out _))
                {
                    Console.WriteLine("[DYSC] ❌ Falha na restauração: tensor base sumiu.");
                    _nsf.ClearJournalPending();
                    return;
                }

                int n = entry.TotalFloats;
                
                using var jHandle = _nsf.GetWeightHandle(JournalName);
                using var wHandle = _nsf.GetWeightHandle(weightName);
                using var m1Handle = _nsf.GetWeightHandle(m1Name);
                using var m2Handle = _nsf.GetWeightHandle(m2Name);

                var jSpan = jHandle.Span;
                jSpan.Slice(0, n).CopyTo(wHandle.MutableSpan);
                jSpan.Slice(n, n).CopyTo(m1Handle.MutableSpan);
                jSpan.Slice(2 * n, n).CopyTo(m2Handle.MutableSpan);

                // Flush para garantir restauração efetiva
                _nsf.MappedDevice.FlushPages(_nsf.GetTensorBlockIds(weightName));
                _nsf.MappedDevice.FlushPages(_nsf.GetTensorBlockIds(m1Name));
                _nsf.MappedDevice.FlushPages(_nsf.GetTensorBlockIds(m2Name));

                // Restauração completa
                _nsf.ClearJournalPending();
                Console.WriteLine($"[DYSC] ✅ Crash Recovery concluído com sucesso. Modelo restaurado ao estado pré-crash.");
            }
        }
    }
}
