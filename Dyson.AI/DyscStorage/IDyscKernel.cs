using System;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// API de Comunicação Isolada (Syscalls) do Kernel DYSC.
    /// Nenhuma aplicação externa acessa os tensores diretamente.
    /// Todo o gerenciamento de Hardware, Memória, e Treinamento ocorre por trás desta abstração.
    /// </summary>
    public interface IDyscKernel
    {
        // ─── Syscalls de Inferência ──────────────────────────────────────────

        /// <summary>
        /// Syscall para Geração Contínua de Tokens.
        /// Abstrai completamente a propagação (forward pass) e streaming.
        /// </summary>
        /// <param name="prompt">O prompt ou contexto de entrada.</param>
        /// <returns>Retorna a geração contínua (streaming tokenization).</returns>
        IAsyncEnumerable<string> GenerateStream(string prompt, System.Threading.CancellationToken cancellationToken = default);

        /// <summary>
        /// Syscall simplificada para geração completa de uma só vez.
        /// </summary>
        string Generate(string prompt);

        // ─── Syscalls de Conhecimento e Treinamento ──────────────────────────

        /// <summary>
        /// Funde um contexto externo (RAG) à "camada 0" da inferência.
        /// O Kernel fará o fusionamento das embeddings otimizado no disco.
        /// </summary>
        void FuseKnowledge(string[] externalContexts);

        /// <summary>
        /// Syscall de Treinamento/Fine-tuning in-place.
        /// Retropropaga o erro dado os targets (respostas ideais) para a entrada.
        /// O Kernel atualiza os pesos no disco via mmap sem alocação extra de RAM,
        /// e pode expandir dinamicamente a rede para evitar esquecimento catastrófico.
        /// </summary>
        /// <param name="inputs">Tokens ou string de entrada.</param>
        /// <param name="targets">Tokens esperados para o cálculo do Loss Interno.</param>
        void Train(string[] inputs, string[] targets);

        // ─── Syscalls de Ferramentas / Skills ────────────────────────────────

        /// <summary>
        /// Injeta um resultado de uma ferramenta (Skill) acionada externamente,
        /// permitindo ao Kernel retomar a propagação suspensa.
        /// </summary>
        void InjectSyscallResult(string skillName, string rawResult);

        // ─── Eventos de Interrupção (Traps) ──────────────────────────────────

        /// <summary>
        /// Disparado pelo Kernel quando a rede neural prever a intenção de 
        /// utilizar uma ferramenta externa (acesso à rede, scripts, etc.).
        /// O nó hospedeiro escuta isso, executa a ação, e devolve usando InjectSyscallResult.
        /// </summary>
        event Action<string, string> OnKernelTrap; // (SkillName, Arguments)
    }
}
