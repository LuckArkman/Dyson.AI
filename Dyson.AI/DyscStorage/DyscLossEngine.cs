using System;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// Motor de Cálculo de Função de Perda (Loss Engine) do Kernel DYSC.
    /// Abstrai a matemática de avaliação de erro mantendo-a dentro da unidade virtual.
    /// O processo hospedeiro fornece apenas os "Alvos" (Target Tokens), e o Kernel
    /// calcula o erro (Loss) e gera o gradiente inicial para o Autograd Engine.
    /// </summary>
    public sealed class DyscLossEngine
    {
        public DyscLossEngine()
        {
        }

        /// <summary>
        /// Calcula a Cross-Entropy Loss para os logits previstos contra os tokens alvo (Ground Truth).
        /// Retorna a Perda Escalar e preenche in-place o buffer de gradientes (dLogits)
        /// que será engolido de trás pra frente pelo AutogradEngine.
        /// </summary>
        /// <param name="logits">Buffer Lógico contendo as previsões não-normalizadas (VRAM/Cache).</param>
        /// <param name="targetTokenId">O ID real esperado pelo Fine-Tuning.</param>
        /// <param name="dLogits">Buffer Lógico que receberá a derivada do erro (∂Loss/∂Logits).</param>
        public float ComputeCrossEntropy(ReadOnlySpan<float> logits, int targetTokenId, Span<float> dLogits)
        {
            if (logits.Length != dLogits.Length)
                throw new ArgumentException("As dimensões dos Logits e Gradientes não batem.");

            int vocabSize = logits.Length;

            // 1. Encontra o máximo para estabilidade numérica
            float maxLogit = float.MinValue;
            for (int i = 0; i < vocabSize; i++)
            {
                if (logits[i] > maxLogit)
                    maxLogit = logits[i];
            }

            // 2. Calcula as exponenciais e a soma
            float sumExp = 0f;
            for (int i = 0; i < vocabSize; i++)
            {
                // dLogits atua temporariamente como o Softmax
                float exp = MathF.Exp(logits[i] - maxLogit);
                dLogits[i] = exp;
                sumExp += exp;
            }

            // 3. Normaliza o Softmax e calcula Cross Entropy
            float loss = 0f;
            for (int i = 0; i < vocabSize; i++)
            {
                float prob = dLogits[i] / sumExp;
                dLogits[i] = prob; // Previsão: p_i

                // O Loss é log(p) na classe alvo
                if (i == targetTokenId)
                {
                    loss = -MathF.Log(prob + 1e-9f);
                }
            }

            // 4. Derivada da Cross-Entropy com Softmax: ∂L/∂z_i = p_i - y_i
            // (onde y_i é 1 para a classe alvo e 0 para as outras)
            dLogits[targetTokenId] -= 1.0f;

            // Retorna o Loss escalar (apenas para logging ou parada antecipada)
            return loss;
        }

        /// <summary>
        /// Pode ser estendido para suportar Contrastive Loss, DPO (Direct Preference Optimization), 
        /// ou Reward Modeling sem sair da sandbox do Kernel DYSC.
        /// </summary>
        public void ComputeDPOLoss()
        {
            // Direct Preference Optimization (para alinhar o comportamento do Agente).
        }
    }
}
