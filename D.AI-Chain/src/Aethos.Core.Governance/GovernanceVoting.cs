using System.Collections.Concurrent;
using Microsoft.Extensions.Logging;
using System.Threading.Tasks;

namespace Aethos.Core.Governance;

/// <summary>
/// Sprint 38: Governance Voting (Votação On-Chain Ponderada).
/// Sistema de PoS (Proof of Stake) para atualização de parâmetros da rede Aethos L1/L2.
/// </summary>
public class GovernanceVoting
{
    private readonly ILogger<GovernanceVoting> _logger;
    private readonly ConcurrentDictionary<string, decimal> _proposalVotes;
    private readonly ConcurrentDictionary<string, ConcurrentDictionary<string, byte>> _proposalVoters;

    public GovernanceVoting(ILogger<GovernanceVoting> logger)
    {
        _logger = logger;
        _proposalVotes = new ConcurrentDictionary<string, decimal>();
        _proposalVoters = new ConcurrentDictionary<string, ConcurrentDictionary<string, byte>>();
    }

    public Task CastVoteAsync(string proposalId, string validatorAddress, decimal aethStake, bool approved)
    {
        if (string.IsNullOrWhiteSpace(proposalId) || string.IsNullOrWhiteSpace(validatorAddress))
            return Task.CompletedTask;

        if (aethStake <= 0m)
        {
            _logger.LogWarning($"[GOVERNANCE] Voto rejeitado: stake inválido ({aethStake}) do validador {validatorAddress}.");
            return Task.CompletedTask;
        }

        var voters = _proposalVoters.GetOrAdd(proposalId, _ => new ConcurrentDictionary<string, byte>(StringComparer.OrdinalIgnoreCase));
        if (!voters.TryAdd(validatorAddress.Trim(), 0))
        {
            _logger.LogWarning($"[GOVERNANCE] Voto duplicado rejeitado: validador {validatorAddress} já votou em {proposalId}.");
            return Task.CompletedTask;
        }

        if (!approved) return Task.CompletedTask;

        _proposalVotes.AddOrUpdate(proposalId, aethStake, (id, currentWeight) => currentWeight + aethStake);
        _logger.LogInformation($"[GOVERNANCE] Voto computado do validador {validatorAddress}. Stake atribuído: {aethStake} $AETH.");
        return Task.CompletedTask;
    }

    /// <summary>
    /// Verifica se a maioria percentual foi atingida para atualizar parâmetros (ex: Base Fee).
    /// </summary>
    public bool IsProposalApproved(string proposalId, decimal requiredMajorityStake)
    {
        if (_proposalVotes.TryGetValue(proposalId, out var totalStakedVotes))
        {
            bool approved = totalStakedVotes >= requiredMajorityStake;
            if (approved)
            {
                _logger.LogCritical($"[GOVERNANCE] PROPOSTA {proposalId} APROVADA PELO CONSENSO $AETH! Atualizando parâmetros da rede.");
            }
            return approved;
        }
        return false;
    }
}
