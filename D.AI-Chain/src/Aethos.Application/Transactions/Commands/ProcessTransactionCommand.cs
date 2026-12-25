using MediatR;
using Aethos.Domain.Entities;
using System.Threading.Tasks;
using System.Threading;

namespace Aethos.Application.Transactions.Commands;

/// <summary>
/// Sprint 39: Comando Mediator para processar uma transação rígidamente no Ledger.
/// </summary>
public class ProcessTransactionCommand : IRequest<bool>
{
    public string From { get; set; } = string.Empty;
    public string To { get; set; } = string.Empty;
    public decimal Value { get; set; }
    public string? Data { get; set; }
    
    // Novas propriedades para abstrair chamada de contrato offline (Sprint 6/7)
    public string MethodName { get; set; } = string.Empty;
    public object[]? Parameters { get; set; }
}

/// <summary>
/// Sprint 39: Handler central que isola a lógica de negócio e integra a EVM à pipeline de aplicação.
/// </summary>
public class ProcessTransactionHandler : IRequestHandler<ProcessTransactionCommand, bool>
{
    private readonly Aethos.Core.EVM.EvmTransactionProcessor _evmProcessor;

    public ProcessTransactionHandler(Aethos.Core.EVM.EvmTransactionProcessor evmProcessor)
    {
        _evmProcessor = evmProcessor;
    }

    public async Task<bool> Handle(ProcessTransactionCommand request, CancellationToken cancellationToken)
    {
        // 1. Validar domínio etc.
        // 2. Chamar o processador real da EVM para executar a transação L2
        
        var result = await _evmProcessor.ProcessContractCallAsync(request.MethodName, request.Parameters);
        
        return result.IsSuccess;
    }
}
