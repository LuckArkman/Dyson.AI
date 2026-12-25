using Data;
using Dtos;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using MongoDB.Driver;
using MongoDB.Driver.Linq;

namespace Services;

public class WalletService
{
    private readonly IMongoCollection<TransactionDocument> _transactions;
    private readonly IMongoCollection<WalletDocument> _wallets;
    private readonly IMongoCollection<SmartContractDocument> _smartContracts;
    private readonly IMongoCollection<AiContractDocument> _aiContracts;
    private readonly IConfiguration _configuration;
    private readonly ILogger<WalletService> _logger;

    private readonly DAIChainServiceClient _daiChainClient;

    public WalletService(IConfiguration configuration, ILogger<WalletService> logger, DAIChainServiceClient daiChainClient)
    {
        _configuration = configuration;
        _logger = logger;
        _daiChainClient = daiChainClient;

        // --- LOGS DE DEPURAÇÃO ---
        var connectionString = _configuration["MongoDbSettings:ConnectionString"];
        var databaseName = _configuration["MongoDbSettings:DataBaseName"];
    
        _logger.LogInformation("--- WalletService CONSTRUCTOR ---");
        _logger.LogInformation("DatabaseName: {DbName}", databaseName);

        if (string.IsNullOrEmpty(connectionString) || string.IsNullOrEmpty(databaseName))
        {
            _logger.LogCritical("CONFIGURAÇÃO DO MONGODB ESTÁ FALTANDO! Verifique o appsettings.json.");
            throw new ArgumentNullException("A configuração do MongoDB não foi carregada.");
        }
        // --- FIM DOS LOGS DE DEPURAÇÃO ---

        var mongoSettings = MongoClientSettings.FromConnectionString(connectionString);
        mongoSettings.ServerSelectionTimeout = TimeSpan.FromMilliseconds(500);
        var client = new MongoClient(mongoSettings);
        var database = client.GetDatabase(databaseName);

        _transactions = database.GetCollection<TransactionDocument>("Transactions");
        _wallets = database.GetCollection<WalletDocument>("Wallets");
        _smartContracts = database.GetCollection<SmartContractDocument>("SmartContracts");
        _aiContracts = database.GetCollection<AiContractDocument>("AiContracts");
    
        _logger.LogInformation("WalletService conectado ao MongoDB com sucesso.");
    }
    
    // Método para registrar uma carteira de autocustódia gerada no lado do cliente
    public async Task RegisterWalletAsync(string address)
    {
        try
        {
            using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(500));
            var existing = await _wallets.Find(w => w.Address == address).FirstOrDefaultAsync(cts.Token);
            if (existing == null)
            {
                var wallet = new WalletDocument
                {
                    Address = address,
                    CreatedAt = DateTime.UtcNow,
                    Balance = 0m
                };
                await _wallets.InsertOneAsync(wallet, cancellationToken: cts.Token);
                _logger.LogInformation("Carteira de autocustódia registrada no DB local para o endereço: {Address}", address);
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning("MongoDB não disponível para registrar carteira {Address} (ignorado em modo SQLite): {Msg}", address, ex.Message);
        }
    }

    public async Task<string> CreateWalletAsync()
    {
        var address = GenerateWalletAddress(Guid.NewGuid().ToString());
        await RegisterWalletAsync(address);
        return address;
    }
    
    public async Task CreateTransactionAsync(string fromAddress, string toAddress, decimal amount, string? notes = null)
    {
        if (fromAddress != RewardContractService.SystemMintAddress)
        {
            var balance = await GetBalanceAsync(fromAddress);
            if (balance < amount)
            {
                throw new InvalidOperationException("Saldo insuficiente.");
            }
        }

        // Chama a D.AI-Chain para transferir fundos
        var success = await _daiChainClient.TransferFundsAsync(fromAddress, toAddress, amount.ToString());
        if (!success)
        {
            throw new Exception("Falha ao processar transferência na D.AI-Chain.");
        }

        var transaction = new TransactionDocument
        {
            timestamp = DateTime.UtcNow,
            fromAddress = fromAddress,
            toAddress = toAddress,
            amount = amount,
            notes = notes,
            hash = CryptoUtils.CreateTransactionHash(Guid.NewGuid(), DateTime.UtcNow, fromAddress, toAddress, amount)
        };

        await _transactions.InsertOneAsync(transaction);
        
        // Atualiza a shadow copy dos saldos no banco do Orquestrador
        await UpdateShadowBalanceAsync(fromAddress, -amount);
        await UpdateShadowBalanceAsync(toAddress, amount);

        _logger.LogInformation("Transação de {Amount} de {From} para {To} registrada no MongoDB via D.AI-Chain.", amount, fromAddress, toAddress);
    }

    public async Task<IEnumerable<TransactionDocument>> GetRecentGlobalTradesAsync(int limit)
    {
        try
        {
            return await _transactions.Find(t => t.notes == "Marketplace Buy" || t.notes == "Marketplace Sell")
                .SortByDescending(t => t.timestamp)
                .Limit(limit)
                .ToListAsync();
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao obter transações recentes do marketplace");
            return new List<TransactionDocument>();
        }
    }

    public async Task CreateAiContractAsync(string walletAddress, string name, string promptTemplate)
    {
        var aiContract = new AiContractDocument
        {
            ContractId = "AIC-" + Guid.NewGuid().ToString("N").Substring(0, 8).ToUpper(),
            WalletAddress = walletAddress,
            Name = name,
            AiModel = "Dyson Core Model",
            PromptTemplate = promptTemplate,
            Status = "active",
            Volume = "0",
            Type = "Custom AI",
            CreatedAt = DateTime.UtcNow
        };
        await _aiContracts.InsertOneAsync(aiContract);
        _logger.LogInformation("Novo AI Contract criado para {WalletAddress}", walletAddress);
    }

    public async Task CreateSmartContractAsync(string walletAddress, string name, string type)
    {
        var smartContract = new SmartContractDocument
        {
            ContractId = "SC-" + Guid.NewGuid().ToString("N").Substring(0, 8).ToUpper(),
            WalletAddress = walletAddress,
            Name = name,
            Type = type,
            Volume = "0",
            Status = "active",
            CreatedAt = DateTime.UtcNow
        };
        await _smartContracts.InsertOneAsync(smartContract);
        _logger.LogInformation("Novo Smart Contract criado para {WalletAddress}", walletAddress);
    }

    public async Task ExecuteTradeAsync(string walletAddress, decimal amount, string tradeType)
    {
        if (tradeType == "sell")
        {
            var balance = await GetBalanceAsync(walletAddress);
            if (balance < amount)
            {
                throw new InvalidOperationException("Saldo insuficiente de DTC para venda.");
            }
        }

        var transaction = new TransactionDocument
        {
            timestamp = DateTime.UtcNow,
            fromAddress = tradeType == "buy" ? "Marketplace" : walletAddress,
            toAddress = tradeType == "buy" ? walletAddress : "Marketplace",
            amount = amount,
            notes = tradeType == "buy" ? "Marketplace Buy" : "Marketplace Sell",
            hash = CryptoUtils.CreateTransactionHash(Guid.NewGuid(), DateTime.UtcNow, walletAddress, "Marketplace", amount)
        };

        await _transactions.InsertOneAsync(transaction);

        if (tradeType == "buy")
        {
            await UpdateShadowBalanceAsync(walletAddress, amount);
        }
        else
        {
            await UpdateShadowBalanceAsync(walletAddress, -amount);
        }
    }

    private async Task UpdateShadowBalanceAsync(string address, decimal amountDelta)
    {
        if (address == RewardContractService.SystemMintAddress) return;
        var filter = Builders<WalletDocument>.Filter.Eq(w => w.Address, address);
        var update = Builders<WalletDocument>.Update.Inc(w => w.Balance, amountDelta);
        await _wallets.UpdateOneAsync(filter, update);
    }
    
    private string NormalizeWalletAddress(string walletAddress)
    {
        if (string.IsNullOrWhiteSpace(walletAddress))
            return string.Empty;

        // Corrige espaços que vieram de '+'
        string corrected = walletAddress.Replace(" ", "+");

        // Decodifica caracteres URL (%2F -> /, %2B -> +)
        string decoded = System.Web.HttpUtility.UrlDecode(corrected);

        return decoded;
    }
    
    public async Task<decimal> GetBalanceAsync(string walletAddress)
    {
        try
        {
            var wallet = await _wallets.Find(w => w.Address == walletAddress).FirstOrDefaultAsync();
            var balance = wallet?.Balance ?? 0m;
            
            _logger.LogDebug("Shadow Saldo recuperado para carteira (hash: {Hash}): Saldo={Balance}", 
                walletAddress.GetHashCode(), balance);

            return balance;
        }
        catch (Exception ex)
        {
            _logger.LogWarning("MongoDB não disponível para recuperar saldo da carteira (hash: {Hash}): {Msg}. Retornando saldo 0.", walletAddress.GetHashCode(), ex.Message);
            return 0m;
        }
    }

    public async Task<IEnumerable<SmartContractDocument>> GetSmartContractsAsync(string walletAddress)
    {
        try
        {
            var filter = Builders<SmartContractDocument>.Filter.Eq(c => c.WalletAddress, walletAddress);
            var contracts = await _smartContracts.Find(filter).ToListAsync();

            // Seeding mock data se a carteira for nova e não tiver contratos
            if (contracts.Count == 0 && !string.IsNullOrEmpty(walletAddress))
            {
                contracts = new List<SmartContractDocument>
                {
                    new SmartContractDocument { WalletAddress = walletAddress, ContractId = "0x1A4...B82", Name = "Dyson Liquidity Pool", Status = "active", Volume = "14,200", Type = "DeFi Market", CreatedAt = DateTime.UtcNow },
                    new SmartContractDocument { WalletAddress = walletAddress, ContractId = "0x8F2...C41", Name = "Semantic Yield Node", Status = "pending", Volume = "-", Type = "AI Yield", CreatedAt = DateTime.UtcNow },
                    new SmartContractDocument { WalletAddress = walletAddress, ContractId = "0x3E9...D12", Name = "Knowledge Graph Oracle", Status = "complete", Volume = "58,400", Type = "Data Oracle", CreatedAt = DateTime.UtcNow },
                    new SmartContractDocument { WalletAddress = walletAddress, ContractId = "0x7C5...A99", Name = "Edge Inference Routing", Status = "active", Volume = "2,150", Type = "Inference", CreatedAt = DateTime.UtcNow }
                };
                await _smartContracts.InsertManyAsync(contracts);
            }

            return contracts;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao obter smart contracts da carteira (hash: {Hash})", walletAddress.GetHashCode());
            throw;
        }
    }

    public async Task<IEnumerable<AiContractDocument>> GetAiContractsAsync(string walletAddress)
    {
        try
        {
            var filter = Builders<AiContractDocument>.Filter.Eq(c => c.WalletAddress, walletAddress);
            var contracts = await _aiContracts.Find(filter).ToListAsync();

            if (contracts.Count == 0 && !string.IsNullOrEmpty(walletAddress))
            {
                contracts = new List<AiContractDocument>
                {
                    new AiContractDocument { WalletAddress = walletAddress, ContractId = "0xAI1...F90", Name = "Llama-3 Sentinel", Status = "active", Volume = "8,900", Type = "Security AI", AiModel = "Llama-3-70B", PromptTemplate = "Analyze transaction {tx_hash} for anomalies.", CreatedAt = DateTime.UtcNow },
                    new AiContractDocument { WalletAddress = walletAddress, ContractId = "0xAI2...C21", Name = "Yield Optimizer Agent", Status = "active", Volume = "150,200", Type = "DeFi AI", AiModel = "GPT-4o", PromptTemplate = "Optimize yield for pool {pool_id} with risk level {risk}.", CreatedAt = DateTime.UtcNow }
                };
                await _aiContracts.InsertManyAsync(contracts);
            }

            return contracts;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao obter ai contracts da carteira (hash: {Hash})", walletAddress.GetHashCode());
            throw;
        }
    }

    public async Task<IEnumerable<TransactionDocument>> GetHistoryAsync(string walletAddress)
    {
        try
        {
            var filter = Builders<TransactionDocument>.Filter.Or(
                Builders<TransactionDocument>.Filter.Eq(t => t.fromAddress, walletAddress),
                Builders<TransactionDocument>.Filter.Eq(t => t.toAddress, walletAddress)
            );

            var transactions = await _transactions.Find(filter)
                .SortByDescending(t => t.timestamp)
                .ToListAsync();

            _logger.LogDebug("Histórico obtido para carteira (hash: {Hash}): {Count} transações", 
                walletAddress.GetHashCode(), transactions.Count);

            return transactions;
        }
        catch (Exception ex)
        {
            _logger.LogWarning("MongoDB não disponível para obter histórico da carteira (hash: {Hash}): {Msg}. Retornando lista vazia.", walletAddress.GetHashCode(), ex.Message);
            return new List<TransactionDocument>();
        }
    }
    /// <summary>
    /// Obtém o número total de transações de uma carteira
    /// </summary>
    public async Task<int> GetTransactionCountAsync(string walletAddress)
    {
        try
        {
            var filter = Builders<TransactionDocument>.Filter.Or(
                Builders<TransactionDocument>.Filter.Eq(t => t.fromAddress, walletAddress),
                Builders<TransactionDocument>.Filter.Eq(t => t.toAddress, walletAddress)
            );

            var count = (int)await _transactions.CountDocumentsAsync(filter);

            _logger.LogDebug("Contagem de transações para carteira (hash: {Hash}): {Count}", 
                walletAddress.GetHashCode(), count);

            return count;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao contar transações da carteira (hash: {Hash})", walletAddress.GetHashCode());
            throw;
        }
    }

    /// <summary>
    /// Verifica se uma carteira existe
    /// </summary>
    public async Task<bool> WalletExistsAsync(string walletAddress)
    {
        try
        {
            var wallet = await _wallets.Find(w => w.Address == walletAddress).FirstOrDefaultAsync();
            var exists = wallet != null;

            _logger.LogDebug("Verificação de existência da carteira (hash: {Hash}): {Exists}", 
                walletAddress.GetHashCode(), exists);

            return exists;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao verificar existência da carteira (hash: {Hash})", walletAddress.GetHashCode());
            throw;
        }
    }

    /// <summary>
    /// Obtém informações básicas da carteira
    /// </summary>
    public async Task<WalletDocument?> GetWalletInfoAsync(string walletAddress)
    {
        try
        {
            var wallet = await _wallets.Find(w => w.Address == walletAddress).FirstOrDefaultAsync();

            _logger.LogDebug("Informações da carteira obtidas (hash: {Hash}): {Found}", 
                walletAddress.GetHashCode(), wallet != null);

            return wallet;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao obter informações da carteira (hash: {Hash})", walletAddress.GetHashCode());
            throw;
        }
    }
    
    public async Task<IEnumerable<TransactionDocument>> GetFullLedgerAsync()
    {
        try
        {
            // Retorna todas as transações, ordenadas pela mais recente primeiro
            var transactions = await _transactions.Find(_ => true)
                .SortByDescending(t => t.timestamp)
                .ToListAsync();

            _logger.LogDebug("Ledger completo obtido: {Count} transações", transactions.Count);

            return transactions;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao obter ledger completo");
            throw;
        }
    }

    public async Task<WalletDocument> GetUserWalletAsync(string Id)
    {
        var wallet = await _wallets.Find(w => w.userId == Id).FirstOrDefaultAsync();
        return wallet;

    }

    /// <summary>
    /// Debita um valor da carteira do usuário (cria transação de saída)
    /// </summary>
    public async Task DebitBalanceAsync(string walletAddress, decimal amount, string reason)
    {
        if (amount <= 0)
        {
            throw new ArgumentException("Valor deve ser maior que zero.", nameof(amount));
        }

        var balance = await GetBalanceAsync(walletAddress);
        if (balance < amount)
        {
            throw new InvalidOperationException($"Saldo insuficiente. Disponível: {balance}, Necessário: {amount}");
        }

        // Criar transação de débito (saída)
        // Endereço de destino é "SYSTEM" para indicar que é um débito de serviço
        await CreateTransactionAsync(
            fromAddress: walletAddress,
            toAddress: "SYSTEM_DEBIT",
            amount: amount,
            notes: reason
        );

        _logger.LogInformation(
            "Débito de {Amount} realizado na carteira (hash: {Hash}). Razão: {Reason}", 
            amount, walletAddress.GetHashCode(), reason);
    }
    
    /// <summary>
    /// Credita um valor na carteira do usuário (cria transação de entrada)
    /// </summary>
    public async Task CreditBalanceAsync(string walletAddress, decimal amount, string reason)
    {
        if (amount <= 0)
        {
            throw new ArgumentException("Valor deve ser maior que zero.", nameof(amount));
        }

        // Criar transação de crédito (entrada)
        // Endereço de origem é "SYSTEM" para indicar que é um crédito de serviço
        await CreateTransactionAsync(
            fromAddress: "SYSTEM_CREDIT",
            toAddress: walletAddress,
            amount: amount,
            notes: reason
        );

        _logger.LogInformation(
            "Crédito de {Amount} realizado na carteira (hash: {Hash}). Razão: {Reason}", 
            amount, walletAddress.GetHashCode(), reason);
    }
    
    /// <summary>
    /// Gera um endereço de carteira único baseado no userId
    /// </summary>
    private string GenerateWalletAddress(string userId)
    {
        // Gera um endereço estilo Ethereum baseado no hash do userId
        var hash = System.Security.Cryptography.SHA256.HashData(
            System.Text.Encoding.UTF8.GetBytes(userId + DateTime.UtcNow.Ticks)
        );
        
        // Pega os primeiros 20 bytes (40 caracteres hex) = endereço Ethereum
        var addressBytes = hash.Take(20).ToArray();
        var address = "0x" + BitConverter.ToString(addressBytes).Replace("-", "").ToLower();
        
        return address;
    }
    
    /// <summary>
    /// Transfere saldo entre duas carteiras
    /// </summary>
    public async Task<bool> TransferAsync(string fromAddress, string toAddress, decimal amount, string reason = null)
    {
        try
        {
            if (amount <= 0)
            {
                throw new ArgumentException("Valor deve ser maior que zero.", nameof(amount));
            }

            var balance = await GetBalanceAsync(fromAddress);
            if (balance < amount)
            {
                _logger.LogWarning("Tentativa de transferência com saldo insuficiente. From: {From}, Amount: {Amount}, Balance: {Balance}", 
                    fromAddress.GetHashCode(), amount, balance);
                return false;
            }

            await CreateTransactionAsync(fromAddress, toAddress, amount, reason ?? "Transferência");

            _logger.LogInformation("Transferência de {Amount} de {From} para {To} realizada com sucesso", 
                amount, fromAddress.GetHashCode(), toAddress.GetHashCode());

            return true;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao realizar transferência de {From} para {To}", 
                fromAddress.GetHashCode(), toAddress.GetHashCode());
            return false;
        }
    }
}