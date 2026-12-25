using System.Data;
using System.Linq.Expressions;
using Dtos;
using Interfaces;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.Logging;

namespace Repositories;

/// <summary>
/// Repositório SQLite local para gerenciamento e cadastro de contas de usuários (Users).
/// Utilizado temporariamente antes da migração definitiva para PostgreSQL.
/// </summary>
public class SqliteUserRepository : IRepositorio<User>
{
    private readonly string _connectionString;
    private readonly ILogger<SqliteUserRepository> _logger;

    public SqliteUserRepository(IConfiguration configuration, ILogger<SqliteUserRepository> logger)
    {
        _logger = logger;
        _connectionString = configuration["SessionConnection"] ?? "Data Source=sessions.db";
        InitializeDatabase();
    }

    private void InitializeDatabase()
    {
        try
        {
            using var connection = new SqliteConnection(_connectionString);
            connection.Open();

            var cmd = connection.CreateCommand();
            cmd.CommandText = @"
                CREATE TABLE IF NOT EXISTS users (
                    Id TEXT PRIMARY KEY,
                    UserName TEXT NOT NULL,
                    Email TEXT NOT NULL UNIQUE,
                    PhoneNumber TEXT,
                    PasswordHash TEXT NOT NULL,
                    PersonalName TEXT,
                    Nickname TEXT,
                    BackupDate TEXT,
                    WalletAddress TEXT,
                    PrivateKey TEXT,
                    AuthMethod TEXT,
                    LastWalletAuth TEXT,
                    CreatedAt TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_users_email ON users(Email);

                CREATE TABLE IF NOT EXISTS wallets (
                    Address TEXT PRIMARY KEY,
                    CreatedAt TEXT NOT NULL,
                    Balance REAL NOT NULL DEFAULT 0.0
                );
            ";
            cmd.ExecuteNonQuery();
            _logger.LogInformation("Tabelas SQLite (users, wallets) inicializadas com sucesso em: {Conn}", _connectionString);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao inicializar tabela SQLite de usuários.");
        }
    }

    public void InitializeCollection(string connectionString, string databaseName, string collectionName)
    {
        // Compatibilidade com a interface IRepositorio (no-op para SQLite)
    }

    public async Task<User> InsertOneAsync(User document)
    {
        using var connection = new SqliteConnection(_connectionString);
        await connection.OpenAsync();

        var cmd = connection.CreateCommand();
        cmd.CommandText = @"
            INSERT INTO users (
                Id, UserName, Email, PhoneNumber, PasswordHash,
                PersonalName, Nickname, BackupDate, WalletAddress,
                PrivateKey, AuthMethod, LastWalletAuth, CreatedAt
            ) VALUES (
                @Id, @UserName, @Email, @PhoneNumber, @PasswordHash,
                @PersonalName, @Nickname, @BackupDate, @WalletAddress,
                @PrivateKey, @AuthMethod, @LastWalletAuth, @CreatedAt
            );
        ";

        cmd.Parameters.AddWithValue("@Id", document.Id ?? Guid.NewGuid().ToString());
        cmd.Parameters.AddWithValue("@UserName", (object?)document.UserName ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@Email", (object?)document.Email ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@PhoneNumber", (object?)document.PhoneNumber ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@PasswordHash", (object?)document.PasswordHash ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@PersonalName", (object?)document.PersonalName ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@Nickname", (object?)document.Nickname ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@BackupDate", document.BackupDate.ToString("o"));
        cmd.Parameters.AddWithValue("@WalletAddress", (object?)document.WalletAddress ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@PrivateKey", (object?)document.PrivateKey ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@AuthMethod", (object?)document.AuthMethod ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@LastWalletAuth", document.LastWalletAuth.HasValue ? document.LastWalletAuth.Value.ToString("o") : (object)DBNull.Value);
        cmd.Parameters.AddWithValue("@CreatedAt", (document.CreatedAt ?? DateTime.UtcNow).ToString("o"));

        await cmd.ExecuteNonQueryAsync();

        if (!string.IsNullOrWhiteSpace(document.WalletAddress))
        {
            var walletCmd = connection.CreateCommand();
            walletCmd.CommandText = @"
                INSERT OR IGNORE INTO wallets (Address, CreatedAt, Balance)
                VALUES (@Address, @CreatedAt, 0.0);
            ";
            walletCmd.Parameters.AddWithValue("@Address", document.WalletAddress);
            walletCmd.Parameters.AddWithValue("@CreatedAt", DateTime.UtcNow.ToString("o"));
            await walletCmd.ExecuteNonQueryAsync();
        }

        _logger.LogInformation("Usuário {Email} gravado com sucesso no SQLite.", document.Email);
        return document;
    }

    public async Task<User?> GetUserByMailAsync(string email, CancellationToken none)
    {
        if (string.IsNullOrWhiteSpace(email)) return null;

        using var connection = new SqliteConnection(_connectionString);
        await connection.OpenAsync();

        var cmd = connection.CreateCommand();
        cmd.CommandText = "SELECT * FROM users WHERE LOWER(Email) = LOWER(@Email) LIMIT 1;";
        cmd.Parameters.AddWithValue("@Email", email.Trim());

        using var reader = await cmd.ExecuteReaderAsync(none);
        if (await reader.ReadAsync(none))
        {
            return MapUser(reader);
        }

        return null;
    }

    public async Task<User?> GetUserByIdAsync(string id, CancellationToken none)
    {
        if (string.IsNullOrWhiteSpace(id)) return null;

        using var connection = new SqliteConnection(_connectionString);
        await connection.OpenAsync();

        var cmd = connection.CreateCommand();
        cmd.CommandText = "SELECT * FROM users WHERE Id = @Id LIMIT 1;";
        cmd.Parameters.AddWithValue("@Id", id);

        using var reader = await cmd.ExecuteReaderAsync(none);
        if (await reader.ReadAsync(none))
        {
            return MapUser(reader);
        }

        return null;
    }

    public async Task<User> GetByIdAsync(string id, CancellationToken none)
    {
        var user = await GetUserByIdAsync(id, none);
        return user ?? throw new KeyNotFoundException($"Usuário com Id {id} não encontrado.");
    }

    public async Task<User> GetByIdAsync(string id)
    {
        return await GetByIdAsync(id, CancellationToken.None);
    }

    public async Task<User> GetByMailAsync(string email, CancellationToken none)
    {
        var user = await GetUserByMailAsync(email, none);
        return user ?? throw new KeyNotFoundException($"Usuário com e-mail {email} não encontrado.");
    }

    public async Task<List<User>> GetAllAsync(CancellationToken none)
    {
        var list = new List<User>();
        using var connection = new SqliteConnection(_connectionString);
        await connection.OpenAsync();

        var cmd = connection.CreateCommand();
        cmd.CommandText = "SELECT * FROM users ORDER BY CreatedAt DESC;";

        using var reader = await cmd.ExecuteReaderAsync(none);
        while (await reader.ReadAsync(none))
        {
            list.Add(MapUser(reader));
        }

        return list;
    }

    public async Task UpdateUserAsync(User existingUser)
    {
        using var connection = new SqliteConnection(_connectionString);
        await connection.OpenAsync();

        var cmd = connection.CreateCommand();
        cmd.CommandText = @"
            UPDATE users SET
                UserName = @UserName,
                Email = @Email,
                PhoneNumber = @PhoneNumber,
                PasswordHash = @PasswordHash,
                PersonalName = @PersonalName,
                Nickname = @Nickname,
                WalletAddress = @WalletAddress,
                AuthMethod = @AuthMethod,
                LastWalletAuth = @LastWalletAuth
            WHERE Id = @Id;
        ";

        cmd.Parameters.AddWithValue("@Id", existingUser.Id);
        cmd.Parameters.AddWithValue("@UserName", (object?)existingUser.UserName ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@Email", (object?)existingUser.Email ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@PhoneNumber", (object?)existingUser.PhoneNumber ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@PasswordHash", (object?)existingUser.PasswordHash ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@PersonalName", (object?)existingUser.PersonalName ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@Nickname", (object?)existingUser.Nickname ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@WalletAddress", (object?)existingUser.WalletAddress ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@AuthMethod", (object?)existingUser.AuthMethod ?? DBNull.Value);
        cmd.Parameters.AddWithValue("@LastWalletAuth", existingUser.LastWalletAuth.HasValue ? existingUser.LastWalletAuth.Value.ToString("o") : (object)DBNull.Value);

        await cmd.ExecuteNonQueryAsync();
    }

    public async Task UpdateUserWalletAsync(string userId, string publicKey)
    {
        using var connection = new SqliteConnection(_connectionString);
        await connection.OpenAsync();

        var cmd = connection.CreateCommand();
        cmd.CommandText = "UPDATE users SET WalletAddress = @WalletAddress WHERE Id = @Id;";
        cmd.Parameters.AddWithValue("@Id", userId);
        cmd.Parameters.AddWithValue("@WalletAddress", publicKey);

        await cmd.ExecuteNonQueryAsync();
    }

    public async Task DeleteAsync(string id)
    {
        using var connection = new SqliteConnection(_connectionString);
        await connection.OpenAsync();

        var cmd = connection.CreateCommand();
        cmd.CommandText = "DELETE FROM users WHERE Id = @Id;";
        cmd.Parameters.AddWithValue("@Id", id);

        await cmd.ExecuteNonQueryAsync();
    }

    public Task AddAsync(User entity) => InsertOneAsync(entity);
    public Task UpdateAsync(User entity) => UpdateUserAsync(entity);

    private static User MapUser(SqliteDataReader reader)
    {
        return new User
        {
            Id = reader["Id"].ToString() ?? string.Empty,
            UserName = reader["UserName"] is DBNull ? string.Empty : reader["UserName"].ToString()!,
            Email = reader["Email"] is DBNull ? string.Empty : reader["Email"].ToString()!,
            PhoneNumber = reader["PhoneNumber"] is DBNull ? string.Empty : reader["PhoneNumber"].ToString()!,
            PasswordHash = reader["PasswordHash"] is DBNull ? string.Empty : reader["PasswordHash"].ToString()!,
            PersonalName = reader["PersonalName"] is DBNull ? string.Empty : reader["PersonalName"].ToString()!,
            Nickname = reader["Nickname"] is DBNull ? string.Empty : reader["Nickname"].ToString()!,
            BackupDate = reader["BackupDate"] is DBNull ? DateTime.MinValue : DateTime.Parse(reader["BackupDate"].ToString()!),
            WalletAddress = reader["WalletAddress"] is DBNull ? null : reader["WalletAddress"].ToString(),
            PrivateKey = reader["PrivateKey"] is DBNull ? null : reader["PrivateKey"].ToString(),
            AuthMethod = reader["AuthMethod"] is DBNull ? null : reader["AuthMethod"].ToString(),
            LastWalletAuth = reader["LastWalletAuth"] is DBNull ? null : DateTime.Parse(reader["LastWalletAuth"].ToString()!),
            CreatedAt = reader["CreatedAt"] is DBNull ? DateTime.UtcNow : DateTime.Parse(reader["CreatedAt"].ToString()!)
        };
    }

    // --- Métodos não aplicáveis a User (implementados como stubs seguros) ---
    public Task<List<User>?> GetAllProductsAsync() => Task.FromResult<List<User>?>(null);
    public Task<List<User>?> GetAllOrdersByUserAsync(string userId) => Task.FromResult<List<User>?>(null);
    public Task<Product?> GetProductByIdAsync(Guid productId, CancellationToken none) => Task.FromResult<Product?>(null);
    public Task UpdateOneAsync(string orderId, Order order) => Task.CompletedTask;
    public Task<WalletDocument?> GetUserWalletAsync(string id, CancellationToken none) => Task.FromResult<WalletDocument?>(null);
    public Task<ContractDocument?> SaveContractAsync(ContractDocument contract) => Task.FromResult<ContractDocument?>(null);
    public Task<List<ContractDocument>> GetUserContractsAsync(string userId) => Task.FromResult(new List<ContractDocument>());
    public Task<ContractDocument?> GetContractByAddressAsync(string contractAddress) => Task.FromResult<ContractDocument?>(null);
    public Task<bool> UpdateContractStatusAsync(string contractAddress, string status) => Task.FromResult(false);
    public Task<ContractDocument?> GetContractByIdAsync(string contractId) => Task.FromResult<ContractDocument?>(null);
    public Task UpdateAsync(string contractId, ContractDocument contract) => Task.CompletedTask;
    public Task<List<User>?> SearchAsync(Expression<Func<User, bool>> predicate) => Task.FromResult<List<User>?>(null);
    public Task<User?> GetAgentByIdAsync(string id) => Task.FromResult<User?>(null);
}
