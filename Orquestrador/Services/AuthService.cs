using System.Security.Cryptography;
using System.Text;
using Dtos;
using Interfaces;
using Microsoft.AspNetCore.Identity;
using Microsoft.Extensions.Configuration;

namespace Services;

public class AuthService
{
    private readonly IRepositorio<User> _repositorio;
    private readonly TokenService _tokenService;
    private readonly SessionService _sessionService; 
    private readonly WalletService _walletService;
    private readonly IConfiguration _cfg;
    private readonly IPasswordHasher<User> _passwordHasher;

    public AuthService(
        IRepositorio<User> repositorio,
        TokenService tokenService,
        SessionService sessionService,
        WalletService walletService,
        IConfiguration cfg,
        IPasswordHasher<User> passwordHasher)
    {
        _repositorio = repositorio;
        _tokenService = tokenService;
        _sessionService = sessionService;
        _walletService = walletService;
        _cfg = cfg;
        _passwordHasher = passwordHasher;

        try
        {
            _repositorio.InitializeCollection(_cfg["MongoDbSettings:ConnectionString"] ?? string.Empty,
                _cfg["MongoDbSettings:DataBaseName"] ?? string.Empty,
                "Users");
        }
        catch
        {
            // Fallback para repositórios locais (SQLite)
        }
    }

    // ======================================================
    // REGISTER
    // ======================================================
    public async Task<bool> RegisterAsync(string name, string email, string password, string walletAddress)
    {
        var existingUser = await _repositorio.GetUserByMailAsync(email, CancellationToken.None);
        if (existingUser != null)
        {
            return false;
        }

        await _walletService.RegisterWalletAsync(walletAddress);

        var user = new User
        {
            Id = Guid.NewGuid().ToString(),
            PersonalName = name,
            UserName = name,
            Nickname = name,
            Email = email,
            WalletAddress = walletAddress,
            PrivateKey = null,
            AuthMethod = "Traditional",
            CreatedAt = DateTime.UtcNow
        };
        user.PasswordHash = _passwordHasher.HashPassword(user, password);

        await _repositorio.InsertOneAsync(user);
        return true;
    }

    // ======================================================
    // LOGIN
    // ======================================================
    public async Task<TokenRequest?> AuthenticateAsync(string email, string password)
    {
        var user = await _repositorio.GetUserByMailAsync(
            email: email,
            none: CancellationToken.None);
        if (user == null) return null;
        Console.WriteLine($"{nameof(AuthenticateAsync)} >> {user == null}");
        var result = VerifyPassword(user, password, user.PasswordHash);

        if (result)
        {
            var token = _tokenService.GenerateToken(user);
            await _sessionService.SetAsync(token, user);
            return new TokenRequest
            {
                token = token,
                walletAddress = user.WalletAddress,
                email = user.Email,
                personalName = user.PersonalName
            };
        }

        return null;
    }
    
    private string HashLegacySha256(string password)
    {
        var hashedBytes = SHA256.HashData(Encoding.UTF8.GetBytes(password));
        return Convert.ToHexString(hashedBytes).ToLowerInvariant();
    }

    private bool VerifyPassword(User user, string enteredPassword, string? storedHash)
    {
        if (string.IsNullOrEmpty(storedHash)) return false;

        // Tenta verificação PBKDF2 (IPasswordHasher<User>) primeiro
        try
        {
            var verify = _passwordHasher.VerifyHashedPassword(user, storedHash, enteredPassword);
            if (verify == PasswordVerificationResult.Success || verify == PasswordVerificationResult.SuccessRehashNeeded)
                return true;
        }
        catch (FormatException)
        {
            // Hash legado em SHA-256 hex (64 chars)
        }

        var legacyBytes = Encoding.UTF8.GetBytes(HashLegacySha256(enteredPassword));
        var storedBytes = Encoding.UTF8.GetBytes(storedHash);
        return legacyBytes.Length == storedBytes.Length &&
               CryptographicOperations.FixedTimeEquals(legacyBytes, storedBytes);
    }

    // ======================================================
    // GET ACCOUNT
    // ======================================================
    public async Task<object> GetAccount(Guid userId)
    {
        var user = await _repositorio.GetUserByIdAsync(
            id: userId.ToString(),
            none: CancellationToken.None);
        return user ?? null;
    }

    // ======================================================
    // UPDATE ACCOUNT
    // ======================================================
    public async Task<bool> UpdateAccountAsync(Guid userId, UpdateProfileRequest request)
    {
        var user = await _repositorio.GetUserByIdAsync(
            id: userId.ToString(),
            none: CancellationToken.None);
            
        if (user == null) return false;

        user.PersonalName = request.PersonalName;
        user.UserName = request.UserName;
        user.Nickname = request.Nickname;

        await _repositorio.UpdateUserAsync(user);
        return true;
    }
}