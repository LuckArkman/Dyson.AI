using System;
using System.Threading.Tasks;
using NBitcoin;
using Nethereum.HdWallet;

namespace Dyson.AI.Services;

public class WalletManagerService
{
    private const string SeedPhraseKey = "DysonAI_SeedPhrase";
    private const string PrivateKeyKey = "DysonAI_PrivateKey";
    private const string AddressKey = "DysonAI_Address";

    public async Task<(string Address, string Mnemonic)> GenerateWalletAsync()
    {
        // 1. Check if wallet already exists
        var existingAddress = await SecureStorage.Default.GetAsync(AddressKey);
        if (!string.IsNullOrEmpty(existingAddress))
        {
            return (existingAddress, "Already Exists");
        }

        // 2. Generate a new seed phrase and HD Wallet
        var wallet = new Wallet(Wordlist.English, WordCount.Twelve);
        var account = wallet.GetAccount(0);

        // 3. Save to SecureStorage
        await SecureStorage.Default.SetAsync(SeedPhraseKey, string.Join(" ", wallet.Words));
        await SecureStorage.Default.SetAsync(PrivateKeyKey, account.PrivateKey);
        await SecureStorage.Default.SetAsync(AddressKey, account.Address);

        return (account.Address, string.Join(" ", wallet.Words));
    }

    public async Task<string> GetAddressAsync()
    {
        return await SecureStorage.Default.GetAsync(AddressKey);
    }

    public async Task<string> SignMessageAsync(string message)
    {
        var privateKey = await SecureStorage.Default.GetAsync(PrivateKeyKey);
        if (string.IsNullOrEmpty(privateKey))
            throw new Exception("Carteira não encontrada.");

        var signer = new Nethereum.Signer.MessageSigner();
        return signer.HashAndSign(message, privateKey);
    }
}
