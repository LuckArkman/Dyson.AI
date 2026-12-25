using System.Security.Cryptography;
using System.Text;

namespace Dyson.AI.Services;

public static class WebSocketCrypto
{
    public static byte[] GetEncryptionKey(string token)
    {
        if (string.IsNullOrWhiteSpace(token))
            throw new ArgumentException("O Token da sessão não pode ser vazio para derivar a chave.", nameof(token));

        using var sha256 = SHA256.Create();
        return sha256.ComputeHash(Encoding.UTF8.GetBytes(token));
    }

    public static byte[] Encrypt(string plainText, byte[] key)
    {
        using var aes = Aes.Create();
        aes.Key = key;
        aes.GenerateIV(); // Cria um IV aleatório para esta mensagem específica
    
        using var encryptor = aes.CreateEncryptor(aes.Key, aes.IV);
        using var ms = new MemoryStream();
    
        // Escrevemos o IV no início do stream para que o destino saiba qual usar
        ms.Write(aes.IV, 0, aes.IV.Length); 

        using (var cs = new CryptoStream(ms, encryptor, CryptoStreamMode.Write))
        using (var sw = new StreamWriter(cs))
        {
            sw.Write(plainText);
        }
    
        return ms.ToArray();
    }

    public static string Decrypt(byte[] cipherTextWithIv, byte[] key)
    {
        using var aes = Aes.Create();
        aes.Key = key;

        // O IV está nos primeiros 16 bytes
        byte[] iv = new byte[16];
        Array.Copy(cipherTextWithIv, 0, iv, 0, iv.Length);
        aes.IV = iv;

        using var decryptor = aes.CreateDecryptor(aes.Key, aes.IV);
        using var ms = new MemoryStream(cipherTextWithIv, iv.Length, cipherTextWithIv.Length - iv.Length);
        using var cs = new CryptoStream(ms, decryptor, CryptoStreamMode.Read);
        using var sr = new StreamReader(cs);
    
        return sr.ReadToEnd();
    }
}
