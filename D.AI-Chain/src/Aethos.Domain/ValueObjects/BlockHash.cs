namespace Aethos.Domain.ValueObjects;

public readonly record struct BlockHash
{
    public string Value { get; }

    private BlockHash(string value) => Value = value;

    public static BlockHash Create(string hash)
    {
        if (string.IsNullOrWhiteSpace(hash))
            throw new ArgumentException("Hash cannot be empty.");

        if (!hash.StartsWith("0x", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Hash must start with '0x'.");

        if (hash.Length != 66)
            throw new ArgumentException("Block hash must be exactly 66 characters long.");

        if (!System.Text.RegularExpressions.Regex.IsMatch(hash.Substring(2), @"^[0-9a-fA-F]{64}$"))
            throw new ArgumentException("Block hash must contain only hexadecimal characters.");

        return new BlockHash(hash.ToLowerInvariant());
    }

    public override string ToString() => Value;
}
