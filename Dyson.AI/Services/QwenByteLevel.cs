using System;
using System.Collections.Generic;
using System.Text;

namespace Dyson.AI.Services;

/// <summary>
/// Mapeamento GPT-2 / Qwen ByteLevel: UTF-8 → alfabeto BPE (Ġ, Ċ, åĨ°æ·ĩ, …).
/// </summary>
internal static class QwenByteLevel
{
    private static readonly char[] ByteToChar = new char[256];
    private static readonly Dictionary<char, byte> CharToByte = new(256);

    static QwenByteLevel()
    {
        var bs = new List<int>(256);
        for (int i = '!'; i <= '~'; i++) bs.Add(i);
        for (int i = '¡'; i <= '¬'; i++) bs.Add(i);
        for (int i = '®'; i <= 'ÿ'; i++) bs.Add(i);
        var cs = new List<int>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++)
        {
            if (!bs.Contains(b))
            {
                bs.Add(b);
                cs.Add(256 + n);
                n++;
            }
        }

        for (int i = 0; i < 256; i++)
        {
            char ch = (char)cs[i];
            ByteToChar[bs[i]] = ch;
            CharToByte[ch] = (byte)bs[i];
        }
    }

    public static string Encode(string text)
    {
        byte[] utf8 = Encoding.UTF8.GetBytes(text);
        var chars = new char[utf8.Length];
        for (int i = 0; i < utf8.Length; i++)
            chars[i] = ByteToChar[utf8[i]];
        return new string(chars);
    }

    public static string Decode(string token)
    {
        if (string.IsNullOrEmpty(token))
            return token;
        if (token[0] == '<' && token[^1] == '>')
            return token;

        var bytes = new byte[token.Length];
        for (int i = 0; i < token.Length; i++)
        {
            if (!CharToByte.TryGetValue(token[i], out bytes[i]))
                return token;
        }

        try
        {
            return Encoding.UTF8.GetString(bytes);
        }
        catch (DecoderFallbackException)
        {
            return token;
        }
    }
}
