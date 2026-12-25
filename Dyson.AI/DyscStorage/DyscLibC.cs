namespace Galileu.Node.DyscStorage;

/// <summary>
/// Android bionic exporta <c>libc.so</c>; <c>DllImport("libc")</c> falha
/// ("Shared library 'libc' not loaded") e mlock/madvise/mincore não correm.
/// </summary>
internal static class DyscLibC
{
#if ANDROID
    internal const string Name = "libc.so";
#else
    internal const string Name = "libc";
#endif
}
