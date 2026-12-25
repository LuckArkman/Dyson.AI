using System;
using System.IO;
using System.Threading;
using Microsoft.Data.Sqlite;

namespace Dyson.AI.Services;

/// <summary>
/// Abertura única de SQLite. Microsoft.Data.Sqlite só executa uma instrução por comando.
/// Em NTFS/FUSE, WAL pode falhar (Error 10) e writers concorrentes dão Error 5 (locked).
/// </summary>
internal static class SqliteUtil
{
    private static readonly object Gate = new();

    public static string ConnectionString(string dbPath) =>
        new SqliteConnectionStringBuilder
        {
            DataSource = dbPath,
            Mode = SqliteOpenMode.ReadWriteCreate,
            Cache = SqliteCacheMode.Private,
            Pooling = false,
            DefaultTimeout = 15
        }.ToString();

    public static SqliteConnection Open(string dbPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(dbPath);
        SQLitePCL.Batteries_V2.Init();

        string? dir = Path.GetDirectoryName(dbPath);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        RecoverUnusable(dbPath);

        try
        {
            return OpenConfigured(dbPath, wal: true);
        }
        catch (SqliteException ex) when (ex.SqliteErrorCode is 10 or 11 or 14)
        {
            Console.WriteLine($"[SQLite] WAL falhou ({ex.Message}) — journal DELETE.");
            DeleteSidecars(dbPath, deleteDb: false);
            return OpenConfigured(dbPath, wal: false);
        }
    }

    public static void Exec(SqliteConnection conn, string sql) =>
        Exec(conn, sql, Array.Empty<(string, object)>());

    public static void Exec(SqliteConnection conn, string sql, params (string name, object value)[] args)
    {
        SqliteException? last = null;
        for (int attempt = 0; attempt < 8; attempt++)
        {
            try
            {
                lock (Gate)
                {
                    using var cmd = conn.CreateCommand();
                    cmd.CommandText = sql;
                    cmd.CommandTimeout = 15;
                    foreach (var (name, value) in args)
                        cmd.Parameters.AddWithValue(name, value);
                    cmd.ExecuteNonQuery();
                    return;
                }
            }
            catch (SqliteException ex) when (ex.SqliteErrorCode is 5 or 6)
            {
                last = ex;
                Thread.Sleep(40 << attempt);
            }
        }

        throw last!;
    }

    private static SqliteConnection OpenConfigured(string dbPath, bool wal)
    {
        var conn = OpenRaw(dbPath);
        try
        {
            Exec(conn, "PRAGMA busy_timeout=15000;");
            using (var cmd = conn.CreateCommand())
            {
                cmd.CommandText = wal ? "PRAGMA journal_mode=WAL;" : "PRAGMA journal_mode=DELETE;";
                cmd.CommandTimeout = 15;
                string mode = cmd.ExecuteScalar()?.ToString() ?? "?";
                Console.WriteLine($"[SQLite] journal_mode={mode}");
            }
            Exec(conn, "PRAGMA synchronous=NORMAL;");
            Exec(conn, "PRAGMA temp_store=MEMORY;");
            Exec(conn, "PRAGMA foreign_keys=ON;");
            return conn;
        }
        catch
        {
            conn.Dispose();
            throw;
        }
    }

    private static SqliteConnection OpenRaw(string dbPath)
    {
        var conn = new SqliteConnection(ConnectionString(dbPath));
        try
        {
            conn.Open();
            return conn;
        }
        catch (SqliteException ex)
        {
            conn.Dispose();
            throw new InvalidOperationException(
                $"SQLite não abriu '{dbPath}': {ex.Message}. " +
                "Outra instância do node pode ter o ficheiro bloqueado.",
                ex);
        }
    }

    private static void RecoverUnusable(string dbPath)
    {
        bool emptyDb = File.Exists(dbPath) && new FileInfo(dbPath).Length == 0;
        bool badHeader = HasUnusableHeader(dbPath);
        if (!emptyDb && !badHeader)
            return;

        Console.WriteLine(
            $"[SQLite] '{dbPath}' inutilizável " +
            $"(emptyDb={emptyDb}, badHeader={badHeader}) — a recriar.");
        DeleteSidecars(dbPath, deleteDb: true);
    }

    private static bool HasUnusableHeader(string dbPath)
    {
        if (!File.Exists(dbPath))
            return false;
        try
        {
            using var fs = new FileStream(dbPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            if (fs.Length < 100)
                return fs.Length > 0;
            Span<byte> hdr = stackalloc byte[100];
            if (fs.Read(hdr) < 100)
                return true;
            int enc = (hdr[56] << 24) | (hdr[57] << 16) | (hdr[58] << 8) | hdr[59];
            return enc is not (1 or 2 or 3);
        }
        catch (IOException)
        {
            return true;
        }
    }

    private static void DeleteSidecars(string dbPath, bool deleteDb)
    {
        foreach (string? path in new[] { dbPath + "-wal", dbPath + "-shm", dbPath + "-journal", deleteDb ? dbPath : null })
        {
            if (string.IsNullOrEmpty(path) || !File.Exists(path))
                continue;
            try
            {
                File.Delete(path);
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException(
                    $"SQLite não conseguiu apagar '{path}': {ex.Message}. Feche o processo que usa o ficheiro.",
                    ex);
            }
        }
    }
}
