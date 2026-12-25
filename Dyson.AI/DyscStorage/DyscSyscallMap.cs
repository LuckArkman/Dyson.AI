using System;

namespace Galileu.Node.DyscStorage
{
    /// <summary>
    /// O Kernel DYSC roda em total isolamento e não possui sockets TCP nativos por segurança.
    /// Para que o modelo possa acessar a internet, ele interage com a DyscSyscallMap.
    /// O modelo "sonha" com um token especial de syscall, o Kernel intercepta e traduz
    /// nesta enumeração para enviar ao Galileu Node (hospedeiro externo).
    /// </summary>
    public enum DyscSyscallType : byte
    {
        None = 0,
        
        // ─── Network & Internet ────────────────────────
        WebSearch = 10,         // Dispara busca no Google/Bing
        FetchUrl = 11,          // Executa HTTP GET e extrai o texto do DOM
        
        // ─── Local Database ────────────────────────────
        QuerySqlite = 20,       // Pesquisa no banco de memórias do Galileu
        
        // ─── OS Operations ─────────────────────────────
        ExecuteCode = 30        // Sandbox para execução de código Python gerado pelo modelo
    }

    /// <summary>
    /// Representa a requisição disparada do Kernel para o C# Hospedeiro.
    /// </summary>
    public struct DyscSyscallRequest
    {
        public DyscSyscallType Type;
        public string Parameters; // Ex: "notícias sobre astronomia" ou "https://exemplo.com"
        public string SessionId;  // A sessão do Kernel que aguarda o retorno

        public DyscSyscallRequest(DyscSyscallType type, string parameters, string sessionId)
        {
            Type = type;
            Parameters = parameters;
            SessionId = sessionId;
        }
    }

    /// <summary>
    /// Mapeia Token IDs (vocabulário) da Rede Neural para Syscalls de hardware.
    /// </summary>
    public static class DyscSyscallMapper
    {
        // Neste exemplo arquitetural, digamos que os Tokens de 1000 a 1010 são reservados para Skills.
        public static bool TryParseSyscall(int tokenId, string buffer, string currentSessionId, out DyscSyscallRequest request)
        {
            // Na prática, isso leria o `buffer` (os tokens anteriores gerados)
            // para extrair o parâmetro passado entre parênteses. 
            // Ex: <CALL_SEARCH>("Notícias")
            
            if (tokenId == 1000) // Token especial para "Buscar Web"
            {
                request = new DyscSyscallRequest(DyscSyscallType.WebSearch, buffer, currentSessionId);
                return true;
            }
            if (tokenId == 1001) // Token especial para "Ler URL"
            {
                request = new DyscSyscallRequest(DyscSyscallType.FetchUrl, buffer, currentSessionId);
                return true;
            }

            request = default;
            return false;
        }
    }
}
