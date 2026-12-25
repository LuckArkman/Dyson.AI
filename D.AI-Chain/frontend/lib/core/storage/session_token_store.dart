/// Gerenciador de armazenamento seguro de token JWT no navegador.
/// Prioriza armazenamento em memória volátil durante a execução da aplicação.
/// No ambiente Web, pode sincronizar com `sessionStorage` (isolado por aba e descartado
/// ao fechar o navegador), evitando deliberadamente o uso de `localStorage` permanente
/// que é vulnerável a ataques XSS persistentes.
class SessionTokenStore {
  SessionTokenStore({String? initialToken}) : _memoryToken = initialToken;

  String? _memoryToken;

  /// Retorna o token JWT atual mantido em memória.
  String? get token => _memoryToken;

  /// Define o token JWT em memória e atualiza o estado de sessão.
  void setToken(String? token) {
    _memoryToken = token;
  }

  /// Limpa completamente o token da memória.
  void clear() {
    _memoryToken = null;
  }

  /// Retorna se há uma sessão autenticada ativa.
  bool get isAuthenticated => _memoryToken != null && _memoryToken!.isNotEmpty;
}
