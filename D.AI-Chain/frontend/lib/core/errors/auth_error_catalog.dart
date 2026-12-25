import 'app_exception.dart';

class AuthErrorInfo {
  const AuthErrorInfo({
    required this.code,
    required this.title,
    required this.userMessage,
    required this.technicalDetails,
    required this.suggestedAction,
    this.httpStatus,
  });

  final String code;
  final String title;
  final String userMessage;
  final String technicalDetails;
  final String suggestedAction;
  final int? httpStatus;
}

/// Catálogo canônico de estados de erro de autenticação e sessão (A11).
/// Centraliza mensagens honestas, códigos HTTP e ações de remediação recomendadas.
class AuthErrorCatalog {
  static const Map<String, AuthErrorInfo> _catalog = {
    'unauthorized': AuthErrorInfo(
      code: 'unauthorized',
      title: 'Credenciais Inválidas',
      userMessage:
          'O e-mail ou senha informados estão incorretos, ou a sessão atual expirou.',
      technicalDetails:
          'HTTP 401 Unauthorized retornado por /Session/login ou /Session/me.',
      suggestedAction:
          'Verifique a digitação da sua senha ou realize um novo login.',
      httpStatus: 401,
    ),
    'forbidden': AuthErrorInfo(
      code: 'forbidden',
      title: 'Acesso Não Autorizado',
      userMessage: 'Sua conta não possui permissão para executar esta operação.',
      technicalDetails: 'HTTP 403 Forbidden retornado pelo Orquestrador.',
      suggestedAction:
          'Contate os administradores do sistema se acreditar que isto é um erro.',
      httpStatus: 403,
    ),
    'not_found': AuthErrorInfo(
      code: 'not_found',
      title: 'Usuário Não Encontrado',
      userMessage: 'Não foi possível localizar o cadastro solicitado no sistema.',
      technicalDetails:
          'HTTP 404 Not Found retornado na busca por ID de usuário.',
      suggestedAction:
          'Confirme se o e-mail de acesso foi digitado corretamente.',
      httpStatus: 404,
    ),
    'email_conflict': AuthErrorInfo(
      code: 'email_conflict',
      title: 'E-mail Já Cadastrado',
      userMessage:
          'O endereço de e-mail informado já possui uma conta ativa no ecossistema.',
      technicalDetails:
          'HTTP 409 Conflict retornado pelo endpoint /Session/register.',
      suggestedAction:
          'Faça login com sua senha existente ou utilize outro endereço de e-mail.',
      httpStatus: 409,
    ),
    'rate_limit': AuthErrorInfo(
      code: 'rate_limit',
      title: 'Muitas Tentativas',
      userMessage:
          'Detectamos muitas tentativas consecutivas de acesso em curto intervalo.',
      technicalDetails:
          'HTTP 429 Too Many Requests emitido pelas políticas de proteção contra força bruta.',
      suggestedAction:
          'Aguarde alguns minutos antes de tentar realizar o login novamente.',
      httpStatus: 429,
    ),
    'timeout': AuthErrorInfo(
      code: 'timeout',
      title: 'Tempo Limite Esgotado',
      userMessage:
          'O servidor do Orquestrador demorou muito para responder à solicitação.',
      technicalDetails:
          'Timeout de conexão atingido (limite padrão de 15 segundos).',
      suggestedAction:
          'Verifique a sua conexão com a internet e tente novamente.',
      httpStatus: 408,
    ),
    'connection_error': AuthErrorInfo(
      code: 'connection_error',
      title: 'Falha de Conexão com o Nó',
      userMessage:
          'Não foi possível estabelecer contato com a API do Orquestrador (:5001).',
      technicalDetails:
          'Falha de socket, DNS, CORS ou servidor local inativo (offline).',
      suggestedAction:
          'Verifique se o container docker do Orquestrador está em execução.',
    ),
    'server_error': AuthErrorInfo(
      code: 'server_error',
      title: 'Instabilidade no Servidor',
      userMessage:
          'Ocorreu uma falha interna nos serviços do Orquestrador ao processar os dados.',
      technicalDetails:
          'HTTP 500+ Internal Server Error capturado na camada de controle C#.',
      suggestedAction:
          'Tente novamente em instantes. A equipe de engenharia foi notificada.',
      httpStatus: 500,
    ),
  };

  /// Mapeia uma exceção de API ou código de erro para [AuthErrorInfo] com fallback seguro.
  static AuthErrorInfo resolve(dynamic error) {
    if (error is ApiException) {
      if (error.isUnauthorized) return _catalog['unauthorized']!;
      if (error.isForbidden) return _catalog['forbidden']!;
      if (error.isNotFound) return _catalog['not_found']!;
      if (error.statusCode == 409) return _catalog['email_conflict']!;
      if (error.statusCode == 429) return _catalog['rate_limit']!;
      if (error.isServerError) return _catalog['server_error']!;
      if (error is NetworkTimeoutException) return _catalog['timeout']!;
      if (error.code != null && _catalog.containsKey(error.code)) {
        return _catalog[error.code]!;
      }
    }

    if (error is String && _catalog.containsKey(error)) {
      return _catalog[error]!;
    }

    return const AuthErrorInfo(
      code: 'unknown_error',
      title: 'Erro Inesperado',
      userMessage:
          'Ocorreu uma falha não identificada durante a operação de autenticação.',
      technicalDetails: 'Exceção genérica capturada na camada de apresentação.',
      suggestedAction: 'Tente recarregar a página ou refazer a operação.',
    );
  }

  static List<AuthErrorInfo> get all => _catalog.values.toList();
}
