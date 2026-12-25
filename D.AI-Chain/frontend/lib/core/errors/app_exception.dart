class AppException implements Exception {
  AppException(this.message, {this.code});

  final String message;
  final String? code;

  @override
  String toString() => 'AppException($code): $message';
}

class DomainError extends AppException {
  DomainError(super.message, {super.code});
}

class NetworkException extends AppException {
  NetworkException([super.message = 'Falha de comunicação de rede', String? code])
      : super(code: code ?? 'network_error');
}

class ApiException extends AppException {
  ApiException(super.message, {super.code, this.statusCode});

  final int? statusCode;

  bool get isUnauthorized => statusCode == 401;
  bool get isForbidden => statusCode == 403;
  bool get isNotFound => statusCode == 404;
  bool get isServerError => statusCode != null && statusCode! >= 500;
}

class NetworkTimeoutException extends ApiException {
  NetworkTimeoutException([super.message = 'Tempo limite de conexão esgotado'])
      : super(code: 'timeout', statusCode: 408);
}
