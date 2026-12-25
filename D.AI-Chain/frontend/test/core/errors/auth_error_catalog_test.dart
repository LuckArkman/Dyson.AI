import 'package:daichain_web/core/errors/app_exception.dart';
import 'package:daichain_web/core/errors/auth_error_catalog.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('AuthErrorCatalog (A11)', () {
    test('catalog contains all primary auth error definitions with complete metadata', () {
      final allErrors = AuthErrorCatalog.all;
      expect(allErrors.length, greaterThanOrEqualTo(8));

      for (final error in allErrors) {
        expect(error.code.isNotEmpty, isTrue);
        expect(error.title.isNotEmpty, isTrue);
        expect(error.userMessage.isNotEmpty, isTrue);
        expect(error.technicalDetails.isNotEmpty, isTrue);
        expect(error.suggestedAction.isNotEmpty, isTrue);
      }
    });

    test('resolves HTTP 401 to unauthorized', () {
      final ex = ApiException('Invalid credentials', statusCode: 401);
      final info = AuthErrorCatalog.resolve(ex);

      expect(info.code, 'unauthorized');
      expect(info.httpStatus, 401);
      expect(info.title, 'Credenciais Inválidas');
      expect(info.technicalDetails, contains('401 Unauthorized'));
    });

    test('resolves HTTP 403 to forbidden', () {
      final ex = ApiException('Forbidden', statusCode: 403);
      final info = AuthErrorCatalog.resolve(ex);

      expect(info.code, 'forbidden');
      expect(info.httpStatus, 403);
      expect(info.title, 'Acesso Não Autorizado');
    });

    test('resolves HTTP 404 to not_found', () {
      final ex = ApiException('User not found', statusCode: 404);
      final info = AuthErrorCatalog.resolve(ex);

      expect(info.code, 'not_found');
      expect(info.httpStatus, 404);
      expect(info.title, 'Usuário Não Encontrado');
    });

    test('resolves HTTP 409 to email_conflict', () {
      final ex = ApiException('Email already exists', statusCode: 409);
      final info = AuthErrorCatalog.resolve(ex);

      expect(info.code, 'email_conflict');
      expect(info.httpStatus, 409);
      expect(info.title, 'E-mail Já Cadastrado');
    });

    test('resolves HTTP 429 to rate_limit', () {
      final ex = ApiException('Too many requests', statusCode: 429);
      final info = AuthErrorCatalog.resolve(ex);

      expect(info.code, 'rate_limit');
      expect(info.httpStatus, 429);
      expect(info.title, 'Muitas Tentativas');
    });

    test('resolves HTTP 500 to server_error', () {
      final ex = ApiException('Internal error', statusCode: 500);
      final info = AuthErrorCatalog.resolve(ex);

      expect(info.code, 'server_error');
      expect(info.httpStatus, 500);
      expect(info.title, 'Instabilidade no Servidor');
    });

    test('resolves NetworkTimeoutException to timeout', () {
      final ex = NetworkTimeoutException('Connection timed out');
      final info = AuthErrorCatalog.resolve(ex);

      expect(info.code, 'timeout');
      expect(info.title, 'Tempo Limite Esgotado');
    });

    test('resolves string keys directly from catalog', () {
      final info = AuthErrorCatalog.resolve('connection_error');
      expect(info.code, 'connection_error');
      expect(info.title, 'Falha de Conexão com o Nó');
    });

    test('resolves unknown errors to fallback without throwing', () {
      final info = AuthErrorCatalog.resolve(Exception('Something random'));
      expect(info.code, 'unknown_error');
      expect(info.title, 'Erro Inesperado');
      expect(info.suggestedAction.isNotEmpty, isTrue);
    });
  });
}
