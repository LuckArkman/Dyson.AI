import 'dart:convert';
import 'package:daichain_web/core/errors/app_exception.dart';
import 'package:daichain_web/core/storage/session_token_store.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;

class MockHttpClient extends http.BaseClient {
  MockHttpClient(this._handler);
  final Future<http.StreamedResponse> Function(http.BaseRequest request) _handler;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) => _handler(request);
}

void main() {
  group('AuthRepository Tests', () {
    test('login com sucesso armazena token em memória e autentica', () async {
      final mockClient = MockHttpClient((request) async {
        if (request.url.path.endsWith('/Session/login')) {
          return http.StreamedResponse(
            Stream.value(utf8.encode(jsonEncode({'token': 'jwt_alice_valid_token'}))),
            200,
            headers: {'content-type': 'application/json'},
          );
        }
        if (request.url.path.endsWith('/Session/me')) {
          return http.StreamedResponse(
            Stream.value(utf8.encode(jsonEncode({
              'id': 'usr_1',
              'name': 'Alice',
              'email': 'alice@example.com',
            }))),
            200,
            headers: {'content-type': 'application/json'},
          );
        }
        throw UnimplementedError();
      });

      final tokenStore = SessionTokenStore();
      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      final repo = AuthRepository(api: api, tokenStore: tokenStore);

      final state = await repo.login(
        email: 'alice@example.com',
        password: 'password123',
      );

      expect(state.status, equals(AuthStatus.authenticated));
      expect(state.token, equals('jwt_alice_valid_token'));
      expect(tokenStore.token, equals('jwt_alice_valid_token'));
      expect(state.user?['name'], equals('Alice'));
    });

    test('login com credenciais inválidas (resposta nula) lança ApiException 401',
        () async {
      final mockClient = MockHttpClient((request) async {
        return http.StreamedResponse(
          Stream.value(utf8.encode('null')),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final tokenStore = SessionTokenStore();
      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      final repo = AuthRepository(api: api, tokenStore: tokenStore);

      expect(
        () => repo.login(email: 'wrong@test.com', password: 'bad'),
        throwsA(isA<ApiException>()
            .having((e) => e.statusCode, 'statusCode', 401)
            .having((e) => e.code, 'code', 'unauthorized')),
      );
      expect(tokenStore.token, isNull);
    });

    test('register com e-mail duplicado lança ApiException com code email_conflict',
        () async {
      final mockClient = MockHttpClient((request) async {
        return http.StreamedResponse(
          Stream.value(utf8.encode(jsonEncode({'message': 'E-mail já cadastrado'}))),
          409,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      final repo = AuthRepository(api: api);

      expect(
        () => repo.register(
          name: 'Bob',
          email: 'duplicate@test.com',
          password: 'password123',
        ),
        throwsA(isA<ApiException>()
            .having((e) => e.statusCode, 'statusCode', 409)
            .having((e) => e.code, 'code', 'email_conflict')),
      );
    });

    test('logout limpa token em memória e no cliente HTTP', () async {
      final tokenStore = SessionTokenStore(initialToken: 'existing_token');
      final api = OrquestradorApi(baseUrl: 'http://test:5001/api');
      api.setToken('existing_token');
      final repo = AuthRepository(api: api, tokenStore: tokenStore);

      expect(tokenStore.isAuthenticated, isTrue);
      expect(api.token, equals('existing_token'));

      repo.logout();

      expect(tokenStore.isAuthenticated, isFalse);
      expect(tokenStore.token, isNull);
      expect(api.token, isNull);
    });
  });
}
