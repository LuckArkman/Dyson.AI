import 'dart:convert';
import 'package:daichain_web/core/errors/app_exception.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;

class MockHttpClient extends http.BaseClient {
  MockHttpClient(this._handler);
  final Future<http.StreamedResponse> Function(http.BaseRequest request) _handler;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) => _handler(request);
}

void main() {
  group('OrquestradorApi stripPrivateKeys Sanitization Tests', () {
    test('stripPrivateKeys remove chaves privadas em múltiplos níveis e listas', () {
      final input = {
        'PublicKey': '0xABC123',
        'PrivateKey': '0xSUPER_SECRET_1',
        'privateKey': '0xSUPER_SECRET_2',
        'seed': 'abandon abandon abandon',
        'mnemonic': 'apple banana cherry',
        'nested': {
          'private_key': '0xNESTED_SECRET',
          'secret': 'VERY_SECRET',
          'balance': 100,
          'status': 'active',
        },
        'keysList': [
          {'privateKey': 'x', 'name': 'key1'},
          {'PrivateKey': 'y', 'name': 'key2'},
        ],
      };

      final cleaned = OrquestradorApi.stripPrivateKeys(input) as Map<String, dynamic>;

      expect(cleaned.containsKey('PublicKey'), isTrue);
      expect(cleaned['PublicKey'], equals('0xABC123'));
      expect(cleaned.containsKey('PrivateKey'), isFalse);
      expect(cleaned.containsKey('privateKey'), isFalse);
      expect(cleaned.containsKey('seed'), isFalse);
      expect(cleaned.containsKey('mnemonic'), isFalse);

      final nested = cleaned['nested'] as Map<String, dynamic>;
      expect(nested.containsKey('private_key'), isFalse);
      expect(nested.containsKey('secret'), isFalse);
      expect(nested['balance'], equals(100));
      expect(nested['status'], equals('active'));

      final list = cleaned['keysList'] as List;
      for (final item in list) {
        expect((item as Map).containsKey('privateKey'), isFalse);
        expect(item.containsKey('PrivateKey'), isFalse);
        expect(item.containsKey('name'), isTrue);
      }
    });

    test('createWallet remove completamente PrivateKey mesmo com 200 OK do backend',
        () async {
      final mockClient = MockHttpClient((request) async {
        expect(request.url.path, endsWith('/Wallet/create'));
        final body = jsonEncode({
          'Address': '0x71C...49A',
          'PublicKey': '0x04F...123',
          'PrivateKey': '0x9999999999999999999999999999999999999999999999999999999999999999',
        });
        return http.StreamedResponse(
          Stream.value(utf8.encode(body)),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      final res = await api.createWallet();

      expect(res['Address'], equals('0x71C...49A'));
      expect(res['PublicKey'], equals('0x04F...123'));
      expect(res.containsKey('PrivateKey'), isFalse);
      expect(res.containsKey('privateKey'), isFalse);
    });
  });

  group('OrquestradorApi Auth & Header Tests', () {
    test('login extrai e armazena JWT nas chamadas subsequentes', () async {
      var callCount = 0;
      final mockClient = MockHttpClient((request) async {
        callCount++;
        if (request.url.path.endsWith('/Session/login')) {
          return http.StreamedResponse(
            Stream.value(utf8.encode(jsonEncode({'token': 'jwt_secret_token_123'}))),
            200,
            headers: {'content-type': 'application/json'},
          );
        }
        if (request.url.path.endsWith('/Session/me')) {
          expect(request.headers['authorization'], equals('Bearer jwt_secret_token_123'));
          return http.StreamedResponse(
            Stream.value(utf8.encode(jsonEncode({'id': 'u1', 'name': 'Alice'}))),
            200,
            headers: {'content-type': 'application/json'},
          );
        }
        throw UnimplementedError();
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      final loginData = await api.login(email: 'alice@test.com', password: 'pwd');
      expect(loginData, isNotNull);
      expect(api.token, equals('jwt_secret_token_123'));

      final meData = await api.me();
      expect(meData['name'], equals('Alice'));
      expect(callCount, equals(2));
    });

    test('transfer injeta Idempotency-Key quando fornecida', () async {
      final mockClient = MockHttpClient((request) async {
        expect(request.url.path, endsWith('/Wallet/transfer'));
        expect(request.headers['idempotency-key'], equals('idemp-key-999'));
        return http.StreamedResponse(
          Stream.value(utf8.encode(jsonEncode({'txHash': '0xTX123'}))),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      final res = await api.transfer(
        fromAddress: '0x1',
        toAddress: '0x2',
        amount: 50,
        idempotencyKey: 'idemp-key-999',
      );
      expect(res['txHash'], equals('0xTX123'));
    });
  });

  group('OrquestradorApi Error & Timeout Mapping Tests', () {
    test('401 lança ApiException com code unauthorized e isUnauthorized', () async {
      final mockClient = MockHttpClient((request) async {
        return http.StreamedResponse(
          Stream.value(utf8.encode(jsonEncode({'error': 'Token inválido'}))),
          401,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      expect(
        () => api.me(),
        throwsA(isA<ApiException>()
            .having((e) => e.statusCode, 'statusCode', 401)
            .having((e) => e.code, 'code', 'unauthorized')
            .having((e) => e.isUnauthorized, 'isUnauthorized', isTrue)),
      );
    });

    test('403 lança ApiException com code forbidden e isForbidden', () async {
      final mockClient = MockHttpClient((request) async {
        return http.StreamedResponse(
          Stream.value(utf8.encode('Acesso negado')),
          403,
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      expect(
        () => api.balance('0x123'),
        throwsA(isA<ApiException>()
            .having((e) => e.statusCode, 'statusCode', 403)
            .having((e) => e.code, 'code', 'forbidden')
            .having((e) => e.isForbidden, 'isForbidden', isTrue)),
      );
    });

    test('404 lança ApiException com code not_found e isNotFound', () async {
      final mockClient = MockHttpClient((request) async {
        return http.StreamedResponse(
          Stream.value(utf8.encode('Carteira não encontrada')),
          404,
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      expect(
        () => api.getPaymentRequest('pr-invalid'),
        throwsA(isA<ApiException>()
            .having((e) => e.statusCode, 'statusCode', 404)
            .having((e) => e.code, 'code', 'not_found')
            .having((e) => e.isNotFound, 'isNotFound', isTrue)),
      );
    });

    test('500 lança ApiException com code server_error e isServerError', () async {
      final mockClient = MockHttpClient((request) async {
        return http.StreamedResponse(
          Stream.value(utf8.encode('Falha interna do banco')),
          500,
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      expect(
        () => api.history('0x123'),
        throwsA(isA<ApiException>()
            .having((e) => e.statusCode, 'statusCode', 500)
            .having((e) => e.code, 'code', 'server_error')
            .having((e) => e.isServerError, 'isServerError', isTrue)),
      );
    });

    test('Timeout lança NetworkTimeoutException', () async {
      final mockClient = MockHttpClient((request) async {
        await Future.delayed(const Duration(milliseconds: 100));
        return http.StreamedResponse(
          Stream.value(utf8.encode('{}')),
          200,
        );
      });

      final api = OrquestradorApi(
        client: mockClient,
        baseUrl: 'http://test:5001/api',
        timeout: const Duration(milliseconds: 10),
      );

      expect(
        () => api.createWallet(),
        throwsA(isA<NetworkTimeoutException>()
            .having((e) => e.statusCode, 'statusCode', 408)
            .having((e) => e.code, 'code', 'timeout')),
      );
    });
  });
}
