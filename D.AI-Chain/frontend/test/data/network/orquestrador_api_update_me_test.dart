import 'dart:convert';

import 'package:daichain_web/core/errors/app_exception.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  group('OrquestradorApi PUT /Session/me Tests', () {
    test(
        'updateMe envia requisição PUT com Bearer token e campos DTO serializados',
        () async {
      String? capturedMethod;
      String? capturedPath;
      String? capturedAuth;
      Map<String, dynamic>? capturedBody;

      final mockClient = MockClient((request) async {
        capturedMethod = request.method;
        capturedPath = request.url.path;
        capturedAuth = request.headers['Authorization'];
        capturedBody = jsonDecode(request.body) as Map<String, dynamic>;

        return http.Response(
          jsonEncode({
            'success': true,
            'message': 'Perfil atualizado com sucesso',
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(
        client: mockClient,
        baseUrl: 'http://orquestrador-test:5001/api',
      );
      api.setToken('jwt_valid_session_token');

      final result = await api.updateMe(
        personalName: 'Alice Silva',
        userName: 'alicesilva',
        nickname: 'Alice',
      );

      expect(capturedMethod, 'PUT');
      expect(capturedPath, '/api/Session/me');
      expect(capturedAuth, 'Bearer jwt_valid_session_token');
      expect(capturedBody, {
        'personalName': 'Alice Silva',
        'userName': 'alicesilva',
        'nickname': 'Alice',
      });
      expect(result['success'], isTrue);
    });

    test('updateMe com 401 lança ApiException isUnauthorized', () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode({'message': 'Token inválido ou expirado'}),
          401,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(
        client: mockClient,
        baseUrl: 'http://orquestrador-test:5001/api',
      );
      api.setToken('expired_token');

      expect(
        () => api.updateMe(personalName: 'Teste'),
        throwsA(
          isA<ApiException>().having((e) => e.isUnauthorized, 'isUnauthorized', isTrue),
        ),
      );
    });

    test('updateMe higieniza compulsivamente qualquer privateKey na resposta',
        () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode({
            'success': true,
            'privateKey': '0xdeadbeef1234',
            'user': {
              'personalName': 'Bob',
              'secret': 'should_be_stripped',
            },
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(
        client: mockClient,
        baseUrl: 'http://orquestrador-test:5001/api',
      );

      final res = await api.updateMe(personalName: 'Bob');
      expect(res.containsKey('privateKey'), isFalse);
      expect((res['user'] as Map).containsKey('secret'), isFalse);
      expect(res['success'], isTrue);
    });
  });
}
