import 'dart:convert';
import 'package:daichain_web/core/network/chain_id_guard.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;

class MockHttpClient extends http.BaseClient {
  MockHttpClient(this._handler);
  final Future<http.StreamedResponse> Function(http.BaseRequest request) _handler;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) => _handler(request);
}

void main() {
  group('ChainIdGuard Pure Evaluation Tests', () {
    final guard = ChainIdGuard();

    test('Avalia positivamente o Chain ID canônico 0xAE7 (2791)', () {
      final state1 = guard.evaluateChainId('0xAE7');
      expect(state1.status, equals(ChainNetworkStatus.matched));
      expect(state1.isMatched, isTrue);
      expect(state1.isMismatch, isFalse);
      expect(state1.detectedChainId, equals('0xAE7'));

      final state2 = guard.evaluateChainId('0xae7');
      expect(state2.status, equals(ChainNetworkStatus.matched));

      final state3 = guard.evaluateChainId(2791);
      expect(state3.status, equals(ChainNetworkStatus.matched));
    });

    test('Detecta mismatch com Chain ID antigo de teste 0x270F (9999)', () {
      final state = guard.evaluateChainId('0x270F');
      expect(state.status, equals(ChainNetworkStatus.mismatch));
      expect(state.isMismatch, isTrue);
      expect(state.detectedChainId, equals('0x270F'));
      expect(state.errorMessage, contains('Rede incompatível'));
    });

    test('Detecta mismatch com Chain ID legado 1111 do MainnetController', () {
      final state = guard.evaluateChainId(1111);
      expect(state.status, equals(ChainNetworkStatus.mismatch));
      expect(state.isMismatch, isTrue);
      expect(state.detectedChainId, equals('0x457'));
    });
  });

  group('ChainIdGuard RPC Network Tests', () {
    test('RPC retornando 0xAE7 resulta em status matched', () async {
      final mockClient = MockHttpClient((request) async {
        final body = jsonEncode({
          'jsonrpc': '2.0',
          'id': 1,
          'result': '0xAE7',
        });
        return http.StreamedResponse(
          Stream.value(utf8.encode(body)),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final guard = ChainIdGuard(httpClient: mockClient);
      final state = await guard.verifyNodeNetwork(rpcUrl: 'http://mock-rpc:5097');

      expect(state.status, equals(ChainNetworkStatus.matched));
      expect(state.detectedChainId, equals('0xAE7'));
    });

    test('RPC retornando 0x270f resulta em status mismatch', () async {
      final mockClient = MockHttpClient((request) async {
        final body = jsonEncode({
          'jsonrpc': '2.0',
          'id': 1,
          'result': '0x270f',
        });
        return http.StreamedResponse(
          Stream.value(utf8.encode(body)),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final guard = ChainIdGuard(httpClient: mockClient);
      final state = await guard.verifyNodeNetwork(rpcUrl: 'http://mock-rpc:5097');

      expect(state.status, equals(ChainNetworkStatus.mismatch));
      expect(state.detectedChainId, equals('0x270F'));
    });

    test('RPC offline ou inacessível resulta em status offline sem crash', () async {
      final mockClient = MockHttpClient((request) async {
        throw http.ClientException('Falha de conexão com nó');
      });

      final guard = ChainIdGuard(httpClient: mockClient);
      final state = await guard.verifyNodeNetwork(rpcUrl: 'http://unreachable-rpc:5097');

      expect(state.status, equals(ChainNetworkStatus.offline));
      expect(state.isOffline, isTrue);
      expect(state.errorMessage, contains('Nó Aethos offline'));
    });
  });
}
