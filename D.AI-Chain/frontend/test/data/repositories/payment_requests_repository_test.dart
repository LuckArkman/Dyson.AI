import 'dart:convert';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/payment_requests_repository.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;

class MockHttpClient extends http.BaseClient {
  MockHttpClient(this._handler);
  final Future<http.StreamedResponse> Function(http.BaseRequest request) _handler;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) => _handler(request);
}

void main() {
  group('PaymentRequestsRepository Tests (Sprint 16 • W10 & W11)', () {
    test('createPaymentRequest envia payload correto e mapeia DTO para modelo de domínio',
        () async {
      final mockClient = MockHttpClient((request) async {
        expect(request.method, equals('POST'));
        expect(request.url.path, endsWith('/payment-requests'));

        return http.StreamedResponse(
          Stream.value(utf8.encode(jsonEncode({
            'id': 'req-999',
            'payeeAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
            'amount': 150.0,
            'currency': 'DTC',
            'memo': 'Assinatura Mensal',
            'status': 'pending',
            'createdAt': '2026-10-26T12:00:00Z',
          }))),
          200,
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      final repo = PaymentRequestsRepository(api: api);

      final result = await repo.createPaymentRequest(
        payeeAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
        amount: 150.0,
        memo: 'Assinatura Mensal',
      );

      expect(result.id, equals('req-999'));
      expect(result.amount, equals(150.0));
      expect(result.memo, equals('Assinatura Mensal'));
      expect(result.isPending, isTrue);
    });

    test('cancelPaymentRequest atualiza o status para cancelled', () async {
      final mockClient = MockHttpClient((request) async {
        expect(request.method, equals('POST'));
        expect(request.url.path, endsWith('/payment-requests/req-999/cancel'));

        return http.StreamedResponse(
          Stream.value(utf8.encode(jsonEncode({
            'id': 'req-999',
            'payeeAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
            'amount': 150.0,
            'status': 'cancelled',
            'updatedAt': '2026-10-26T12:10:00Z',
          }))),
          200,
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      final repo = PaymentRequestsRepository(api: api);

      final result = await repo.cancelPaymentRequest('req-999');

      expect(result.id, equals('req-999'));
      expect(result.isCancelled, isTrue);
      expect(result.statusLabel, equals('Cancelado'));
    });

    test('paymentRequestStatus consulta status pontual da cobrança', () async {
      final mockClient = MockHttpClient((request) async {
        expect(request.method, equals('GET'));
        expect(request.url.path, endsWith('/payment-requests/req-999/status'));

        return http.StreamedResponse(
          Stream.value(utf8.encode(jsonEncode({
            'found': true,
            'id': 'req-999',
            'status': 'completed',
            'amount': 150.0,
            'currency': 'DTC',
          }))),
          200,
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      final repo = PaymentRequestsRepository(api: api);

      final status = await repo.paymentRequestStatus('req-999');

      expect(status['found'], isTrue);
      expect(status['status'], equals('completed'));
    });

    test('createPaymentKey gera chave de uso único e retorna destino', () async {
      final mockClient = MockHttpClient((request) async {
        expect(request.method, equals('POST'));
        expect(request.url.path, endsWith('/payment-keys'));

        return http.StreamedResponse(
          Stream.value(utf8.encode(jsonEncode({
            'id': 'key-abc',
            'key': 'fedcba9876543210fedcba98',
            'label': 'Doação Lab',
            'destinationAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
            'maxAmount': 50.0,
            'createdAt': '2026-10-26T12:00:00Z',
          }))),
          200,
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      final repo = PaymentRequestsRepository(api: api);

      final key = await repo.createPaymentKey(
        label: 'Doação Lab',
        destinationAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
        maxAmount: 50.0,
      );

      expect(key.id, equals('key-abc'));
      expect(key.key, equals('fedcba9876543210fedcba98'));
      expect(key.destinationAddress, equals('0x71C634C2447934366130ef50c1E21980327f3B29'));
      expect(key.maxAmount, equals(50.0));
      expect(key.redeemed, isFalse);
    });

    test('resolvePaymentKey funciona de forma anônima (AllowAnonymous) sem token',
        () async {
      final mockClient = MockHttpClient((request) async {
        expect(request.method, equals('POST'));
        expect(request.url.path, endsWith('/payment-keys/resolve'));

        final body = jsonDecode((request as http.Request).body);
        expect(body['key'], equals('fedcba9876543210fedcba98'));

        return http.StreamedResponse(
          Stream.value(utf8.encode(jsonEncode({
            'id': 'key-abc',
            'destinationAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
            'maxAmount': 50.0,
            'redeemed': false,
            'label': 'Chave Fornecedor',
          }))),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        );
      });

      // API instanciada sem token (anônima)
      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      expect(api.token, isNull);

      final repo = PaymentRequestsRepository(api: api);
      final resolution = await repo.resolvePaymentKey('fedcba9876543210fedcba98');

      expect(resolution.id, equals('key-abc'));
      expect(resolution.destinationAddress, equals('0x71C634C2447934366130ef50c1E21980327f3B29'));
      expect(resolution.maxAmount, equals(50.0));
      expect(resolution.redeemed, isFalse);
      expect(resolution.label, equals('Chave Fornecedor'));
    });
  });

  group('PaymentRequestsNotifier Tests', () {
    test('createRequest atualiza estado com lastCreatedRequest e adiciona à lista',
        () async {
      final mockClient = MockHttpClient((request) async {
        return http.StreamedResponse(
          Stream.value(utf8.encode(jsonEncode({
            'id': 'req-101',
            'payeeAddress': '0x123',
            'amount': 80.0,
            'status': 'pending',
          }))),
          200,
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      final repo = PaymentRequestsRepository(api: api);
      final notifier = PaymentRequestsNotifier(repo);

      expect(notifier.state.requests, isEmpty);
      expect(notifier.state.lastCreatedRequest, isNull);

      final req = await notifier.createRequest(
        payeeAddress: '0x123',
        amount: 80.0,
      );

      expect(req, isNotNull);
      expect(notifier.state.requests.length, equals(1));
      expect(notifier.state.lastCreatedRequest?.id, equals('req-101'));
    });

    test('cancelRequest atualiza o status na lista e no lastCreatedRequest', () async {
      final mockClient = MockHttpClient((request) async {
        if (request.url.path.endsWith('/payment-requests')) {
          return http.StreamedResponse(
            Stream.value(utf8.encode(jsonEncode({
              'id': 'req-102',
              'payeeAddress': '0x123',
              'amount': 90.0,
              'status': 'pending',
            }))),
            200,
          );
        } else {
          return http.StreamedResponse(
            Stream.value(utf8.encode(jsonEncode({
              'id': 'req-102',
              'payeeAddress': '0x123',
              'amount': 90.0,
              'status': 'cancelled',
            }))),
            200,
          );
        }
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');
      final repo = PaymentRequestsRepository(api: api);
      final notifier = PaymentRequestsNotifier(repo);

      await notifier.createRequest(payeeAddress: '0x123', amount: 90.0);
      expect(notifier.state.lastCreatedRequest?.isPending, isTrue);

      await notifier.cancelRequest('req-102');
      expect(notifier.state.lastCreatedRequest?.isCancelled, isTrue);
      expect(notifier.state.requests.first.isCancelled, isTrue);
    });
  });
}
