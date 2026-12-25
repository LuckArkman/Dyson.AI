import 'dart:convert';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/payments/pay_request_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;

class MockHttpClient extends http.BaseClient {
  MockHttpClient(this._handler);
  final Future<http.StreamedResponse> Function(http.BaseRequest request) _handler;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) => _handler(request);
}

class FakeWalletNotifier extends WalletNotifier {
  FakeWalletNotifier(WalletState initialState) : super(WalletRepository()) {
    state = initialState;
  }
}

void main() {
  group('PayRequestPage Deep Link Tests (Sprint 16 • /pay/r/:id)', () {
    testWidgets('Deep link carrega cobrança, exibe valor, QR code, status e botão de pagar',
        (tester) async {
      final mockClient = MockHttpClient((request) async {
        expect(request.method, equals('GET'));
        expect(request.url.path, endsWith('/payment-requests/pr-test-777'));

        return http.StreamedResponse(
          Stream.value(utf8.encode(jsonEncode({
            'id': 'pr-test-777',
            'payeeAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
            'amount': 300.0,
            'currency': 'DTC',
            'memo': 'Servico de Nuvem',
            'status': 'pending',
            'createdAt': '2026-10-26T12:00:00Z',
          }))),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            orquestradorApiProvider.overrideWithValue(api),
            walletStateProvider.overrideWith(
              (ref) => FakeWalletNotifier(const WalletState(
                address: '0x4A6b9C1d8E8f1234567890abcdef1234567890ab',
                mode: WalletMode.custodial,
              )),
            ),
          ],
          child: const MaterialApp(
            home: PayRequestPage(requestId: 'pr-test-777'),
          ),
        ),
      );

      // Aguarda carregar dados
      await tester.pumpAndSettle();

      // Verifica exibição do card de cobrança
      expect(find.byKey(const ValueKey('pay_request_card')), findsOneWidget);
      expect(find.byKey(const ValueKey('pay_request_status_badge')), findsOneWidget);
      expect(find.text('Pendente'), findsOneWidget);
      expect(find.text('300.00 DTC'), findsOneWidget);
      expect(find.text('Memo: Servico de Nuvem'), findsOneWidget);
      expect(find.text('0x71C634C2447934366130ef50c1E21980327f3B29'), findsOneWidget);
      expect(find.byKey(const ValueKey('pay_request_share_button')), findsOneWidget);
      expect(find.byKey(const ValueKey('pay_request_pay_button')), findsOneWidget);
    });

    testWidgets('Exibe card de erro/não encontrado quando ID não existe (404)',
        (tester) async {
      final mockClient = MockHttpClient((request) async {
        return http.StreamedResponse(
          Stream.value(utf8.encode('Payment request não encontrado.')),
          404,
        );
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            orquestradorApiProvider.overrideWithValue(api),
          ],
          child: const MaterialApp(
            home: PayRequestPage(requestId: 'pr-inexistente'),
          ),
        ),
      );

      await tester.pumpAndSettle();

      expect(find.byKey(const ValueKey('pay_request_not_found_card')), findsOneWidget);
      expect(find.text('Solicitação de Cobrança Não Encontrada'), findsOneWidget);
    });
  });
}
