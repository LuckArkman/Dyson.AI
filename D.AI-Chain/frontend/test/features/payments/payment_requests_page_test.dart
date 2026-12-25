import 'dart:convert';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/payments/payment_requests_page.dart';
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
  group('PaymentRequestsPage Widget Tests (Sprint 16 • W10 & W11)', () {
    testWidgets('Renderiza abas Cobranças (W10) e Payment Keys (W11) e valida formulário',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1600);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final mockClient = MockHttpClient((request) async {
        return http.StreamedResponse(Stream.value(utf8.encode('{}')), 200);
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            orquestradorApiProvider.overrideWithValue(api),
          ],
          child: const MaterialApp(
            home: PaymentRequestsPage(),
          ),
        ),
      );

      expect(find.text('Cobranças & Chaves'), findsOneWidget);
      expect(find.text('Cobranças (W10)'), findsOneWidget);
      expect(find.text('Payment Keys (W11)'), findsOneWidget);

      // Tenta submeter formulário vazio
      await tester.tap(find.byKey(const ValueKey('payment_request_submit_button')));
      await tester.pumpAndSettle();

      expect(find.text('Informe um endereço EVM válido (0x...)'), findsOneWidget);
    });

    testWidgets('Fluxo Create -> Status -> Cancel de Payment Request na UI (AC Sprint 16)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1600);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());
      final mockClient = MockHttpClient((request) async {
        final path = request.url.path;

        if (path.endsWith('/payment-requests/req-abc-123/cancel')) {
          return http.StreamedResponse(
            Stream.value(utf8.encode(jsonEncode({
              'id': 'req-abc-123',
              'payeeAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
              'amount': 250.0,
              'currency': 'DTC',
              'memo': 'Fatura Teste',
              'status': 'cancelled',
            }))),
            200,
          );
        }

        if (request.method == 'POST' && path.endsWith('/payment-requests')) {
          return http.StreamedResponse(
            Stream.value(utf8.encode(jsonEncode({
              'id': 'req-abc-123',
              'payeeAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
              'amount': 250.0,
              'currency': 'DTC',
              'memo': 'Fatura Teste',
              'status': 'pending',
              'createdAt': '2026-10-26T12:00:00Z',
            }))),
            200,
          );
        }

        return http.StreamedResponse(Stream.value(utf8.encode('{}')), 200);
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            orquestradorApiProvider.overrideWithValue(api),
            walletStateProvider.overrideWith(
              (ref) => FakeWalletNotifier(const WalletState(
                address: '0x71C634C2447934366130ef50c1E21980327f3B29',
                mode: WalletMode.custodial,
              )),
            ),
          ],
          child: const MaterialApp(
            home: PaymentRequestsPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Preenche o valor
      await tester.enterText(
          find.byKey(const ValueKey('payment_request_amount_input')), '250.00');
      await tester.enterText(
          find.byKey(const ValueKey('payment_request_memo_input')), 'Fatura Teste');
      await tester.pumpAndSettle();

      // Submete a cobrança
      await tester.tap(find.byKey(const ValueKey('payment_request_submit_button')));
      await tester.pumpAndSettle();

      // Verifica exibição do card de cobrança criada
      expect(find.byKey(const ValueKey('payment_request_created_card')), findsOneWidget);
      expect(find.byKey(const ValueKey('payment_request_id_text')), findsOneWidget);
      expect(find.byKey(const ValueKey('payment_request_amount_text')), findsOneWidget);
      expect(find.text('Pendente'), findsWidgets);
      expect(find.byKey(const ValueKey('payment_request_copy_link_button')), findsOneWidget);

      // Clica em cancelar a solicitação
      await tester.tap(find.byKey(const ValueKey('payment_request_cancel_button')));
      await tester.pumpAndSettle();

      // Status deve transicionar para Cancelado
      expect(find.text('Cancelado'), findsWidgets);
    });

    testWidgets('Gera Payment Key e resolve chave pública (AllowAnonymous) na UI (W11)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1600);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final mockClient = MockHttpClient((request) async {
        final path = request.url.path;

        if (path.endsWith('/payment-keys/resolve')) {
          return http.StreamedResponse(
            Stream.value(utf8.encode(jsonEncode({
              'id': 'pk-resolved-1',
              'destinationAddress': '0x4A6b9C1d8E8f1234567890abcdef1234567890ab',
              'maxAmount': 100.0,
              'redeemed': false,
              'label': 'Chave Resolvida Teste',
            }))),
            200,
          );
        }

        if (request.method == 'POST' && path.endsWith('/payment-keys')) {
          return http.StreamedResponse(
            Stream.value(utf8.encode(jsonEncode({
              'id': 'pk-gen-1',
              'key': 'fedcba9876543210fedcba98',
              'label': 'Chave Teste',
              'destinationAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
              'maxAmount': 50.0,
              'createdAt': '2026-10-26T12:00:00Z',
            }))),
            200,
          );
        }

        return http.StreamedResponse(Stream.value(utf8.encode('{}')), 200);
      });

      final api = OrquestradorApi(client: mockClient, baseUrl: 'http://test:5001/api');

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            orquestradorApiProvider.overrideWithValue(api),
            walletStateProvider.overrideWith(
              (ref) => FakeWalletNotifier(const WalletState(
                address: '0x71C634C2447934366130ef50c1E21980327f3B29',
                mode: WalletMode.custodial,
              )),
            ),
          ],
          child: const MaterialApp(
            home: PaymentRequestsPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Troca para aba Payment Keys (W11)
      await tester.tap(find.text('Payment Keys (W11)'));
      await tester.pumpAndSettle();

      expect(find.text('Gerar Payment Key de Uso Único'), findsOneWidget);

      // Preenche dados da chave
      await tester.enterText(
          find.byKey(const ValueKey('payment_key_label_input')), 'Chave Teste');
      await tester.enterText(
          find.byKey(const ValueKey('payment_key_max_amount_input')), '50');
      await tester.pumpAndSettle();

      // Clica em gerar chave
      await tester.tap(find.byKey(const ValueKey('payment_key_submit_button')));
      await tester.pumpAndSettle();

      // Verifica exibição da chave gerada
      expect(find.byKey(const ValueKey('payment_key_created_card')), findsOneWidget);
      expect(find.text('fedcba9876543210fedcba98'), findsOneWidget);

      // Testa a seção de resolução de chave pública
      await tester.enterText(
          find.byKey(const ValueKey('payment_key_resolve_input')),
          'fedcba9876543210fedcba98');
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const ValueKey('payment_key_resolve_button')));
      await tester.pumpAndSettle();

      // Verifica card de chave resolvida
      expect(find.byKey(const ValueKey('payment_key_resolution_card')), findsOneWidget);
      expect(
        find.text('Endereço de Destino: 0x4A6b9C1d8E8f1234567890abcdef1234567890ab'),
        findsOneWidget,
      );
      expect(find.text('Limite Máximo: 100.0 DTC'), findsOneWidget);
      expect(find.byKey(const ValueKey('payment_key_transfer_button')), findsOneWidget);
    });
  });
}
