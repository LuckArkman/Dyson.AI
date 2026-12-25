import 'dart:convert';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:daichain_web/data/repositories/transfer_repository.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/wallet/asset_balance.dart';
import 'package:daichain_web/domain/wallet/portfolio_state.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/wallet/send_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

const _testPortfolio = PortfolioState(
  assets: [
    AssetBalance(
      symbol: 'DTC',
      name: 'DAI Chain Token',
      baseCents: 500000, // 5.000,00 DTC
      isNative: true,
    ),
  ],
  source: 'orchestrator',
  isLoading: false,
);

class _MockBalanceRepository extends BalanceRepository {
  @override
  Future<PortfolioState> fetchPortfolio(String walletAddress) async {
    return _testPortfolio;
  }
}

void main() {
  group('SendPage Widget Tests (W05 • Sprint 14)', () {
    const testWallet = WalletState(
      address: '0x71C634C2447934366130ef50c1E21980327f3B29',
      publicKey: '0x04abcdef1234',
      mode: WalletMode.custodial,
    );

    testWidgets('Valida campos obrigatórios no Passo 1 e exibe erro ao submeter inválido',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final mockBalanceRepo = _MockBalanceRepository();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            balanceRepositoryProvider.overrideWithValue(mockBalanceRepo),
            walletStateProvider.overrideWith(
              (ref) => WalletNotifier(WalletRepository())..state = testWallet,
            ),
            portfolioStateProvider.overrideWith(
              (ref) => PortfolioNotifier(mockBalanceRepo)..state = _testPortfolio,
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SendPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica elementos do formulário
      expect(find.text('Enviar Criptoativos'), findsOneWidget);
      expect(find.text('Passo 1 de 2: Dados'), findsOneWidget);
      expect(find.byKey(const Key('send_to_address_input')), findsOneWidget);
      expect(find.byKey(const Key('send_amount_input')), findsOneWidget);

      // Clica em Continuar sem preencher campos
      final continueBtn = find.byKey(const Key('send_continue_button'));
      await tester.ensureVisible(continueBtn);
      await tester.tap(continueBtn);
      await tester.pumpAndSettle();

      // Deve exibir mensagem de erro de endereço inválido
      expect(find.textContaining('Endereço de destino EVM inválido'), findsOneWidget);
      expect(find.text('Passo 2 de 2: Revisão'), findsNothing);
    });

    testWidgets(
        'Fluxo de 2 passos: preenchimento válido avança para Revisão e botão Editar retorna ao Formulário',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final mockBalanceRepo = _MockBalanceRepository();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            balanceRepositoryProvider.overrideWithValue(mockBalanceRepo),
            walletStateProvider.overrideWith(
              (ref) => WalletNotifier(WalletRepository())..state = testWallet,
            ),
            portfolioStateProvider.overrideWith(
              (ref) => PortfolioNotifier(mockBalanceRepo)..state = _testPortfolio,
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SendPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Preenche endereço EVM válido
      final toInput = find.byKey(const Key('send_to_address_input'));
      await tester.enterText(toInput, '0x4A6b9C1d8E8f1234567890abcdef1234567890ab');

      // Preenche valor
      final amountInput = find.byKey(const Key('send_amount_input'));
      await tester.enterText(amountInput, '150,00');

      // Clica em Continuar para Revisão
      final continueBtn = find.byKey(const Key('send_continue_button'));
      await tester.ensureVisible(continueBtn);
      await tester.tap(continueBtn);
      await tester.pumpAndSettle();

      // Verifica que avançou para o Passo 2 de Revisão
      expect(find.text('Passo 2 de 2: Revisão'), findsOneWidget);
      expect(find.text('Revisar Detalhes do Envio'), findsOneWidget);
      expect(find.byKey(const Key('send_review_amount_text')), findsOneWidget);
      expect(find.textContaining('150,00'), findsOneWidget);
      expect(find.byKey(const Key('send_confirm_button')), findsOneWidget);

      // Clica em Editar Dados para voltar ao Passo 1
      final backBtn = find.byKey(const Key('send_back_button'));
      await tester.ensureVisible(backBtn);
      await tester.tap(backBtn);
      await tester.pumpAndSettle();

      // Verifica retorno ao formulário preservando os dados
      expect(find.text('Passo 1 de 2: Dados'), findsOneWidget);
      expect(find.byKey(const Key('send_to_address_input')), findsOneWidget);
    });

    testWidgets(
        'Confirmar e Enviar conclui com sucesso e transiciona para o Recibo com txHash',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      int transferCallCount = 0;

      final mockClient = MockClient((request) async {
        if (request.url.path.endsWith('/Wallet/transfer')) {
          transferCallCount++;
          return http.Response(
            jsonEncode({
              'txHash': '0x7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c',
              'status': 'settled',
              'amount': 100.0,
            }),
            200,
            headers: {'content-type': 'application/json'},
          );
        }
        return http.Response('{"error":"not found"}', 404);
      });

      final api = OrquestradorApi(client: mockClient);
      final mockBalanceRepo = _MockBalanceRepository();
      final transferRepo = TransferRepository(api: api, balanceRepository: mockBalanceRepo);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            balanceRepositoryProvider.overrideWithValue(mockBalanceRepo),
            walletStateProvider.overrideWith(
              (ref) => WalletNotifier(WalletRepository())..state = testWallet,
            ),
            portfolioStateProvider.overrideWith(
              (ref) => PortfolioNotifier(mockBalanceRepo)..state = _testPortfolio,
            ),
            transferRepositoryProvider.overrideWithValue(transferRepo),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SendPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Preenche os dados
      await tester.enterText(
        find.byKey(const Key('send_to_address_input')),
        '0x4A6b9C1d8E8f1234567890abcdef1234567890ab',
      );
      await tester.enterText(find.byKey(const Key('send_amount_input')), '100,00');

      // Avança para revisão
      await tester.ensureVisible(find.byKey(const Key('send_continue_button')));
      await tester.tap(find.byKey(const Key('send_continue_button')));
      await tester.pumpAndSettle();

      // Clica em Confirmar e Enviar
      final confirmBtn = find.byKey(const Key('send_confirm_button'));
      await tester.ensureVisible(confirmBtn);
      await tester.tap(confirmBtn);
      await tester.pumpAndSettle();

      // Deve ter chamado a API exatamente 1 vez
      expect(transferCallCount, equals(1));

      // Verifica exibição do Recibo (Passo 3)
      expect(find.byKey(const Key('send_receipt_badge')), findsOneWidget);
      expect(find.text('Transferência Submetida!'), findsOneWidget);
      expect(find.byKey(const Key('send_tx_hash_text')), findsOneWidget);
      expect(find.textContaining('0x7b8c9d'), findsOneWidget);
      expect(find.byKey(const Key('send_back_to_wallet_button')), findsOneWidget);
    });
  });
}
