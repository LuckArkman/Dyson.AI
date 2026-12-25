import 'dart:convert';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:daichain_web/data/repositories/market_repository.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/wallet/asset_balance.dart';
import 'package:daichain_web/domain/wallet/portfolio_state.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/trade/buy_page.dart';
import 'package:daichain_web/ui/components/lab_mock_badge.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  group('BuyPage Widget Tests (Sprint 22 • T03/T05)', () {
    const testAddress = '0x71C634C2447934366130ef50c1E21980327f3B29';

    Widget buildBuyPage({
      http.Client? client,
      String initialPair = 'DTC/USD',
      double? initialAmount,
    }) {
      final mockClient = client ??
          MockClient((request) async {
            if (request.url.path.endsWith('/Marketplace/buy')) {
              return http.Response(
                jsonEncode({
                  'success': true,
                  'txHash': '0x1234567890abcdef1234567890abcdef12345678',
                }),
                200,
                headers: {'content-type': 'application/json'},
              );
            }
            return http.Response('{}', 200);
          });

      final api = OrquestradorApi(client: mockClient);

      return ProviderScope(
        overrides: [
          orquestradorApiProvider.overrideWithValue(api),
          balanceRepositoryProvider.overrideWithValue(
            _FakeBalanceRepository(
              const PortfolioState(
                assets: [
                  AssetBalance(
                    symbol: 'DTC',
                    name: 'DAI Token Core',
                    baseCents: 50000,
                    isNative: true,
                  ),
                ],
                source: 'orchestrator',
              ),
            ),
          ),
          walletStateProvider.overrideWith(
            (ref) => _FakeWalletNotifier(
              ref.watch(walletRepositoryProvider),
              const WalletState(address: testAddress),
            ),
          ),
          marketStateProvider.overrideWith(
            (ref) => _FakeMarketNotifier(
              const MarketState(
                items: [
                  MarketTickerItem(
                    pair: 'DTC/USD',
                    baseAsset: 'DTC',
                    quoteAsset: 'USD',
                    price: 1.50,
                    changePercent24h: 2.0,
                  ),
                ],
              ),
            ),
          ),
        ],
        child: MaterialApp(
          home: BuyPage(
            initialPair: initialPair,
            initialAmount: initialAmount,
          ),
        ),
      );
    }

    testWidgets('BuyPage renderiza título, informações da carteira e LabMockBadge (AC D04)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildBuyPage());
      await tester.pumpAndSettle();

      expect(find.text('Comprar DTC'), findsWidgets);
      expect(find.byType(LabMockBadge), findsWidgets);
      expect(find.byKey(const Key('buy_amount_input')), findsOneWidget);
      expect(find.byKey(const Key('buy_review_button')), findsOneWidget);

      // Botão de revisão deve começar desabilitado
      final reviewButton = tester.widget<ElevatedButton>(find.byKey(const Key('buy_review_button')));
      expect(reviewButton.onPressed, isNull);
    });

    testWidgets('Digitação de quantidade recalcula total estimado em USD e habilita botão',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildBuyPage());
      await tester.pumpAndSettle();

      // Digitar 100 DTC
      await tester.enterText(find.byKey(const Key('buy_amount_input')), '100');
      await tester.pumpAndSettle();

      // Com cotação $1.50, 100 DTC = $ 150.00 USD
      expect(find.byKey(const Key('buy_total_usd_preview')), findsOneWidget);
      expect(find.text('\$ 150.00 USD'), findsOneWidget);

      // Botão habilitado
      final reviewButton = tester.widget<ElevatedButton>(find.byKey(const Key('buy_review_button')));
      expect(reviewButton.onPressed, isNotNull);
    });

    testWidgets('Clique em presets de quantidade (+50 DTC) preenche o input',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildBuyPage());
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('buy_preset_50')));
      await tester.pumpAndSettle();

      expect(find.text('50'), findsOneWidget);
      expect(find.text('\$ 75.00 USD'), findsOneWidget);
    });

    testWidgets('Fluxo completo: Input → Preview → Confirmar → Sucesso com Hash da transação (T03/T05)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildBuyPage(initialAmount: 100.0));
      await tester.pumpAndSettle();

      // 1. Clicar em Revisar Compra
      await tester.tap(find.byKey(const Key('buy_review_button')));
      await tester.pumpAndSettle();

      // 2. Verificar card de Preview
      expect(find.byKey(const Key('buy_preview_card')), findsOneWidget);
      expect(find.text('2. Confirmar Ordem de Compra'), findsOneWidget);
      expect(find.text('100.00 DTC'), findsOneWidget);
      expect(find.text('\$ 150.00'), findsWidgets);
      expect(find.text('Isento (Lab / Promoção)'), findsOneWidget);

      // 3. Clicar em Confirmar Compra
      expect(find.byKey(const Key('buy_confirm_button')), findsOneWidget);
      await tester.tap(find.byKey(const Key('buy_confirm_button')));
      await tester.pumpAndSettle();

      // 4. Verificar tela de Sucesso
      expect(find.byKey(const Key('buy_success_card')), findsOneWidget);
      expect(find.text('Compra Concluída com Sucesso!'), findsOneWidget);
      expect(find.byKey(const Key('buy_tx_hash')), findsOneWidget);
      expect(find.byKey(const Key('buy_new_order_button')), findsOneWidget);
      expect(find.byKey(const Key('buy_view_wallet_button')), findsOneWidget);
    });

    testWidgets('Preview permite voltar e editar quantidade',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildBuyPage(initialAmount: 80.0));
      await tester.pumpAndSettle();

      // Avançar para preview
      await tester.tap(find.byKey(const Key('buy_review_button')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('buy_preview_card')), findsOneWidget);

      // Clicar em Editar / Voltar
      await tester.tap(find.byKey(const Key('buy_preview_back_button')));
      await tester.pumpAndSettle();

      // Voltou para a etapa 1
      expect(find.byKey(const Key('buy_amount_input')), findsOneWidget);
      expect(find.text('1. Informe a Quantidade'), findsOneWidget);
    });

    testWidgets('Falha na API transiciona para BuyStep.error com botão Tentar Novamente',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final errorClient = MockClient((request) async {
        return http.Response(
          jsonEncode({'message': 'Saldo insuficiente no Orquestrador.'}),
          400,
          headers: {'content-type': 'application/json'},
        );
      });

      await tester.pumpWidget(buildBuyPage(
        client: errorClient,
        initialAmount: 100.0,
      ));
      await tester.pumpAndSettle();

      // Ir para preview e confirmar
      await tester.tap(find.byKey(const Key('buy_review_button')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('buy_confirm_button')));
      await tester.pumpAndSettle();

      // Deve exibir card de erro
      expect(find.byKey(const Key('buy_error_card')), findsOneWidget);
      expect(find.text('Falha na Execução da Compra'), findsOneWidget);
      expect(find.byKey(const Key('buy_try_again_button')), findsOneWidget);

      // Clicar em tentar novamente volta para input
      await tester.tap(find.byKey(const Key('buy_try_again_button')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('buy_amount_input')), findsOneWidget);
    });
  });
}

class _FakeBalanceRepository extends BalanceRepository {
  _FakeBalanceRepository(this.portfolio);
  final PortfolioState portfolio;

  @override
  Future<PortfolioState> fetchPortfolio(String walletAddress) async => portfolio;
}

class _FakeWalletNotifier extends WalletNotifier {
  _FakeWalletNotifier(super.repository, [WalletState? initial]) {
    if (initial != null) state = initial;
  }
}

class _FakeMarketNotifier extends StateNotifier<MarketState>
    implements MarketNotifier {
  _FakeMarketNotifier(super.state);

  @override
  Future<void> refresh() async {}

  @override
  Future<void> setTimeframe(int minutes) async {}

  @override
  void setSearchQuery(String query) {}

  @override
  void setCategory(MarketCategory category) {}

  @override
  void setSort(MarketSortOption sort) {}

  @override
  void selectPair(String pair) {}
}
