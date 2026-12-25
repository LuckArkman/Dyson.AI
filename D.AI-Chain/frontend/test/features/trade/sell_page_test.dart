import 'dart:convert';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:daichain_web/data/repositories/market_repository.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/wallet/asset_balance.dart';
import 'package:daichain_web/domain/wallet/portfolio_state.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/trade/sell_page.dart';
import 'package:daichain_web/ui/components/lab_mock_badge.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  group('SellPage Widget Tests (Sprint 23 • T04)', () {
    const testAddress = '0x71C634C2447934366130ef50c1E21980327f3B29';

    Widget buildSellPage({
      http.Client? client,
      String initialPair = 'DTC/USD',
      double? initialAmount,
      int baseCents = 50000, // 500.00 DTC
    }) {
      final mockClient = client ??
          MockClient((request) async {
            if (request.url.path.endsWith('/Marketplace/sell')) {
              return http.Response(
                jsonEncode({
                  'success': true,
                  'txHash': '0xabcdef1234567890abcdef1234567890abcdef12',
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
              PortfolioState(
                assets: [
                  AssetBalance(
                    symbol: 'DTC',
                    name: 'DAI Token Core',
                    baseCents: baseCents,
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
          home: SellPage(
            initialPair: initialPair,
            initialAmount: initialAmount,
          ),
        ),
      );
    }

    testWidgets('SellPage renderiza título, informações da carteira e LabMockBadge (AC D04)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildSellPage());
      await tester.pumpAndSettle();

      expect(find.text('Vender DTC'), findsWidgets);
      expect(find.byType(LabMockBadge), findsWidgets);
      expect(find.byKey(const Key('sell_back_button')), findsOneWidget);
      expect(find.byKey(const Key('sell_available_balance_label')), findsOneWidget);
      expect(find.textContaining('500'), findsWidgets);
    });

    testWidgets('Digitação de quantidade recalcula total estimado em USD e habilita botão',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildSellPage());
      await tester.pumpAndSettle();

      final reviewButtonFinder = find.byKey(const Key('sell_review_button'));
      final buttonBefore = tester.widget<ElevatedButton>(reviewButtonFinder);
      expect(buttonBefore.onPressed, isNull);

      await tester.enterText(find.byKey(const Key('sell_amount_input')), '100');
      await tester.pumpAndSettle();

      expect(find.text('\$ 150.00 USD'), findsOneWidget); // 100 * 1.50
      final buttonAfter = tester.widget<ElevatedButton>(reviewButtonFinder);
      expect(buttonAfter.onPressed, isNotNull);
    });

    testWidgets('Quantidade acima do saldo disponível exibe aviso e bloqueia botão',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildSellPage(baseCents: 50000)); // 500 DTC
      await tester.pumpAndSettle();

      await tester.enterText(find.byKey(const Key('sell_amount_input')), '600');
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('sell_insufficient_balance_warning')), findsOneWidget);

      final reviewButtonFinder = find.byKey(const Key('sell_review_button'));
      final button = tester.widget<ElevatedButton>(reviewButtonFinder);
      expect(button.onPressed, isNull);
    });

    testWidgets('Clique em presets de percentual (50% e MÁX) preenche a quantidade proporcional',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildSellPage(baseCents: 50000)); // 500 DTC
      await tester.pumpAndSettle();

      // Clica em 50% (500 * 0.50 = 250.00)
      await tester.tap(find.byKey(const Key('sell_preset_50')));
      await tester.pumpAndSettle();

      final input = tester.widget<TextField>(find.byKey(const Key('sell_amount_input')));
      expect(input.controller?.text, '250.00');
      expect(find.text('\$ 375.00 USD'), findsOneWidget); // 250 * 1.50

      // Clica em MÁX (500.00)
      await tester.tap(find.byKey(const Key('sell_preset_max')));
      await tester.pumpAndSettle();

      expect(input.controller?.text, '500.00');
      expect(find.text('\$ 750.00 USD'), findsOneWidget); // 500 * 1.50
    });

    testWidgets(
        'Fluxo completo: Input → Preview → Confirmar → Sucesso com Hash da transação (T04/T05)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      var apiCalled = false;
      final mockClient = MockClient((request) async {
        if (request.url.path.endsWith('/Marketplace/sell')) {
          apiCalled = true;
          return http.Response(
            jsonEncode({
              'success': true,
              'txHash': '0xfeedbeef1234567890feedbeef1234567890feedbe',
            }),
            200,
            headers: {'content-type': 'application/json'},
          );
        }
        return http.Response('{}', 200);
      });

      await tester.pumpWidget(buildSellPage(client: mockClient));
      await tester.pumpAndSettle();

      // 1. Input step
      await tester.enterText(find.byKey(const Key('sell_amount_input')), '100');
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('sell_review_button')));
      await tester.pumpAndSettle();

      // 2. Preview step
      expect(find.byKey(const Key('sell_preview_card')), findsOneWidget);
      expect(find.text('2. Confirmar Ordem de Venda'), findsOneWidget);
      expect(find.text('100.00 DTC'), findsWidgets);
      expect(find.text('\$ 150.00'), findsWidgets);

      // 3. Confirmar step
      await tester.tap(find.byKey(const Key('sell_confirm_button')));
      await tester.pumpAndSettle();

      expect(apiCalled, isTrue);

      // 4. Success step
      expect(find.byKey(const Key('sell_success_card')), findsOneWidget);
      expect(find.text('Venda Concluída com Sucesso!'), findsOneWidget);
      expect(find.byKey(const Key('sell_tx_hash')), findsOneWidget);
      expect(find.byKey(const Key('sell_copy_hash_button')), findsOneWidget);
      expect(find.byKey(const Key('sell_new_order_button')), findsOneWidget);
      expect(find.byKey(const Key('sell_view_wallet_button')), findsOneWidget);
    });

    testWidgets('Preview permite voltar e editar quantidade', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildSellPage());
      await tester.pumpAndSettle();

      await tester.enterText(find.byKey(const Key('sell_amount_input')), '100');
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('sell_review_button')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('sell_preview_card')), findsOneWidget);

      await tester.tap(find.byKey(const Key('sell_preview_back_button')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('sell_preview_card')), findsNothing);
      expect(find.byKey(const Key('sell_amount_input')), findsOneWidget);
    });

    testWidgets('Falha na API transiciona para SellStep.error com botão Tentar Novamente',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode({'message': 'Saldo insuficiente no Orquestrador para liquidação.'}),
          400,
          headers: {'content-type': 'application/json'},
        );
      });

      await tester.pumpWidget(buildSellPage(client: mockClient));
      await tester.pumpAndSettle();

      await tester.enterText(find.byKey(const Key('sell_amount_input')), '100');
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('sell_review_button')));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('sell_confirm_button')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('sell_error_card')), findsOneWidget);
      expect(find.text('Falha na Execução da Venda'), findsOneWidget);
      expect(find.byKey(const Key('sell_try_again_button')), findsOneWidget);

      await tester.tap(find.byKey(const Key('sell_try_again_button')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('sell_error_card')), findsNothing);
      expect(find.byKey(const Key('sell_amount_input')), findsOneWidget);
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
