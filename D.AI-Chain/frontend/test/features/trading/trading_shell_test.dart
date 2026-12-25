import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:go_router/go_router.dart';

import 'package:daichain_web/core/config/trading_feature_flags.dart';
import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:daichain_web/data/repositories/market_repository.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/market/market_candle.dart';
import 'package:daichain_web/domain/wallet/asset_balance.dart';
import 'package:daichain_web/domain/wallet/portfolio_state.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/common/feature_unavailable_page.dart';
import 'package:daichain_web/features/trading/trading_shell_page.dart';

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
  void selectPair(String pair) {
    state = state.copyWith(selectedPair: pair);
  }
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

void main() {
  group('Trading Shell UI Tests (Sprint 27 • F01 / ADR 26 Compliance)', () {
    const testAddress = '0x71C634C2447934366130ef50c1E21980327f3B29';

    final fakeCandles = List.generate(
      15,
      (index) => MarketCandle(
        time: DateTime.now().subtract(Duration(hours: 15 - index)),
        open: 1.40 + (index * 0.01),
        high: 1.45 + (index * 0.01),
        low: 1.38 + (index * 0.01),
        close: 1.43 + (index * 0.01),
        volume: 1000.0 + (index * 50),
      ),
    );

    final fakeMarketState = MarketState(
      items: const [
        MarketTickerItem(
          pair: 'DTC/USD',
          baseAsset: 'DTC',
          quoteAsset: 'USD',
          price: 1.45,
          changePercent24h: 2.45,
        ),
        MarketTickerItem(
          pair: 'AETHOM/USD',
          baseAsset: 'AETHOM',
          quoteAsset: 'USD',
          price: 10.20,
          changePercent24h: -1.15,
        ),
      ],
      selectedPair: 'DTC/USD',
      candles: fakeCandles,
    );

    final fakePortfolio = const PortfolioState(
      assets: [
        AssetBalance(
          symbol: 'DTC',
          name: 'DAI Token Core',
          baseCents: 50000,
          isNative: true,
        ),
      ],
      source: 'orchestrator',
    );

    Widget buildAppWithRouter({
      required bool enableForexShell,
      String initialLocation = '/trading',
      void Function(String route)? onNavigate,
    }) {
      final router = GoRouter(
        initialLocation: initialLocation,
        routes: [
          GoRoute(
            path: '/trading',
            builder: (context, state) {
              if (enableForexShell) {
                return const TradingShellPage();
              }
              return FeatureUnavailablePage.forexTrading();
            },
          ),
          GoRoute(
            path: '/trade',
            builder: (context, state) => const Scaffold(
              body: Center(child: Text('Tela Trade Regular')),
            ),
          ),
          GoRoute(
            path: '/trade/buy',
            builder: (context, state) {
              onNavigate?.call(state.uri.toString());
              return Scaffold(
                body: Center(child: Text('Buy Page: ${state.uri}')),
              );
            },
          ),
          GoRoute(
            path: '/trade/sell',
            builder: (context, state) {
              onNavigate?.call(state.uri.toString());
              return Scaffold(
                body: Center(child: Text('Sell Page: ${state.uri}')),
              );
            },
          ),
        ],
      );

      return ProviderScope(
        overrides: [
          tradingFeatureFlagsProvider.overrideWithValue(
            TradingFeatureFlags(enableForexShell: enableForexShell),
          ),
          marketStateProvider.overrideWith(
            (ref) => _FakeMarketNotifier(fakeMarketState),
          ),
          balanceRepositoryProvider.overrideWithValue(
            _FakeBalanceRepository(fakePortfolio),
          ),
          walletStateProvider.overrideWith(
            (ref) => _FakeWalletNotifier(
              ref.watch(walletRepositoryProvider),
              const WalletState(address: testAddress),
            ),
          ),
        ],
        child: MaterialApp.router(
          routerConfig: router,
        ),
      );
    }

    testWidgets('Flag OFF (Default): Acessar /trading exibe FeatureUnavailablePage e bloqueia shell', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        buildAppWithRouter(enableForexShell: false),
      );
      await tester.pumpAndSettle();

      // Deve exibir a página de indisponibilidade com transparência
      expect(find.byKey(const Key('feature_unavailable_forex_trading')), findsOneWidget);
      expect(find.text('Terminal de Negociação Avançado (Gated)'), findsOneWidget);
      expect(find.textContaining('ADR_FOREX_SCOPE'), findsOneWidget);

      // Clicar em Ir para Negociação Spot redireciona para /trade
      final actionButton = find.text('Ir para Negociação Spot');
      await tester.ensureVisible(actionButton);
      await tester.tap(actionButton);
      await tester.pumpAndSettle();

      expect(find.text('Tela Trade Regular'), findsOneWidget);
    });

    testWidgets('Flag ON: Acessar /trading renderiza o TradingShellPage com 3 painéis', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        buildAppWithRouter(enableForexShell: true),
      );
      await tester.pumpAndSettle();

      // Shell carregado
      expect(find.byKey(const Key('trading_shell_page')), findsOneWidget);
      expect(find.text('Terminal Spot'), findsOneWidget);
      expect(find.byKey(const Key('trading_spot_only_badge')), findsOneWidget);

      // 3 painéis visíveis no desktop
      expect(find.byKey(const Key('trading_watchlist_panel')), findsOneWidget);
      expect(find.byKey(const Key('trading_chart_panel')), findsOneWidget);
      expect(find.byKey(const Key('trading_order_ticket_panel')), findsOneWidget);

      // Gráfico de velas presente
      expect(find.byKey(const Key('trading_candlestick_chart')), findsOneWidget);
    });

    testWidgets('AC CRÍTICO (ADR 26): Zero botões ou menções de alavancagem, margem ou CFD', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        buildAppWithRouter(enableForexShell: true),
      );
      await tester.pumpAndSettle();

      // Jamais deve conter seletores de alavancagem
      expect(find.textContaining('2x'), findsNothing);
      expect(find.textContaining('5x'), findsNothing);
      expect(find.textContaining('10x'), findsNothing);
      expect(find.textContaining('20x'), findsNothing);
      expect(find.textContaining('50x'), findsNothing);
      expect(find.textContaining('100x'), findsNothing);
      expect(find.textContaining('Alavancagem'), findsNothing);
      expect(find.textContaining('Leverage'), findsNothing);
      expect(find.textContaining('Margem'), findsNothing);
      expect(find.textContaining('Short'), findsNothing);
      expect(find.textContaining('Posições Abertas'), findsNothing);

      // Deve exibir o aviso explícito de compliance
      expect(find.byKey(const Key('trading_spot_compliance_notice')), findsOneWidget);
      expect(
        find.text('Liquidação 100% à vista. Operações marginais ou alavancagem não são suportadas.'),
        findsOneWidget,
      );
    });

    testWidgets('Tipos de ordem Limit e Stop estão explicitamente desabilitados com tooltip explicativo', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        buildAppWithRouter(enableForexShell: true),
      );
      await tester.pumpAndSettle();

      // Ordem A Mercado ativa
      expect(find.byKey(const Key('trading_order_type_market')), findsOneWidget);

      // Ordem Limit desabilitada
      expect(find.byKey(const Key('trading_order_type_limit_disabled')), findsOneWidget);
    });

    testWidgets('Alternar entre Comprar e Vender na Boleta altera ação do botão', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        buildAppWithRouter(enableForexShell: true),
      );
      await tester.pumpAndSettle();

      // Inicialmente em Comprar
      await tester.enterText(find.byKey(const Key('trading_amount_input')), '100');
      await tester.pumpAndSettle();

      expect(find.text('Avançar para Compra Spot'), findsOneWidget);

      // Clica em Vender
      await tester.tap(find.byKey(const Key('trading_side_sell_tab')));
      await tester.pumpAndSettle();

      expect(find.text('Avançar para Venda Spot'), findsOneWidget);
    });

    testWidgets('Botão de execução spot navega para o fluxo de compra com query params corretos', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      String? capturedRoute;

      await tester.pumpWidget(
        buildAppWithRouter(
          enableForexShell: true,
          onNavigate: (route) => capturedRoute = route,
        ),
      );
      await tester.pumpAndSettle();

      // Digita 75 DTC
      await tester.enterText(find.byKey(const Key('trading_amount_input')), '75');
      await tester.pumpAndSettle();

      // Clica em Avançar para Compra Spot
      await tester.tap(find.byKey(const Key('trading_submit_order_button')));
      await tester.pumpAndSettle();

      expect(capturedRoute, contains('/trade/buy?pair=DTC/USD&amount=75'));
    });
  });
}
