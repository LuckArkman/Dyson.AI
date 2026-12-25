import 'package:daichain_web/data/repositories/market_repository.dart';
import 'package:daichain_web/domain/market/market_candle.dart';
import 'package:daichain_web/features/market/widgets/market_catalog_table.dart';
import 'package:daichain_web/features/trade/trade_page.dart';
import 'package:daichain_web/ui/components/lab_mock_badge.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('TradePage Widget Tests (D04 • Sprint 20 & T01/T02 • Sprint 21)', () {
    Widget buildTradePage({
      MarketState? initialState,
      String? initialPair,
      String? initialAction,
      String? initialTab,
    }) {
      return ProviderScope(
        overrides: [
          if (initialState != null)
            marketStateProvider.overrideWith(
              (ref) => _FakeMarketNotifier(initialState),
            ),
        ],
        child: MaterialApp(
          home: TradePage(
            initialPair: initialPair,
            initialAction: initialAction,
            initialTab: initialTab,
          ),
        ),
      );
    }

    final testItems = [
      const MarketTickerItem(
        pair: 'DTC/USD',
        baseAsset: 'DTC',
        quoteAsset: 'USD',
        name: 'DAI Token Core (USD)',
        category: MarketCategory.dtc,
        price: 1.45,
        changePercent24h: 3.12,
        volume24h: 124500,
      ),
      const MarketTickerItem(
        pair: 'ETH/DTC',
        baseAsset: 'ETH',
        quoteAsset: 'DTC',
        name: 'Ethereum (Wrapped)',
        category: MarketCategory.l1Defi,
        price: 1276.0,
        changePercent24h: -1.15,
        volume24h: 88400,
      ),
      const MarketTickerItem(
        pair: 'DAI/USD',
        baseAsset: 'DAI',
        quoteAsset: 'USD',
        name: 'Dai Stablecoin',
        category: MarketCategory.stablecoin,
        price: 1.0002,
        changePercent24h: 0.02,
        volume24h: 95000,
      ),
    ];

    testWidgets(
        'TradePage exibe título, Hero DTC/USD e NUNCA omite o LabMockBadge (AC Sprint 20)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildTradePage(
        initialState: MarketState(
          items: testItems,
          candles: MarketCandle.mockCandles(count: 24, basePrice: 1.45),
          isMock: true,
        ),
      ));
      await tester.pumpAndSettle();

      // 1. Título e hero
      expect(find.text('Negociação & Marketplace'), findsOneWidget);
      expect(find.text('DTC / USD'), findsOneWidget);
      expect(find.text('\$ 1.4500'), findsOneWidget);
      expect(find.text('+3.12%'), findsOneWidget);

      // 2. AC: NUNCA omitir aviso mock
      expect(find.byType(LabMockBadge), findsWidgets);
      expect(find.text('Simulação Lab • Cotação Mock'), findsOneWidget);
    });

    testWidgets('Seleção de timeframe altera botão ativo', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildTradePage(
        initialState: MarketState(
          items: testItems,
          candles: MarketCandle.mockCandles(count: 24, basePrice: 1.45),
          selectedTimeframeMinutes: 60,
        ),
      ));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('timeframe_btn_15m')), findsOneWidget);
      expect(find.byKey(const Key('timeframe_btn_1h')), findsOneWidget);
      expect(find.byKey(const Key('timeframe_btn_4h')), findsOneWidget);
      expect(find.byKey(const Key('timeframe_btn_1d')), findsOneWidget);

      await tester.tap(find.byKey(const Key('timeframe_btn_4h')));
      await tester.pumpAndSettle();
    });

    testWidgets(
        'Painel de simulação permite submeter ordens simuladas de compra e venda',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildTradePage(
        initialState: MarketState(
          items: testItems,
          candles: MarketCandle.mockCandles(count: 24, basePrice: 1.45),
        ),
      ));
      await tester.pumpAndSettle();

      // 1. Simular compra de 100 DTC
      await tester.enterText(
          find.byKey(const Key('trade_buy_amount_input')), '100');
      await tester.tap(find.byKey(const Key('trade_buy_submit_button')));
      await tester.pumpAndSettle();

      expect(
        find.text('Ordem simulada de compra de 100 DTC executada no lab.'),
        findsOneWidget,
      );

      // 2. Simular venda de 50 DTC
      await tester.enterText(
          find.byKey(const Key('trade_sell_amount_input')), '50');
      await tester.tap(find.byKey(const Key('trade_sell_submit_button')));
      await tester.pumpAndSettle();

      expect(
        find.text('Ordem simulada de venda de 50 DTC executada no lab.'),
        findsOneWidget,
      );
    });

    testWidgets(
        'Alterna para aba Hub & Catálogo de Mercados e renderiza MarketCatalogTable (T01/T02 • Sprint 21)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildTradePage(
        initialState: MarketState(
          items: testItems,
          candles: MarketCandle.mockCandles(count: 24, basePrice: 1.45),
        ),
      ));
      await tester.pumpAndSettle();

      // Clicar na aba de catálogo
      expect(find.byKey(const Key('trade_tab_catalog')), findsOneWidget);
      await tester.tap(find.byKey(const Key('trade_tab_catalog')));
      await tester.pumpAndSettle();

      // Verifica exibição do catálogo
      expect(find.byType(MarketCatalogTable), findsOneWidget);
      expect(find.byKey(const Key('market_search_input')), findsOneWidget);
      expect(find.byKey(const Key('market_row_DTC_USD')), findsOneWidget);
      expect(find.byKey(const Key('market_row_ETH_DTC')), findsOneWidget);
      expect(find.byKey(const Key('market_row_DAI_USD')), findsOneWidget);
    });

    testWidgets(
        'Busca no catálogo filtra mercados e exibe botões Comprar e Vender (AC Sprint 21)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildTradePage(
        initialTab: 'catalog',
        initialState: MarketState(
          items: testItems,
          candles: MarketCandle.mockCandles(count: 24, basePrice: 1.45),
        ),
      ));
      await tester.pumpAndSettle();

      // Botões Comprar e Vender visíveis para DTC/USD
      expect(find.byKey(const Key('market_buy_btn_DTC_USD')), findsOneWidget);
      expect(find.byKey(const Key('market_sell_btn_DTC_USD')), findsOneWidget);

      // Digitar na busca "Ethereum"
      await tester.enterText(find.byKey(const Key('market_search_input')), 'Ethereum');
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('market_row_ETH_DTC')), findsOneWidget);
      expect(find.byKey(const Key('market_row_DTC_USD')), findsNothing);

      // Clicar no botão Comprar do ativo filtrado
      await tester.tap(find.byKey(const Key('market_buy_btn_ETH_DTC')));
      await tester.pumpAndSettle();

      // Alterna automaticamente para o modo de operação de Compra
      expect(find.text('Ação rápida: Comprar ETH'), findsOneWidget);
    });

    testWidgets(
        'TradePage com initialAction=sell exibe aviso de modo de venda selecionada',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildTradePage(
        initialPair: 'ETH/DTC',
        initialAction: 'sell',
        initialState: MarketState(
          items: testItems,
          candles: MarketCandle.mockCandles(count: 24, basePrice: 1.45),
        ),
      ));
      await tester.pumpAndSettle();

      expect(find.text('Ação rápida: Vender ETH'), findsOneWidget);
      expect(find.text('Vender ETH'), findsOneWidget);
    });
  });
}

class _FakeMarketNotifier extends StateNotifier<MarketState>
    implements MarketNotifier {
  _FakeMarketNotifier(super.state);

  @override
  Future<void> refresh() async {}

  @override
  Future<void> setTimeframe(int minutes) async {
    state = state.copyWith(selectedTimeframeMinutes: minutes);
  }

  @override
  void setSearchQuery(String query) {
    state = state.copyWith(searchQuery: query);
  }

  @override
  void setCategory(MarketCategory category) {
    state = state.copyWith(selectedCategory: category);
  }

  @override
  void setSort(MarketSortOption sort) {
    state = state.copyWith(selectedSort: sort);
  }

  @override
  void selectPair(String pair) {
    state = state.copyWith(selectedPair: pair);
  }
}
