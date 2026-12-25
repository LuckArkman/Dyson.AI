import 'package:daichain_web/data/repositories/market_repository.dart';
import 'package:daichain_web/features/market/widgets/market_catalog_table.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('MarketCatalogTable Widget Tests (T01/T02 • Sprint 21)', () {
    const testItems = [
      MarketTickerItem(
        pair: 'DTC/USD',
        baseAsset: 'DTC',
        quoteAsset: 'USD',
        name: 'DAI Token Core (USD)',
        category: MarketCategory.dtc,
        price: 1.45,
        changePercent24h: 3.5,
        volume24h: 120000,
        sparkline: [1.4, 1.42, 1.45],
      ),
      MarketTickerItem(
        pair: 'ETH/DTC',
        baseAsset: 'ETH',
        quoteAsset: 'DTC',
        name: 'Ethereum (Wrapped)',
        category: MarketCategory.l1Defi,
        price: 1280.0,
        changePercent24h: -1.2,
        volume24h: 85000,
        sparkline: [1290, 1285, 1280],
      ),
      MarketTickerItem(
        pair: 'DAI/USD',
        baseAsset: 'DAI',
        quoteAsset: 'USD',
        name: 'Dai Stablecoin',
        category: MarketCategory.stablecoin,
        price: 1.0002,
        changePercent24h: 0.05,
        volume24h: 95000,
        sparkline: [1.0, 1.0001, 1.0002],
      ),
    ];

    Widget buildCatalogTable({
      MarketState initialState = const MarketState(items: testItems),
      ValueChanged<MarketTickerItem>? onSelectMarket,
      ValueChanged<MarketTickerItem>? onBuy,
      ValueChanged<MarketTickerItem>? onSell,
    }) {
      return ProviderScope(
        overrides: [
          marketStateProvider.overrideWith(
            (ref) => _FakeMarketNotifier(initialState),
          ),
        ],
        child: MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: MarketCatalogTable(
                onSelectMarket: onSelectMarket,
                onBuy: onBuy,
                onSell: onSell,
              ),
            ),
          ),
        ),
      );
    }

    testWidgets('Renderiza lista de mercados com preços, variações e sparklines',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildCatalogTable());
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('market_row_DTC_USD')), findsOneWidget);
      expect(find.byKey(const Key('market_row_ETH_DTC')), findsOneWidget);
      expect(find.byKey(const Key('market_row_DAI_USD')), findsOneWidget);

      expect(find.text('DTC/USD'), findsOneWidget);
      expect(find.text('DAI Token Core (USD)'), findsOneWidget);
      expect(find.text('\$ 1.4500'), findsOneWidget);
      expect(find.text('+3.50%'), findsOneWidget);
      expect(find.text('\$120.0K'), findsOneWidget);
    });

    testWidgets('Filtra mercados por categoria ao clicar nos chips',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildCatalogTable());
      await tester.pumpAndSettle();

      // 1. Clicar em "Stablecoins"
      await tester.tap(find.byKey(const Key('market_category_stablecoin')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('market_row_DAI_USD')), findsOneWidget);
      expect(find.byKey(const Key('market_row_DTC_USD')), findsNothing);
      expect(find.byKey(const Key('market_row_ETH_DTC')), findsNothing);

      // 2. Clicar em "DeFi & L1"
      await tester.tap(find.byKey(const Key('market_category_l1Defi')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('market_row_ETH_DTC')), findsOneWidget);
      expect(find.byKey(const Key('market_row_DAI_USD')), findsNothing);

      // 3. Voltar para "Todos"
      await tester.tap(find.byKey(const Key('market_category_all')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('market_row_DTC_USD')), findsOneWidget);
      expect(find.byKey(const Key('market_row_ETH_DTC')), findsOneWidget);
      expect(find.byKey(const Key('market_row_DAI_USD')), findsOneWidget);
    });

    testWidgets('Busca textual filtra ativos e exibe estado vazio quando sem resultados',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildCatalogTable());
      await tester.pumpAndSettle();

      // Digitar termo inexistente
      await tester.enterText(find.byKey(const Key('market_search_input')), 'XYZTOKEN');
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('market_catalog_empty_state')), findsOneWidget);
      expect(find.text('Nenhum mercado encontrado'), findsOneWidget);

      // Limpar filtros pelo botão da tela de estado vazio
      await tester.tap(find.byKey(const Key('market_clear_filter_btn')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('market_row_DTC_USD')), findsOneWidget);
    });

    testWidgets('Dispara callbacks de onBuy, onSell e onSelectMarket (AC Sprint 21)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      MarketTickerItem? boughtItem;
      MarketTickerItem? soldItem;
      MarketTickerItem? selectedItem;

      await tester.pumpWidget(buildCatalogTable(
        onBuy: (item) => boughtItem = item,
        onSell: (item) => soldItem = item,
        onSelectMarket: (item) => selectedItem = item,
      ));
      await tester.pumpAndSettle();

      // Clicar em Comprar para DTC/USD
      await tester.tap(find.byKey(const Key('market_buy_btn_DTC_USD')));
      expect(boughtItem?.pair, 'DTC/USD');

      // Clicar em Vender para ETH/DTC
      await tester.tap(find.byKey(const Key('market_sell_btn_ETH_DTC')));
      expect(soldItem?.pair, 'ETH/DTC');

      // Clicar no botão de gráfico para DAI/USD
      await tester.tap(find.byKey(const Key('market_chart_btn_DAI_USD')));
      expect(selectedItem?.pair, 'DAI/USD');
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
