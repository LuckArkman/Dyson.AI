import 'package:daichain_web/data/repositories/trade_repository.dart';
import 'package:daichain_web/domain/trade/trade_models.dart';
import 'package:daichain_web/features/trade/trade_page.dart';
import 'package:daichain_web/features/trade/widgets/trade_detail_modal.dart';
import 'package:daichain_web/features/trade/widgets/trade_history_table.dart';
import 'package:daichain_web/ui/components/lab_mock_badge.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeTradeHistoryNotifier extends TradeHistoryNotifier {
  _FakeTradeHistoryNotifier(TradeHistoryState initial) : super(TradeRepository()) {
    state = initial;
  }

  @override
  Future<void> refresh() async {
    // No-op for controlled fake tests
  }

  @override
  Future<void> fetchTrades() async {
    // No-op for controlled fake tests
  }
}

void main() {
  group('TradeHistoryTable Widget Tests (Sprint 24 • T06)', () {
    final testTrades = [
      MarketplaceTrade(
        id: 'TRD-1001',
        type: 'buy',
        amount: 250.0,
        price: 1.45,
        time: DateTime.parse('2026-10-26T14:30:00Z'),
        pair: 'DTC/USD',
        notes: 'Marketplace Buy via DTC OrderBook',
        txHash: '0xabc12345678901234567890123456789012345678',
        walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
      ),
      MarketplaceTrade(
        id: 'TRD-1002',
        type: 'sell',
        amount: 100.0,
        price: 1.46,
        time: DateTime.parse('2026-10-26T13:15:00Z'),
        pair: 'DTC/USD',
        notes: 'Marketplace Sell Limit Order',
        txHash: '0xdef98765432109876543210987654321098765432',
        walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
      ),
      MarketplaceTrade(
        id: 'TRD-1003',
        type: 'buy',
        amount: 50.0,
        price: 1.44,
        time: DateTime.parse('2026-10-26T12:00:00Z'),
        pair: 'DTC/USD',
        notes: 'Small Instant Buy',
        txHash: '0x45678901234567890123456789012345678901234',
        walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
      ),
    ];

    Widget buildTestWidget({
      TradeHistoryState? initialState,
      Size size = const Size(1200, 900),
    }) {
      final state = initialState ??
          TradeHistoryState(
            isLoading: false,
            trades: testTrades,
          );

      return ProviderScope(
        overrides: [
          tradeHistoryStateProvider.overrideWith(
            (ref) => _FakeTradeHistoryNotifier(state),
          ),
        ],
        child: MaterialApp(
          home: MediaQuery(
            data: MediaQueryData(size: size),
            child: const Scaffold(
              body: TradeHistoryTable(),
            ),
          ),
        ),
      );
    }

    testWidgets('Renderiza tabela de histórico com título, filtros, LabMockBadge e trades (AC D04 & T06)', (tester) async {
      await tester.pumpWidget(buildTestWidget());
      await tester.pumpAndSettle();

      // Título e badge de mock/lab
      expect(find.text('Histórico de Execuções'), findsOneWidget);
      expect(find.byType(LabMockBadge), findsWidgets);

      // Chips de filtro
      expect(find.byKey(const Key('trade_filter_all')), findsOneWidget);
      expect(find.byKey(const Key('trade_filter_buy')), findsOneWidget);
      expect(find.byKey(const Key('trade_filter_sell')), findsOneWidget);

      // Campo de busca
      expect(find.byKey(const Key('trade_history_search_input')), findsOneWidget);

      // Linhas da tabela
      expect(find.text('TRD-1001'), findsOneWidget);
      expect(find.text('TRD-1002'), findsOneWidget);
      expect(find.text('TRD-1003'), findsOneWidget);

      // Tags de Compra e Venda
      expect(find.text('COMPRA'), findsWidgets);
      expect(find.text('VENDA'), findsWidgets);
    });

    testWidgets('Filtros de Buy e Sell alteram itens exibidos', (tester) async {
      await tester.pumpWidget(buildTestWidget());
      await tester.pumpAndSettle();

      // Clicar no filtro de Compras
      await tester.tap(find.byKey(const Key('trade_filter_buy')));
      await tester.pumpAndSettle();

      expect(find.text('TRD-1001'), findsOneWidget);
      expect(find.text('TRD-1003'), findsOneWidget);
      expect(find.text('TRD-1002'), findsNothing);

      // Clicar no filtro de Vendas
      await tester.tap(find.byKey(const Key('trade_filter_sell')));
      await tester.pumpAndSettle();

      expect(find.text('TRD-1002'), findsOneWidget);
      expect(find.text('TRD-1001'), findsNothing);
      expect(find.text('TRD-1003'), findsNothing);

      // Clicar no filtro Todos
      await tester.tap(find.byKey(const Key('trade_filter_all')));
      await tester.pumpAndSettle();

      expect(find.text('TRD-1001'), findsOneWidget);
      expect(find.text('TRD-1002'), findsOneWidget);
      expect(find.text('TRD-1003'), findsOneWidget);
    });

    testWidgets('Busca textual filtra trades por query e exibe empty state se não houver match', (tester) async {
      await tester.pumpWidget(buildTestWidget());
      await tester.pumpAndSettle();

      // Digitar busca específica
      final searchInput = find.byKey(const Key('trade_history_search_input'));
      await tester.enterText(searchInput, 'Limit Order');
      await tester.pumpAndSettle();

      expect(find.text('TRD-1002'), findsOneWidget);
      expect(find.text('TRD-1001'), findsNothing);

      // Digitar termo inexistente
      await tester.enterText(searchInput, 'PalavraInexistente999');
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('trade_history_empty_state')), findsOneWidget);
      expect(find.text('Nenhum trade encontrado'), findsOneWidget);

      // Clicar no botão de resetar filtros
      final resetBtn = find.byKey(const Key('trade_history_empty_reset_button'));
      expect(resetBtn, findsOneWidget);
      await tester.tap(resetBtn);
      await tester.pumpAndSettle();

      // Todos os trades retornam
      expect(find.text('TRD-1001'), findsOneWidget);
      expect(find.text('TRD-1002'), findsOneWidget);
      expect(find.text('TRD-1003'), findsOneWidget);
    });

    testWidgets('Exibe estado de erro com mensagem e botão de retry', (tester) async {
      final errorState = TradeHistoryState(
        isLoading: false,
        trades: const [],
        errorMessage: 'Falha ao consultar /Marketplace/trades',
      );

      await tester.pumpWidget(buildTestWidget(initialState: errorState));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('trade_history_error_view')), findsOneWidget);
      expect(find.text('Falha ao consultar /Marketplace/trades'), findsOneWidget);
      expect(find.byKey(const Key('trade_history_retry_button')), findsOneWidget);
    });

    testWidgets('Exibe estado de carregamento quando isLoading for true', (tester) async {
      final loadingState = const TradeHistoryState(
        isLoading: true,
        trades: [],
      );

      await tester.pumpWidget(buildTestWidget(initialState: loadingState));
      await tester.pump();

      expect(find.byKey(const Key('trade_history_loading_indicator')), findsOneWidget);
    });

    testWidgets('Clicar em Ver Detalhes abre TradeDetailModal com notas da carteira', (tester) async {
      await tester.pumpWidget(buildTestWidget());
      await tester.pumpAndSettle();

      // Clicar no botão de detalhes do primeiro trade
      final detailBtn = find.byKey(const Key('trade_detail_button_TRD-1001'));
      expect(detailBtn, findsOneWidget);
      await tester.tap(detailBtn);
      await tester.pumpAndSettle();

      // Modal de detalhes aberto
      expect(find.byType(TradeDetailModal), findsOneWidget);
      expect(find.text('Detalhes do Trade'), findsOneWidget);
      expect(
        find.descendant(
          of: find.byType(TradeDetailModal),
          matching: find.text('TRD-1001'),
        ),
        findsOneWidget,
      );
      expect(find.text('COMPRA'), findsWidgets);

      // Verificação da nota da carteira (Análise Sprint 24)
      expect(find.text('Marketplace Buy via DTC OrderBook'), findsOneWidget);

      // Fechar modal
      final closeBtn = find.byKey(const Key('trade_detail_close_button'));
      expect(closeBtn, findsOneWidget);
      await tester.tap(closeBtn);
      await tester.pumpAndSettle();

      expect(find.byType(TradeDetailModal), findsNothing);
    });

    testWidgets('Modo Mobile renderiza cards responsivos', (tester) async {
      await tester.pumpWidget(
        buildTestWidget(
          size: const Size(400, 800), // Mobile viewport
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Histórico de Execuções'), findsOneWidget);
      expect(find.text('TRD-1001'), findsOneWidget);
      expect(find.text('TRD-1002'), findsOneWidget);
      expect(find.text('TRD-1003'), findsOneWidget);
    });

    testWidgets('TradePage com initialTab history exibe TradeHistoryTable diretamente', (tester) async {
      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            tradeHistoryStateProvider.overrideWith(
              (ref) => _FakeTradeHistoryNotifier(
                TradeHistoryState(
                  isLoading: false,
                  trades: testTrades,
                ),
              ),
            ),
          ],
          child: const MaterialApp(
            home: TradePage(initialTab: 'history'),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(TradeHistoryTable), findsOneWidget);
      expect(find.text('Histórico de Execuções'), findsOneWidget);
    });
  });
}
