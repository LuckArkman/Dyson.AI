import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

import 'package:daichain_web/core/errors/trade_error_mapper.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:daichain_web/data/repositories/market_repository.dart';
import 'package:daichain_web/data/repositories/trade_repository.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/wallet/asset_balance.dart';
import 'package:daichain_web/domain/wallet/portfolio_state.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/trade/buy_page.dart';
import 'package:daichain_web/features/trade/sell_page.dart';
import 'package:daichain_web/features/trade/widgets/trade_error_card.dart';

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

void main() {
  group('Trade Exception UX Tests (Sprint 25 • T07+ / AC 8 / AC 9)', () {
    const testAddress = '0x71C634C2447934366130ef50c1E21980327f3B29';

    Widget buildApp({required Widget child, http.Client? client, int baseCents = 50000}) {
      final mockClient = client ??
          MockClient((request) async {
            if (request.url.path.endsWith('/Marketplace/buy') ||
                request.url.path.endsWith('/Marketplace/sell')) {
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
                    changePercent24h: 3.2,
                  ),
                ],
                selectedPair: 'DTC/USD',
              ),
            ),
          ),
        ],
        child: MaterialApp(
          home: Scaffold(body: child),
        ),
      );
    }

    testWidgets('BuyPage: Clicar em "Cancelar" no Preview exibe toast não-alarmista e reseta para input', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        buildApp(child: const BuyPage(initialPair: 'DTC/USD')),
      );
      await tester.pumpAndSettle();

      // Digita quantidade e avança para preview
      await tester.enterText(find.byKey(const Key('buy_amount_input')), '50');
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('buy_review_button')));
      await tester.pumpAndSettle();

      // Estamos no preview
      expect(find.byKey(const Key('buy_preview_card')), findsOneWidget);
      expect(find.byKey(const Key('buy_cancel_order_button')), findsOneWidget);

      // Clica em Cancelar
      await tester.tap(find.byKey(const Key('buy_cancel_order_button')));
      await tester.pumpAndSettle();

      // Toast sutil não-alarmista exibido
      expect(find.byKey(const Key('trade_cancellation_toast')), findsOneWidget);
      expect(find.text('Negociação cancelada pelo usuário.'), findsOneWidget);

      // Retorna com segurança para o input
      expect(find.byKey(const Key('buy_amount_input')), findsOneWidget);
    });

    testWidgets('SellPage: Clicar em "Cancelar" no Preview exibe toast neutro e reseta para input', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        buildApp(child: const SellPage(initialPair: 'DTC/USD')),
      );
      await tester.pumpAndSettle();

      // Digita quantidade e avança para preview
      await tester.enterText(find.byKey(const Key('sell_amount_input')), '25');
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('sell_review_button')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('sell_preview_card')), findsOneWidget);
      expect(find.byKey(const Key('sell_cancel_order_button')), findsOneWidget);

      // Clica em Cancelar
      await tester.tap(find.byKey(const Key('sell_cancel_order_button')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('trade_cancellation_toast')), findsOneWidget);
      expect(find.byKey(const Key('sell_amount_input')), findsOneWidget);
    });

    testWidgets('SellPage: Venda com quantidade superior ao saldo bloqueia preview e notifica saldo insuficiente', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        buildApp(child: const SellPage(initialPair: 'DTC/USD'), baseCents: 50000), // 500 DTC
      );
      await tester.pumpAndSettle();

      // Digita 600 DTC (saldo disponível é 500)
      await tester.enterText(find.byKey(const Key('sell_amount_input')), '600');
      await tester.pumpAndSettle();

      // O botão de revisão fica desabilitado
      final reviewButton = tester.widget<ElevatedButton>(find.byKey(const Key('sell_review_button')));
      expect(reviewButton.onPressed, isNull);

      // Mensagem visual indicando saldo insuficiente
      expect(find.byKey(const Key('sell_insufficient_balance_warning')), findsOneWidget);
      expect(find.textContaining('Quantidade excede seu saldo disponível de 500.00 DTC'), findsOneWidget);
    });

    testWidgets('TradeErrorCard renderiza badge de código, título, sugestão e botão de atualizar cotação para quoteExpired', (tester) async {
      var recalculateCalled = false;
      var backCalled = false;

      final quoteExpiredError = TradeErrorMapper.catalog[TradeErrorCode.quoteExpired]!;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: TradeErrorCard(
              error: quoteExpiredError,
              isBuy: true,
              onRecalculate: () => recalculateCalled = true,
              onBack: () => backCalled = true,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('trade_error_code_badge')), findsOneWidget);
      expect(find.text('[QUOTE_EXPIRED]'), findsOneWidget);
      expect(find.text('Falha na Execução da Compra'), findsOneWidget);
      expect(find.text('Cotação Expirada'), findsOneWidget);
      expect(find.byKey(const Key('trade_error_suggestion')), findsOneWidget);

      // Botão primário contextual de atualizar cotação
      expect(find.byKey(const Key('trade_error_recalculate_button')), findsOneWidget);
      expect(find.text('Atualizar Cotação'), findsOneWidget);

      await tester.tap(find.byKey(const Key('trade_error_recalculate_button')));
      expect(recalculateCalled, isTrue);

      await tester.tap(find.byKey(const Key('trade_error_back_button')));
      expect(backCalled, isTrue);
    });

    testWidgets('TradeErrorCard renderiza corretamente para Venda com severidade de warning', (tester) async {
      final slippageError = TradeErrorMapper.catalog[TradeErrorCode.slippageExceeded]!;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: TradeErrorCard(
              error: slippageError,
              isBuy: false,
              onRetry: () {},
              onBack: () {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('[SLIPPAGE_EXCEEDED]'), findsOneWidget);
      expect(find.text('Falha na Execução da Venda'), findsOneWidget);
      expect(find.text('Variação de Preço (Slippage)'), findsOneWidget);
      expect(find.byKey(const Key('trade_error_primary_button')), findsOneWidget);
      expect(find.text('Recalcular e Tentar'), findsOneWidget);
    });
  });
}
