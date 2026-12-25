import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:go_router/go_router.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/market_repository.dart';
import 'package:daichain_web/features/trading/widgets/order_ticket_panel.dart';

void main() {
  group('Order Ticket Widget Tests (Sprint 28 • F03 Reduzido / Compliance)', () {
    const testAddress = '0x71C634C2447934366130ef50c1E21980327f3B29';

    const testItem = MarketTickerItem(
      pair: 'DTC/USD',
      baseAsset: 'DTC',
      quoteAsset: 'USD',
      price: 1.50,
      changePercent24h: 3.25,
    );

    Widget buildTicketWidget({
      http.Client? client,
      MarketTickerItem activeItem = testItem,
      String dtcBalance = '500.00 DTC',
      double? initialAmount,
      bool initialSideIsBuy = true,
      void Function(bool isBuy, String pair, double amount)? onOrderSubmitted,
    }) {
      final mockClient = client ??
          MockClient((request) async {
            return http.Response(jsonEncode({'status': 'ok'}), 200);
          });

      final api = OrquestradorApi(client: mockClient);

      return ProviderScope(
        overrides: [
          orquestradorApiProvider.overrideWithValue(api),
        ],
        child: MaterialApp(
          home: Scaffold(
            body: Center(
              child: SizedBox(
                width: 360,
                child: OrderTicketPanel(
                  activeItem: activeItem,
                  dtcBalance: dtcBalance,
                  walletAddress: testAddress,
                  initialAmount: initialAmount,
                  initialSideIsBuy: initialSideIsBuy,
                  onOrderSubmitted: onOrderSubmitted,
                ),
              ),
            ),
          ),
        ),
      );
    }

    testWidgets('TDD CRÍTICO: Clicar em Limit/Stop NÃO chama nenhuma API do Marketplace', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final capturedRequests = <http.BaseRequest>[];
      final trackingClient = MockClient((request) async {
        capturedRequests.add(request);
        return http.Response('{"error":"should_not_be_called"}', 500);
      });

      await tester.pumpWidget(buildTicketWidget(client: trackingClient));
      await tester.pumpAndSettle();

      // Verifica presença do seletor Limit / Stop desabilitado
      final limitButton = find.byKey(const Key('trading_order_type_limit_disabled'));
      expect(limitButton, findsOneWidget);

      // Clica no seletor Limit/Stop
      await tester.tap(limitButton);
      await tester.pumpAndSettle();

      // Zero requisições de rede devem ter sido feitas
      expect(capturedRequests, isEmpty);

      // Exibe feedback visual transparente de indisponibilidade
      expect(
        find.text('Tipo de ordem não suportado. Apenas ordens Spot a Mercado estão ativas no momento.'),
        findsOneWidget,
      );

      // Tooltip informativo
      final tooltipFinder = find.byType(Tooltip);
      expect(tooltipFinder, findsWidgets);
      final tooltip = tester.widget<Tooltip>(
        find.ancestor(of: limitButton, matching: find.byType(Tooltip)),
      );
      expect(tooltip.message, contains('não suportado'));
    });

    testWidgets('AC: Apenas ordens a mercado estão ativas e alternância Buy/Sell atualiza contexto', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildTicketWidget());
      await tester.pumpAndSettle();

      // Ordem a Mercado está visível e ativa
      expect(find.byKey(const Key('trading_order_type_market')), findsOneWidget);
      expect(find.text('A Mercado (Spot)'), findsOneWidget);

      // Ordem Limit desabilitada com cadeado
      expect(find.byKey(const Key('trading_order_type_limit_disabled')), findsOneWidget);
      expect(find.byIcon(Icons.lock_outline_rounded), findsOneWidget);

      // Inicialmente em Compra
      expect(find.text('Comprar DTC'), findsOneWidget);
      expect(find.text('Avançar para Compra Spot'), findsOneWidget);

      // Alterna para Venda
      await tester.tap(find.byKey(const Key('trading_side_sell_tab')));
      await tester.pumpAndSettle();

      expect(find.text('Vender DTC'), findsOneWidget);
      expect(find.text('Avançar para Venda Spot'), findsOneWidget);
      expect(find.text('Total a Receber'), findsOneWidget);
    });

    testWidgets('Validação de Input: Botão permanece desabilitado com quantidade 0 ou vazia', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      bool submitted = false;
      await tester.pumpWidget(
        buildTicketWidget(
          onOrderSubmitted: (_, _, _) => submitted = true,
        ),
      );
      await tester.pumpAndSettle();

      // Botão desabilitado inicialmente
      final buttonFinder = find.byKey(const Key('trading_submit_order_button'));
      expect(buttonFinder, findsOneWidget);
      final elevatedButton = tester.widget<ElevatedButton>(buttonFinder);
      expect(elevatedButton.onPressed, isNull);

      // Tentar clicar não dispara submissão
      await tester.tap(buttonFinder, warnIfMissed: false);
      await tester.pumpAndSettle();
      expect(submitted, isFalse);
    });

    testWidgets('Cálculo em tempo real do Total Estimado em USD', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        buildTicketWidget(
          activeItem: const MarketTickerItem(
            pair: 'DTC/USD',
            baseAsset: 'DTC',
            quoteAsset: 'USD',
            price: 2.00,
            changePercent24h: 1.5,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Digita 60 DTC @ $2.00 = $120.00 USD
      await tester.enterText(find.byKey(const Key('trading_amount_input')), '60');
      await tester.pumpAndSettle();

      expect(find.text('\$ 120.00 USD'), findsOneWidget);
    });

    testWidgets('Atalhos rápidos percentuais (25%, 50%, 75%, MÁX) calculam sobre o saldo real', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        buildTicketWidget(
          dtcBalance: '400.00 DTC',
          activeItem: const MarketTickerItem(
            pair: 'DTC/USD',
            baseAsset: 'DTC',
            quoteAsset: 'USD',
            price: 1.50,
            changePercent24h: 0.0,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Clica em 50% de 400 = 200.00
      await tester.tap(find.byKey(const Key('trading_preset_50%')));
      await tester.pumpAndSettle();

      final input = tester.widget<TextField>(find.byKey(const Key('trading_amount_input')));
      expect(input.controller?.text, '200.00');
      expect(find.text('\$ 300.00 USD'), findsOneWidget);

      // Clica em MÁX (100% de 400) = 400.00
      await tester.tap(find.byKey(const Key('trading_preset_máx')));
      await tester.pumpAndSettle();

      expect(input.controller?.text, '400.00');
      expect(find.text('\$ 600.00 USD'), findsOneWidget);
    });

    testWidgets('Submissão da Boleta invoca fluxo correto de Compra e Venda', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      bool? capturedIsBuy;
      String? capturedPair;
      double? capturedAmount;

      await tester.pumpWidget(
        buildTicketWidget(
          onOrderSubmitted: (isBuy, pair, amount) {
            capturedIsBuy = isBuy;
            capturedPair = pair;
            capturedAmount = amount;
          },
        ),
      );
      await tester.pumpAndSettle();

      // Compra 150 DTC
      await tester.enterText(find.byKey(const Key('trading_amount_input')), '150');
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('trading_submit_order_button')));
      await tester.pumpAndSettle();

      expect(capturedIsBuy, isTrue);
      expect(capturedPair, 'DTC/USD');
      expect(capturedAmount, 150.0);

      // Alterna para Venda e executa 80 DTC
      await tester.tap(find.byKey(const Key('trading_side_sell_tab')));
      await tester.pumpAndSettle();

      await tester.enterText(find.byKey(const Key('trading_amount_input')), '80');
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('trading_submit_order_button')));
      await tester.pumpAndSettle();

      expect(capturedIsBuy, isFalse);
      expect(capturedPair, 'DTC/USD');
      expect(capturedAmount, 80.0);
    });

    testWidgets('Integração com GoRouter: navega para rotas canônicas de Buy e Sell (Sprint 22-23)', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      String? navigatedRoute;

      final router = GoRouter(
        initialLocation: '/terminal',
        routes: [
          GoRoute(
            path: '/terminal',
            builder: (context, state) => Scaffold(
              body: Center(
                child: SizedBox(
                  width: 360,
                  child: OrderTicketPanel(
                    activeItem: testItem,
                    dtcBalance: '100.00 DTC',
                    walletAddress: testAddress,
                  ),
                ),
              ),
            ),
          ),
          GoRoute(
            path: '/trade/buy',
            builder: (context, state) {
              navigatedRoute = state.uri.toString();
              return const Scaffold(body: Center(child: Text('Buy Page Destination')));
            },
          ),
          GoRoute(
            path: '/trade/sell',
            builder: (context, state) {
              navigatedRoute = state.uri.toString();
              return const Scaffold(body: Center(child: Text('Sell Page Destination')));
            },
          ),
        ],
      );

      await tester.pumpWidget(
        MaterialApp.router(routerConfig: router),
      );
      await tester.pumpAndSettle();

      // Digita 95 e submete compra
      await tester.enterText(find.byKey(const Key('trading_amount_input')), '95');
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('trading_submit_order_button')));
      await tester.pumpAndSettle();

      expect(navigatedRoute, contains('/trade/buy?pair=DTC/USD&amount=95'));
      expect(find.text('Buy Page Destination'), findsOneWidget);
    });
  });
}
