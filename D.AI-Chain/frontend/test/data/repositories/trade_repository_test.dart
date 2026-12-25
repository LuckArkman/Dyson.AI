import 'dart:convert';
import 'package:daichain_web/core/logging/app_logger.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/trade_repository.dart';
import 'package:daichain_web/domain/trade/trade_models.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  group('TradeRepository & Buy Flow Tests (Sprint 22 • T03/T05)', () {
    const testAddress = '0x71C634C2447934366130ef50c1E21980327f3B29';

    test('calculateBuyPreview calcula subtotal, isenção de taxas e total com precisão (T05)', () {
      final repo = TradeRepository(api: OrquestradorApi());

      final preview = repo.calculateBuyPreview(
        pair: 'DTC/USD',
        amount: 150.0,
        unitPrice: 1.45,
        walletAddress: testAddress,
      );

      expect(preview.pair, 'DTC/USD');
      expect(preview.baseAsset, 'DTC');
      expect(preview.quoteAsset, 'USD');
      expect(preview.amount, 150.0);
      expect(preview.unitPrice, 1.45);
      expect(preview.subtotal, 150.0 * 1.45); // 217.50
      expect(preview.fee, 0.0); // Isenção de taxa para compra
      expect(preview.total, 217.50);
      expect(preview.walletAddress, testAddress);
      expect(preview.isExpired, isFalse);
      expect(preview.formattedAmount, '150.00 DTC');
      expect(preview.formattedUnitPrice, '\$ 1.4500');
      expect(preview.formattedSubtotal, '\$ 217.50');
      expect(preview.formattedFee, 'Isento (Lab / Promoção)');
      expect(preview.formattedTotal, '\$ 217.50');
    });

    test('calculateBuyPreview lança ArgumentError se amount <= 0', () {
      final repo = TradeRepository(api: OrquestradorApi());

      expect(
        () => repo.calculateBuyPreview(
          pair: 'DTC/USD',
          amount: 0.0,
          unitPrice: 1.45,
          walletAddress: testAddress,
        ),
        throwsArgumentError,
      );

      expect(
        () => repo.calculateBuyPreview(
          pair: 'DTC/USD',
          amount: -10.0,
          unitPrice: 1.45,
          walletAddress: testAddress,
        ),
        throwsArgumentError,
      );
    });

    test('executeBuy chama POST /Marketplace/buy com JWT e retorna TradeResult de sucesso (T03)', () async {
      final mockClient = MockClient((request) async {
        expect(request.method, 'POST');
        expect(request.url.path.endsWith('/Marketplace/buy'), isTrue);

        final body = jsonDecode(request.body) as Map<String, dynamic>;
        expect(body['walletAddress'], testAddress);
        expect(body['amount'], 100.0);

        return http.Response(
          jsonEncode({
            'success': true,
            'txHash': '0xabcdef1234567890abcdef1234567890abcdef12',
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(
        client: mockClient,
        logger: AppLogger(name: 'TestApi'),
      );
      final repo = TradeRepository(api: api, logger: AppLogger(name: 'TestRepo'));

      final preview = repo.calculateBuyPreview(
        pair: 'DTC/USD',
        amount: 100.0,
        unitPrice: 1.45,
        walletAddress: testAddress,
      );

      final result = await repo.executeBuy(
        preview: preview,
        walletAddress: testAddress,
      );

      expect(result.isSuccess, isTrue);
      expect(result.txHash, '0xabcdef1234567890abcdef1234567890abcdef12');
      expect(result.shortTxHash, '0xabcdef...cdef12');
      expect(result.amount, 100.0);
      expect(result.totalPaid, 145.0);
      expect(result.isMock, isTrue);
    });

    test('executeBuy propaga erro em caso de falha da API (400 ou 500)', () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode({'message': 'Saldo insuficiente para execução.'}),
          400,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = TradeRepository(api: api);

      final preview = repo.calculateBuyPreview(
        pair: 'DTC/USD',
        amount: 50.0,
        unitPrice: 1.45,
        walletAddress: testAddress,
      );

      expect(
        () => repo.executeBuy(preview: preview, walletAddress: testAddress),
        throwsA(isA<Exception>()),
      );
    });

    test('BuyNotifier gerencia ciclo completo da máquina de estados (Input → Preview → Success)', () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode({'success': true, 'txHash': '0x999888777666555444333222111000aabbccddeeff'}),
          200,
          headers: {'content-type': 'application/json'},
        );
      });


      final containerRef = ProviderContainer(
        overrides: [
          orquestradorApiProvider.overrideWithValue(OrquestradorApi(client: mockClient)),
        ],
      );

      final notifier = containerRef.read(buyStateProvider.notifier);

      // 1. Estado inicial é input
      expect(notifier.state.step, BuyStep.input);
      expect(notifier.state.canPreview, isFalse);

      // 2. Define quantidade
      notifier.setAmount(100.0);
      expect(notifier.state.amount, 100.0);
      expect(notifier.state.subtotal, 100.0 * 1.45);
      expect(notifier.state.canPreview, isTrue);

      // 3. Gera preview
      final ok = notifier.generatePreview(walletAddress: testAddress);
      expect(ok, isTrue);
      expect(notifier.state.step, BuyStep.preview);
      expect(notifier.state.preview, isNotNull);
      expect(notifier.state.preview!.total, 145.0);

      // 4. Edita / Volta para input
      notifier.backToInput();
      expect(notifier.state.step, BuyStep.input);

      // 5. Gera preview novamente e confirma
      notifier.generatePreview(walletAddress: testAddress);
      final success = await notifier.confirmBuy(walletAddress: testAddress);

      expect(success, isTrue);
      expect(notifier.state.step, BuyStep.success);
      expect(notifier.state.result, isNotNull);
      expect(notifier.state.result!.isSuccess, isTrue);
      expect(notifier.state.result!.txHash, contains('0x999888'));
    });

    test('BuyNotifier transiciona para BuyStep.error quando a API falha', () async {
      final mockClient = MockClient((request) async {
        return http.Response('{"error": "Network timeout"}', 504);
      });

      final containerRef = ProviderContainer(
        overrides: [
          orquestradorApiProvider.overrideWithValue(OrquestradorApi(client: mockClient)),
        ],
      );

      final notifier = containerRef.read(buyStateProvider.notifier);
      notifier.setAmount(50.0);
      notifier.generatePreview(walletAddress: testAddress);

      final success = await notifier.confirmBuy(walletAddress: testAddress);

      expect(success, isFalse);
      expect(notifier.state.step, BuyStep.error);
      expect(notifier.state.errorMessage, isNotNull);

      // Permite voltar para input
      notifier.backToInput();
      expect(notifier.state.step, BuyStep.input);
    });
  });

  group('TradeRepository & Sell Flow Tests (Sprint 23 • T04)', () {
    const testAddress = '0x71C634C2447934366130ef50c1E21980327f3B29';

    test('calculateSellPreview calcula subtotal, isenção de taxas e total com precisão (T04/T05)', () {
      final repo = TradeRepository(api: OrquestradorApi());

      final preview = repo.calculateSellPreview(
        pair: 'DTC/USD',
        amount: 200.0,
        unitPrice: 1.50,
        walletAddress: testAddress,
        availableBalance: 500.0,
      );

      expect(preview.pair, 'DTC/USD');
      expect(preview.baseAsset, 'DTC');
      expect(preview.quoteAsset, 'USD');
      expect(preview.amount, 200.0);
      expect(preview.unitPrice, 1.50);
      expect(preview.subtotal, 300.0);
      expect(preview.fee, 0.0); // Isento
      expect(preview.total, 300.0);
      expect(preview.isSell, isTrue);
      expect(preview.isBuy, isFalse);
      expect(preview.formattedAmount, '200.00 DTC');
      expect(preview.formattedUnitPrice, '\$ 1.5000');
      expect(preview.formattedSubtotal, '\$ 300.00');
      expect(preview.formattedFee, 'Isento (Lab / Promoção)');
      expect(preview.formattedTotal, '\$ 300.00');
    });

    test('calculateSellPreview lança ArgumentError se amount <= 0', () {
      final repo = TradeRepository(api: OrquestradorApi());

      expect(
        () => repo.calculateSellPreview(
          pair: 'DTC/USD',
          amount: 0.0,
          unitPrice: 1.45,
          walletAddress: testAddress,
        ),
        throwsArgumentError,
      );

      expect(
        () => repo.calculateSellPreview(
          pair: 'DTC/USD',
          amount: -10.0,
          unitPrice: 1.45,
          walletAddress: testAddress,
        ),
        throwsArgumentError,
      );
    });

    test('calculateSellPreview lança ArgumentError se amount exceder o saldo disponível', () {
      final repo = TradeRepository(api: OrquestradorApi());

      expect(
        () => repo.calculateSellPreview(
          pair: 'DTC/USD',
          amount: 600.0,
          unitPrice: 1.45,
          walletAddress: testAddress,
          availableBalance: 500.0,
        ),
        throwsArgumentError,
      );
    });

    test('executeSell chama POST /Marketplace/sell com JWT e retorna TradeResult de sucesso (T04)', () async {
      final mockClient = MockClient((request) async {
        expect(request.method, 'POST');
        expect(request.url.path, endsWith('/Marketplace/sell'));

        final body = jsonDecode(request.body) as Map<String, dynamic>;
        expect(body['walletAddress'], testAddress);
        expect(body['amount'], 100.0);

        return http.Response(
          jsonEncode({
            'success': true,
            'txHash': '0xabcdef1234567890abcdef1234567890abcdef12',
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(
        client: mockClient,
        logger: AppLogger(name: 'TestApi'),
      );
      final repo = TradeRepository(api: api, logger: AppLogger(name: 'TestRepo'));

      final preview = repo.calculateSellPreview(
        pair: 'DTC/USD',
        amount: 100.0,
        unitPrice: 1.45,
        walletAddress: testAddress,
        availableBalance: 500.0,
      );

      final result = await repo.executeSell(
        preview: preview,
        walletAddress: testAddress,
      );

      expect(result.isSuccess, isTrue);
      expect(result.isSell, isTrue);
      expect(result.txHash, '0xabcdef1234567890abcdef1234567890abcdef12');
      expect(result.shortTxHash, '0xabcdef...cdef12');
      expect(result.amount, 100.0);
      expect(result.totalPaid, 145.0);
      expect(result.isMock, isTrue);
    });

    test('executeSell propaga erro em caso de falha da API (400 ou 500)', () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode({'message': 'Saldo insuficiente no nó para recompra.'}),
          400,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(
        client: mockClient,
        logger: AppLogger(name: 'TestApi'),
      );
      final repo = TradeRepository(api: api, logger: AppLogger(name: 'TestRepo'));

      final preview = repo.calculateSellPreview(
        pair: 'DTC/USD',
        amount: 50.0,
        unitPrice: 1.45,
        walletAddress: testAddress,
        availableBalance: 100.0,
      );

      expect(
        () => repo.executeSell(preview: preview, walletAddress: testAddress),
        throwsA(isA<Exception>()),
      );
    });

    test('SellNotifier gerencia ciclo completo da máquina de estados (Input → Preview → Success)', () async {
      final mockClient = MockClient((request) async {
        if (request.url.path.endsWith('/Marketplace/sell')) {
          return http.Response(
            jsonEncode({'success': true, 'txHash': '0x9999888877776666555544443333222211110000'}),
            200,
            headers: {'content-type': 'application/json'},
          );
        }
        return http.Response('{}', 200);
      });

      final containerRef = ProviderContainer(
        overrides: [
          orquestradorApiProvider.overrideWithValue(OrquestradorApi(client: mockClient)),
        ],
      );

      final notifier = containerRef.read(sellStateProvider.notifier);
      notifier.setAvailableBalance(500.0);
      notifier.setPair('DTC/USD', 1.50);

      // Testa preset de 50% (500 * 0.50 = 250)
      notifier.setPresetPercentage(0.50);
      expect(notifier.state.amount, 250.0);
      expect(notifier.state.canPreview, isTrue);
      expect(notifier.state.isExceedingBalance, isFalse);

      // Transiciona para preview
      final ok = notifier.generatePreview(walletAddress: testAddress);
      expect(ok, isTrue);
      expect(notifier.state.step, SellStep.preview);
      expect(notifier.state.preview, isNotNull);
      expect(notifier.state.preview!.total, 375.0); // 250 * 1.50

      // Confirma venda
      final success = await notifier.confirmSell(walletAddress: testAddress);
      expect(success, isTrue);
      expect(notifier.state.step, SellStep.success);
      expect(notifier.state.result, isNotNull);
      expect(notifier.state.result!.txHash, '0x9999888877776666555544443333222211110000');
    });

    test('SellNotifier bloqueia preview se amount ultrapassar saldo disponível', () {
      final containerRef = ProviderContainer();
      final notifier = containerRef.read(sellStateProvider.notifier);

      notifier.setAvailableBalance(100.0);
      notifier.setAmount(150.0);

      expect(notifier.state.isExceedingBalance, isTrue);
      expect(notifier.state.canPreview, isFalse);

      final ok = notifier.generatePreview(walletAddress: testAddress);
      expect(ok, isFalse);
      expect(notifier.state.step, SellStep.error);
      expect(notifier.state.errorMessage, contains('Saldo insuficiente'));
    });

    test('SellNotifier transiciona para SellStep.error quando a API falha', () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode({'error': 'Network timeout'}),
          504,
          headers: {'content-type': 'application/json'},
        );
      });

      final containerRef = ProviderContainer(
        overrides: [
          orquestradorApiProvider.overrideWithValue(OrquestradorApi(client: mockClient)),
        ],
      );

      final notifier = containerRef.read(sellStateProvider.notifier);
      notifier.setAvailableBalance(500.0);
      notifier.setAmount(50.0);
      notifier.generatePreview(walletAddress: testAddress);

      final success = await notifier.confirmSell(walletAddress: testAddress);

      expect(success, isFalse);
      expect(notifier.state.step, SellStep.error);
      expect(notifier.state.errorMessage, isNotNull);

      // Permite voltar para input
      notifier.backToInput();
      expect(notifier.state.step, SellStep.input);
    });
  });

  group('TradeRepository & Trade History Tests (Sprint 24 • T06)', () {
    test('MarketplaceTrade parseia JSON e calcula campos formatados corretamente', () {
      final json = {
        'id': 'TRD-99881',
        'type': 'buy',
        'amount': 250.0,
        'price': 1.485,
        'time': '2026-10-26T14:30:00.000Z',
        'pair': 'DTC/USD',
        'notes': 'Marketplace Buy via DTC OrderBook',
        'txHash': '0xabc123def45678901234567890',
        'walletAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
      };

      final trade = MarketplaceTrade.fromJson(json);

      expect(trade.id, 'TRD-99881');
      expect(trade.type, 'buy');
      expect(trade.isBuy, isTrue);
      expect(trade.isSell, isFalse);
      expect(trade.amount, 250.0);
      expect(trade.price, 1.485);
      expect(trade.total, 250.0 * 1.485);
      expect(trade.formattedAmount, '250.00 DTC');
      expect(trade.formattedPrice, '\$ 1.4850');
      expect(trade.formattedTotal, '\$ 371.25');
      expect(trade.notes, 'Marketplace Buy via DTC OrderBook');
      expect(trade.txHash, '0xabc123def45678901234567890');
      expect(trade.shortId, 'TRD-99881');
    });

    test('fetchTrades obtém trades de GET /Marketplace/trades com sucesso', () async {
      final mockClient = MockClient((request) async {
        expect(request.method, 'GET');
        expect(request.url.path.endsWith('/Marketplace/trades'), isTrue);

        return http.Response(
          jsonEncode([
            {
              'id': 101,
              'type': 'buy',
              'amount': 100.0,
              'price': 1.45,
              'notes': 'Marketplace Buy',
              'timestamp': '2026-10-26T10:00:00Z',
            },
            {
              'id': 102,
              'type': 'sell',
              'amount': 50.0,
              'price': 1.46,
              'notes': 'Marketplace Sell Order',
              'timestamp': '2026-10-26T11:00:00Z',
            },
          ]),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final repo = TradeRepository(api: OrquestradorApi(client: mockClient));
      final trades = await repo.fetchTrades();

      expect(trades.length, 2);
      expect(trades.first.id, '101');
      expect(trades.first.isBuy, isTrue);
      expect(trades.first.amount, 100.0);
      expect(trades.last.id, '102');
      expect(trades.last.isSell, isTrue);
      expect(trades.last.amount, 50.0);
    });

    test('fetchTrades realiza fallback seguro para mockTrades determinísticos em caso de falha', () async {
      final mockClient = MockClient((request) async {
        return http.Response('Server error', 500);
      });

      final repo = TradeRepository(api: OrquestradorApi(client: mockClient));
      final trades = await repo.fetchTrades();

      expect(trades.isNotEmpty, isTrue);
      expect(trades.any((t) => t.isBuy), isTrue);
      expect(trades.any((t) => t.isSell), isTrue);
    });

    test('TradeHistoryNotifier gerencia busca, filtros de tipo e atualização de estado', () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode([
            {
              'id': 'TRD-1',
              'type': 'buy',
              'amount': 100.0,
              'price': 1.45,
              'notes': 'Marketplace Buy',
              'time': '2026-10-26T10:00:00Z',
            },
            {
              'id': 'TRD-2',
              'type': 'sell',
              'amount': 50.0,
              'price': 1.46,
              'notes': 'Marketplace Sell',
              'time': '2026-10-26T11:00:00Z',
            },
            {
              'id': 'TRD-3',
              'type': 'buy',
              'amount': 300.0,
              'price': 1.44,
              'notes': 'Whale Buy DTC',
              'time': '2026-10-26T12:00:00Z',
            },
          ]),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final containerRef = ProviderContainer(
        overrides: [
          orquestradorApiProvider.overrideWithValue(OrquestradorApi(client: mockClient)),
        ],
      );

      final notifier = containerRef.read(tradeHistoryStateProvider.notifier);

      // Espera carregamento
      await notifier.fetchTrades();
      var state = containerRef.read(tradeHistoryStateProvider);

      expect(state.isLoading, isFalse);
      expect(state.trades.length, 3);
      expect(state.filteredTrades.length, 3);

      // Filtro Buy
      notifier.setFilter(TradeFilterType.buy);
      state = containerRef.read(tradeHistoryStateProvider);
      expect(state.filter, TradeFilterType.buy);
      expect(state.filteredTrades.length, 2);
      expect(state.filteredTrades.every((t) => t.isBuy), isTrue);

      // Filtro Sell
      notifier.setFilter(TradeFilterType.sell);
      state = containerRef.read(tradeHistoryStateProvider);
      expect(state.filter, TradeFilterType.sell);
      expect(state.filteredTrades.length, 1);
      expect(state.filteredTrades.first.id, 'TRD-2');

      // Voltar para All
      notifier.setFilter(TradeFilterType.all);
      state = containerRef.read(tradeHistoryStateProvider);
      expect(state.filteredTrades.length, 3);

      // Busca textual
      notifier.setSearchQuery('Whale');
      state = containerRef.read(tradeHistoryStateProvider);
      expect(state.filteredTrades.length, 1);
      expect(state.filteredTrades.first.id, 'TRD-3');

      // Busca sem correspondência
      notifier.setSearchQuery('NonExistentTerm123');
      state = containerRef.read(tradeHistoryStateProvider);
      expect(state.filteredTrades.isEmpty, isTrue);

      // Limpar busca
      notifier.setSearchQuery('');
      state = containerRef.read(tradeHistoryStateProvider);
      expect(state.filteredTrades.length, 3);
    });
  });
}
