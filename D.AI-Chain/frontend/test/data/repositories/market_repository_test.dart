import 'dart:convert';
import 'package:daichain_web/core/logging/app_logger.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/market_repository.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  group('MarketRepository & Catalog Tests (D01/D04 • Sprint 17/20 & T01/T02 • Sprint 21)', () {
    test('getTickers obtém cotações da API do Orquestrador e calcula pares derivados', () async {
      final mockClient = MockClient((request) async {
        if (request.url.path.endsWith('/Marketplace/price')) {
          return http.Response(
            jsonEncode({
              'price': 2.00,
              'changePercent': 5.50,
              'high24h': 2.10,
              'low24h': 1.90,
            }),
            200,
            headers: {'content-type': 'application/json'},
          );
        }
        return http.Response('[]', 200);
      });

      final api = OrquestradorApi(
        client: mockClient,
        logger: AppLogger(name: 'TestApi'),
      );
      final repo = MarketRepository(api: api, logger: AppLogger(name: 'TestRepo'));

      final tickers = await repo.getTickers();

      expect(tickers.length, greaterThanOrEqualTo(7));

      final dtcBrl = tickers.firstWhere((t) => t.pair == 'DTC/BRL');
      expect(dtcBrl.price, 2.00 * 5.65); // 11.30
      expect(dtcBrl.changePercent24h, 5.50);
      expect(dtcBrl.isPositive, isTrue);
      expect(dtcBrl.formattedPrice, 'R\$ 11.30');
      expect(dtcBrl.formattedChange, '+5.50%');

      final dtcUsd = tickers.firstWhere((t) => t.pair == 'DTC/USD');
      expect(dtcUsd.price, 2.00);
      expect(dtcUsd.formattedPrice, '\$ 2.0000');
      expect(dtcUsd.category, MarketCategory.dtc);

      final daiUsd = tickers.firstWhere((t) => t.pair == 'DAI/USD');
      expect(daiUsd.price, 1.0002);
      expect(daiUsd.isPositive, isTrue);
      expect(daiUsd.category, MarketCategory.stablecoin);

      final ethDtc = tickers.firstWhere((t) => t.pair == 'ETH/DTC');
      expect(ethDtc.price, 1850.50 / 2.00);
      expect(ethDtc.isPositive, isFalse);
      expect(ethDtc.category, MarketCategory.l1Defi);
    });

    test('getTickers retorna fallback local determinístico em caso de falha de rede/API', () async {
      final mockClient = MockClient((request) async {
        return http.Response('{"error": "Service unavailable"}', 503);
      });

      final api = OrquestradorApi(
        client: mockClient,
        logger: AppLogger(name: 'TestApi'),
      );
      final repo = MarketRepository(api: api, logger: AppLogger(name: 'TestRepo'));

      final tickers = await repo.getTickers();

      expect(tickers.isNotEmpty, isTrue);
      final dtcBrl = tickers.firstWhere((t) => t.pair == 'DTC/BRL');
      expect(dtcBrl.price, 8.19);
      expect(dtcBrl.changePercent24h, 2.45);
    });

    test('getCandles faz parse da resposta da API ou utiliza mock determinístico', () async {
      final mockClient = MockClient((request) async {
        if (request.url.path.contains('/Marketplace/candles')) {
          return http.Response(
            jsonEncode([
              {
                'time': '2026-10-26T12:00:00Z',
                'o': 1.45,
                'c': 1.48,
                'h': 1.50,
                'l': 1.44,
                'volume': 10000,
              },
              {
                'time': '2026-10-26T13:00:00Z',
                'o': 1.48,
                'c': 1.46,
                'h': 1.49,
                'l': 1.45,
                'volume': 12000,
              },
            ]),
            200,
            headers: {'content-type': 'application/json'},
          );
        }
        return http.Response('{}', 200);
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = MarketRepository(api: api);

      final candles = await repo.getCandles(minutes: 60);
      expect(candles.length, 2);
      expect(candles.first.open, 1.45);
      expect(candles.first.close, 1.48);
      expect(candles.last.close, 1.46);

      // Em erro 500, o fallback produz lista determinística de 24 velas
      final errorClient = MockClient((request) async => http.Response('Error', 500));
      final errorRepo = MarketRepository(api: OrquestradorApi(client: errorClient));
      final fallbackCandles = await errorRepo.getCandles(minutes: 60);
      expect(fallbackCandles.length, 24);
      expect(fallbackCandles.first.open, greaterThan(0));
    });

    test('MarketState filteredItems filtra por busca textual, categoria e ordenação (T02 • Sprint 21)', () {
      const items = [
        MarketTickerItem(
          pair: 'DTC/USD',
          baseAsset: 'DTC',
          quoteAsset: 'USD',
          name: 'DAI Token Core',
          category: MarketCategory.dtc,
          price: 1.45,
          changePercent24h: 3.5,
          volume24h: 120000,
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
        ),
        MarketTickerItem(
          pair: 'DAI/USD',
          baseAsset: 'DAI',
          quoteAsset: 'USD',
          name: 'Dai Stablecoin',
          category: MarketCategory.stablecoin,
          price: 1.00,
          changePercent24h: 0.01,
          volume24h: 95000,
        ),
      ];

      // 1. Sem filtros: todos os 3
      const state1 = MarketState(items: items);
      expect(state1.filteredItems.length, 3);

      // 2. Busca por query "ETH"
      final state2 = state1.copyWith(searchQuery: 'ETH');
      expect(state2.filteredItems.length, 1);
      expect(state2.filteredItems.first.pair, 'ETH/DTC');

      // 3. Busca por nome "Stablecoin"
      final state3 = state1.copyWith(searchQuery: 'stablecoin');
      expect(state3.filteredItems.length, 1);
      expect(state3.filteredItems.first.pair, 'DAI/USD');

      // 4. Filtrar por categoria DTC
      final state4 = state1.copyWith(selectedCategory: MarketCategory.dtc);
      expect(state4.filteredItems.length, 1);
      expect(state4.filteredItems.first.pair, 'DTC/USD');

      // 5. Ordenação por volume decrescente
      final state5 = state1.copyWith(selectedSort: MarketSortOption.volume);
      final sortedVol = state5.filteredItems;
      expect(sortedVol.first.pair, 'DTC/USD'); // 120000
      expect(sortedVol[1].pair, 'DAI/USD');    // 95000
      expect(sortedVol[2].pair, 'ETH/DTC');    // 85000

      // 6. Ordenação por variação 24h
      final state6 = state1.copyWith(selectedSort: MarketSortOption.change24h);
      final sortedChange = state6.filteredItems;
      expect(sortedChange.first.pair, 'DTC/USD'); // +3.5%
      expect(sortedChange.last.pair, 'ETH/DTC');  // -1.2%
    });

    test('MarketNotifier gerencia estado, filtros, ordenação e garante flag isMock sempre ativa (D04)', () async {
      final mockClient = MockClient((request) async {
        if (request.url.path.contains('/Marketplace/price')) {
          return http.Response(
            jsonEncode({'price': 1.50, 'changePercent': 1.20}),
            200,
            headers: {'content-type': 'application/json'},
          );
        }
        return http.Response('[]', 200);
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = MarketRepository(api: api);
      final notifier = MarketNotifier(repo);

      await Future<void>.delayed(const Duration(milliseconds: 50));

      expect(notifier.state.isLoading, isFalse);
      expect(notifier.state.items.isNotEmpty, isTrue);
      expect(notifier.state.candles.isNotEmpty, isTrue);
      // AC D04: Honestidade - isMock é sempre true
      expect(notifier.state.isMock, isTrue);

      // Alterar timeframe para 240 minutos
      await notifier.setTimeframe(240);
      expect(notifier.state.selectedTimeframeMinutes, 240);
      expect(notifier.state.candles.isNotEmpty, isTrue);

      // Filtros de busca e categoria
      notifier.setSearchQuery('BTC');
      expect(notifier.state.searchQuery, 'BTC');

      notifier.setCategory(MarketCategory.l1Defi);
      expect(notifier.state.selectedCategory, MarketCategory.l1Defi);

      notifier.setSort(MarketSortOption.change24h);
      expect(notifier.state.selectedSort, MarketSortOption.change24h);

      notifier.selectPair('ETH/DTC');
      expect(notifier.state.selectedPair, 'ETH/DTC');
    });
  });
}
