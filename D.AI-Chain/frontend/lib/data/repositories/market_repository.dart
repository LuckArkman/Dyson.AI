import 'dart:async';
import 'dart:math';
import 'package:equatable/equatable.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/logging/app_logger.dart';
import '../../domain/market/market_candle.dart';
import '../network/orquestrador_api.dart';

/// Categorias de mercado no Catálogo / Hub (Sprint 21 • T01/T02).
enum MarketCategory {
  all,
  dtc,
  l1Defi,
  stablecoin,
}

/// Opções de ordenação do catálogo de mercado (Sprint 21 • T02).
enum MarketSortOption {
  volume,
  change24h,
  priceDesc,
  name,
}

/// Item de cotação do ticker e catálogo de mercado (Sprint 17/20/21 • D01/D04/T01/T02).
class MarketTickerItem extends Equatable {
  const MarketTickerItem({
    required this.pair,
    required this.baseAsset,
    required this.quoteAsset,
    required this.price,
    required this.changePercent24h,
    this.name,
    this.category = MarketCategory.dtc,
    this.high24h,
    this.low24h,
    this.volume24h,
    this.sparkline = const [],
  });

  final String pair;
  final String baseAsset;
  final String quoteAsset;
  final double price;
  final double changePercent24h;
  final String? name;
  final MarketCategory category;
  final double? high24h;
  final double? low24h;
  final double? volume24h;
  final List<double> sparkline;

  bool get isPositive => changePercent24h >= 0;

  String get displayName => name ?? '$baseAsset Token';

  String get formattedPrice {
    final prefix = switch (quoteAsset) {
      'BRL' => 'R\$ ',
      'USD' => '\$ ',
      _ => '',
    };
    final decimals = price < 10 ? 4 : 2;
    return '$prefix${price.toStringAsFixed(decimals)}';
  }

  String get formattedChange {
    final sign = isPositive ? '+' : '';
    return '$sign${changePercent24h.toStringAsFixed(2)}%';
  }

  String get formattedVolume {
    if (volume24h == null || volume24h == 0) return '-';
    if (volume24h! >= 1000000) {
      return '\$${(volume24h! / 1000000).toStringAsFixed(2)}M';
    } else if (volume24h! >= 1000) {
      return '\$${(volume24h! / 1000).toStringAsFixed(1)}K';
    }
    return '\$${volume24h!.toStringAsFixed(0)}';
  }

  @override
  List<Object?> get props => [
        pair,
        price,
        changePercent24h,
        name,
        category,
        volume24h,
        sparkline,
      ];
}

/// Estado do módulo de mercado (D04 • Sprint 20 & T01/T02 • Sprint 21).
class MarketState extends Equatable {
  const MarketState({
    this.items = const [],
    this.candles = const [],
    this.selectedTimeframeMinutes = 60,
    this.isMock = true, // Honestidade D04: Mercado em modo simulação/lab
    this.isLoading = false,
    this.lastUpdated,
    this.errorMessage,
    this.searchQuery = '',
    this.selectedCategory = MarketCategory.all,
    this.selectedSort = MarketSortOption.volume,
    this.selectedPair = 'DTC/USD',
  });

  final List<MarketTickerItem> items;
  final List<MarketCandle> candles;
  final int selectedTimeframeMinutes;
  final bool isMock;
  final bool isLoading;
  final DateTime? lastUpdated;
  final String? errorMessage;
  final String searchQuery;
  final MarketCategory selectedCategory;
  final MarketSortOption selectedSort;
  final String selectedPair;

  /// Retorna lista filtrada por categoria e texto de busca, e ordenada (Sprint 21 • T02).
  List<MarketTickerItem> get filteredItems {
    var result = List<MarketTickerItem>.from(items);

    // 1. Filtrar por categoria
    if (selectedCategory != MarketCategory.all) {
      result =
          result.where((item) => item.category == selectedCategory).toList();
    }

    // 2. Filtrar por texto de busca (case insensitive)
    final q = searchQuery.trim().toLowerCase();
    if (q.isNotEmpty) {
      result = result.where((item) {
        final pairMatch = item.pair.toLowerCase().contains(q);
        final baseMatch = item.baseAsset.toLowerCase().contains(q);
        final quoteMatch = item.quoteAsset.toLowerCase().contains(q);
        final nameMatch = item.displayName.toLowerCase().contains(q);
        return pairMatch || baseMatch || quoteMatch || nameMatch;
      }).toList();
    }

    // 3. Ordenação
    switch (selectedSort) {
      case MarketSortOption.volume:
        result.sort((a, b) => (b.volume24h ?? 0).compareTo(a.volume24h ?? 0));
      case MarketSortOption.change24h:
        result.sort((a, b) => b.changePercent24h.compareTo(a.changePercent24h));
      case MarketSortOption.priceDesc:
        result.sort((a, b) => b.price.compareTo(a.price));
      case MarketSortOption.name:
        result.sort((a, b) => a.pair.compareTo(b.pair));
    }

    return result;
  }

  MarketState copyWith({
    List<MarketTickerItem>? items,
    List<MarketCandle>? candles,
    int? selectedTimeframeMinutes,
    bool? isMock,
    bool? isLoading,
    DateTime? lastUpdated,
    String? errorMessage,
    String? searchQuery,
    MarketCategory? selectedCategory,
    MarketSortOption? selectedSort,
    String? selectedPair,
  }) {
    return MarketState(
      items: items ?? this.items,
      candles: candles ?? this.candles,
      selectedTimeframeMinutes:
          selectedTimeframeMinutes ?? this.selectedTimeframeMinutes,
      isMock: isMock ?? this.isMock,
      isLoading: isLoading ?? this.isLoading,
      lastUpdated: lastUpdated ?? this.lastUpdated,
      errorMessage: errorMessage,
      searchQuery: searchQuery ?? this.searchQuery,
      selectedCategory: selectedCategory ?? this.selectedCategory,
      selectedSort: selectedSort ?? this.selectedSort,
      selectedPair: selectedPair ?? this.selectedPair,
    );
  }

  @override
  List<Object?> get props => [
        items,
        candles,
        selectedTimeframeMinutes,
        isMock,
        isLoading,
        lastUpdated,
        errorMessage,
        searchQuery,
        selectedCategory,
        selectedSort,
        selectedPair,
      ];
}

/// Repositório para cotações, velas e métricas de mercado.
class MarketRepository {
  MarketRepository({
    required this.api,
    AppLogger? logger,
  }) : _logger = logger ?? AppLogger(name: 'MarketRepository');

  final OrquestradorApi api;
  final AppLogger _logger;

  Future<List<MarketTickerItem>> getTickers() async {
    _logger.info('Buscando cotações no Orquestrador...');
    try {
      final res = await api.getMarketPrice();
      final dtcUsdPrice = (res['price'] is num)
          ? (res['price'] as num).toDouble()
          : (double.tryParse(res['price']?.toString() ?? '1.45') ?? 1.45);
      final changePercent = (res['changePercent'] is num)
          ? (res['changePercent'] as num).toDouble()
          : (double.tryParse(res['changePercent']?.toString() ?? '2.4') ?? 2.4);

      // Cotação estimada em BRL (câmbio base 5.65)
      final dtcBrlPrice = dtcUsdPrice * 5.65;

      // Sparklines simuladas para cada ativo
      final dtcSparkline = [
        dtcUsdPrice * 0.96,
        dtcUsdPrice * 0.98,
        dtcUsdPrice * 0.97,
        dtcUsdPrice * 0.99,
        dtcUsdPrice * 1.01,
        dtcUsdPrice * 1.00,
        dtcUsdPrice * 1.02,
        dtcUsdPrice,
      ];

      return [
        MarketTickerItem(
          pair: 'DTC/USD',
          baseAsset: 'DTC',
          quoteAsset: 'USD',
          name: 'DAI Token Core (USD)',
          category: MarketCategory.dtc,
          price: dtcUsdPrice,
          changePercent24h: changePercent,
          high24h: dtcUsdPrice * 1.05,
          low24h: dtcUsdPrice * 0.95,
          volume24h: 124500.0,
          sparkline: dtcSparkline,
        ),
        MarketTickerItem(
          pair: 'DTC/BRL',
          baseAsset: 'DTC',
          quoteAsset: 'BRL',
          name: 'DAI Token Core (BRL)',
          category: MarketCategory.dtc,
          price: dtcBrlPrice,
          changePercent24h: changePercent,
          high24h: dtcBrlPrice * 1.05,
          low24h: dtcBrlPrice * 0.95,
          volume24h: 310200.0,
          sparkline: dtcSparkline.map((v) => v * 5.65).toList(),
        ),
        MarketTickerItem(
          pair: 'ETH/DTC',
          baseAsset: 'ETH',
          quoteAsset: 'DTC',
          name: 'Ethereum (Wrapped)',
          category: MarketCategory.l1Defi,
          price: 1850.50 / dtcUsdPrice,
          changePercent24h: -1.15,
          high24h: (1850.50 / dtcUsdPrice) * 1.03,
          low24h: (1850.50 / dtcUsdPrice) * 0.97,
          volume24h: 88400.0,
          sparkline: const [1280.0, 1275.0, 1278.0, 1270.0, 1276.0],
        ),
        MarketTickerItem(
          pair: 'SOL/DTC',
          baseAsset: 'SOL',
          quoteAsset: 'DTC',
          name: 'Solana (Wrapped)',
          category: MarketCategory.l1Defi,
          price: 136.50 / dtcUsdPrice,
          changePercent24h: 4.80,
          high24h: (136.50 / dtcUsdPrice) * 1.06,
          low24h: (136.50 / dtcUsdPrice) * 0.96,
          volume24h: 42100.0,
          sparkline: const [90.0, 91.5, 92.0, 93.8, 94.2],
        ),
        MarketTickerItem(
          pair: 'BTC/DTC',
          baseAsset: 'BTC',
          quoteAsset: 'DTC',
          name: 'Bitcoin (Wrapped)',
          category: MarketCategory.l1Defi,
          price: 65500.0 / dtcUsdPrice,
          changePercent24h: 0.75,
          high24h: (65500.0 / dtcUsdPrice) * 1.02,
          low24h: (65500.0 / dtcUsdPrice) * 0.98,
          volume24h: 245000.0,
          sparkline: const [44900.0, 45100.0, 45050.0, 45200.0],
        ),
        MarketTickerItem(
          pair: 'DAI/USD',
          baseAsset: 'DAI',
          quoteAsset: 'USD',
          name: 'Dai Stablecoin',
          category: MarketCategory.stablecoin,
          price: 1.0002,
          changePercent24h: 0.02,
          high24h: 1.0010,
          low24h: 0.9995,
          volume24h: 95000.0,
          sparkline: const [1.0001, 1.0000, 1.0003, 0.9998, 1.0002],
        ),
        MarketTickerItem(
          pair: 'USDT/USD',
          baseAsset: 'USDT',
          quoteAsset: 'USD',
          name: 'Tether USD',
          category: MarketCategory.stablecoin,
          price: 1.0001,
          changePercent24h: -0.01,
          high24h: 1.0005,
          low24h: 0.9998,
          volume24h: 110000.0,
          sparkline: const [1.0002, 1.0001, 1.0000, 1.0001],
        ),
      ];
    } catch (e) {
      _logger.warning(
          'Falha ao obter cotações da API ($e). Usando fallback local...');
      return const [
        MarketTickerItem(
          pair: 'DTC/USD',
          baseAsset: 'DTC',
          quoteAsset: 'USD',
          name: 'DAI Token Core (USD)',
          category: MarketCategory.dtc,
          price: 1.45,
          changePercent24h: 2.45,
          volume24h: 124500.0,
          sparkline: [1.41, 1.43, 1.42, 1.44, 1.45],
        ),
        MarketTickerItem(
          pair: 'DTC/BRL',
          baseAsset: 'DTC',
          quoteAsset: 'BRL',
          name: 'DAI Token Core (BRL)',
          category: MarketCategory.dtc,
          price: 8.19,
          changePercent24h: 2.45,
          volume24h: 310200.0,
          sparkline: [8.0, 8.1, 8.05, 8.15, 8.19],
        ),
        MarketTickerItem(
          pair: 'ETH/DTC',
          baseAsset: 'ETH',
          quoteAsset: 'DTC',
          name: 'Ethereum (Wrapped)',
          category: MarketCategory.l1Defi,
          price: 1276.0,
          changePercent24h: -1.15,
          volume24h: 88400.0,
          sparkline: [1280.0, 1275.0, 1278.0, 1270.0, 1276.0],
        ),
        MarketTickerItem(
          pair: 'SOL/DTC',
          baseAsset: 'SOL',
          quoteAsset: 'DTC',
          name: 'Solana (Wrapped)',
          category: MarketCategory.l1Defi,
          price: 94.2,
          changePercent24h: 4.80,
          volume24h: 42100.0,
          sparkline: [90.0, 91.5, 92.0, 93.8, 94.2],
        ),
        MarketTickerItem(
          pair: 'BTC/DTC',
          baseAsset: 'BTC',
          quoteAsset: 'DTC',
          name: 'Bitcoin (Wrapped)',
          category: MarketCategory.l1Defi,
          price: 45200.0,
          changePercent24h: 0.75,
          volume24h: 245000.0,
          sparkline: [44900.0, 45100.0, 45050.0, 45200.0],
        ),
        MarketTickerItem(
          pair: 'DAI/USD',
          baseAsset: 'DAI',
          quoteAsset: 'USD',
          name: 'Dai Stablecoin',
          category: MarketCategory.stablecoin,
          price: 1.0002,
          changePercent24h: 0.02,
          volume24h: 95000.0,
          sparkline: [1.0, 1.0001, 0.9999, 1.0],
        ),
        MarketTickerItem(
          pair: 'USDT/USD',
          baseAsset: 'USDT',
          quoteAsset: 'USD',
          name: 'Tether USD',
          category: MarketCategory.stablecoin,
          price: 1.0001,
          changePercent24h: -0.01,
          volume24h: 110000.0,
          sparkline: [1.0002, 1.0001, 1.0000, 1.0001],
        ),
      ];
    }
  }

  /// Busca histórico de velas ou retorna simulação determinística de laboratório.
  Future<List<MarketCandle>> getCandles({int minutes = 60}) async {
    _logger.info(
        'Buscando velas de mercado para timeframe de $minutes minutos...');
    try {
      final rawList = await api.getMarketCandles(minutes: minutes);
      if (rawList.isNotEmpty) {
        return rawList
            .map((item) => MarketCandle.fromJson(item as Map<String, dynamic>))
            .toList();
      }
    } catch (e) {
      _logger.warning(
          'Falha ao obter velas da API ($e). Utilizando mock determinístico...');
    }

    // Fallback sempre transparente e honesto (D04)
    final interval = max(1, minutes ~/ 24);
    return MarketCandle.mockCandles(
      count: 24,
      basePrice: 1.45,
      intervalMinutes: interval,
    );
  }
}

class MarketNotifier extends StateNotifier<MarketState> {
  MarketNotifier(this._repository) : super(const MarketState()) {
    refresh();
  }

  final MarketRepository _repository;

  Future<void> refresh() async {
    state = state.copyWith(isLoading: true);
    try {
      final items = await _repository.getTickers();
      final candles = await _repository.getCandles(
        minutes: state.selectedTimeframeMinutes,
      );
      state = state.copyWith(
        items: items,
        candles: candles,
        isMock: true,
        isLoading: false,
        lastUpdated: DateTime.now(),
      );
    } catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: e.toString(),
      );
    }
  }

  Future<void> setTimeframe(int minutes) async {
    state = state.copyWith(selectedTimeframeMinutes: minutes, isLoading: true);
    try {
      final candles = await _repository.getCandles(minutes: minutes);
      state = state.copyWith(
        candles: candles,
        isLoading: false,
        lastUpdated: DateTime.now(),
      );
    } catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: e.toString(),
      );
    }
  }

  void setSearchQuery(String query) {
    state = state.copyWith(searchQuery: query);
  }

  void setCategory(MarketCategory category) {
    state = state.copyWith(selectedCategory: category);
  }

  void setSort(MarketSortOption sort) {
    state = state.copyWith(selectedSort: sort);
  }

  void selectPair(String pair) {
    state = state.copyWith(selectedPair: pair);
  }
}

final marketRepositoryProvider = Provider<MarketRepository>((ref) {
  final api = ref.watch(orquestradorApiProvider);
  return MarketRepository(api: api);
});

final marketStateProvider =
    StateNotifierProvider<MarketNotifier, MarketState>((ref) {
  final repo = ref.watch(marketRepositoryProvider);
  return MarketNotifier(repo);
});
