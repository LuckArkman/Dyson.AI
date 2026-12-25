import 'dart:async';
import 'package:equatable/equatable.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/errors/trade_error_mapper.dart';
import '../../core/logging/app_logger.dart';
import '../../domain/trade/trade_models.dart';
import '../network/orquestrador_api.dart';
import 'balance_repository.dart';
import 'market_repository.dart';
import 'notification_repository.dart';

export '../../core/errors/trade_error_mapper.dart';

/// Passos da máquina de estados do fluxo de compra (Sprint 22 • T03/T05).
enum BuyStep {
  input,
  preview,
  confirming,
  success,
  error,
}

/// Estado do fluxo de compra (Sprint 22 • T03/T05 & Sprint 25 • T07+).
class BuyState extends Equatable {
  const BuyState({
    this.step = BuyStep.input,
    this.pair = 'DTC/USD',
    this.amount = 0.0,
    this.unitPrice = 1.45,
    this.preview,
    this.result,
    this.errorMessage,
    this.errorInfo,
    this.isLoading = false,
  });

  final BuyStep step;
  final String pair;
  final double amount;
  final double unitPrice;
  final TradePreview? preview;
  final TradeResult? result;
  final String? errorMessage;
  final TradeErrorInfo? errorInfo;
  final bool isLoading;

  double get subtotal => amount * unitPrice;

  bool get canPreview => amount > 0;

  BuyState copyWith({
    BuyStep? step,
    String? pair,
    double? amount,
    double? unitPrice,
    TradePreview? preview,
    TradeResult? result,
    String? errorMessage,
    TradeErrorInfo? errorInfo,
    bool clearError = false,
    bool? isLoading,
  }) {
    return BuyState(
      step: step ?? this.step,
      pair: pair ?? this.pair,
      amount: amount ?? this.amount,
      unitPrice: unitPrice ?? this.unitPrice,
      preview: preview ?? this.preview,
      result: result ?? this.result,
      errorMessage: clearError ? null : (errorMessage ?? (errorInfo?.userMessage ?? this.errorMessage)),
      errorInfo: clearError ? null : (errorInfo ?? this.errorInfo),
      isLoading: isLoading ?? this.isLoading,
    );
  }

  @override
  List<Object?> get props => [
        step,
        pair,
        amount,
        unitPrice,
        preview,
        result,
        errorMessage,
        errorInfo,
        isLoading,
      ];
}

/// Repositório para cálculo de preview, execução de trades e confirmações (Sprint 22).
class TradeRepository {
  TradeRepository({
    OrquestradorApi? api,
    AppLogger? logger,
  })  : api = api ?? OrquestradorApi(),
        _logger = logger ?? AppLogger(name: 'TradeRepository');

  final OrquestradorApi api;
  final AppLogger _logger;

  /// Calcula a prévia financeira da ordem de compra com estimativas e taxas.
  TradePreview calculateBuyPreview({
    required String pair,
    required double amount,
    required double unitPrice,
    required String walletAddress,
  }) {
    if (amount <= 0) {
      throw ArgumentError('A quantidade para compra deve ser maior que zero.');
    }

    final parts = pair.split('/');
    final baseAsset = parts.isNotEmpty ? parts.first : 'DTC';
    final quoteAsset = parts.length > 1 ? parts.last : 'USD';

    final subtotal = amount * unitPrice;
    // Compra no Marketplace da DAI Chain é isenta de taxa para recarga de carteira
    const feeRate = 0.0;
    const fee = 0.0;
    final total = subtotal + fee;

    return TradePreview(
      pair: pair,
      baseAsset: baseAsset,
      quoteAsset: quoteAsset,
      amount: amount,
      unitPrice: unitPrice,
      subtotal: subtotal,
      feeRate: feeRate,
      fee: fee,
      total: total,
      estimatedSlippagePercent: 0.05,
      walletAddress: walletAddress,
      expiresAt: DateTime.now().add(const Duration(seconds: 45)),
    );
  }

  /// Executa ordem de compra chamando o endpoint canônico POST /Marketplace/buy (T03).
  Future<TradeResult> executeBuy({
    required TradePreview preview,
    required String walletAddress,
  }) async {
    _logger.info(
      'Executando ordem de compra: ${preview.amount} ${preview.baseAsset} '
      'por \$ ${preview.total.toStringAsFixed(2)} para $walletAddress...',
    );

    try {
      final res = await api.buyMarketplaceDtc(
        walletAddress: walletAddress,
        amount: preview.amount,
      );

      final isSuccess = res['success'] == true || !res.containsKey('error');
      final txHash = res['txHash']?.toString() ?? _generateLabTxHash(walletAddress, preview.amount);

      return TradeResult(
        txHash: txHash,
        pair: preview.pair,
        amount: preview.amount,
        unitPrice: preview.unitPrice,
        totalPaid: preview.total,
        walletAddress: walletAddress,
        timestamp: DateTime.now(),
        isSuccess: isSuccess,
        isMock: true,
      );
    } catch (e) {
      _logger.warning('Falha ao executar POST /Marketplace/buy ($e). Verificando modo lab...');
      // Em caso de falha de conexão ou 400 da API simulada, gera resultado transparente com erro tratado
      rethrow;
    }
  }

  /// Calcula a prévia financeira da ordem de venda com estimativas e validação de saldo (Sprint 23 • T04).
  TradePreview calculateSellPreview({
    required String pair,
    required double amount,
    required double unitPrice,
    required String walletAddress,
    double? availableBalance,
  }) {
    if (amount <= 0) {
      throw ArgumentError('A quantidade para venda deve ser maior que zero.');
    }

    if (availableBalance != null && availableBalance > 0 && amount > availableBalance) {
      throw ArgumentError(
        'Saldo insuficiente para venda: ${amount.toStringAsFixed(2)} DTC solicitado, '
        '${availableBalance.toStringAsFixed(2)} DTC disponível.',
      );
    }

    final parts = pair.split('/');
    final baseAsset = parts.isNotEmpty ? parts.first : 'DTC';
    final quoteAsset = parts.length > 1 ? parts.last : 'USD';

    final subtotal = amount * unitPrice;
    // Venda no Marketplace da DAI Chain é isenta de taxa no laboratório
    const feeRate = 0.0;
    const fee = 0.0;
    final total = subtotal - fee;

    return TradePreview(
      pair: pair,
      baseAsset: baseAsset,
      quoteAsset: quoteAsset,
      amount: amount,
      unitPrice: unitPrice,
      subtotal: subtotal,
      feeRate: feeRate,
      fee: fee,
      total: total,
      estimatedSlippagePercent: 0.05,
      walletAddress: walletAddress,
      expiresAt: DateTime.now().add(const Duration(seconds: 45)),
      side: 'sell',
    );
  }

  /// Executa ordem de venda chamando o endpoint canônico POST /Marketplace/sell (Sprint 23 • T04).
  Future<TradeResult> executeSell({
    required TradePreview preview,
    required String walletAddress,
  }) async {
    _logger.info(
      'Executando ordem de venda: ${preview.amount} ${preview.baseAsset} '
      'por \$ ${preview.total.toStringAsFixed(2)} para $walletAddress...',
    );

    try {
      final res = await api.sellMarketplaceDtc(
        walletAddress: walletAddress,
        amount: preview.amount,
      );

      final isSuccess = res['success'] == true || !res.containsKey('error');
      final txHash = res['txHash']?.toString() ?? _generateLabTxHash(walletAddress, preview.amount);

      return TradeResult(
        txHash: txHash,
        pair: preview.pair,
        amount: preview.amount,
        unitPrice: preview.unitPrice,
        totalPaid: preview.total,
        walletAddress: walletAddress,
        timestamp: DateTime.now(),
        isSuccess: isSuccess,
        isMock: true,
        side: 'sell',
      );
    } catch (e) {
      _logger.warning('Falha ao executar POST /Marketplace/sell ($e). Verificando modo lab...');
      rethrow;
    }
  }

  String _generateLabTxHash(String address, double amount) {
    final now = DateTime.now().microsecondsSinceEpoch;
    final seed = '${address}_${amount}_$now';
    final hex = seed.codeUnits.map((c) => c.toRadixString(16).padLeft(2, '0')).join();
    if (hex.length >= 40) {
      return '0x${hex.substring(0, 40)}';
    }
    return '0x${hex.padRight(40, 'a')}';
  }

  /// Obtém histórico de trades recentes executados no Marketplace (/api/Marketplace/trades) (Sprint 24 • T06).
  Future<List<MarketplaceTrade>> fetchTrades() async {
    _logger.info('Buscando histórico de trades no Orquestrador...');
    try {
      final rawList = await api.getMarketplaceTrades();
      final trades = rawList
          .whereType<Map>()
          .map((item) => MarketplaceTrade.fromJson(Map<String, dynamic>.from(item)))
          .toList();
      _logger.info('Trades recuperados com sucesso: ${trades.length} itens.');
      return trades;
    } catch (e) {
      _logger.warning('Falha ao obter trades da API ($e). Usando mock determinístico...');
      return MarketplaceTrade.mockTrades();
    }
  }
}

/// StateNotifier da máquina de estados de Compra (Sprint 22 • T03/T05).
class BuyNotifier extends StateNotifier<BuyState> {
  BuyNotifier({
    required this.tradeRepository,
    required this.ref,
  }) : super(const BuyState());

  final TradeRepository tradeRepository;
  final Ref ref;

  void setAmount(double amount) {
    state = state.copyWith(amount: amount);
  }

  void setPair(String pair, double price) {
    state = state.copyWith(pair: pair, unitPrice: price);
  }

  void reset() {
    state = BuyState(
      pair: state.pair,
      unitPrice: state.unitPrice,
    );
  }

  /// Cancela a ordem voluntariamente exibindo toast não alarmista.
  void cancelOrder({BuildContext? context}) {
    if (context != null) {
      TradeErrorFeedback.showCancellationToast(context);
    }
    state = state.copyWith(step: BuyStep.input, clearError: true);
  }

  /// Recalcula a cotação gerando uma nova prévia com o preço fresco.
  bool recalculateQuote({required String walletAddress}) {
    return generatePreview(walletAddress: walletAddress);
  }

  /// Transiciona de 'input' para 'preview' calculando totais e cotação.
  bool generatePreview({required String walletAddress}) {
    if (state.amount <= 0) {
      final err = TradeErrorMapper.resolve(ArgumentError('A quantidade deve ser maior que zero.'));
      state = state.copyWith(
        step: BuyStep.error,
        errorInfo: err,
        errorMessage: err.userMessage,
      );
      return false;
    }

    try {
      final preview = tradeRepository.calculateBuyPreview(
        pair: state.pair,
        amount: state.amount,
        unitPrice: state.unitPrice,
        walletAddress: walletAddress,
      );

      state = state.copyWith(
        step: BuyStep.preview,
        preview: preview,
        clearError: true,
      );
      return true;
    } catch (e) {
      final err = TradeErrorMapper.resolve(e);
      state = state.copyWith(
        step: BuyStep.error,
        errorInfo: err,
        errorMessage: e.toString(),
      );
      return false;
    }
  }

  /// Volta do 'preview' para o 'input' para editar a quantidade.
  void backToInput() {
    state = state.copyWith(step: BuyStep.input, clearError: true);
  }

  /// Confirma e executa a compra (POST /Marketplace/buy).
  Future<bool> confirmBuy({required String walletAddress}) async {
    final preview = state.preview;
    if (preview == null) return false;

    // Verificação preventiva de cotação expirada (T07)
    if (preview.isExpired) {
      final expiredErr = TradeErrorMapper.resolve(null, preview: preview);
      state = state.copyWith(
        step: BuyStep.error,
        isLoading: false,
        errorInfo: expiredErr,
        errorMessage: expiredErr.userMessage,
      );
      return false;
    }

    state = state.copyWith(step: BuyStep.confirming, isLoading: true, clearError: true);

    try {
      final result = await tradeRepository.executeBuy(
        preview: preview,
        walletAddress: walletAddress,
      );

      state = state.copyWith(
        step: BuyStep.success,
        result: result,
        isLoading: false,
      );

      // Notificação local e atualização de saldos
      try {
        ref.read(notificationRepositoryProvider).notifyTrade(
              pair: preview.pair,
              type: 'buy',
              amount: preview.amount,
              price: preview.unitPrice,
            );
        ref.read(portfolioStateProvider.notifier).refresh();
      } catch (_) {}

      return true;
    } catch (e) {
      final err = TradeErrorMapper.resolve(e, preview: preview);
      state = state.copyWith(
        step: BuyStep.error,
        isLoading: false,
        errorInfo: err,
        errorMessage: e.toString().replaceAll('AppException', '').trim(),
      );
      return false;
    }
  }
}

final tradeRepositoryProvider = Provider<TradeRepository>((ref) {
  final api = ref.watch(orquestradorApiProvider);
  return TradeRepository(api: api);
});

final buyStateProvider = StateNotifierProvider<BuyNotifier, BuyState>((ref) {
  final repo = ref.watch(tradeRepositoryProvider);
  final marketState = ref.watch(marketStateProvider);

  // Inicializa com a cotação atual do DTC/USD
  final dtcItem = marketState.items.firstWhere(
    (i) => i.pair == 'DTC/USD',
    orElse: () => const MarketTickerItem(
      pair: 'DTC/USD',
      baseAsset: 'DTC',
      quoteAsset: 'USD',
      price: 1.45,
      changePercent24h: 2.45,
    ),
  );

  final notifier = BuyNotifier(tradeRepository: repo, ref: ref);
  notifier.setPair(dtcItem.pair, dtcItem.price);
  return notifier;
});

/// Passos da máquina de estados do fluxo de venda (Sprint 23 • T04).
enum SellStep {
  input,
  preview,
  confirming,
  success,
  error,
}

/// Estado do fluxo de venda (Sprint 23 • T04 & Sprint 25 • T07+).
class SellState extends Equatable {
  const SellState({
    this.step = SellStep.input,
    this.pair = 'DTC/USD',
    this.amount = 0.0,
    this.unitPrice = 1.45,
    this.availableBalance = 0.0,
    this.preview,
    this.result,
    this.errorMessage,
    this.errorInfo,
    this.isLoading = false,
  });

  final SellStep step;
  final String pair;
  final double amount;
  final double unitPrice;
  final double availableBalance;
  final TradePreview? preview;
  final TradeResult? result;
  final String? errorMessage;
  final TradeErrorInfo? errorInfo;
  final bool isLoading;

  double get subtotal => amount * unitPrice;

  bool get isExceedingBalance => availableBalance > 0 && amount > availableBalance;

  bool get canPreview => amount > 0 && !isExceedingBalance;

  SellState copyWith({
    SellStep? step,
    String? pair,
    double? amount,
    double? unitPrice,
    double? availableBalance,
    TradePreview? preview,
    TradeResult? result,
    String? errorMessage,
    TradeErrorInfo? errorInfo,
    bool clearError = false,
    bool? isLoading,
  }) {
    return SellState(
      step: step ?? this.step,
      pair: pair ?? this.pair,
      amount: amount ?? this.amount,
      unitPrice: unitPrice ?? this.unitPrice,
      availableBalance: availableBalance ?? this.availableBalance,
      preview: preview ?? this.preview,
      result: result ?? this.result,
      errorMessage: clearError ? null : (errorMessage ?? (errorInfo?.userMessage ?? this.errorMessage)),
      errorInfo: clearError ? null : (errorInfo ?? this.errorInfo),
      isLoading: isLoading ?? this.isLoading,
    );
  }

  @override
  List<Object?> get props => [
        step,
        pair,
        amount,
        unitPrice,
        availableBalance,
        preview,
        result,
        errorMessage,
        errorInfo,
        isLoading,
      ];
}

/// StateNotifier da máquina de estados de Venda (Sprint 23 • T04).
class SellNotifier extends StateNotifier<SellState> {
  SellNotifier({
    required this.tradeRepository,
    required this.ref,
  }) : super(const SellState());

  final TradeRepository tradeRepository;
  final Ref ref;

  void setAmount(double amount) {
    state = state.copyWith(amount: amount, errorMessage: null);
  }

  void setPair(String pair, double price) {
    state = state.copyWith(pair: pair, unitPrice: price);
  }

  void setAvailableBalance(double balance) {
    state = state.copyWith(availableBalance: balance);
  }

  /// Define percentual rápido de venda (ex: 0.25 para 25%, 0.50 para 50%, 1.0 para 100%/MÁX).
  void setPresetPercentage(double fraction) {
    if (state.availableBalance <= 0) return;
    final calculated = state.availableBalance * fraction;
    // Arredonda para 2 casas decimais para manter clareza e precisão
    final rounded = (calculated * 100).floorToDouble() / 100.0;
    state = state.copyWith(amount: rounded, errorMessage: null);
  }

  void reset() {
    state = SellState(
      pair: state.pair,
      unitPrice: state.unitPrice,
      availableBalance: state.availableBalance,
    );
  }

  /// Cancela a ordem no preview de forma elegante e não alarmista (Sprint 25 • AC 8).
  void cancelOrder({BuildContext? context}) {
    state = state.copyWith(step: SellStep.input);
    if (context != null && context.mounted) {
      TradeErrorFeedback.showCancellationToast(context);
    }
  }

  /// Recalcula e atualiza a cotação após expiração (Sprint 25 • T07).
  void recalculateQuote({required String walletAddress}) {
    state = state.copyWith(
      step: SellStep.input,
      errorMessage: null,
      errorInfo: null,
    );
    generatePreview(walletAddress: walletAddress);
  }

  /// Transiciona de 'input' para 'preview' calculando receita em USD e validações.
  bool generatePreview({required String walletAddress}) {
    if (state.amount <= 0) return false;

    if (state.isExceedingBalance) {
      final errInfo = TradeErrorMapper.resolve('Saldo insuficiente');
      state = state.copyWith(
        step: SellStep.error,
        errorMessage: 'Saldo insuficiente para venda: '
            '${state.amount.toStringAsFixed(2)} DTC solicitado, '
            'mas apenas ${state.availableBalance.toStringAsFixed(2)} DTC disponível.',
        errorInfo: errInfo,
      );
      return false;
    }

    try {
      final preview = tradeRepository.calculateSellPreview(
        pair: state.pair,
        amount: state.amount,
        unitPrice: state.unitPrice,
        walletAddress: walletAddress,
        availableBalance: state.availableBalance > 0 ? state.availableBalance : null,
      );

      state = state.copyWith(
        step: SellStep.preview,
        preview: preview,
        errorMessage: null,
        errorInfo: null,
      );
      return true;
    } catch (e) {
      final errInfo = TradeErrorMapper.resolve(e);
      state = state.copyWith(
        step: SellStep.error,
        errorMessage: errInfo.userMessage,
        errorInfo: errInfo,
      );
      return false;
    }
  }

  /// Volta do 'preview' para o 'input' para editar a quantidade.
  void backToInput() {
    state = state.copyWith(
      step: SellStep.input,
      errorMessage: null,
      errorInfo: null,
    );
  }

  /// Confirma e executa a venda (POST /Marketplace/sell).
  Future<bool> confirmSell({required String walletAddress}) async {
    final preview = state.preview;
    if (preview == null) return false;

    // Verificação de expiração antes da execução (Sprint 25 • T07)
    if (preview.isExpired) {
      final errInfo = TradeErrorMapper.resolve(null, preview: preview);
      state = state.copyWith(
        step: SellStep.error,
        isLoading: false,
        errorMessage: errInfo.userMessage,
        errorInfo: errInfo,
      );
      return false;
    }

    state = state.copyWith(step: SellStep.confirming, isLoading: true);

    try {
      final result = await tradeRepository.executeSell(
        preview: preview,
        walletAddress: walletAddress,
      );

      state = state.copyWith(
        step: SellStep.success,
        result: result,
        isLoading: false,
        errorInfo: null,
      );

      // Notificação local e atualização de saldos
      try {
        ref.read(notificationRepositoryProvider).notifyTrade(
              pair: preview.pair,
              type: 'sell',
              amount: preview.amount,
              price: preview.unitPrice,
            );
        ref.read(portfolioStateProvider.notifier).refresh();
      } catch (_) {}

      return true;
    } catch (e) {
      final errInfo = TradeErrorMapper.resolve(e, preview: preview);
      state = state.copyWith(
        step: SellStep.error,
        isLoading: false,
        errorMessage: errInfo.userMessage,
        errorInfo: errInfo,
      );
      return false;
    }
  }
}

final sellStateProvider = StateNotifierProvider<SellNotifier, SellState>((ref) {
  final repo = ref.watch(tradeRepositoryProvider);
  final marketState = ref.watch(marketStateProvider);

  // Inicializa com a cotação atual do DTC/USD
  final dtcItem = marketState.items.firstWhere(
    (i) => i.pair == 'DTC/USD',
    orElse: () => const MarketTickerItem(
      pair: 'DTC/USD',
      baseAsset: 'DTC',
      quoteAsset: 'USD',
      price: 1.45,
      changePercent24h: 2.45,
    ),
  );

  final notifier = SellNotifier(tradeRepository: repo, ref: ref);
  notifier.setPair(dtcItem.pair, dtcItem.price);

  final portfolioState = ref.read(portfolioStateProvider);
  final dtcBalanceDouble = portfolioState.totalAvailableCents / 100.0;
  notifier.setAvailableBalance(dtcBalanceDouble);

  return notifier;
});

/// Estado do histórico de negociações de mercado (Sprint 24 • T06).
class TradeHistoryState extends Equatable {
  const TradeHistoryState({
    this.trades = const [],
    this.isLoading = false,
    this.errorMessage,
    this.selectedFilter = TradeFilterType.all,
    this.searchQuery = '',
    this.selectedTrade,
    this.lastUpdated,
  });

  final List<MarketplaceTrade> trades;
  final bool isLoading;
  final String? errorMessage;
  final TradeFilterType selectedFilter;
  TradeFilterType get filter => selectedFilter;
  final String searchQuery;
  final MarketplaceTrade? selectedTrade;
  final DateTime? lastUpdated;

  /// Retorna os trades filtrados por tipo (compra/venda) e por texto de busca.
  List<MarketplaceTrade> get filteredTrades {
    var result = List<MarketplaceTrade>.from(trades);

    // 1. Filtro por tipo
    if (selectedFilter == TradeFilterType.buy) {
      result = result.where((t) => t.isBuy).toList();
    } else if (selectedFilter == TradeFilterType.sell) {
      result = result.where((t) => t.isSell).toList();
    }

    // 2. Filtro por busca textual (id, notas, par, quantidade, preço)
    final q = searchQuery.trim().toLowerCase();
    if (q.isNotEmpty) {
      result = result.where((t) {
        final idMatch = t.id.toLowerCase().contains(q);
        final notesMatch = (t.notes ?? '').toLowerCase().contains(q);
        final pairMatch = t.pair.toLowerCase().contains(q);
        final amountMatch = t.amount.toString().contains(q);
        final priceMatch = t.price.toString().contains(q);
        return idMatch || notesMatch || pairMatch || amountMatch || priceMatch;
      }).toList();
    }

    // 3. Ordena por tempo decrescente (mais recentes primeiro)
    result.sort((a, b) => b.time.compareTo(a.time));

    return result;
  }

  TradeHistoryState copyWith({
    List<MarketplaceTrade>? trades,
    bool? isLoading,
    String? errorMessage,
    TradeFilterType? selectedFilter,
    String? searchQuery,
    MarketplaceTrade? selectedTrade,
    bool clearSelectedTrade = false,
    DateTime? lastUpdated,
  }) {
    return TradeHistoryState(
      trades: trades ?? this.trades,
      isLoading: isLoading ?? this.isLoading,
      errorMessage: errorMessage,
      selectedFilter: selectedFilter ?? this.selectedFilter,
      searchQuery: searchQuery ?? this.searchQuery,
      selectedTrade: clearSelectedTrade ? null : (selectedTrade ?? this.selectedTrade),
      lastUpdated: lastUpdated ?? this.lastUpdated,
    );
  }

  @override
  List<Object?> get props => [
        trades,
        isLoading,
        errorMessage,
        selectedFilter,
        searchQuery,
        selectedTrade,
        lastUpdated,
      ];
}

/// Notifier para controle do histórico de trades (Sprint 24 • T06).
class TradeHistoryNotifier extends StateNotifier<TradeHistoryState> {
  TradeHistoryNotifier(this._repository) : super(const TradeHistoryState()) {
    refresh();
  }

  final TradeRepository _repository;

  Future<void> refresh() async {
    state = state.copyWith(isLoading: true, errorMessage: null);
    try {
      final trades = await _repository.fetchTrades();
      state = state.copyWith(
        trades: trades,
        isLoading: false,
        lastUpdated: DateTime.now(),
      );
    } catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: e.toString().replaceAll('AppException', '').trim(),
      );
    }
  }

  /// Alias para [refresh]
  Future<void> fetchTrades() => refresh();

  void setFilter(TradeFilterType filter) {
    state = state.copyWith(selectedFilter: filter);
  }

  void setSearchQuery(String query) {
    state = state.copyWith(searchQuery: query);
  }

  void selectTrade(MarketplaceTrade? trade) {
    if (trade == null) {
      state = state.copyWith(clearSelectedTrade: true);
    } else {
      state = state.copyWith(selectedTrade: trade);
    }
  }
}

final tradeHistoryStateProvider =
    StateNotifierProvider<TradeHistoryNotifier, TradeHistoryState>((ref) {
  final repo = ref.watch(tradeRepositoryProvider);
  return TradeHistoryNotifier(repo);
});
