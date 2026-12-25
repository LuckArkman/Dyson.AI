import 'package:equatable/equatable.dart';
import '../../core/money/amount_cents.dart';
import 'asset_balance.dart';

/// Estado imutável do portfólio e saldos consolidados da carteira (W03).
class PortfolioState extends Equatable {
  const PortfolioState({
    this.assets = const [],
    this.isLoading = false,
    this.isRefreshing = false,
    this.errorMessage,
    this.lastUpdated,
    this.source = 'none',
  });

  /// Lista de ativos disponíveis no portfólio (DTC/DAI nativo, ETH, USDT, USDC).
  final List<AssetBalance> assets;

  /// Indica carregamento inicial (exibe skeleton loading).
  final bool isLoading;

  /// Indica recarregamento silencioso / manual via botão Refresh.
  final bool isRefreshing;

  /// Mensagem de erro caso a consulta falhe em ambas as fontes.
  final String? errorMessage;

  /// Horário do último snapshot de saldos obtido com sucesso.
  final DateTime? lastUpdated;

  /// Identificador da fonte de dados utilizada: `'orchestrator'`, `'chain'`, `'merged'`, `'cache'` ou `'none'`.
  final String source;

  /// Soma total dos saldos base dos ativos.
  int get totalBaseCents => assets.fold(0, (acc, a) => acc + a.baseCents);

  /// Soma total dos saldos disponíveis (já descontadas as saídas pendentes).
  int get totalAvailableCents =>
      assets.fold(0, (acc, a) => acc + a.availableCents);

  /// Total das saídas pendentes locais em voo.
  int get totalCommittedOutgoingCents =>
      assets.fold(0, (acc, a) => acc + a.committedOutgoingCents);

  /// Total das entradas pendentes aguardando liquidação.
  int get totalPendingIncomingCents =>
      assets.fold(0, (acc, a) => acc + a.pendingIncomingCents);

  String get totalAvailableDisplay =>
      AmountCents.formatFromCents(totalAvailableCents, symbol: 'DTC');

  bool get isEmpty => assets.isEmpty || assets.every((a) => a.isEmpty);

  AssetBalance? get nativeAsset {
    try {
      return assets.firstWhere((a) => a.isNative);
    } catch (_) {
      return assets.isNotEmpty ? assets.first : null;
    }
  }

  PortfolioState copyWith({
    List<AssetBalance>? assets,
    bool? isLoading,
    bool? isRefreshing,
    String? errorMessage,
    DateTime? lastUpdated,
    String? source,
    bool clearError = false,
  }) {
    return PortfolioState(
      assets: assets ?? this.assets,
      isLoading: isLoading ?? this.isLoading,
      isRefreshing: isRefreshing ?? this.isRefreshing,
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      lastUpdated: lastUpdated ?? this.lastUpdated,
      source: source ?? this.source,
    );
  }

  @override
  List<Object?> get props => [
        assets,
        isLoading,
        isRefreshing,
        errorMessage,
        lastUpdated,
        source,
      ];
}
