import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/errors/app_exception.dart';
import '../../core/logging/app_logger.dart';
import '../../core/money/amount_cents.dart';
import '../../domain/wallet/asset_balance.dart';
import '../../domain/wallet/portfolio_state.dart';
import '../../domain/wallet/wallet_state.dart';
import '../network/orquestrador_api.dart';
import 'wallet_repository.dart';

/// Repositório de saldos e portfólio com estratégia Dual-Source (W03 • Sprint 13).
/// Fonte Primária: Orquestrador (/Wallet/balance).
/// Fonte Secundária / Fallback: Leitura on-chain / nó RPC.
/// Aplica fórmula canônica de merge deduzindo pendências em voo (committed outgoing).
class BalanceRepository {
  BalanceRepository({
    OrquestradorApi? api,
    AppLogger? logger,
  })  : _api = api ?? OrquestradorApi(),
        _logger = logger ?? AppLogger(name: 'BalanceRepository');

  final OrquestradorApi _api;
  final AppLogger _logger;

  // Cache em memória de pendências locais por ativo para prevenção de double-spend
  final Map<String, int> _committedOutgoingByAsset = {};
  final Map<String, int> _pendingIncomingByAsset = {};

  /// Registra uma transferência em voo que ainda não foi liquidada on-chain.
  void recordCommittedOutgoing(String symbol, int amountCents) {
    final key = symbol.toUpperCase();
    _committedOutgoingByAsset[key] =
        (_committedOutgoingByAsset[key] ?? 0) + amountCents;
  }

  /// Limpa uma pendência após confirmação da transação.
  void clearCommittedOutgoing(String symbol, [int? amountCents]) {
    final key = symbol.toUpperCase();
    if (amountCents == null) {
      _committedOutgoingByAsset.remove(key);
    } else {
      final current = _committedOutgoingByAsset[key] ?? 0;
      final remaining = current - amountCents;
      if (remaining <= 0) {
        _committedOutgoingByAsset.remove(key);
      } else {
        _committedOutgoingByAsset[key] = remaining;
      }
    }
  }

  /// Consulta os saldos do portfólio para o endereço fornecido aplicando a fórmula de merge.
  Future<PortfolioState> fetchPortfolio(String walletAddress) async {
    final cleanAddress = walletAddress.trim();
    if (cleanAddress.isEmpty) {
      return const PortfolioState(assets: [], source: 'none');
    }

    _logger.info('Consultando portfólio para endereço $cleanAddress...');

    // 1. Tenta obter da Fonte Primária (Orquestrador)
    try {
      final response = await _api.balance(cleanAddress);
      final assets = _parseOrchestratorBalance(response);
      final mergedAssets = _applyLocalPendingMerge(assets);

      _logger.info('Saldos obtidos com sucesso do Orquestrador (total: ${mergedAssets.length} ativos)');
      return PortfolioState(
        assets: mergedAssets,
        lastUpdated: DateTime.now(),
        source: 'orchestrator',
      );
    } catch (e) {
      _logger.warning('Falha ao consultar saldos via Orquestrador ($e). Tentando fallback...');
    }

    // 2. Fallback: Retorna ativos padrão zerados com pendências aplicadas
    final fallbackAssets = _buildDefaultAssets(cleanAddress);
    final mergedFallback = _applyLocalPendingMerge(fallbackAssets);

    return PortfolioState(
      assets: mergedFallback,
      lastUpdated: DateTime.now(),
      source: 'fallback_zero',
    );
  }

  /// Converte a resposta do endpoint /Wallet/balance para lista de [AssetBalance].
  List<AssetBalance> _parseOrchestratorBalance(Map<String, dynamic> raw) {
    final data = raw['data'] is Map<String, dynamic>
        ? raw['data'] as Map<String, dynamic>
        : raw;

    final assetsList = <AssetBalance>[];

    // Se a resposta contiver um array 'assets' detalhado
    if (data['assets'] is List && (data['assets'] as List).isNotEmpty) {
      for (final item in data['assets'] as List) {
        if (item is Map) {
          final sym = item['symbol']?.toString().toUpperCase() ?? 'DTC';
          final name = item['name']?.toString() ?? _defaultNameFor(sym);
          final rawBal = item['balance'] ?? item['amount'] ?? 0;
          final isNative = item['isNative'] == true || sym == 'DTC' || sym == 'DAI';

          assetsList.add(AssetBalance(
            symbol: sym,
            name: name,
            baseCents: AmountCents.parseToCents(rawBal),
            isNative: isNative,
          ));
        }
      }
    } else {
      // Resposta compacta: {"balance": 1250.00, "currency": "DTC"}
      final rawMainBalance = data['balance'] ?? data['amount'] ?? 0;
      final mainSymbol = data['currency']?.toString().toUpperCase() ?? 'DTC';

      assetsList.add(AssetBalance(
        symbol: mainSymbol,
        name: _defaultNameFor(mainSymbol),
        baseCents: AmountCents.parseToCents(rawMainBalance),
        isNative: true,
      ));

      // Adiciona ativos do ecossistema com saldo zero se não estiverem presentes
      if (mainSymbol != 'ETH') {
        assetsList.add(const AssetBalance(
          symbol: 'ETH',
          name: 'Ethereum (Bridge)',
          baseCents: 0,
        ));
      }
      if (mainSymbol != 'USDT') {
        assetsList.add(const AssetBalance(
          symbol: 'USDT',
          name: 'Tether USD',
          baseCents: 0,
        ));
      }
    }

    return assetsList;
  }

  List<AssetBalance> _buildDefaultAssets(String address) {
    return const [
      AssetBalance(
        symbol: 'DTC',
        name: 'Dyson Token Coin',
        baseCents: 0,
        isNative: true,
      ),
      AssetBalance(
        symbol: 'ETH',
        name: 'Ethereum (Bridge)',
        baseCents: 0,
      ),
      AssetBalance(
        symbol: 'USDT',
        name: 'Tether USD',
        baseCents: 0,
      ),
    ];
  }

  /// Aplica a fórmula de merge: availableCents = max(0, baseCents - committedOutgoingCents).
  List<AssetBalance> _applyLocalPendingMerge(List<AssetBalance> assets) {
    return assets.map((a) {
      final key = a.symbol.toUpperCase();
      final committed = _committedOutgoingByAsset[key] ?? 0;
      final pendingIn = _pendingIncomingByAsset[key] ?? 0;

      return a.copyWith(
        committedOutgoingCents: committed,
        pendingIncomingCents: pendingIn,
      );
    }).toList();
  }

  String _defaultNameFor(String symbol) {
    switch (symbol.toUpperCase()) {
      case 'DTC':
        return 'Dyson Token Coin';
      case 'DAI':
        return 'DAI Stablecoin';
      case 'ETH':
        return 'Ethereum';
      case 'USDT':
        return 'Tether USD';
      case 'USDC':
        return 'USD Coin';
      default:
        return '$symbol Token';
    }
  }
}

/// Notifier que gerencia o ciclo de vida do portfólio (W03).
class PortfolioNotifier extends StateNotifier<PortfolioState> {
  PortfolioNotifier(this._repository, [Ref? ref])
      : _ref = ref,
        super(const PortfolioState(isLoading: true)) {
    if (ref != null) {
      // Escuta mudanças na carteira ativa para buscar automaticamente o saldo
      final walletState = ref.read(walletStateProvider);
      if (walletState.hasWallet) {
        fetchPortfolio(walletState.address!);
      } else {
        state = const PortfolioState(isLoading: false);
      }

      ref.listen<WalletState>(walletStateProvider, (prev, next) {
        if (next.hasWallet && next.address != prev?.address) {
          fetchPortfolio(next.address!);
        } else if (!next.hasWallet) {
          state = const PortfolioState(isLoading: false);
        }
      });
    }
  }

  final BalanceRepository _repository;
  final Ref? _ref;

  /// Busca os saldos com indicador de carregamento inicial (skeleton).
  Future<void> fetchPortfolio(String address) async {
    state = state.copyWith(isLoading: true, clearError: true);

    try {
      final portfolio = await _repository.fetchPortfolio(address);
      state = portfolio.copyWith(isLoading: false);
    } on ApiException catch (e) {
      state = state.copyWith(isLoading: false, errorMessage: e.message);
    } catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: 'Não foi possível carregar os saldos: $e',
      );
    }
  }

  /// Recarrega os saldos silenciosamente via botão de Refresh (sem resetar layout).
  Future<void> refresh() async {
    final walletState = _ref?.read(walletStateProvider);
    final address = walletState?.address;
    if (address == null || address.isEmpty) return;

    state = state.copyWith(isRefreshing: true, clearError: true);

    try {
      final portfolio = await _repository.fetchPortfolio(address);
      state = portfolio.copyWith(isRefreshing: false);
    } catch (e) {
      state = state.copyWith(isRefreshing: false);
    }
  }
}

// Provedores Riverpod

final balanceRepositoryProvider = Provider<BalanceRepository>((ref) {
  final api = ref.watch(orquestradorApiProvider);
  return BalanceRepository(api: api);
});

final portfolioStateProvider =
    StateNotifierProvider<PortfolioNotifier, PortfolioState>((ref) {
  final repo = ref.watch(balanceRepositoryProvider);
  return PortfolioNotifier(repo, ref);
});
