import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/errors/app_exception.dart';
import '../../core/logging/app_logger.dart';
import '../../core/money/amount_cents.dart';
import '../../domain/tx/transaction_status.dart';
import '../../domain/tx/wallet_transaction.dart';
import '../../domain/wallet/wallet_state.dart';
import '../network/orquestrador_api.dart';
import 'wallet_repository.dart';

/// Filtros rápidos para a listagem do histórico de transações.
enum HistoryFilter {
  all,
  incoming,
  outgoing,
}

/// Estado imutável do módulo de histórico de transações.
class HistoryState {
  const HistoryState({
    this.transactions = const [],
    this.isLoading = false,
    this.errorMessage,
    this.filter = HistoryFilter.all,
    this.selectedTx,
  });

  final List<WalletTransaction> transactions;
  final bool isLoading;
  final String? errorMessage;
  final HistoryFilter filter;
  final WalletTransaction? selectedTx;

  /// Retorna as transações filtradas de acordo com a seleção atual.
  List<WalletTransaction> get filteredTransactions => switch (filter) {
        HistoryFilter.all => transactions,
        HistoryFilter.incoming =>
          transactions.where((t) => t.isIncoming).toList(),
        HistoryFilter.outgoing =>
          transactions.where((t) => !t.isIncoming).toList(),
      };

  bool get isEmpty => filteredTransactions.isEmpty;

  HistoryState copyWith({
    List<WalletTransaction>? transactions,
    bool? isLoading,
    String? errorMessage,
    HistoryFilter? filter,
    WalletTransaction? selectedTx,
    bool clearError = false,
    bool clearSelected = false,
  }) {
    return HistoryState(
      transactions: transactions ?? this.transactions,
      isLoading: isLoading ?? this.isLoading,
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      filter: filter ?? this.filter,
      selectedTx: clearSelected ? null : (selectedTx ?? this.selectedTx),
    );
  }
}

/// Repositório para consulta e mapeamento de histórico de transações (W08 • Sprint 15).
class HistoryRepository {
  HistoryRepository({
    OrquestradorApi? api,
    AppLogger? logger,
  })  : _api = api ?? OrquestradorApi(),
        _logger = logger ?? AppLogger(name: 'HistoryRepository');

  final OrquestradorApi _api;
  final AppLogger _logger;

  /// Consulta o histórico de transações para o endereço fornecido.
  Future<List<WalletTransaction>> fetchHistory(String walletAddress) async {
    final cleanAddress = walletAddress.trim();
    if (cleanAddress.isEmpty) return const [];

    _logger.info('Buscando histórico de transações para $cleanAddress...');

    try {
      final rawResponse = await _api.history(cleanAddress);
      final list = _extractList(rawResponse);

      final transactions = <WalletTransaction>[];
      final currentLower = cleanAddress.toLowerCase();

      for (final item in list) {
        if (item is! Map) continue;
        final map = Map<String, dynamic>.from(item);

        final from = (map['fromAddress'] ?? map['from'] ?? map['From'] ?? '').toString();
        final to = (map['toAddress'] ?? map['to'] ?? map['To'] ?? '').toString();
        final id = (map['id'] ?? map['Id'] ?? map['_id'] ?? map['hash'] ?? map['Hash'] ?? '').toString();
        final hash = (map['hash'] ?? map['Hash'] ?? map['txHash'] ?? id).toString();

        final rawAmount = map['amount'] ?? map['value'] ?? map['Value'];
        final amountCents = AmountCents.parseToCents(rawAmount);

        final rawTimestamp = map['timestamp'] ?? map['createdAt'] ?? map['Timestamp'];
        final createdAt = DateTime.tryParse(rawTimestamp?.toString() ?? '') ?? DateTime.now();

        final status = TransactionStatusX.parse(map['status'] ?? map['Status']);
        final notes = (map['notes'] ?? map['memo'] ?? map['Notes'])?.toString();

        final direction = to.toLowerCase() == currentLower
            ? PaymentDirection.incoming
            : PaymentDirection.outgoing;

        transactions.add(
          WalletTransaction(
            id: id.isEmpty ? hash : id,
            txHash: hash,
            fromAddress: from,
            toAddress: to,
            amountCents: amountCents,
            symbol: map['symbol']?.toString() ?? 'DTC',
            status: status,
            createdAt: createdAt,
            direction: direction,
            notes: notes,
          ),
        );
      }

      // Ordenação decrescente por data de criação
      transactions.sort((a, b) => b.createdAt.compareTo(a.createdAt));

      _logger.info('Histórico processado com sucesso (${transactions.length} transações)');
      return transactions;
    } on ApiException catch (e) {
      _logger.warning('Falha ao obter histórico na API: ${e.message}');
      throw AppException('Falha ao carregar histórico: ${e.message}', code: e.code);
    } catch (e) {
      _logger.error('Erro inesperado ao consultar histórico: $e');
      throw AppException('Não foi possível obter o histórico: $e', code: 'history_error');
    }
  }

  List<dynamic> _extractList(dynamic response) {
    if (response == null) return [];
    if (response is List) return response;
    if (response is Map) {
      if (response['transactions'] is List) return response['transactions'] as List;
      if (response['history'] is List) return response['history'] as List;
      if (response['data'] is List) return response['data'] as List;
      if (response['items'] is List) return response['items'] as List;
    }
    return [];
  }
}

/// Notificador de estado para o histórico de transações.
class HistoryNotifier extends StateNotifier<HistoryState> {
  HistoryNotifier(this._repository, [Ref? ref])
      : _ref = ref,
        super(const HistoryState()) {
    if (ref != null) {
      final wallet = ref.read(walletStateProvider);
      if (wallet.hasWallet) {
        fetchHistory(wallet.address!);
      }

      ref.listen<WalletState>(walletStateProvider, (prev, next) {
        if (next.hasWallet && next.address != prev?.address) {
          fetchHistory(next.address!);
        } else if (!next.hasWallet) {
          state = const HistoryState();
        }
      });
    }
  }

  final HistoryRepository _repository;
  final Ref? _ref;

  Future<void> fetchHistory(String address) async {
    state = state.copyWith(isLoading: true, clearError: true);

    try {
      final list = await _repository.fetchHistory(address);
      state = state.copyWith(
        transactions: list,
        isLoading: false,
      );
    } on AppException catch (e) {
      state = state.copyWith(isLoading: false, errorMessage: e.message);
    } catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: 'Não foi possível carregar o histórico: $e',
      );
    }
  }

  Future<void> refresh() async {
    final wallet = _ref?.read(walletStateProvider);
    final address = wallet?.address;
    if (address == null || address.isEmpty) return;
    await fetchHistory(address);
  }

  void setFilter(HistoryFilter filter) {
    state = state.copyWith(filter: filter);
  }

  void selectTransaction(WalletTransaction tx) {
    state = state.copyWith(selectedTx: tx);
  }

  void clearSelection() {
    state = state.copyWith(clearSelected: true);
  }
}

// Provedores Riverpod

final historyRepositoryProvider = Provider<HistoryRepository>((ref) {
  final api = ref.watch(orquestradorApiProvider);
  return HistoryRepository(api: api);
});

final historyStateProvider =
    StateNotifierProvider<HistoryNotifier, HistoryState>((ref) {
  final repo = ref.watch(historyRepositoryProvider);
  return HistoryNotifier(repo, ref);
});
