import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/logging/app_logger.dart';
import '../../domain/payments/payment_request_model.dart';
import '../network/orquestrador_api.dart';

/// Repositório para operações com Payment Requests (W10) e Payment Keys (W11).
class PaymentRequestsRepository {
  PaymentRequestsRepository({
    required this.api,
    AppLogger? logger,
  })  : _logger = logger ?? AppLogger(name: 'PaymentRequestsRepository');

  final OrquestradorApi api;
  final AppLogger _logger;

  // ——— Payment Requests (W10) ———

  Future<PaymentRequestModel> createPaymentRequest({
    required String payeeAddress,
    required double amount,
    String? memo,
    String currency = 'DTC',
  }) async {
    _logger.info('Criando solicitação de cobrança: $amount $currency para $payeeAddress');
    final res = await api.createPaymentRequest(
      payeeAddress: payeeAddress,
      amount: amount,
      memo: memo,
      currency: currency,
    );
    final model = PaymentRequestModel.fromMap(res);
    _logger.info('Solicitação de cobrança criada com sucesso. ID: ${model.id}');
    return model;
  }

  Future<PaymentRequestModel> getPaymentRequest(String id) async {
    _logger.info('Buscando solicitação de cobrança ID: $id');
    final res = await api.getPaymentRequest(id);
    return PaymentRequestModel.fromMap(res);
  }

  Future<PaymentRequestModel> cancelPaymentRequest(String id) async {
    _logger.info('Cancelando solicitação de cobrança ID: $id');
    final res = await api.cancelPaymentRequest(id);
    return PaymentRequestModel.fromMap(res);
  }

  Future<Map<String, dynamic>> paymentRequestStatus(String id) async {
    _logger.info('Consultando status da cobrança ID: $id');
    return await api.paymentRequestStatus(id);
  }

  // ——— Payment Keys (W11) ———

  Future<PaymentKeyModel> createPaymentKey({
    String? label,
    String? destinationAddress,
    num? maxAmount,
  }) async {
    _logger.info('Criando payment key para $destinationAddress (max: $maxAmount)');
    final res = await api.createPaymentKey(
      label: label,
      destinationAddress: destinationAddress,
      maxAmount: maxAmount,
    );
    final model = PaymentKeyModel.fromMap(res);
    _logger.info('Payment key criada com sucesso. ID: ${model.id}');
    return model;
  }

  Future<PaymentKeyResolution> resolvePaymentKey(String key) async {
    _logger.info('Resolvendo publicamente payment key: $key');
    final res = await api.resolvePaymentKey(key);
    return PaymentKeyResolution.fromMap(res);
  }

  Future<PaymentKeyModel> getPaymentKey(String id) async {
    _logger.info('Buscando payment key ID: $id');
    final res = await api.getPaymentKey(id);
    return PaymentKeyModel.fromMap(res);
  }
}

/// Estado do gerenciador reativo de Payment Requests & Keys.
class PaymentRequestsState {
  const PaymentRequestsState({
    this.requests = const [],
    this.keys = const [],
    this.isLoading = false,
    this.errorMessage,
    this.lastCreatedRequest,
    this.lastCreatedKey,
    this.lastResolution,
  });

  final List<PaymentRequestModel> requests;
  final List<PaymentKeyModel> keys;
  final bool isLoading;
  final String? errorMessage;
  final PaymentRequestModel? lastCreatedRequest;
  final PaymentKeyModel? lastCreatedKey;
  final PaymentKeyResolution? lastResolution;

  PaymentRequestsState copyWith({
    List<PaymentRequestModel>? requests,
    List<PaymentKeyModel>? keys,
    bool? isLoading,
    String? errorMessage,
    PaymentRequestModel? lastCreatedRequest,
    PaymentKeyModel? lastCreatedKey,
    PaymentKeyResolution? lastResolution,
    bool clearError = false,
  }) {
    return PaymentRequestsState(
      requests: requests ?? this.requests,
      keys: keys ?? this.keys,
      isLoading: isLoading ?? this.isLoading,
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      lastCreatedRequest: lastCreatedRequest ?? this.lastCreatedRequest,
      lastCreatedKey: lastCreatedKey ?? this.lastCreatedKey,
      lastResolution: lastResolution ?? this.lastResolution,
    );
  }
}

/// Notifier reativo para controle dos fluxos W10/W11 na UI.
class PaymentRequestsNotifier extends StateNotifier<PaymentRequestsState> {
  PaymentRequestsNotifier(this._repository) : super(const PaymentRequestsState());

  final PaymentRequestsRepository _repository;

  Future<PaymentRequestModel?> createRequest({
    required String payeeAddress,
    required double amount,
    String? memo,
    String currency = 'DTC',
  }) async {
    state = state.copyWith(isLoading: true, clearError: true);
    try {
      final req = await _repository.createPaymentRequest(
        payeeAddress: payeeAddress,
        amount: amount,
        memo: memo,
        currency: currency,
      );
      state = state.copyWith(
        isLoading: false,
        lastCreatedRequest: req,
        requests: [req, ...state.requests.where((r) => r.id != req.id)],
      );
      return req;
    } catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: e.toString().replaceFirst('Exception: ', ''),
      );
      return null;
    }
  }

  Future<PaymentRequestModel?> cancelRequest(String id) async {
    state = state.copyWith(isLoading: true, clearError: true);
    try {
      final updated = await _repository.cancelPaymentRequest(id);
      final updatedList = state.requests.map((r) => r.id == id ? updated : r).toList();
      state = state.copyWith(
        isLoading: false,
        requests: updatedList,
        lastCreatedRequest: state.lastCreatedRequest?.id == id
            ? updated
            : state.lastCreatedRequest,
      );
      return updated;
    } catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: e.toString().replaceFirst('Exception: ', ''),
      );
      return null;
    }
  }

  Future<void> refreshStatus(String id) async {
    try {
      final statusMap = await _repository.paymentRequestStatus(id);
      final newStatus = statusMap['status']?.toString();
      if (newStatus != null) {
        final updatedList = state.requests.map((r) {
          if (r.id == id) {
            return r.copyWith(status: newStatus);
          }
          return r;
        }).toList();
        state = state.copyWith(
          requests: updatedList,
          lastCreatedRequest: state.lastCreatedRequest?.id == id
              ? state.lastCreatedRequest!.copyWith(status: newStatus)
              : state.lastCreatedRequest,
        );
      }
    } catch (_) {
      // Ignora falha de polling suave
    }
  }

  Future<PaymentKeyModel?> createKey({
    String? label,
    String? destinationAddress,
    num? maxAmount,
  }) async {
    state = state.copyWith(isLoading: true, clearError: true);
    try {
      final key = await _repository.createPaymentKey(
        label: label,
        destinationAddress: destinationAddress,
        maxAmount: maxAmount,
      );
      state = state.copyWith(
        isLoading: false,
        lastCreatedKey: key,
        keys: [key, ...state.keys.where((k) => k.id != key.id)],
      );
      return key;
    } catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: e.toString().replaceFirst('Exception: ', ''),
      );
      return null;
    }
  }

  Future<PaymentKeyResolution?> resolveKey(String key) async {
    state = state.copyWith(isLoading: true, clearError: true);
    try {
      final resolution = await _repository.resolvePaymentKey(key);
      state = state.copyWith(
        isLoading: false,
        lastResolution: resolution,
      );
      return resolution;
    } catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: e.toString().replaceFirst('Exception: ', ''),
      );
      return null;
    }
  }
}

final paymentRequestsRepositoryProvider = Provider<PaymentRequestsRepository>((ref) {
  final api = ref.watch(orquestradorApiProvider);
  return PaymentRequestsRepository(api: api);
});

final paymentRequestsStateProvider =
    StateNotifierProvider<PaymentRequestsNotifier, PaymentRequestsState>((ref) {
  final repo = ref.watch(paymentRequestsRepositoryProvider);
  return PaymentRequestsNotifier(repo);
});
