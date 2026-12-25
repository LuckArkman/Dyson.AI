import 'dart:async';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/logging/app_logger.dart';
import '../network/orquestrador_api.dart';

/// Estado do monitor de conectividade e disponibilidade do Orquestrador (D06).
class ConnectionStatusState {
  const ConnectionStatusState({
    this.isOnline = true,
    this.isApiReachable = true,
    this.isChecking = false,
    this.isDismissed = false,
    this.lastChecked,
    this.errorMessage,
  });

  final bool isOnline;
  final bool isApiReachable;
  final bool isChecking;
  final bool isDismissed;
  final DateTime? lastChecked;
  final String? errorMessage;

  /// Retorna verdadeiro se há problema de conexão (física ou API) e o banner não foi dispensado.
  bool get hasIssue => (!isOnline || !isApiReachable) && !isDismissed;

  /// Se a conexão com o nó falhou mas a rede física está ativa.
  bool get isApiDown => isOnline && !isApiReachable;

  ConnectionStatusState copyWith({
    bool? isOnline,
    bool? isApiReachable,
    bool? isChecking,
    bool? isDismissed,
    DateTime? lastChecked,
    String? errorMessage,
  }) {
    return ConnectionStatusState(
      isOnline: isOnline ?? this.isOnline,
      isApiReachable: isApiReachable ?? this.isApiReachable,
      isChecking: isChecking ?? this.isChecking,
      isDismissed: isDismissed ?? this.isDismissed,
      lastChecked: lastChecked ?? this.lastChecked,
      errorMessage: errorMessage ?? this.errorMessage,
    );
  }
}

/// Notificador de estado da conexão com o nó Orquestrador (D06).
class ConnectionStatusNotifier extends StateNotifier<ConnectionStatusState> {
  ConnectionStatusNotifier({
    OrquestradorApi? api,
    AppLogger? logger,
    bool autoCheck = false,
  })  : _api = api ?? OrquestradorApi(),
        _logger = logger ?? AppLogger(name: 'ConnectionStatusNotifier'),
        super(const ConnectionStatusState()) {
    if (autoCheck) {
      checkConnection();
    }
  }

  final OrquestradorApi _api;
  final AppLogger _logger;

  /// Executa ping no endpoint de saúde do nó para validar conectividade real com a rede DAI Chain.
  Future<void> checkConnection() async {
    state = state.copyWith(isChecking: true);
    _logger.info('Verificando disponibilidade do nó Orquestrador...');

    try {
      final health = await _api.getNodeHealth().timeout(
        const Duration(seconds: 4),
        onTimeout: () => throw TimeoutException('Timeout ao contactar nó'),
      );

      final reachable = health['isHealthy'] == true || health.isNotEmpty;
      _logger.info('Nó Orquestrador respondeu com sucesso (saudável: $reachable)');

      state = state.copyWith(
        isOnline: true,
        isApiReachable: reachable,
        isChecking: false,
        errorMessage: null,
        lastChecked: DateTime.now(),
      );
    } catch (e) {
      _logger.warning('Falha ao comunicar com o nó Orquestrador: $e');
      state = state.copyWith(
        isApiReachable: false,
        isChecking: false,
        errorMessage: e.toString(),
        lastChecked: DateTime.now(),
      );
    }
  }

  /// Descarta o banner temporariamente até a próxima falha ou ação do usuário.
  void dismissBanner() {
    state = state.copyWith(isDismissed: true);
  }

  /// Reseta o descarte para reexibir o banner caso ainda haja falha.
  void resetDismissed() {
    state = state.copyWith(isDismissed: false);
  }

  /// Define manualmente o estado offline/online (útil para testes unitários ou simulações).
  void setOnlineStatus({required bool isOnline, required bool isApiReachable}) {
    state = state.copyWith(
      isOnline: isOnline,
      isApiReachable: isApiReachable,
      isChecking: false,
      isDismissed: false,
      lastChecked: DateTime.now(),
    );
  }
}

final connectionStatusProvider =
    StateNotifierProvider<ConnectionStatusNotifier, ConnectionStatusState>((ref) {
  final api = ref.watch(orquestradorApiProvider);
  return ConnectionStatusNotifier(api: api, autoCheck: true);
});
