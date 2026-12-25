import 'dart:convert';
import 'package:equatable/equatable.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:http/http.dart' as http;

import '../config/app_config.dart';
import '../logging/app_logger.dart';

enum ChainNetworkStatus {
  idle,
  checking,
  matched,
  mismatch,
  offline,
}

class ChainGuardState extends Equatable {
  const ChainGuardState({
    this.status = ChainNetworkStatus.idle,
    this.expectedChainId = '0xAE7',
    this.detectedChainId,
    this.errorMessage,
  });

  final ChainNetworkStatus status;
  final String expectedChainId;
  final String? detectedChainId;
  final String? errorMessage;

  bool get isMismatch => status == ChainNetworkStatus.mismatch;
  bool get isMatched => status == ChainNetworkStatus.matched;
  bool get isOffline => status == ChainNetworkStatus.offline;

  ChainGuardState copyWith({
    ChainNetworkStatus? status,
    String? expectedChainId,
    String? detectedChainId,
    String? errorMessage,
  }) {
    return ChainGuardState(
      status: status ?? this.status,
      expectedChainId: expectedChainId ?? this.expectedChainId,
      detectedChainId: detectedChainId ?? this.detectedChainId,
      errorMessage: errorMessage ?? this.errorMessage,
    );
  }

  @override
  List<Object?> get props => [
        status,
        expectedChainId,
        detectedChainId,
        errorMessage,
      ];
}

/// Serviço de verificação e guarda do Chain ID contra a especificação canônica 0xAE7.
class ChainIdGuard {
  ChainIdGuard({
    http.Client? httpClient,
    AppConfig? config,
    AppLogger? logger,
  })  : _client = httpClient ?? http.Client(),
        _config = config ?? AppConfig.current,
        _logger = logger ?? AppLogger(name: 'ChainIdGuard');

  final http.Client _client;
  final AppConfig _config;
  final AppLogger _logger;

  /// Avalia um chain ID reportado externamente de forma síncrona e pura.
  ChainGuardState evaluateChainId(dynamic reportedChainId) {
    if (reportedChainId == null) {
      return ChainGuardState(
        status: ChainNetworkStatus.offline,
        expectedChainId: _config.canonicalChainId,
        errorMessage: 'Chain ID nulo ou não fornecido',
      );
    }

    try {
      final detectedInt = AppConfig.parseChainId(reportedChainId);
      final expectedInt = _config.canonicalChainIdDecimal;
      final detectedHex = AppConfig.formatChainIdHex(detectedInt);

      if (detectedInt == expectedInt) {
        _logger.info('Chain ID verificado com sucesso: $detectedHex');
        return ChainGuardState(
          status: ChainNetworkStatus.matched,
          expectedChainId: _config.canonicalChainId,
          detectedChainId: detectedHex,
        );
      } else {
        _logger.warning(
          'Inconsistência de rede: reportado $detectedHex, esperado ${_config.canonicalChainId}',
        );
        return ChainGuardState(
          status: ChainNetworkStatus.mismatch,
          expectedChainId: _config.canonicalChainId,
          detectedChainId: detectedHex,
          errorMessage:
              'Rede incompatível. Detectado: $detectedHex ($detectedInt) | Esperado: ${_config.canonicalChainId} ($expectedInt)',
        );
      }
    } catch (e) {
      _logger.error('Erro ao converter Chain ID: $reportedChainId', e);
      return ChainGuardState(
        status: ChainNetworkStatus.mismatch,
        expectedChainId: _config.canonicalChainId,
        detectedChainId: reportedChainId.toString(),
        errorMessage: 'Formato inválido de Chain ID: $reportedChainId',
      );
    }
  }

  /// Consulta `eth_chainId` via JSON-RPC no endpoint configurado.
  Future<ChainGuardState> verifyNodeNetwork({String? rpcUrl}) async {
    final targetUrl = rpcUrl ?? _config.daichainRpcUrl;
    final uri = Uri.parse(targetUrl);

    _logger.info('Verificando eth_chainId em $targetUrl');

    try {
      final response = await _client.post(
        uri,
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({
          'jsonrpc': '2.0',
          'method': 'eth_chainId',
          'params': [],
          'id': 1,
        }),
      );

      if (response.statusCode >= 200 && response.statusCode < 300) {
        final data = jsonDecode(response.body) as Map<String, dynamic>;
        final result = data['result'];
        return evaluateChainId(result);
      } else {
        _logger.warning('RPC respondeu HTTP ${response.statusCode}');
        return ChainGuardState(
          status: ChainNetworkStatus.offline,
          expectedChainId: _config.canonicalChainId,
          errorMessage: 'RPC respondeu com status ${response.statusCode}',
        );
      }
    } catch (e) {
      _logger.info('RPC offline ou inacessível ($targetUrl) — falha tolerada: $e');
      return ChainGuardState(
        status: ChainNetworkStatus.offline,
        expectedChainId: _config.canonicalChainId,
        errorMessage: 'Nó Aethos offline ou inacessível',
      );
    }
  }
}

/// Notifier Riverpod para gestão reativa do estado de rede.
class ChainGuardNotifier extends StateNotifier<ChainGuardState> {
  ChainGuardNotifier(this._guard) : super(const ChainGuardState());

  final ChainIdGuard _guard;

  Future<void> checkNetwork([String? rpcUrl]) async {
    state = state.copyWith(status: ChainNetworkStatus.checking);
    final result = await _guard.verifyNodeNetwork(rpcUrl: rpcUrl);
    state = result;
  }

  void setManualState(ChainGuardState newState) {
    state = newState;
  }
}

final chainIdGuardServiceProvider = Provider<ChainIdGuard>((ref) {
  return ChainIdGuard();
});

final chainGuardStateProvider =
    StateNotifierProvider<ChainGuardNotifier, ChainGuardState>((ref) {
  final guard = ref.watch(chainIdGuardServiceProvider);
  return ChainGuardNotifier(guard);
});
