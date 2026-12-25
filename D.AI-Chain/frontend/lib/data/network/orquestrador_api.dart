import 'dart:async';
import 'dart:convert';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:http/http.dart' as http;

import '../../core/config/app_config.dart';
import '../../core/errors/app_exception.dart';
import '../../core/logging/app_logger.dart';

/// Cliente HTTP seguro para comunicação com o Orquestrador (:5001).
/// Implementa remoção recursiva e compulsória de qualquer `privateKey` nas respostas JSON,
/// injeção automática de JWT e mapeamento tipado de códigos de erro HTTP.
class OrquestradorApi {
  OrquestradorApi({
    http.Client? client,
    String? baseUrl,
    this.timeout = const Duration(seconds: 15),
    AppLogger? logger,
  })  : _client = client ?? http.Client(),
        _baseUrl = baseUrl ?? AppConfig.current.orquestradorUrl,
        _logger = logger ?? AppLogger(name: 'OrquestradorApi');

  final http.Client _client;
  final String _baseUrl;
  final Duration timeout;
  final AppLogger _logger;
  String? _jwt;

  void setToken(String? token) => _jwt = token;
  String? get token => _jwt;

  Uri _uri(String path) {
    final base = _baseUrl.endsWith('/')
        ? _baseUrl.substring(0, _baseUrl.length - 1)
        : _baseUrl;
    final p = path.startsWith('/') ? path : '/$path';
    return Uri.parse('$base$p');
  }

  Map<String, String> get _headers => {
        'Content-Type': 'application/json',
        'Accept': 'application/json',
        if (_jwt != null && _jwt!.isNotEmpty) 'Authorization': 'Bearer $_jwt',
      };

  /// Remove recursivamente qualquer campo sensível de chaves privadas das respostas JSON.
  static dynamic stripPrivateKeys(dynamic value) {
    if (value is Map) {
      final out = <String, dynamic>{};
      value.forEach((k, v) {
        final keyStr = k.toString();
        final lower = keyStr.toLowerCase();
        if (lower == 'privatekey' ||
            lower == 'private_key' ||
            lower == 'secret' ||
            lower == 'seed' ||
            lower == 'mnemonic') {
          return;
        }
        out[keyStr] = stripPrivateKeys(v);
      });
      return out;
    }
    if (value is List) {
      return value.map(stripPrivateKeys).toList();
    }
    return value;
  }

  Future<http.Response> _sendWithTimeout(
    Future<http.Response> Function() requestFn,
  ) async {
    try {
      return await requestFn().timeout(timeout);
    } on TimeoutException {
      _logger.error('Timeout esgotado para requisição ao Orquestrador ($timeout)');
      throw NetworkTimeoutException();
    }
  }

  Future<Map<String, dynamic>> _decodeMap(http.Response res) async {
    _handleHttpErrors(res);

    if (res.body.isEmpty) return <String, dynamic>{};
    final decoded = jsonDecode(res.body);
    final cleaned = stripPrivateKeys(decoded);

    if (cleaned is Map<String, dynamic>) return cleaned;
    if (cleaned is Map) {
      return Map<String, dynamic>.from(cleaned);
    }
    return {'data': cleaned};
  }

  Future<List<dynamic>> _decodeList(http.Response res) async {
    _handleHttpErrors(res);

    if (res.body.isEmpty) return [];
    final decoded = jsonDecode(res.body);
    final cleaned = stripPrivateKeys(decoded);

    if (cleaned is List) return cleaned;
    if (cleaned is Map && cleaned['data'] is List) {
      return cleaned['data'] as List;
    }
    return [];
  }

  Future<dynamic> _decodeAny(http.Response res) async {
    _handleHttpErrors(res);

    if (res.body.isEmpty) return null;
    final decoded = jsonDecode(res.body);
    return stripPrivateKeys(decoded);
  }

  void _handleHttpErrors(http.Response res) {
    if (res.statusCode >= 200 && res.statusCode < 300) return;

    final code = switch (res.statusCode) {
      401 => 'unauthorized',
      403 => 'forbidden',
      404 => 'not_found',
      >= 500 => 'server_error',
      _ => 'http_${res.statusCode}',
    };

    final message = res.body.isEmpty
        ? 'Erro HTTP ${res.statusCode} do Orquestrador'
        : res.body;

    _logger.warning('Erro HTTP ${res.statusCode} ($code): $message');

    throw ApiException(
      message,
      code: code,
      statusCode: res.statusCode,
    );
  }

  // ——— Módulo Session ———

  Future<Map<String, dynamic>> register({
    required String name,
    required String email,
    required String password,
    String? walletAddress,
  }) async {
    final res = await _sendWithTimeout(() => _client.post(
          _uri('/Session/register'),
          headers: _headers,
          body: jsonEncode({
            'name': name,
            'email': email,
            'password': password,
            'walletAddress': ?walletAddress,
          }),
        ));
    return _decodeMap(res);
  }

  Future<dynamic> login({
    required String email,
    required String password,
  }) async {
    final res = await _sendWithTimeout(() => _client.post(
          _uri('/Session/login'),
          headers: _headers,
          body: jsonEncode({'email': email, 'password': password}),
        ));

    final data = await _decodeAny(res);
    if (data is String) {
      _jwt = data;
    } else if (data is Map && data['token'] is String) {
      _jwt = data['token'] as String;
    }
    return data;
  }

  Future<Map<String, dynamic>> me() async {
    final res = await _sendWithTimeout(() => _client.get(
          _uri('/Session/me'),
          headers: _headers,
        ));
    return _decodeMap(res);
  }

  Future<Map<String, dynamic>> updateMe({
    required String personalName,
    String? userName,
    String? nickname,
  }) async {
    final res = await _sendWithTimeout(() => _client.put(
          _uri('/Session/me'),
          headers: _headers,
          body: jsonEncode({
            'personalName': personalName.trim(),
            'userName': (userName ?? '').trim(),
            'nickname': (nickname ?? '').trim(),
          }),
        ));
    return _decodeMap(res);
  }

  // ——— Módulo Wallet ———

  Future<Map<String, dynamic>> createWallet() async {
    final res = await _sendWithTimeout(() => _client.post(
          _uri('/Wallet/create'),
          headers: _headers,
          body: '{}',
        ));
    return _decodeMap(res);
  }

  Future<Map<String, dynamic>> balance(String walletAddress) async {
    final res = await _sendWithTimeout(() => _client.post(
          _uri('/Wallet/balance'),
          headers: _headers,
          body: jsonEncode({'walletAddress': walletAddress}),
        ));
    return _decodeMap(res);
  }

  Future<dynamic> history(String walletAddress) async {
    final res = await _sendWithTimeout(() => _client.post(
          _uri('/Wallet/history'),
          headers: _headers,
          body: jsonEncode({'walletAddress': walletAddress}),
        ));
    return _decodeAny(res);
  }

  Future<Map<String, dynamic>> transfer({
    required String fromAddress,
    required String toAddress,
    required num amount,
    String? notes,
    String? idempotencyKey,
  }) async {
    final res = await _sendWithTimeout(() => _client.post(
          _uri('/Wallet/transfer'),
          headers: {
            ..._headers,
            'Idempotency-Key': ?idempotencyKey,
          },
          body: jsonEncode({
            'fromAddress': fromAddress,
            'toAddress': toAddress,
            'amount': amount,
            'notes': ?notes,
          }),
        ));
    return _decodeMap(res);
  }

  // ——— Módulo Payment Requests ———

  Future<Map<String, dynamic>> createPaymentRequest({
    required String payeeAddress,
    required num amount,
    String? memo,
    String? currency,
  }) async {
    final res = await _sendWithTimeout(() => _client.post(
          _uri('/payment-requests'),
          headers: _headers,
          body: jsonEncode({
            'payeeAddress': payeeAddress,
            'amount': amount,
            'memo': ?memo,
            'currency': ?currency,
          }),
        ));
    return _decodeMap(res);
  }

  Future<Map<String, dynamic>> getPaymentRequest(String id) async {
    final res = await _sendWithTimeout(() => _client.get(
          _uri('/payment-requests/$id'),
          headers: _headers,
        ));
    return _decodeMap(res);
  }

  Future<Map<String, dynamic>> cancelPaymentRequest(String id) async {
    final res = await _sendWithTimeout(() => _client.post(
          _uri('/payment-requests/$id/cancel'),
          headers: _headers,
          body: '{}',
        ));
    return _decodeMap(res);
  }

  Future<Map<String, dynamic>> paymentRequestStatus(String id) async {
    final res = await _sendWithTimeout(() => _client.get(
          _uri('/payment-requests/$id/status'),
          headers: _headers,
        ));
    return _decodeMap(res);
  }

  // ——— Módulo Payment Keys ———

  Future<Map<String, dynamic>> createPaymentKey({
    String? label,
    String? destinationAddress,
    num? maxAmount,
  }) async {
    final res = await _sendWithTimeout(() => _client.post(
          _uri('/payment-keys'),
          headers: _headers,
          body: jsonEncode({
            'label': ?label,
            'destinationAddress': ?destinationAddress,
            'maxAmount': ?maxAmount,
          }),
        ));
    return _decodeMap(res);
  }

  Future<Map<String, dynamic>> resolvePaymentKey(String key) async {
    final res = await _sendWithTimeout(() => _client.post(
          _uri('/payment-keys/resolve'),
          headers: _headers,
          body: jsonEncode({'key': key}),
        ));
    return _decodeMap(res);
  }

  Future<Map<String, dynamic>> getPaymentKey(String id) async {
    final res = await _sendWithTimeout(() => _client.get(
          _uri('/payment-keys/$id'),
          headers: _headers,
        ));
    return _decodeMap(res);
  }

  // ——— Módulo Marketplace ———

  Future<Map<String, dynamic>> getMarketPrice() async {
    final res = await _sendWithTimeout(() => _client.get(
          _uri('/Marketplace/price'),
          headers: _headers,
        ));
    return _decodeMap(res);
  }

  /// Obtém histórico de velas (candlesticks) do Marketplace (/api/Marketplace/candles).
  Future<List<dynamic>> getMarketCandles({int minutes = 60}) async {
    final res = await _sendWithTimeout(() => _client.get(
          _uri('/Marketplace/candles?minutes=$minutes'),
          headers: _headers,
        ));
    return _decodeList(res);
  }

  /// Obtém histórico de trades recentes executados no Marketplace (/api/Marketplace/trades).
  Future<List<dynamic>> getMarketplaceTrades() async {
    final res = await _sendWithTimeout(() => _client.get(
          _uri('/Marketplace/trades'),
          headers: _headers,
        ));
    return _decodeList(res);
  }

  /// Executa compra de tokens DTC no Marketplace (/api/Marketplace/buy).
  /// Requer JWT no cabeçalho Authorization e dados da carteira do usuário.
  Future<Map<String, dynamic>> buyMarketplaceDtc({
    required String walletAddress,
    required num amount,
  }) async {
    final res = await _sendWithTimeout(() => _client.post(
          _uri('/Marketplace/buy'),
          headers: _headers,
          body: jsonEncode({
            'walletAddress': walletAddress,
            'amount': amount,
          }),
        ));
    return _decodeMap(res);
  }

  /// Executa venda de tokens DTC no Marketplace (/api/Marketplace/sell).
  /// Requer JWT no cabeçalho Authorization e dados da carteira do usuário.
  Future<Map<String, dynamic>> sellMarketplaceDtc({
    required String walletAddress,
    required num amount,
  }) async {
    final res = await _sendWithTimeout(() => _client.post(
          _uri('/Marketplace/sell'),
          headers: _headers,
          body: jsonEncode({
            'walletAddress': walletAddress,
            'amount': amount,
          }),
        ));
    return _decodeMap(res);
  }

  // ——— Módulo Node & Rede P2P (Sprint 18 • D02/D03) ———

  /// Obtém o status do nó na rede Gossip/P2P (/api/node/status).
  Future<Map<String, dynamic>> getNodeStatus() async {
    final res = await _sendWithTimeout(() => _client.get(
          _uri('/node/status'),
          headers: _headers,
        ));
    return _decodeMap(res);
  }

  /// Obtém as métricas consolidadas de saúde da rede (/api/node/health).
  Future<Map<String, dynamic>> getNodeHealth() async {
    final res = await _sendWithTimeout(() => _client.get(
          _uri('/node/health'),
          headers: _headers,
        ));
    return _decodeMap(res);
  }

  /// Obtém os dados do grafo de conhecimento/topologia (/api/node/graph-data).
  Future<Map<String, dynamic>> getNodeGraphData() async {
    final res = await _sendWithTimeout(() => _client.get(
          _uri('/node/graph-data'),
          headers: _headers,
        ));
    return _decodeMap(res);
  }

  void dispose() => _client.close();
}

final orquestradorApiProvider = Provider<OrquestradorApi>((ref) {
  return OrquestradorApi();
});
