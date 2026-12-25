import 'dart:async';
import 'dart:convert';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:http/http.dart' as http;

import '../../core/config/app_config.dart';
import '../../core/errors/app_exception.dart';
import '../../core/logging/app_logger.dart';
import '../../domain/contracts/contract_model.dart';
import '../../domain/nft/nft_item.dart';

/// Cliente HTTP para a API de infraestrutura e execução da rede DAI Chain (:5097).
/// Provê acesso aos endpoints de NFTs (`/api/nft`) e Smart/AI Contracts Lab (`/api/ai-contract`).
class ChainApi {
  ChainApi({
    http.Client? client,
    String? baseUrl,
    this.timeout = const Duration(seconds: 10),
    AppLogger? logger,
  })  : _client = client ?? http.Client(),
        _baseUrl = baseUrl ?? AppConfig.current.daichainRpcUrl,
        _logger = logger ?? AppLogger(name: 'ChainApi');

  final http.Client _client;
  final String _baseUrl;
  final Duration timeout;
  final AppLogger _logger;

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
      };

  /// Obtém a lista de NFTs pertencentes a um determinado endereço de carteira.
  /// Endpoint: `GET /api/nft/wallet/{address}`
  Future<List<NftItem>> getWalletNfts(String address) async {
    final cleanAddress = address.trim();
    if (cleanAddress.isEmpty) return const [];

    final url = _uri('/api/nft/wallet/$cleanAddress');
    _logger.info('Buscando NFTs para a carteira $cleanAddress via $url');

    try {
      final response = await _client.get(url, headers: _headers).timeout(timeout);

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        if (data is Map && data['nfts'] is List) {
          final list = data['nfts'] as List;
          return list
              .whereType<Map<String, dynamic>>()
              .map((item) => NftItem.fromJson(item))
              .toList();
        }
        return const [];
      } else if (response.statusCode == 404) {
        // Carteira sem NFTs ou não inicializada no banco da chain
        _logger.info('Carteira $cleanAddress sem NFTs ou não encontrada na chain (404)');
        return const [];
      } else {
        _logger.warning('Erro HTTP ${response.statusCode} ao consultar NFTs: ${response.body}');
        throw ApiException(
          'Falha ao carregar NFTs da rede (HTTP ${response.statusCode})',
          statusCode: response.statusCode,
          code: 'nft_api_error',
        );
      }
    } on http.ClientException catch (e) {
      _logger.warning('ClientException ao contatar nó da rede: $e');
      throw NetworkException(
        'Nó da rede DAI Chain indisponível (:5097). Verifique a conexão com a blockchain.',
      );
    } on TimeoutException {
      _logger.warning('Timeout ao consultar NFTs no nó da rede');
      throw NetworkException(
        'Tempo limite excedido ao comunicar com o nó da rede.',
      );
    } catch (e) {
      if (e is AppException) rethrow;
      _logger.error('Erro inesperado ao consultar NFTs: $e');
      throw AppException(
        'Erro inesperado ao consultar NFTs na blockchain: $e',
        code: 'unexpected_chain_error',
      );
    }
  }

  /// Obtém métricas e telemetria de depuração de um AI Contract.
  /// Endpoint: `GET /api/ai-contract/{address}/debug`
  Future<ContractDebugInfo> getContractDebugInfo(String address) async {
    final cleanAddress = address.trim();
    final url = _uri('/api/ai-contract/$cleanAddress/debug');
    _logger.info('Consultando telemetria de AI Contract $cleanAddress via $url');

    try {
      final response = await _client.get(url, headers: _headers).timeout(timeout);

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        if (data is Map<String, dynamic>) {
          return ContractDebugInfo.fromJson(data);
        }
      }
      throw ApiException(
        'Não foi possível obter dados de depuração do contrato (HTTP ${response.statusCode})',
        statusCode: response.statusCode,
        code: 'contract_debug_error',
      );
    } on http.ClientException catch (e) {
      _logger.warning('Nó offline ao obter debug do contrato: $e');
      throw NetworkException(
        'Nó da rede DAI Chain inacessível para depuração de contrato.',
      );
    } on TimeoutException {
      throw NetworkException('Timeout ao conectar com o motor L2 da rede.');
    } catch (e) {
      if (e is AppException) rethrow;
      throw AppException('Falha ao depurar contrato: $e');
    }
  }

  /// Executa simulação de inferência em um AI Contract.
  /// Endpoint: `POST /api/ai-contract/execute`
  Future<Map<String, dynamic>> executeContractSimulation({
    required String contractAddress,
    required String method,
    List<dynamic> payload = const [],
  }) async {
    final url = _uri('/api/ai-contract/execute');
    _logger.info('Simulando execução do contrato $contractAddress (método: $method)');

    try {
      final response = await _client
          .post(
            url,
            headers: _headers,
            body: jsonEncode({
              'contractAddress': contractAddress,
              'method': method,
              'payload': payload,
            }),
          )
          .timeout(timeout);

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        if (data is Map<String, dynamic>) {
          return data;
        }
      }
      throw ApiException(
        'Erro ao simular execução do contrato (HTTP ${response.statusCode})',
        statusCode: response.statusCode,
      );
    } catch (e) {
      if (e is AppException) rethrow;
      throw NetworkException('Falha de comunicação durante simulação do contrato: $e');
    }
  }
}

/// Provedor Riverpod para a instância do cliente ChainApi.
final chainApiProvider = Provider<ChainApi>((ref) {
  return ChainApi();
});
