import 'package:equatable/equatable.dart';

/// Exceção canônica lançada quando uma funcionalidade arquiteturalmente ausente no backend é requisitada (T08/T09 • Sprint 29).
/// Segue a regra de integridade: "Sem endpoint / sem pools = sem simulações falsas".
class FeatureUnavailableException implements Exception {
  const FeatureUnavailableException({
    required this.featureCode,
    required this.featureName,
    required this.reason,
    this.backlogTicket = 'DAICHAIN-AMM-F02',
  });

  /// Código de rastreabilidade (ex: 'T08' para DEX Swap ou 'T09' para Pools de Liquidez).
  final String featureCode;

  /// Nome humanizado da funcionalidade.
  final String featureName;

  /// Motivo técnico transparente da ausência.
  final String reason;

  /// Identificador do ticket de engenharia no backlog da Fase G.
  final String backlogTicket;

  @override
  String toString() =>
      'FeatureUnavailableException: [$featureCode] $featureName não disponível. Motivo: $reason (Ticket: $backlogTicket)';
}

// ============================================================================
// DTOs DE REFERÊNCIA — ARQUITETURA DEX LIQUIDITY (FASE G)
// AVISO DE ENGENHARIA:
// Os modelos abaixo são DTOs de especificação e design de interface futuros.
// Atualmente o nó RPC EVM (:5097) e o Orquestrador (:5001) NÃO possuem contratos
// AMM (Router/Factory) nem pools x*y=k ativas.
// ============================================================================

/// Rota de execução através de pools de liquidez AMM (DTO de Referência DEXLiquidity • Fase G).
class SwapRoute extends Equatable {
  const SwapRoute({
    required this.path,
    required this.poolAddresses,
    this.hops = 1,
  });

  /// Sequência de símbolos de tokens (ex: ['DTC', 'USDT']).
  final List<String> path;

  /// Endereços dos contratos de pool envolvidos no roteamento.
  final List<String> poolAddresses;

  /// Quantidade de saltos necessários para a conversão.
  final int hops;

  @override
  List<Object?> get props => [path, poolAddresses, hops];
}

/// Cotação determinística de swap em Automated Market Maker (DTO de Referência DEXLiquidity • Fase G).
class SwapQuote extends Equatable {
  const SwapQuote({
    required this.fromToken,
    required this.toToken,
    required this.inputAmount,
    required this.estimatedOutputAmount,
    required this.minimumReceived,
    required this.priceImpactPercent,
    this.feeTierPercent = 0.30,
    required this.route,
    required this.validUntil,
  });

  /// Token de entrada.
  final String fromToken;

  /// Token de saída desejado.
  final String toToken;

  /// Quantidade do token de entrada.
  final double inputAmount;

  /// Quantidade estimada de saída calculada pela fórmula x * y = k.
  final double estimatedOutputAmount;

  /// Quantidade mínima garantida após aplicação da tolerância a slippage.
  final double minimumReceived;

  /// Impacto de preço estimado sobre o pool em porcentagem.
  final double priceImpactPercent;

  /// Taxa do pool de liquidez (padrão 0.30% Uniswap-like).
  final double feeTierPercent;

  /// Rota do swap.
  final SwapRoute route;

  /// Timestamp limite para execução da cotação.
  final DateTime validUntil;

  bool get isExpired => DateTime.now().isAfter(validUntil);

  @override
  List<Object?> get props => [
        fromToken,
        toToken,
        inputAmount,
        estimatedOutputAmount,
        minimumReceived,
        priceImpactPercent,
        feeTierPercent,
        route,
        validUntil,
      ];
}

/// Informações de um pool de liquidez bilateral (DTO de Referência DEXLiquidity • Fase G).
class LiquidityPoolInfo extends Equatable {
  const LiquidityPoolInfo({
    required this.poolId,
    required this.poolAddress,
    required this.tokenA,
    required this.tokenB,
    required this.reserveA,
    required this.reserveB,
    this.feeTierPercent = 0.30,
    required this.totalLiquidityUsd,
    this.userLpBalance = 0.0,
    this.userSharePercent = 0.0,
  });

  final String poolId;
  final String poolAddress;
  final String tokenA;
  final String tokenB;
  final double reserveA;
  final double reserveB;
  final double feeTierPercent;
  final double totalLiquidityUsd;
  final double userLpBalance;
  final double userSharePercent;

  String get pairTitle => '$tokenA / $tokenB';

  @override
  List<Object?> get props => [
        poolId,
        poolAddress,
        tokenA,
        tokenB,
        reserveA,
        reserveB,
        feeTierPercent,
        totalLiquidityUsd,
        userLpBalance,
        userSharePercent,
      ];
}

/// Interface canônica de porta de domínio (Hexagonal Port) para operações de Swap e Liquidez descentralizada.
/// No estágio atual (Fase F • Sprint 29), as implementações devem ser estritamente stubs que informam
/// a ausência de pools no backend com total transparência ([UnavailableSwapAdapter]).
abstract class SwapPort {
  /// T08: Obtém cotação de troca de tokens via AMM.
  /// Lança [FeatureUnavailableException] enquanto o backend não possuir contratos de pools.
  Future<SwapQuote> getQuote({
    required String fromToken,
    required String toToken,
    required double amount,
    double slippageTolerancePercent = 0.5,
  });

  /// T08: Executa swap de tokens na blockchain.
  /// Lança [FeatureUnavailableException] para prevenir qualquer execução simulada ou falsa.
  Future<String> executeSwap({
    required SwapQuote quote,
    required String walletAddress,
    int deadlineMinutes = 20,
  });

  /// T09: Lista pools de liquidez disponíveis no protocolo.
  /// Lança [FeatureUnavailableException] informando que não há reservas multilaterais cadastradas.
  Future<List<LiquidityPoolInfo>> getLiquidityPools();

  /// T09: Adiciona liquidez a um par AMM.
  /// Lança [FeatureUnavailableException].
  Future<String> addLiquidity({
    required String poolId,
    required double amountA,
    required double amountB,
    required String walletAddress,
  });

  /// T09: Remove liquidez de um par AMM e queima tokens LP.
  /// Lança [FeatureUnavailableException].
  Future<String> removeLiquidity({
    required String poolId,
    required double lpTokenAmount,
    required String walletAddress,
  });
}
