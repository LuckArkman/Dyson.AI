import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../domain/trade/swap_port.dart';

/// Implementação honesta de adaptador para operações de DEX Swap e Liquidez (T08/T09 • Sprint 29).
///
/// COMPLIANCE E INTEGRIDADE:
/// - O protocolo DAI Chain opera exclusivamente com liquidação spot no Marketplace (:5001).
/// - Não há contratos AMM implantados no nó EVM (:5097), nem pools de liquidez descentralizadas.
/// - Todas as chamadas a este adapter lançam intencionalmente [FeatureUnavailableException]
///   garantindo que **nenhum caminho executa swap fake** ou simula transações enganosas.
class UnavailableSwapAdapter implements SwapPort {
  const UnavailableSwapAdapter();

  @override
  Future<SwapQuote> getQuote({
    required String fromToken,
    required String toToken,
    required double amount,
    double slippageTolerancePercent = 0.5,
  }) async {
    throw const FeatureUnavailableException(
      featureCode: 'T08',
      featureName: 'DEX Swap Quote',
      reason:
          'Ausência de contratos AMM Router e Factory implantados no nó RPC EVM (:5097). '
          'Não há oráculos de preço multilateral disponíveis.',
      backlogTicket: 'DAICHAIN-AMM-F02',
    );
  }

  @override
  Future<String> executeSwap({
    required SwapQuote quote,
    required String walletAddress,
    int deadlineMinutes = 20,
  }) async {
    throw const FeatureUnavailableException(
      featureCode: 'T08',
      featureName: 'DEX Swap Execution',
      reason:
          'Execução de swap bloqueada: a rede opera exclusivamente com liquidação Spot via MarketplaceController. '
          'Não é permitido debitar fundos ou forjar recibos de troca sem liquidez on-chain real.',
      backlogTicket: 'DAICHAIN-AMM-F02',
    );
  }

  @override
  Future<List<LiquidityPoolInfo>> getLiquidityPools() async {
    throw const FeatureUnavailableException(
      featureCode: 'T09',
      featureName: 'Liquidity Pools List',
      reason:
          'Inexistência de contratos Pair com fórmula de produto constante (x * y = k) no ledger central. '
          'Não há pools de liquidez registradas.',
      backlogTicket: 'DAICHAIN-AMM-F02',
    );
  }

  @override
  Future<String> addLiquidity({
    required String poolId,
    required double amountA,
    required double amountB,
    required String walletAddress,
  }) async {
    throw const FeatureUnavailableException(
      featureCode: 'T09',
      featureName: 'Add Liquidity',
      reason:
          'Impossível prover liquidez: não há emissão de tokens LP nem contratos de custódia bilateral implantados.',
      backlogTicket: 'DAICHAIN-AMM-F02',
    );
  }

  @override
  Future<String> removeLiquidity({
    required String poolId,
    required double lpTokenAmount,
    required String walletAddress,
  }) async {
    throw const FeatureUnavailableException(
      featureCode: 'T09',
      featureName: 'Remove Liquidity',
      reason:
          'Impossível resgatar liquidez: não há posições LP ou queima de tokens de pool suportadas.',
      backlogTicket: 'DAICHAIN-AMM-F02',
    );
  }
}

/// Provider Riverpod canônico para a porta de Swap e AMM.
final swapPortProvider = Provider<SwapPort>((ref) {
  return const UnavailableSwapAdapter();
});
