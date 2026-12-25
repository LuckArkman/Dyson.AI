import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/data/adapters/unavailable_swap_adapter.dart';
import 'package:daichain_web/domain/trade/swap_port.dart';

void main() {
  group('SwapPort & UnavailableSwapAdapter Unit Tests (Sprint 29 • T08/T09)', () {
    late SwapPort swapPort;

    setUp(() {
      swapPort = const UnavailableSwapAdapter();
    });

    test('TDD: getQuote lança FeatureUnavailableException com código T08', () async {
      expect(
        () => swapPort.getQuote(
          fromToken: 'DTC',
          toToken: 'USDT',
          amount: 100.0,
        ),
        throwsA(
          isA<FeatureUnavailableException>()
              .having((e) => e.featureCode, 'featureCode', 'T08')
              .having((e) => e.featureName, 'featureName', 'DEX Swap Quote')
              .having((e) => e.backlogTicket, 'backlogTicket', 'DAICHAIN-AMM-F02')
              .having((e) => e.reason, 'reason', contains('AMM Router')),
        ),
      );
    });

    test('AC CRÍTICO: executeSwap lança FeatureUnavailableException e bloqueia swaps simulados', () async {

      // Usando uma cotação com data válida
      final validQuote = SwapQuote(
        fromToken: 'DTC',
        toToken: 'USDT',
        inputAmount: 50.0,
        estimatedOutputAmount: 75.0,
        minimumReceived: 74.5,
        priceImpactPercent: 0.1,
        route: const SwapRoute(
          path: ['DTC', 'USDT'],
          poolAddresses: ['0x1111111111111111111111111111111111111111'],
        ),
        validUntil: DateTime.now().add(const Duration(minutes: 5)),
      );

      expect(
        () => swapPort.executeSwap(
          quote: validQuote,
          walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
        ),
        throwsA(
          isA<FeatureUnavailableException>()
              .having((e) => e.featureCode, 'featureCode', 'T08')
              .having((e) => e.featureName, 'featureName', 'DEX Swap Execution')
              .having((e) => e.reason, 'reason', contains('MarketplaceController')),
        ),
      );
    });

    test('TDD: getLiquidityPools lança FeatureUnavailableException com código T09', () async {
      expect(
        () => swapPort.getLiquidityPools(),
        throwsA(
          isA<FeatureUnavailableException>()
              .having((e) => e.featureCode, 'featureCode', 'T09')
              .having((e) => e.featureName, 'featureName', 'Liquidity Pools List')
              .having((e) => e.backlogTicket, 'backlogTicket', 'DAICHAIN-AMM-F02'),
        ),
      );
    });

    test('TDD: addLiquidity lança FeatureUnavailableException com código T09', () async {
      expect(
        () => swapPort.addLiquidity(
          poolId: 'pool-dtc-usdt',
          amountA: 100.0,
          amountB: 150.0,
          walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
        ),
        throwsA(
          isA<FeatureUnavailableException>()
              .having((e) => e.featureCode, 'featureCode', 'T09')
              .having((e) => e.featureName, 'featureName', 'Add Liquidity'),
        ),
      );
    });

    test('TDD: removeLiquidity lança FeatureUnavailableException com código T09', () async {
      expect(
        () => swapPort.removeLiquidity(
          poolId: 'pool-dtc-usdt',
          lpTokenAmount: 25.0,
          walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
        ),
        throwsA(
          isA<FeatureUnavailableException>()
              .having((e) => e.featureCode, 'featureCode', 'T09')
              .having((e) => e.featureName, 'featureName', 'Remove Liquidity'),
        ),
      );
    });

    test('DTOs de Referência DEXLiquidity mantém conformidade e integridade', () {
      final now = DateTime.now();
      final quote = SwapQuote(
        fromToken: 'DTC',
        toToken: 'USDC',
        inputAmount: 10.0,
        estimatedOutputAmount: 14.5,
        minimumReceived: 14.2,
        priceImpactPercent: 0.05,
        feeTierPercent: 0.30,
        route: const SwapRoute(
          path: ['DTC', 'USDC'],
          poolAddresses: ['0x2222222222222222222222222222222222222222'],
          hops: 1,
        ),
        validUntil: now.add(const Duration(seconds: 45)),
      );

      expect(quote.isExpired, isFalse);
      expect(quote.fromToken, 'DTC');
      expect(quote.toToken, 'USDC');
      expect(quote.feeTierPercent, 0.30);
      expect(quote.route.hops, 1);

      const pool = LiquidityPoolInfo(
        poolId: 'dtc-usdt-pool',
        poolAddress: '0x3333333333333333333333333333333333333333',
        tokenA: 'DTC',
        tokenB: 'USDT',
        reserveA: 500000.0,
        reserveB: 750000.0,
        totalLiquidityUsd: 1500000.0,
      );

      expect(pool.pairTitle, 'DTC / USDT');
      expect(pool.totalLiquidityUsd, 1500000.0);
    });
  });
}
