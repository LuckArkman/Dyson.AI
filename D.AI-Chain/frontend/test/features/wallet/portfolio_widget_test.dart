import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/wallet/asset_balance.dart';
import 'package:daichain_web/domain/wallet/portfolio_state.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/wallet/wallet_page.dart';
import 'package:daichain_web/ui/components/balance_skeleton.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeBalanceRepository extends BalanceRepository {
  _FakeBalanceRepository({
    this.portfolioToReturn,
  });

  PortfolioState? portfolioToReturn;
  int callCount = 0;

  @override
  Future<PortfolioState> fetchPortfolio(String walletAddress) async {
    callCount++;
    return portfolioToReturn ??
        const PortfolioState(
          assets: [
            AssetBalance(
              symbol: 'DTC',
              name: 'DAI Chain Token',
              baseCents: 150000,
              isNative: true,
            ),
            AssetBalance(
              symbol: 'ETH',
              name: 'Ethereum',
              baseCents: 250,
            ),
          ],
          source: 'orchestrator',
        );
  }
}

WalletNotifier _createWalletNotifierWithState(WalletState initial) {
  final notifier = WalletNotifier(WalletRepository(api: OrquestradorApi()));
  notifier.state = initial;
  return notifier;
}

void main() {
  group('Portfolio Widget Tests (W03 • Sprint 13)', () {
    const testWallet = WalletState(
      address: '0x71C634C2447934366130ef50c1E21980327f3B29',
      publicKey: '0x04abcdef1234',
      mode: WalletMode.custodial,
    );

    testWidgets(
        'Exibe BalanceSkeleton enquanto portfolioState.isLoading é verdadeiro',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            walletStateProvider.overrideWith(
              (ref) => _createWalletNotifierWithState(testWallet),
            ),
            portfolioStateProvider.overrideWith(
              (ref) => PortfolioNotifier(
                _FakeBalanceRepository(),
              )..state = const PortfolioState(isLoading: true),
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: WalletPage(),
            ),
          ),
        ),
      );
      await tester.pump();

      // Verifica presença do Skeleton Loading
      expect(find.byType(BalanceSkeleton), findsOneWidget);
      expect(find.byKey(const Key('portfolio_skeleton_loading')), findsOneWidget);
      expect(find.byKey(const Key('portfolio_total_balance_text')), findsNothing);
    });

    testWidgets(
        'Exibe saldo consolidado e cards individuais com ativos DTC e ETH',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final fakeRepo = _FakeBalanceRepository(
        portfolioToReturn: const PortfolioState(
          assets: [
            AssetBalance(
              symbol: 'DTC',
              name: 'DAI Chain Token',
              baseCents: 250000, // 2.500,00 DTC
              committedOutgoingCents: 10000, // 100,00 DTC em voo
              isNative: true,
            ),
            AssetBalance(
              symbol: 'ETH',
              name: 'Ethereum',
              baseCents: 150, // 1,50 ETH
            ),
          ],
          source: 'orchestrator',
          isLoading: false,
        ),
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            walletStateProvider.overrideWith(
              (ref) => _createWalletNotifierWithState(testWallet),
            ),
            balanceRepositoryProvider.overrideWithValue(fakeRepo),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: WalletPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica cabeçalho da seção
      expect(find.text('Saldos e Portfólio'), findsOneWidget);
      expect(find.text('FONTE: ORQUESTRADOR PROXY'), findsOneWidget);

      // Verifica Card Consolidado: saldo disponível (2500 - 100 = 2400 DTC)
      final totalFinder = find.byKey(const Key('portfolio_total_balance_text'));
      expect(totalFinder, findsOneWidget);
      expect(find.textContaining('2.400,00'), findsOneWidget);

      // Verifica aviso de saídas em voo no consolidado
      expect(find.textContaining('Saídas em voo: - DTC 100,00'), findsOneWidget);

      // Verifica cards individuais de DTC e ETH
      expect(find.byKey(const ValueKey('asset_balance_DTC')), findsOneWidget);
      expect(find.textContaining('DTC 2.400,00'), findsOneWidget);
      expect(find.text('NATIVO'), findsOneWidget);

      expect(find.byKey(const ValueKey('asset_balance_ETH')), findsOneWidget);
      expect(find.textContaining('ETH 1,50'), findsOneWidget);
    });

    testWidgets(
        'Exibe Empty State limpo quando carteira não possui ativos',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final emptyRepo = _FakeBalanceRepository(
        portfolioToReturn: const PortfolioState(
          assets: [],
          source: 'orchestrator',
          isLoading: false,
        ),
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            walletStateProvider.overrideWith(
              (ref) => _createWalletNotifierWithState(testWallet),
            ),
            balanceRepositoryProvider.overrideWithValue(emptyRepo),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: WalletPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica total consolidado zerado
      expect(find.byKey(const Key('portfolio_total_balance_text')), findsOneWidget);
      expect(find.textContaining('0,00'), findsOneWidget);

      // Verifica mensagem de carteira vazia
      expect(find.text('Carteira sem saldo ativo'), findsOneWidget);
      expect(
        find.textContaining('Nenhum ativo detectado nesta carteira'),
        findsOneWidget,
      );
    });

    testWidgets(
        'Botão de refresh aciona nova busca de saldos',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final fakeRepo = _FakeBalanceRepository(
        portfolioToReturn: const PortfolioState(
          assets: [
            AssetBalance(
              symbol: 'DTC',
              name: 'DAI Chain Token',
              baseCents: 10000,
              isNative: true,
            ),
          ],
          source: 'orchestrator',
          isLoading: false,
        ),
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            walletStateProvider.overrideWith(
              (ref) => _createWalletNotifierWithState(testWallet),
            ),
            balanceRepositoryProvider.overrideWithValue(fakeRepo),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: WalletPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final initialCallCount = fakeRepo.callCount;

      // Clica no botão de Refresh
      final refreshButton = find.byKey(const Key('portfolio_refresh_button'));
      expect(refreshButton, findsOneWidget);
      await tester.ensureVisible(refreshButton);
      await tester.tap(refreshButton);
      await tester.pumpAndSettle();

      expect(fakeRepo.callCount, greaterThan(initialCallCount));
    });
  });
}
