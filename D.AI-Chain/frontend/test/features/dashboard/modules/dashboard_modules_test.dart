import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:daichain_web/data/repositories/history_repository.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/tx/transaction_status.dart';
import 'package:daichain_web/domain/tx/wallet_transaction.dart';
import 'package:daichain_web/domain/wallet/asset_balance.dart';
import 'package:daichain_web/domain/wallet/portfolio_state.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/dashboard/modules/balance_hero_module.dart';
import 'package:daichain_web/features/dashboard/modules/market_ticker_module.dart';
import 'package:daichain_web/features/dashboard/modules/quick_actions_module.dart';
import 'package:daichain_web/features/dashboard/modules/recent_tx_module.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeBalanceRepository extends BalanceRepository {
  _FakeBalanceRepository(this.portfolio);
  final PortfolioState portfolio;

  @override
  Future<PortfolioState> fetchPortfolio(String walletAddress) async => portfolio;
}

class _FakeHistoryNotifier extends StateNotifier<HistoryState>
    implements HistoryNotifier {
  _FakeHistoryNotifier(List<WalletTransaction> txs)
      : super(HistoryState(transactions: txs));

  @override
  void clearSelection() {}

  @override
  Future<void> fetchHistory(String walletAddress) async {}

  @override
  Future<void> refresh() async {}

  @override
  void selectTransaction(WalletTransaction tx) {}

  @override
  void setFilter(HistoryFilter filter) {}
}

class _FakeWalletNotifier extends WalletNotifier {
  _FakeWalletNotifier(super.repository, [WalletState? initial]) {
    if (initial != null) state = initial;
  }
}

void main() {
  group('Dashboard Modules Unit & Render Tests (D01 • Sprint 17)', () {
    testWidgets('BalanceHeroModule renderiza saldo consolidado, fiat e toggle de privacidade',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      const fakePortfolio = PortfolioState(
        assets: [
          AssetBalance(
            symbol: 'DTC',
            name: 'DTC Native',
            baseCents: 250000, // 2.500,00 DTC
            isNative: true,
          ),
        ],
        source: 'orchestrator',
      );

      final fakeBalanceRepo = _FakeBalanceRepository(fakePortfolio);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            balanceRepositoryProvider.overrideWithValue(fakeBalanceRepo),
            walletStateProvider.overrideWith((ref) => _FakeWalletNotifier(
                  ref.watch(walletRepositoryProvider),
                  const WalletState(
                    address: '0x71C634C2447934366130ef50c1E21980327f3B29',
                  ),
                )),
          ],
          child: MaterialApp(
            home: Scaffold(
              body: Consumer(
                builder: (context, ref, child) =>
                    const BalanceHeroModule().build(context, ref),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica elementos do BalanceHero
      expect(find.byKey(const ValueKey('balance_hero_card')), findsOneWidget);
      expect(find.text('0xAE7 (DAI CHAIN)'), findsOneWidget);
      expect(find.text('0x71C6...3B29'), findsOneWidget);
      expect(find.byKey(const ValueKey('balance_hero_amount_text')), findsOneWidget);

      // Saldo visível inicialmente
      expect(find.text('2.500,00'), findsOneWidget);
      expect(find.text('DTC'), findsOneWidget);

      // Clica no botão de alternar privacidade
      final eyeButton = find.byKey(const ValueKey('balance_hero_visibility_button'));
      expect(eyeButton, findsOneWidget);
      await tester.tap(eyeButton);
      await tester.pumpAndSettle();

      // Saldo ofuscado
      expect(find.text('••••••••'), findsOneWidget);
      expect(find.text('≈ R\$ ••••••'), findsOneWidget);

      // Restaura visibilidade
      await tester.tap(eyeButton);
      await tester.pumpAndSettle();
      expect(find.text('2.500,00'), findsOneWidget);
    });

    testWidgets('QuickActionsModule renderiza 4 ações rápidas (Enviar, Receber, Cobranças, Histórico)',
        (tester) async {
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: Consumer(
                builder: (context, ref, child) =>
                    const QuickActionsModule().build(context, ref),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const ValueKey('quick_actions_card')), findsOneWidget);
      expect(find.byKey(const ValueKey('quick_action_send')), findsOneWidget);
      expect(find.byKey(const ValueKey('quick_action_receive')), findsOneWidget);
      expect(find.byKey(const ValueKey('quick_action_payments')), findsOneWidget);
      expect(find.byKey(const ValueKey('quick_action_history')), findsOneWidget);

      expect(find.text('Enviar'), findsOneWidget);
      expect(find.text('Receber'), findsOneWidget);
      expect(find.text('Cobranças'), findsOneWidget);
      expect(find.text('Histórico'), findsOneWidget);
    });

    testWidgets('RecentTxModule renderiza empty state quando não há transações registradas',
        (tester) async {
      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            historyStateProvider.overrideWith((ref) => _FakeHistoryNotifier([])),
          ],
          child: MaterialApp(
            home: Scaffold(
              body: Consumer(
                builder: (context, ref, child) =>
                    const RecentTxModule().build(context, ref),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const ValueKey('recent_tx_empty_state')), findsOneWidget);
      expect(find.text('Nenhuma transação recente registrada'), findsOneWidget);
    });

    testWidgets('RecentTxModule renderiza lista de transações com dados fake e formatações direcionais',
        (tester) async {
      final sampleTxs = [
        WalletTransaction(
          id: 'tx-101',
          txHash: '0x1234567890abcdef1234567890abcdef12345678',
          fromAddress: '0x4A6b9C1d8E8f1234567890abcdef1234567890ab',
          toAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
          amountCents: 50000, // 500,00 DTC
          status: TransactionStatus.settled,
          createdAt: DateTime(2026, 10, 26, 11, 00),
          direction: PaymentDirection.incoming,
        ),
        WalletTransaction(
          id: 'tx-102',
          txHash: '0x9876543210fedcba9876543210fedcba98765432',
          fromAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
          toAddress: '0x2222222222222222222222222222222222222222',
          amountCents: 12550, // 125,50 DTC
          status: TransactionStatus.processing,
          createdAt: DateTime(2026, 10, 26, 10, 30),
          direction: PaymentDirection.outgoing,
        ),
      ];

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            historyStateProvider.overrideWith((ref) => _FakeHistoryNotifier(sampleTxs)),
          ],
          child: MaterialApp(
            home: Scaffold(
              body: Consumer(
                builder: (context, ref, child) =>
                    const RecentTxModule().build(context, ref),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Atividades Recentes'), findsOneWidget);
      expect(find.text('Recebido de'), findsOneWidget);
      expect(find.text('Enviado para'), findsOneWidget);
      expect(find.text('+ DTC 500,00'), findsOneWidget);
      expect(find.text('- DTC 125,50'), findsOneWidget);
    });

    testWidgets('MarketTickerModule renderiza tickers e card de métricas de rede',
        (tester) async {
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: Consumer(
                  builder: (context, ref, child) =>
                      const MarketTickerModule().build(context, ref),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const ValueKey('market_ticker_card')), findsOneWidget);
      expect(find.text('Mercado & Cotações'), findsOneWidget);
      expect(find.text('DTC/BRL'), findsOneWidget);
      expect(find.text('DTC/USD'), findsOneWidget);

      expect(find.byKey(const ValueKey('network_status_summary_card')), findsOneWidget);
      expect(find.text('Rede DAI Chain (0xAE7)'), findsOneWidget);
      expect(find.text('Consenso:'), findsOneWidget);
      expect(find.text('Galileu Akka.NET'), findsOneWidget);
      expect(find.text('Tempo de Bloco:'), findsOneWidget);
      expect(find.text('~1.2s (Finality imediata)'), findsOneWidget);
    });
  });
}
