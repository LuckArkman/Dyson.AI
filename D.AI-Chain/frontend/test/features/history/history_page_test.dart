import 'package:daichain_web/data/repositories/history_repository.dart';
import 'package:daichain_web/domain/tx/transaction_status.dart';
import 'package:daichain_web/domain/tx/wallet_transaction.dart';
import 'package:daichain_web/features/history/history_page.dart';
import 'package:daichain_web/ui/components/status_chip.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeHistoryRepository extends HistoryRepository {
  _FakeHistoryRepository(this.mockTransactions);

  final List<WalletTransaction> mockTransactions;
  int refreshCallCount = 0;

  @override
  Future<List<WalletTransaction>> fetchHistory(String walletAddress) async {
    refreshCallCount++;
    return mockTransactions;
  }
}

void main() {
  group('HistoryPage Widget Tests (W08 • Sprint 15)', () {
    final sampleTxs = [
      WalletTransaction(
        id: 'tx-1',
        txHash: '0x1111111111111111111111111111111111111111111111111111111111111111',
        fromAddress: '0x4A6b9C1d8E8f1234567890abcdef1234567890ab',
        toAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
        amountCents: 15000, // 150,00 DTC
        status: TransactionStatus.settled,
        createdAt: DateTime(2026, 10, 26, 14, 30),
        direction: PaymentDirection.incoming,
        notes: 'Depósito inicial',
      ),
      WalletTransaction(
        id: 'tx-2',
        txHash: '0x2222222222222222222222222222222222222222222222222222222222222222',
        fromAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
        toAddress: '0x9999999999999999999999999999999999999999',
        amountCents: 4500, // 45,00 DTC
        status: TransactionStatus.processing,
        createdAt: DateTime(2026, 10, 26, 10, 15),
        direction: PaymentDirection.outgoing,
      ),
    ];

    testWidgets('Renderiza lista densa com itens de histórico, StatusChip e valores direcionais',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final fakeRepo = _FakeHistoryRepository(sampleTxs);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            historyRepositoryProvider.overrideWithValue(fakeRepo),
            historyStateProvider.overrideWith(
              (ref) => HistoryNotifier(fakeRepo)..state = HistoryState(transactions: sampleTxs),
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: HistoryPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica cabeçalho
      expect(find.text('Histórico de Transações'), findsOneWidget);
      expect(find.byKey(const Key('history_back_button')), findsOneWidget);
      expect(find.byKey(const Key('history_refresh_button')), findsOneWidget);

      // Verifica itens renderizados
      expect(find.byKey(const ValueKey('history_item_tx-1')), findsOneWidget);
      expect(find.byKey(const ValueKey('history_item_tx-2')), findsOneWidget);

      // Verifica valores direcionais
      expect(find.text('+ DTC 150,00'), findsOneWidget);
      expect(find.text('- DTC 45,00'), findsOneWidget);

      // Verifica StatusChips
      expect(find.byType(StatusChip), findsNWidgets(2));
      expect(find.text('Liquidada'), findsOneWidget);
      expect(find.text('Em processamento'), findsOneWidget);
    });

    testWidgets('Filtros rápidos filtram transações recebidas e enviadas',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final fakeRepo = _FakeHistoryRepository(sampleTxs);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            historyRepositoryProvider.overrideWithValue(fakeRepo),
            historyStateProvider.overrideWith(
              (ref) => HistoryNotifier(fakeRepo)..state = HistoryState(transactions: sampleTxs),
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: HistoryPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Clica no filtro "Recebidas"
      final receivedFilter = find.text('Recebidas');
      await tester.ensureVisible(receivedFilter);
      await tester.tap(receivedFilter);
      await tester.pumpAndSettle();

      // Apenas a tx-1 (recebida) deve estar visível
      expect(find.byKey(const ValueKey('history_item_tx-1')), findsOneWidget);
      expect(find.byKey(const ValueKey('history_item_tx-2')), findsNothing);

      // Clica no filtro "Enviadas"
      final sentFilter = find.text('Enviadas');
      await tester.ensureVisible(sentFilter);
      await tester.tap(sentFilter);
      await tester.pumpAndSettle();

      // Apenas a tx-2 (enviada) deve estar visível
      expect(find.byKey(const ValueKey('history_item_tx-1')), findsNothing);
      expect(find.byKey(const ValueKey('history_item_tx-2')), findsOneWidget);
    });

    testWidgets('Renderiza Empty State limpo quando não há transações registradas',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final fakeRepo = _FakeHistoryRepository([]);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            historyRepositoryProvider.overrideWithValue(fakeRepo),
            historyStateProvider.overrideWith(
              (ref) => HistoryNotifier(fakeRepo)..state = const HistoryState(transactions: []),
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: HistoryPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica exibição do Empty State
      expect(find.text('Nenhuma transação encontrada'), findsOneWidget);
      expect(find.textContaining('As transferências enviadas ou recebidas'), findsOneWidget);
      expect(find.byType(StatusChip), findsNothing);
    });
  });
}
