import 'package:daichain_web/data/repositories/history_repository.dart';
import 'package:daichain_web/domain/tx/transaction_status.dart';
import 'package:daichain_web/domain/tx/wallet_transaction.dart';
import 'package:daichain_web/features/history/tx_detail_page.dart';
import 'package:daichain_web/ui/components/status_chip.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeHistoryRepository extends HistoryRepository {
  _FakeHistoryRepository();

  @override
  Future<List<WalletTransaction>> fetchHistory(String walletAddress) async {
    return [];
  }
}

void main() {
  group('TxDetailPage Widget Tests (W09 • Sprint 15)', () {
    final sampleTx = WalletTransaction(
      id: 'tx-mongo-doc-42',
      txHash: '0x9abcdef0123456789abcdef0123456789abcdef0123456789abcdef012345678',
      fromAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
      toAddress: '0x4A6b9C1d8E8f1234567890abcdef1234567890ab',
      amountCents: 25050, // 250,50 DTC
      status: TransactionStatus.settled,
      createdAt: DateTime(2026, 10, 26, 15, 45),
      direction: PaymentDirection.outgoing,
      notes: 'Consultoria de Smart Contracts',
    );

    testWidgets('Detail mostra id, status, amount, endereços e link para o explorer (AC Sprint 15)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final fakeRepo = _FakeHistoryRepository();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            historyRepositoryProvider.overrideWithValue(fakeRepo),
            historyStateProvider.overrideWith(
              (ref) => HistoryNotifier(fakeRepo)..state = HistoryState(
                transactions: [sampleTx],
                selectedTx: sampleTx,
              ),
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: TxDetailPage(txId: 'tx-mongo-doc-42'),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica Cabeçalho
      expect(find.text('Detalhes da Transação'), findsOneWidget);
      expect(find.byKey(const Key('tx_detail_back_button')), findsOneWidget);

      // AC CRÍTICO 1: Mostra ID
      expect(find.byKey(const Key('tx_detail_id_text')), findsOneWidget);
      expect(find.text('tx-mongo-doc-42'), findsOneWidget);

      // AC CRÍTICO 2: Mostra Status (StatusChip Liquidada)
      expect(find.byType(StatusChip), findsOneWidget);
      expect(find.text('Liquidada'), findsOneWidget);

      // AC CRÍTICO 3: Mostra Amount
      expect(find.byKey(const Key('tx_detail_amount_text')), findsOneWidget);
      expect(find.text('- DTC 250,50'), findsOneWidget);

      // Verifica Hash, De, Para e Notas
      expect(find.byKey(const Key('tx_detail_hash_text')), findsOneWidget);
      expect(find.text(sampleTx.txHash), findsOneWidget);
      expect(find.byKey(const Key('tx_detail_copy_hash_button')), findsOneWidget);

      expect(find.byKey(const Key('tx_detail_from_text')), findsOneWidget);
      expect(find.byKey(const Key('tx_detail_to_text')), findsOneWidget);
      expect(find.byKey(const Key('tx_detail_notes_text')), findsOneWidget);
      expect(find.text('Consultoria de Smart Contracts'), findsOneWidget);

      // Verifica Link do Block Explorer Placeholder
      expect(find.text('Verificação On-Chain (Block Explorer)'), findsOneWidget);
      expect(find.byKey(const Key('tx_detail_explorer_url_text')), findsOneWidget);
      expect(find.textContaining('https://explorer.daichain.dyson.ai/tx/'), findsOneWidget);
      expect(find.byKey(const Key('tx_detail_explorer_button')), findsOneWidget);
    });

    testWidgets('Exibe mensagem amigável quando a transação não é encontrada',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final fakeRepo = _FakeHistoryRepository();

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
              body: TxDetailPage(txId: 'inexistent-tx-999'),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Transação não encontrada'), findsOneWidget);
      expect(find.text('Identificador: inexistent-tx-999'), findsOneWidget);
    });
  });
}
