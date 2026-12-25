import 'package:daichain_web/domain/tx/transaction_status.dart';
import 'package:daichain_web/ui/theme/daichain_theme.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('TransactionStatus Tests (W08 • Sprint 15)', () {
    test('TransactionStatusX.parse faz parse tolerante a maiúsculas, minúsculas e sinônimos', () {
      // Formatos de settled
      expect(TransactionStatusX.parse('settled'), equals(TransactionStatus.settled));
      expect(TransactionStatusX.parse('SETTLED'), equals(TransactionStatus.settled));
      expect(TransactionStatusX.parse('confirmed'), equals(TransactionStatus.settled));
      expect(TransactionStatusX.parse('success'), equals(TransactionStatus.settled));

      // Formatos de processing / pending
      expect(TransactionStatusX.parse('processing'), equals(TransactionStatus.processing));
      expect(TransactionStatusX.parse('pending'), equals(TransactionStatus.processing));
      expect(TransactionStatusX.parse('mining'), equals(TransactionStatus.processing));

      // Formatos de rejeição
      expect(TransactionStatusX.parse('rejected'), equals(TransactionStatus.rejected));
      expect(TransactionStatusX.parse('failed'), equals(TransactionStatus.rejected));
      expect(TransactionStatusX.parse('error'), equals(TransactionStatus.rejected));

      // Formatos de cancelamento / expiração
      expect(TransactionStatusX.parse('canceled'), equals(TransactionStatus.canceled));
      expect(TransactionStatusX.parse('cancelled'), equals(TransactionStatus.canceled));
      expect(TransactionStatusX.parse('expired'), equals(TransactionStatus.expired));

      // Null ou vazio
      expect(TransactionStatusX.parse(null), equals(TransactionStatus.draft));
      expect(TransactionStatusX.parse(''), equals(TransactionStatus.settled));
    });

    test('TransactionStatusX mapeia labels em pt-BR e cores semânticas', () {
      expect(TransactionStatus.settled.label, equals('Liquidada'));
      expect(TransactionStatus.settled.color, equals(DaiChainColors.success));

      expect(TransactionStatus.processing.label, equals('Em processamento'));
      expect(TransactionStatus.processing.color, equals(DaiChainColors.warning));

      expect(TransactionStatus.rejected.label, equals('Rejeitada'));
      expect(TransactionStatus.rejected.color, equals(DaiChainColors.danger));
    });

    test('isTerminal identifica corretamente estados finais da transação', () {
      expect(TransactionStatus.settled.isTerminal, isTrue);
      expect(TransactionStatus.rejected.isTerminal, isTrue);
      expect(TransactionStatus.expired.isTerminal, isTrue);
      expect(TransactionStatus.canceled.isTerminal, isTrue);

      expect(TransactionStatus.processing.isTerminal, isFalse);
      expect(TransactionStatus.draft.isTerminal, isFalse);
      expect(TransactionStatus.localAccepted.isTerminal, isFalse);
      expect(TransactionStatus.queuedForSync.isTerminal, isFalse);
    });
  });
}
