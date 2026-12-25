import 'package:daichain_web/domain/payments/payment_request_model.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('PaymentRequestModel Domain Tests (Sprint 16 • W10)', () {
    test('fromMap instancia corretamente e computa status booleanos', () {
      final map = {
        'id': 'pr-1234567890abcdef',
        'payeeAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
        'amount': 250.5,
        'currency': 'DTC',
        'memo': 'Serviço de Consultoria',
        'status': 'pending',
        'createdAt': '2026-10-26T12:00:00Z',
      };

      final model = PaymentRequestModel.fromMap(map);

      expect(model.id, equals('pr-1234567890abcdef'));
      expect(model.payeeAddress, equals('0x71C634C2447934366130ef50c1E21980327f3B29'));
      expect(model.amount, equals(250.5));
      expect(model.currency, equals('DTC'));
      expect(model.memo, equals('Serviço de Consultoria'));
      expect(model.isPending, isTrue);
      expect(model.isCompleted, isFalse);
      expect(model.isCancelled, isFalse);
      expect(model.statusLabel, equals('Pendente'));
      expect(model.formattedAmount, equals('250.50 DTC'));
      expect(model.truncatedPayee, equals('0x71C6...3B29'));
      expect(model.webPath, equals('/pay/r/pr-1234567890abcdef'));
      expect(model.deepLinkUri, contains('daichain://pay?id=pr-1234567890abcdef'));
      expect(model.deepLinkUri, contains('amount=250.5'));
      expect(model.shareUrl('https://app.daichain.dyson.ai'),
          equals('https://app.daichain.dyson.ai/pay/r/pr-1234567890abcdef'));
    });

    test('Status concluído e cancelado são reconhecidos corretamente', () {
      final completed = PaymentRequestModel.fromMap({
        'id': 'pr-completed',
        'payeeAddress': '0x123',
        'amount': 100,
        'status': 'completed',
      });
      expect(completed.isCompleted, isTrue);
      expect(completed.isPending, isFalse);
      expect(completed.statusLabel, equals('Concluído'));

      final cancelled = PaymentRequestModel.fromMap({
        'id': 'pr-cancelled',
        'payeeAddress': '0x123',
        'amount': 100,
        'status': 'cancelled',
      });
      expect(cancelled.isCancelled, isTrue);
      expect(cancelled.statusLabel, equals('Cancelado'));
    });
  });

  group('PaymentKey Models Domain Tests (Sprint 16 • W11)', () {
    test('PaymentKeyModel trunca chave e destino corretamente', () {
      final key = PaymentKeyModel.fromMap({
        'id': 'pk-1',
        'key': 'a1b2c3d4e5f6a1b2c3d4e5f6',
        'label': 'Chave Fornecedor',
        'destinationAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
        'maxAmount': 500,
        'redeemed': false,
        'createdAt': '2026-10-26T12:00:00Z',
      });

      expect(key.truncatedKey, equals('a1b2c3...e5f6'));
      expect(key.truncatedDestination, equals('0x71C6...3B29'));
      expect(key.label, equals('Chave Fornecedor'));
      expect(key.maxAmount, equals(500.0));
      expect(key.redeemed, isFalse);
    });

    test('PaymentKeyResolution mapeia corretamente resposta pública anônima', () {
      final res = PaymentKeyResolution.fromMap({
        'id': 'pk-res-1',
        'destinationAddress': '0x4A6b9C1d8E8f1234567890abcdef1234567890ab',
        'maxAmount': 100.0,
        'redeemed': true,
        'redeemedAt': '2026-10-26T12:30:00Z',
        'label': 'Pagamento único',
      });

      expect(res.id, equals('pk-res-1'));
      expect(res.destinationAddress, equals('0x4A6b9C1d8E8f1234567890abcdef1234567890ab'));
      expect(res.maxAmount, equals(100.0));
      expect(res.redeemed, isTrue);
      expect(res.label, equals('Pagamento único'));
      expect(res.truncatedDestination, equals('0x4A6b...90ab'));
    });
  });
}
