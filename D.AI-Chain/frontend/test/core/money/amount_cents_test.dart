import 'package:daichain_web/core/money/amount_cents.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('AmountCents Tests (Sprint 13)', () {
    test('parseToCents converte múltiplos formatos numéricos e textuais com precisão', () {
      // Inteiros e doubles
      expect(AmountCents.parseToCents(100), 100);
      expect(AmountCents.parseToCents(12.50), 1250);
      expect(AmountCents.parseToCents(1250.00), 125000);
      expect(AmountCents.parseToCents(0.05), 5);

      // Strings em formato brasileiro
      expect(AmountCents.parseToCents('1.250,50'), 125050);
      expect(AmountCents.parseToCents('12,50'), 1250);
      expect(AmountCents.parseToCents('0,05'), 5);

      // Strings em formato canônico
      expect(AmountCents.parseToCents('1250.50'), 125050);
      expect(AmountCents.parseToCents('12.5'), 1250);
      expect(AmountCents.parseToCents('100'), 100);

      // Entradas inválidas / nulas retornam zero seguro
      expect(AmountCents.parseToCents(null), 0);
      expect(AmountCents.parseToCents(''), 0);
      expect(AmountCents.parseToCents('—'), 0);
      expect(AmountCents.parseToCents('…'), 0);
    });

    test('formatFromCents formata corretamente no padrão pt-BR', () {
      expect(AmountCents.formatFromCents(125050), '1.250,50');
      expect(AmountCents.formatFromCents(100000000), '1.000.000,00');
      expect(AmountCents.formatFromCents(5), '0,05');
      expect(AmountCents.formatFromCents(0), '0,00');
      expect(AmountCents.formatFromCents(-5000), '-50,00');

      // Com símbolo
      expect(
        AmountCents.formatFromCents(125050, symbol: 'DTC'),
        'DTC 1.250,50',
      );
    });

    test('toCanonical gera formato decimal pontuado padrão de API', () {
      expect(AmountCents.toCanonical(125050), '1250.50');
      expect(AmountCents.toCanonical(5), '0.05');
      expect(AmountCents.toCanonical(100), '1.00');
    });
  });
}
