import 'package:daichain_web/core/formatters/date_formatter.dart';
import 'package:daichain_web/core/money/amount_cents.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Format Tests (Sprint 36 • AmountCents & AppDateFormatter)', () {
    group('AmountCents Formatting & Locale Tests', () {
      test('formatFromCents com locale pt-BR usa ponto para milhar e vírgula para decimal', () {
        expect(AmountCents.formatFromCents(125050, locale: 'pt'), '1.250,50');
        expect(AmountCents.formatFromCents(125050, locale: 'pt_BR'), '1.250,50');
        expect(AmountCents.formatFromCents(100000000, locale: 'pt'), '1.000.000,00');
        expect(AmountCents.formatFromCents(5, locale: 'pt'), '0,05');
        expect(AmountCents.formatFromCents(0, locale: 'pt'), '0,00');
        expect(AmountCents.formatFromCents(-5000, locale: 'pt'), '-50,00');
        expect(
          AmountCents.formatFromCents(125050, symbol: 'DTC', locale: 'pt'),
          'DTC 1.250,50',
        );
      });

      test('formatFromCents com locale en usa vírgula para milhar e ponto para decimal', () {
        expect(AmountCents.formatFromCents(125050, locale: 'en'), '1,250.50');
        expect(AmountCents.formatFromCents(125050, locale: 'en_US'), '1,250.50');
        expect(AmountCents.formatFromCents(100000000, locale: 'en'), '1,000,000.00');
        expect(AmountCents.formatFromCents(5, locale: 'en'), '0.05');
        expect(AmountCents.formatFromCents(0, locale: 'en'), '0.00');
        expect(AmountCents.formatFromCents(-5000, locale: 'en'), '-50.00');
        expect(
          AmountCents.formatFromCents(125050, symbol: 'USD', locale: 'en'),
          'USD 1,250.50',
        );
      });

      test('formatCurrency formata com a moeda e locale especificados', () {
        expect(
          AmountCents.formatCurrency(50000, currency: 'DTC', locale: 'pt'),
          'DTC 500,00',
        );
        expect(
          AmountCents.formatCurrency(50000, currency: 'USD', locale: 'en'),
          'USD 500.00',
        );
      });

      test('appendDigit, backspace, hasValue e formatDisplay operam estilo banco digital', () {
        var digits = '';
        expect(AmountCents.hasValue(digits), isFalse);

        digits = AmountCents.appendDigit(digits, '2');
        expect(digits, '2');
        expect(AmountCents.formatDisplay(digits, locale: 'pt'), '0,02');
        expect(AmountCents.formatDisplay(digits, locale: 'en'), '0.02');

        digits = AmountCents.appendDigit(digits, '5');
        expect(digits, '25');
        expect(AmountCents.formatDisplay(digits, locale: 'pt'), '0,25');

        digits = AmountCents.appendDigit(digits, '0');
        digits = AmountCents.appendDigit(digits, '0');
        expect(digits, '2500');
        expect(AmountCents.formatDisplay(digits, locale: 'pt'), '25,00');
        expect(AmountCents.formatDisplay(digits, locale: 'en'), '25.00');
        expect(AmountCents.hasValue(digits), isTrue);

        digits = AmountCents.backspace(digits);
        expect(digits, '250');
        expect(AmountCents.formatDisplay(digits, locale: 'pt'), '2,50');

        // toCanonical com múltiplos tipos de input
        expect(AmountCents.toCanonical('2500'), '25.00');
        expect(AmountCents.toCanonical(2500), '25.00');
        expect(AmountCents.toCanonical(25.0), '25.00');
      });
    });

    group('AppDateFormatter Tests', () {
      final fixedDate = DateTime(2026, 10, 26, 14, 30);

      test('formatDate formata data para pt-BR e en', () {
        expect(AppDateFormatter.formatDate(fixedDate, locale: 'pt'), '26/10/2026');
        expect(AppDateFormatter.formatDate(fixedDate, locale: 'en'), '10/26/2026');
      });

      test('formatDateTime formata data e hora para pt-BR e en', () {
        expect(
          AppDateFormatter.formatDateTime(fixedDate, locale: 'pt'),
          '26/10/2026 14:30',
        );
        expect(
          AppDateFormatter.formatDateTime(fixedDate, locale: 'en'),
          '10/26/2026 02:30 PM',
        );
      });

      test('formatTime formata apenas a hora', () {
        expect(AppDateFormatter.formatTime(fixedDate, locale: 'pt'), '14:30');
        expect(AppDateFormatter.formatTime(fixedDate, locale: 'en'), '02:30 PM');
      });

      test('formatRelative calcula textos relativos em pt e en', () {
        final now = DateTime(2026, 10, 26, 15, 0);

        final justNow = DateTime(2026, 10, 26, 14, 59, 45);
        expect(AppDateFormatter.formatRelative(justNow, now: now, locale: 'pt'), 'Agora mesmo');
        expect(AppDateFormatter.formatRelative(justNow, now: now, locale: 'en'), 'Just now');

        final fiveMinAgo = DateTime(2026, 10, 26, 14, 55);
        expect(AppDateFormatter.formatRelative(fiveMinAgo, now: now, locale: 'pt'), 'há 5 min');
        expect(AppDateFormatter.formatRelative(fiveMinAgo, now: now, locale: 'en'), '5 min ago');

        final twoHoursAgo = DateTime(2026, 10, 26, 13, 0);
        expect(AppDateFormatter.formatRelative(twoHoursAgo, now: now, locale: 'pt'), 'há 2 h');
        expect(AppDateFormatter.formatRelative(twoHoursAgo, now: now, locale: 'en'), '2 h ago');

        final yesterday = DateTime(2026, 10, 25, 12, 0);
        expect(AppDateFormatter.formatRelative(yesterday, now: now, locale: 'pt'), 'Ontem');
        expect(AppDateFormatter.formatRelative(yesterday, now: now, locale: 'en'), 'Yesterday');

        final threeDaysAgo = DateTime(2026, 10, 23, 15, 0);
        expect(AppDateFormatter.formatRelative(threeDaysAgo, now: now, locale: 'pt'), 'há 3 dias');
        expect(AppDateFormatter.formatRelative(threeDaysAgo, now: now, locale: 'en'), '3 days ago');
      });
    });
  });
}
