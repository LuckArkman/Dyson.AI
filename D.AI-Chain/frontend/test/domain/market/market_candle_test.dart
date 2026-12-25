import 'package:daichain_web/domain/market/market_candle.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('MarketCandle Domain Tests (Sprint 20 • D04)', () {
    test('Parse de JSON com chaves completas (open, close, high, low, volume)', () {
      final now = DateTime(2026, 10, 26, 13, 0);
      final json = {
        'time': now.toIso8601String(),
        'open': 1.40,
        'close': 1.48,
        'high': 1.50,
        'low': 1.38,
        'volume': 12500.5,
      };

      final candle = MarketCandle.fromJson(json);
      expect(candle.open, 1.40);
      expect(candle.close, 1.48);
      expect(candle.high, 1.50);
      expect(candle.low, 1.38);
      expect(candle.volume, 12500.5);
      expect(candle.isBullish, isTrue);
      expect(candle.formattedTime, '13:00');
    });

    test('Parse de JSON com chaves curtas (o, c, h, l, v) do Orquestrador/Dyson', () {
      final json = {
        'time': '2026-10-26T14:30:00Z',
        'o': '1.50',
        'c': '1.42',
        'h': '1.52',
        'l': '1.40',
        'vol': '8200',
      };

      final candle = MarketCandle.fromJson(json);
      expect(candle.open, 1.50);
      expect(candle.close, 1.42);
      expect(candle.high, 1.52);
      expect(candle.low, 1.40);
      expect(candle.volume, 8200.0);
      expect(candle.isBullish, isFalse); // Fechou em baixa
    });

    test('toJson e fromJson são simétricos', () {
      final original = MarketCandle(
        time: DateTime(2026, 10, 26, 12, 0),
        open: 1.45,
        close: 1.47,
        high: 1.49,
        low: 1.44,
        volume: 5000.0,
      );

      final json = original.toJson();
      final reconstructed = MarketCandle.fromJson(json);
      expect(reconstructed, original);
    });

    test('mockCandles gera série válida e contínua para simulação de laboratório', () {
      final candles = MarketCandle.mockCandles(count: 30, basePrice: 1.45);
      expect(candles.length, 30);

      for (final c in candles) {
        expect(c.high, greaterThanOrEqualTo(c.low));
        expect(c.high, greaterThanOrEqualTo(c.open));
        expect(c.high, greaterThanOrEqualTo(c.close));
        expect(c.low, lessThanOrEqualTo(c.open));
        expect(c.low, lessThanOrEqualTo(c.close));
        expect(c.volume, greaterThan(0));
      }
    });
  });
}
