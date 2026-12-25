import 'package:daichain_web/domain/market/market_candle.dart';
import 'package:daichain_web/features/market/widgets/candlestick_chart.dart';
import 'package:daichain_web/features/market/widgets/sparkline_chart.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Market Chart Widgets Tests (D04 • Sprint 20)', () {
    testWidgets('CandlestickChart renderiza CustomPaint com série de velas sem crash',
        (tester) async {
      final candles = MarketCandle.mockCandles(count: 24, basePrice: 1.45);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Center(
              child: SizedBox(
                width: 600,
                height: 320,
                child: CandlestickChart(
                  candles: candles,
                  showVolume: true,
                  showMa: true,
                ),
              ),
            ),
          ),
        ),
      );

      expect(find.byType(CustomPaint), findsWidgets);
      expect(find.text('Sem dados de velas disponíveis.'), findsNothing);
    });

    testWidgets('CandlestickChart exibe mensagem quando lista de velas está vazia',
        (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: CandlestickChart(
              candles: [],
            ),
          ),
        ),
      );

      expect(find.text('Sem dados de velas disponíveis.'), findsOneWidget);
    });

    testWidgets('SparklineChart renderiza CustomPaint com dados sem crash',
        (tester) async {
      const data = [1.40, 1.42, 1.41, 1.45, 1.43, 1.48];

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: SparklineChart(
              data: data,
              width: 80,
              height: 36,
            ),
          ),
        ),
      );

      expect(find.byType(CustomPaint), findsWidgets);
    });
  });
}
