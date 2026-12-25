import 'dart:math';
import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../domain/market/market_candle.dart';
import '../../../ui/theme/daichain_theme.dart';

/// Widget de gráfico de velas (Candlestick) com Médias Móveis (MA9, MA21) e Volume (D04 • Sprint 20).
class CandlestickChart extends StatelessWidget {
  const CandlestickChart({
    super.key,
    required this.candles,
    this.height = 320,
    this.showVolume = true,
    this.showMa = true,
  });

  final List<MarketCandle> candles;
  final double height;
  final bool showVolume;
  final bool showMa;

  @override
  Widget build(BuildContext context) {
    if (candles.isEmpty) {
      return Container(
        height: height,
        alignment: Alignment.center,
        child: Text(
          'Sem dados de velas disponíveis.',
          style: GoogleFonts.outfit(color: DaiChainColors.mist),
        ),
      );
    }

    return LayoutBuilder(
      builder: (context, constraints) {
        return SizedBox(
          width: constraints.maxWidth,
          height: height,
          child: CustomPaint(
            size: Size(constraints.maxWidth, height),
            painter: _CandlestickPainter(
              candles: candles,
              showVolume: showVolume,
              showMa: showMa,
            ),
          ),
        );
      },
    );
  }
}

class _CandlestickPainter extends CustomPainter {
  _CandlestickPainter({
    required this.candles,
    required this.showVolume,
    required this.showMa,
  });

  final List<MarketCandle> candles;
  final bool showVolume;
  final bool showMa;

  static const Color bullishColor = Color(0xFF10B981); // Emerald Green
  static const Color bearishColor = Color(0xFFEF4444); // Red
  static const Color ma9Color = Color(0xFF34D399); // Light Green
  static const Color ma21Color = Color(0xFF3B82F6); // Blue

  @override
  void paint(Canvas canvas, Size size) {
    if (candles.isEmpty) return;

    final rightPriceAxisWidth = 55.0;
    final chartWidth = max(10.0, size.width - rightPriceAxisWidth);
    final chartHeight = size.height;
    final priceHeight = showVolume ? chartHeight * 0.75 : chartHeight;
    final volumeTop = priceHeight + 5;
    final volumeHeight = chartHeight - volumeTop;

    // Calcular limites de preço
    double minPrice = candles.map((c) => c.low).reduce(min);
    double maxPrice = candles.map((c) => c.high).reduce(max);
    if (maxPrice <= minPrice) {
      maxPrice = minPrice + 0.1;
    }
    final pricePadding = (maxPrice - minPrice) * 0.08;
    final scaleMin = minPrice - pricePadding;
    final scaleMax = maxPrice + pricePadding;
    final priceRange = scaleMax - scaleMin;

    // Calcular volume máximo
    final maxVol = candles.map((c) => c.volume).reduce(max);
    final safeMaxVol = maxVol > 0 ? maxVol : 1.0;

    // 1. Grade horizontal e rótulos de preço
    final gridPaint = Paint()
      ..color = Colors.white.withValues(alpha: 0.06)
      ..strokeWidth = 1;

    final textStyle = GoogleFonts.spaceGrotesk(
      color: Colors.white54,
      fontSize: 10,
    );

    const gridLines = 4;
    for (int i = 0; i <= gridLines; i++) {
      final y = (i / gridLines) * priceHeight;
      canvas.drawLine(Offset(0, y), Offset(chartWidth, y), gridPaint);

      final priceAtY = scaleMax - (i / gridLines) * priceRange;
      final textSpan = TextSpan(
        text: '\$${priceAtY.toStringAsFixed(2)}',
        style: textStyle,
      );
      final textPainter = TextPainter(
        text: textSpan,
        textDirection: TextDirection.ltr,
      )..layout();
      textPainter.paint(
        canvas,
        Offset(chartWidth + 6, y - (textPainter.height / 2)),
      );
    }

    // 2. Desenhar Velas e Volume
    final n = candles.length;
    final candleSpacing = chartWidth / n;
    final candleBodyWidth = max(2.0, min(14.0, candleSpacing * 0.7));

    double getY(double price) {
      return priceHeight - ((price - scaleMin) / priceRange) * priceHeight;
    }

    final candleCenters = <Offset>[];

    for (int i = 0; i < n; i++) {
      final c = candles[i];
      final isUp = c.isBullish;
      final color = isUp ? bullishColor : bearishColor;

      final cx = (i * candleSpacing) + (candleSpacing / 2);
      final yHigh = getY(c.high);
      final yLow = getY(c.low);
      final yOpen = getY(c.open);
      final yClose = getY(c.close);

      candleCenters.add(Offset(cx, yClose));

      // Pavio (Wick)
      final wickPaint = Paint()
        ..color = color
        ..strokeWidth = 1.2;
      canvas.drawLine(Offset(cx, yHigh), Offset(cx, yLow), wickPaint);

      // Corpo da vela (Body)
      final bodyTop = min(yOpen, yClose);
      final bodyBottom = max(yOpen, yClose);
      final bodyHeight = max(1.5, bodyBottom - bodyTop);

      final bodyPaint = Paint()
        ..color = color
        ..style = PaintingStyle.fill;

      canvas.drawRect(
        Rect.fromCenter(
          center: Offset(cx, bodyTop + (bodyHeight / 2)),
          width: candleBodyWidth,
          height: bodyHeight,
        ),
        bodyPaint,
      );

      // Volume no rodapé
      if (showVolume && volumeHeight > 0) {
        final volBarHeight = (c.volume / safeMaxVol) * volumeHeight;
        final volTop = chartHeight - volBarHeight;
        final volPaint = Paint()
          ..color = color.withValues(alpha: 0.28)
          ..style = PaintingStyle.fill;

        canvas.drawRect(
          Rect.fromCenter(
            center: Offset(cx, volTop + (volBarHeight / 2)),
            width: candleBodyWidth,
            height: volBarHeight,
          ),
          volPaint,
        );
      }
    }

    // 3. Médias Móveis (MA9 e MA21)
    if (showMa && n >= 5) {
      _drawMovingAverage(canvas, candleCenters, 5, ma9Color);
      if (n >= 10) {
        _drawMovingAverage(canvas, candleCenters, 10, ma21Color);
      }
    }
  }

  void _drawMovingAverage(
    Canvas canvas,
    List<Offset> centers,
    int period,
    Color color,
  ) {
    if (centers.length < period) return;

    final path = Path();
    bool started = false;

    for (int i = period - 1; i < centers.length; i++) {
      double sumY = 0;
      for (int k = i - period + 1; k <= i; k++) {
        sumY += centers[k].dy;
      }
      final avgY = sumY / period;
      final x = centers[i].dx;

      if (!started) {
        path.moveTo(x, avgY);
        started = true;
      } else {
        path.lineTo(x, avgY);
      }
    }

    final maPaint = Paint()
      ..color = color.withValues(alpha: 0.85)
      ..strokeWidth = 1.5
      ..style = PaintingStyle.stroke;

    canvas.drawPath(path, maPaint);
  }

  @override
  bool shouldRepaint(covariant _CandlestickPainter oldDelegate) {
    return oldDelegate.candles != candles ||
        oldDelegate.showVolume != showVolume ||
        oldDelegate.showMa != showMa;
  }
}
