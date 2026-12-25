import 'dart:math';
import 'package:flutter/material.dart';

/// Widget de micro-gráfico (Sparkline) para cartões de ticker e resumos (D04 • Sprint 20).
class SparklineChart extends StatelessWidget {
  const SparklineChart({
    super.key,
    required this.data,
    this.width = 80,
    this.height = 36,
    this.lineColor,
    this.fillColor,
  });

  final List<double> data;
  final double width;
  final double height;
  final Color? lineColor;
  final Color? fillColor;

  @override
  Widget build(BuildContext context) {
    if (data.length < 2) {
      return SizedBox(width: width, height: height);
    }

    final isUp = data.last >= data.first;
    final defaultLineColor = isUp ? const Color(0xFF10B981) : const Color(0xFFEF4444);

    return SizedBox(
      width: width,
      height: height,
      child: CustomPaint(
        painter: _SparklinePainter(
          data: data,
          lineColor: lineColor ?? defaultLineColor,
          fillColor: fillColor ?? defaultLineColor.withValues(alpha: 0.15),
        ),
      ),
    );
  }
}

class _SparklinePainter extends CustomPainter {
  _SparklinePainter({
    required this.data,
    required this.lineColor,
    required this.fillColor,
  });

  final List<double> data;
  final Color lineColor;
  final Color fillColor;

  @override
  void paint(Canvas canvas, Size size) {
    if (data.length < 2) return;

    final minVal = data.reduce(min);
    final maxVal = data.reduce(max);
    final range = (maxVal - minVal) == 0 ? 1.0 : (maxVal - minVal);

    final stepX = size.width / (data.length - 1);
    final path = Path();
    final fillPath = Path();

    double getY(double val) {
      // 2px padding top and bottom to avoid clipping strokes
      return size.height - 2 - (((val - minVal) / range) * (size.height - 4));
    }

    path.moveTo(0, getY(data.first));
    fillPath.moveTo(0, size.height);
    fillPath.lineTo(0, getY(data.first));

    for (int i = 1; i < data.length; i++) {
      final x = i * stepX;
      final y = getY(data[i]);
      path.lineTo(x, y);
      fillPath.lineTo(x, y);
    }

    fillPath.lineTo(size.width, size.height);
    fillPath.close();

    // 1. Desenhar preenchimento em degradê
    final fillPaint = Paint()
      ..shader = LinearGradient(
        begin: Alignment.topCenter,
        end: Alignment.bottomCenter,
        colors: [
          fillColor,
          fillColor.withValues(alpha: 0.0),
        ],
      ).createShader(Rect.fromLTWH(0, 0, size.width, size.height))
      ..style = PaintingStyle.fill;

    canvas.drawPath(fillPath, fillPaint);

    // 2. Desenhar linha contínua do sparkline
    final linePaint = Paint()
      ..color = lineColor
      ..strokeWidth = 1.8
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;

    canvas.drawPath(path, linePaint);
  }

  @override
  bool shouldRepaint(covariant _SparklinePainter oldDelegate) {
    return oldDelegate.data != data ||
        oldDelegate.lineColor != lineColor ||
        oldDelegate.fillColor != fillColor;
  }
}
