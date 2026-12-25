import 'dart:math';
import 'package:equatable/equatable.dart';
import 'package:intl/intl.dart';

/// Ponto de dado de vela (Candlestick) de mercado (D04 • Sprint 20).
class MarketCandle extends Equatable {
  const MarketCandle({
    required this.time,
    required this.open,
    required this.close,
    required this.high,
    required this.low,
    required this.volume,
  });

  final DateTime time;
  final double open;
  final double close;
  final double high;
  final double low;
  final double volume;

  /// Retorna verdadeiro se a vela fechou em alta ou estável (verde).
  bool get isBullish => close >= open;

  /// Retorna a variação percentual desta vela específica.
  double get changePercent => open > 0 ? ((close - open) / open) * 100 : 0.0;

  /// Retorna a hora formatada no padrão local (HH:mm).
  String get formattedTime => DateFormat('HH:mm').format(time);

  factory MarketCandle.fromJson(Map<String, dynamic> json) {
    double parseVal(dynamic v, double fallback) {
      if (v is num) return v.toDouble();
      if (v is String) return double.tryParse(v) ?? fallback;
      return fallback;
    }

    DateTime parseTime(dynamic v) {
      if (v is String) {
        return DateTime.tryParse(v) ?? DateTime.now();
      }
      return DateTime.now();
    }

    final rawTime = json['time'] ?? json['timestamp'] ?? json['t'];
    final time = parseTime(rawTime);

    // Suporta tanto chaves abreviadas (o, c, h, l) quanto completas (open, close, high, low)
    final open = parseVal(json['open'] ?? json['o'], 1.45);
    final close = parseVal(json['close'] ?? json['c'], open);
    final high = parseVal(json['high'] ?? json['h'], max(open, close) * 1.01);
    final low = parseVal(json['low'] ?? json['l'], min(open, close) * 0.99);
    final volume = parseVal(json['volume'] ?? json['vol'] ?? json['v'], 1000.0);

    return MarketCandle(
      time: time,
      open: open,
      close: close,
      high: max(high, max(open, close)),
      low: min(low, min(open, close)),
      volume: volume,
    );
  }

  Map<String, dynamic> toJson() {
    return {
      'time': time.toIso8601String(),
      'open': open,
      'close': close,
      'high': high,
      'low': low,
      'volume': volume,
    };
  }

  /// Gera série temporal simulada de velas para ambiente de laboratório/mock (D04).
  /// Utiliza modelo determinístico de variação baseado no preço do DTC (~$1.45).
  static List<MarketCandle> mockCandles({
    int count = 24,
    double basePrice = 1.45,
    int intervalMinutes = 60,
  }) {
    final list = <MarketCandle>[];
    final now = DateTime.now();
    var currentPrice = basePrice;

    for (int i = count - 1; i >= 0; i--) {
      final time = now.subtract(Duration(minutes: i * intervalMinutes));
      // Oscilação harmônica pseudo-aleatória realista
      final factor = sin(i * 0.7) * 0.03 + cos(i * 1.3) * 0.02;
      final open = currentPrice;
      final close = (open * (1.0 + factor)).clamp(0.5, 10.0);
      final high = max(open, close) + (0.01 + (sin(i).abs() * 0.025));
      final low = min(open, close) - (0.01 + (cos(i).abs() * 0.025));
      final volume = 5000.0 + (sin(i * 2.1).abs() * 18000.0);

      list.add(MarketCandle(
        time: time,
        open: double.parse(open.toStringAsFixed(4)),
        close: double.parse(close.toStringAsFixed(4)),
        high: double.parse(high.toStringAsFixed(4)),
        low: double.parse(max(0.1, low).toStringAsFixed(4)),
        volume: double.parse(volume.toStringAsFixed(2)),
      ));

      currentPrice = close;
    }

    return list;
  }

  @override
  List<Object?> get props => [time, open, close, high, low, volume];
}
