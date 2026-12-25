import 'package:equatable/equatable.dart';

/// Modelo de prévia de negociação / cotação com cálculo de taxas e total (Sprint 22 • T03/T05).
class TradePreview extends Equatable {
  const TradePreview({
    required this.pair,
    required this.baseAsset,
    required this.quoteAsset,
    required this.amount,
    required this.unitPrice,
    required this.subtotal,
    this.feeRate = 0.0,
    this.fee = 0.0,
    required this.total,
    this.estimatedSlippagePercent = 0.05,
    required this.walletAddress,
    required this.expiresAt,
    this.side = 'buy',
  });

  final String pair;
  final String baseAsset;
  final String quoteAsset;
  final double amount;
  final double unitPrice;
  final double subtotal;
  final double feeRate;
  final double fee;
  final double total;
  final double estimatedSlippagePercent;
  final String walletAddress;
  final DateTime expiresAt;
  final String side; // 'buy' | 'sell'

  bool get isBuy => side == 'buy';
  bool get isSell => side == 'sell';

  bool get isExpired => DateTime.now().isAfter(expiresAt);

  String get formattedAmount => '${amount.toStringAsFixed(2)} $baseAsset';

  String get formattedUnitPrice {
    final prefix = quoteAsset == 'USD' ? '\$ ' : quoteAsset == 'BRL' ? 'R\$ ' : '';
    final decimals = unitPrice < 10 ? 4 : 2;
    return '$prefix${unitPrice.toStringAsFixed(decimals)}';
  }

  String get formattedSubtotal {
    final prefix = quoteAsset == 'USD' ? '\$ ' : quoteAsset == 'BRL' ? 'R\$ ' : '';
    return '$prefix${subtotal.toStringAsFixed(2)}';
  }

  String get formattedFee {
    if (fee == 0) return 'Isento (Lab / Promoção)';
    final prefix = quoteAsset == 'USD' ? '\$ ' : quoteAsset == 'BRL' ? 'R\$ ' : '';
    return '$prefix${fee.toStringAsFixed(2)}';
  }

  String get formattedTotal {
    final prefix = quoteAsset == 'USD' ? '\$ ' : quoteAsset == 'BRL' ? 'R\$ ' : '';
    return '$prefix${total.toStringAsFixed(2)}';
  }

  @override
  List<Object?> get props => [
        pair,
        baseAsset,
        quoteAsset,
        amount,
        unitPrice,
        subtotal,
        feeRate,
        fee,
        total,
        estimatedSlippagePercent,
        walletAddress,
        expiresAt,
        side,
      ];
}

/// Resultado de execução da ordem de trade (Sprint 22 • T03/T05 & Sprint 23 • T04).
class TradeResult extends Equatable {
  const TradeResult({
    required this.txHash,
    required this.pair,
    required this.amount,
    required this.unitPrice,
    required this.totalPaid,
    required this.walletAddress,
    required this.timestamp,
    this.isSuccess = true,
    this.errorMessage,
    this.isMock = true,
    this.side = 'buy',
  });

  final String txHash;
  final String pair;
  final double amount;
  final double unitPrice;
  final double totalPaid;
  final String walletAddress;
  final DateTime timestamp;
  final bool isSuccess;
  final String? errorMessage;
  final bool isMock;
  final String side; // 'buy' | 'sell'

  bool get isBuy => side == 'buy';
  bool get isSell => side == 'sell';

  String get shortTxHash {
    if (txHash.length <= 14) return txHash;
    return '${txHash.substring(0, 8)}...${txHash.substring(txHash.length - 6)}';
  }

  String get formattedAmount => '${amount.toStringAsFixed(2)} ${pair.split('/').first}';

  String get formattedTotal => '\$ ${totalPaid.toStringAsFixed(2)}';

  @override
  List<Object?> get props => [
        txHash,
        pair,
        amount,
        unitPrice,
        totalPaid,
        walletAddress,
        timestamp,
        isSuccess,
        errorMessage,
        isMock,
        side,
      ];
}

/// Filtros para listagem de histórico de trades (Sprint 24 • T06).
enum TradeFilterType {
  all,
  buy,
  sell,
}

/// Modelo de negociação de mercado (Trade) retornada por GET /Marketplace/trades (Sprint 24 • T06).
class MarketplaceTrade extends Equatable {
  const MarketplaceTrade({
    required this.id,
    required this.type,
    required this.amount,
    required this.price,
    required this.time,
    this.pair = 'DTC/USD',
    this.notes,
    this.txHash,
    this.walletAddress,
  });

  final String id;
  final String type; // 'buy' | 'sell'
  final double amount;
  final double price;
  final DateTime time;
  final String pair;
  final String? notes;
  final String? txHash;
  final String? walletAddress;

  bool get isBuy => type.toLowerCase() == 'buy';
  bool get isSell => type.toLowerCase() == 'sell';

  double get total => amount * price;

  String get formattedAmount => '${amount.toStringAsFixed(2)} DTC';

  String get formattedPrice {
    final decimals = price < 10 ? 4 : 2;
    return '\$ ${price.toStringAsFixed(decimals)}';
  }

  String get formattedTotal => '\$ ${total.toStringAsFixed(2)}';

  String get formattedTime {
    final day = time.day.toString().padLeft(2, '0');
    final month = time.month.toString().padLeft(2, '0');
    final hour = time.hour.toString().padLeft(2, '0');
    final minute = time.minute.toString().padLeft(2, '0');
    return '$day/$month $hour:$minute';
  }

  String get shortId {
    if (id.length <= 12) return id;
    return '${id.substring(0, 6)}...${id.substring(id.length - 4)}';
  }

  factory MarketplaceTrade.fromJson(Map<String, dynamic> json) {
    final rawType = (json['type'] ?? json['side'] ?? 'buy').toString().toLowerCase();
    final type = rawType.contains('buy') ? 'buy' : 'sell';

    final amount = (json['amount'] is num)
        ? (json['amount'] as num).toDouble()
        : double.tryParse(json['amount']?.toString() ?? '0.0') ?? 0.0;

    final price = (json['price'] is num)
        ? (json['price'] as num).toDouble()
        : double.tryParse(json['price']?.toString() ?? '1.45') ?? 1.45;

    DateTime parsedTime;
    try {
      final rawTime = json['time'] ?? json['timestamp'];
      parsedTime = rawTime != null ? DateTime.parse(rawTime.toString()) : DateTime.now();
    } catch (_) {
      parsedTime = DateTime.now();
    }

    return MarketplaceTrade(
      id: (json['id'] ?? json['txId'] ?? json['txHash'] ?? 'tr_${parsedTime.millisecondsSinceEpoch}').toString(),
      type: type,
      amount: amount,
      price: price,
      time: parsedTime,
      pair: json['pair']?.toString() ?? 'DTC/USD',
      notes: json['notes']?.toString() ?? (type == 'buy' ? 'Marketplace Buy' : 'Marketplace Sell'),
      txHash: json['txHash']?.toString(),
      walletAddress: json['walletAddress']?.toString(),
    );
  }

  static List<MarketplaceTrade> mockTrades() {
    final now = DateTime.now();
    return [
      MarketplaceTrade(
        id: 'tr_10928301',
        type: 'buy',
        amount: 250.0,
        price: 1.4500,
        time: now.subtract(const Duration(minutes: 5)),
        pair: 'DTC/USD',
        notes: 'Marketplace Buy',
        txHash: '0xa1b2c3d4e5f67890a1b2c3d4e5f67890a1b2c3d4',
        walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
      ),
      MarketplaceTrade(
        id: 'tr_10928285',
        type: 'sell',
        amount: 100.0,
        price: 1.4480,
        time: now.subtract(const Duration(minutes: 18)),
        pair: 'DTC/USD',
        notes: 'Marketplace Sell',
        txHash: '0xb2c3d4e5f6a17890b2c3d4e5f6a17890b2c3d4e5',
        walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
      ),
      MarketplaceTrade(
        id: 'tr_10928120',
        type: 'buy',
        amount: 500.0,
        price: 1.4450,
        time: now.subtract(const Duration(hours: 1, minutes: 12)),
        pair: 'DTC/USD',
        notes: 'Marketplace Buy',
        txHash: '0xc3d4e5f6a1b27890c3d4e5f6a1b27890c3d4e5f6',
        walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
      ),
      MarketplaceTrade(
        id: 'tr_10927954',
        type: 'sell',
        amount: 75.0,
        price: 1.4410,
        time: now.subtract(const Duration(hours: 2, minutes: 45)),
        pair: 'DTC/USD',
        notes: 'Marketplace Sell',
        txHash: '0xd4e5f6a1b2c37890d4e5f6a1b2c37890d4e5f6a1',
        walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
      ),
      MarketplaceTrade(
        id: 'tr_10927402',
        type: 'buy',
        amount: 150.0,
        price: 1.4380,
        time: now.subtract(const Duration(hours: 4, minutes: 20)),
        pair: 'DTC/USD',
        notes: 'Marketplace Buy',
        txHash: '0xe5f6a1b2c3d47890e5f6a1b2c3d47890e5f6a1b2',
        walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
      ),
    ];
  }

  @override
  List<Object?> get props => [id, type, amount, price, time, pair, notes, txHash, walletAddress];
}
