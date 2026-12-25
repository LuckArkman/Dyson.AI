import 'package:equatable/equatable.dart';

/// Modelo de domínio para Solicitações de Cobrança / Pagamento (Sprint 16 • W10).
class PaymentRequestModel extends Equatable {
  const PaymentRequestModel({
    required this.id,
    required this.payeeAddress,
    this.payerAddress,
    required this.amount,
    this.currency = 'DTC',
    this.memo,
    this.status = 'pending',
    required this.createdAt,
    this.updatedAt,
  });

  final String id;
  final String payeeAddress;
  final String? payerAddress;
  final double amount;
  final String currency;
  final String? memo;
  final String status;
  final DateTime createdAt;
  final DateTime? updatedAt;

  bool get isPending => status.toLowerCase() == 'pending';
  bool get isCompleted => status.toLowerCase() == 'completed';
  bool get isCancelled =>
      status.toLowerCase() == 'cancelled' || status.toLowerCase() == 'canceled';

  String get statusLabel => switch (status.toLowerCase()) {
        'pending' => 'Pendente',
        'completed' => 'Concluído',
        'cancelled' || 'canceled' => 'Cancelado',
        _ => status,
      };

  String get truncatedPayee {
    if (payeeAddress.length <= 14) return payeeAddress;
    return '${payeeAddress.substring(0, 6)}...${payeeAddress.substring(payeeAddress.length - 4)}';
  }

  String get formattedAmount {
    final cents = (amount * 100).roundToDouble();
    final isTwoDecimals = (amount * 100 - cents).abs() < 0.0001;
    return '${amount.toStringAsFixed(isTwoDecimals ? 2 : 4)} $currency';
  }

  String get webPath => '/pay/r/$id';

  String get deepLinkUri =>
      'daichain://pay?id=$id&amount=$amount&to=$payeeAddress${memo != null && memo!.isNotEmpty ? '&memo=${Uri.encodeComponent(memo!)}' : ''}';

  String shareUrl([String baseUrl = 'https://app.daichain.dyson.ai']) {
    final clean = baseUrl.endsWith('/')
        ? baseUrl.substring(0, baseUrl.length - 1)
        : baseUrl;
    return '$clean$webPath';
  }

  factory PaymentRequestModel.fromMap(Map<String, dynamic> map) {
    return PaymentRequestModel(
      id: map['id']?.toString() ?? '',
      payeeAddress: map['payeeAddress']?.toString() ?? '',
      payerAddress: map['payerAddress']?.toString(),
      amount: (map['amount'] is num)
          ? (map['amount'] as num).toDouble()
          : double.tryParse(map['amount']?.toString() ?? '0') ?? 0.0,
      currency: map['currency']?.toString() ?? 'DTC',
      memo: map['memo']?.toString(),
      status: map['status']?.toString() ?? 'pending',
      createdAt: map['createdAt'] != null
          ? DateTime.tryParse(map['createdAt'].toString()) ?? DateTime.now()
          : DateTime.now(),
      updatedAt: map['updatedAt'] != null
          ? DateTime.tryParse(map['updatedAt'].toString())
          : null,
    );
  }

  Map<String, dynamic> toMap() => {
        'id': id,
        'payeeAddress': payeeAddress,
        'payerAddress': payerAddress,
        'amount': amount,
        'currency': currency,
        'memo': memo,
        'status': status,
        'createdAt': createdAt.toIso8601String(),
        'updatedAt': updatedAt?.toIso8601String(),
      };

  PaymentRequestModel copyWith({
    String? id,
    String? payeeAddress,
    String? payerAddress,
    double? amount,
    String? currency,
    String? memo,
    String? status,
    DateTime? createdAt,
    DateTime? updatedAt,
  }) {
    return PaymentRequestModel(
      id: id ?? this.id,
      payeeAddress: payeeAddress ?? this.payeeAddress,
      payerAddress: payerAddress ?? this.payerAddress,
      amount: amount ?? this.amount,
      currency: currency ?? this.currency,
      memo: memo ?? this.memo,
      status: status ?? this.status,
      createdAt: createdAt ?? this.createdAt,
      updatedAt: updatedAt ?? this.updatedAt,
    );
  }

  @override
  List<Object?> get props =>
      [id, payeeAddress, payerAddress, amount, currency, memo, status];
}

/// Modelo de domínio para Chave de Pagamento de uso único (Sprint 16 • W11).
class PaymentKeyModel extends Equatable {
  const PaymentKeyModel({
    required this.id,
    required this.key,
    this.label,
    required this.destinationAddress,
    this.maxAmount,
    this.redeemed = false,
    required this.createdAt,
    this.redeemedAt,
  });

  final String id;
  final String key;
  final String? label;
  final String destinationAddress;
  final double? maxAmount;
  final bool redeemed;
  final DateTime createdAt;
  final DateTime? redeemedAt;

  String get truncatedKey {
    if (key.length <= 12) return key;
    return '${key.substring(0, 6)}...${key.substring(key.length - 4)}';
  }

  String get truncatedDestination {
    if (destinationAddress.length <= 14) return destinationAddress;
    return '${destinationAddress.substring(0, 6)}...${destinationAddress.substring(destinationAddress.length - 4)}';
  }

  factory PaymentKeyModel.fromMap(Map<String, dynamic> map) {
    return PaymentKeyModel(
      id: map['id']?.toString() ?? '',
      key: map['key']?.toString() ?? '',
      label: map['label']?.toString(),
      destinationAddress: map['destinationAddress']?.toString() ?? '',
      maxAmount: (map['maxAmount'] is num)
          ? (map['maxAmount'] as num).toDouble()
          : (map['maxAmount'] != null
              ? double.tryParse(map['maxAmount'].toString())
              : null),
      redeemed: map['redeemed'] == true,
      createdAt: map['createdAt'] != null
          ? DateTime.tryParse(map['createdAt'].toString()) ?? DateTime.now()
          : DateTime.now(),
      redeemedAt: map['redeemedAt'] != null
          ? DateTime.tryParse(map['redeemedAt'].toString())
          : null,
    );
  }

  @override
  List<Object?> get props =>
      [id, key, label, destinationAddress, maxAmount, redeemed];
}

/// Resolução pública de Payment Key (Sprint 16 • W11 • AllowAnonymous).
class PaymentKeyResolution extends Equatable {
  const PaymentKeyResolution({
    required this.id,
    required this.destinationAddress,
    this.maxAmount,
    this.redeemed = false,
    this.redeemedAt,
    this.label,
  });

  final String id;
  final String destinationAddress;
  final double? maxAmount;
  final bool redeemed;
  final DateTime? redeemedAt;
  final String? label;

  String get truncatedDestination {
    if (destinationAddress.length <= 14) return destinationAddress;
    return '${destinationAddress.substring(0, 6)}...${destinationAddress.substring(destinationAddress.length - 4)}';
  }

  factory PaymentKeyResolution.fromMap(Map<String, dynamic> map) {
    return PaymentKeyResolution(
      id: map['id']?.toString() ?? '',
      destinationAddress: map['destinationAddress']?.toString() ?? '',
      maxAmount: (map['maxAmount'] is num)
          ? (map['maxAmount'] as num).toDouble()
          : (map['maxAmount'] != null
              ? double.tryParse(map['maxAmount'].toString())
              : null),
      redeemed: map['redeemed'] == true,
      redeemedAt: map['redeemedAt'] != null
          ? DateTime.tryParse(map['redeemedAt'].toString())
          : null,
      label: map['label']?.toString(),
    );
  }

  @override
  List<Object?> get props =>
      [id, destinationAddress, maxAmount, redeemed, label];
}
