import 'package:equatable/equatable.dart';
import 'package:intl/intl.dart';

import '../../core/money/amount_cents.dart';
import 'transaction_status.dart';

/// Direção da transferência em relação à carteira consultada.
enum PaymentDirection {
  /// Valor recebido nesta carteira (+ crédito)
  incoming,

  /// Valor enviado a partir desta carteira (- débito)
  outgoing,
}

/// Modelo imutável de transação de carteira (W08 • Sprint 15).
class WalletTransaction extends Equatable {
  const WalletTransaction({
    required this.id,
    required this.txHash,
    required this.fromAddress,
    required this.toAddress,
    required this.amountCents,
    this.symbol = 'DTC',
    this.status = TransactionStatus.settled,
    required this.createdAt,
    this.direction = PaymentDirection.outgoing,
    this.notes,
  });

  final String id;
  final String txHash;
  final String fromAddress;
  final String toAddress;
  final int amountCents;
  final String symbol;
  final TransactionStatus status;
  final DateTime createdAt;
  final PaymentDirection direction;
  final String? notes;

  bool get isIncoming => direction == PaymentDirection.incoming;

  /// Exibe o valor com sinal direcional explícito (ex: `+ DTC 150,00` ou `- DTC 150,00`).
  String get amountDisplay {
    final formatted = AmountCents.formatFromCents(amountCents, symbol: symbol);
    final sign = isIncoming ? '+' : '-';
    return '$sign $formatted';
  }

  /// Exibe o valor absoluto limpo com o símbolo do token.
  String get amountPlain => AmountCents.formatFromCents(amountCents, symbol: symbol);

  /// Retorna o hash truncado para exibição compacta (ex: `0x7b8c...a7b8`).
  String get truncatedHash {
    if (txHash.length <= 16) return txHash;
    return '${txHash.substring(0, 6)}...${txHash.substring(txHash.length - 4)}';
  }

  /// Retorna o endereço de origem truncado.
  String get truncatedFrom {
    if (fromAddress.length <= 12) return fromAddress;
    return '${fromAddress.substring(0, 6)}...${fromAddress.substring(fromAddress.length - 4)}';
  }

  /// Retorna o endereço de destino truncado.
  String get truncatedTo {
    if (toAddress.length <= 12) return toAddress;
    return '${toAddress.substring(0, 6)}...${toAddress.substring(toAddress.length - 4)}';
  }

  /// Data e hora formatada em padrão legível pt-BR (`dd/MM/yyyy HH:mm`).
  String get formattedDate {
    return DateFormat('dd/MM/yyyy HH:mm').format(createdAt.toLocal());
  }

  /// URL de placeholder para consulta no Block Explorer da DAI Chain.
  String get explorerUrl {
    final cleanHash = txHash.isEmpty ? id : txHash;
    return 'https://explorer.daichain.dyson.ai/tx/$cleanHash';
  }

  @override
  List<Object?> get props => [
        id,
        txHash,
        fromAddress,
        toAddress,
        amountCents,
        symbol,
        status,
        createdAt,
        direction,
        notes,
      ];
}
