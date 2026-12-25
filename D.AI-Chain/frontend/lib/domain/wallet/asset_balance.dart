import 'package:equatable/equatable.dart';
import '../../core/money/amount_cents.dart';

/// Saldo de um ativo específico (token nativo ou ERC-20 / stablecoin) no portfólio (W03).
///
/// [availableCents] desconta as transações pendentes de saída ([committedOutgoingCents]),
/// prevenindo double-spend visual antes da confirmação on-chain.
class AssetBalance extends Equatable {
  const AssetBalance({
    required this.symbol,
    required this.name,
    required this.baseCents,
    this.committedOutgoingCents = 0,
    this.pendingIncomingCents = 0,
    this.decimals = 2,
    this.icon,
    this.isNative = false,
  });

  final String symbol;
  final String name;
  final int baseCents;
  final int committedOutgoingCents;
  final int pendingIncomingCents;
  final int decimals;
  final String? icon;
  final bool isNative;

  /// Saldo efetivamente disponível para novas transferências: max(0, base - committed).
  int get availableCents {
    final v = baseCents - committedOutgoingCents;
    return v < 0 ? 0 : v;
  }

  String get availableDisplay => AmountCents.formatFromCents(availableCents);
  String get baseDisplay => AmountCents.formatFromCents(baseCents);
  String get committedDisplay => AmountCents.formatFromCents(committedOutgoingCents);
  String get pendingIncomingDisplay => AmountCents.formatFromCents(pendingIncomingCents);

  bool get hasCommitted => committedOutgoingCents > 0;
  bool get hasPendingIncoming => pendingIncomingCents > 0;
  bool get isEmpty => baseCents == 0 && committedOutgoingCents == 0 && pendingIncomingCents == 0;

  AssetBalance copyWith({
    String? symbol,
    String? name,
    int? baseCents,
    int? committedOutgoingCents,
    int? pendingIncomingCents,
    int? decimals,
    String? icon,
    bool? isNative,
  }) {
    return AssetBalance(
      symbol: symbol ?? this.symbol,
      name: name ?? this.name,
      baseCents: baseCents ?? this.baseCents,
      committedOutgoingCents: committedOutgoingCents ?? this.committedOutgoingCents,
      pendingIncomingCents: pendingIncomingCents ?? this.pendingIncomingCents,
      decimals: decimals ?? this.decimals,
      icon: icon ?? this.icon,
      isNative: isNative ?? this.isNative,
    );
  }

  @override
  List<Object?> get props => [
        symbol,
        name,
        baseCents,
        committedOutgoingCents,
        pendingIncomingCents,
        decimals,
        icon,
        isNative,
      ];
}
