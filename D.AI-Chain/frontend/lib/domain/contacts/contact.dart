import 'package:equatable/equatable.dart';

import '../wallet/transfer_models.dart';

/// Entidade de domínio para Contatos / Address Book (C01 • Sprint 30).
class Contact extends Equatable {
  const Contact({
    required this.id,
    required this.name,
    required this.address,
    this.notes,
    this.favorite = false,
    DateTime? createdAt,
    DateTime? updatedAt,
  })  : createdAt = createdAt ?? const _DefaultDateTime(),
        updatedAt = updatedAt ?? const _DefaultDateTime();

  final String id;
  final String name;
  final String address;
  final String? notes;
  final bool favorite;
  final DateTime createdAt;
  final DateTime updatedAt;

  /// Retorna o endereço abreviado no formato `0x1234...5678`.
  String get shortAddress {
    if (address.length <= 12) return address;
    return '${address.substring(0, 6)}...${address.substring(address.length - 4)}';
  }

  /// Valida se o contato possui os campos essenciais corretos.
  bool get isValid {
    final hasValidName = name.trim().isNotEmpty;
    final hasValidAddress = isValidEvmAddress(address);
    return hasValidName && hasValidAddress;
  }

  Contact copyWith({
    String? id,
    String? name,
    String? address,
    String? notes,
    bool? favorite,
    DateTime? createdAt,
    DateTime? updatedAt,
  }) {
    return Contact(
      id: id ?? this.id,
      name: name ?? this.name,
      address: address ?? this.address,
      notes: notes ?? this.notes,
      favorite: favorite ?? this.favorite,
      createdAt: createdAt ?? this.createdAt,
      updatedAt: updatedAt ?? this.updatedAt,
    );
  }

  Map<String, dynamic> toJson() {
    return {
      'id': id,
      'name': name,
      'address': address,
      'notes': notes,
      'favorite': favorite,
      'createdAt': createdAt.toIso8601String(),
      'updatedAt': updatedAt.toIso8601String(),
    };
  }

  factory Contact.fromJson(Map<String, dynamic> json) {
    return Contact(
      id: json['id'] as String,
      name: json['name'] as String,
      address: json['address'] as String,
      notes: json['notes'] as String?,
      favorite: (json['favorite'] as bool?) ?? false,
      createdAt: json['createdAt'] != null
          ? DateTime.tryParse(json['createdAt'] as String)
          : null,
      updatedAt: json['updatedAt'] != null
          ? DateTime.tryParse(json['updatedAt'] as String)
          : null,
    );
  }

  /// Sementes padrão institucionais da DAI Chain para ambiente web e demonstração.
  static List<Contact> defaultSeeds() {
    final now = DateTime.now();
    return [
      Contact(
        id: 'seed-treasury-01',
        name: 'Tesouraria DAI Chain',
        address: '0x1111111111111111111111111111111111111111',
        notes: 'Reserva institucional de liquidez e recompensas',
        favorite: true,
        createdAt: now.subtract(const Duration(days: 30)),
        updatedAt: now.subtract(const Duration(days: 30)),
      ),
      Contact(
        id: 'seed-validator-alfa',
        name: 'Nó Validador Alfa',
        address: '0x2222222222222222222222222222222222222222',
        notes: 'Pool de consenso e custódia de garantias PoA',
        favorite: true,
        createdAt: now.subtract(const Duration(days: 15)),
        updatedAt: now.subtract(const Duration(days: 15)),
      ),
      Contact(
        id: 'seed-support-aethos',
        name: 'Suporte Oficial Aethos',
        address: '0x3333333333333333333333333333333333333333',
        notes: 'Endereço de escrow para resolução de disputas',
        favorite: false,
        createdAt: now.subtract(const Duration(days: 5)),
        updatedAt: now.subtract(const Duration(days: 5)),
      ),
    ];
  }

  @override
  List<Object?> get props => [id, name, address, notes, favorite];
}

class _DefaultDateTime implements DateTime {
  const _DefaultDateTime();

  DateTime get _now => DateTime.fromMillisecondsSinceEpoch(1700000000000);

  @override
  bool isAfter(DateTime other) => _now.isAfter(other);
  @override
  bool isBefore(DateTime other) => _now.isBefore(other);
  @override
  bool isAtSameMomentAs(DateTime other) => _now.isAtSameMomentAs(other);
  @override
  int compareTo(DateTime other) => _now.compareTo(other);
  @override
  DateTime add(Duration duration) => _now.add(duration);
  @override
  DateTime subtract(Duration duration) => _now.subtract(duration);
  @override
  Duration difference(DateTime other) => _now.difference(other);
  @override
  DateTime toLocal() => _now.toLocal();
  @override
  DateTime toUtc() => _now.toUtc();
  @override
  String toIso8601String() => _now.toIso8601String();
  @override
  int get year => _now.year;
  @override
  int get month => _now.month;
  @override
  int get day => _now.day;
  @override
  int get hour => _now.hour;
  @override
  int get minute => _now.minute;
  @override
  int get second => _now.second;
  @override
  int get millisecond => _now.millisecond;
  @override
  int get microsecond => _now.microsecond;
  @override
  int get weekday => _now.weekday;
  @override
  bool get isUtc => _now.isUtc;
  @override
  int get millisecondsSinceEpoch => _now.millisecondsSinceEpoch;
  @override
  int get microsecondsSinceEpoch => _now.microsecondsSinceEpoch;
  @override
  String get timeZoneName => _now.timeZoneName;
  @override
  Duration get timeZoneOffset => _now.timeZoneOffset;
}
