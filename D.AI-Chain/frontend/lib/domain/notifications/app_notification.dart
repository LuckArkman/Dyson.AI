import 'package:equatable/equatable.dart';

/// Tipos de notificação suportados pela DAI Chain.
enum NotificationType {
  transfer,
  paymentRequest,
  network,
  security,
  general,
}

/// Extensão para obter metadados visuais de cada tipo de notificação.
extension NotificationTypeX on NotificationType {
  String get label {
    switch (this) {
      case NotificationType.transfer:
        return 'Transferência';
      case NotificationType.paymentRequest:
        return 'Cobrança';
      case NotificationType.network:
        return 'Rede & Nó';
      case NotificationType.security:
        return 'Segurança';
      case NotificationType.general:
        return 'Sistema';
    }
  }

  String get code => name;

  static NotificationType fromString(String? value) {
    if (value == null) return NotificationType.general;
    return NotificationType.values.firstWhere(
      (e) => e.name.toLowerCase() == value.toLowerCase(),
      orElse: () => NotificationType.general,
    );
  }
}

/// Entidade de notificação armazenada no Inbox local do cliente (D05).
class AppNotification extends Equatable {
  const AppNotification({
    required this.id,
    required this.title,
    required this.message,
    required this.timestamp,
    this.type = NotificationType.general,
    this.isRead = false,
    this.actionUrl,
    this.metadata,
  });

  final String id;
  final String title;
  final String message;
  final DateTime timestamp;
  final NotificationType type;
  final bool isRead;
  final String? actionUrl;
  final Map<String, dynamic>? metadata;

  AppNotification copyWith({
    String? id,
    String? title,
    String? message,
    DateTime? timestamp,
    NotificationType? type,
    bool? isRead,
    String? actionUrl,
    Map<String, dynamic>? metadata,
  }) {
    return AppNotification(
      id: id ?? this.id,
      title: title ?? this.title,
      message: message ?? this.message,
      timestamp: timestamp ?? this.timestamp,
      type: type ?? this.type,
      isRead: isRead ?? this.isRead,
      actionUrl: actionUrl ?? this.actionUrl,
      metadata: metadata ?? this.metadata,
    );
  }

  Map<String, dynamic> toJson() {
    return {
      'id': id,
      'title': title,
      'message': message,
      'timestamp': timestamp.toIso8601String(),
      'type': type.name,
      'isRead': isRead,
      if (actionUrl != null) 'actionUrl': actionUrl,
      if (metadata != null) 'metadata': metadata,
    };
  }

  factory AppNotification.fromJson(Map<String, dynamic> json) {
    return AppNotification(
      id: json['id'] as String? ?? 'notif-${DateTime.now().millisecondsSinceEpoch}',
      title: json['title'] as String? ?? 'Notificação',
      message: json['message'] as String? ?? '',
      timestamp: json['timestamp'] != null
          ? DateTime.tryParse(json['timestamp'] as String) ?? DateTime.now()
          : DateTime.now(),
      type: NotificationTypeX.fromString(json['type'] as String?),
      isRead: json['isRead'] as bool? ?? false,
      actionUrl: json['actionUrl'] as String?,
      metadata: json['metadata'] as Map<String, dynamic>?,
    );
  }

  /// Gera notificações de demonstração para ambiente de laboratório/inbox inicial.
  static List<AppNotification> labNotifications() {
    final now = DateTime.now();
    return [
      AppNotification(
        id: 'notif-1',
        title: 'Bem-vindo à DAI Chain Web',
        message: 'Sua carteira Web3 conectada à rede Aethos (Chain ID 0xAE7) está pronta para uso.',
        timestamp: now.subtract(const Duration(minutes: 5)),
        type: NotificationType.general,
        isRead: false,
        actionUrl: '/wallet',
      ),
      AppNotification(
        id: 'notif-2',
        title: 'Nó Orquestrador Sincronizado',
        message: 'O nó local alcançou a altura de bloco mais recente com latência de 14ms.',
        timestamp: now.subtract(const Duration(minutes: 42)),
        type: NotificationType.network,
        isRead: false,
        actionUrl: '/network',
      ),
      AppNotification(
        id: 'notif-3',
        title: 'Cotação DTC Atualizada',
        message: 'O token DTC valorizou +3.2% nas últimas 24 horas no par DTC/BRL.',
        timestamp: now.subtract(const Duration(hours: 3)),
        type: NotificationType.transfer,
        isRead: true,
        actionUrl: '/',
      ),
    ];
  }

  @override
  List<Object?> get props => [
        id,
        title,
        message,
        timestamp,
        type,
        isRead,
        actionUrl,
        metadata,
      ];
}
