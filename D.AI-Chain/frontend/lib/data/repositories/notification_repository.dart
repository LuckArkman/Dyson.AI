import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/storage/local_notification_store.dart';
import '../../domain/notifications/app_notification.dart';

/// Filtros suportados na Central de Notificações.
enum NotificationFilter {
  all,
  unread,
  transfers,
  payments,
  system,
}

extension NotificationFilterX on NotificationFilter {
  String get label {
    switch (this) {
      case NotificationFilter.all:
        return 'Todas';
      case NotificationFilter.unread:
        return 'Não lidas';
      case NotificationFilter.transfers:
        return 'Transações';
      case NotificationFilter.payments:
        return 'Cobranças';
      case NotificationFilter.system:
        return 'Sistema & Rede';
    }
  }
}

/// Estado imutável da Central de Notificações.
class NotificationState {
  const NotificationState({
    this.items = const [],
    this.filter = NotificationFilter.all,
    this.isLoading = false,
  });

  final List<AppNotification> items;
  final NotificationFilter filter;
  final bool isLoading;

  int get unreadCount => items.where((n) => !n.isRead).length;

  List<AppNotification> get filteredItems {
    switch (filter) {
      case NotificationFilter.all:
        return items;
      case NotificationFilter.unread:
        return items.where((n) => !n.isRead).toList();
      case NotificationFilter.transfers:
        return items.where((n) => n.type == NotificationType.transfer).toList();
      case NotificationFilter.payments:
        return items
            .where((n) => n.type == NotificationType.paymentRequest)
            .toList();
      case NotificationFilter.system:
        return items
            .where((n) =>
                n.type == NotificationType.network ||
                n.type == NotificationType.security ||
                n.type == NotificationType.general)
            .toList();
    }
  }

  NotificationState copyWith({
    List<AppNotification>? items,
    NotificationFilter? filter,
    bool? isLoading,
  }) {
    return NotificationState(
      items: items ?? this.items,
      filter: filter ?? this.filter,
      isLoading: isLoading ?? this.isLoading,
    );
  }
}

/// Repositório de Notificações Locais (D05).
class NotificationRepository {
  NotificationRepository({LocalNotificationStore? store})
      : _store = store ?? LocalNotificationStore();

  final LocalNotificationStore _store;

  LocalNotificationStore get store => _store;

  Future<List<AppNotification>> getNotifications() => _store.getAll();

  Future<void> addNotification(AppNotification notification) =>
      _store.add(notification);

  Future<void> markAsRead(String id) => _store.markAsRead(id);

  Future<void> markAllAsRead() => _store.markAllAsRead();

  Future<void> deleteNotification(String id) => _store.delete(id);

  Future<void> clearAll() => _store.clearAll();

  Future<int> getUnreadCount() => _store.getUnreadCount();

  static int _idCounter = 0;

  /// Cria e persiste notificação de transferência enviada.
  Future<AppNotification> notifyTransferSent({
    required String txHash,
    required String amount,
    required String recipient,
  }) async {
    final notification = AppNotification(
      id: 'tx-sent-${DateTime.now().microsecondsSinceEpoch}-${_idCounter++}',
      title: 'Transferência Enviada',
      message: 'Você enviou $amount DTC para $recipient.',
      timestamp: DateTime.now(),
      type: NotificationType.transfer,
      actionUrl: '/wallet/history',
      metadata: {'txHash': txHash, 'recipient': recipient, 'amount': amount},
    );
    await addNotification(notification);
    return notification;
  }

  /// Cria e persiste notificação de transferência recebida.
  Future<AppNotification> notifyTransferReceived({
    required String txHash,
    required String amount,
    required String sender,
  }) async {
    final notification = AppNotification(
      id: 'tx-recv-${DateTime.now().microsecondsSinceEpoch}-${_idCounter++}',
      title: 'Depósito Recebido',
      message: 'Você recebeu $amount DTC de $sender.',
      timestamp: DateTime.now(),
      type: NotificationType.transfer,
      actionUrl: '/wallet/history',
      metadata: {'txHash': txHash, 'sender': sender, 'amount': amount},
    );
    await addNotification(notification);
    return notification;
  }

  /// Cria e persiste notificação de cobrança criada ou paga.
  Future<AppNotification> notifyPaymentRequest({
    required String requestId,
    required String amount,
    required bool isPaid,
  }) async {
    final notification = AppNotification(
      id: 'pay-${DateTime.now().microsecondsSinceEpoch}-${_idCounter++}',
      title: isPaid ? 'Cobrança Liquidada' : 'Nova Cobrança Criada',
      message: isPaid
          ? 'Sua solicitação de $amount DTC foi paga com sucesso.'
          : 'Solicitação de $amount DTC disponível para pagamento.',
      timestamp: DateTime.now(),
      type: NotificationType.paymentRequest,
      actionUrl: '/wallet/payments',
      metadata: {'requestId': requestId, 'amount': amount, 'isPaid': isPaid},
    );
    await addNotification(notification);
    return notification;
  }

  /// Cria e persiste notificação de evento de rede/consenso.
  Future<AppNotification> notifyNetworkEvent({
    required String title,
    required String message,
    bool isError = false,
  }) async {
    final notification = AppNotification(
      id: 'net-${DateTime.now().microsecondsSinceEpoch}-${_idCounter++}',
      title: title,
      message: message,
      timestamp: DateTime.now(),
      type: NotificationType.network,
      actionUrl: '/network',
      metadata: {'isError': isError},
    );
    await addNotification(notification);
    return notification;
  }

  /// Cria e persiste notificação de ordem executada no marketplace (Sprint 22).
  Future<AppNotification> notifyTrade({
    required String pair,
    required String type,
    required double amount,
    required double price,
  }) async {
    final isBuy = type.toLowerCase() == 'buy';
    final actionName = isBuy ? 'Compra' : 'Venda';
    final notification = AppNotification(
      id: 'trade-${DateTime.now().microsecondsSinceEpoch}-${_idCounter++}',
      title: 'Ordem de $actionName Executada',
      message: 'Ordem de $actionName de ${amount.toStringAsFixed(2)} $pair por \$ ${(amount * price).toStringAsFixed(2)} confirmada no laboratório.',
      timestamp: DateTime.now(),
      type: NotificationType.transfer,
      actionUrl: '/wallet/history',
      metadata: {'pair': pair, 'type': type, 'amount': amount, 'price': price},
    );
    await addNotification(notification);
    return notification;
  }
}

/// Notificador Riverpod para a Central de Notificações.
class NotificationNotifier extends StateNotifier<NotificationState> {
  NotificationNotifier({required this._repository})
      : super(const NotificationState(isLoading: true)) {
    loadNotifications();
  }

  final NotificationRepository _repository;

  Future<void> loadNotifications() async {
    state = state.copyWith(isLoading: true);
    final items = await _repository.getNotifications();
    state = state.copyWith(items: items, isLoading: false);
  }

  void setFilter(NotificationFilter filter) {
    state = state.copyWith(filter: filter);
  }

  Future<void> addNotification(AppNotification notification) async {
    await _repository.addNotification(notification);
    await loadNotifications();
  }

  Future<void> markAsRead(String id) async {
    await _repository.markAsRead(id);
    await loadNotifications();
  }

  Future<void> markAllAsRead() async {
    await _repository.markAllAsRead();
    await loadNotifications();
  }

  Future<void> deleteNotification(String id) async {
    await _repository.deleteNotification(id);
    await loadNotifications();
  }

  Future<void> clearAll() async {
    await _repository.clearAll();
    await loadNotifications();
  }
}

final notificationRepositoryProvider = Provider<NotificationRepository>((ref) {
  return NotificationRepository();
});

final notificationStateProvider =
    StateNotifierProvider<NotificationNotifier, NotificationState>((ref) {
  final repo = ref.watch(notificationRepositoryProvider);
  return NotificationNotifier(repository: repo);
});

final unreadNotificationCountProvider = Provider<int>((ref) {
  final notifState = ref.watch(notificationStateProvider);
  return notifState.unreadCount;
});
