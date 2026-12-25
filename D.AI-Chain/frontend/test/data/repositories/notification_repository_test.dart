import 'package:daichain_web/core/storage/local_notification_store.dart';
import 'package:daichain_web/data/repositories/notification_repository.dart';
import 'package:daichain_web/domain/notifications/app_notification.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('NotificationRepository & Notifier Tests (Sprint 19 • D05)', () {
    late InMemoryNotificationStorage storage;
    late LocalNotificationStore store;
    late NotificationRepository repository;

    setUp(() {
      storage = InMemoryNotificationStorage();
      store = LocalNotificationStore(storage: storage, seedIfEmpty: false);
      repository = NotificationRepository(store: store);
    });

    test('Helpers de disparo geram notificações tipadas no storage', () async {
      // 1. Transferência enviada
      final sent = await repository.notifyTransferSent(
        txHash: '0x111',
        amount: '50.0',
        recipient: '0xBob',
      );
      expect(sent.type, NotificationType.transfer);
      expect(sent.message, contains('50.0 DTC'));

      // 2. Depósito recebido
      final recv = await repository.notifyTransferReceived(
        txHash: '0x222',
        amount: '100.0',
        sender: '0xAlice',
      );
      expect(recv.type, NotificationType.transfer);
      expect(recv.message, contains('100.0 DTC'));

      // 3. Cobrança criada
      final payReq = await repository.notifyPaymentRequest(
        requestId: 'req-99',
        amount: '25.0',
        isPaid: false,
      );
      expect(payReq.type, NotificationType.paymentRequest);

      // 4. Cobrança liquidada
      final payPaid = await repository.notifyPaymentRequest(
        requestId: 'req-99',
        amount: '25.0',
        isPaid: true,
      );
      expect(payPaid.title, contains('Liquidada'));

      // 5. Alerta de rede
      final net = await repository.notifyNetworkEvent(
        title: 'Nó Online',
        message: 'Consenso Akka.NET ativo',
      );
      expect(net.type, NotificationType.network);

      final all = await repository.getNotifications();
      expect(all.length, 5);
      expect(await repository.getUnreadCount(), 5);
    });

    test('NotificationNotifier carrega, filtra por categoria e altera leituras', () async {
      final n1 = AppNotification(
        id: 'n1',
        title: 'Transfer',
        message: 'Tx',
        timestamp: DateTime(2026, 10, 26, 10, 0),
        type: NotificationType.transfer,
        isRead: false,
      );
      final n2 = AppNotification(
        id: 'n2',
        title: 'Payment',
        message: 'Pay',
        timestamp: DateTime(2026, 10, 26, 10, 5),
        type: NotificationType.paymentRequest,
        isRead: true,
      );
      final n3 = AppNotification(
        id: 'n3',
        title: 'Network',
        message: 'Node',
        timestamp: DateTime(2026, 10, 26, 10, 10),
        type: NotificationType.network,
        isRead: false,
      );

      await store.add(n1);
      await store.add(n2);
      await store.add(n3);

      final notifier = NotificationNotifier(repository: repository);
      await notifier.loadNotifications();

      expect(notifier.state.items.length, 3);
      expect(notifier.state.unreadCount, 2);

      // Filtro Não Lidas
      notifier.setFilter(NotificationFilter.unread);
      expect(notifier.state.filteredItems.length, 2);

      // Filtro Transações
      notifier.setFilter(NotificationFilter.transfers);
      expect(notifier.state.filteredItems.length, 1);
      expect(notifier.state.filteredItems.first.id, 'n1');

      // Filtro Cobranças
      notifier.setFilter(NotificationFilter.payments);
      expect(notifier.state.filteredItems.length, 1);
      expect(notifier.state.filteredItems.first.id, 'n2');

      // Filtro Sistema
      notifier.setFilter(NotificationFilter.system);
      expect(notifier.state.filteredItems.length, 1);
      expect(notifier.state.filteredItems.first.id, 'n3');

      // Marcar todas como lidas
      await notifier.markAllAsRead();
      expect(notifier.state.unreadCount, 0);

      // Excluir item
      await notifier.deleteNotification('n3');
      expect(notifier.state.items.length, 2);

      // Limpar tudo
      await notifier.clearAll();
      expect(notifier.state.items, isEmpty);
    });
  });
}
