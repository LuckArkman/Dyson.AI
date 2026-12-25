import 'package:daichain_web/domain/notifications/app_notification.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('AppNotification Domain Tests (Sprint 19 • D05)', () {
    test('Serialização e Deserialização JSON preserva todos os campos', () {
      final now = DateTime(2026, 10, 26, 13, 0);
      final notification = AppNotification(
        id: 'notif-123',
        title: 'Transferência Recebida',
        message: 'Você recebeu 150.0 DTC de 0x71C634...',
        timestamp: now,
        type: NotificationType.transfer,
        isRead: false,
        actionUrl: '/wallet/history',
        metadata: {'amount': '150.0', 'txHash': '0xabc123'},
      );

      final json = notification.toJson();
      expect(json['id'], 'notif-123');
      expect(json['title'], 'Transferência Recebida');
      expect(json['message'], contains('150.0 DTC'));
      expect(json['type'], 'transfer');
      expect(json['isRead'], isFalse);
      expect(json['actionUrl'], '/wallet/history');
      expect(json['metadata'], isNotNull);

      final fromJson = AppNotification.fromJson(json);
      expect(fromJson.id, notification.id);
      expect(fromJson.title, notification.title);
      expect(fromJson.message, notification.message);
      expect(fromJson.timestamp, notification.timestamp);
      expect(fromJson.type, NotificationType.transfer);
      expect(fromJson.isRead, isFalse);
      expect(fromJson.actionUrl, '/wallet/history');
      expect(fromJson.metadata?['amount'], '150.0');
    });

    test('NotificationTypeX mapeia corretamente rótulos e fallback para geral', () {
      expect(NotificationType.transfer.label, 'Transferência');
      expect(NotificationType.paymentRequest.label, 'Cobrança');
      expect(NotificationType.network.label, 'Rede & Nó');
      expect(NotificationType.security.label, 'Segurança');
      expect(NotificationType.general.label, 'Sistema');

      expect(NotificationTypeX.fromString('transfer'), NotificationType.transfer);
      expect(NotificationTypeX.fromString('PAYMENTREQUEST'), NotificationType.paymentRequest);
      expect(NotificationTypeX.fromString('unknown_type'), NotificationType.general);
      expect(NotificationTypeX.fromString(null), NotificationType.general);
    });

    test('copyWith altera apenas os campos especificados', () {
      final original = AppNotification(
        id: 'notif-1',
        title: 'Alerta',
        message: 'Mensagem',
        timestamp: DateTime(2026, 1, 1),
        type: NotificationType.network,
        isRead: false,
      );

      final updated = original.copyWith(isRead: true, title: 'Alerta Lido');
      expect(updated.id, original.id);
      expect(updated.title, 'Alerta Lido');
      expect(updated.isRead, isTrue);
      expect(updated.type, NotificationType.network);
    });

    test('labNotifications gera lista não vazia com itens não lidos e lidos', () {
      final labs = AppNotification.labNotifications();
      expect(labs.length, greaterThanOrEqualTo(2));
      expect(labs.any((n) => !n.isRead), isTrue);
      expect(labs.any((n) => n.actionUrl != null), isTrue);
    });
  });
}
