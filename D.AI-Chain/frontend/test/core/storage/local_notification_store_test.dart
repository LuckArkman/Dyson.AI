import 'package:daichain_web/core/storage/local_notification_store.dart';
import 'package:daichain_web/domain/notifications/app_notification.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('LocalNotificationStore Unit Tests (Sprint 19 • D05)', () {
    late InMemoryNotificationStorage storage;
    late LocalNotificationStore store;

    setUp(() {
      storage = InMemoryNotificationStorage();
      store = LocalNotificationStore(storage: storage, seedIfEmpty: false);
    });

    test('Armazenamento inicia vazio quando seedIfEmpty é falso', () async {
      final items = await store.getAll();
      expect(items, isEmpty);
      expect(await store.getUnreadCount(), 0);
    });

    test('Armazenamento semeia com dados lab quando seedIfEmpty é verdadeiro', () async {
      final seededStore = LocalNotificationStore(
        storage: InMemoryNotificationStorage(),
        seedIfEmpty: true,
      );
      final items = await seededStore.getAll();
      expect(items, isNotEmpty);
      expect(await seededStore.getUnreadCount(), greaterThan(0));
    });

    test('CRUD local completo (add, markAsRead, markAllAsRead, delete, clearAll)', () async {
      final n1 = AppNotification(
        id: 'n-1',
        title: 'Notificação 1',
        message: 'Corpo 1',
        timestamp: DateTime(2026, 10, 26, 10, 0),
        isRead: false,
      );
      final n2 = AppNotification(
        id: 'n-2',
        title: 'Notificação 2',
        message: 'Corpo 2',
        timestamp: DateTime(2026, 10, 26, 11, 0),
        isRead: false,
      );

      // 1. Inserir itens
      await store.add(n1);
      await store.add(n2);

      var items = await store.getAll();
      expect(items.length, 2);
      // Ordenado do mais recente para o mais antigo: n2 deve vir primeiro
      expect(items.first.id, 'n-2');
      expect(await store.getUnreadCount(), 2);

      // 2. Marcar n-1 como lida
      await store.markAsRead('n-1');
      items = await store.getAll();
      expect(items.firstWhere((x) => x.id == 'n-1').isRead, isTrue);
      expect(items.firstWhere((x) => x.id == 'n-2').isRead, isFalse);
      expect(await store.getUnreadCount(), 1);

      // 3. Marcar todas como lidas
      await store.markAllAsRead();
      items = await store.getAll();
      expect(items.every((x) => x.isRead), isTrue);
      expect(await store.getUnreadCount(), 0);

      // 4. Deletar item específico
      await store.delete('n-1');
      items = await store.getAll();
      expect(items.length, 1);
      expect(items.first.id, 'n-2');

      // 5. Limpar tudo
      await store.clearAll();
      items = await store.getAll();
      expect(items, isEmpty);
    });

    test('serializeList e deserializeList recuperam estrutura idêntica', () {
      final list = [
        AppNotification(
          id: 'test-1',
          title: 'Titulo Teste',
          message: 'Mensagem Teste',
          timestamp: DateTime(2026, 10, 26, 12, 0),
          type: NotificationType.transfer,
          isRead: false,
        ),
      ];

      final jsonString = LocalNotificationStore.serializeList(list);
      expect(jsonString, isNotEmpty);

      final deserialized = LocalNotificationStore.deserializeList(jsonString);
      expect(deserialized.length, 1);
      expect(deserialized.first.id, 'test-1');
      expect(deserialized.first.type, NotificationType.transfer);

      // Input inválido retorna lista vazia de forma segura
      expect(LocalNotificationStore.deserializeList(''), isEmpty);
      expect(LocalNotificationStore.deserializeList('{invalid json}'), isEmpty);
    });
  });
}
