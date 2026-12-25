import 'package:daichain_web/core/storage/local_notification_store.dart';
import 'package:daichain_web/data/repositories/notification_repository.dart';
import 'package:daichain_web/domain/notifications/app_notification.dart';
import 'package:daichain_web/features/notifications/notifications_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('NotificationsPage Widget Tests (Sprint 19 • D05)', () {
    late InMemoryNotificationStorage storage;
    late LocalNotificationStore store;
    late NotificationRepository repository;

    setUp(() {
      storage = InMemoryNotificationStorage();
      store = LocalNotificationStore(storage: storage, seedIfEmpty: false);
      repository = NotificationRepository(store: store);
    });

    Widget createTestWidget() {
      return ProviderScope(
        overrides: [
          notificationRepositoryProvider.overrideWithValue(repository),
          notificationStateProvider.overrideWith(
            (ref) => NotificationNotifier(repository: repository),
          ),
        ],
        child: const MaterialApp(
          home: NotificationsPage(),
        ),
      );
    }

    testWidgets('Exibe empty state amigável e gera notificação de teste (AC Sprint 19)',
        (tester) async {
      await tester.pumpWidget(createTestWidget());
      await tester.pumpAndSettle();

      // Inicialmente vazio
      expect(find.text('Central de Notificações'), findsOneWidget);
      expect(find.text('Nenhuma notificação por enquanto'), findsOneWidget);
      expect(find.byKey(const Key('create_test_notification_button')), findsOneWidget);

      // Clicar no botão de gerar notificação de teste
      await tester.tap(find.byKey(const Key('create_test_notification_button')));
      await tester.pumpAndSettle();

      // AC: Notificação local aparece no inbox!
      expect(find.text('Notificação Local de Teste'), findsOneWidget);
      expect(find.textContaining('Esta notificação foi criada no Inbox local'),
          findsOneWidget);
      expect(find.text('1 nova'), findsOneWidget);
    });

    testWidgets('Renderiza notificações, filtra por categoria e marca como lida no clique',
        (tester) async {
      final n1 = AppNotification(
        id: 'n-tx',
        title: 'Depósito de 250 DTC',
        message: 'Recebido de 0xAlice',
        timestamp: DateTime(2026, 10, 26, 12, 0),
        type: NotificationType.transfer,
        isRead: false,
      );
      final n2 = AppNotification(
        id: 'n-pay',
        title: 'Cobrança Liquidada',
        message: 'Sua solicitação de 50 DTC foi paga',
        timestamp: DateTime(2026, 10, 26, 11, 0),
        type: NotificationType.paymentRequest,
        isRead: true,
      );

      await store.add(n1);
      await store.add(n2);

      await tester.pumpWidget(createTestWidget());
      await tester.pumpAndSettle();

      // Ambos itens visíveis na aba 'Todas'
      expect(find.text('Depósito de 250 DTC'), findsOneWidget);
      expect(find.text('Cobrança Liquidada'), findsOneWidget);
      expect(find.text('1 nova'), findsOneWidget);

      // Filtrar por 'Transações'
      await tester.tap(find.byKey(const Key('filter_chip_transfers')));
      await tester.pumpAndSettle();

      expect(find.text('Depósito de 250 DTC'), findsOneWidget);
      expect(find.text('Cobrança Liquidada'), findsNothing);

      // Retornar para 'Todas'
      await tester.tap(find.byKey(const Key('filter_chip_all')));
      await tester.pumpAndSettle();

      // Clicar no card não lido para marcar como lida
      await tester.tap(find.byKey(const Key('notification_card_n-tx')));
      await tester.pumpAndSettle();

      // Unread count diminuiu para 0
      expect(find.text('1 nova'), findsNothing);
    });

    testWidgets('Exclui notificação individual ao clicar no botão fechar/delete',
        (tester) async {
      final n1 = AppNotification(
        id: 'n-del',
        title: 'Notificação Para Deletar',
        message: 'Teste de remoção',
        timestamp: DateTime.now(),
        isRead: false,
      );
      await store.add(n1);

      await tester.pumpWidget(createTestWidget());
      await tester.pumpAndSettle();

      expect(find.text('Notificação Para Deletar'), findsOneWidget);

      await tester.tap(find.byKey(const Key('delete_notification_n-del')));
      await tester.pumpAndSettle();

      expect(find.text('Notificação Para Deletar'), findsNothing);
      expect(find.text('Nenhuma notificação por enquanto'), findsOneWidget);
    });
  });
}
