import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:go_router/go_router.dart';

import 'package:daichain_web/core/storage/local_contact_store.dart';
import 'package:daichain_web/data/repositories/contacts_repository.dart';
import 'package:daichain_web/domain/contacts/contact.dart';
import 'package:daichain_web/features/contacts/contacts_page.dart';
import 'package:daichain_web/features/contacts/widgets/contact_form_dialog.dart';

void main() {
  group('ContactsPage Widget Tests (Sprint 30 • C01)', () {
    late LocalContactStore store;
    late ContactsRepository repository;

    setUp(() {
      store = LocalContactStore(
        storage: InMemoryContactStorage([
          const Contact(
            id: 'c-01',
            name: 'Tesouraria DAI Chain',
            address: '0x1111111111111111111111111111111111111111',
            notes: 'Reserva institucional',
            favorite: true,
          ),
          const Contact(
            id: 'c-02',
            name: 'Bob Nakamoto',
            address: '0x2222222222222222222222222222222222222222',
            notes: 'Amigo pessoal',
            favorite: false,
          ),
        ]),
        seedIfEmpty: false,
      );
      repository = ContactsRepository(store: store);
    });

    Widget createContactsApp({void Function(String)? onSendNavigate}) {
      final router = GoRouter(
        initialLocation: '/contacts',
        routes: [
          GoRoute(
            path: '/contacts',
            builder: (context, state) => const ContactsPage(),
          ),
          GoRoute(
            path: '/wallet/send',
            builder: (context, state) {
              final to = state.uri.queryParameters['to'];
              onSendNavigate?.call(to ?? '');
              return Scaffold(body: Text('Send Page Target: $to'));
            },
          ),
          GoRoute(
            path: '/wallet',
            builder: (context, state) => const Scaffold(body: Text('Wallet Page')),
          ),
        ],
      );

      return ProviderScope(
        overrides: [
          localContactStoreProvider.overrideWithValue(store),
          contactsRepositoryProvider.overrideWithValue(repository),
        ],
        child: MaterialApp.router(
          routerConfig: router,
        ),
      );
    }

    testWidgets('Renderiza lista de contatos com estatísticas e cards', (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(createContactsApp());
      await tester.pumpAndSettle();

      expect(find.text('Catálogo de Contatos (Address Book)'), findsOneWidget);
      expect(find.text('Tesouraria DAI Chain'), findsOneWidget);
      expect(find.text('Bob Nakamoto'), findsOneWidget);
      expect(find.text('Total'), findsOneWidget);
      expect(find.text('Favoritos'), findsOneWidget);
    });

    testWidgets('Filtra contatos pela barra de busca', (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(createContactsApp());
      await tester.pumpAndSettle();

      final searchInput = find.byKey(const Key('contacts_search_input'));
      expect(searchInput, findsOneWidget);

      await tester.enterText(searchInput, 'Bob');
      await tester.pumpAndSettle();

      expect(find.text('Bob Nakamoto'), findsOneWidget);
      expect(find.text('Tesouraria DAI Chain'), findsNothing);

      // Limpar busca
      await tester.enterText(searchInput, '');
      await tester.pumpAndSettle();

      expect(find.text('Tesouraria DAI Chain'), findsOneWidget);
      expect(find.text('Bob Nakamoto'), findsOneWidget);
    });

    testWidgets('Filtro por Apenas Favoritos oculta contatos não-favoritos', (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(createContactsApp());
      await tester.pumpAndSettle();

      final favFilter = find.byKey(const Key('filter_favorites_chip'));
      expect(favFilter, findsOneWidget);

      await tester.tap(favFilter);
      await tester.pumpAndSettle();

      expect(find.text('Tesouraria DAI Chain'), findsOneWidget);
      expect(find.text('Bob Nakamoto'), findsNothing);
    });

    testWidgets('Cria novo contato através do modal ContactFormDialog', (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(createContactsApp());
      await tester.pumpAndSettle();

      final addBtn = find.byKey(const Key('add_contact_button'));
      expect(addBtn, findsOneWidget);
      await tester.tap(addBtn);
      await tester.pumpAndSettle();

      expect(find.byType(ContactFormDialog), findsOneWidget);

      // Preenche os campos
      await tester.enterText(find.byKey(const Key('contact_name_input')), 'Carlos Validador');
      await tester.enterText(
        find.byKey(const Key('contact_address_input')),
        '0x3333333333333333333333333333333333333333',
      );
      await tester.enterText(find.byKey(const Key('contact_notes_input')), 'Staking pool');

      // Salva
      await tester.tap(find.byKey(const Key('contact_save_button')));
      await tester.pumpAndSettle();

      expect(find.text('Carlos Validador'), findsOneWidget);
    });

    testWidgets('Edita contato existente e altera notas', (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(createContactsApp());
      await tester.pumpAndSettle();

      final editBtn = find.byKey(const Key('edit_contact_c-02'));
      expect(editBtn, findsOneWidget);
      await tester.tap(editBtn);
      await tester.pumpAndSettle();

      expect(find.text('Editar Contato'), findsOneWidget);

      // Altera notas
      final notesInput = find.byKey(const Key('contact_notes_input'));
      await tester.enterText(notesInput, 'Nota atualizada com sucesso');

      await tester.tap(find.byKey(const Key('contact_save_button')));
      await tester.pumpAndSettle();

      expect(find.text('Nota atualizada com sucesso'), findsOneWidget);
    });

    testWidgets('Exclui contato existente com confirmação', (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(createContactsApp());
      await tester.pumpAndSettle();

      expect(find.text('Bob Nakamoto'), findsOneWidget);

      final editBtn = find.byKey(const Key('edit_contact_c-02'));
      await tester.tap(editBtn);
      await tester.pumpAndSettle();

      final deleteBtn = find.byKey(const Key('contact_delete_button'));
      expect(deleteBtn, findsOneWidget);
      await tester.tap(deleteBtn);
      await tester.pumpAndSettle();

      expect(find.text('Remover Contato'), findsOneWidget);
      final confirmBtn = find.byKey(const Key('confirm_delete_contact_button'));
      await tester.tap(confirmBtn);
      await tester.pumpAndSettle();

      expect(find.text('Bob Nakamoto'), findsNothing);
      expect(find.text('Tesouraria DAI Chain'), findsOneWidget);
    });

    testWidgets('Botão Enviar no card navega para /wallet/send com o endereço no query parameter', (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      String? capturedAddress;
      await tester.pumpWidget(createContactsApp(
        onSendNavigate: (addr) => capturedAddress = addr,
      ));
      await tester.pumpAndSettle();

      final sendBtn = find.byKey(const Key('send_to_contact_c-01'));
      expect(sendBtn, findsOneWidget);

      await tester.tap(sendBtn);
      await tester.pumpAndSettle();

      expect(capturedAddress, equals('0x1111111111111111111111111111111111111111'));
      expect(find.textContaining('Send Page Target: 0x1111111111111111111111111111111111111111'), findsOneWidget);
    });
  });
}
