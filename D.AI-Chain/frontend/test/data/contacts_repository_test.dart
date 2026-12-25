import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/core/storage/local_contact_store.dart';
import 'package:daichain_web/data/repositories/contacts_repository.dart';
import 'package:daichain_web/domain/contacts/contact.dart';

void main() {
  group('Contacts Repository & Local Store Tests (Sprint 30 • C01)', () {
    late LocalContactStore store;
    late ContactsRepository repository;

    setUp(() {
      // Inicia com store em memória e sem seeds automáticas para isolamento
      store = LocalContactStore(
        storage: InMemoryContactStorage([]),
        seedIfEmpty: false,
      );
      repository = ContactsRepository(store: store);
    });

    test('Armazenamento vazio retorna lista vazia quando seedIfEmpty é false', () async {
      final list = await repository.listContacts();
      expect(list, isEmpty);
    });

    test('Store com seedIfEmpty preenche contatos padrão institucionais', () async {
      final seededStore = LocalContactStore(
        storage: InMemoryContactStorage([]),
        seedIfEmpty: true,
      );
      final repo = ContactsRepository(store: seededStore);
      final list = await repo.listContacts();
      expect(list, isNotEmpty);
      expect(list.any((c) => c.name == 'Tesouraria DAI Chain'), isTrue);
    });

    test('Upsert com contato válido salva com sucesso', () async {
      const contact = Contact(
        id: 'contact-01',
        name: 'Alice Nakamoto',
        address: '0x1111111111111111111111111111111111111111',
        notes: 'Desenvolvedora Core',
        favorite: true,
      );

      final saved = await repository.upsertContact(contact);
      expect(saved.id, equals('contact-01'));
      expect(saved.name, equals('Alice Nakamoto'));

      final list = await repository.listContacts();
      expect(list.length, equals(1));
      expect(list.first.address, equals('0x1111111111111111111111111111111111111111'));
    });

    test('Upsert rejeita contato com nome vazio', () async {
      const invalid = Contact(
        id: 'contact-invalid-name',
        name: '   ',
        address: '0x1111111111111111111111111111111111111111',
      );

      expect(() => repository.upsertContact(invalid), throwsA(isA<ArgumentError>()));
    });

    test('Upsert rejeita contato com endereço EVM inválido', () async {
      const invalid = Contact(
        id: 'contact-invalid-addr',
        name: 'Bob',
        address: 'not-an-evm-address',
      );

      expect(() => repository.upsertContact(invalid), throwsA(isA<ArgumentError>()));
    });

    test('Ordenação canônica: favoritos no topo e ordem alfabética', () async {
      const c1 = Contact(
        id: 'c1',
        name: 'Zack',
        address: '0xAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA',
        favorite: false,
      );
      const c2 = Contact(
        id: 'c2',
        name: 'Beatriz',
        address: '0xBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB',
        favorite: true,
      );
      const c3 = Contact(
        id: 'c3',
        name: 'Arthur',
        address: '0xCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC',
        favorite: true,
      );
      const c4 = Contact(
        id: 'c4',
        name: 'Carlos',
        address: '0xDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD',
        favorite: false,
      );

      await repository.upsertContact(c1);
      await repository.upsertContact(c2);
      await repository.upsertContact(c3);
      await repository.upsertContact(c4);

      final list = await repository.listContacts();
      expect(list.map((c) => c.name).toList(), equals(['Arthur', 'Beatriz', 'Carlos', 'Zack']));
    });

    test('Toggle favorite altera o estado do contato', () async {
      const c = Contact(
        id: 'c-fav',
        name: 'David',
        address: '0x1234567890123456789012345678901234567890',
        favorite: false,
      );
      await repository.upsertContact(c);

      final updated = await repository.toggleFavorite('c-fav');
      expect(updated?.favorite, isTrue);

      final secondToggle = await repository.toggleFavorite('c-fav');
      expect(secondToggle?.favorite, isFalse);
    });

    test('Delete remove o contato e retorna true', () async {
      const c = Contact(
        id: 'c-del',
        name: 'Para Deletar',
        address: '0x9999999999999999999999999999999999999999',
      );
      await repository.upsertContact(c);

      final deleted = await repository.deleteContact('c-del');
      expect(deleted, isTrue);

      final list = await repository.listContacts();
      expect(list, isEmpty);
    });

    test('Busca filtra corretamente por nome, endereço ou notas', () async {
      const c1 = Contact(
        id: 'c1',
        name: 'Alice Finance',
        address: '0xAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA',
        notes: 'Equipe de tesouraria',
      );
      const c2 = Contact(
        id: 'c2',
        name: 'Bob Dev',
        address: '0xBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB',
        notes: 'Smart contracts',
      );

      await repository.upsertContact(c1);
      await repository.upsertContact(c2);

      // Busca por nome
      final resName = await repository.listContacts(query: 'Alice');
      expect(resName.length, equals(1));
      expect(resName.first.id, equals('c1'));

      // Busca por endereço
      final resAddr = await repository.listContacts(query: 'BBBB');
      expect(resAddr.length, equals(1));
      expect(resAddr.first.id, equals('c2'));

      // Busca por notas
      final resNotes = await repository.listContacts(query: 'tesouraria');
      expect(resNotes.length, equals(1));
      expect(resNotes.first.id, equals('c1'));
    });

    test('ContactsNotifier atualiza o estado de forma reativa', () async {
      final notifier = ContactsNotifier(repository);
      await pumpEventQueue();

      expect(notifier.state.contacts, isEmpty);

      const newContact = Contact(
        id: 'notif-c1',
        name: 'Carol Notifier',
        address: '0x5555555555555555555555555555555555555555',
        favorite: true,
      );

      await notifier.saveContact(newContact);
      expect(notifier.state.contacts.length, equals(1));
      expect(notifier.state.displayedContacts.first.name, equals('Carol Notifier'));

      notifier.setSearchQuery('NaoExiste');
      expect(notifier.state.displayedContacts, isEmpty);

      notifier.setSearchQuery('');
      expect(notifier.state.displayedContacts.length, equals(1));
    });
  });
}
