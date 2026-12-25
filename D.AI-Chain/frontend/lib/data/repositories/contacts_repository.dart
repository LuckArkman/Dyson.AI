import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/storage/local_contact_store.dart';
import '../../domain/contacts/contact.dart';

/// Repositório de Contatos / Address Book (C01 • Sprint 30).
class ContactsRepository {
  ContactsRepository({LocalContactStore? store})
      : _store = store ?? LocalContactStore();

  final LocalContactStore _store;

  Future<List<Contact>> listContacts({String? query, bool favoritesOnly = false}) async {
    List<Contact> contacts;
    if (query != null && query.trim().isNotEmpty) {
      contacts = await _store.search(query.trim());
    } else {
      contacts = await _store.getAll();
    }

    if (favoritesOnly) {
      return contacts.where((c) => c.favorite).toList();
    }
    return contacts;
  }

  Future<Contact?> getContactById(String id) async {
    final all = await _store.getAll();
    try {
      return all.firstWhere((c) => c.id == id);
    } catch (_) {
      return null;
    }
  }

  Future<Contact> upsertContact(Contact contact) async {
    if (!contact.isValid) {
      throw ArgumentError('Contato inválido: nome obrigatório e endereço EVM válido (0x + 40 hex).');
    }
    return _store.upsert(contact);
  }

  Future<bool> deleteContact(String id) async {
    return _store.delete(id);
  }

  Future<Contact?> toggleFavorite(String id) async {
    return _store.toggleFavorite(id);
  }

  Future<void> clearAll() async {
    return _store.clear();
  }
}

/// Estado assíncrono para a listagem reativa de contatos.
class ContactsState {
  const ContactsState({
    required this.contacts,
    this.searchQuery = '',
    this.showOnlyFavorites = false,
    this.isLoading = false,
    this.errorMessage,
  });

  final List<Contact> contacts;
  final String searchQuery;
  final bool showOnlyFavorites;
  final bool isLoading;
  final String? errorMessage;

  List<Contact> get displayedContacts {
    var result = contacts;
    if (showOnlyFavorites) {
      result = result.where((c) => c.favorite).toList();
    }
    if (searchQuery.trim().isNotEmpty) {
      final q = searchQuery.trim().toLowerCase();
      result = result.where((c) {
        return c.name.toLowerCase().contains(q) ||
            c.address.toLowerCase().contains(q) ||
            (c.notes?.toLowerCase().contains(q) ?? false);
      }).toList();
    }
    return result;
  }

  ContactsState copyWith({
    List<Contact>? contacts,
    String? searchQuery,
    bool? showOnlyFavorites,
    bool? isLoading,
    String? errorMessage,
  }) {
    return ContactsState(
      contacts: contacts ?? this.contacts,
      searchQuery: searchQuery ?? this.searchQuery,
      showOnlyFavorites: showOnlyFavorites ?? this.showOnlyFavorites,
      isLoading: isLoading ?? this.isLoading,
      errorMessage: errorMessage,
    );
  }
}

/// Notifier para gerenciamento de estado de contatos na UI.
class ContactsNotifier extends StateNotifier<ContactsState> {
  ContactsNotifier(this._repository) : super(const ContactsState(contacts: [], isLoading: true)) {
    loadContacts();
  }

  final ContactsRepository _repository;

  Future<void> loadContacts() async {
    try {
      state = state.copyWith(isLoading: true, errorMessage: null);
      final list = await _repository.listContacts();
      state = state.copyWith(contacts: list, isLoading: false);
    } catch (e) {
      state = state.copyWith(isLoading: false, errorMessage: e.toString());
    }
  }

  void setSearchQuery(String query) {
    state = state.copyWith(searchQuery: query);
  }

  void toggleFilterFavorites() {
    state = state.copyWith(showOnlyFavorites: !state.showOnlyFavorites);
  }

  Future<void> saveContact(Contact contact) async {
    try {
      await _repository.upsertContact(contact);
      await loadContacts();
    } catch (e) {
      state = state.copyWith(errorMessage: e.toString());
      rethrow;
    }
  }

  Future<void> deleteContact(String id) async {
    try {
      await _repository.deleteContact(id);
      await loadContacts();
    } catch (e) {
      state = state.copyWith(errorMessage: e.toString());
      rethrow;
    }
  }

  Future<void> toggleFavorite(String id) async {
    try {
      await _repository.toggleFavorite(id);
      await loadContacts();
    } catch (e) {
      state = state.copyWith(errorMessage: e.toString());
      rethrow;
    }
  }
}

/// Provedores Riverpod
final localContactStoreProvider = Provider<LocalContactStore>((ref) {
  return LocalContactStore();
});

final contactsRepositoryProvider = Provider<ContactsRepository>((ref) {
  final store = ref.watch(localContactStoreProvider);
  return ContactsRepository(store: store);
});

final contactsStateProvider =
    StateNotifierProvider<ContactsNotifier, ContactsState>((ref) {
  final repo = ref.watch(contactsRepositoryProvider);
  return ContactsNotifier(repo);
});
