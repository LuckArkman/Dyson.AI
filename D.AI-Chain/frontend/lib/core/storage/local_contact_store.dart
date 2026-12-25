import '../../domain/contacts/contact.dart';

/// Contrato para persistência de contatos do Address Book (C01).
abstract class ContactStorage {
  Future<List<Contact>> loadContacts();
  Future<void> saveContacts(List<Contact> contacts);
}

/// Implementação em memória (utilizada em testes e como base padrão web).
class InMemoryContactStorage implements ContactStorage {
  InMemoryContactStorage([List<Contact>? initial])
      : _items = initial != null ? List<Contact>.from(initial) : [];

  final List<Contact> _items;

  @override
  Future<List<Contact>> loadContacts() async {
    return List<Contact>.unmodifiable(_items);
  }

  @override
  Future<void> saveContacts(List<Contact> contacts) async {
    _items.clear();
    _items.addAll(contacts);
  }
}

/// Gerenciador de armazenamento local para contatos (Address Book).
/// Implementa operações de carregamento, salvamento e ordenação (favoritos no topo, alfabético).
class LocalContactStore {
  LocalContactStore({
    ContactStorage? storage,
    this._seedIfEmpty = true,
  }) : _storage = storage ?? InMemoryContactStorage();

  final ContactStorage _storage;
  final bool _seedIfEmpty;
  List<Contact>? _cache;

  Future<void> _ensureLoaded() async {
    if (_cache != null) return;
    final loaded = await _storage.loadContacts();
    if (loaded.isEmpty && _seedIfEmpty) {
      final seeded = Contact.defaultSeeds();
      await _storage.saveContacts(seeded);
      _cache = List<Contact>.from(seeded);
    } else {
      _cache = List<Contact>.from(loaded);
    }
  }

  /// Retorna todos os contatos com ordenação canônica (favoritos primeiro, seguidos por nome em ordem alfabética).
  Future<List<Contact>> getAll() async {
    await _ensureLoaded();
    final list = List<Contact>.from(_cache!);
    list.sort((a, b) {
      if (a.favorite != b.favorite) {
        return a.favorite ? -1 : 1;
      }
      return a.name.toLowerCase().compareTo(b.name.toLowerCase());
    });
    return list;
  }

  /// Salva ou atualiza um contato existente (upsert).
  Future<Contact> upsert(Contact contact) async {
    await _ensureLoaded();
    final idx = _cache!.indexWhere((c) => c.id == contact.id);
    final toSave = contact.copyWith(updatedAt: DateTime.now());

    if (idx >= 0) {
      _cache![idx] = toSave;
    } else {
      _cache!.add(toSave);
    }

    await _storage.saveContacts(_cache!);
    return toSave;
  }

  /// Remove um contato pelo ID.
  Future<bool> delete(String id) async {
    await _ensureLoaded();
    final initialCount = _cache!.length;
    _cache!.removeWhere((c) => c.id == id);
    final removed = _cache!.length < initialCount;

    if (removed) {
      await _storage.saveContacts(_cache!);
    }
    return removed;
  }

  /// Alterna o status de favorito de um contato.
  Future<Contact?> toggleFavorite(String id) async {
    await _ensureLoaded();
    final idx = _cache!.indexWhere((c) => c.id == id);
    if (idx < 0) return null;

    final current = _cache![idx];
    final updated = current.copyWith(
      favorite: !current.favorite,
      updatedAt: DateTime.now(),
    );
    _cache![idx] = updated;

    await _storage.saveContacts(_cache!);
    return updated;
  }

  /// Busca contatos por termo (no nome, endereço ou notas).
  Future<List<Contact>> search(String query) async {
    final all = await getAll();
    final q = query.trim().toLowerCase();
    if (q.isEmpty) return all;

    return all.where((c) {
      final nameMatches = c.name.toLowerCase().contains(q);
      final addressMatches = c.address.toLowerCase().contains(q);
      final notesMatches = c.notes?.toLowerCase().contains(q) ?? false;
      return nameMatches || addressMatches || notesMatches;
    }).toList();
  }

  /// Limpa todos os contatos do cache e storage (usado em testes).
  Future<void> clear() async {
    _cache = [];
    await _storage.saveContacts([]);
  }
}
