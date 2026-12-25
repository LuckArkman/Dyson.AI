import 'dart:convert';
import '../../domain/notifications/app_notification.dart';

/// Contrato para persistência de notificações.
abstract class NotificationStorage {
  Future<List<AppNotification>> loadNotifications();
  Future<void> saveNotifications(List<AppNotification> items);
}

/// Implementação em memória (utilizada em testes e como fallback).
class InMemoryNotificationStorage implements NotificationStorage {
  InMemoryNotificationStorage([List<AppNotification>? initial])
      : _items = initial != null ? List<AppNotification>.from(initial) : [];

  final List<AppNotification> _items;

  @override
  Future<List<AppNotification>> loadNotifications() async {
    return List<AppNotification>.unmodifiable(_items);
  }

  @override
  Future<void> saveNotifications(List<AppNotification> items) async {
    _items.clear();
    _items.addAll(items);
  }
}

/// Armazenador de notificações locais (D05 - LocalNotificationStore).
/// Gerencia operações CRUD no cliente sem depender de servidores push externos (FCM).
class LocalNotificationStore {
  LocalNotificationStore({
    NotificationStorage? storage,
    this._seedIfEmpty = true,
  }) : _storage = storage ?? InMemoryNotificationStorage();

  final NotificationStorage _storage;
  final bool _seedIfEmpty;
  List<AppNotification>? _cache;

  Future<void> _ensureLoaded() async {
    if (_cache != null) return;
    final loaded = await _storage.loadNotifications();
    if (loaded.isEmpty && _seedIfEmpty) {
      final seeded = AppNotification.labNotifications();
      await _storage.saveNotifications(seeded);
      _cache = List<AppNotification>.from(seeded);
    } else {
      _cache = List<AppNotification>.from(loaded);
    }
  }

  /// Retorna todas as notificações ordenadas da mais recente para a mais antiga.
  Future<List<AppNotification>> getAll() async {
    await _ensureLoaded();
    final list = List<AppNotification>.from(_cache!);
    list.sort((a, b) => b.timestamp.compareTo(a.timestamp));
    return list;
  }

  /// Adiciona uma nova notificação ao topo da lista e persiste.
  Future<void> add(AppNotification notification) async {
    await _ensureLoaded();
    // Remove duplicatas se já existir mesmo ID
    _cache!.removeWhere((item) => item.id == notification.id);
    _cache!.insert(0, notification);
    await _storage.saveNotifications(_cache!);
  }

  /// Marca uma notificação específica como lida.
  Future<void> markAsRead(String id) async {
    await _ensureLoaded();
    final index = _cache!.indexWhere((n) => n.id == id);
    if (index != -1) {
      final updated = _cache![index].copyWith(isRead: true);
      _cache![index] = updated;
      await _storage.saveNotifications(_cache!);
    }
  }

  /// Marca todas as notificações como lidas.
  Future<void> markAllAsRead() async {
    await _ensureLoaded();
    _cache = _cache!.map((n) => n.copyWith(isRead: true)).toList();
    await _storage.saveNotifications(_cache!);
  }

  /// Remove uma notificação específica pelo ID.
  Future<void> delete(String id) async {
    await _ensureLoaded();
    _cache!.removeWhere((n) => n.id == id);
    await _storage.saveNotifications(_cache!);
  }

  /// Limpa todas as notificações armazenadas.
  Future<void> clearAll() async {
    await _ensureLoaded();
    _cache!.clear();
    await _storage.saveNotifications(_cache!);
  }

  /// Retorna o número de notificações não lidas.
  Future<int> getUnreadCount() async {
    await _ensureLoaded();
    return _cache!.where((n) => !n.isRead).length;
  }

  /// Serialização utilitária para JSON.
  static String serializeList(List<AppNotification> items) {
    return jsonEncode(items.map((e) => e.toJson()).toList());
  }

  /// Deserialização utilitária a partir de JSON.
  static List<AppNotification> deserializeList(String jsonStr) {
    if (jsonStr.isEmpty) return [];
    try {
      final List<dynamic> decoded = jsonDecode(jsonStr) as List<dynamic>;
      return decoded
          .map((e) => AppNotification.fromJson(e as Map<String, dynamic>))
          .toList();
    } catch (_) {
      return [];
    }
  }
}
