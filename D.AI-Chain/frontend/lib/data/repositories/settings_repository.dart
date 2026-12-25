import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../domain/settings/user_preferences.dart';

/// Contrato para persistência de preferências de configurações (C02).
abstract class SettingsStorage {
  Future<UserPreferences> loadPreferences();
  Future<void> savePreferences(UserPreferences preferences);
}

/// Implementação em memória volátil / client-side storage para preferências.
class InMemorySettingsStorage implements SettingsStorage {
  InMemorySettingsStorage([UserPreferences? initial])
      : _preferences = initial ?? const UserPreferences();

  UserPreferences _preferences;

  @override
  Future<UserPreferences> loadPreferences() async {
    return _preferences;
  }

  @override
  Future<void> savePreferences(UserPreferences preferences) async {
    _preferences = preferences;
  }
}

/// Repositório de Preferências e Configurações da Aplicação (C02 • Sprint 31).
class SettingsRepository {
  SettingsRepository({SettingsStorage? storage})
      : _storage = storage ?? InMemorySettingsStorage();

  final SettingsStorage _storage;

  Future<UserPreferences> getPreferences() => _storage.loadPreferences();

  Future<void> savePreferences(UserPreferences prefs) =>
      _storage.savePreferences(prefs);
}

/// Notifier para controle reativo de configurações, locale e tema.
class SettingsNotifier extends StateNotifier<UserPreferences> {
  SettingsNotifier(this._repository, [UserPreferences? initial])
      : super(initial ?? const UserPreferences()) {
    _init();
  }

  final SettingsRepository _repository;

  Future<void> _init() async {
    final loaded = await _repository.getPreferences();
    state = loaded;
  }

  /// Alterna o idioma do sistema (ex: pt para en, ou vice-versa).
  Future<void> setLocale(Locale newLocale) async {
    final updated = state.copyWith(locale: newLocale);
    state = updated;
    await _repository.savePreferences(updated);
  }

  /// Alterna o modo de tema (dark / light).
  Future<void> setThemeMode(ThemeMode newThemeMode) async {
    final updated = state.copyWith(themeMode: newThemeMode);
    state = updated;
    await _repository.savePreferences(updated);
  }

  /// Altera a moeda fiduciária padrão (USD / BRL).
  Future<void> setFiatCurrency(String currency) async {
    final updated = state.copyWith(fiatCurrency: currency);
    state = updated;
    await _repository.savePreferences(updated);
  }

  /// Alterna o modo desenvolvedor.
  Future<void> toggleDeveloperMode() async {
    final updated = state.copyWith(developerMode: !state.developerMode);
    state = updated;
    await _repository.savePreferences(updated);
  }
}

/// Provedores Riverpod
final settingsStorageProvider = Provider<SettingsStorage>((ref) {
  return InMemorySettingsStorage();
});

final settingsRepositoryProvider = Provider<SettingsRepository>((ref) {
  final storage = ref.watch(settingsStorageProvider);
  return SettingsRepository(storage: storage);
});

final settingsStateProvider =
    StateNotifierProvider<SettingsNotifier, UserPreferences>((ref) {
  final repo = ref.watch(settingsRepositoryProvider);
  return SettingsNotifier(repo);
});

/// Provedor que expõe diretamente o Locale ativo para o MaterialApp
final currentLocaleProvider = Provider<Locale>((ref) {
  return ref.watch(settingsStateProvider.select((s) => s.locale));
});

/// Provedor que expõe diretamente o ThemeMode ativo para o MaterialApp
final currentThemeModeProvider = Provider<ThemeMode>((ref) {
  return ref.watch(settingsStateProvider.select((s) => s.themeMode));
});
