import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/data/repositories/settings_repository.dart';
import 'package:daichain_web/domain/settings/user_preferences.dart';

void main() {
  group('Settings Repository & Preferences Tests (Sprint 31 • C02)', () {
    late SettingsRepository repository;
    late SettingsStorage storage;

    setUp(() {
      storage = InMemorySettingsStorage();
      repository = SettingsRepository(storage: storage);
    });

    test('Preferências padrão têm locale pt (pt-BR default) e tema escuro', () async {
      final prefs = await repository.getPreferences();
      expect(prefs.locale, equals(const Locale('pt')));
      expect(prefs.languageCode, equals('pt'));
      expect(prefs.themeMode, equals(ThemeMode.dark));
      expect(prefs.fiatCurrency, equals('USD'));
    });

    test('Salvar novo locale atualiza o armazenamento corretamente', () async {
      const updated = UserPreferences(locale: Locale('en'));
      await repository.savePreferences(updated);

      final loaded = await repository.getPreferences();
      expect(loaded.locale, equals(const Locale('en')));
      expect(loaded.languageCode, equals('en'));
    });

    test('SettingsNotifier alterna locale e notifica os ouvintes', () async {
      final notifier = SettingsNotifier(repository);
      await pumpEventQueue();

      expect(notifier.state.locale, equals(const Locale('pt')));

      // Alterna para inglês
      await notifier.setLocale(const Locale('en'));
      expect(notifier.state.locale, equals(const Locale('en')));

      // Alterna de volta para português
      await notifier.setLocale(const Locale('pt'));
      expect(notifier.state.locale, equals(const Locale('pt')));
    });

    test('SettingsNotifier alterna ThemeMode e moeda fiduciária', () async {
      final notifier = SettingsNotifier(repository);
      await pumpEventQueue();

      await notifier.setThemeMode(ThemeMode.light);
      expect(notifier.state.themeMode, equals(ThemeMode.light));

      await notifier.setFiatCurrency('BRL');
      expect(notifier.state.fiatCurrency, equals('BRL'));

      await notifier.toggleDeveloperMode();
      expect(notifier.state.developerMode, isTrue);
    });

    test('UserPreferences serializa e desserializa JSON com fidelidade', () {
      const prefs = UserPreferences(
        locale: Locale('en'),
        themeMode: ThemeMode.light,
        fiatCurrency: 'BRL',
        enableSoundEffects: false,
        developerMode: true,
      );

      final json = prefs.toJson();
      final restored = UserPreferences.fromJson(json);

      expect(restored.locale, equals(const Locale('en')));
      expect(restored.themeMode, equals(ThemeMode.light));
      expect(restored.fiatCurrency, equals('BRL'));
      expect(restored.enableSoundEffects, isFalse);
      expect(restored.developerMode, isTrue);
    });
  });
}
