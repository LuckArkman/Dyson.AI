import 'package:flutter/material.dart';
import 'package:flutter_localizations/flutter_localizations.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/data/repositories/settings_repository.dart';
import 'package:daichain_web/domain/settings/user_preferences.dart';
import 'package:daichain_web/features/settings/settings_page.dart';
import 'package:daichain_web/l10n/app_localizations.dart';

void main() {
  group('SettingsPage & i18n Bootstrap Tests (Sprint 31 • C02)', () {
    late SettingsRepository repository;
    late SettingsStorage storage;

    setUp(() {
      storage = InMemorySettingsStorage();
      repository = SettingsRepository(storage: storage);
    });

    Widget createSettingsApp({UserPreferences? initialPrefs}) {
      return ProviderScope(
        overrides: [
          settingsStorageProvider.overrideWithValue(storage),
          settingsRepositoryProvider.overrideWithValue(repository),
          if (initialPrefs != null)
            settingsStateProvider.overrideWith(
              (ref) => SettingsNotifier(repository, initialPrefs),
            ),
        ],
        child: Consumer(
          builder: (context, ref, _) {
            final activeLocale = ref.watch(currentLocaleProvider);
            final activeThemeMode = ref.watch(currentThemeModeProvider);

            return MaterialApp(
              debugShowCheckedModeBanner: false,
              locale: activeLocale,
              themeMode: activeThemeMode,
              localizationsDelegates: const [
                AppLocalizations.delegate,
                GlobalMaterialLocalizations.delegate,
                GlobalWidgetsLocalizations.delegate,
                GlobalCupertinoLocalizations.delegate,
              ],
              supportedLocales: AppLocalizations.supportedLocales,
              home: const SettingsPage(),
            );
          },
        ),
      );
    }

    testWidgets('TDD: Locale load - Inicializa com pt-BR padrão e renderiza strings em português', (tester) async {
      tester.view.physicalSize = const Size(1280, 1000);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(createSettingsApp());
      await tester.pumpAndSettle();

      // String 1: settingsTitle
      expect(find.text('Configurações'), findsOneWidget);

      // String 2: languageLabel
      expect(find.text('Idioma do Sistema'), findsOneWidget);

      // String 3: themeLabel
      expect(find.text('Tema Visual'), findsOneWidget);

      // String 4: walletNavLabel
      expect(find.text('Carteira'), findsOneWidget);

      // String 5: tradeNavLabel
      expect(find.text('Negociação'), findsOneWidget);
    });

    testWidgets('AC Sprint 31: Troca idioma em 5 strings chave ao alternar para English', (tester) async {
      tester.view.physicalSize = const Size(1280, 1000);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(createSettingsApp());
      await tester.pumpAndSettle();

      // ESTADO INICIAL (PORTUGUÊS)
      // 1. settingsTitle
      expect(find.byKey(const Key('settings_title_text')), findsOneWidget);
      expect(find.text('Configurações'), findsOneWidget);

      // 2. languageLabel
      expect(find.byKey(const Key('language_section_label')), findsOneWidget);
      expect(find.text('Idioma do Sistema'), findsOneWidget);

      // 3. themeLabel
      expect(find.byKey(const Key('theme_section_label')), findsOneWidget);
      expect(find.text('Tema Visual'), findsOneWidget);

      // 4. walletNavLabel
      expect(find.byKey(const Key('key_wallet_nav')), findsOneWidget);
      expect(find.text('Carteira'), findsOneWidget);

      // 5. tradeNavLabel
      expect(find.byKey(const Key('key_trade_nav')), findsOneWidget);
      expect(find.text('Negociação'), findsOneWidget);

      // AÇÃO: Clicar na opção English (en-US)
      final enButton = find.byKey(const Key('language_option_en'));
      expect(enButton, findsOneWidget);
      await tester.tap(enButton);
      await tester.pumpAndSettle();

      // ESTADO APÓS A TROCA (INGLÊS) — 5 STRINGS CHAVE ATUALIZADAS
      // 1. settingsTitle -> "Settings"
      expect(find.text('Settings'), findsOneWidget);
      expect(find.text('Configurações'), findsNothing);

      // 2. languageLabel -> "System Language"
      expect(find.text('System Language'), findsOneWidget);
      expect(find.text('Idioma do Sistema'), findsNothing);

      // 3. themeLabel -> "Visual Theme"
      expect(find.text('Visual Theme'), findsOneWidget);
      expect(find.text('Tema Visual'), findsNothing);

      // 4. walletNavLabel -> "Wallet"
      expect(find.text('Wallet'), findsOneWidget);
      expect(find.text('Carteira'), findsNothing);

      // 5. tradeNavLabel -> "Trading"
      expect(find.text('Trading'), findsOneWidget);
      expect(find.text('Negociação'), findsNothing);

      // AÇÃO REVERSA: Clicar de volta em Português
      final ptButton = find.byKey(const Key('language_option_pt'));
      await tester.tap(ptButton);
      await tester.pumpAndSettle();

      // Confirma retorno para Português
      expect(find.text('Configurações'), findsOneWidget);
      expect(find.text('Idioma do Sistema'), findsOneWidget);
      expect(find.text('Tema Visual'), findsOneWidget);
      expect(find.text('Carteira'), findsOneWidget);
      expect(find.text('Negociação'), findsOneWidget);
    });

    testWidgets('Alterna moeda fiduciária entre USD e BRL', (tester) async {
      tester.view.physicalSize = const Size(1280, 1000);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(createSettingsApp());
      await tester.pumpAndSettle();

      final brlChip = find.byKey(const Key('fiat_option_brl'));
      expect(brlChip, findsOneWidget);

      await tester.tap(brlChip);
      await tester.pumpAndSettle();

      final usdChip = find.byKey(const Key('fiat_option_usd'));
      await tester.tap(usdChip);
      await tester.pumpAndSettle();
    });
  });
}
