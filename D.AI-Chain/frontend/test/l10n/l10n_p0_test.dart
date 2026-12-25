import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:daichain_web/data/repositories/market_repository.dart';
import 'package:daichain_web/data/repositories/settings_repository.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/settings/user_preferences.dart';
import 'package:daichain_web/domain/wallet/asset_balance.dart';
import 'package:daichain_web/domain/wallet/portfolio_state.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/auth/login_page.dart';
import 'package:daichain_web/features/settings/settings_page.dart';
import 'package:daichain_web/features/trading/widgets/order_ticket_panel.dart';
import 'package:daichain_web/features/wallet/send_page.dart';
import 'package:daichain_web/l10n/app_localizations.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('L10n P0 Tests (Sprint 36 • AC en + pt-BR sem hardcode)', () {
    test('AppLocalizations carrega dicionário completo para pt e en', () async {
      final pt = await AppLocalizations.delegate.load(const Locale('pt'));
      final en = await AppLocalizations.delegate.load(const Locale('en'));

      // Validação das chaves P0 essenciais
      expect(pt.loginTitle, 'Entrar na Sessão');
      expect(en.loginTitle, 'Sign In');

      expect(pt.loginButton, 'Acessar Conta');
      expect(en.loginButton, 'Sign In');

      expect(pt.sendTitle, 'Enviar Criptoativos');
      expect(en.sendTitle, 'Send Crypto Assets');

      expect(pt.buyTitle, 'Comprar DTC');
      expect(en.buyTitle, 'Buy DTC');

      expect(pt.orderTicketTitle, 'Boleta Spot');
      expect(en.orderTicketTitle, 'Spot Ticket');

      expect(pt.settingsTitle, 'Configurações');
      expect(en.settingsTitle, 'Settings');

      expect(pt.contactsTitle, 'Catálogo de Contatos');
      expect(en.contactsTitle, 'Address Book');
    });

    testWidgets('LoginPage renderiza textos em pt-BR quando locale é pt', (tester) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            locale: Locale('pt'),
            localizationsDelegates: AppLocalizations.localizationsDelegates,
            supportedLocales: AppLocalizations.supportedLocales,
            home: LoginPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Entrar na Sessão'), findsOneWidget);
      expect(find.text('Acessar Conta'), findsOneWidget);
      expect(find.textContaining('Cadastre-se'), findsOneWidget);
    });

    testWidgets('LoginPage renderiza textos em en quando locale é en', (tester) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            locale: Locale('en'),
            localizationsDelegates: AppLocalizations.localizationsDelegates,
            supportedLocales: AppLocalizations.supportedLocales,
            home: LoginPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Sign In'), findsNWidgets(2)); // Título e Botão
      expect(find.textContaining('Register'), findsOneWidget);
      expect(find.text('Institutional Email'), findsOneWidget);
    });

    testWidgets('SendPage renderiza título e passos no idioma selecionado (pt vs en)', (tester) async {
      final overrides = [
        walletStateProvider.overrideWith(
          (ref) => WalletNotifier(WalletRepository())
            ..state = const WalletState(
              address: '0x1111222233334444555566667777888899990000',
              mode: WalletMode.injected,
            ),
        ),
        portfolioStateProvider.overrideWith(
          (ref) => PortfolioNotifier(BalanceRepository())
            ..state = const PortfolioState(
              assets: [
                AssetBalance(
                  symbol: 'DTC',
                  name: 'DAI Token Core',
                  baseCents: 150000,
                  isNative: true,
                ),
              ],
              source: 'local',
            ),
        ),
      ];

      // Teste em pt
      await tester.pumpWidget(
        ProviderScope(
          overrides: overrides,
          child: const MaterialApp(
            locale: Locale('pt'),
            localizationsDelegates: AppLocalizations.localizationsDelegates,
            supportedLocales: AppLocalizations.supportedLocales,
            home: Scaffold(body: SendPage()),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Enviar Criptoativos'), findsOneWidget);
      expect(find.text('1. Dados'), findsOneWidget);

      // Teste em en
      await tester.pumpWidget(
        ProviderScope(
          overrides: overrides,
          child: const MaterialApp(
            locale: Locale('en'),
            localizationsDelegates: AppLocalizations.localizationsDelegates,
            supportedLocales: AppLocalizations.supportedLocales,
            home: Scaffold(body: SendPage()),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Send Crypto Assets'), findsOneWidget);
      expect(find.text('1. Details'), findsOneWidget);
    });

    testWidgets('OrderTicketPanel renderiza abas e títulos traduzidos em en', (tester) async {
      const activeItem = MarketTickerItem(
        pair: 'DTC/USD',
        baseAsset: 'DTC',
        quoteAsset: 'USD',
        price: 2.50,
        changePercent24h: 3.5,
      );

      await tester.pumpWidget(
        const MaterialApp(
          locale: Locale('en'),
          localizationsDelegates: AppLocalizations.localizationsDelegates,
          supportedLocales: AppLocalizations.supportedLocales,
          home: Scaffold(
            body: OrderTicketPanel(
              activeItem: activeItem,
              dtcBalance: '150.00 DTC',
              walletAddress: '0x1111222233334444555566667777888899990000',
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Spot Ticket'), findsOneWidget);
      expect(find.text('Buy DTC'), findsOneWidget);
      expect(find.text('Sell DTC'), findsOneWidget);
      expect(find.text('Available balance: 150.00 DTC'), findsOneWidget);
    });

    testWidgets('SettingsPage atualiza idioma dinamicamente e altera textos P0', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final storage = InMemorySettingsStorage(
        const UserPreferences(locale: Locale('pt')),
      );
      final repo = SettingsRepository(storage: storage);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            settingsRepositoryProvider.overrideWithValue(repo),
          ],
          child: Consumer(
            builder: (context, ref, _) {
              final prefs = ref.watch(settingsStateProvider);
              return MaterialApp(
                locale: prefs.locale,
                localizationsDelegates: AppLocalizations.localizationsDelegates,
                supportedLocales: AppLocalizations.supportedLocales,
                home: const SettingsPage(),
              );
            },
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Inicialmente em pt
      expect(find.text('Configurações'), findsOneWidget);
      expect(find.text('Idioma do Sistema'), findsOneWidget);

      // Alterna para en via tap no botão de Inglês
      await tester.tap(find.byKey(const Key('language_option_en')));
      await tester.pumpAndSettle();

      // Agora em en
      expect(find.text('Settings'), findsOneWidget);
      expect(find.text('System Language'), findsOneWidget);
    });
  });
}
