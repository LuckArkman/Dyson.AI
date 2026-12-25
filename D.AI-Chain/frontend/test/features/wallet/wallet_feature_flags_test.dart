import 'package:daichain_web/core/config/wallet_feature_flags.dart';
import 'package:daichain_web/features/wallet/wallet_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('WalletFeatureFlags Tests (AC Sprint 12)', () {
    testWidgets('Quando enableInjectedProvider = false, a UI esconde o botão e o app não quebra',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            walletFeatureFlagsProvider.overrideWithValue(
              const WalletFeatureFlags(enableInjectedProvider: false),
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: WalletPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // AC: Botão de conexão injetada deve estar oculto
      expect(find.byKey(const Key('wallet_connect_injected_button')), findsNothing);
      expect(
        find.text('Conectar Extensão Web3 (MetaMask / Rabby / Brave)'),
        findsNothing,
      );

      // App continua funcionando normalmente com as opções remanescentes
      expect(find.byKey(const Key('wallet_create_button')), findsOneWidget);
      expect(find.byKey(const Key('wallet_connect_address_input')), findsOneWidget);
      expect(find.byKey(const Key('wallet_connect_address_button')), findsOneWidget);
    });

    testWidgets('Quando enableInjectedProvider = true, a UI exibe o botão de conexão MetaMask',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            walletFeatureFlagsProvider.overrideWithValue(
              const WalletFeatureFlags(enableInjectedProvider: true),
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: WalletPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Botão de conexão injetada deve estar visível
      expect(find.byKey(const Key('wallet_connect_injected_button')), findsOneWidget);
      expect(
        find.text('Conectar Extensão Web3 (MetaMask / Rabby / Brave)'),
        findsOneWidget,
      );
    });
  });
}
