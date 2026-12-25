import 'package:daichain_web/core/config/wallet_feature_flags.dart';
import 'package:daichain_web/features/wallet/injected_wallet_provider.dart';
import 'package:daichain_web/features/wallet/wallet_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Wallet PoC de Assinatura EIP-191 Tests (Sprint 12)', () {
    testWidgets('Conecta MetaMask e executa assinatura de mensagem de teste com sucesso',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final mockAdapter = MockInjectedWalletAdapter(
        mockAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
        mockChainId: '0xAE7',
        mockSignature: '0xabcdef1234567890abcdef1234567890signaturePoCHash',
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            injectedWalletProvider.overrideWithValue(mockAdapter),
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

      // 1. Clica no botão Conectar MetaMask / Extensão
      final connectInjectedBtn = find.byKey(const Key('wallet_connect_injected_button'));
      expect(connectInjectedBtn, findsOneWidget);
      await tester.tap(connectInjectedBtn);
      await tester.pumpAndSettle();

      // 2. Valida card ativo com endereço truncado e badge MetaMask
      expect(find.byKey(const Key('wallet_truncated_address_text')), findsOneWidget);
      expect(find.text('0x71C6...3B29'), findsOneWidget);
      expect(find.text('EXTENSÃO WEB3 (METAMASK)'), findsOneWidget);

      // 3. Valida seção de PoC de Assinatura
      final signBtn = find.byKey(const Key('wallet_sign_message_button'));
      expect(signBtn, findsOneWidget);
      expect(find.text('PoC de Assinatura de Mensagem (EIP-191)'), findsOneWidget);

      // 4. Executa a assinatura da mensagem de desafio
      await tester.tap(signBtn);
      await tester.pumpAndSettle();

      // 5. Valida exibição do hash assinado e snackbar de sucesso
      expect(find.byKey(const Key('wallet_signature_result_text')), findsOneWidget);
      expect(
        find.text('0xabcdef1234567890abcdef1234567890signaturePoCHash'),
        findsOneWidget,
      );
      expect(
        find.text('Mensagem assinada com sucesso via MetaMask!'),
        findsOneWidget,
      );
    });
  });
}
