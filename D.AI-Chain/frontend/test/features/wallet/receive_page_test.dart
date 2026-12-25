import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/wallet/receive_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:qr_flutter/qr_flutter.dart';

void main() {
  group('ReceivePage Widget Tests (W06 • Sprint 14)', () {
    const testWallet = WalletState(
      address: '0x71C634C2447934366130ef50c1E21980327f3B29',
      publicKey: '0x04abcdef1234',
      mode: WalletMode.custodial,
    );

    testWidgets(
        'Renderiza endereço público, QR code e badge da rede DAI Chain (0xAE7)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            walletStateProvider.overrideWith(
              (ref) => WalletNotifier(WalletRepository())..state = testWallet,
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: ReceivePage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica cabeçalho e rede
      expect(find.text('Receber Criptoativos'), findsOneWidget);
      expect(find.text('REDE DAI CHAIN (Chain ID: 0xAE7)'), findsOneWidget);

      // Verifica exibição do endereço público
      expect(find.byKey(const Key('receive_address_text')), findsOneWidget);
      expect(find.text(testWallet.address!), findsOneWidget);
      expect(find.byKey(const Key('receive_copy_address_button')), findsOneWidget);

      // Verifica presença do QR Code QrImageView
      expect(find.byType(QrImageView), findsOneWidget);
      expect(
        find.byKey(ValueKey('receive_qr_daichain:${testWallet.address}')),
        findsOneWidget,
      );

      // Verifica botão de cópia de link de pagamento
      expect(find.byKey(const Key('receive_copy_link_button')), findsOneWidget);
    });

    testWidgets(
        'Preenchimento de valor solicitado atualiza dados dinamicamente no QR Code',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            walletStateProvider.overrideWith(
              (ref) => WalletNotifier(WalletRepository())..state = testWallet,
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: ReceivePage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Expande o painel de solicitar valor
      final expansionTileFinder = find.text('Solicitar Valor Específico (Opcional)');
      await tester.ensureVisible(expansionTileFinder);
      await tester.tap(expansionTileFinder);
      await tester.pumpAndSettle();

      // Digita valor solicitado
      final amountInput = find.byKey(const Key('receive_amount_input'));
      expect(amountInput, findsOneWidget);
      await tester.enterText(amountInput, '50,00');
      await tester.pumpAndSettle();

      // Verifica que o QrImageView foi atualizado com a ValueKey contendo a nova URI com amount
      const expectedUri = 'daichain:0x71C634C2447934366130ef50c1E21980327f3B29?amount=50.00';
      expect(find.byKey(const ValueKey('receive_qr_$expectedUri')), findsOneWidget);
    });
  });
}
