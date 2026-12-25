import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/core/storage/local_contact_store.dart';
import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:daichain_web/data/repositories/contacts_repository.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/contacts/contact.dart';
import 'package:daichain_web/domain/wallet/asset_balance.dart';
import 'package:daichain_web/domain/wallet/portfolio_state.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/contacts/widgets/contact_picker_dialog.dart';
import 'package:daichain_web/features/wallet/send_page.dart';

const _testPortfolio = PortfolioState(
  assets: [
    AssetBalance(
      symbol: 'DTC',
      name: 'DAI Chain Token',
      baseCents: 500000,
      isNative: true,
    ),
  ],
  source: 'orchestrator',
  isLoading: false,
);

class _MockBalanceRepository extends BalanceRepository {
  @override
  Future<PortfolioState> fetchPortfolio(String walletAddress) async {
    return _testPortfolio;
  }
}

void main() {
  group('AC Sprint 30: Integração Send + Contacts (Selecionar contato no Send)', () {
    late LocalContactStore contactStore;
    late ContactsRepository contactRepo;
    const testWallet = WalletState(
      address: '0x71C634C2447934366130ef50c1E21980327f3B29',
      publicKey: '0x04abcdef1234',
      mode: WalletMode.custodial,
    );

    setUp(() {
      contactStore = LocalContactStore(
        storage: InMemoryContactStorage([
          const Contact(
            id: 'c-treasury',
            name: 'Tesouraria DAI Chain',
            address: '0x1111111111111111111111111111111111111111',
            notes: 'Fundo de liquidez',
            favorite: true,
          ),
          const Contact(
            id: 'c-validator',
            name: 'Nó Validador Alfa',
            address: '0x2222222222222222222222222222222222222222',
            notes: 'Staking',
            favorite: false,
          ),
        ]),
        seedIfEmpty: false,
      );
      contactRepo = ContactsRepository(store: contactStore);
    });

    Widget createSendApp({String? initialUri, String? initialToAddress}) {
      final mockBalanceRepo = _MockBalanceRepository();

      return ProviderScope(
        overrides: [
          localContactStoreProvider.overrideWithValue(contactStore),
          contactsRepositoryProvider.overrideWithValue(contactRepo),
          balanceRepositoryProvider.overrideWithValue(mockBalanceRepo),
          walletStateProvider.overrideWith(
            (ref) => WalletNotifier(WalletRepository())..state = testWallet,
          ),
          portfolioStateProvider.overrideWith(
            (ref) => PortfolioNotifier(mockBalanceRepo)..state = _testPortfolio,
          ),
        ],
        child: MaterialApp(
          home: Scaffold(
            body: SendPage(
              initialUri: initialUri,
              initialToAddress: initialToAddress,
            ),
          ),
        ),
      );
    }

    testWidgets('AC Sprint 30: Clicar no botão de contatos abre ContactPickerDialog e seleciona contato para preencher o endereço', (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(createSendApp());
      await tester.pumpAndSettle();

      final addressInputFinder = find.byKey(const Key('send_to_address_input'));
      expect(addressInputFinder, findsOneWidget);

      // Verifica que o campo começa vazio
      final initialInput = tester.widget<TextField>(addressInputFinder);
      expect(initialInput.controller?.text ?? '', isEmpty);

      // Localiza o botão de selecionar contatos no suffixIcon do campo de endereço
      final selectContactBtn = find.byKey(const Key('send_select_contact_button'));
      expect(selectContactBtn, findsOneWidget);

      // Clica no botão de contatos
      await tester.tap(selectContactBtn);
      await tester.pumpAndSettle();

      // Confirma que o ContactPickerDialog foi exibido
      expect(find.byType(ContactPickerDialog), findsOneWidget);
      expect(find.text('Selecionar Contato'), findsOneWidget);
      expect(find.text('Tesouraria DAI Chain'), findsOneWidget);
      expect(find.text('Nó Validador Alfa'), findsOneWidget);

      // Seleciona o contato "Tesouraria DAI Chain"
      final treasuryItem = find.byKey(const Key('contact_item_c-treasury'));
      expect(treasuryItem, findsOneWidget);
      await tester.tap(treasuryItem);
      await tester.pumpAndSettle();

      // Modal deve ter sido fechado
      expect(find.byType(ContactPickerDialog), findsNothing);

      // AC: O campo de endereço de envio foi preenchido com o endereço exato do contato
      final updatedInput = tester.widget<TextField>(addressInputFinder);
      expect(updatedInput.controller?.text, equals('0x1111111111111111111111111111111111111111'));
    });

    testWidgets('SendPage inicializa com initialToAddress preenchido diretamente', (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      const targetAddress = '0x2222222222222222222222222222222222222222';
      await tester.pumpWidget(createSendApp(initialToAddress: targetAddress));
      await tester.pumpAndSettle();

      final addressInputFinder = find.byKey(const Key('send_to_address_input'));
      final input = tester.widget<TextField>(addressInputFinder);
      expect(input.controller?.text, equals(targetAddress));
    });
  });
}
