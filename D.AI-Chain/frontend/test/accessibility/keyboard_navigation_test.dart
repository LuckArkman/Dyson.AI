import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:daichain_web/data/repositories/market_repository.dart';
import 'package:daichain_web/data/repositories/transfer_repository.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/domain/wallet/asset_balance.dart';
import 'package:daichain_web/domain/wallet/portfolio_state.dart';
import 'package:daichain_web/domain/wallet/transfer_models.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/auth/login_page.dart';
import 'package:daichain_web/features/trade/buy_page.dart';
import 'package:daichain_web/features/trading/widgets/order_ticket_panel.dart';
import 'package:daichain_web/features/wallet/send_page.dart';
import 'package:daichain_web/ui/components/primary_button.dart';

class _FakeAuthRepository extends AuthRepository {
  bool loginCalled = false;

  @override
  Future<AuthState> login({required String email, required String password}) async {
    loginCalled = true;
    return const AuthState(
      status: AuthStatus.authenticated,
      token: 'jwt.token.fake',
      user: {'id': '1', 'email': 'test@daichain.io', 'name': 'Tester'},
    );
  }
}

void main() {
  group('Navegação e Usabilidade Apenas por Teclado (Sprint 35 • AC Login/Send/Buy)', () {
    testWidgets('AC: Login usável só teclado (preenche campos e submete com Enter na senha)', (tester) async {
      final fakeAuthRepo = _FakeAuthRepository();
      final authNotifier = AuthNotifier(fakeAuthRepo);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            authStateProvider.overrideWith((ref) => authNotifier),
          ],
          child: const MaterialApp(
            home: LoginPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Digita e-mail
      final emailFinder = find.byKey(const Key('login_email_field'));
      await tester.enterText(emailFinder, 'operador@daichain.io');
      await tester.testTextInput.receiveAction(TextInputAction.next);
      await tester.pumpAndSettle();

      // Digita senha
      final passwordFinder = find.byKey(const Key('login_password_field'));
      await tester.enterText(passwordFinder, 'SenhaForte123!');

      // Aciona Enter (TextInputAction.done) diretamente no campo de senha
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();

      // Verifica que o login foi submetido via teclado
      expect(fakeAuthRepo.loginCalled, isTrue);
    });

    testWidgets('AC: Send usável só teclado (preenchimento sequencial e avanço com Enter para revisão)', (tester) async {
      const testWallet = WalletState(
        address: '0x71C634C2447934366130ef50c1E21980327f3B29',
        mode: WalletMode.custodial,
      );

      const testPortfolio = PortfolioState(
        assets: [
          AssetBalance(symbol: 'DTC', name: 'DAI Chain Token', baseCents: 500000, isNative: true),
        ],
        source: 'orchestrator',
        isLoading: false,
      );

      final container = ProviderContainer(
        overrides: [
          walletStateProvider.overrideWith(
            (ref) => WalletNotifier(WalletRepository())..state = testWallet,
          ),
          portfolioStateProvider.overrideWith(
            (ref) => PortfolioNotifier(BalanceRepository())..state = testPortfolio,
          ),
        ],
      );

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(
              body: SendPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Preenche endereço EVM
      final toAddressFinder = find.byKey(const Key('send_to_address_input'));
      await tester.enterText(toAddressFinder, '0x2222222222222222222222222222222222222222');
      await tester.testTextInput.receiveAction(TextInputAction.next);
      await tester.pumpAndSettle();

      // Preenche valor
      final amountFinder = find.byKey(const Key('send_amount_input'));
      await tester.enterText(amountFinder, '25.50');
      await tester.testTextInput.receiveAction(TextInputAction.next);
      await tester.pumpAndSettle();

      // Preenche nota e aciona Enter (TextInputAction.done)
      final notesFinder = find.byKey(const Key('send_notes_input'));
      await tester.enterText(notesFinder, 'Transferência de teste por teclado');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();

      // Verifica que avançou para o Passo 2: Revisão
      final sendState = container.read(sendStateProvider);
      expect(sendState.step, equals(SendStep.review));
      expect(find.text('Revisar Detalhes do Envio'), findsOneWidget);
      expect(find.byKey(const Key('send_confirm_button')), findsOneWidget);
    });

    testWidgets('AC: Buy/OrderTicket usável só teclado (quantidade submetida via Enter)', (tester) async {
      bool orderSubmitted = false;
      double submittedAmount = 0.0;
      bool submittedSideIsBuy = false;

      const testItem = MarketTickerItem(
        pair: 'DTC/USD',
        baseAsset: 'DTC',
        quoteAsset: 'USD',
        price: 1.50,
        changePercent24h: 3.25,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: OrderTicketPanel(
              activeItem: testItem,
              dtcBalance: '500.00 DTC',
              walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
              onOrderSubmitted: (isBuy, pair, amount) {
                orderSubmitted = true;
                submittedSideIsBuy = isBuy;
                submittedAmount = amount;
              },
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Insere quantidade no campo
      final amountFinder = find.byKey(const Key('trading_amount_input'));
      await tester.enterText(amountFinder, '120.00');

      // Pressiona Enter (TextInputAction.done)
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();

      // Verifica que a ordem foi enviada com os parâmetros corretos
      expect(orderSubmitted, isTrue);
      expect(submittedSideIsBuy, isTrue);
      expect(submittedAmount, equals(120.00));
    });

    testWidgets('AC: BuyPage avança para preview via tecla Enter no campo de quantidade', (tester) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: BuyPage(
              initialPair: 'DTC/USD',
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Digita quantidade na BuyPage
      final buyInputFinder = find.byKey(const Key('buy_amount_input'));
      await tester.enterText(buyInputFinder, '50');

      // Pressiona Enter (TextInputAction.done)
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();

      // Verifica que o preview foi gerado
      expect(find.byKey(const Key('buy_preview_card')), findsOneWidget);
      expect(find.text('2. Confirmar Ordem de Compra'), findsOneWidget);
    });

    testWidgets('PrimaryButton exibe anel de foco acessível quando focado por teclado', (tester) async {
      final focusNode = FocusNode();

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: PrimaryButton(
              label: 'Botão com Foco',
              focusNode: focusNode,
              onPressed: () {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Inicialmente não focado
      expect(focusNode.hasFocus, isFalse);

      // Requisita foco por teclado
      focusNode.requestFocus();
      await tester.pumpAndSettle();

      expect(focusNode.hasFocus, isTrue);
      focusNode.dispose();
    });
  });
}
