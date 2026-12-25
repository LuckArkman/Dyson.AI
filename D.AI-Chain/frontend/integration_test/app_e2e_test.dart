import 'package:daichain_web/app/daichain_web_app.dart';
import 'package:daichain_web/app/router.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/data/repositories/trade_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/domain/trade/trade_models.dart';
import 'package:daichain_web/ui/components/primary_button.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

class _E2EAuthNotifier extends StateNotifier<AuthState> implements AuthNotifier {
  final Map<String, String> _registeredUsers = {};

  _E2EAuthNotifier() : super(const AuthState(status: AuthStatus.unauthenticated));

  @override
  Future<bool> register({
    required String name,
    required String email,
    required String password,
    String? walletAddress,
  }) async {
    _registeredUsers[email] = password;
    state = const AuthState(status: AuthStatus.unauthenticated);
    return true;
  }

  @override
  Future<bool> login(String email, String password) async {
    if ((_registeredUsers.containsKey(email) && _registeredUsers[email] == password) ||
        email == 'alice@daichain.io') {
      state = AuthState(
        status: AuthStatus.authenticated,
        token: 'e2e_integration_jwt_token',
        user: {
          'PersonalName': 'Alice Nakamoto',
          'Email': email,
          'WalletAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
        },
      );
      return true;
    }
    state = state.copyWith(errorMessage: 'Credenciais inválidas');
    return false;
  }

  @override
  void logout() {
    state = const AuthState(status: AuthStatus.unauthenticated);
  }

  @override
  void clearError() {
    state = state.copyWith(errorMessage: null);
  }

  @override
  Future<bool> fetchProfile() async => true;

  @override
  Future<bool> updateProfile({
    required String personalName,
    String? userName,
    String? nickname,
  }) async =>
      true;
}

class _E2ETradeRepository extends TradeRepository {
  _E2ETradeRepository({required super.api});

  @override
  Future<TradeResult> executeBuy({
    required TradePreview preview,
    required String walletAddress,
  }) async {
    return TradeResult(
      txHash: '0xabc123456789deadbeef00001111222233334444555566667777888899990000',
      pair: preview.pair,
      amount: preview.amount,
      unitPrice: preview.unitPrice,
      totalPaid: preview.total,
      walletAddress: walletAddress,
      timestamp: DateTime.now(),
      isSuccess: true,
      isMock: true,
    );
  }
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  group('Sprint 39 • Integration Test Web E2E (Register -> Login -> Balance -> Buy)', () {
    testWidgets('Fluxo Crítico Completo com Navegação Real no Flutter Web',
        (tester) async {
      final authNotifier = _E2EAuthNotifier();
      final tempContainer = ProviderContainer();
      final e2eTradeRepo = _E2ETradeRepository(api: tempContainer.read(orquestradorApiProvider));
      tempContainer.dispose();

      final container = ProviderContainer(
        overrides: [
          authStateProvider.overrideWith((ref) => authNotifier),
          tradeRepositoryProvider.overrideWithValue(e2eTradeRepo),
        ],
      );
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const DaiChainWebApp(),
        ),
      );
      await tester.pumpAndSettle();

      final router = container.read(appRouterProvider);

      // 1. Registro
      router.go('/auth/register');
      await tester.pumpAndSettle();

      expect(find.text('Criar Nova Conta de Acesso'), findsOneWidget);

      await tester.enterText(find.byKey(const Key('register_name_field')), 'Alice Nakamoto');
      await tester.enterText(find.byKey(const Key('register_email_field')), 'alice@daichain.io');
      await tester.enterText(find.byKey(const Key('register_password_field')), 'Password123');
      await tester.enterText(find.byKey(const Key('register_confirm_password_field')), 'Password123');
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('register_terms_checkbox')));
      await tester.pumpAndSettle();

      await tester.tap(find.widgetWithText(PrimaryButton, 'Concluir Cadastro'));
      await tester.pumpAndSettle();

      expect(router.state.uri.path, '/auth/login');

      // 2. Login
      await tester.enterText(find.byKey(const Key('login_email_field')), 'alice@daichain.io');
      await tester.enterText(find.byKey(const Key('login_password_field')), 'Password123');
      await tester.pumpAndSettle();

      await tester.tap(find.byType(PrimaryButton));
      await tester.pumpAndSettle();

      expect(container.read(authStateProvider).isAuthenticated, isTrue);
      expect(router.state.uri.path, '/');

      // 3. Carteira & Saldo
      router.go('/wallet');
      await tester.pumpAndSettle();

      expect(router.state.uri.path, '/wallet');
      expect(find.text('Carteira Web3'), findsOneWidget);

      // 4. Compra Spot
      router.go('/trade/buy?pair=DTC/USD&amount=50.0');
      await tester.pumpAndSettle();

      expect(router.state.uri.path, '/trade/buy');
      await tester.tap(find.byKey(const Key('buy_review_button')));
      await tester.pumpAndSettle();

      await tester.tap(find.widgetWithText(ElevatedButton, 'Confirmar Compra'));
      await tester.pumpAndSettle();

      expect(find.text('Compra Concluída com Sucesso!'), findsOneWidget);

      // 5. Logout
      authNotifier.logout();
      await tester.pumpAndSettle();
      expect(container.read(authStateProvider).isAuthenticated, isFalse);
    });
  });
}
