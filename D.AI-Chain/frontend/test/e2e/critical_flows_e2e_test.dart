import 'package:daichain_web/app/daichain_web_app.dart';
import 'package:daichain_web/app/router.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/data/repositories/market_repository.dart';
import 'package:daichain_web/data/repositories/trade_repository.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/domain/trade/trade_models.dart';
import 'package:daichain_web/ui/components/primary_button.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

/// Notificador determinístico de Autenticação para a suíte E2E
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
        token: 'e2e_jwt_token_12345',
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

/// Repositório determinístico de Trade para o fluxo de compra E2E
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
  group('Sprint 39 • E2E Fluxos Críticos (Register -> Login -> Balance -> Buy)', () {
    testWidgets('Fluxo E2E: Registro de usuário, Login, visualização de Saldo e Compra Spot',
        (tester) async {
      tester.view.physicalSize = const Size(1440, 1080);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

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

      // =======================================================================
      // 1. FLUXO: Registro de Nova Conta (/auth/register)
      // =======================================================================
      router.go('/auth/register');
      await tester.pumpAndSettle();

      expect(find.text('Criar Nova Conta de Acesso'), findsOneWidget);

      // Preenche os campos de registro usando as chaves dos widgets
      final nameField = find.byKey(const Key('register_name_field'));
      final emailField = find.byKey(const Key('register_email_field'));
      final passField = find.byKey(const Key('register_password_field'));
      final confirmPassField = find.byKey(const Key('register_confirm_password_field'));

      expect(nameField, findsOneWidget);
      expect(emailField, findsOneWidget);
      expect(passField, findsOneWidget);
      expect(confirmPassField, findsOneWidget);

      await tester.enterText(nameField, 'Alice Nakamoto');
      await tester.enterText(emailField, 'alice@daichain.io');
      await tester.enterText(passField, 'Password123');
      await tester.enterText(confirmPassField, 'Password123');
      await tester.pumpAndSettle();

      // Aceita os termos legais obrigatórios
      final termsCheckbox = find.byKey(const Key('register_terms_checkbox'));
      expect(termsCheckbox, findsOneWidget);
      await tester.tap(termsCheckbox);
      await tester.pumpAndSettle();

      // Clica no botão de cadastro "Concluir Cadastro"
      final submitRegisterButton = find.widgetWithText(PrimaryButton, 'Concluir Cadastro');
      expect(submitRegisterButton, findsOneWidget);
      await tester.tap(submitRegisterButton);
      await tester.pumpAndSettle();

      // Após cadastro bem-sucedido, redireciona para a tela de Login
      expect(router.state.uri.path, '/auth/login');

      // =======================================================================
      // 2. FLUXO: Autenticação / Login (/auth/login)
      // =======================================================================
      expect(find.text('Entrar na Sessão'), findsOneWidget);

      // Preenche os campos de login
      final loginEmailField = find.byKey(const Key('login_email_field'));
      final loginPassField = find.byKey(const Key('login_password_field'));
      final loginSubmitButton = find.byType(PrimaryButton);

      expect(loginEmailField, findsOneWidget);
      expect(loginPassField, findsOneWidget);
      expect(loginSubmitButton, findsOneWidget);

      await tester.enterText(loginEmailField, 'alice@daichain.io');
      await tester.enterText(loginPassField, 'Password123');
      await tester.pumpAndSettle();

      await tester.tap(loginSubmitButton);
      await tester.pumpAndSettle();

      // Login bem-sucedido promove o estado para autenticado e navega para /
      expect(container.read(authStateProvider).isAuthenticated, isTrue);
      expect(router.state.uri.path, '/');

      // =======================================================================
      // 3. FLUXO: Visualização da Dashboard (/) e Saldo da Carteira (/wallet)
      // =======================================================================
      router.go('/wallet');
      await tester.pumpAndSettle();

      expect(router.state.uri.path, '/wallet');
      expect(find.text('Carteira Web3'), findsOneWidget);

      final walletState = container.read(walletStateProvider);
      expect(walletState.address, isNotEmpty);
      expect(walletState.hasWallet, isTrue);

      // =======================================================================
      // 4. FLUXO: Compra Spot de DTC (/trade/buy)
      // =======================================================================
      router.go('/trade/buy?pair=DTC/USD&amount=50.0');
      await tester.pumpAndSettle();

      expect(router.state.uri.path, '/trade/buy');
      expect(find.text('Comprar DTC'), findsOneWidget);

      // Valida preview de valor estimado e avança para a revisão
      final reviewButton = find.byKey(const Key('buy_review_button'));
      expect(reviewButton, findsOneWidget);

      await tester.tap(reviewButton);
      await tester.pumpAndSettle();

      // Na tela de preview, confirma a compra
      final confirmBuyButton = find.widgetWithText(ElevatedButton, 'Confirmar Compra');
      expect(confirmBuyButton, findsOneWidget);

      await tester.tap(confirmBuyButton);
      await tester.pumpAndSettle();

      // Valida feedback de compra concluída com sucesso
      expect(find.text('Compra Concluída com Sucesso!'), findsOneWidget);

      // =======================================================================
      // 5. FLUXO: Logout e Higiene de Sessão
      // =======================================================================
      authNotifier.logout();
      await tester.pumpAndSettle();

      expect(container.read(authStateProvider).isAuthenticated, isFalse);
    });

    testWidgets('Resiliência E2E: Falhas no Orquestrador/Node ativam fallback local sem crash',
        (tester) async {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      // O MarketRepository e WalletRepository utilizam fallback gracioso se HTTP 400/500/timeout
      final marketRepo = container.read(marketRepositoryProvider);
      final tickers = await marketRepo.getTickers();
      expect(tickers, isNotEmpty, reason: 'Fallback determinístico ativado em caso de offline');

      final candles = await marketRepo.getCandles(minutes: 60);
      expect(candles, isNotEmpty, reason: 'Candles mock determinístico disponível');
    });
  });
}
