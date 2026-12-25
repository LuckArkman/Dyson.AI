import 'package:daichain_web/app/daichain_web_app.dart';
import 'package:daichain_web/app/router.dart';
import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _TestAuthNotifier extends StateNotifier<AuthState>
    implements AuthNotifier {
  _TestAuthNotifier([AuthState? initial])
      : super(initial ?? const AuthState(status: AuthStatus.unauthenticated));

  @override
  void clearError() {
    state = state.copyWith(status: AuthStatus.unauthenticated, errorMessage: null);
  }

  @override
  Future<bool> fetchProfile() async => true;

  @override
  Future<bool> login(String email, String password) async {
    state = AuthState(
      status: AuthStatus.authenticated,
      token: 'jwt_mock_token_123',
      user: {
        'PersonalName': 'Tester User',
        'Email': email,
        'WalletAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
      },
    );
    return true;
  }

  @override
  void logout() {
    state = const AuthState(status: AuthStatus.unauthenticated);
  }

  @override
  Future<bool> register({
    required String name,
    required String email,
    required String password,
    String? walletAddress,
  }) async =>
      true;

  @override
  Future<bool> updateProfile({
    required String personalName,
    String? userName,
    String? nickname,
  }) async =>
      true;

  void trigger401SessionExpired() {
    state = const AuthState(
      status: AuthStatus.unauthenticated,
      errorMessage: 'Sessão expirada. Faça login novamente.',
    );
  }
}

void main() {
  testWidgets(
      'AC Sprint 07: Rota protegida (/wallet) redireciona usuário não autenticado para /auth/login?from=%2Fwallet',
      (tester) async {
    final authNotifier = _TestAuthNotifier(
      const AuthState(status: AuthStatus.unauthenticated),
    );

    final container = ProviderContainer(
      overrides: [
        authStateProvider.overrideWith((ref) => authNotifier),
      ],
    );

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const DaiChainWebApp(),
      ),
    );
    await tester.pumpAndSettle();

    final router = container.read(appRouterProvider);

    // Tentar navegar diretamente para rota protegida
    router.go('/wallet');
    await tester.pumpAndSettle();

    // Deve redirecionar para a página de Login com a query param 'from'
    expect(router.state.uri.path, '/auth/login');
    expect(router.state.uri.queryParameters['from'], '/wallet');
    expect(find.text('Acessar Conta'), findsOneWidget);
  });

  testWidgets(
      'AC Sprint 07: Usuário autenticado tem acesso liberado às rotas protegidas (/wallet, /profile)',
      (tester) async {
    final authNotifier = _TestAuthNotifier(
      const AuthState(
        status: AuthStatus.authenticated,
        token: 'active_session_jwt',
        user: {'PersonalName': 'Bob', 'Email': 'bob@daichain.io'},
      ),
    );

    final container = ProviderContainer(
      overrides: [
        authStateProvider.overrideWith((ref) => authNotifier),
      ],
    );

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const DaiChainWebApp(),
      ),
    );
    await tester.pumpAndSettle();

    final router = container.read(appRouterProvider);

    // Navega para /wallet
    router.go('/wallet');
    await tester.pumpAndSettle();
    expect(router.state.uri.path, '/wallet');
    expect(find.text('Carteira Web3'), findsOneWidget);

    // Navega para /profile
    router.go('/profile');
    await tester.pumpAndSettle();
    expect(router.state.uri.path, '/profile');
    expect(find.text('Perfil da Conta'), findsOneWidget);
  });

  testWidgets(
      'AC Sprint 07: Login bem-sucedido via refreshListenable redireciona automaticamente para destino original',
      (tester) async {
    final authNotifier = _TestAuthNotifier(
      const AuthState(status: AuthStatus.unauthenticated),
    );

    final container = ProviderContainer(
      overrides: [
        authStateProvider.overrideWith((ref) => authNotifier),
      ],
    );

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const DaiChainWebApp(),
      ),
    );
    await tester.pumpAndSettle();

    final router = container.read(appRouterProvider);
    router.go('/auth/login?from=%2Ftrade');
    await tester.pumpAndSettle();

    expect(router.state.uri.path, '/auth/login');

    // Executa login
    await authNotifier.login('bob@daichain.io', 'Password123');
    await tester.pumpAndSettle();

    // refreshListenable reavalia rotas e redireciona para o 'from' (/trade)
    expect(router.state.uri.path, '/trade');
    expect(find.text('Negociação & Marketplace'), findsOneWidget);
  });

  testWidgets(
      'AC Sprint 07: Expiração de sessão (401) ou logout redireciona imediatamente usuário autenticado para tela de login',
      (tester) async {
    final authNotifier = _TestAuthNotifier(
      const AuthState(
        status: AuthStatus.authenticated,
        token: 'soon_to_expire_jwt',
        user: {'PersonalName': 'Carol', 'Email': 'carol@daichain.io'},
      ),
    );

    final container = ProviderContainer(
      overrides: [
        authStateProvider.overrideWith((ref) => authNotifier),
      ],
    );

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const DaiChainWebApp(),
      ),
    );
    await tester.pumpAndSettle();

    final router = container.read(appRouterProvider);
    router.go('/profile');
    await tester.pumpAndSettle();
    expect(router.state.uri.path, '/profile');

    // Simula 401 Unauthorized / Token Expiry
    authNotifier.trigger401SessionExpired();
    await tester.pumpAndSettle();

    // Verifica que foi imediatamente ejetado para /auth/login preservando from=/profile
    expect(router.state.uri.path, '/auth/login');
    expect(router.state.uri.queryParameters['from'], '/profile');
  });

  testWidgets(
      'AC Sprint 10: Rotas /auth/recovery e /auth/mfa são acessíveis sem redirecionamento para login',
      (tester) async {
    final authNotifier = _TestAuthNotifier();
    final container = ProviderContainer(
      overrides: [
        authStateProvider.overrideWith((ref) => authNotifier),
      ],
    );

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const DaiChainWebApp(),
      ),
    );
    await tester.pumpAndSettle();

    final router = container.read(appRouterProvider);

    // 1. Testa /auth/recovery
    router.go('/auth/recovery');
    await tester.pumpAndSettle();
    expect(router.state.uri.path, '/auth/recovery');
    expect(find.text('Recuperação de Senha Não Disponível'), findsOneWidget);

    // 2. Testa /auth/mfa
    router.go('/auth/mfa');
    await tester.pumpAndSettle();
    expect(router.state.uri.path, '/auth/mfa');
    expect(find.text('Autenticação em Dois Fatores (MFA / 2FA)'), findsOneWidget);
  });
}

