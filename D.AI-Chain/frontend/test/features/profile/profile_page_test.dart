import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/features/profile/profile_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _MockProfileAuthNotifier extends StateNotifier<AuthState>
    implements AuthNotifier {
  _MockProfileAuthNotifier({
    required AuthState initialState,
  }) : super(initialState);

  bool fetchProfileCalled = false;
  bool logoutCalled = false;

  @override
  void clearError() {}

  @override
  Future<bool> fetchProfile() async {
    fetchProfileCalled = true;
    return true;
  }

  @override
  Future<bool> login(String email, String password) async => true;

  @override
  void logout() {
    logoutCalled = true;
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

  bool updateProfileCalled = false;

  @override
  Future<bool> updateProfile({
    required String personalName,
    String? userName,
    String? nickname,
  }) async {
    updateProfileCalled = true;
    final updated = Map<String, dynamic>.from(state.user ?? {});
    updated['PersonalName'] = personalName;
    updated['name'] = personalName;
    if (userName != null) updated['UserName'] = userName;
    if (nickname != null) updated['Nickname'] = nickname;
    state = state.copyWith(user: updated);
    return true;
  }
}

void main() {
  testWidgets(
      'ProfilePage renderiza dados do perfil (Nome, Email, Endereço de Carteira e ID)',
      (tester) async {
    final notifier = _MockProfileAuthNotifier(
      initialState: const AuthState(
        status: AuthStatus.authenticated,
        token: 'active_token',
        user: {
          'PersonalName': 'Darth Vader',
          'Email': 'vader@empire.galaxy',
          'WalletAddress': '0x5555AAAA5555AAAA5555AAAA5555AAAA5555AAAA',
          'Id': 'usr-empire-999',
        },
      ),
    );

    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          authStateProvider.overrideWith((ref) => notifier),
        ],
        child: const MaterialApp(
          home: Scaffold(
            body: ProfilePage(),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('Perfil da Conta'), findsOneWidget);
    expect(find.text('Darth Vader'), findsWidgets);
    expect(find.text('vader@empire.galaxy'), findsOneWidget);
    expect(find.text('0x5555AAAA5555AAAA5555AAAA5555AAAA5555AAAA'), findsOneWidget);
    expect(find.text('usr-empire-999'), findsOneWidget);
    expect(find.textContaining('Client-Custody'), findsOneWidget);
    expect(notifier.fetchProfileCalled, isTrue);
  });

  testWidgets(
      'ProfilePage botão de atualizar invoca fetchProfile()', (tester) async {
    final notifier = _MockProfileAuthNotifier(
      initialState: const AuthState(
        status: AuthStatus.authenticated,
        token: 'active_token',
        user: {'name': 'Luke Skywalker', 'email': 'luke@rebel.io'},
      ),
    );

    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          authStateProvider.overrideWith((ref) => notifier),
        ],
        child: const MaterialApp(
          home: Scaffold(
            body: ProfilePage(),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    notifier.fetchProfileCalled = false; // Reset após post-frame callback inicial

    final refreshButton = find.byTooltip('Atualizar dados');
    expect(refreshButton, findsOneWidget);

    await tester.tap(refreshButton);
    await tester.pumpAndSettle();

    expect(notifier.fetchProfileCalled, isTrue);
  });

  testWidgets(
      'ProfilePage Encerrar Sessão exibe diálogo e confirmação chama logout()',
      (tester) async {
    final notifier = _MockProfileAuthNotifier(
      initialState: const AuthState(
        status: AuthStatus.authenticated,
        token: 'active_token',
        user: {'name': 'Leia Organa', 'email': 'leia@senate.gov'},
      ),
    );

    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          authStateProvider.overrideWith((ref) => notifier),
        ],
        child: const MaterialApp(
          home: Scaffold(
            body: ProfilePage(),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    // Clica no botão Encerrar Sessão
    final logoutButton = find.widgetWithText(FilledButton, 'Encerrar Sessão');
    expect(logoutButton, findsOneWidget);
    await tester.ensureVisible(logoutButton);
    await tester.tap(logoutButton);
    await tester.pumpAndSettle();

    // Diálogo de confirmação deve estar visível
    expect(find.byType(AlertDialog), findsOneWidget);
    expect(find.text('Deseja realmente sair da sua conta de acesso? As chaves de sessão serão apagadas da memória.'),
        findsOneWidget);

    // Clica em 'Sair' para confirmar
    final confirmExitButton = find.widgetWithText(FilledButton, 'Sair');
    expect(confirmExitButton, findsOneWidget);
    await tester.tap(confirmExitButton);
    await tester.pumpAndSettle();

    expect(notifier.logoutCalled, isTrue);
  });
}
