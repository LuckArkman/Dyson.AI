import 'package:daichain_web/app/daichain_web_app.dart';
import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeAuthenticatedNotifier extends StateNotifier<AuthState>
    implements AuthNotifier {
  _FakeAuthenticatedNotifier()
      : super(const AuthState(
          status: AuthStatus.authenticated,
          token: 'mock_jwt_token',
          user: {
            'PersonalName': 'Alice Tester',
            'Email': 'alice@daichain.io',
            'WalletAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
          },
        ));

  @override
  void clearError() {}

  @override
  Future<bool> fetchProfile() async => true;

  @override
  Future<bool> login(String email, String password) async => true;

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
}

void main() {
  Widget buildTestApp() {
    return ProviderScope(
      overrides: [
        authStateProvider.overrideWith((ref) => _FakeAuthenticatedNotifier()),
      ],
      child: const DaiChainWebApp(),
    );
  }

  testWidgets('AppShell no Desktop (>=800px) exibe NavigationRail e Avatar/Email (Sprint 07)',
      (tester) async {
    tester.view.physicalSize = const Size(1280, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() => tester.view.resetPhysicalSize());

    await tester.pumpWidget(buildTestApp());
    await tester.pumpAndSettle();

    expect(find.byType(NavigationRail), findsOneWidget);
    expect(find.byType(NavigationBar), findsNothing);
    // Visual Sprint 07: Avatar e Label do usuário no shell
    expect(find.text('Alice Tester'), findsOneWidget);
    expect(find.byKey(const Key('shell_user_profile_button')), findsOneWidget);
  });

  testWidgets('AppShell no Mobile (<800px) exibe NavigationBar e Botão Perfil',
      (tester) async {
    tester.view.physicalSize = const Size(390, 844);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() => tester.view.resetPhysicalSize());

    await tester.pumpWidget(buildTestApp());
    await tester.pumpAndSettle();

    expect(find.byType(NavigationBar), findsOneWidget);
    expect(find.byType(NavigationRail), findsNothing);
    expect(find.byKey(const Key('mobile_profile_button')), findsOneWidget);
  });

  testWidgets('AppShell navega entre os 4 stubs sem crash (AC Sprint 02)',
      (tester) async {
    tester.view.physicalSize = const Size(1280, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() => tester.view.resetPhysicalSize());

    await tester.pumpWidget(buildTestApp());
    await tester.pumpAndSettle();

    // 1. Dashboard inicial
    expect(find.text('Dashboard'), findsWidgets);

    // 2. Navegar para Carteira (destino index 1)
    await tester.tap(find.text('Carteira'));
    await tester.pumpAndSettle();
    expect(find.text('Carteira Web3'), findsOneWidget);

    // 3. Navegar para Negociação (destino index 2)
    await tester.tap(find.text('Negociação'));
    await tester.pumpAndSettle();
    expect(find.text('Negociação & Marketplace'), findsOneWidget);

    // 4. Navegar para Configurações (destino index 3)
    await tester.tap(find.text('Configurações'));
    await tester.pumpAndSettle();
    expect(find.text('Configurações'), findsWidgets);

    // 5. Retornar ao Dashboard (destino index 0)
    await tester.tap(find.text('Dashboard'));
    await tester.pumpAndSettle();
    expect(find.text('Dashboard'), findsWidgets);
  });

  testWidgets('AppShell exibe botão de notificações e abre /notifications (Sprint 19 • D05)',
      (tester) async {
    tester.view.physicalSize = const Size(1280, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() => tester.view.resetPhysicalSize());

    await tester.pumpWidget(buildTestApp());
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('shell_notifications_button')), findsOneWidget);

    await tester.tap(find.byKey(const Key('shell_notifications_button')));
    await tester.pumpAndSettle();

    expect(find.text('Central de Notificações'), findsOneWidget);
  });
}
