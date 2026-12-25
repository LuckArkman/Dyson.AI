import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/features/dashboard/dashboard_module.dart';
import 'package:daichain_web/features/dashboard/dashboard_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeAuthNotifier extends StateNotifier<AuthState>
    implements AuthNotifier {
  _FakeAuthNotifier([super.initial = const AuthState()]);

  @override
  void clearError() {}

  @override
  Future<bool> fetchProfile() async => true;

  @override
  Future<bool> login(String email, String password) async => true;

  @override
  void logout() {}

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

class _FakeModule implements DashboardModule {
  const _FakeModule({
    required this.id,
    required this.title,
    required this.priority,
    required this.preferredColumn,
  });

  @override
  final String id;
  @override
  final String title;
  @override
  final int priority;
  @override
  final DashboardColumn preferredColumn;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    return Container(
      key: ValueKey('module_$id'),
      height: 50,
      color: Colors.blue,
      child: Text(title),
    );
  }
}

void main() {
  group('DashboardPage Widget Tests (D01 • Sprint 17)', () {
    testWidgets('Renderiza layout Desktop (2 colunas) em telas largas (>= 900px)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            authStateProvider.overrideWith((ref) => _FakeAuthNotifier(
                  const AuthState(
                    status: AuthStatus.authenticated,
                    user: {'Name': 'Alice Developer'},
                  ),
                )),
          ],
          child: const MaterialApp(
            home: DashboardPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica saudação do usuário no cabeçalho
      expect(find.text('Olá, Alice Developer'), findsOneWidget);

      // Verifica layout desktop de 2 colunas
      expect(find.byKey(const ValueKey('dashboard_desktop_layout')), findsOneWidget);
      expect(find.byKey(const ValueKey('dashboard_mobile_layout')), findsNothing);

      // Módulos presentes
      expect(find.byKey(const ValueKey('balance_hero_card')), findsOneWidget);
      expect(find.byKey(const ValueKey('quick_actions_card')), findsOneWidget);
      expect(find.byKey(const ValueKey('recent_tx_card')), findsOneWidget);
      expect(find.byKey(const ValueKey('market_ticker_card')), findsOneWidget);
    });

    testWidgets('Renderiza layout Mobile (stack vertical) em telas estreitas (< 900px)',
        (tester) async {
      tester.view.physicalSize = const Size(400, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            authStateProvider.overrideWith((ref) => _FakeAuthNotifier(
                  const AuthState(
                    status: AuthStatus.authenticated,
                    user: {'Name': 'Mobile User'},
                  ),
                )),
          ],
          child: const MaterialApp(
            home: DashboardPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica layout mobile de stack vertical
      expect(find.byKey(const ValueKey('dashboard_mobile_layout')), findsOneWidget);
      expect(find.byKey(const ValueKey('dashboard_desktop_layout')), findsNothing);

      // Módulos presentes empilhados verticalmente
      expect(find.byKey(const ValueKey('balance_hero_card')), findsOneWidget);
      expect(find.byKey(const ValueKey('quick_actions_card')), findsOneWidget);
      expect(find.byKey(const ValueKey('recent_tx_card')), findsOneWidget);
      expect(find.byKey(const ValueKey('market_ticker_card')), findsOneWidget);
    });

    testWidgets('Suporta injeção de módulos customizados plugáveis via dashboardModulesProvider',
        (tester) async {
      tester.view.physicalSize = const Size(1200, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final customModules = [
        const _FakeModule(
          id: 'custom_main_1',
          title: 'Custom Main Module',
          priority: 5,
          preferredColumn: DashboardColumn.main,
        ),
        const _FakeModule(
          id: 'custom_side_1',
          title: 'Custom Side Module',
          priority: 15,
          preferredColumn: DashboardColumn.side,
        ),
      ];

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            dashboardModulesProvider.overrideWithValue(customModules),
          ],
          child: const MaterialApp(
            home: DashboardPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const ValueKey('module_custom_main_1')), findsOneWidget);
      expect(find.byKey(const ValueKey('module_custom_side_1')), findsOneWidget);
      expect(find.text('Custom Main Module'), findsOneWidget);
      expect(find.text('Custom Side Module'), findsOneWidget);
    });
  });
}
