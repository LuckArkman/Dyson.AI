import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/app/router.dart';
import 'package:daichain_web/core/config/maintenance_mode.dart';
import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/features/common/maintenance_page.dart';

class _FakeAuthNotifier extends StateNotifier<AuthState> implements AuthNotifier {
  _FakeAuthNotifier()
      : super(const AuthState(
          status: AuthStatus.authenticated,
          token: 'fake-jwt-token',
          user: {'PersonalName': 'Tester', 'email': 'test@daichain.org'},
        ));

  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}

void main() {
  group('Maintenance Mode Tests', () {
    testWidgets('renders MaintenancePage with default reason and status', (tester) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: MaintenancePage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.textContaining('Manutenção Programada'), findsOneWidget);
      expect(find.textContaining('infraestrutura de validadores da DAI Chain'), findsOneWidget);
      expect(find.textContaining('suporte@daichain.org'), findsOneWidget);
    });

    testWidgets('redirects any route to /maintenance when maintenanceMode is active',
        (tester) async {
      final maintenanceNotifier = MaintenanceNotifier(
        const MaintenanceState(
          isUnderMaintenance: true,
          message: 'Atualização de consenso em andamento',
          estimatedReturn: 'Previsão de retorno em 15 minutos',
        ),
      );

      final container = ProviderContainer(
        overrides: [
          authStateProvider.overrideWith((ref) => _FakeAuthNotifier()),
          maintenanceModeProvider.overrideWith((ref) => maintenanceNotifier),
        ],
      );
      addTearDown(container.dispose);

      final router = container.read(appRouterProvider);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: MaterialApp.router(
            routerConfig: router,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Mesmo tentando navegar para a carteira, o redirect força /maintenance
      expect(router.state.uri.path, '/maintenance');
      expect(find.textContaining('Manutenção Programada'), findsOneWidget);
      expect(find.textContaining('Atualização de consenso em andamento'), findsOneWidget);
      expect(find.textContaining('15 minutos'), findsOneWidget);

      // Desativar a manutenção em tempo de execução
      maintenanceNotifier.setMaintenance(false);
      await tester.pumpAndSettle();

      // Navegar para a carteira agora deve ser permitido
      router.go('/wallet');
      await tester.pumpAndSettle();
      expect(router.state.uri.path, '/wallet');
    });
  });
}
