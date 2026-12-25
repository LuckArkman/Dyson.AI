import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/app/router.dart';
import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/features/common/not_found_page.dart';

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
  group('NotFoundPage (404 Route & Deep Link) Tests', () {
    testWidgets('renders 404 title, description and targetUri', (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: NotFoundPage(targetUri: '/rota-inexistente-123'),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('404'), findsOneWidget);
      expect(find.text('Página Não Encontrada'), findsOneWidget);
      expect(find.textContaining('/rota-inexistente-123'), findsOneWidget);
      expect(find.byKey(const Key('not_found_home_button')), findsOneWidget);
      expect(find.byKey(const Key('not_found_wallet_button')), findsOneWidget);
      expect(find.byKey(const Key('not_found_help_button')), findsOneWidget);
    });

    testWidgets('AC: Deep link inválido através do GoRouter redireciona para 404 amigável',
        (tester) async {
      final container = ProviderContainer(
        overrides: [
          authStateProvider.overrideWith((ref) => _FakeAuthNotifier()),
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

      // Navegar para um deep link completamente inválido
      router.go('/qualquer/deep-link/invalido/para/testar-404');
      await tester.pumpAndSettle();

      // AC cumprido: Deve exibir a página 404 amigável com a rota inválida
      expect(find.text('404'), findsOneWidget);
      expect(find.text('Página Não Encontrada'), findsOneWidget);
      expect(find.textContaining('testar-404'), findsOneWidget);

      // Clicar em "Voltar ao Início" deve levar de volta ao Dashboard
      final homeBtn = find.byKey(const Key('not_found_home_button'));
      expect(homeBtn, findsOneWidget);
      await tester.tap(homeBtn);
      await tester.pumpAndSettle();

      // Deve estar na rota '/' (Dashboard)
      expect(router.state.uri.path, '/');
    });

    testWidgets('botão Ir para Carteira na página 404 navega para /wallet', (tester) async {
      final container = ProviderContainer(
        overrides: [
          authStateProvider.overrideWith((ref) => _FakeAuthNotifier()),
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

      router.go('/non-existent-page');
      await tester.pumpAndSettle();

      final walletBtn = find.byKey(const Key('not_found_wallet_button'));
      expect(walletBtn, findsOneWidget);
      await tester.tap(walletBtn);
      await tester.pumpAndSettle();

      expect(router.state.uri.path, '/wallet');
    });
  });
}
