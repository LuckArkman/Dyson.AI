import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/features/auth/login_page.dart';
import 'package:daichain_web/ui/components/primary_button.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets('LoginPage renderiza campos de e-mail, senha e botão',
      (tester) async {
    await tester.pumpWidget(
      const ProviderScope(
        child: MaterialApp(
          home: LoginPage(),
        ),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('Entrar na Sessão'), findsOneWidget);
    expect(find.byKey(const Key('login_email_field')), findsOneWidget);
    expect(find.byKey(const Key('login_password_field')), findsOneWidget);
    expect(find.widgetWithText(PrimaryButton, 'Acessar Conta'), findsOneWidget);
    expect(find.textContaining('Cadastre-se'), findsOneWidget);
  });

  testWidgets('LoginPage valida campos vazios e exibe mensagens de erro',
      (tester) async {
    await tester.pumpWidget(
      const ProviderScope(
        child: MaterialApp(
          home: LoginPage(),
        ),
      ),
    );
    await tester.pumpAndSettle();

    await tester.tap(find.widgetWithText(PrimaryButton, 'Acessar Conta'));
    await tester.pumpAndSettle();

    expect(find.text('O e-mail é obrigatório'), findsOneWidget);
    expect(find.text('A senha é obrigatória'), findsOneWidget);
  });

  testWidgets('LoginPage exibe caixa de erro quando authState possui errorMessage',
      (tester) async {
    final container = ProviderContainer(
      overrides: [
        authStateProvider.overrideWith((ref) {
          final notifier = AuthNotifier(AuthRepository());
          notifier.state = const AuthState(
            status: AuthStatus.error,
            errorMessage: 'Credenciais inválidas. Verifique seu e-mail e senha.',
          );
          return notifier;
        }),
      ],
    );

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const MaterialApp(
          home: LoginPage(),
        ),
      ),
    );
    await tester.pumpAndSettle();

    expect(
      find.text('Credenciais inválidas. Verifique seu e-mail e senha.'),
      findsOneWidget,
    );
  });

  testWidgets('LoginPage exibe link Esqueceu a senha? e responde ao toque',
      (tester) async {
    await tester.pumpWidget(
      const ProviderScope(
        child: MaterialApp(
          home: LoginPage(),
        ),
      ),
    );
    await tester.pumpAndSettle();

    final forgotBtn = find.byKey(const Key('login_forgot_password_button'));
    expect(forgotBtn, findsOneWidget);
    expect(find.text('Esqueceu a senha?'), findsOneWidget);

    await tester.tap(forgotBtn);
    await tester.pumpAndSettle();
  });
}

