import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/features/auth/register_page.dart';
import 'package:daichain_web/ui/components/primary_button.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _MockRegisterAuthNotifier extends StateNotifier<AuthState>
    implements AuthNotifier {
  _MockRegisterAuthNotifier() : super(const AuthState());

  bool registerCalled = false;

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
  }) async {
    registerCalled = true;
    state = const AuthState(status: AuthStatus.authenticated, token: 'jwt_mock');
    return true;
  }

  @override
  Future<bool> updateProfile({
    required String personalName,
    String? userName,
    String? nickname,
  }) async =>
      true;
}

void main() {
  testWidgets('RegisterPage renderiza todos os campos do formulário e checkbox legal',
      (tester) async {
    await tester.pumpWidget(
      const ProviderScope(
        child: MaterialApp(
          home: RegisterPage(),
        ),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('Criar Nova Conta de Acesso'), findsOneWidget);
    expect(find.byKey(const Key('register_name_field')), findsOneWidget);
    expect(find.byKey(const Key('register_email_field')), findsOneWidget);
    expect(find.byKey(const Key('register_password_field')), findsOneWidget);
    expect(find.byKey(const Key('register_confirm_password_field')), findsOneWidget);
    expect(find.byKey(const Key('register_wallet_address_field')), findsOneWidget);
    expect(find.byKey(const Key('register_terms_checkbox')), findsOneWidget);
    expect(find.textContaining('Termos de Uso'), findsWidgets);
    expect(find.widgetWithText(PrimaryButton, 'Concluir Cadastro'), findsOneWidget);
  });

  testWidgets('RegisterPage valida divergência entre senha e confirmação',
      (tester) async {
    await tester.pumpWidget(
      const ProviderScope(
        child: MaterialApp(
          home: RegisterPage(),
        ),
      ),
    );
    await tester.pumpAndSettle();

    await tester.enterText(
      find.byKey(const Key('register_name_field')),
      'Alice Bob',
    );
    await tester.enterText(
      find.byKey(const Key('register_email_field')),
      'alice@test.com',
    );
    await tester.enterText(
      find.byKey(const Key('register_password_field')),
      'senha123',
    );
    await tester.enterText(
      find.byKey(const Key('register_confirm_password_field')),
      'senha456',
    );

    final button = find.widgetWithText(PrimaryButton, 'Concluir Cadastro');
    await tester.ensureVisible(button);
    await tester.tap(button);
    await tester.pumpAndSettle();

    expect(find.text('As senhas não coincidem'), findsOneWidget);
  });

  testWidgets('RegisterPage exige aceite dos termos antes de submeter (AC Sprint 09)',
      (tester) async {
    final notifier = _MockRegisterAuthNotifier();

    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          authStateProvider.overrideWith((ref) => notifier),
        ],
        child: const MaterialApp(
          home: RegisterPage(),
        ),
      ),
    );
    await tester.pumpAndSettle();

    await tester.enterText(
      find.byKey(const Key('register_name_field')),
      'Alice Silva',
    );
    await tester.enterText(
      find.byKey(const Key('register_email_field')),
      'alice@daichain.io',
    );
    await tester.enterText(
      find.byKey(const Key('register_password_field')),
      'SenhaSegura123',
    );
    await tester.enterText(
      find.byKey(const Key('register_confirm_password_field')),
      'SenhaSegura123',
    );

    // 1. Tenta submeter SEM marcar o checkbox
    final button = find.widgetWithText(PrimaryButton, 'Concluir Cadastro');
    await tester.ensureVisible(button);
    await tester.tap(button);
    await tester.pumpAndSettle();

    // Deve exibir erro e não chamar register
    expect(find.text('Você deve aceitar os termos e avisos de risco para criar sua conta'), findsOneWidget);
    expect(notifier.registerCalled, isFalse);

    // 2. Marca o checkbox e submete novamente
    final checkbox = find.byKey(const Key('register_terms_checkbox'));
    await tester.ensureVisible(checkbox);
    await tester.tap(checkbox);
    await tester.pumpAndSettle();

    await tester.ensureVisible(button);
    await tester.tap(button);
    await tester.pumpAndSettle();

    // Agora o registro deve ter sido chamado com sucesso
    expect(notifier.registerCalled, isTrue);
  });
}
