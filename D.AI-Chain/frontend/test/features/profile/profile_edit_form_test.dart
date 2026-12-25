import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/features/profile/profile_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _MockProfileEditNotifier extends StateNotifier<AuthState>
    implements AuthNotifier {
  _MockProfileEditNotifier(super.initialState);

  bool updateProfileCalled = false;
  String? updatedPersonalName;
  String? updatedUserName;
  String? updatedNickname;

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
  }) async {
    updateProfileCalled = true;
    updatedPersonalName = personalName;
    updatedUserName = userName;
    updatedNickname = nickname;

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
      'ProfilePage fluxo de edição salva campos PersonalName, UserName e Nickname e reflete na visualização (AC Sprint 08)',
      (tester) async {
    tester.view.physicalSize = const Size(1280, 900);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() => tester.view.resetPhysicalSize());

    final notifier = _MockProfileEditNotifier(
      const AuthState(
        status: AuthStatus.authenticated,
        token: 'active_token',
        user: {
          'PersonalName': 'Carlos Santana',
          'Email': 'carlos@santana.io',
          'UserName': 'carloss',
          'Nickname': 'Santana',
          'WalletAddress': '0x71C634C2447934366130ef50c1E21980327f3B29',
          'Id': 'usr-carlos-123',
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

    // 1. Verifica estado inicial em modo leitura
    expect(find.text('Carlos Santana'), findsWidgets);
    expect(find.text('@carloss'), findsOneWidget);
    expect(find.text('Santana'), findsOneWidget);

    // 2. Clica no botão "Editar Perfil"
    final editButton = find.byKey(const Key('profile_edit_button'));
    expect(editButton, findsOneWidget);
    await tester.ensureVisible(editButton);
    await tester.tap(editButton);
    await tester.pumpAndSettle();

    // 3. Verifica abertura do formulário
    expect(find.text('Editar Dados Cadastrais'), findsOneWidget);
    final nameField = find.byKey(const Key('profile_personal_name_field'));
    final userField = find.byKey(const Key('profile_username_field'));
    final nickField = find.byKey(const Key('profile_nickname_field'));

    expect(nameField, findsOneWidget);
    expect(userField, findsOneWidget);
    expect(nickField, findsOneWidget);

    // 4. Limpa e digita novo nome válido
    await tester.enterText(nameField, 'Carlos Santana Jr');
    await tester.enterText(userField, 'carlossantana_dev');
    await tester.enterText(nickField, 'CJ');
    await tester.pumpAndSettle();

    // 5. Clica em "Salvar Alterações"
    final saveButton = find.byKey(const Key('profile_save_button'));
    await tester.ensureVisible(saveButton);
    await tester.tap(saveButton);
    await tester.pumpAndSettle();

    // 6. Confirma chamada ao notifier e retorno ao modo leitura com dados atualizados
    expect(notifier.updateProfileCalled, isTrue);
    expect(notifier.updatedPersonalName, 'Carlos Santana Jr');
    expect(notifier.updatedUserName, 'carlossantana_dev');
    expect(notifier.updatedNickname, 'CJ');

    // Confirma mensagem de sucesso
    expect(find.text('Perfil atualizado com sucesso!'), findsOneWidget);

    // Confirma que os novos valores aparecem na tela de visualização
    expect(find.text('Carlos Santana Jr'), findsWidgets);
    expect(find.text('@carlossantana_dev'), findsOneWidget);
    expect(find.text('CJ'), findsOneWidget);
  });

  testWidgets('ProfilePage cancelamento de edição restaura modo de visualização',
      (tester) async {
    tester.view.physicalSize = const Size(1280, 900);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() => tester.view.resetPhysicalSize());

    final notifier = _MockProfileEditNotifier(
      const AuthState(
        status: AuthStatus.authenticated,
        token: 'active_token',
        user: {
          'PersonalName': 'Ada Lovelace',
          'Email': 'ada@lovelace.org',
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

    // Entra no modo de edição
    final editButton = find.byKey(const Key('profile_edit_button'));
    await tester.ensureVisible(editButton);
    await tester.tap(editButton);
    await tester.pumpAndSettle();
    expect(find.text('Editar Dados Cadastrais'), findsOneWidget);

    // Modifica o campo
    await tester.enterText(
        find.byKey(const Key('profile_personal_name_field')), 'Texto Modificado');

    // Clica em Cancelar
    final cancelButton = find.byKey(const Key('profile_cancel_button'));
    await tester.ensureVisible(cancelButton);
    await tester.tap(cancelButton);
    await tester.pumpAndSettle();

    // Volta ao modo de leitura sem chamar updateProfile
    expect(find.text('Editar Dados Cadastrais'), findsNothing);
    expect(notifier.updateProfileCalled, isFalse);
    expect(find.text('Ada Lovelace'), findsWidgets);
  });

  testWidgets('ProfilePage validação impede salvar com PersonalName vazio',
      (tester) async {
    tester.view.physicalSize = const Size(1280, 900);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() => tester.view.resetPhysicalSize());

    final notifier = _MockProfileEditNotifier(
      const AuthState(
        status: AuthStatus.authenticated,
        token: 'active_token',
        user: {'PersonalName': 'Marie Curie', 'Email': 'marie@curie.fr'},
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

    final editButton = find.byKey(const Key('profile_edit_button'));
    await tester.ensureVisible(editButton);
    await tester.tap(editButton);
    await tester.pumpAndSettle();

    // Limpa o nome para deixá-lo vazio
    await tester.enterText(
        find.byKey(const Key('profile_personal_name_field')), ' ');

    final saveButton = find.byKey(const Key('profile_save_button'));
    await tester.ensureVisible(saveButton);
    await tester.tap(saveButton);
    await tester.pumpAndSettle();

    expect(find.text('Informe um nome com ao menos 2 caracteres'), findsOneWidget);
    expect(notifier.updateProfileCalled, isFalse);
  });
}
