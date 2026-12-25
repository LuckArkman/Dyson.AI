import 'package:daichain_web/core/storage/onboarding_store.dart';
import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/features/onboarding/onboarding_tour_dialog.dart';
import 'package:daichain_web/features/profile/profile_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeTourAuthNotifier extends StateNotifier<AuthState>
    implements AuthNotifier {
  _FakeTourAuthNotifier()
      : super(const AuthState(
          status: AuthStatus.authenticated,
          token: 'active_token',
          user: {'PersonalName': 'Test User', 'Email': 'test@daichain.io'},
        ));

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

void main() {
  testWidgets(
      'OnboardingTourDialog renderiza os 5 passos e navega de forma acessível (Sprint 08 A07)',
      (tester) async {
    final container = ProviderContainer();

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const MaterialApp(
          home: Scaffold(
            body: OnboardingTourDialog(),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    // 1. Passo 1: Visão Geral
    expect(find.text('VISÃO GERAL'), findsOneWidget);
    expect(find.text('Bem-vindo ao Ecossistema DAI Chain'), findsOneWidget);
    expect(find.byKey(const Key('tour_previous_button')), findsNothing); // Primeiro passo não tem Anterior

    // 2. Avança para Passo 2: Dashboard
    await tester.tap(find.byKey(const Key('tour_next_button')));
    await tester.pumpAndSettle();
    expect(find.text('DASHBOARD'), findsOneWidget);
    expect(find.text('Dashboard e Métricas em Tempo Real'), findsOneWidget);
    expect(find.byKey(const Key('tour_previous_button')), findsOneWidget);

    // 3. Avança para Passo 3: Segurança
    await tester.tap(find.byKey(const Key('tour_next_button')));
    await tester.pumpAndSettle();
    expect(find.text('SEGURANÇA'), findsOneWidget);
    expect(find.text('Custódia Segregada e Segurança Web3'), findsOneWidget);

    // 4. Avança para Passo 4: Mercado
    await tester.tap(find.byKey(const Key('tour_next_button')));
    await tester.pumpAndSettle();
    expect(find.text('MERCADO'), findsOneWidget);
    expect(find.text('Negociação & Marketplace de DTC'), findsOneWidget);

    // 5. Avança para Passo 5: Identidade (Último passo)
    await tester.tap(find.byKey(const Key('tour_next_button')));
    await tester.pumpAndSettle();
    expect(find.text('IDENTIDADE'), findsOneWidget);
    expect(find.text('Perfil Editável & Identidade Pessoal'), findsOneWidget);
    expect(find.text('Concluir Tour'), findsOneWidget);

    // 6. Retorna um passo com Anterior
    await tester.tap(find.byKey(const Key('tour_previous_button')));
    await tester.pumpAndSettle();
    expect(find.text('MERCADO'), findsOneWidget);
  });

  testWidgets(
      'OnboardingTourDialog botão Pular conclui e persiste flag onboardingComplete (AC Sprint 08)',
      (tester) async {
    final container = ProviderContainer();
    expect(container.read(onboardingStateProvider), isFalse);

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: MaterialApp(
          home: Builder(
            builder: (ctx) => Scaffold(
              body: ElevatedButton(
                onPressed: () => OnboardingTourDialog.show(ctx),
                child: const Text('Abrir Tour'),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    // Abre o Tour
    await tester.tap(find.text('Abrir Tour'));
    await tester.pumpAndSettle();
    expect(find.byType(OnboardingTourDialog), findsOneWidget);

    // Clica em Pular
    await tester.tap(find.byKey(const Key('tour_skip_button')));
    await tester.pumpAndSettle();

    // Dialog fechado e flag persistida como true
    expect(find.byType(OnboardingTourDialog), findsNothing);
    expect(container.read(onboardingStateProvider), isTrue);
  });

  testWidgets(
      'ProfilePage botão Tour Guiado reinicia o tour e exibe o diálogo para o usuário',
      (tester) async {
    final store = OnboardingStore(initialCompleted: true);
    final container = ProviderContainer(
      overrides: [
        onboardingStoreProvider.overrideWithValue(store),
        authStateProvider.overrideWith((ref) => _FakeTourAuthNotifier()),
      ],
    );

    // Começa marcado como concluído
    expect(container.read(onboardingStateProvider), isTrue);

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const MaterialApp(
          home: Scaffold(
            body: ProfilePage(),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    // Clica em Tour Guiado
    final tourButton = find.byKey(const Key('profile_restart_tour_button'));
    expect(tourButton, findsOneWidget);
    await tester.tap(tourButton);
    await tester.pumpAndSettle();

    // Diálogo aberto e flag redefinida para permitir nova visualização
    expect(find.byType(OnboardingTourDialog), findsOneWidget);
    expect(find.text('Bem-vindo ao Ecossistema DAI Chain'), findsOneWidget);
  });
}
