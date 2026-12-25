import 'package:daichain_web/app/daichain_web_app.dart';
import 'package:daichain_web/app/router.dart';
import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/features/legal/legal_document.dart';
import 'package:daichain_web/features/legal/legal_footer.dart';
import 'package:daichain_web/features/legal/legal_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeUnauthNotifier extends StateNotifier<AuthState>
    implements AuthNotifier {
  _FakeUnauthNotifier()
      : super(const AuthState(status: AuthStatus.unauthenticated));

  @override
  void clearError() {}

  @override
  Future<bool> fetchProfile() async => false;

  @override
  Future<bool> login(String email, String password) async => false;

  @override
  void logout() {}

  @override
  Future<bool> register({
    required String name,
    required String email,
    required String password,
    String? walletAddress,
  }) async =>
      false;

  @override
  Future<bool> updateProfile({
    required String personalName,
    String? userName,
    String? nickname,
  }) async =>
      false;
}

void main() {
  testWidgets(
      'Rotas /legal/* são públicas e acessíveis sem autenticação (AC Sprint 09)',
      (tester) async {
    final container = ProviderContainer(
      overrides: [
        authStateProvider.overrideWith((ref) => _FakeUnauthNotifier()),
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

    // 1. Navega para /legal/terms
    router.go('/legal/terms');
    await tester.pumpAndSettle();
    expect(router.state.uri.path, '/legal/terms');
    expect(find.byType(LegalPage), findsOneWidget);
    expect(find.text('Termos de Uso do Ecossistema DAI Chain'), findsOneWidget);

    // 2. Navega para /legal/privacy
    router.go('/legal/privacy');
    await tester.pumpAndSettle();
    expect(router.state.uri.path, '/legal/privacy');
    expect(find.text('Política de Privacidade e Proteção de Dados'), findsOneWidget);

    // 3. Navega para /legal/risk
    router.go('/legal/risk');
    await tester.pumpAndSettle();
    expect(router.state.uri.path, '/legal/risk');
    expect(find.text('Declaração e Aviso de Riscos de Ativos Digitais'), findsOneWidget);
  });

  testWidgets(
      'LegalPage alterna documentos via chips de navegação e exibe versão v0',
      (tester) async {
    await tester.pumpWidget(
      const MaterialApp(
        home: LegalPage(initialSlug: 'terms'),
      ),
    );
    await tester.pumpAndSettle();

    // 1. Inicia em Termos de Uso
    expect(find.text('Termos de Uso do Ecossistema DAI Chain'), findsOneWidget);
    expect(find.text('v0 (Preliminar)'), findsWidgets);
    expect(find.textContaining('Outubro de 2026'), findsWidgets);

    // 2. Clica no chip de Privacidade
    await tester.tap(find.byKey(const Key('legal_tab_privacy')));
    await tester.pumpAndSettle();
    expect(find.text('Política de Privacidade e Proteção de Dados'), findsOneWidget);
    expect(find.textContaining('Coleta Mínima de Informações'), findsOneWidget);

    // 3. Clica no chip de Aviso de Riscos
    await tester.tap(find.byKey(const Key('legal_tab_risk')));
    await tester.pumpAndSettle();
    expect(find.text('Declaração e Aviso de Riscos de Ativos Digitais'), findsOneWidget);
    expect(find.textContaining('Volatilidade e Variação de Preços'), findsOneWidget);
  });

  testWidgets('LegalFooter renderiza links com versionamento v0 (AC Sprint 09)',
      (tester) async {
    await tester.pumpWidget(
      const MaterialApp(
        home: Scaffold(
          body: LegalFooter(),
        ),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('footer_link_terms')), findsOneWidget);
    expect(find.byKey(const Key('footer_link_privacy')), findsOneWidget);
    expect(find.byKey(const Key('footer_link_risk')), findsOneWidget);
    expect(find.text('Versão Legal v0'), findsOneWidget);
    expect(find.text('© 2026 Aethom / DAI Chain'), findsOneWidget);
  });

  test('LegalDocument.fromSlug retorna documento correspondente ou fallback terms', () {
    expect(LegalDocument.fromSlug('terms').slug, 'terms');
    expect(LegalDocument.fromSlug('privacy').slug, 'privacy');
    expect(LegalDocument.fromSlug('risk').slug, 'risk');
    expect(LegalDocument.fromSlug('unknown_slug').slug, 'terms');
    expect(LegalDocument.fromSlug(null).slug, 'terms');
  });
}
