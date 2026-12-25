import 'package:daichain_web/features/common/feature_unavailable_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('FeatureUnavailablePage (A09 / A10)', () {
    testWidgets('renders Password Recovery (A09) with honest copy and backlog ticket',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        MaterialApp(
          home: FeatureUnavailablePage.passwordRecovery(),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica títulos e badges
      expect(find.text('Recuperação de Senha Não Disponível'), findsOneWidget);
      expect(find.text('STATUS: GAP A09'), findsOneWidget);
      expect(find.text('EM BACKLOG'), findsOneWidget);

      // Verifica ausência de promessa de e-mail falso
      expect(find.byType(TextField), findsNothing);
      expect(find.textContaining('Enviamos um e-mail de recuperação'), findsNothing);

      // Verifica dados técnicos de engenharia
      expect(find.textContaining('DAICHAIN-BACKEND-A09'), findsOneWidget);
      expect(find.textContaining('POST /api/Session/recovery'), findsOneWidget);
      expect(find.textContaining('SessionController.cs'), findsOneWidget);

      // Verifica canais legítimos (suporte e seed phrase)
      expect(find.textContaining('suporte@daichain.io'), findsOneWidget);
      expect(find.textContaining('Seed Phrase'), findsOneWidget);

      // Verifica botões de retorno
      expect(find.text('Voltar ao Login'), findsOneWidget);
      expect(find.text('Termos de Uso'), findsOneWidget);
    });

    testWidgets('renders MFA / 2FA (A10) with honest copy and roadmap details',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        MaterialApp(
          home: FeatureUnavailablePage.mfa(),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica títulos e badges
      expect(find.text('Autenticação em Dois Fatores (MFA / 2FA)'), findsOneWidget);
      expect(find.text('STATUS: GAP A10'), findsOneWidget);

      // Verifica ausência de inputs de código 2FA falso
      expect(find.byType(TextField), findsNothing);
      expect(find.textContaining('Digite o código de 6 dígitos'), findsNothing);

      // Verifica dados técnicos
      expect(find.textContaining('DAICHAIN-BACKEND-A10'), findsOneWidget);
      expect(find.textContaining('POST /api/Session/mfa/setup'), findsOneWidget);

      // Verifica botões de ação
      expect(find.text('Voltar às Configurações'), findsOneWidget);
    });
  });
}
