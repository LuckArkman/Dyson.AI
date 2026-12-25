import 'package:daichain_web/ui/components/lab_mock_badge.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('LabMockBadge Widget Tests (D04 • Sprint 20)', () {
    testWidgets('Exibe texto padrão de simulação e ícone científico (AC: nunca omitir aviso)',
        (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: LabMockBadge(),
          ),
        ),
      );

      expect(find.text('Simulação Lab • Cotação Mock'), findsOneWidget);
      expect(find.byIcon(Icons.science_outlined), findsOneWidget);
    });

    testWidgets('Exibe versão compacta quando isCompact é true', (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: LabMockBadge(isCompact: true),
          ),
        ),
      );

      expect(find.text('Lab / Mock'), findsOneWidget);
      expect(find.byIcon(Icons.science_outlined), findsOneWidget);
    });

    testWidgets('Exibe tooltip explicativo com mensagem de transparência D04',
        (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: LabMockBadge(),
          ),
        ),
      );

      final tooltip = tester.widget<Tooltip>(find.byType(Tooltip));
      expect(tooltip.message, contains('ambiente de teste/laboratório'));
      expect(tooltip.message, contains('A DAI Chain ainda não possui AMM descentralizado'));
    });
  });
}
