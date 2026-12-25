import 'package:daichain_web/ui/components/primary_button.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets('PrimaryButton exibe texto e responde a clique', (tester) async {
    var clicked = false;
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: PrimaryButton(
            label: 'Confirmar',
            onPressed: () => clicked = true,
          ),
        ),
      ),
    );

    expect(find.text('Confirmar'), findsOneWidget);
    await tester.tap(find.byType(PrimaryButton));
    expect(clicked, isTrue);
  });

  testWidgets('PrimaryButton em loading exibe indicador e bloqueia clique',
      (tester) async {
    var clicked = false;
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: PrimaryButton(
            label: 'Processar',
            loading: true,
            onPressed: () => clicked = true,
          ),
        ),
      ),
    );

    expect(find.byType(CircularProgressIndicator), findsOneWidget);
    expect(find.text('Processar'), findsNothing);

    await tester.tap(find.byType(PrimaryButton));
    expect(clicked, isFalse);
  });

  testWidgets('PrimaryButton desabilitado com onPressed null', (tester) async {
    await tester.pumpWidget(
      const MaterialApp(
        home: Scaffold(
          body: PrimaryButton(
            label: 'Desabilitado',
            onPressed: null,
          ),
        ),
      ),
    );

    final button = tester.widget<FilledButton>(find.byType(FilledButton));
    expect(button.onPressed, isNull);
  });
}
