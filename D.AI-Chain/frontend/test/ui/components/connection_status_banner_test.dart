import 'package:daichain_web/ui/components/connection_status_banner.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('ConnectionStatusBanner Widget Tests (Sprint 19 • D06)', () {
    testWidgets('Exibe mensagem de falta de internet quando isOnline é false',
        (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: ConnectionStatusBanner(
              isOnline: false,
              isApiReachable: false,
            ),
          ),
        ),
      );

      expect(find.textContaining('Sem conexão com a internet'), findsOneWidget);
      expect(find.byIcon(Icons.wifi_off_rounded), findsOneWidget);
    });

    testWidgets('Exibe mensagem de API down quando isOnline é true mas isApiReachable é false',
        (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: ConnectionStatusBanner(
              isOnline: true,
              isApiReachable: false,
            ),
          ),
        ),
      );

      expect(find.textContaining('Nó Orquestrador desconectado (API offline)'),
          findsOneWidget);
      expect(find.byIcon(Icons.cloud_off_rounded), findsOneWidget);
    });

    testWidgets('Botão Reconectar e Dispensar disparam seus respectivos callbacks',
        (tester) async {
      var retryClicked = false;
      var dismissClicked = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ConnectionStatusBanner(
              isOnline: true,
              isApiReachable: false,
              onRetry: () => retryClicked = true,
              onDismiss: () => dismissClicked = true,
            ),
          ),
        ),
      );

      expect(find.byKey(const Key('connection_banner_retry_button')), findsOneWidget);
      expect(find.byKey(const Key('connection_banner_dismiss_button')), findsOneWidget);

      await tester.tap(find.byKey(const Key('connection_banner_retry_button')));
      await tester.pump();
      expect(retryClicked, isTrue);

      await tester.tap(find.byKey(const Key('connection_banner_dismiss_button')));
      await tester.pump();
      expect(dismissClicked, isTrue);
    });

    testWidgets('Exibe CircularProgressIndicator quando isChecking é true',
        (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: ConnectionStatusBanner(
              isOnline: true,
              isApiReachable: false,
              isChecking: true,
              onRetry: null,
            ),
          ),
        ),
      );

      expect(find.byType(CircularProgressIndicator), findsOneWidget);
    });
  });
}
