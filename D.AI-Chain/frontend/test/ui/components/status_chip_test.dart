import 'package:daichain_web/domain/tx/transaction_status.dart';
import 'package:daichain_web/ui/components/status_chip.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets('StatusChip renderiza status liquidado com label correta',
      (tester) async {
    await tester.pumpWidget(
      const MaterialApp(
        home: Scaffold(
          body: StatusChip(status: TransactionStatus.settled),
        ),
      ),
    );

    expect(find.text('Liquidada'), findsOneWidget);
    expect(find.byKey(const ValueKey('tx_status_chip_settled')), findsOneWidget);
  });

  testWidgets('StatusChip renderiza todos os status sem falha', (tester) async {
    for (final status in TransactionStatus.values) {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: StatusChip(status: status),
          ),
        ),
      );
      expect(find.text(status.label), findsOneWidget);
    }
  });
}
