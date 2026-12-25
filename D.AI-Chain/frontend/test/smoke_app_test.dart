import 'package:daichain_web/app/daichain_web_app.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets('Home exibe marca Aethom / DAI Chain', (tester) async {
    await tester.pumpWidget(
      const ProviderScope(child: DaiChainWebApp()),
    );
    await tester.pumpAndSettle();

    expect(find.textContaining('Aethom'), findsWidgets);
    expect(find.textContaining('DAI Chain'), findsWidgets);
  });
}
