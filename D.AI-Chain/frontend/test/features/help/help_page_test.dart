import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/features/help/help_page.dart';

void main() {
  group('HelpPage (FAQ & Suporte) Tests', () {
    testWidgets('renders header, search bar, categories and initial FAQ list',
        (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: HelpPage(),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Central de Ajuda & FAQ'), findsOneWidget);
      expect(find.byKey(const Key('help_search_field')), findsOneWidget);
      expect(find.widgetWithText(ChoiceChip, 'Todas'), findsOneWidget);
      expect(find.widgetWithText(ChoiceChip, 'Geral & Rede'), findsOneWidget);
      expect(find.widgetWithText(ChoiceChip, 'Carteira & Chaves'), findsOneWidget);
      expect(find.widgetWithText(ChoiceChip, 'Negociação Spot'), findsOneWidget);

      // Encontra perguntas do catálogo padrão
      expect(find.text('O que é a rede DAI Chain e o token DTC?'), findsOneWidget);
      expect(find.text('Quais modos de carteira são suportados?'), findsOneWidget);
    });

    testWidgets('filters FAQs by search query', (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: HelpPage(),
        ),
      );
      await tester.pumpAndSettle();

      final searchField = find.byKey(const Key('help_search_field'));
      await tester.enterText(searchField, 'alavancagem');
      await tester.pumpAndSettle();

      // Pergunta de negociação deve estar presente
      expect(
        find.text('A plataforma oferece alavancagem, margem ou contratos futuros?'),
        findsOneWidget,
      );
      // Pergunta sobre modos de carteira não deve estar visível
      expect(find.text('Quais modos de carteira são suportados?'), findsNothing);
    });

    testWidgets('filters FAQs by category chip', (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: HelpPage(),
        ),
      );
      await tester.pumpAndSettle();

      final categoryChip = find.byKey(const Key('category_chip_Carteira & Chaves'));
      expect(categoryChip, findsOneWidget);

      await tester.tap(categoryChip);
      await tester.pumpAndSettle();

      expect(find.text('Quais modos de carteira são suportados?'), findsOneWidget);
      expect(find.text('O que é a rede DAI Chain e o token DTC?'), findsNothing);
    });

    testWidgets('displays empty state when search finds no results', (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: HelpPage(),
        ),
      );
      await tester.pumpAndSettle();

      final searchField = find.byKey(const Key('help_search_field'));
      await tester.enterText(searchField, 'termo_inexistente_xyz_12345');
      await tester.pumpAndSettle();

      expect(find.text('Nenhum artigo encontrado'), findsOneWidget);
    });

    testWidgets('expands FAQ item to reveal detailed answer', (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: HelpPage(),
        ),
      );
      await tester.pumpAndSettle();

      final tile = find.byKey(const Key('faq_tile_faq-01'));
      expect(tile, findsOneWidget);

      // Clicar para expandir
      await tester.tap(tile);
      await tester.pumpAndSettle();

      expect(find.textContaining('Proof of Authority (PoA)'), findsOneWidget);
      expect(find.textContaining('Chain ID 0xAE7 / 2791'), findsOneWidget);
    });
  });
}
