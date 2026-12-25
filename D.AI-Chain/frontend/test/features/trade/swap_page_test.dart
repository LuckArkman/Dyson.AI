import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:go_router/go_router.dart';

import 'package:daichain_web/features/common/feature_unavailable_page.dart';

void main() {
  group('Swap Page & Unavailable Surface Tests (Sprint 29 • T08/T09 / AMM Gap)', () {
    Widget buildSwapApp({String initialLocation = '/swap', void Function(String)? onNavigate}) {
      final router = GoRouter(
        initialLocation: initialLocation,
        routes: [
          GoRoute(
            path: '/swap',
            builder: (context, state) => FeatureUnavailablePage.swap(),
          ),
          GoRoute(
            path: '/trade/swap',
            builder: (context, state) => FeatureUnavailablePage.swap(),
          ),
          GoRoute(
            path: '/trade',
            builder: (context, state) {
              onNavigate?.call('/trade');
              return const Scaffold(
                body: Center(child: Text('Mercado Spot Oficial da DAI Chain')),
              );
            },
          ),
        ],
      );

      return ProviderScope(
        child: MaterialApp.router(
          routerConfig: router,
        ),
      );
    }

    testWidgets('Acessar /swap renderiza FeatureUnavailablePage com dados honestos de T08/T09', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildSwapApp(initialLocation: '/swap'));
      await tester.pumpAndSettle();

      // Verifica elementos visuais e badges
      expect(find.byKey(const Key('feature_unavailable_swap')), findsOneWidget);
      expect(find.text('STATUS: GAP T08/T09'), findsOneWidget);
      expect(find.text('EM BACKLOG'), findsOneWidget);
      expect(find.text('DEX Swap & Pools de Liquidez'), findsOneWidget);
      expect(
        find.text('Módulo AMM descentralizado em especificação e backlog (Fase G)'),
        findsOneWidget,
      );

      // Metadados de engenharia
      expect(find.textContaining('DAICHAIN-AMM-F02'), findsOneWidget);
      expect(find.textContaining('EVM AMM Router Contract (Fase G)'), findsOneWidget);
      expect(find.textContaining('Automated Market Maker (AMM)'), findsOneWidget);
    });

    testWidgets('Acessar /trade/swap renderiza a mesma página honesta de indisponibilidade', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildSwapApp(initialLocation: '/trade/swap'));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('feature_unavailable_swap')), findsOneWidget);
      expect(find.text('DEX Swap & Pools de Liquidez'), findsOneWidget);
    });

    testWidgets('AC CRÍTICO: Nenhum caminho executa swap fake ou simula liquidação', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(buildSwapApp(initialLocation: '/swap'));
      await tester.pumpAndSettle();

      // Sem botões que simulem swap
      expect(find.text('Confirmar Swap'), findsNothing);
      expect(find.text('Executar Troca'), findsNothing);
      expect(find.text('Prover Liquidez'), findsNothing);
      expect(find.byKey(const Key('fake_swap_button')), findsNothing);
    });

    testWidgets('Botão primário redireciona o usuário para o Mercado Spot (/trade)', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      String? navigated;
      await tester.pumpWidget(
        buildSwapApp(
          initialLocation: '/swap',
          onNavigate: (route) => navigated = route,
        ),
      );
      await tester.pumpAndSettle();

      final actionButton = find.text('Ir para Mercado Spot');
      expect(actionButton, findsOneWidget);

      await tester.ensureVisible(actionButton);
      await tester.tap(actionButton);
      await tester.pumpAndSettle();

      expect(navigated, '/trade');
      expect(find.text('Mercado Spot Oficial da DAI Chain'), findsOneWidget);
    });
  });
}
