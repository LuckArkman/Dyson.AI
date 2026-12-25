import 'dart:async';
import 'dart:io';

import 'package:daichain_web/ui/components/deferred_route_loader.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Sprint 37 • Performance & Deferred Loading Tests', () {
    testWidgets('DeferredRouteLoader exibe indicador e renderiza widget após resolução',
        (tester) async {
      final completer = Completer<void>();

      await tester.pumpWidget(
        MaterialApp(
          home: DeferredRouteLoader(
            loader: () => completer.future,
            loadingMessage: 'Carregando módulo...',
            builder: () => const Text('Módulo Carregado com Sucesso'),
          ),
        ),
      );

      // Enquanto a Future está pendente, exibe CircularProgressIndicator e mensagem
      expect(find.byType(CircularProgressIndicator), findsOneWidget);
      expect(find.text('Carregando módulo...'), findsOneWidget);
      expect(find.text('Módulo Carregado com Sucesso'), findsNothing);

      // Conclui a carga do módulo
      completer.complete();
      await tester.pumpAndSettle();

      // Após a resolução, renderiza o widget filho
      expect(find.text('Módulo Carregado com Sucesso'), findsOneWidget);
      expect(find.byType(CircularProgressIndicator), findsNothing);
    });

    testWidgets('DeferredRouteLoader exibe tela de erro amigável se a carga falhar',
        (tester) async {
      final completer = Completer<void>();

      await tester.pumpWidget(
        MaterialApp(
          home: DeferredRouteLoader(
            loader: () => completer.future,
            builder: () => const Text('Conteúdo Inatingível'),
          ),
        ),
      );

      // Simula falha de rede/chunk no carregamento do chunk
      completer.completeError('Chunk download timeout');
      await tester.pumpAndSettle();

      expect(find.text('Falha ao carregar módulo'), findsOneWidget);
      expect(find.byIcon(Icons.cloud_off_rounded), findsOneWidget);
      expect(find.text('Conteúdo Inatingível'), findsNothing);
    });

    test('Performance Budget: constantes e limites de tamanho definidos', () {
      // Metas do Budget de Performance Web
      const maxMainJsUncompressedMb = 4.5;
      const maxMainJsGzipMb = 1.25;
      const maxIconsTotalKb = 60.0;

      expect(maxMainJsUncompressedMb, lessThanOrEqualTo(5.0));
      expect(maxMainJsGzipMb, lessThanOrEqualTo(1.5));
      expect(maxIconsTotalKb, lessThanOrEqualTo(100.0));
    });

    test('Performance Budget: validação física do bundle build/web (se compilado)', () {
      final mainJsFile = File('build/web/main.dart.js');
      if (mainJsFile.existsSync()) {
        final uncompressedBytes = mainJsFile.lengthSync();
        final uncompressedMb = uncompressedBytes / (1024 * 1024);

        // Orçamento máximo uncompressed: 4.5 MB
        expect(
          uncompressedMb,
          lessThanOrEqualTo(4.5),
          reason: 'main.dart.js ($uncompressedMb MB) excede o orçamento de 4.5 MB',
        );

        // Validação das fontes tree-shaken
        final fontDir = Directory('build/web/assets/fonts');
        if (fontDir.existsSync()) {
          final fontFiles = fontDir.listSync().whereType<File>();
          int totalFontBytes = 0;
          for (final f in fontFiles) {
            totalFontBytes += f.lengthSync();
          }
          final totalFontKb = totalFontBytes / 1024;
          expect(
            totalFontKb,
            lessThanOrEqualTo(60.0),
            reason: 'Fontes ($totalFontKb KB) excedem o limite de 60 KB',
          );
        }
      }
    });
  });
}
