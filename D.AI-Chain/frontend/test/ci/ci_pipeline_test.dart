import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Sprint 38 • CI Pipeline & Regressão Automatizada Tests', () {
    test('Script tool/ci.sh existe, possui cabeçalho bash e inclui todas as etapas obrigatórias',
        () {
      final ciScriptFile = File('tool/ci.sh');
      expect(ciScriptFile.existsSync(), isTrue, reason: 'tool/ci.sh deve existir');

      final content = ciScriptFile.readAsStringSync();

      // Valida shell safety
      expect(content, contains('#!/usr/bin/env bash'));
      expect(content, contains('set -euo pipefail'));

      // Valida as 7 etapas do pipeline
      expect(content, contains('flutter pub get'));
      expect(content, contains('flutter gen-l10n'));
      expect(content, contains('flutter analyze --fatal-infos --fatal-warnings'));
      expect(content, contains('flutter test --coverage'));
      expect(content, contains('flutter build web --release -O4 --no-source-maps'));
      expect(content, contains('test/performance/bundle_size_budget_test.dart'));
      expect(content, contains('audit_bundle_security.sh'));
    });

    test('Workflow GitHub Actions (.github/workflows/frontend-ci.yml) está configurado com PR checks obrigatórios',
        () {
      // Verifica no frontend ou na raiz do repo D.AI-Chain
      final workflowFrontend = File('.github/workflows/frontend-ci.yml');
      final workflowRoot = File('../.github/workflows/frontend-ci.yml');

      expect(
        workflowFrontend.existsSync() || workflowRoot.existsSync(),
        isTrue,
        reason: 'frontend-ci.yml deve existir',
      );

      final content = workflowFrontend.existsSync()
          ? workflowFrontend.readAsStringSync()
          : workflowRoot.readAsStringSync();

      // Gatilhos de branch
      expect(content, contains('push:'));
      expect(content, contains('pull_request:'));
      expect(content, contains('main'));
      expect(content, contains('develop'));

      // Concorrência e cancelamento de builds anteriores
      expect(content, contains('cancel-in-progress: true'));

      // Runner e Actions oficiais
      expect(content, contains('runs-on: ubuntu-latest'));
      expect(content, contains('actions/checkout@v4'));
      expect(content, contains('subosito/flutter-action@v2'));
      expect(content, contains('actions/upload-artifact@v4'));

      // Portões de Qualidade (Gates)
      expect(content, contains('flutter analyze --fatal-infos --fatal-warnings'));
      expect(content, contains('flutter test --coverage'));
      expect(content, contains('flutter build web --release -O4 --no-source-maps'));
      expect(content, contains('tool/audit_bundle_security.sh'));

      // Artefatos obrigatórios
      expect(content, contains('frontend-lcov-coverage'));
      expect(content, contains('frontend-web-release'));
    });

    test('Audit bundle security script (tool/audit_bundle_security.sh) valida sanitização de segredos',
        () {
      final auditScriptFile = File('tool/audit_bundle_security.sh');
      expect(auditScriptFile.existsSync(), isTrue,
          reason: 'audit_bundle_security.sh deve existir para o gate de segurança');

      final content = auditScriptFile.readAsStringSync();
      expect(content, contains('grep'));
      expect(content, contains('PRIVATE KEY'));
    });
  });
}
