import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/core/security/security_sanitizer.dart';

void main() {
  group('SecuritySanitizer Unit & XSS Hygiene Tests (Sprint 34)', () {
    test('stripHtml remove todas as tags de script e markup HTML', () {
      const malicious = '<script>alert("XSS")</script>Olá Mundo<img src="x" onerror="steal()" />';
      final result = SecuritySanitizer.stripHtml(malicious);

      expect(result, 'alert("XSS")Olá Mundo');
      expect(result.contains('<script>'), isFalse);
      expect(result.contains('<img'), isFalse);
    });

    test('sanitizeText limpa HTML, caracteres de controle e aplica maxLength', () {
      const dirty = '\x00\x08<b>Token de Teste</b>\x1F   ';
      final clean = SecuritySanitizer.sanitizeText(dirty, maxLength: 20);

      expect(clean, 'Token de Teste');
    });

    test('sanitizeUri bloqueia schemas maliciosos como javascript: e data:text/html', () {
      expect(
        SecuritySanitizer.sanitizeUri('javascript:alert(document.cookie)'),
        isEmpty,
      );
      expect(
        SecuritySanitizer.sanitizeUri('data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg=='),
        isEmpty,
      );
      expect(
        SecuritySanitizer.sanitizeUri('vbscript:msgbox("xss")'),
        isEmpty,
      );

      // Esquemas seguros devem ser preservados
      expect(
        SecuritySanitizer.sanitizeUri('https://daichain.org/docs'),
        'https://daichain.org/docs',
      );
      expect(
        SecuritySanitizer.sanitizeUri('ipfs://QmZtmD2qtQgXU6BumA1A9A4XkQ7wN5nS5X47'),
        'ipfs://QmZtmD2qtQgXU6BumA1A9A4XkQ7wN5nS5X47',
      );
      expect(
        SecuritySanitizer.sanitizeUri('/wallet/nfts'),
        '/wallet/nfts',
      );
    });

    test('hasMaliciousPayload detecta vetores de injeção comuns', () {
      expect(SecuritySanitizer.hasMaliciousPayload('<script>'), isTrue);
      expect(SecuritySanitizer.hasMaliciousPayload('<iframe src="evil.com">'), isTrue);
      expect(SecuritySanitizer.hasMaliciousPayload('<img src=1 onerror=alert(1)>'), isTrue);
      expect(SecuritySanitizer.hasMaliciousPayload('javascript:void(0)'), isTrue);
      expect(SecuritySanitizer.hasMaliciousPayload('Transferência normal para Bob'), isFalse);
    });

    test('sanitizeAddress normaliza endereço EVM válido e rejeita malformados', () {
      const valid = '0x71C634C2447934366130ef50c1E21980327f3B29';
      expect(
        SecuritySanitizer.sanitizeAddress(valid),
        valid.toLowerCase(),
      );

      expect(SecuritySanitizer.sanitizeAddress('0xinvalid'), isNull);
      expect(SecuritySanitizer.sanitizeAddress('<script>0x71C634...</script>'), isNull);
    });

    testWidgets('TDD: Text widgets renderizam HTML da API como texto puro literal sem interpretar código',
        (tester) async {
      const apiPayloadWithHtml = '<script>window.pwned = true;</script><b>Saldo Crítico</b>';

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: Column(
              children: [
                Text(
                  apiPayloadWithHtml,
                  key: Key('raw_api_text_display'),
                ),
              ],
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final textFinder = find.byKey(const Key('raw_api_text_display'));
      expect(textFinder, findsOneWidget);

      final textWidget = tester.widget<Text>(textFinder);
      // Confirma que a string é mantida como dado de texto puro literal
      expect(textWidget.data, apiPayloadWithHtml);

      // Confirma que o Text widget renderizou o texto na árvore sem quebras e sem tag HTML ativa
      expect(find.text(apiPayloadWithHtml), findsOneWidget);
    });
  });
}
