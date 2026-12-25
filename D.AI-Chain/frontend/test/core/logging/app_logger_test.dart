import 'package:daichain_web/core/logging/app_logger.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('AppLogger Sanitization Tests', () {
    test('Higieniza chave privada hexadecimal de 64 caracteres', () {
      const rawHexKey =
          '4f3edf983ac636a65a842ce7c78d3270f68d507cf770f80a424268e37d5705a1';
      final log = 'Iniciando operação com key: $rawHexKey e conta 0x123';
      final sanitized = AppLogger.sanitize(log);

      expect(sanitized, isNot(contains(rawHexKey)));
      expect(sanitized, contains('[REDACTED_KEY_HEX]'));
      expect(sanitized, contains('conta 0x123'));
    });

    test('Higieniza campos sensíveis em JSON (privateKey, secret, seed)', () {
      const jsonString =
          '{"address": "0xABC", "privateKey": "supersecretkey123", "seed": "apple banana"}';
      final sanitized = AppLogger.sanitize(jsonString);

      expect(sanitized, isNot(contains('supersecretkey123')));
      expect(sanitized, isNot(contains('apple banana')));
      expect(sanitized, contains('"privateKey": "[REDACTED]"'));
      expect(sanitized, contains('"seed": "[REDACTED]"'));
      expect(sanitized, contains('"address": "0xABC"'));
    });

    test('Higieniza token JWT em headers de autorização Bearer', () {
      const authHeader =
          'Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig';
      final sanitized = AppLogger.sanitize(authHeader);

      expect(sanitized, isNot(contains('eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9')));
      expect(sanitized, contains('Bearer [REDACTED_JWT]'));
    });

    test('Logger despacha mensagens higienizadas para o callback', () {
      final messages = <String>[];
      final logger = AppLogger(
        name: 'TestLogger',
        logWriter: (msg, level) => messages.add(msg),
      );

      logger.info('Token: Bearer eyJ12345 e id: 42');
      logger.error('Erro na chave: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef');

      expect(messages.length, equals(2));
      expect(messages[0], contains('[TestLogger] [INFO]'));
      expect(messages[0], isNot(contains('eyJ12345')));
      expect(messages[0], contains('Bearer [REDACTED_JWT]'));

      expect(messages[1], contains('[TestLogger] [ERROR]'));
      expect(messages[1], contains('[REDACTED_KEY_HEX]'));
    });
  });
}
