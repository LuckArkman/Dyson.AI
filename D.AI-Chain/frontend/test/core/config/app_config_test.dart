import 'package:daichain_web/core/config/app_config.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('AppConfig Tests', () {
    tearDown(() {
      AppConfig.reset();
    });

    test('Valores padrão canônicos da Sprint 03', () {
      final config = AppConfig.current;
      expect(config.canonicalChainId, equals('0xAE7'));
      expect(config.canonicalChainIdDecimal, equals(2791));
      expect(config.orquestradorUrl, equals('http://localhost:5001/api'));
      expect(config.daichainRpcUrl, equals('http://localhost:5097'));
      expect(config.appName, equals('Aethom'));
      expect(config.productLine, equals('DAI Chain'));
    });

    test('parseChainId lida corretamente com hex maiúsculo, minúsculo e int', () {
      expect(AppConfig.parseChainId('0xAE7'), equals(2791));
      expect(AppConfig.parseChainId('0xae7'), equals(2791));
      expect(AppConfig.parseChainId('0x270F'), equals(9999));
      expect(AppConfig.parseChainId('0x270f'), equals(9999));
      expect(AppConfig.parseChainId('2791'), equals(2791));
      expect(AppConfig.parseChainId(2791), equals(2791));
    });

    test('formatChainIdHex formata corretamente', () {
      expect(AppConfig.formatChainIdHex(2791), equals('0xAE7'));
      expect(AppConfig.formatChainIdHex(9999), equals('0x270F'));
      expect(AppConfig.formatChainIdHex(1111), equals('0x457'));
    });

    test('setForTesting e reset alteram e restauram configuração global', () {
      AppConfig.setForTesting(
        const AppConfig(
          canonicalChainId: '0x270F',
          orquestradorUrl: 'https://custom-orquestrador.test',
        ),
      );

      expect(AppConfig.current.canonicalChainId, equals('0x270F'));
      expect(AppConfig.current.canonicalChainIdDecimal, equals(9999));
      expect(
        AppConfig.current.orquestradorUrl,
        equals('https://custom-orquestrador.test'),
      );

      AppConfig.reset();
      expect(AppConfig.current.canonicalChainId, equals('0xAE7'));
    });
  });
}
