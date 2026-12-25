import 'package:daichain_web/domain/wallet/transfer_models.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('TransferModels Tests (W05/W06 • Sprint 14)', () {
    test('isValidEvmAddress valida estritamente endereços hexadecimais EVM', () {
      // Válidos
      expect(
        isValidEvmAddress('0x71C634C2447934366130ef50c1E21980327f3B29'),
        isTrue,
      );
      expect(
        isValidEvmAddress('0x0000000000000000000000000000000000000000'),
        isTrue,
      );
      expect(
        isValidEvmAddress('  0x71C634C2447934366130ef50c1E21980327f3B29  '),
        isTrue, // tolera trim
      );

      // Inválidos
      expect(isValidEvmAddress(null), isFalse);
      expect(isValidEvmAddress(''), isFalse);
      expect(isValidEvmAddress('71C634C2447934366130ef50c1E21980327f3B29'), isFalse); // sem 0x
      expect(isValidEvmAddress('0x123'), isFalse); // curto demais
      expect(isValidEvmAddress('0x71C634C2447934366130ef50c1E21980327f3B2Z'), isFalse); // caractere Z
      expect(
        isValidEvmAddress('0x71C634C2447934366130ef50c1E21980327f3B2900'),
        isFalse, // longo demais (42 chars hex além de 0x)
      );
    });

    test('generateIdempotencyKey gera identificadores UUID v4 pseudo-aleatórios distintos', () {
      final key1 = generateIdempotencyKey();
      final key2 = generateIdempotencyKey();

      expect(key1, isNotEmpty);
      expect(key2, isNotEmpty);
      expect(key1, isNot(equals(key2)));

      final uuidRegex = RegExp(
        r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$',
      );
      expect(uuidRegex.hasMatch(key1), isTrue);
      expect(uuidRegex.hasMatch(key2), isTrue);
    });

    test('DaiChainUri serializa e desserializa parâmetros de pagamento canônicos', () {
      const address = '0x71C634C2447934366130ef50c1E21980327f3B29';
      const uri = DaiChainUri(
        address: address,
        amountCents: 1050, // 10.50 DTC
        asset: 'DTC',
        notes: 'Coffee',
      );

      final uriString = uri.toUriString();
      expect(uriString, equals('daichain:$address?amount=10.50&notes=Coffee'));

      // Parsing a partir da string gerada
      final parsed = DaiChainUri.tryParse(uriString);
      expect(parsed, isNotNull);
      expect(parsed!.address, equals(address));
      expect(parsed.amountCents, equals(1050));
      expect(parsed.notes, equals('Coffee'));

      // Parsing a partir de URI ethereum: simples
      final parsedEth = DaiChainUri.tryParse('ethereum:$address');
      expect(parsedEth, isNotNull);
      expect(parsedEth!.address, equals(address));
      expect(parsedEth.amountCents, isNull);

      // Parsing a partir de URL web compartilhável daichain://pay
      final parsedWeb = DaiChainUri.tryParse('daichain://pay?address=$address&amount=250.00');
      expect(parsedWeb, isNotNull);
      expect(parsedWeb!.address, equals(address));
      expect(parsedWeb.amountCents, equals(25000));
    });
  });
}
