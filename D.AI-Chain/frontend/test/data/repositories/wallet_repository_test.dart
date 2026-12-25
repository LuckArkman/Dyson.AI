import 'dart:convert';
import 'package:daichain_web/core/logging/app_logger.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  group('WalletRepository (W01)', () {
    test('createWallet descarta privateKey e retorna apenas endereço público sanitizado',
        () async {
      final mockClient = MockClient((request) async {
        expect(request.url.path, endsWith('/Wallet/create'));
        return http.Response(
          jsonEncode({
            'address': '0x71C634C2447934366130ef50c1E21980327f3B29',
            'publicKey': '0x04abcdef1234567890',
            'privateKey': '0x9999rawSuperSecretPrivateKeyThatMustBeStripped',
            'PrivateKey': '0x8888nestedSecret',
            'meta': {
              'private_key': '0x7777nestedKey',
              'network': '0xAE7',
            },
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(
        client: mockClient,
        logger: AppLogger(name: 'TestOrquestradorApi'),
      );
      final repo = WalletRepository(
        api: api,
        logger: AppLogger(name: 'TestWalletRepo'),
      );

      final result = await repo.createWallet();

      // Verifica que dados públicos estão preservados
      expect(result['address'], '0x71C634C2447934366130ef50c1E21980327f3B29');
      expect(result['publicKey'], '0x04abcdef1234567890');

      // AC Rigoroso: nenhuma chave privada permitida
      expect(result.containsKey('privateKey'), isFalse);
      expect(result.containsKey('PrivateKey'), isFalse);
      expect(result.containsKey('private_key'), isFalse);

      if (result['meta'] is Map) {
        final meta = result['meta'] as Map;
        expect(meta.containsKey('private_key'), isFalse);
        expect(meta['network'], '0xAE7');
      }
    });

    test('isValidAddress valida endereços EVM válidos e rejeita inválidos', () {
      final repo = WalletRepository();

      // Válidos
      expect(repo.isValidAddress('0x71C634C2447934366130ef50c1E21980327f3B29'), isTrue);
      expect(repo.isValidAddress('0x0000000000000000000000000000000000000000'), isTrue);
      expect(repo.isValidAddress('0xabcdefabcdefabcdefabcdefabcdefabcdefabcd'), isTrue);

      // Inválidos
      expect(repo.isValidAddress(''), isFalse);
      expect(repo.isValidAddress(null), isFalse);
      expect(repo.isValidAddress('0x123'), isFalse); // Muito curto
      expect(repo.isValidAddress('71C634C2447934366130ef50c1E21980327f3B29'), isFalse); // Sem 0x
      expect(repo.isValidAddress('0xZZZZ34C2447934366130ef50c1E21980327f3B29'), isFalse); // Letras não hex
    });

    test('WalletNotifier cria carteira custodial e atualiza WalletState', () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode({
            'address': '0x71C634C2447934366130ef50c1E21980327f3B29',
            'publicKey': '0x04abcdef1234',
            'privateKey': '0xsecret',
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(
        client: mockClient,
        logger: AppLogger(name: 'TestApi'),
      );
      final repo = WalletRepository(api: api);
      final notifier = WalletNotifier(repo);

      expect(notifier.state.hasWallet, isFalse);
      expect(notifier.state.mode, WalletMode.none);

      final ok = await notifier.createCustodialWallet();
      expect(ok, isTrue);

      expect(notifier.state.hasWallet, isTrue);
      expect(notifier.state.mode, WalletMode.custodial);
      expect(notifier.state.address, '0x71C634C2447934366130ef50c1E21980327f3B29');
      expect(notifier.state.truncatedAddress, '0x71C6...3B29');
      expect(notifier.state.successMessage, isNotNull);
    });

    test('WalletNotifier conecta endereço externo e valida modo watch-only', () {
      final repo = WalletRepository();
      final notifier = WalletNotifier(repo);

      // Conexão com endereço inválido falha
      final fail = notifier.connectExternalAddress('0xinvalid');
      expect(fail, isFalse);
      expect(notifier.state.hasWallet, isFalse);
      expect(notifier.state.errorMessage, isNotNull);

      // Conexão com endereço válido é aceita
      const validAddress = '0x71C634C2447934366130ef50c1E21980327f3B29';
      final ok = notifier.connectExternalAddress(validAddress);
      expect(ok, isTrue);
      expect(notifier.state.hasWallet, isTrue);
      expect(notifier.state.mode, WalletMode.connected);
      expect(notifier.state.address, validAddress);
      expect(notifier.state.truncatedAddress, '0x71C6...3B29');

      // Desconexão limpa o estado
      notifier.disconnectWallet();
      expect(notifier.state.hasWallet, isFalse);
      expect(notifier.state.mode, WalletMode.none);
    });
  });
}
