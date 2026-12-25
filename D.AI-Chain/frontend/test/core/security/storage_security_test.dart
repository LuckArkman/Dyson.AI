import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/core/storage/session_token_store.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';

void main() {
  group('Storage Security & Key Hygiene Tests (Sprint 34)', () {
    test('SessionTokenStore mantém token em memória volátil e limpa adequadamente', () {
      final store = SessionTokenStore();
      expect(store.isAuthenticated, isFalse);
      expect(store.token, isNull);

      const fakeJwt = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.e30.fake';
      store.setToken(fakeJwt);

      expect(store.isAuthenticated, isTrue);
      expect(store.token, fakeJwt);

      store.clear();
      expect(store.isAuthenticated, isFalse);
      expect(store.token, isNull);
    });

    test('OrquestradorApi.stripPrivateKeys elimina recursivamente qualquer campo sensível', () {
      final dirtyApiResponse = {
        'address': '0x71C634C2447934366130ef50c1E21980327f3B29',
        'privateKey': '0xabcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789',
        'private_key': '0x9999888877776666555544443333222211110000',
        'secret': 'super_secret_val',
        'seed': 'apple banana cherry dog elephant fox grape horse',
        'mnemonic': 'twelve words recovery phrase here for test',
        'balance': 1500.50,
        'metadata': {
          'created': '2026-10-26',
          'PrivateKey': '0xnestedsecret',
          'nestedValidField': 'ok',
        },
        'list': [
          {'privateKey': '0xitem1', 'name': 'Item 1'},
          {'name': 'Item 2'},
        ],
      };

      final clean = OrquestradorApi.stripPrivateKeys(dirtyApiResponse) as Map<String, dynamic>;

      // Campos sensíveis devem ter sido completamente eliminados
      expect(clean.containsKey('privateKey'), isFalse);
      expect(clean.containsKey('private_key'), isFalse);
      expect(clean.containsKey('secret'), isFalse);
      expect(clean.containsKey('seed'), isFalse);
      expect(clean.containsKey('mnemonic'), isFalse);

      // Campos legítimos são preservados
      expect(clean['address'], '0x71C634C2447934366130ef50c1E21980327f3B29');
      expect(clean['balance'], 1500.50);

      // Recursividade em mapas aninhados
      final nestedMeta = clean['metadata'] as Map<String, dynamic>;
      expect(nestedMeta.containsKey('PrivateKey'), isFalse);
      expect(nestedMeta['nestedValidField'], 'ok');

      // Recursividade em listas
      final list = clean['list'] as List;
      final item0 = list[0] as Map<String, dynamic>;
      expect(item0.containsKey('privateKey'), isFalse);
      expect(item0['name'], 'Item 1');
    });
  });
}
