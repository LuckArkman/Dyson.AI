import 'dart:convert';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

import 'package:daichain_web/core/errors/app_exception.dart';
import 'package:daichain_web/data/network/chain_api.dart';

void main() {
  group('ChainApi Tests (:5097 RPC)', () {
    test('parse correto de DTO com lista de NFTs na carteira', () async {
      final mockResponse = {
        'address': '0x71C634C2447934366130ef50c1E21980327f3B29',
        'ownedNftTypesCount': 2,
        'nfts': [
          {
            'tokenId': '0xNFTa1b2c3d4e5f6',
            'name': 'Aethos Founder Genesis',
            'description': 'Passaporte de validador fundador da rede DAI Chain',
            'metadataUri': 'https://ipfs.io/ipfs/QmGenesis123',
            'amountOwned': 1,
          },
          {
            'tokenId': '0xNFT998877665544',
            'name': 'Consensus Node Badge',
            'description': 'Distintivo de participação em consenso PoA',
            'metadataUri': 'https://ipfs.io/ipfs/QmBadge456',
            'amountOwned': 3,
          },
        ]
      };

      final client = MockClient((request) async {
        expect(request.url.path, '/api/nft/wallet/0x71C634C2447934366130ef50c1E21980327f3B29');
        return http.Response(jsonEncode(mockResponse), 200);
      });

      final api = ChainApi(client: client, baseUrl: 'http://localhost:5097');
      final items = await api.getWalletNfts('0x71C634C2447934366130ef50c1E21980327f3B29');

      expect(items.length, 2);
      expect(items[0].tokenId, '0xNFTa1b2c3d4e5f6');
      expect(items[0].name, 'Aethos Founder Genesis');
      expect(items[0].amountOwned, 1);
      expect(items[0].displayImageUri, 'https://ipfs.io/ipfs/QmGenesis123');

      expect(items[1].name, 'Consensus Node Badge');
      expect(items[1].amountOwned, 3);
    });

    test('retorna lista vazia para carteira sem NFTs ou HTTP 404', () async {
      final client = MockClient((request) async {
        return http.Response(jsonEncode({'error': 'Carteira não encontrada.'}), 404);
      });

      final api = ChainApi(client: client, baseUrl: 'http://localhost:5097');
      final items = await api.getWalletNfts('0x0000000000000000000000000000000000000000');

      expect(items, isEmpty);
    });

    test('parse correto de DTO de telemetria de contrato L2 (/debug)', () async {
      final mockDebug = {
        'contractAddress': '0xAC4b98c321019028aa89104fae1098230000',
        'health': 'Healthy',
        'lstmActivationsThisEpoch': 42,
        'divergenceFlags': 0,
        'stateHash': '0x8a92fb1234567890abcdef'
      };

      final client = MockClient((request) async {
        expect(request.url.path, '/api/ai-contract/0xAC4b98c321019028aa89104fae1098230000/debug');
        return http.Response(jsonEncode(mockDebug), 200);
      });

      final api = ChainApi(client: client, baseUrl: 'http://localhost:5097');
      final debugInfo = await api.getContractDebugInfo('0xAC4b98c321019028aa89104fae1098230000');

      expect(debugInfo.health, 'Healthy');
      expect(debugInfo.lstmActivationsThisEpoch, 42);
      expect(debugInfo.divergenceFlags, 0);
      expect(debugInfo.stateHash, '0x8a92fb1234567890abcdef');
    });

    test('lança NetworkException quando o nó retorna erro ou está fora do ar', () async {
      final client = MockClient((request) async {
        return http.Response('Server Error', 500);
      });

      final api = ChainApi(client: client, baseUrl: 'http://localhost:5097');

      expect(
        () => api.getWalletNfts('0x123'),
        throwsA(isA<ApiException>()),
      );
    });
  });
}
