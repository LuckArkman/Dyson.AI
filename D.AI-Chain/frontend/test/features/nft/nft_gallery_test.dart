import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/core/errors/app_exception.dart';
import 'package:daichain_web/data/network/chain_api.dart';
import 'package:daichain_web/domain/nft/nft_item.dart';
import 'package:daichain_web/features/nft/nft_gallery_page.dart';

class _FakeSuccessChainApi extends ChainApi {
  _FakeSuccessChainApi(this.items);
  final List<NftItem> items;

  @override
  Future<List<NftItem>> getWalletNfts(String address) async {
    return items;
  }
}

class _FakeOfflineChainApi extends ChainApi {
  @override
  Future<List<NftItem>> getWalletNfts(String address) async {
    throw NetworkException('Nó da rede offline (:5097).');
  }
}

void main() {
  group('NftGalleryPage Tests (C08 • Sprint 33)', () {
    testWidgets('renders list of NFTs correctly when API returns data', (tester) async {
      final sampleNfts = [
        const NftItem(
          tokenId: '0xNFT1111222233334444',
          name: 'Genesis Validator NFT',
          description: 'Certificado de nó validador pioneiro da rede DAI Chain',
          amountOwned: 2,
        ),
        const NftItem(
          tokenId: '0xNFT5555666677778888',
          name: 'Consensus Badge',
          description: 'Distintivo de governança PoA',
          amountOwned: 1,
        ),
      ];

      final fakeApi = _FakeSuccessChainApi(sampleNfts);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            chainApiProvider.overrideWithValue(fakeApi),
          ],
          child: const MaterialApp(
            home: NftGalleryPage(
              initialAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Galeria de NFTs'), findsOneWidget);
      expect(find.text('Genesis Validator NFT'), findsAtLeastNWidgets(1));
      expect(find.text('Consensus Badge'), findsAtLeastNWidgets(1));
      expect(find.text('Qtd: 2'), findsOneWidget);
      expect(find.text('Qtd: 1'), findsOneWidget);
    });

    testWidgets('renders empty state when wallet has no NFTs', (tester) async {
      final fakeApi = _FakeSuccessChainApi(const []);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            chainApiProvider.overrideWithValue(fakeApi),
          ],
          child: const MaterialApp(
            home: NftGalleryPage(
              initialAddress: '0x0000000000000000000000000000000000000000',
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Galeria de NFTs'), findsOneWidget);
      expect(find.byKey(const Key('empty_wallet_nfts_title')), findsOneWidget);
      expect(find.text('Nenhum NFT Encontrado'), findsOneWidget);
      expect(
        find.textContaining('A carteira informada não possui tokens NFT cunhados'),
        findsOneWidget,
      );
    });

    testWidgets('AC Sprint 33: Gallery NÃO crasha se a API (:5097) estiver down',
        (tester) async {
      final fakeOfflineApi = _FakeOfflineChainApi();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            chainApiProvider.overrideWithValue(fakeOfflineApi),
          ],
          child: const MaterialApp(
            home: NftGalleryPage(
              initialAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // AC: Não crashou a árvore de widgets e renderizou mensagem amigável de recuperação
      expect(find.text('Galeria de NFTs'), findsOneWidget);
      expect(find.byKey(const Key('api_down_title')), findsOneWidget);
      expect(find.text('Nó da Rede Indisponível'), findsOneWidget);
      expect(
        find.textContaining('Não foi possível estabelecer comunicação com o nó da DAI Chain (:5097)'),
        findsOneWidget,
      );
      expect(find.byKey(const Key('btn_retry_nft_gallery')), findsOneWidget);
    });
  });
}
