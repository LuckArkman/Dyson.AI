import 'package:daichain_web/core/errors/app_exception.dart';
import 'package:daichain_web/features/wallet/injected_wallet_provider.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('InjectedWalletProvider Spike Tests (Sprint 12)', () {
    test('NoopInjectedWalletAdapter reporta indisponibilidade e lança exceção segura',
        () async {
      const adapter = NoopInjectedWalletAdapter();

      expect(adapter.isAvailable, isFalse);
      expect(await adapter.getChainId(), isNull);
      expect(await adapter.switchChain('0xAE7'), isFalse);

      expect(
        () => adapter.connect(),
        throwsA(
          isA<ApiException>().having(
            (e) => e.code,
            'code',
            'no_injected_provider',
          ),
        ),
      );

      expect(
        () => adapter.signMessage('Challenge', '0x123'),
        throwsA(
          isA<ApiException>().having(
            (e) => e.code,
            'code',
            'no_injected_provider',
          ),
        ),
      );
    });

    test('MockInjectedWalletAdapter conecta e assina mensagem com sucesso (PoC EIP-191)',
        () async {
      final adapter = MockInjectedWalletAdapter(
        mockAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
        mockChainId: '0xAE7',
        mockSignature: '0xsignatureHash123456',
      );

      expect(adapter.isAvailable, isTrue);

      final address = await adapter.connect();
      expect(address, '0x71C634C2447934366130ef50c1E21980327f3B29');

      final chainId = await adapter.getChainId();
      expect(chainId, '0xAE7');

      final signature = await adapter.signMessage(
        'Mensagem de teste para assinatura',
        address!,
      );
      expect(signature, '0xsignatureHash123456');

      final switched = await adapter.switchChain('0xAE8');
      expect(switched, isTrue);
      expect(await adapter.getChainId(), '0xAE8');
    });

    test('MockInjectedWalletAdapter propaga rejeição do usuário (Erro 4001)',
        () async {
      final adapter = MockInjectedWalletAdapter(shouldReject: true);

      expect(
        () => adapter.connect(),
        throwsA(
          isA<ApiException>().having(
            (e) => e.code,
            'code',
            'user_rejected',
          ),
        ),
      );

      expect(
        () => adapter.signMessage('Teste', '0x123'),
        throwsA(
          isA<ApiException>().having(
            (e) => e.code,
            'code',
            'user_rejected',
          ),
        ),
      );

      expect(await adapter.switchChain('0xAE7'), isFalse);
    });
  });
}
