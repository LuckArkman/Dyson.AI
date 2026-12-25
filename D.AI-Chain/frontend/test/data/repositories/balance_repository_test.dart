import 'dart:convert';
import 'package:daichain_web/core/logging/app_logger.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  group('BalanceRepository Tests (W03 • Sprint 13)', () {
    test('fetchPortfolio obtém saldos do Orquestrador e aplica fórmula de merge com pendências',
        () async {
      final mockClient = MockClient((request) async {
        expect(request.url.path, endsWith('/Wallet/balance'));
        final body = jsonDecode(request.body) as Map<String, dynamic>;
        expect(body['walletAddress'], '0x71C634C2447934366130ef50c1E21980327f3B29');

        return http.Response(
          jsonEncode({
            'balance': 1250.00,
            'currency': 'DTC',
            'assets': [
              {
                'symbol': 'DTC',
                'name': 'Dyson Token Coin',
                'balance': 1250.00,
                'isNative': true,
              },
              {
                'symbol': 'ETH',
                'name': 'Ethereum',
                'balance': 1.50,
                'isNative': false,
              },
            ],
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(
        client: mockClient,
        logger: AppLogger(name: 'TestApi'),
      );
      final repo = BalanceRepository(api: api);

      // Simula uma transferência em voo pendente de 50.00 DTC
      repo.recordCommittedOutgoing('DTC', 5000);

      final portfolio = await repo.fetchPortfolio(
        '0x71C634C2447934366130ef50c1E21980327f3B29',
      );

      expect(portfolio.source, 'orchestrator');
      expect(portfolio.assets.length, 2);

      // Ativo DTC
      final dtc = portfolio.assets.firstWhere((a) => a.symbol == 'DTC');
      expect(dtc.baseCents, 125000); // 1.250,00
      expect(dtc.committedOutgoingCents, 5000); // 50,00 pendente
      // Fórmula de Merge: available = max(0, base - committed)
      expect(dtc.availableCents, 120000); // 1.200,00
      expect(dtc.availableDisplay, '1.200,00');
      expect(dtc.hasCommitted, isTrue);

      // Ativo ETH
      final eth = portfolio.assets.firstWhere((a) => a.symbol == 'ETH');
      expect(eth.baseCents, 150); // 1,50
      expect(eth.availableCents, 150);
      expect(eth.hasCommitted, isFalse);

      // Totalizadores
      expect(portfolio.totalBaseCents, 125150);
      expect(portfolio.totalAvailableCents, 120150);
    });

    test('Tratamento de Empty Wallet (carteira vazia retorna saldo zero sem quebras)',
        () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode({
            'balance': 0.0,
            'currency': 'DTC',
            'assets': [],
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = BalanceRepository(api: api);

      final portfolio = await repo.fetchPortfolio('0x0000000000000000000000000000000000000000');

      expect(portfolio.isEmpty, isTrue);
      expect(portfolio.totalAvailableCents, 0);
      expect(portfolio.totalAvailableDisplay, 'DTC 0,00');
    });

    test('Fallback Dual-Source quando o Orquestrador falha retorna ativos padrão zerados',
        () async {
      final mockClient = MockClient((request) async {
        return http.Response('Internal Server Error', 500);
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = BalanceRepository(api: api);

      final portfolio = await repo.fetchPortfolio('0x71C634C2447934366130ef50c1E21980327f3B29');

      expect(portfolio.source, 'fallback_zero');
      expect(portfolio.assets.isNotEmpty, isTrue);
      expect(portfolio.totalAvailableCents, 0);
    });
  });
}
