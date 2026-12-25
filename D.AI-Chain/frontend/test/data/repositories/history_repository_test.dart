import 'dart:convert';
import 'package:daichain_web/core/errors/app_exception.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/history_repository.dart';
import 'package:daichain_web/domain/tx/transaction_status.dart';
import 'package:daichain_web/domain/tx/wallet_transaction.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  group('HistoryRepository Tests (W08 • Sprint 15)', () {
    const myAddress = '0x71C634C2447934366130ef50c1E21980327f3B29';
    const peerAddress = '0x4A6b9C1d8E8f1234567890abcdef1234567890ab';

    test('fetchHistory mapeia DTOs do Orquestrador, define direção incoming/outgoing e ordena por data',
        () async {
      final mockClient = MockClient((request) async {
        if (request.url.path.endsWith('/Wallet/history')) {
          return http.Response(
            jsonEncode([
              {
                'id': 'mongo-doc-id-1',
                'hash': '0xhashOlder',
                'fromAddress': myAddress,
                'toAddress': peerAddress,
                'amount': 50.00,
                'status': 'settled',
                'timestamp': '2026-10-25T10:00:00Z',
                'notes': 'Pagamento almoço',
              },
              {
                'id': 'mongo-doc-id-2',
                'hash': '0xhashNewer',
                'fromAddress': peerAddress,
                'toAddress': myAddress,
                'amount': 120.50,
                'status': 'pending',
                'timestamp': '2026-10-26T12:00:00Z',
                'notes': 'Reembolso despesa',
              },
            ]),
            200,
            headers: {'content-type': 'application/json'},
          );
        }
        return http.Response('{"error": "not found"}', 404);
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = HistoryRepository(api: api);

      final list = await repo.fetchHistory(myAddress);

      expect(list.length, equals(2));

      // Ordenação decrescente: o mais recente (2026-10-26) deve vir primeiro
      final tx1 = list[0];
      expect(tx1.id, equals('mongo-doc-id-2'));
      expect(tx1.txHash, equals('0xhashNewer'));
      expect(tx1.direction, equals(PaymentDirection.incoming));
      expect(tx1.isIncoming, isTrue);
      expect(tx1.amountCents, equals(12050));
      expect(tx1.amountDisplay, equals('+ DTC 120,50'));
      expect(tx1.status, equals(TransactionStatus.processing));
      expect(tx1.explorerUrl, equals('https://explorer.daichain.dyson.ai/tx/0xhashNewer'));

      // Segunda transação (saída)
      final tx2 = list[1];
      expect(tx2.id, equals('mongo-doc-id-1'));
      expect(tx2.txHash, equals('0xhashOlder'));
      expect(tx2.direction, equals(PaymentDirection.outgoing));
      expect(tx2.isIncoming, isFalse);
      expect(tx2.amountCents, equals(5000));
      expect(tx2.amountDisplay, equals('- DTC 50,00'));
      expect(tx2.status, equals(TransactionStatus.settled));
    });

    test('Tratamento de Empty List: retorna lista vazia sem lançar exceções', () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode([]),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = HistoryRepository(api: api);

      final list = await repo.fetchHistory(myAddress);
      expect(list, isEmpty);
    });

    test('Tratamento de Erro HTTP 400 converte para AppException com código tipado', () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          'Carteira não encontrada',
          400,
          headers: {'content-type': 'text/plain'},
        );
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = HistoryRepository(api: api);

      expect(
        () => repo.fetchHistory(myAddress),
        throwsA(isA<AppException>()),
      );
    });
  });
}
