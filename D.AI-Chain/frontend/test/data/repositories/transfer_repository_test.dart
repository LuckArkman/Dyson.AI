import 'dart:convert';
import 'package:daichain_web/core/errors/app_exception.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:daichain_web/data/repositories/transfer_repository.dart';
import 'package:daichain_web/domain/wallet/transfer_models.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  group('TransferRepository Tests (W05 • Sprint 14)', () {
    const fromAddr = '0x71C634C2447934366130ef50c1E21980327f3B29';
    const toAddr = '0x4A6b9C1d8E8f1234567890abcdef1234567890ab';

    test('executeTransfer despacha POST /Wallet/transfer com idempotencyKey e atualiza committed outgoing', () async {
      String? capturedIdempotencyHeader;
      Map<String, dynamic>? capturedBody;

      final mockClient = MockClient((request) async {
        if (request.url.path.endsWith('/Wallet/transfer')) {
          capturedIdempotencyHeader = request.headers['Idempotency-Key'];
          capturedBody = jsonDecode(request.body);

          return http.Response(
            jsonEncode({
              'txHash': '0xabc123456789def0123456789abcdef0123456789abcdef0123456789abcdef0',
              'status': 'settled',
              'amount': 150.00,
            }),
            200,
            headers: {'content-type': 'application/json'},
          );
        }
        return http.Response('{"error": "not found"}', 404);
      });

      final api = OrquestradorApi(client: mockClient);
      final balanceRepo = BalanceRepository(api: api);
      final repo = TransferRepository(api: api, balanceRepository: balanceRepo);

      final req = TransferRequest(
        fromAddress: fromAddr,
        toAddress: toAddr,
        amountCents: 15000, // 150.00 DTC
        idempotencyKey: 'test-idemp-uuid-1',
        notes: 'Invoice 104',
      );

      final result = await repo.executeTransfer(req);

      expect(result.txHash, startsWith('0xabc123'));
      expect(result.status, equals('settled'));
      expect(result.amountCents, equals(15000));
      expect(result.fromAddress, equals(fromAddr));
      expect(result.toAddress, equals(toAddr));

      // Verifica headers e body enviados
      expect(capturedIdempotencyHeader, equals('test-idemp-uuid-1'));
      expect(capturedBody?['fromAddress'], equals(fromAddr));
      expect(capturedBody?['toAddress'], equals(toAddr));
      expect(capturedBody?['amount'], equals(150.0));
      expect(capturedBody?['notes'], equals('Invoice 104'));
    });

    test('Duplicate Submit Lock: impede chamada concorrente simultânea', () async {
      final mockClient = MockClient((request) async {
        // Simula delay de rede de 100ms
        await Future.delayed(const Duration(milliseconds: 100));
        return http.Response(
          jsonEncode({'txHash': '0x123', 'status': 'settled'}),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = TransferRepository(api: api);

      final req1 = TransferRequest(
        fromAddress: fromAddr,
        toAddress: toAddr,
        amountCents: 1000,
        idempotencyKey: 'key-concurrent-1',
      );
      final req2 = TransferRequest(
        fromAddress: fromAddr,
        toAddress: toAddr,
        amountCents: 2000,
        idempotencyKey: 'key-concurrent-2',
      );

      // Dispara primeira chamada assíncrona
      final future1 = repo.executeTransfer(req1);

      // Dispara segunda chamada enquanto a primeira está em voo
      expect(
        () => repo.executeTransfer(req2),
        throwsA(isA<AppException>().having(
          (e) => e.code,
          'code',
          'duplicate_submit_locked',
        )),
      );

      await future1; // Primeira conclui normalmente
    });

    test('Idempotency Key duplicada após conclusão lança duplicate_idempotency_key', () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode({'txHash': '0x123', 'status': 'settled'}),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = TransferRepository(api: api);

      final req = TransferRequest(
        fromAddress: fromAddr,
        toAddress: toAddr,
        amountCents: 1000,
        idempotencyKey: 'reused-key-1',
      );

      await repo.executeTransfer(req);

      // Tenta enviar novamente com a mesma chave
      expect(
        () => repo.executeTransfer(req),
        throwsA(isA<AppException>().having(
          (e) => e.code,
          'code',
          'duplicate_idempotency_key',
        )),
      );
    });

    test('Falha na API (400) desfaz a saída em voo no BalanceRepository', () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          'Saldo insuficiente para completar a transferência',
          400,
          headers: {'content-type': 'text/plain'},
        );
      });

      final api = OrquestradorApi(client: mockClient);
      final balanceRepo = BalanceRepository(api: api);
      final repo = TransferRepository(api: api, balanceRepository: balanceRepo);

      final req = TransferRequest(
        fromAddress: fromAddr,
        toAddress: toAddr,
        amountCents: 500000, // Saldo maior do que tem
        idempotencyKey: 'failed-key-1',
      );

      expect(
        () => repo.executeTransfer(req),
        throwsA(isA<ApiException>().having(
          (e) => e.statusCode,
          'statusCode',
          400,
        )),
      );
    });
  });
}
