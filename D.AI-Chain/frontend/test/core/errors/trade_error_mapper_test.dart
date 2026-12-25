import 'dart:async';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:daichain_web/core/errors/app_exception.dart';
import 'package:daichain_web/core/errors/trade_error_mapper.dart';
import 'package:daichain_web/domain/trade/trade_models.dart';

void main() {
  group('TradeErrorMapper Unit Tests (Sprint 25 • T07+)', () {
    test('100% dos erros conhecidos estão mapeados no catalog oficial', () {
      final catalog = TradeErrorMapper.catalog;
      expect(catalog.length, 14);
      expect(catalog.containsKey(TradeErrorCode.quoteExpired), isTrue);
      expect(catalog.containsKey(TradeErrorCode.insufficientBalance), isTrue);
      expect(catalog.containsKey(TradeErrorCode.userRejected), isTrue);
      expect(catalog.containsKey(TradeErrorCode.slippageExceeded), isTrue);
      expect(catalog.containsKey(TradeErrorCode.insufficientLiquidity), isTrue);
      expect(catalog.containsKey(TradeErrorCode.invalidAmount), isTrue);
      expect(catalog.containsKey(TradeErrorCode.unauthorized), isTrue);
      expect(catalog.containsKey(TradeErrorCode.forbidden), isTrue);
      expect(catalog.containsKey(TradeErrorCode.networkTimeout), isTrue);
      expect(catalog.containsKey(TradeErrorCode.connectionError), isTrue);
      expect(catalog.containsKey(TradeErrorCode.rateLimit), isTrue);
      expect(catalog.containsKey(TradeErrorCode.nodeSyncing), isTrue);
      expect(catalog.containsKey(TradeErrorCode.serverError), isTrue);
      expect(catalog.containsKey(TradeErrorCode.unknown), isTrue);
    });

    test('Mapeia TradePreview expirada para quoteExpired com ação de atualizar', () {
      final expiredPreview = TradePreview(
        pair: 'DTC/USD',
        baseAsset: 'DTC',
        quoteAsset: 'USD',
        amount: 100,
        unitPrice: 1.50,
        subtotal: 150,
        fee: 0,
        total: 150,
        estimatedSlippagePercent: 0.1,
        walletAddress: '0x123',
        expiresAt: DateTime.now().subtract(const Duration(seconds: 15)),
      );

      final error = TradeErrorMapper.resolve(null, preview: expiredPreview);
      expect(error.code, TradeErrorCode.quoteExpired);
      expect(error.codeString, 'quote_expired');
      expect(error.title, 'Cotação Expirada');
      expect(error.severity, TradeErrorSeverity.warning);
      expect(error.isRetryable, isTrue);
      expect(error.retryActionLabel, 'Atualizar Cotação');
      expect(error.userMessage, contains('prévia de preço expirou'));
    });

    test('Mapeia textos com "saldo insuficiente" para insufficientBalance', () {
      final error = TradeErrorMapper.resolve('Saldo insuficiente de DTC para venda.');
      expect(error.code, TradeErrorCode.insufficientBalance);
      expect(error.codeString, 'insufficient_balance');
      expect(error.title, 'Saldo Insuficiente');
      expect(error.severity, TradeErrorSeverity.warning);
      expect(error.isRetryable, isTrue);
      expect(error.suggestedAction, contains('Reduza a quantidade negociada'));
    });

    test('Mapeia cancelamento ou rejeição do usuário para userRejected sem alarme', () {
      final error = TradeErrorMapper.resolve('Transação cancelada pelo usuário.');
      expect(error.code, TradeErrorCode.userRejected);
      expect(error.codeString, 'user_rejected');
      expect(error.isCancellation, isTrue);
      expect(error.severity, TradeErrorSeverity.info);
      expect(error.userMessage, contains('cancelada pelo usuário'));

      final directCancel = TradeErrorMapper.resolveUserCancellation();
      expect(directCancel.code, TradeErrorCode.userRejected);
      expect(directCancel.isCancellation, isTrue);
    });

    test('Mapeia desvio de slippage para slippageExceeded', () {
      final error = TradeErrorMapper.resolve('Slippage tolerance exceeded: 1.8%');
      expect(error.code, TradeErrorCode.slippageExceeded);
      expect(error.codeString, 'slippage_exceeded');
      expect(error.severity, TradeErrorSeverity.warning);
      expect(error.isRetryable, isTrue);
    });

    test('Mapeia falta de liquidez no orderbook para insufficientLiquidity', () {
      final error = TradeErrorMapper.resolve('Livro de ofertas vazio ou liquidez insuficiente.');
      expect(error.code, TradeErrorCode.insufficientLiquidity);
      expect(error.codeString, 'insufficient_liquidity');
      expect(error.title, 'Liquidez Insuficiente no Nó');
      expect(error.severity, TradeErrorSeverity.warning);
    });

    test('Mapeia quantidade inválida (ArgumentError) para invalidAmount', () {
      final error = TradeErrorMapper.resolve(ArgumentError('A quantidade mínima é 1.0 DTC.'));
      expect(error.code, TradeErrorCode.invalidAmount);
      expect(error.codeString, 'invalid_amount');
      expect(error.severity, TradeErrorSeverity.warning);
    });

    test('Mapeia ApiException HTTP 401 para unauthorized', () {
      final apiError = ApiException(
        'Token JWT expirado.',
        code: 'unauthorized',
        statusCode: 401,
      );
      final error = TradeErrorMapper.resolve(apiError);
      expect(error.code, TradeErrorCode.unauthorized);
      expect(error.httpStatus, 401);
      expect(error.severity, TradeErrorSeverity.error);
    });

    test('Mapeia ApiException HTTP 403 para forbidden', () {
      final apiError = ApiException(
        'Operação não autorizada para esta conta.',
        code: 'forbidden',
        statusCode: 403,
      );
      final error = TradeErrorMapper.resolve(apiError);
      expect(error.code, TradeErrorCode.forbidden);
      expect(error.httpStatus, 403);
    });

    test('Mapeia timeouts (TimeoutException / 408) para networkTimeout', () {
      final error1 = TradeErrorMapper.resolve(TimeoutException('Tempo de requisição esgotado'));
      expect(error1.code, TradeErrorCode.networkTimeout);
      expect(error1.isRetryable, isTrue);

      final error2 = TradeErrorMapper.resolve(
        ApiException('Timeout', code: 'request_timeout', statusCode: 408),
      );
      expect(error2.code, TradeErrorCode.networkTimeout);
    });

    test('Mapeia erros de conexão e SocketException para connectionError', () {
      const socket = SocketException('Failed host lookup');
      final error = TradeErrorMapper.resolve(socket);
      expect(error.code, TradeErrorCode.connectionError);
      expect(error.isRetryable, isTrue);
      expect(error.title, 'Falha de Conexão com o Nó');
    });

    test('Mapeia HTTP 429 para rateLimit', () {
      final apiError = ApiException(
        'Muitas ordens enviadas em curto intervalo.',
        code: 'rate_limit',
        statusCode: 429,
      );
      final error = TradeErrorMapper.resolve(apiError);
      expect(error.code, TradeErrorCode.rateLimit);
      expect(error.title, 'Muitas Requisições');
    });

    test('Mapeia HTTP 503 / node syncing para nodeSyncing', () {
      final apiError = ApiException(
        'Nó da rede Dyson em sincronização.',
        code: 'service_unavailable',
        statusCode: 503,
      );
      final error = TradeErrorMapper.resolve(apiError);
      expect(error.code, TradeErrorCode.nodeSyncing);
      expect(error.title, 'Nó em Sincronização');
    });

    test('Mapeia HTTP 500 para serverError', () {
      final apiError = ApiException(
        'Erro interno no Orquestrador.',
        code: 'internal_error',
        statusCode: 500,
      );
      final error = TradeErrorMapper.resolve(apiError);
      expect(error.code, TradeErrorCode.serverError);
      expect(error.title, 'Instabilidade no Servidor');
    });

    test('Erros não mapeados caem no fallback seguro (unknown)', () {
      final error = TradeErrorMapper.resolve(12345678);
      expect(error.code, TradeErrorCode.unknown);
      expect(error.title, 'Falha na Negociação');
      expect(error.isRetryable, isTrue);
      expect(error.suggestedAction, contains('Verifique os dados'));
    });
  });

  group('TradeErrorFeedback Widget Tests (Sprint 25 • AC 8)', () {
    testWidgets('showCancellationToast exibe toast neutro e não alarmista', (tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (context) {
                return ElevatedButton(
                  onPressed: () => TradeErrorFeedback.showCancellationToast(context),
                  child: const Text('Disparar Cancelamento'),
                );
              },
            ),
          ),
        ),
      );

      await tester.tap(find.text('Disparar Cancelamento'));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('trade_cancellation_toast')), findsOneWidget);
      expect(find.text('Negociação cancelada pelo usuário.'), findsOneWidget);
    });

    testWidgets('showFeedback exibe snackbar de erro com botão de retry contextual', (tester) async {
      var retried = false;
      final error = TradeErrorMapper.resolve(
        ApiException('Falha 500', code: 'internal_error', statusCode: 500),
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (context) {
                return ElevatedButton(
                  onPressed: () => TradeErrorFeedback.showFeedback(
                    context,
                    error,
                    onRetry: () => retried = true,
                  ),
                  child: const Text('Disparar Erro'),
                );
              },
            ),
          ),
        ),
      );

      await tester.tap(find.text('Disparar Erro'));
      await tester.pumpAndSettle();

      expect(find.byKey(Key('trade_error_toast_${error.codeString}')), findsOneWidget);
      expect(find.text(error.title), findsOneWidget);

      await tester.tap(find.byType(SnackBarAction));
      await tester.pumpAndSettle();

      expect(retried, isTrue);
    });
  });
}
