import 'dart:convert';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/features/wallet/wallet_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  group('WalletPage Widget Tests (W01)', () {
    testWidgets(
        'Renderiza painel inicial sem carteira com opções Criar e Conectar (e zero privateKeys)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: WalletPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica cabeçalho
      expect(find.text('Carteira Web3'), findsOneWidget);
      expect(
        find.textContaining('Gestão de chaves públicas, conexões e custódia segura'),
        findsOneWidget,
      );

      // Verifica Opção 1: Criar via Orquestrador
      expect(
        find.text('Criar Carteira via Orquestrador (Server-side)'),
        findsOneWidget,
      );
      expect(find.byKey(const Key('wallet_create_button')), findsOneWidget);

      // Verifica Opção 2: Conectar Endereço Existente
      expect(
        find.text('Conectar Endereço Existente (Watch-Only)'),
        findsOneWidget,
      );
      expect(find.byKey(const Key('wallet_connect_address_input')), findsOneWidget);
      expect(find.byKey(const Key('wallet_connect_address_button')), findsOneWidget);

      // AC CRÍTICO: nenhuma menção a "privateKey" ou inputs de chave privada na UI
      expect(find.textContaining('privateKey'), findsNothing);
      expect(find.textContaining('PrivateKey'), findsNothing);
      expect(find.textContaining('private key'), findsNothing);
      expect(find.textContaining('Chave Privada'), findsNothing);
    });

    testWidgets(
        'Criar carteira via Orquestrador transiciona para Card de Carteira Ativa com endereço truncado',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode({
            'address': '0x71C634C2447934366130ef50c1E21980327f3B29',
            'publicKey': '0x04abcdef1234',
            'privateKey': '0xrawSecretThatMustBeStripped',
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = WalletRepository(api: api);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            walletRepositoryProvider.overrideWithValue(repo),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: WalletPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Clica em Criar Carteira
      final createButton = find.byKey(const Key('wallet_create_button'));
      await tester.tap(createButton);
      await tester.pumpAndSettle();

      // Verifica transição para o card ativo
      expect(find.byKey(const Key('wallet_truncated_address_text')), findsOneWidget);
      expect(find.text('0x71C6...3B29'), findsOneWidget);
      expect(find.text('0x71C634C2447934366130ef50c1E21980327f3B29'), findsOneWidget);

      // Verifica badges
      expect(find.text('REDE: 0xAE7 (DAI CHAIN)'), findsOneWidget);
      expect(find.text('CUSTÓDIA GERENCIADA (NÓ)'), findsOneWidget);

      // Verifica botão de cópia
      expect(find.byKey(const Key('wallet_copy_address_button')), findsOneWidget);
      await tester.tap(find.byKey(const Key('wallet_copy_address_button')));
      await tester.pumpAndSettle();

      // Verifica snackbar de feedback
      expect(
        find.text('Endereço copiado para a área de transferência!'),
        findsOneWidget,
      );

      // Verifica desconexão
      final disconnectBtn = find.byKey(const Key('wallet_disconnect_button'));
      await tester.tap(disconnectBtn);
      await tester.pumpAndSettle();

      // Volta ao estado de setup
      expect(find.byKey(const Key('wallet_create_button')), findsOneWidget);
    });

    testWidgets(
        'Conectar endereço existente valida formato EVM e conecta em modo watch-only',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1400);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: WalletPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final input = find.byKey(const Key('wallet_connect_address_input'));
      final connectBtn = find.byKey(const Key('wallet_connect_address_button'));
      await tester.ensureVisible(connectBtn);

      // 1. Tenta conectar com campo vazio
      await tester.tap(connectBtn);
      await tester.pumpAndSettle();
      expect(find.text('Informe o endereço público da carteira'), findsOneWidget);

      // 2. Tenta conectar com endereço inválido
      await tester.enterText(input, '0xnotAnAddress');
      await tester.tap(connectBtn);
      await tester.pumpAndSettle();
      expect(
        find.text('Endereço inválido. Deve começar com 0x e conter 40 caracteres hexadecimais'),
        findsOneWidget,
      );

      // 3. Conecta com endereço válido
      await tester.enterText(
        input,
        '0x71C634C2447934366130ef50c1E21980327f3B29',
      );
      await tester.tap(connectBtn);
      await tester.pumpAndSettle();

      // Card ativo é exibido em modo watch-only
      expect(find.text('ENDEREÇO CONECTADO (WATCH-ONLY)'), findsOneWidget);
      expect(find.text('0x71C6...3B29'), findsOneWidget);
    });
  });
}
