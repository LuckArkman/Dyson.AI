// ignore_for_file: deprecated_member_use

import 'package:flutter/material.dart';
import 'package:flutter/semantics.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/data/repositories/balance_repository.dart';
import 'package:daichain_web/data/repositories/market_repository.dart';
import 'package:daichain_web/data/repositories/wallet_repository.dart';
import 'package:daichain_web/domain/wallet/asset_balance.dart';
import 'package:daichain_web/domain/wallet/portfolio_state.dart';
import 'package:daichain_web/domain/wallet/wallet_state.dart';
import 'package:daichain_web/features/auth/login_page.dart';
import 'package:daichain_web/features/trading/widgets/order_ticket_panel.dart';
import 'package:daichain_web/features/wallet/send_page.dart';
import 'package:daichain_web/ui/components/primary_button.dart';

void main() {
  group('Acessibilidade Semântica P0 (Sprint 35 • WCAG 2.1 AA & ethereum.org)', () {
    testWidgets('PrimaryButton renderiza nó semântico com flag button e semanticsLabel', (tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: PrimaryButton(
              label: 'Avançar Transação',
              semanticsLabel: 'Avançar para confirmação da transação on-chain',
              onPressed: () {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final buttonFinder = find.bySemanticsLabel('Avançar para confirmação da transação on-chain');
      expect(buttonFinder, findsOneWidget);

      final semantics = tester.getSemantics(buttonFinder);
      expect(semantics.hasFlag(SemanticsFlag.isButton), isTrue);
      expect(semantics.hasFlag(SemanticsFlag.isEnabled), isTrue);
    });

    testWidgets('LoginPage expõe rótulos semânticos para leitores de tela em inputs e ações', (tester) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: LoginPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica Semantics no campo de e-mail e senha
      expect(find.bySemanticsLabel('E-mail para autenticação'), findsOneWidget);
      expect(find.bySemanticsLabel('Senha da conta'), findsOneWidget);

      // Verifica botão Acessar Conta
      final submitFinder = find.bySemanticsLabel('Acessar Conta de Usuário');
      expect(submitFinder, findsOneWidget);
      final submitSemantics = tester.getSemantics(submitFinder);
      expect(submitSemantics.hasFlag(SemanticsFlag.isButton), isTrue);

      // Verifica link de recuperação de senha
      final forgotFinder = find.bySemanticsLabel('Esqueceu a senha? Recuperar conta');
      expect(forgotFinder, findsOneWidget);

      // Verifica link para cadastro
      expect(find.bySemanticsLabel('Não possui conta? Cadastre-se na rede'), findsOneWidget);
    });

    testWidgets('SendPage expõe semântica acessível em seleção de ativo, destino, valor e botões', (tester) async {
      const testWallet = WalletState(
        address: '0x71C634C2447934366130ef50c1E21980327f3B29',
        mode: WalletMode.custodial,
      );

      const testPortfolio = PortfolioState(
        assets: [
          AssetBalance(symbol: 'DTC', name: 'DAI Chain Token', baseCents: 500000, isNative: true),
        ],
        source: 'orchestrator',
        isLoading: false,
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            walletStateProvider.overrideWith(
              (ref) => WalletNotifier(WalletRepository())..state = testWallet,
            ),
            portfolioStateProvider.overrideWith(
              (ref) => PortfolioNotifier(BalanceRepository())..state = testPortfolio,
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SendPage(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica Semantics no campo de destino e valor
      expect(find.bySemanticsLabel('Endereço EVM de destino para o envio'), findsOneWidget);
      expect(find.bySemanticsLabel('Quantidade a enviar em DTC'), findsOneWidget);

      // Verifica botão de selecionar contatos
      expect(find.bySemanticsLabel('Selecionar endereço a partir da lista de contatos'), findsOneWidget);

      // Verifica botão de colar da área de transferência
      expect(find.bySemanticsLabel('Colar endereço da área de transferência'), findsOneWidget);

      // Verifica botão Continuar para Revisão
      final continueFinder = find.bySemanticsLabel('Continuar para Revisão do Envio');
      expect(continueFinder, findsOneWidget);
      final continueSemantics = tester.getSemantics(continueFinder);
      expect(continueSemantics.hasFlag(SemanticsFlag.isButton), isTrue);
    });

    testWidgets('OrderTicketPanel expõe abas, presets e botão com atributos semânticos corretos', (tester) async {
      const testItem = MarketTickerItem(
        pair: 'DTC/USD',
        baseAsset: 'DTC',
        quoteAsset: 'USD',
        price: 1.50,
        changePercent24h: 3.25,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: OrderTicketPanel(
              activeItem: testItem,
              dtcBalance: '500.00 DTC',
              walletAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
              initialAmount: 10.0,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Abas Comprar e Vender
      expect(find.bySemanticsLabel('Aba Comprar DTC'), findsOneWidget);
      expect(find.bySemanticsLabel('Aba Vender DTC'), findsOneWidget);

      // Campo de Quantidade
      expect(find.bySemanticsLabel('Quantidade de DTC para negociar'), findsOneWidget);

      // Atalhos de porcentagem
      expect(find.bySemanticsLabel('Definir 25% do saldo disponível'), findsOneWidget);
      expect(find.bySemanticsLabel('Definir 50% do saldo disponível'), findsOneWidget);
      expect(find.bySemanticsLabel('Definir 75% do saldo disponível'), findsOneWidget);
      expect(find.bySemanticsLabel('Definir MÁX do saldo disponível'), findsOneWidget);

      // Botão de submissão
      final submitFinder = find.bySemanticsLabel('Avançar para Compra Spot de DTC');
      expect(submitFinder, findsOneWidget);
      final submitSemantics = tester.getSemantics(submitFinder);
      expect(submitSemantics.hasFlag(SemanticsFlag.isButton), isTrue);
    });
  });
}
