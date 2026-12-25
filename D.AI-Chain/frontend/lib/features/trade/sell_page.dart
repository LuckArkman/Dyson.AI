import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../data/repositories/balance_repository.dart';
import '../../data/repositories/market_repository.dart';
import '../../data/repositories/trade_repository.dart';
import '../../data/repositories/wallet_repository.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/lab_mock_badge.dart';
import '../../ui/theme/daichain_theme.dart';
import 'widgets/trade_error_card.dart';

/// Página completa do Fluxo de Venda (Sell Flow: Preview → Confirm → Result) (Sprint 23 • T04).
class SellPage extends ConsumerStatefulWidget {
  const SellPage({
    super.key,
    this.initialPair = 'DTC/USD',
    this.initialAmount,
  });

  final String initialPair;
  final double? initialAmount;

  @override
  ConsumerState<SellPage> createState() => _SellPageState();
}

class _SellPageState extends ConsumerState<SellPage> {
  final _amountController = TextEditingController();

  @override
  void initState() {
    super.initState();
    if (widget.initialAmount != null && widget.initialAmount! > 0) {
      _amountController.text = widget.initialAmount!.toStringAsFixed(0);
    }
    WidgetsBinding.instance.addPostFrameCallback((_) {
      final marketState = ref.read(marketStateProvider);
      final item = marketState.items.firstWhere(
        (i) => i.pair == widget.initialPair,
        orElse: () => const MarketTickerItem(
          pair: 'DTC/USD',
          baseAsset: 'DTC',
          quoteAsset: 'USD',
          price: 1.45,
          changePercent24h: 2.45,
        ),
      );
      ref.read(sellStateProvider.notifier).setPair(widget.initialPair, item.price);

      final portfolioState = ref.read(portfolioStateProvider);
      final dtcBalanceDouble = portfolioState.totalAvailableCents / 100.0;
      ref.read(sellStateProvider.notifier).setAvailableBalance(dtcBalanceDouble);

      if (widget.initialAmount != null && widget.initialAmount! > 0) {
        ref.read(sellStateProvider.notifier).setAmount(widget.initialAmount!);
      }
    });
  }

  @override
  void dispose() {
    _amountController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final sellState = ref.watch(sellStateProvider);
    final sellNotifier = ref.read(sellStateProvider.notifier);
    final walletState = ref.watch(walletStateProvider);
    final portfolioState = ref.watch(portfolioStateProvider);
    final isDesktop = MediaQuery.of(context).size.width >= 900;

    final userAddress = walletState.address ?? '0x71C634C2447934366130ef50c1E21980327f3B29';
    final dtcBalance = portfolioState.totalAvailableDisplay;

    // Sincroniza saldo disponível se mudar no portfólio enquanto estiver na etapa de input
    final currentBalanceDouble = portfolioState.totalAvailableCents / 100.0;
    if (sellState.availableBalance != currentBalanceDouble && sellState.step == SellStep.input) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        sellNotifier.setAvailableBalance(currentBalanceDouble);
      });
    }

    return Scaffold(
      backgroundColor: Colors.transparent,
      body: SingleChildScrollView(
        padding: EdgeInsets.symmetric(
          horizontal: isDesktop ? 32 : 16,
          vertical: isDesktop ? 28 : 16,
        ),
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 800),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                _buildHeader(context),
                const SizedBox(height: 16),
                _buildMarketAndWalletInfo(sellState, userAddress, dtcBalance),
                const SizedBox(height: 20),
                switch (sellState.step) {
                  SellStep.input => _buildInputStep(sellState, sellNotifier, userAddress),
                  SellStep.preview => _buildPreviewStep(sellState, sellNotifier, userAddress),
                  SellStep.confirming => _buildConfirmingStep(),
                  SellStep.success => _buildSuccessStep(sellState, sellNotifier),
                  SellStep.error => _buildErrorStep(sellState, sellNotifier, userAddress),
                },
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildHeader(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          children: [
            IconButton(
              key: const Key('sell_back_button'),
              icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
              onPressed: () {
                if (context.canPop()) {
                  context.pop();
                } else {
                  context.go('/trade');
                }
              },
              tooltip: 'Voltar para Negociação',
            ),
            const SizedBox(width: 8),
            Text(
              'Vender DTC',
              style: GoogleFonts.spaceGrotesk(
                fontSize: 26,
                fontWeight: FontWeight.bold,
                color: Colors.white,
              ),
            ),
            const SizedBox(width: 12),
            const LabMockBadge(),
          ],
        ),
        const SizedBox(height: 4),
        Padding(
          padding: const EdgeInsets.only(left: 48),
          child: Text(
            'Liquide seus tokens DTC e receba o valor em USD com execução imediata no laboratório.',
            style: GoogleFonts.outfit(
              fontSize: 14,
              color: DaiChainColors.mist,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildMarketAndWalletInfo(
    SellState sellState,
    String userAddress,
    String dtcBalance,
  ) {
    final shortAddress = userAddress.length > 14
        ? '${userAddress.substring(0, 6)}...${userAddress.substring(userAddress.length - 4)}'
        : userAddress;

    return GlassPanel(
      padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 14),
      child: Wrap(
        alignment: WrapAlignment.spaceBetween,
        crossAxisAlignment: WrapCrossAlignment.center,
        spacing: 16,
        runSpacing: 12,
        children: [
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Container(
                width: 38,
                height: 38,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: Colors.orangeAccent.withValues(alpha: 0.15),
                  border: Border.all(color: Colors.orangeAccent, width: 1.5),
                ),
                child: const Center(
                  child: Text(
                    'DTC',
                    style: TextStyle(
                      color: Colors.orangeAccent,
                      fontWeight: FontWeight.bold,
                      fontSize: 10,
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 12),
              Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    sellState.pair,
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 16,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                  Text(
                    '\$ ${sellState.unitPrice.toStringAsFixed(4)} USD',
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 13,
                      fontWeight: FontWeight.w600,
                      color: DaiChainColors.mist,
                    ),
                  ),
                ],
              ),
            ],
          ),
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Column(
                crossAxisAlignment: CrossAxisAlignment.end,
                children: [
                  Text(
                    'Carteira ($shortAddress)',
                    style: GoogleFonts.outfit(
                      fontSize: 11,
                      color: DaiChainColors.mist,
                    ),
                  ),
                  Text(
                    'Saldo Disponível: $dtcBalance',
                    key: const Key('sell_available_balance_label'),
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 14,
                      fontWeight: FontWeight.bold,
                      color: DaiChainColors.gold,
                    ),
                  ),
                ],
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildInputStep(
    SellState state,
    SellNotifier notifier,
    String walletAddress,
  ) {
    return GlassPanel(
      padding: const EdgeInsets.all(24),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Expanded(
                child: Text(
                  '1. Informe a Quantidade para Venda',
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                    color: Colors.white,
                  ),
                ),
              ),
              const SizedBox(width: 8),
              const LabMockBadge(isCompact: true),
            ],
          ),
          const SizedBox(height: 8),
          Text(
            'Selecione quanto DTC deseja vender ou utilize os atalhos de percentual.',
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 20),

          // Campo de Entrada
          TextField(
            key: const Key('sell_amount_input'),
            controller: _amountController,
            keyboardType: const TextInputType.numberWithOptions(decimal: true),
            onChanged: (val) {
              final parsed = double.tryParse(val) ?? 0.0;
              notifier.setAmount(parsed);
            },
            style: GoogleFonts.spaceGrotesk(
              fontSize: 24,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
            decoration: InputDecoration(
              labelText: 'Quantidade a Vender (DTC)',
              labelStyle: GoogleFonts.outfit(color: DaiChainColors.mist),
              hintText: '0.00',
              hintStyle: GoogleFonts.spaceGrotesk(color: Colors.white24),
              suffixIcon: Padding(
                padding: const EdgeInsets.only(right: 16),
                child: Center(
                  widthFactor: 1,
                  child: Text(
                    'DTC',
                    style: GoogleFonts.spaceGrotesk(
                      color: Colors.orangeAccent,
                      fontWeight: FontWeight.bold,
                      fontSize: 16,
                    ),
                  ),
                ),
              ),
              filled: true,
              fillColor: DaiChainColors.slate.withValues(alpha: 0.6),
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(12),
                borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.1)),
              ),
              focusedBorder: OutlineInputBorder(
                borderRadius: BorderRadius.circular(12),
                borderSide: const BorderSide(color: Colors.orangeAccent, width: 1.5),
              ),
            ),
          ),
          const SizedBox(height: 8),

          // Aviso se ultrapassar saldo disponível
          if (state.isExceedingBalance)
            Padding(
              padding: const EdgeInsets.only(bottom: 8),
              child: Row(
                children: [
                  const Icon(Icons.warning_amber_rounded, size: 16, color: DaiChainColors.danger),
                  const SizedBox(width: 6),
                  Expanded(
                    child: Text(
                      'Quantidade excede seu saldo disponível de ${state.availableBalance.toStringAsFixed(2)} DTC.',
                      key: const Key('sell_insufficient_balance_warning'),
                      style: GoogleFonts.outfit(
                        fontSize: 12,
                        color: DaiChainColors.danger,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                ],
              ),
            ),

          const SizedBox(height: 8),

          // Atalhos rápidos de percentual
          Row(
            children: [
              _buildPresetChip('25%', 0.25, state, notifier, 'sell_preset_25'),
              const SizedBox(width: 8),
              _buildPresetChip('50%', 0.50, state, notifier, 'sell_preset_50'),
              const SizedBox(width: 8),
              _buildPresetChip('75%', 0.75, state, notifier, 'sell_preset_75'),
              const SizedBox(width: 8),
              _buildPresetChip('MÁX', 1.00, state, notifier, 'sell_preset_max'),
            ],
          ),
          const SizedBox(height: 24),

          // Estimativa a Receber em USD
          Container(
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: DaiChainColors.slate.withValues(alpha: 0.4),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
            ),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Estimativa a Receber',
                      style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      'Taxa de swap / marketplace: Isenta',
                      style: GoogleFonts.outfit(
                        fontSize: 11,
                        color: DaiChainColors.success,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ],
                ),
                Text(
                  '\$ ${state.subtotal.toStringAsFixed(2)} USD',
                  key: const Key('sell_total_usd_preview'),
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 20,
                    fontWeight: FontWeight.bold,
                    color: Colors.white,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 24),

          // Botão Avançar para Preview
          ElevatedButton(
            key: const Key('sell_review_button'),
            onPressed: state.canPreview
                ? () {
                    final ok = notifier.generatePreview(walletAddress: walletAddress);
                    if (!ok) {
                      ScaffoldMessenger.of(context).showSnackBar(
                        const SnackBar(
                          content: Text('Verifique a quantidade digitada e o saldo disponível.'),
                          backgroundColor: DaiChainColors.danger,
                        ),
                      );
                    }
                  }
                : null,
            style: ElevatedButton.styleFrom(
              backgroundColor: Colors.orangeAccent,
              foregroundColor: Colors.black,
              padding: const EdgeInsets.symmetric(vertical: 16),
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
              disabledBackgroundColor: Colors.white12,
            ),
            child: Text(
              'Revisar Venda',
              style: GoogleFonts.spaceGrotesk(fontSize: 16, fontWeight: FontWeight.bold),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildPresetChip(
    String label,
    double fraction,
    SellState state,
    SellNotifier notifier,
    String keyName,
  ) {
    return Expanded(
      child: OutlinedButton(
        key: Key(keyName),
        onPressed: state.availableBalance > 0
            ? () {
                notifier.setPresetPercentage(fraction);
                final calculated = state.availableBalance * fraction;
                final rounded = (calculated * 100).floorToDouble() / 100.0;
                _amountController.text = rounded.toStringAsFixed(2);
              }
            : null,
        style: OutlinedButton.styleFrom(
          foregroundColor: Colors.white,
          side: BorderSide(
            color: Colors.white.withValues(alpha: 0.15),
          ),
          padding: const EdgeInsets.symmetric(vertical: 10),
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
          backgroundColor: DaiChainColors.slate.withValues(alpha: 0.5),
        ),
        child: Text(
          label,
          style: GoogleFonts.spaceGrotesk(fontSize: 12, fontWeight: FontWeight.bold),
        ),
      ),
    );
  }

  Widget _buildPreviewStep(
    SellState state,
    SellNotifier notifier,
    String walletAddress,
  ) {
    final preview = state.preview!;

    return GlassPanel(
      key: const Key('sell_preview_card'),
      padding: const EdgeInsets.all(24),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Expanded(
                child: Text(
                  '2. Confirmar Ordem de Venda',
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                    color: Colors.white,
                  ),
                ),
              ),
              const SizedBox(width: 8),
              const LabMockBadge(isCompact: true),
            ],
          ),
          const SizedBox(height: 6),
          Text(
            'Confirme os detalhes da venda. A liquidação ocorrerá de forma instantânea.',
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 20),

          // Tabela de Detalhes
          Container(
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: DaiChainColors.slate.withValues(alpha: 0.5),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
            ),
            child: Column(
              children: [
                _buildSummaryRow('Par de Negociação', preview.pair),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Quantidade a Vender', preview.formattedAmount, isHighlight: true),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Preço Unitário Bloqueado', preview.formattedUnitPrice),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Subtotal Bruto', preview.formattedSubtotal),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Taxa de Negociação', preview.formattedFee),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Impacto Estimado (Spread)', '${preview.estimatedSlippagePercent}%'),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Carteira de Origem', preview.walletAddress, isAddress: true),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Total Estimado a Receber', preview.formattedTotal, isLarge: true),
              ],
            ),
          ),
          const SizedBox(height: 24),

          // Botões de Ação (Cancelar, Editar e Confirmar)
          Row(
            children: [
              OutlinedButton(
                key: const Key('sell_cancel_order_button'),
                onPressed: () => notifier.cancelOrder(context: context),
                style: OutlinedButton.styleFrom(
                  foregroundColor: DaiChainColors.mist,
                  side: const BorderSide(color: Colors.white24),
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 16),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                ),
                child: Text('Cancelar', style: GoogleFonts.outfit(fontSize: 14)),
              ),
              const SizedBox(width: 8),
              Expanded(
                flex: 38,
                child: OutlinedButton(
                  key: const Key('sell_preview_back_button'),
                  onPressed: () => notifier.backToInput(),
                  style: OutlinedButton.styleFrom(
                    foregroundColor: Colors.white,
                    side: const BorderSide(color: Colors.white24),
                    padding: const EdgeInsets.symmetric(vertical: 16),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                  child: Text('Editar', style: GoogleFonts.outfit(fontSize: 14)),
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                flex: 62,
                child: ElevatedButton.icon(
                  key: const Key('sell_confirm_button'),
                  onPressed: () => notifier.confirmSell(walletAddress: walletAddress),
                  icon: const Icon(Icons.check_circle_outline_rounded, size: 20),
                  label: Text(
                    'Confirmar Venda',
                    style: GoogleFonts.spaceGrotesk(fontSize: 15, fontWeight: FontWeight.bold),
                  ),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: Colors.orangeAccent,
                    foregroundColor: Colors.black,
                    padding: const EdgeInsets.symmetric(vertical: 16),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildConfirmingStep() {
    return GlassPanel(
      padding: const EdgeInsets.all(48),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          const SizedBox(
            width: 48,
            height: 48,
            child: CircularProgressIndicator(
              key: Key('sell_loading_indicator'),
              strokeWidth: 3,
              color: Colors.orangeAccent,
            ),
          ),
          const SizedBox(height: 24),
          Text(
            'Liquidando Ordem no Marketplace...',
            style: GoogleFonts.spaceGrotesk(
              fontSize: 18,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 8),
          Text(
            'Enviando requisição POST /Marketplace/sell para o Orquestrador.',
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 16),
          const LabMockBadge(isCompact: true),
        ],
      ),
    );
  }

  Widget _buildSuccessStep(SellState state, SellNotifier notifier) {
    final result = state.result!;

    return GlassPanel(
      key: const Key('sell_success_card'),
      padding: const EdgeInsets.all(28),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Center(
            child: Container(
              width: 64,
              height: 64,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: DaiChainColors.success.withValues(alpha: 0.15),
                border: Border.all(color: DaiChainColors.success, width: 2),
              ),
              child: const Icon(Icons.verified_rounded, size: 36, color: DaiChainColors.success),
            ),
          ),
          const SizedBox(height: 16),
          Text(
            'Venda Concluída com Sucesso!',
            textAlign: TextAlign.center,
            style: GoogleFonts.spaceGrotesk(
              fontSize: 22,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 6),
          Text(
            'Sua ordem foi processada e os valores foram atualizados no ambiente de laboratório.',
            textAlign: TextAlign.center,
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 24),

          // Comprovante
          Container(
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: DaiChainColors.slate.withValues(alpha: 0.5),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
            ),
            child: Column(
              children: [
                _buildSummaryRow('Quantidade Vendida', result.formattedAmount, isHighlight: true),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Valor Total Creditado', result.formattedTotal),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Carteira de Origem', result.walletAddress, isAddress: true),
                const Divider(color: Colors.white12, height: 20),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Text('Hash da Transação', style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist)),
                    Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Text(
                          result.shortTxHash,
                          key: const Key('sell_tx_hash'),
                          style: GoogleFonts.spaceGrotesk(fontSize: 12, color: DaiChainColors.gold),
                        ),
                        const SizedBox(width: 6),
                        IconButton(
                          key: const Key('sell_copy_hash_button'),
                          icon: const Icon(Icons.copy_rounded, size: 14, color: DaiChainColors.gold),
                          onPressed: () {
                            Clipboard.setData(ClipboardData(text: result.txHash));
                            ScaffoldMessenger.of(context).showSnackBar(
                              const SnackBar(content: Text('Hash copiado!')),
                            );
                          },
                          tooltip: 'Copiar Hash',
                          padding: EdgeInsets.zero,
                          constraints: const BoxConstraints(),
                        ),
                      ],
                    ),
                  ],
                ),
              ],
            ),
          ),
          const SizedBox(height: 24),

          // Botões de Ação
          Row(
            children: [
              Expanded(
                child: OutlinedButton(
                  key: const Key('sell_new_order_button'),
                  onPressed: () {
                    _amountController.clear();
                    notifier.reset();
                  },
                  style: OutlinedButton.styleFrom(
                    foregroundColor: Colors.white,
                    side: const BorderSide(color: Colors.white24),
                    padding: const EdgeInsets.symmetric(vertical: 16),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                  child: Text('Nova Venda', style: GoogleFonts.outfit(fontSize: 14)),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: ElevatedButton(
                  key: const Key('sell_view_wallet_button'),
                  onPressed: () => context.go('/wallet'),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: Colors.orangeAccent,
                    foregroundColor: Colors.black,
                    padding: const EdgeInsets.symmetric(vertical: 16),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                  child: Text(
                    'Ver na Carteira',
                    style: GoogleFonts.spaceGrotesk(fontSize: 15, fontWeight: FontWeight.bold),
                  ),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildErrorStep(
    SellState state,
    SellNotifier notifier,
    String walletAddress,
  ) {
    final errorInfo = state.errorInfo ??
        TradeErrorMapper.resolve(
          state.errorMessage ?? 'Ocorreu um erro ao comunicar com a API do Marketplace.',
        );

    return TradeErrorCard(
      error: errorInfo,
      isBuy: false,
      cardKey: const Key('sell_error_card'),
      messageKey: const Key('sell_error_message'),
      backButtonKey: const Key('sell_try_again_button'),
      onRetry: () => notifier.confirmSell(walletAddress: walletAddress),
      onRecalculate: () => notifier.recalculateQuote(walletAddress: walletAddress),
      onBack: () => notifier.backToInput(),
    );
  }

  Widget _buildSummaryRow(
    String label,
    String value, {
    bool isHighlight = false,
    bool isLarge = false,
    bool isAddress = false,
  }) {
    final displayValue = isAddress && value.length > 14
        ? '${value.substring(0, 8)}...${value.substring(value.length - 6)}'
        : value;

    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        Text(
          label,
          style: GoogleFonts.outfit(
            fontSize: isLarge ? 14 : 12,
            fontWeight: isLarge ? FontWeight.bold : FontWeight.normal,
            color: isLarge ? Colors.white : DaiChainColors.mist,
          ),
        ),
        Text(
          displayValue,
          style: GoogleFonts.spaceGrotesk(
            fontSize: isLarge ? 17 : 13,
            fontWeight: (isLarge || isHighlight) ? FontWeight.bold : FontWeight.w600,
            color: isHighlight
                ? Colors.orangeAccent
                : isLarge
                    ? DaiChainColors.gold
                    : Colors.white,
          ),
        ),
      ],
    );
  }
}
