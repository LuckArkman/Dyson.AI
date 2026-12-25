import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../data/repositories/balance_repository.dart';
import '../../data/repositories/market_repository.dart';
import '../../data/repositories/trade_repository.dart';
import '../../data/repositories/wallet_repository.dart';
import '../../l10n/app_localizations.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/lab_mock_badge.dart';
import '../../ui/theme/daichain_theme.dart';
import 'widgets/trade_error_card.dart';

/// Página completa do Fluxo de Compra (Buy Flow: Preview → Confirm → Result) (Sprint 22 • T03/T05).
class BuyPage extends ConsumerStatefulWidget {
  const BuyPage({
    super.key,
    this.initialPair = 'DTC/USD',
    this.initialAmount,
  });

  final String initialPair;
  final double? initialAmount;

  @override
  ConsumerState<BuyPage> createState() => _BuyPageState();
}

class _BuyPageState extends ConsumerState<BuyPage> {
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
      ref.read(buyStateProvider.notifier).setPair(widget.initialPair, item.price);
      if (widget.initialAmount != null && widget.initialAmount! > 0) {
        ref.read(buyStateProvider.notifier).setAmount(widget.initialAmount!);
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
    final buyState = ref.watch(buyStateProvider);
    final buyNotifier = ref.read(buyStateProvider.notifier);
    final walletState = ref.watch(walletStateProvider);
    final portfolioState = ref.watch(portfolioStateProvider);
    final isDesktop = MediaQuery.of(context).size.width >= 900;

    final userAddress = walletState.address ?? '0x71C634C2447934366130ef50c1E21980327f3B29';
    final dtcBalance = portfolioState.totalAvailableDisplay;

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
                _buildMarketAndWalletInfo(buyState, userAddress, dtcBalance),
                const SizedBox(height: 20),
                switch (buyState.step) {
                  BuyStep.input => _buildInputStep(buyState, buyNotifier, userAddress),
                  BuyStep.preview => _buildPreviewStep(buyState, buyNotifier, userAddress),
                  BuyStep.confirming => _buildConfirmingStep(),
                  BuyStep.success => _buildSuccessStep(buyState, buyNotifier),
                  BuyStep.error => _buildErrorStep(buyState, buyNotifier, userAddress),
                },
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildHeader(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final backTooltip = l10n?.backToTrade ?? 'Voltar para Negociação';
    final buyTitle = l10n?.buyTitle ?? 'Comprar DTC';
    final buySubtitle = l10n?.buySubtitle ??
        'Adquira tokens DTC no laboratório de liquidez da DAI Chain com liquidação instantânea.';

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          children: [
            IconButton(
              key: const Key('buy_back_button'),
              icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
              onPressed: () {
                if (context.canPop()) {
                  context.pop();
                } else {
                  context.go('/trade');
                }
              },
              tooltip: backTooltip,
            ),
            const SizedBox(width: 8),
            Text(
              buyTitle,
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
            buySubtitle,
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
    BuyState buyState,
    String walletAddress,
    String dtcBalance,
  ) {
    final shortAddress = walletAddress.length > 14
        ? '${walletAddress.substring(0, 6)}...${walletAddress.substring(walletAddress.length - 4)}'
        : walletAddress;

    return GlassPanel(
      padding: const EdgeInsets.all(16),
      child: Wrap(
        alignment: WrapAlignment.spaceBetween,
        crossAxisAlignment: WrapCrossAlignment.center,
        spacing: 16,
        runSpacing: 10,
        children: [
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Container(
                width: 38,
                height: 38,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: DaiChainColors.gold.withValues(alpha: 0.15),
                  border: Border.all(color: DaiChainColors.gold),
                ),
                alignment: Alignment.center,
                child: Text(
                  'DTC',
                  style: GoogleFonts.spaceGrotesk(
                    fontWeight: FontWeight.bold,
                    color: DaiChainColors.gold,
                    fontSize: 11,
                  ),
                ),
              ),
              const SizedBox(width: 10),
              Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Cotação ${buyState.pair}',
                    style: GoogleFonts.outfit(
                      fontSize: 11,
                      color: DaiChainColors.mist,
                    ),
                  ),
                  Text(
                    '\$ ${buyState.unitPrice.toStringAsFixed(4)} USD',
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 15,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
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
                    'Carteira Conectada ($shortAddress)',
                    style: GoogleFonts.outfit(
                      fontSize: 11,
                      color: DaiChainColors.mist,
                    ),
                  ),
                  Text(
                    'Saldo: $dtcBalance',
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 14,
                      fontWeight: FontWeight.w600,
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
    BuyState state,
    BuyNotifier notifier,
    String walletAddress,
  ) {
    final presets = [25.0, 50.0, 100.0, 250.0, 500.0];

    return GlassPanel(
      padding: const EdgeInsets.all(24),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                '1. Informe a Quantidade',
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 18,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
              const LabMockBadge(isCompact: true),
            ],
          ),
          const SizedBox(height: 8),
          Text(
            'Escolha a quantidade de DTC que deseja adquirir.',
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 20),

          // Campo de Entrada
          Semantics(
            textField: true,
            label: 'Quantidade de DTC a comprar',
            child: TextField(
              key: const Key('buy_amount_input'),
              controller: _amountController,
              keyboardType: const TextInputType.numberWithOptions(decimal: true),
              textInputAction: TextInputAction.done,
              onSubmitted: (_) {
                final parsed = double.tryParse(_amountController.text) ?? 0.0;
                if (parsed > 0) {
                  notifier.setAmount(parsed);
                  notifier.generatePreview(walletAddress: walletAddress);
                }
              },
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
                labelText: 'Quantidade (DTC)',
                labelStyle: GoogleFonts.outfit(color: DaiChainColors.mist),
                hintText: '0.00',
                hintStyle: GoogleFonts.spaceGrotesk(color: DaiChainColors.mist.withValues(alpha: 0.7)),
                suffixIcon: Padding(
                  padding: const EdgeInsets.only(right: 16),
                  child: Center(
                    widthFactor: 1,
                    child: Text(
                      'DTC',
                      style: GoogleFonts.spaceGrotesk(
                        color: DaiChainColors.gold,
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
                  borderSide: const BorderSide(color: DaiChainColors.gold, width: 2.0),
                ),
              ),
            ),
          ),
          const SizedBox(height: 12),

          // Atalhos rápidos de quantidade
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: presets.map((preset) {
              return Semantics(
                button: true,
                label: 'Adicionar ${preset.toInt()} DTC',
                child: ActionChip(
                  key: Key('buy_preset_${preset.toInt()}'),
                  label: Text('+${preset.toInt()} DTC'),
                  labelStyle: GoogleFonts.outfit(
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: state.amount == preset ? Colors.black : Colors.white,
                  ),
                  backgroundColor: state.amount == preset
                      ? DaiChainColors.gold
                      : DaiChainColors.slate.withValues(alpha: 0.5),
                  side: BorderSide(
                    color: state.amount == preset
                        ? DaiChainColors.gold
                        : Colors.white.withValues(alpha: 0.1),
                  ),
                  onPressed: () {
                    _amountController.text = preset.toStringAsFixed(0);
                    notifier.setAmount(preset);
                  },
                ),
              );
            }).toList(),
          ),
          const SizedBox(height: 24),

          // Estimativa em USD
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
                      'Estimativa a Pagar',
                      style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      'Taxa de rede Dyson: Isenta',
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
                  key: const Key('buy_total_usd_preview'),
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
          Semantics(
            button: true,
            enabled: state.canPreview,
            label: 'Revisar Detalhes da Compra',
            child: ElevatedButton(
              key: const Key('buy_review_button'),
              onPressed: state.canPreview
                  ? () {
                      final ok = notifier.generatePreview(walletAddress: walletAddress);
                      if (!ok) {
                        ScaffoldMessenger.of(context).showSnackBar(
                          const SnackBar(
                            content: Text('Informe uma quantidade válida para compra.'),
                            backgroundColor: DaiChainColors.danger,
                          ),
                        );
                      }
                    }
                  : null,
              style: ElevatedButton.styleFrom(
                backgroundColor: DaiChainColors.gold,
                foregroundColor: Colors.black,
                padding: const EdgeInsets.symmetric(vertical: 16),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                disabledBackgroundColor: Colors.white12,
              ),
              child: Text(
                'Revisar Compra',
                style: GoogleFonts.spaceGrotesk(fontSize: 16, fontWeight: FontWeight.bold),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildPreviewStep(
    BuyState state,
    BuyNotifier notifier,
    String walletAddress,
  ) {
    final preview = state.preview!;

    return GlassPanel(
      key: const Key('buy_preview_card'),
      padding: const EdgeInsets.all(24),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                '2. Confirmar Ordem de Compra',
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 18,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
              const LabMockBadge(isCompact: true),
            ],
          ),
          const SizedBox(height: 6),
          Text(
            'Revise os valores e os dados da transação antes de confirmar a execução.',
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
                _buildSummaryRow('Quantidade a Receber', preview.formattedAmount, isHighlight: true),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Preço Unitário Bloqueado', preview.formattedUnitPrice),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Subtotal', preview.formattedSubtotal),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Taxa de Rede (Dyson)', preview.formattedFee),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Impacto Estimado (Spread)', '${preview.estimatedSlippagePercent}%'),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Carteira de Destino', preview.walletAddress, isAddress: true),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Total a Pagar', preview.formattedTotal, isLarge: true),
              ],
            ),
          ),
          const SizedBox(height: 24),

          // Botões de Ação (Cancelar, Editar e Confirmar)
          Row(
            children: [
              OutlinedButton(
                key: const Key('buy_cancel_order_button'),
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
                  key: const Key('buy_preview_back_button'),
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
                  key: const Key('buy_confirm_button'),
                  onPressed: () => notifier.confirmBuy(walletAddress: walletAddress),
                  icon: const Icon(Icons.check_circle_outline_rounded, size: 20),
                  label: Text(
                    'Confirmar Compra',
                    style: GoogleFonts.spaceGrotesk(fontSize: 15, fontWeight: FontWeight.bold),
                  ),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: DaiChainColors.success,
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
              key: Key('buy_loading_indicator'),
              strokeWidth: 3,
              color: DaiChainColors.gold,
            ),
          ),
          const SizedBox(height: 24),
          Text(
            'Executando Ordem no Marketplace...',
            style: GoogleFonts.spaceGrotesk(
              fontSize: 18,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 8),
          Text(
            'Enviando requisição POST /Marketplace/buy para o Orquestrador.',
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 16),
          const LabMockBadge(isCompact: true),
        ],
      ),
    );
  }

  Widget _buildSuccessStep(BuyState state, BuyNotifier notifier) {
    final result = state.result!;

    return GlassPanel(
      key: const Key('buy_success_card'),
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
            'Compra Concluída com Sucesso!',
            textAlign: TextAlign.center,
            style: GoogleFonts.spaceGrotesk(
              fontSize: 22,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 6),
          Text(
            'Os tokens foram creditados em sua carteira no ambiente de laboratório.',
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
                _buildSummaryRow('Quantidade Creditada', result.formattedAmount, isHighlight: true),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Valor Total Pago', result.formattedTotal),
                const Divider(color: Colors.white12, height: 20),
                _buildSummaryRow('Carteira Creditada', result.walletAddress, isAddress: true),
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
                          key: const Key('buy_tx_hash'),
                          style: GoogleFonts.spaceGrotesk(fontSize: 12, color: DaiChainColors.gold),
                        ),
                        const SizedBox(width: 6),
                        IconButton(
                          key: const Key('buy_copy_hash_button'),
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
                  key: const Key('buy_new_order_button'),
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
                  child: Text('Nova Compra', style: GoogleFonts.outfit(fontSize: 14)),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: ElevatedButton(
                  key: const Key('buy_view_wallet_button'),
                  onPressed: () => context.go('/wallet'),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: DaiChainColors.gold,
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
    BuyState state,
    BuyNotifier notifier,
    String walletAddress,
  ) {
    final errorInfo = state.errorInfo ??
        TradeErrorMapper.resolve(
          state.errorMessage ?? 'Ocorreu um erro ao comunicar com a API do Marketplace.',
        );

    return TradeErrorCard(
      error: errorInfo,
      isBuy: true,
      cardKey: const Key('buy_error_card'),
      messageKey: const Key('buy_error_message'),
      backButtonKey: const Key('buy_try_again_button'),
      onRetry: () => notifier.confirmBuy(walletAddress: walletAddress),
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
                ? DaiChainColors.success
                : isLarge
                    ? DaiChainColors.gold
                    : Colors.white,
          ),
        ),
      ],
    );
  }
}
