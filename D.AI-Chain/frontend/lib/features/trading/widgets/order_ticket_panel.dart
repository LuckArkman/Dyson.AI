import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../data/repositories/market_repository.dart';
import '../../../l10n/app_localizations.dart';
import '../../../ui/components/glass_panel.dart';
import '../../../ui/theme/daichain_theme.dart';

/// Boleta de Negociação Spot (Order Ticket) (F03 Reduzido • Sprint 28).
/// Mapeada estritamente aos fluxos canônicos de Buy (Sprint 22) e Sell (Sprint 23).
///
/// REGRAS INEGOCIÁVEIS:
/// - Apenas ordens Market (a mercado) de Compra e Venda estão ativas.
/// - Ordens Limit e Stop desabilitadas com tooltip "não suportado" e sem chamadas de rede/API.
/// - Sem alavancagem, margem ou CFDs (ADR 26 • Sprint 26).
/// - Integração direta aos endpoints e máquinas de estado do Marketplace.
class OrderTicketPanel extends ConsumerStatefulWidget {
  const OrderTicketPanel({
    super.key,
    required this.activeItem,
    required this.dtcBalance,
    required this.walletAddress,
    this.initialAmount,
    this.initialSideIsBuy = true,
    this.onOrderSubmitted,
  });

  final MarketTickerItem activeItem;
  final String dtcBalance;
  final String walletAddress;
  final double? initialAmount;
  final bool initialSideIsBuy;
  final void Function(bool isBuy, String pair, double amount)? onOrderSubmitted;

  @override
  ConsumerState<OrderTicketPanel> createState() => _OrderTicketPanelState();
}

class _OrderTicketPanelState extends ConsumerState<OrderTicketPanel> {
  late bool _isBuySide;
  late final TextEditingController _amountController;

  @override
  void initState() {
    super.initState();
    _isBuySide = widget.initialSideIsBuy;
    final initText = widget.initialAmount != null && widget.initialAmount! > 0
        ? widget.initialAmount!.toStringAsFixed(2)
        : '';
    _amountController = TextEditingController(text: initText);
  }

  @override
  void dispose() {
    _amountController.dispose();
    super.dispose();
  }

  double get _currentAmount => double.tryParse(_amountController.text) ?? 0.0;

  double _parseAvailableBalance() {
    // Tenta extrair o valor numérico do display de saldo (ex: "500.00 DTC" -> 500.00)
    final cleaned = widget.dtcBalance.replaceAll(RegExp(r'[^0-9.]'), '');
    final parsed = double.tryParse(cleaned);
    if (parsed != null && parsed > 0) return parsed;
    return 100.0; // Fallback para ambiente de laboratório
  }

  void _applyPercentagePreset(double fraction) {
    final available = _parseAvailableBalance();
    final calculated = available * fraction;
    _amountController.text = calculated > 0 ? calculated.toStringAsFixed(2) : '0';
    setState(() {});
  }

  void _handleLimitStopTapped() {
    // Garante que Limit/Stop não dispara requisições de rede e informa o usuário
    ScaffoldMessenger.of(context).hideCurrentSnackBar();
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(
        content: Text(
          'Tipo de ordem não suportado. Apenas ordens Spot a Mercado estão ativas no momento.',
        ),
        duration: Duration(seconds: 2),
      ),
    );
  }

  void _submitOrder() {
    final amount = _currentAmount;
    if (amount <= 0) return;

    if (widget.onOrderSubmitted != null) {
      widget.onOrderSubmitted!(_isBuySide, widget.activeItem.pair, amount);
      return;
    }

    // Direciona para o fluxo canônico seguro de Compra ou Venda Spot (Sprint 22 e 23)
    if (_isBuySide) {
      context.go('/trade/buy?pair=${widget.activeItem.pair}&amount=$amount');
    } else {
      context.go('/trade/sell?pair=${widget.activeItem.pair}&amount=$amount');
    }
  }

  @override
  Widget build(BuildContext context) {
    final amount = _currentAmount;
    final totalUsd = amount * widget.activeItem.price;
    final l10n = AppLocalizations.of(context);
    final orderTicketTitle = l10n?.orderTicketTitle ?? 'Boleta Spot';
    final availableBalanceLabel = l10n?.availableBalanceLabel ?? 'Saldo disponível:';
    final buyTabLabel = l10n != null
        ? '${l10n.orderBuyTab} ${widget.activeItem.baseAsset}'
        : 'Comprar ${widget.activeItem.baseAsset}';
    final sellTabLabel = l10n != null
        ? '${l10n.orderSellTab} ${widget.activeItem.baseAsset}'
        : 'Vender ${widget.activeItem.baseAsset}';
    final submitBuyText = l10n != null
        ? 'Avançar para ${l10n.orderBuyTab} Spot'
        : 'Avançar para Compra Spot';
    final submitSellText = l10n != null
        ? 'Avançar para ${l10n.orderSellTab} Spot'
        : 'Avançar para Venda Spot';

    return GlassPanel(
      key: const Key('trading_order_ticket_panel'),
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          // Título e Saldo
          Text(
            orderTicketTitle,
            style: GoogleFonts.spaceGrotesk(
              fontSize: 16,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 4),
          Text(
            '$availableBalanceLabel ${widget.dtcBalance}',
            style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 16),

          // Seletor Comprar / Vender
          Container(
            padding: const EdgeInsets.all(4),
            decoration: BoxDecoration(
              color: DaiChainColors.slate.withValues(alpha: 0.6),
              borderRadius: BorderRadius.circular(10),
            ),
            child: Row(
              children: [
                Expanded(
                  child: Semantics(
                    container: true,
                    excludeSemantics: true,
                    button: true,
                    selected: _isBuySide,
                    label: 'Aba $buyTabLabel',
                    child: InkWell(
                      key: const Key('trading_side_buy_tab'),
                      onTap: () => setState(() => _isBuySide = true),
                      borderRadius: BorderRadius.circular(8),
                      child: Container(
                        padding: const EdgeInsets.symmetric(vertical: 10),
                        alignment: Alignment.center,
                        decoration: BoxDecoration(
                          color: _isBuySide ? DaiChainColors.success : Colors.transparent,
                          borderRadius: BorderRadius.circular(8),
                        ),
                        child: Text(
                          buyTabLabel,
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 13,
                            fontWeight: FontWeight.bold,
                            color: _isBuySide ? Colors.black : Colors.white70,
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
                Expanded(
                  child: Semantics(
                    container: true,
                    excludeSemantics: true,
                    button: true,
                    selected: !_isBuySide,
                    label: 'Aba $sellTabLabel',
                    child: InkWell(
                      key: const Key('trading_side_sell_tab'),
                      onTap: () => setState(() => _isBuySide = false),
                      borderRadius: BorderRadius.circular(8),
                      child: Container(
                        padding: const EdgeInsets.symmetric(vertical: 10),
                        alignment: Alignment.center,
                        decoration: BoxDecoration(
                          color: !_isBuySide ? Colors.orangeAccent : Colors.transparent,
                          borderRadius: BorderRadius.circular(8),
                        ),
                        child: Text(
                          sellTabLabel,
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 13,
                            fontWeight: FontWeight.bold,
                            color: !_isBuySide ? Colors.black : Colors.white70,
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 16),

          // Tipo de Ordem: A Mercado (Ativo) vs Limit (Desabilitado transparente com tooltip "não suportado")
          Row(
            children: [
              Expanded(
                child: Container(
                  padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 4),
                  alignment: Alignment.center,
                  decoration: BoxDecoration(
                    color: DaiChainColors.slateMid,
                    borderRadius: BorderRadius.circular(6),
                    border: Border.all(color: DaiChainColors.gold.withValues(alpha: 0.6)),
                  ),
                  child: FittedBox(
                    fit: BoxFit.scaleDown,
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.center,
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        const Icon(Icons.bolt_rounded, size: 14, color: DaiChainColors.gold),
                        const SizedBox(width: 4),
                        Text(
                          'A Mercado (Spot)',
                          key: const Key('trading_order_type_market'),
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 12,
                            fontWeight: FontWeight.bold,
                            color: DaiChainColors.gold,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: Tooltip(
                  message: 'Tipo de ordem não suportado no momento. A DAI Chain opera exclusivamente com liquidação spot a mercado nesta versão.',
                  child: InkWell(
                    key: const Key('trading_order_type_limit_disabled'),
                    onTap: _handleLimitStopTapped,
                    borderRadius: BorderRadius.circular(6),
                    child: Container(
                      padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 4),
                      alignment: Alignment.center,
                      decoration: BoxDecoration(
                        color: Colors.white.withValues(alpha: 0.03),
                        borderRadius: BorderRadius.circular(6),
                        border: Border.all(color: Colors.white12),
                      ),
                      child: FittedBox(
                        fit: BoxFit.scaleDown,
                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.center,
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Text(
                              'Limit / Stop',
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 12,
                                color: Colors.white38,
                              ),
                            ),
                            const SizedBox(width: 4),
                            const Icon(Icons.lock_outline_rounded, size: 12, color: Colors.white38),
                          ],
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 16),

          // Aviso Explícito de Compliance (ADR_FOREX_SCOPE / Sprint 26)
          Container(
            padding: const EdgeInsets.all(10),
            decoration: BoxDecoration(
              color: DaiChainColors.slateMid.withValues(alpha: 0.4),
              borderRadius: BorderRadius.circular(8),
              border: Border.all(color: Colors.white.withValues(alpha: 0.05)),
            ),
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Icon(Icons.shield_outlined, size: 16, color: DaiChainColors.success),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    'Liquidação 100% à vista. Operações marginais ou alavancagem não são suportadas.',
                    key: const Key('trading_spot_compliance_notice'),
                    style: GoogleFonts.outfit(fontSize: 11, color: DaiChainColors.mist),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 16),

          // Campo Quantidade
          Semantics(
            textField: true,
            label: 'Quantidade de ${widget.activeItem.baseAsset} para negociar',
            child: TextField(
              key: const Key('trading_amount_input'),
              controller: _amountController,
              keyboardType: const TextInputType.numberWithOptions(decimal: true),
              textInputAction: TextInputAction.done,
              onSubmitted: (_) => _submitOrder(),
              style: GoogleFonts.spaceGrotesk(
                fontSize: 18,
                fontWeight: FontWeight.bold,
                color: Colors.white,
              ),
              decoration: InputDecoration(
                labelText: 'Quantidade (${widget.activeItem.baseAsset})',
                labelStyle: GoogleFonts.outfit(color: DaiChainColors.mist, fontSize: 13),
                hintText: '0.00',
                hintStyle: GoogleFonts.spaceGrotesk(color: DaiChainColors.mist.withValues(alpha: 0.7)),
                filled: true,
                fillColor: DaiChainColors.slate.withValues(alpha: 0.6),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(10),
                  borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.1)),
                ),
                suffixIcon: Padding(
                  padding: const EdgeInsets.only(right: 12),
                  child: Center(
                    widthFactor: 1,
                    child: Text(
                      widget.activeItem.baseAsset,
                      style: GoogleFonts.spaceGrotesk(
                        fontWeight: FontWeight.bold,
                        color: _isBuySide ? DaiChainColors.gold : Colors.orangeAccent,
                      ),
                    ),
                  ),
                ),
              ),
              onChanged: (_) => setState(() {}),
            ),
          ),
          const SizedBox(height: 12),

          // Atalhos rápidos percentuais (25%, 50%, 75%, MÁX)
          Row(
            children: [0.25, 0.50, 0.75, 1.0].map((fraction) {
              final label = fraction == 1.0 ? 'MÁX' : '${(fraction * 100).toInt()}%';
              return Expanded(
                child: Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 2),
                  child: Semantics(
                    button: true,
                    label: 'Definir $label do saldo disponível',
                    child: OutlinedButton(
                      key: Key('trading_preset_${label.toLowerCase()}'),
                      onPressed: () => _applyPercentagePreset(fraction),
                      style: OutlinedButton.styleFrom(
                        padding: const EdgeInsets.symmetric(vertical: 8),
                        side: const BorderSide(color: Colors.white12),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(6)),
                      ),
                      child: Text(
                        label,
                        style: GoogleFonts.spaceGrotesk(fontSize: 11, color: Colors.white70),
                      ),
                    ),
                  ),
                ),
              );
            }).toList(),
          ),
          const SizedBox(height: 16),

          // Total Estimado
          Container(
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: DaiChainColors.slate.withValues(alpha: 0.5),
              borderRadius: BorderRadius.circular(8),
              border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
            ),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Expanded(
                  child: Text(
                    _isBuySide ? 'Total a Pagar' : 'Total a Receber',
                    style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
                  ),
                ),
                FittedBox(
                  fit: BoxFit.scaleDown,
                  child: Text(
                    '\$ ${totalUsd.toStringAsFixed(2)} USD',
                    key: const Key('trading_total_usd_text'),
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 15,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                ),
              ],
            ),
          ),
          const Spacer(),

          // Botão de Execução Spot
          Semantics(
            container: true,
            excludeSemantics: true,
            button: true,
            enabled: amount > 0,
            label: _isBuySide
                ? '$submitBuyText de ${widget.activeItem.baseAsset}'
                : '$submitSellText de ${widget.activeItem.baseAsset}',
            child: ElevatedButton(
              key: const Key('trading_submit_order_button'),
              onPressed: amount > 0 ? _submitOrder : null,
              style: ElevatedButton.styleFrom(
                backgroundColor: _isBuySide ? DaiChainColors.success : Colors.orangeAccent,
                foregroundColor: Colors.black,
                padding: const EdgeInsets.symmetric(vertical: 16),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                disabledBackgroundColor: Colors.white12,
              ),
              child: Text(
                _isBuySide ? submitBuyText : submitSellText,
                style: GoogleFonts.spaceGrotesk(fontSize: 15, fontWeight: FontWeight.bold),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
