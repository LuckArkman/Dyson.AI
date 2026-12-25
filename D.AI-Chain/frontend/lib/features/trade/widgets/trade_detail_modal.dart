import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../domain/trade/trade_models.dart';
import '../../../ui/components/glass_panel.dart';
import '../../../ui/components/lab_mock_badge.dart';
import '../../../ui/theme/daichain_theme.dart';

/// Modal para exibição detalhada de uma operação de negociação (Sprint 24 • T06).
class TradeDetailModal extends StatelessWidget {
  const TradeDetailModal({
    super.key,
    required this.trade,
    this.onClose,
  });

  final MarketplaceTrade trade;
  final VoidCallback? onClose;

  static Future<void> show(BuildContext context, MarketplaceTrade trade) {
    return showDialog(
      context: context,
      barrierDismissible: true,
      builder: (context) => TradeDetailModal(
        trade: trade,
        onClose: () => Navigator.of(context).pop(),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final isBuy = trade.isBuy;
    final accentColor = isBuy ? DaiChainColors.success : Colors.orangeAccent;
    final typeLabel = isBuy ? 'COMPRA' : 'VENDA';

    return Dialog(
      backgroundColor: Colors.transparent,
      insetPadding: const EdgeInsets.symmetric(horizontal: 20, vertical: 24),
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 540),
        child: GlassPanel(
          key: const Key('trade_detail_modal'),
          padding: const EdgeInsets.all(24),
          child: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                // Cabeçalho do modal
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Row(
                      children: [
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                          decoration: BoxDecoration(
                            color: accentColor.withValues(alpha: 0.15),
                            borderRadius: BorderRadius.circular(6),
                            border: Border.all(color: accentColor.withValues(alpha: 0.4)),
                          ),
                          child: Text(
                            typeLabel,
                            key: const Key('trade_detail_type_badge'),
                            style: GoogleFonts.spaceGrotesk(
                              fontSize: 12,
                              fontWeight: FontWeight.bold,
                              color: accentColor,
                            ),
                          ),
                        ),
                        const SizedBox(width: 10),
                        const LabMockBadge(isCompact: true),
                      ],
                    ),
                    IconButton(
                      key: const Key('trade_detail_close_button'),
                      icon: const Icon(Icons.close_rounded, color: Colors.white70),
                      onPressed: onClose ?? () => Navigator.of(context).pop(),
                      tooltip: 'Fechar',
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Text(
                  'Detalhes do Trade',
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 20,
                    fontWeight: FontWeight.bold,
                    color: Colors.white,
                  ),
                ),
              const SizedBox(height: 4),
              Text(
                'Metadados completos sincronizados do Orquestrador e histórico de carteira.',
                style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
              ),
              const SizedBox(height: 20),

              // Painel de Detalhes
              Container(
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: DaiChainColors.slate.withValues(alpha: 0.5),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
                ),
                child: Column(
                  children: [
                    _buildRow(
                      'Identificador (ID)',
                      trade.id,
                      key: 'trade_detail_id',
                      canCopy: true,
                      context: context,
                    ),
                    const Divider(color: Colors.white12, height: 18),
                    _buildRow(
                      'Par de Negociação',
                      trade.pair,
                      key: 'trade_detail_pair',
                    ),
                    const Divider(color: Colors.white12, height: 18),
                    _buildRow(
                      'Quantidade',
                      trade.formattedAmount,
                      key: 'trade_detail_amount',
                      valueColor: accentColor,
                      isBold: true,
                    ),
                    const Divider(color: Colors.white12, height: 18),
                    _buildRow(
                      'Preço Unitário',
                      trade.formattedPrice,
                      key: 'trade_detail_price',
                    ),
                    const Divider(color: Colors.white12, height: 18),
                    _buildRow(
                      'Total Liquidado (USD)',
                      trade.formattedTotal,
                      key: 'trade_detail_total',
                      valueColor: DaiChainColors.gold,
                      isBold: true,
                    ),
                    const Divider(color: Colors.white12, height: 18),
                    _buildRow(
                      'Data e Horário',
                      '${trade.formattedTime} (${trade.time.toIso8601String().substring(0, 19)})',
                      key: 'trade_detail_time',
                    ),
                    if (trade.notes != null && trade.notes!.isNotEmpty) ...[
                      const Divider(color: Colors.white12, height: 18),
                      _buildRow(
                        'Notas da Carteira',
                        trade.notes!,
                        key: 'trade_detail_notes',
                        isHighlight: true,
                      ),
                    ],
                    if (trade.txHash != null && trade.txHash!.isNotEmpty) ...[
                      const Divider(color: Colors.white12, height: 18),
                      _buildRow(
                        'Hash da Transação',
                        trade.txHash!,
                        key: 'trade_detail_hash',
                        canCopy: true,
                        context: context,
                      ),
                    ],
                  ],
                ),
              ),
              const SizedBox(height: 20),

              // Botão de Fechar
              ElevatedButton(
                key: const Key('trade_detail_dismiss_button'),
                onPressed: onClose ?? () => Navigator.of(context).pop(),
                style: ElevatedButton.styleFrom(
                  backgroundColor: DaiChainColors.slate,
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(vertical: 14),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                ),
                child: Text(
                  'Fechar Detalhes',
                  style: GoogleFonts.spaceGrotesk(fontSize: 15, fontWeight: FontWeight.bold),
                ),
              ),
            ],
          ),
        ),
        ),
      ),
    );
  }

  Widget _buildRow(
    String label,
    String value, {
    required String key,
    Color? valueColor,
    bool isBold = false,
    bool isHighlight = false,
    bool canCopy = false,
    BuildContext? context,
  }) {
    final displayValue = value.length > 24 && !canCopy
        ? '${value.substring(0, 12)}...${value.substring(value.length - 8)}'
        : value;

    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        Text(
          label,
          style: GoogleFonts.outfit(
            fontSize: 12,
            color: isHighlight ? Colors.amberAccent : DaiChainColors.mist,
            fontWeight: isHighlight ? FontWeight.w600 : FontWeight.normal,
          ),
        ),
        const SizedBox(width: 8),
        Flexible(
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Flexible(
                child: Text(
                  displayValue,
                  key: Key(key),
                  textAlign: TextAlign.end,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 13,
                    fontWeight: isBold ? FontWeight.bold : FontWeight.w500,
                    color: valueColor ?? Colors.white,
                  ),
                ),
              ),
              if (canCopy && context != null) ...[
                const SizedBox(width: 4),
                IconButton(
                  icon: const Icon(Icons.copy_rounded, size: 14, color: DaiChainColors.gold),
                  padding: EdgeInsets.zero,
                  constraints: const BoxConstraints(),
                  tooltip: 'Copiar',
                  onPressed: () {
                    Clipboard.setData(ClipboardData(text: value));
                    ScaffoldMessenger.of(context).showSnackBar(
                      SnackBar(content: Text('$label copiado!')),
                    );
                  },
                ),
              ],
            ],
          ),
        ),
      ],
    );
  }
}
