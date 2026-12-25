import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../data/repositories/trade_repository.dart';
import '../../../domain/trade/trade_models.dart';
import '../../../ui/components/glass_panel.dart';
import '../../../ui/components/lab_mock_badge.dart';
import '../../../ui/theme/daichain_theme.dart';
import 'trade_detail_modal.dart';

/// Tabela responsiva de Histórico de Negociações com busca e filtros (Sprint 24 • T06).
class TradeHistoryTable extends ConsumerStatefulWidget {
  const TradeHistoryTable({
    super.key,
    this.onSelectTrade,
  });

  final void Function(MarketplaceTrade trade)? onSelectTrade;

  @override
  ConsumerState<TradeHistoryTable> createState() => _TradeHistoryTableState();
}

class _TradeHistoryTableState extends ConsumerState<TradeHistoryTable> {
  final _searchController = TextEditingController();

  @override
  void dispose() {
    _searchController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final historyState = ref.watch(tradeHistoryStateProvider);
    final notifier = ref.read(tradeHistoryStateProvider.notifier);
    final isDesktop = MediaQuery.of(context).size.width >= 900;

    return SingleChildScrollView(
      child: GlassPanel(
        padding: const EdgeInsets.all(24),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            _buildHeader(notifier, historyState),
            const SizedBox(height: 16),
            _buildFilters(notifier, historyState),
            const SizedBox(height: 16),
            if (historyState.isLoading && historyState.trades.isEmpty)
              _buildLoadingState()
            else if (historyState.errorMessage != null && historyState.trades.isEmpty)
              _buildErrorState(notifier, historyState.errorMessage!)
            else if (historyState.filteredTrades.isEmpty)
              _buildEmptyState(notifier)
            else
              isDesktop
                  ? _buildDesktopTable(historyState.filteredTrades)
                  : _buildMobileList(historyState.filteredTrades),
          ],
        ),
      ),
    );
  }

  Widget _buildHeader(TradeHistoryNotifier notifier, TradeHistoryState state) {
    return Wrap(
      alignment: WrapAlignment.spaceBetween,
      crossAxisAlignment: WrapCrossAlignment.center,
      spacing: 12,
      runSpacing: 12,
      children: [
        Wrap(
          crossAxisAlignment: WrapCrossAlignment.center,
          spacing: 8,
          runSpacing: 6,
          children: [
            const Icon(Icons.history_rounded, color: DaiChainColors.gold, size: 22),
            Text(
              'Histórico de Execuções',
              style: GoogleFonts.spaceGrotesk(
                fontSize: 18,
                fontWeight: FontWeight.bold,
                color: Colors.white,
              ),
            ),
            const SizedBox(width: 4),
            const LabMockBadge(isCompact: true),
          ],
        ),
        Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (state.lastUpdated != null)
              Padding(
                padding: const EdgeInsets.only(right: 8),
                child: Text(
                  'Atualizado: ${_formatTime(state.lastUpdated!)}',
                  style: GoogleFonts.outfit(fontSize: 11, color: DaiChainColors.mist),
                ),
              ),
            IconButton(
              key: const Key('trade_history_refresh_button'),
              icon: state.isLoading
                  ? const SizedBox(
                      width: 18,
                      height: 18,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                        color: DaiChainColors.gold,
                      ),
                    )
                  : const Icon(Icons.refresh_rounded, color: Colors.white70, size: 20),
              onPressed: state.isLoading ? null : () => notifier.refresh(),
              tooltip: 'Atualizar Lista',
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildFilters(TradeHistoryNotifier notifier, TradeHistoryState state) {
    return Wrap(
      alignment: WrapAlignment.spaceBetween,
      crossAxisAlignment: WrapCrossAlignment.center,
      spacing: 12,
      runSpacing: 12,
      children: [
        // Chips de Filtro por Tipo
        Wrap(
          spacing: 8,
          runSpacing: 8,
          children: [
            _buildFilterChip(
              label: 'Todos',
              type: TradeFilterType.all,
              selected: state.selectedFilter == TradeFilterType.all,
              key: 'trade_filter_all',
              onTap: () => notifier.setFilter(TradeFilterType.all),
            ),
            _buildFilterChip(
              label: 'Compras (Buy)',
              type: TradeFilterType.buy,
              selected: state.selectedFilter == TradeFilterType.buy,
              key: 'trade_filter_buy',
              accentColor: DaiChainColors.success,
              onTap: () => notifier.setFilter(TradeFilterType.buy),
            ),
            _buildFilterChip(
              label: 'Vendas (Sell)',
              type: TradeFilterType.sell,
              selected: state.selectedFilter == TradeFilterType.sell,
              key: 'trade_filter_sell',
              accentColor: Colors.orangeAccent,
              onTap: () => notifier.setFilter(TradeFilterType.sell),
            ),
          ],
        ),

        // Campo de Busca Textual
        ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 280),
          child: TextField(
            key: const Key('trade_history_search_input'),
            controller: _searchController,
            onChanged: (val) => notifier.setSearchQuery(val),
            style: GoogleFonts.outfit(fontSize: 13, color: Colors.white),
            decoration: InputDecoration(
              isDense: true,
              hintText: 'Buscar por ID, valor, notas...',
              hintStyle: GoogleFonts.outfit(color: Colors.white30, fontSize: 12),
              prefixIcon: const Icon(Icons.search_rounded, size: 18, color: DaiChainColors.mist),
              suffixIcon: _searchController.text.isNotEmpty
                  ? IconButton(
                      icon: const Icon(Icons.clear_rounded, size: 16, color: DaiChainColors.mist),
                      onPressed: () {
                        _searchController.clear();
                        notifier.setSearchQuery('');
                      },
                    )
                  : null,
              filled: true,
              fillColor: DaiChainColors.slate.withValues(alpha: 0.5),
              contentPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(10),
                borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.1)),
              ),
              focusedBorder: OutlineInputBorder(
                borderRadius: BorderRadius.circular(10),
                borderSide: const BorderSide(color: DaiChainColors.gold, width: 1.2),
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildFilterChip({
    required String label,
    required TradeFilterType type,
    required bool selected,
    required String key,
    required VoidCallback onTap,
    Color? accentColor,
  }) {
    final activeColor = accentColor ?? DaiChainColors.gold;

    return ActionChip(
      key: Key(key),
      onPressed: onTap,
      label: Text(label),
      labelStyle: GoogleFonts.outfit(
        fontSize: 12,
        fontWeight: selected ? FontWeight.bold : FontWeight.w500,
        color: selected ? Colors.black : Colors.white,
      ),
      backgroundColor: selected ? activeColor : DaiChainColors.slate.withValues(alpha: 0.4),
      side: BorderSide(
        color: selected ? activeColor : Colors.white.withValues(alpha: 0.12),
      ),
    );
  }

  Widget _buildDesktopTable(List<MarketplaceTrade> trades) {
    return Container(
      decoration: BoxDecoration(
        color: DaiChainColors.slate.withValues(alpha: 0.3),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
      ),
      child: LayoutBuilder(
        builder: (context, constraints) {
          final table = Table(
            columnWidths: const {
              0: FixedColumnWidth(92), // Tipo
              1: FlexColumnWidth(1.3), // Quantidade
              2: FlexColumnWidth(1.3), // Preço Unitário
              3: FlexColumnWidth(1.3), // Total Liquidado
              4: FlexColumnWidth(1.3), // Data / Hora
              5: FlexColumnWidth(1.8), // Notas da Carteira
              6: FixedColumnWidth(105), // Ações
            },
            defaultVerticalAlignment: TableCellVerticalAlignment.middle,
            children: [
              // Header
              TableRow(
                decoration: BoxDecoration(
                  color: Colors.white.withValues(alpha: 0.04),
                  border: const Border(bottom: BorderSide(color: Colors.white12)),
                ),
                children: [
                  _buildHeaderCell('Tipo'),
                  _buildHeaderCell('Quantidade'),
                  _buildHeaderCell('Preço Unitário'),
                  _buildHeaderCell('Total (USD)'),
                  _buildHeaderCell('Horário'),
                  _buildHeaderCell('Notas da Carteira'),
                  _buildHeaderCell('Ações', alignRight: true),
                ],
              ),
              // Rows
              ...trades.map((trade) {
                final isBuy = trade.isBuy;
                final typeColor = isBuy ? DaiChainColors.success : Colors.orangeAccent;
                final typeLabel = isBuy ? 'COMPRA' : 'VENDA';

                return TableRow(
                  key: ValueKey('trade_history_item_${trade.id}'),
                  decoration: BoxDecoration(
                    border: Border(bottom: BorderSide(color: Colors.white.withValues(alpha: 0.05))),
                  ),
                  children: [
                    // Tipo & ID
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 12),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Container(
                            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                            decoration: BoxDecoration(
                              color: typeColor.withValues(alpha: 0.15),
                              borderRadius: BorderRadius.circular(6),
                              border: Border.all(color: typeColor.withValues(alpha: 0.4)),
                            ),
                            child: Text(
                              typeLabel,
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 11,
                                fontWeight: FontWeight.bold,
                                color: typeColor,
                              ),
                            ),
                          ),
                          const SizedBox(height: 4),
                          Text(
                            trade.shortId,
                            style: GoogleFonts.spaceGrotesk(
                              fontSize: 10,
                              color: DaiChainColors.mist,
                            ),
                          ),
                        ],
                      ),
                    ),
                    // Quantidade
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 12),
                      child: Text(
                        trade.formattedAmount,
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 13,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                      ),
                    ),
                    // Preço
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 12),
                      child: Text(
                        trade.formattedPrice,
                        style: GoogleFonts.spaceGrotesk(fontSize: 13, color: DaiChainColors.mist),
                      ),
                    ),
                    // Total
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 12),
                      child: Text(
                        trade.formattedTotal,
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 13,
                          fontWeight: FontWeight.w600,
                          color: DaiChainColors.gold,
                        ),
                      ),
                    ),
                    // Data / Horário
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 12),
                      child: Text(
                        trade.formattedTime,
                        style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
                      ),
                    ),
                    // Notas da Carteira
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 12),
                      child: Text(
                        trade.notes ?? '—',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.outfit(
                          fontSize: 12,
                          color: Colors.white70,
                          fontStyle: FontStyle.italic,
                        ),
                      ),
                    ),
                    // Ação: Ver Detalhes
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 12),
                      child: Align(
                        alignment: Alignment.centerRight,
                        child: OutlinedButton(
                          key: Key('trade_detail_button_${trade.id}'),
                          onPressed: () => _openDetail(trade),
                          style: OutlinedButton.styleFrom(
                            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                            minimumSize: Size.zero,
                            side: const BorderSide(color: Colors.white24),
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(6)),
                          ),
                          child: Text(
                            'Detalhes',
                            style: GoogleFonts.outfit(fontSize: 11, color: Colors.white),
                          ),
                        ),
                      ),
                    ),
                  ],
                );
              }),
            ],
          );

          if (constraints.maxWidth < 750) {
            return SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: ConstrainedBox(
                constraints: const BoxConstraints(minWidth: 750),
                child: table,
              ),
            );
          }
          return table;
        },
      ),
    );
  }

  Widget _buildMobileList(List<MarketplaceTrade> trades) {
    return Column(
      children: trades.map((trade) {
        final isBuy = trade.isBuy;
        final typeColor = isBuy ? DaiChainColors.success : Colors.orangeAccent;
        final typeLabel = isBuy ? 'COMPRA' : 'VENDA';

        return Container(
          key: Key('trade_history_item_${trade.id}'),
          margin: const EdgeInsets.only(bottom: 10),
          padding: const EdgeInsets.all(14),
          decoration: BoxDecoration(
            color: DaiChainColors.slate.withValues(alpha: 0.4),
            borderRadius: BorderRadius.circular(10),
            border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text(
                    trade.shortId,
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                      color: DaiChainColors.mist,
                    ),
                  ),
                  Text(
                    trade.pair,
                    style: GoogleFonts.outfit(
                      fontSize: 11,
                      color: Colors.white60,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Row(
                    children: [
                      Container(
                        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                        decoration: BoxDecoration(
                          color: typeColor.withValues(alpha: 0.15),
                          borderRadius: BorderRadius.circular(6),
                          border: Border.all(color: typeColor.withValues(alpha: 0.4)),
                        ),
                        child: Text(
                          typeLabel,
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 11,
                            fontWeight: FontWeight.bold,
                            color: typeColor,
                          ),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Text(
                        trade.formattedAmount,
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 14,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                      ),
                    ],
                  ),
                  Text(
                    trade.formattedTotal,
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 14,
                      fontWeight: FontWeight.bold,
                      color: DaiChainColors.gold,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text(
                    'Preço: ${trade.formattedPrice}',
                    style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
                  ),
                  Text(
                    trade.formattedTime,
                    style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
                  ),
                ],
              ),
              if (trade.notes != null) ...[
                const SizedBox(height: 6),
                Align(
                  alignment: Alignment.centerLeft,
                  child: Text(
                    trade.notes!,
                    style: GoogleFonts.outfit(
                      fontSize: 11,
                      color: Colors.white60,
                      fontStyle: FontStyle.italic,
                    ),
                  ),
                ),
              ],
              const SizedBox(height: 8),
              Align(
                alignment: Alignment.centerRight,
                child: TextButton.icon(
                  key: Key('trade_detail_button_${trade.id}'),
                  onPressed: () => _openDetail(trade),
                  icon: const Icon(Icons.info_outline_rounded, size: 14, color: DaiChainColors.gold),
                  label: Text(
                    'Ver Detalhes',
                    style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.gold),
                  ),
                  style: TextButton.styleFrom(
                    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                    minimumSize: Size.zero,
                  ),
                ),
              ),
            ],
          ),
        );
      }).toList(),
    );
  }

  Widget _buildHeaderCell(String title, {bool alignRight = false}) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 10),
      child: Text(
        title,
        textAlign: alignRight ? TextAlign.right : TextAlign.left,
        style: GoogleFonts.outfit(
          fontSize: 11,
          fontWeight: FontWeight.bold,
          color: DaiChainColors.mist,
        ),
      ),
    );
  }

  Widget _buildLoadingState() {
    return Container(
      key: const Key('trade_history_loading_indicator'),
      padding: const EdgeInsets.all(40),
      alignment: Alignment.center,
      child: const CircularProgressIndicator(
        strokeWidth: 2.5,
        color: DaiChainColors.gold,
      ),
    );
  }

  Widget _buildErrorState(TradeHistoryNotifier notifier, String message) {
    return Container(
      key: const Key('trade_history_error_view'),
      padding: const EdgeInsets.all(32),
      decoration: BoxDecoration(
        color: DaiChainColors.danger.withValues(alpha: 0.1),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: DaiChainColors.danger.withValues(alpha: 0.3)),
      ),
      child: Column(
        children: [
          const Icon(Icons.error_outline_rounded, color: DaiChainColors.danger, size: 36),
          const SizedBox(height: 12),
          Text(
            'Falha ao carregar histórico de trades',
            style: GoogleFonts.spaceGrotesk(
              fontSize: 16,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 6),
          Text(
            message,
            textAlign: TextAlign.center,
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 16),
          ElevatedButton.icon(
            key: const Key('trade_history_retry_button'),
            onPressed: () => notifier.refresh(),
            icon: const Icon(Icons.refresh_rounded, size: 16),
            label: const Text('Tentar Novamente'),
            style: ElevatedButton.styleFrom(
              backgroundColor: DaiChainColors.gold,
              foregroundColor: Colors.black,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildEmptyState(TradeHistoryNotifier notifier) {
    return Container(
      key: const Key('trade_history_empty_state'),
      padding: const EdgeInsets.all(36),
      alignment: Alignment.center,
      child: Column(
        children: [
          const Icon(Icons.receipt_long_rounded, color: Colors.white24, size: 42),
          const SizedBox(height: 12),
          Text(
            'Nenhum trade encontrado',
            style: GoogleFonts.spaceGrotesk(
              fontSize: 16,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 6),
          Text(
            'Tente ajustar os filtros por tipo ou a busca textual.',
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 16),
          OutlinedButton(
            key: const Key('trade_history_empty_reset_button'),
            onPressed: () {
              _searchController.clear();
              notifier.setSearchQuery('');
              notifier.setFilter(TradeFilterType.all);
            },
            style: OutlinedButton.styleFrom(
              foregroundColor: Colors.white,
              side: const BorderSide(color: Colors.white24),
            ),
            child: const Text('Limpar Filtros'),
          ),
        ],
      ),
    );
  }

  void _openDetail(MarketplaceTrade trade) {
    if (widget.onSelectTrade != null) {
      widget.onSelectTrade!(trade);
    } else {
      TradeDetailModal.show(context, trade);
    }
  }

  String _formatTime(DateTime time) {
    final hour = time.hour.toString().padLeft(2, '0');
    final minute = time.minute.toString().padLeft(2, '0');
    final second = time.second.toString().padLeft(2, '0');
    return '$hour:$minute:$second';
  }
}
