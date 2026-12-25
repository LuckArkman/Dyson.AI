import 'dart:math';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../data/repositories/market_repository.dart';
import '../../../ui/components/glass_panel.dart';
import '../../../ui/theme/daichain_theme.dart';
import 'sparkline_chart.dart';

/// Catálogo e Tabela de Mercados (Sprint 21 • T01/T02).
class MarketCatalogTable extends ConsumerStatefulWidget {
  const MarketCatalogTable({
    super.key,
    this.onSelectMarket,
    this.onBuy,
    this.onSell,
  });

  final ValueChanged<MarketTickerItem>? onSelectMarket;
  final ValueChanged<MarketTickerItem>? onBuy;
  final ValueChanged<MarketTickerItem>? onSell;

  @override
  ConsumerState<MarketCatalogTable> createState() => _MarketCatalogTableState();
}

class _MarketCatalogTableState extends ConsumerState<MarketCatalogTable> {
  final _searchController = TextEditingController();

  @override
  void initState() {
    super.initState();
    final initialQuery = ref.read(marketStateProvider).searchQuery;
    if (initialQuery.isNotEmpty) {
      _searchController.text = initialQuery;
    }
  }

  @override
  void dispose() {
    _searchController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final marketState = ref.watch(marketStateProvider);
    final notifier = ref.read(marketStateProvider.notifier);
    final filtered = marketState.filteredItems;

    return GlassPanel(
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _buildSearchAndFilters(marketState, notifier),
          const SizedBox(height: 18),
          if (filtered.isEmpty)
            _buildEmptyState(marketState, notifier)
          else
            ListView.separated(
              shrinkWrap: true,
              physics: const NeverScrollableScrollPhysics(),
              itemCount: filtered.length,
              separatorBuilder: (_, _) => const SizedBox(height: 10),
              itemBuilder: (context, index) {
                final item = filtered[index];
                return _buildMarketRow(context, item);
              },
            ),
        ],
      ),
    );
  }

  Widget _buildSearchAndFilters(
    MarketState state,
    MarketNotifier notifier,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        // 1. Barra de Busca
        TextField(
          key: const Key('market_search_input'),
          controller: _searchController,
          onChanged: (val) => notifier.setSearchQuery(val),
          style: GoogleFonts.outfit(color: Colors.white, fontSize: 14),
          decoration: InputDecoration(
            hintText: 'Buscar mercado ou ativo (ex: DTC, ETH, Real, Stable)...',
            hintStyle: GoogleFonts.outfit(
              color: DaiChainColors.mist.withValues(alpha: 0.7),
              fontSize: 13,
            ),
            prefixIcon: const Icon(
              Icons.search_rounded,
              color: DaiChainColors.gold,
              size: 20,
            ),
            suffixIcon: _searchController.text.isNotEmpty
                ? IconButton(
                    key: const Key('market_search_clear'),
                    icon: const Icon(Icons.clear_rounded,
                        color: DaiChainColors.mist, size: 18),
                    onPressed: () {
                      _searchController.clear();
                      notifier.setSearchQuery('');
                      setState(() {});
                    },
                  )
                : null,
            filled: true,
            fillColor: DaiChainColors.slate.withValues(alpha: 0.6),
            contentPadding:
                const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
            border: OutlineInputBorder(
              borderRadius: BorderRadius.circular(12),
              borderSide:
                  BorderSide(color: Colors.white.withValues(alpha: 0.08)),
            ),
            enabledBorder: OutlineInputBorder(
              borderRadius: BorderRadius.circular(12),
              borderSide:
                  BorderSide(color: Colors.white.withValues(alpha: 0.08)),
            ),
            focusedBorder: OutlineInputBorder(
              borderRadius: BorderRadius.circular(12),
              borderSide:
                  const BorderSide(color: DaiChainColors.gold, width: 1.5),
            ),
          ),
        ),
        const SizedBox(height: 14),

        // 2. Chips de Categorias e Ordenação
        Wrap(
          alignment: WrapAlignment.spaceBetween,
          crossAxisAlignment: WrapCrossAlignment.center,
          spacing: 8,
          runSpacing: 10,
          children: [
            // Categorias
            Wrap(
              spacing: 6,
              runSpacing: 6,
              children: [
                _buildCategoryChip(
                  key: const Key('market_category_all'),
                  label: 'Todos',
                  category: MarketCategory.all,
                  isSelected: state.selectedCategory == MarketCategory.all,
                  onTap: () => notifier.setCategory(MarketCategory.all),
                ),
                _buildCategoryChip(
                  key: const Key('market_category_dtc'),
                  label: 'Pares DTC',
                  category: MarketCategory.dtc,
                  isSelected: state.selectedCategory == MarketCategory.dtc,
                  onTap: () => notifier.setCategory(MarketCategory.dtc),
                ),
                _buildCategoryChip(
                  key: const Key('market_category_l1Defi'),
                  label: 'DeFi & L1',
                  category: MarketCategory.l1Defi,
                  isSelected: state.selectedCategory == MarketCategory.l1Defi,
                  onTap: () => notifier.setCategory(MarketCategory.l1Defi),
                ),
                _buildCategoryChip(
                  key: const Key('market_category_stablecoin'),
                  label: 'Stablecoins',
                  category: MarketCategory.stablecoin,
                  isSelected:
                      state.selectedCategory == MarketCategory.stablecoin,
                  onTap: () => notifier.setCategory(MarketCategory.stablecoin),
                ),
              ],
            ),

            // Ordenação
            Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  'Ordenar:',
                  style: GoogleFonts.outfit(
                    fontSize: 11,
                    color: DaiChainColors.mist,
                  ),
                ),
                const SizedBox(width: 6),
                _buildSortPill(
                  key: const Key('market_sort_volume'),
                  label: 'Volume',
                  sort: MarketSortOption.volume,
                  isSelected: state.selectedSort == MarketSortOption.volume,
                  onTap: () => notifier.setSort(MarketSortOption.volume),
                ),
                const SizedBox(width: 4),
                _buildSortPill(
                  key: const Key('market_sort_change'),
                  label: '24h %',
                  sort: MarketSortOption.change24h,
                  isSelected: state.selectedSort == MarketSortOption.change24h,
                  onTap: () => notifier.setSort(MarketSortOption.change24h),
                ),
                const SizedBox(width: 4),
                _buildSortPill(
                  key: const Key('market_sort_price'),
                  label: 'Preço',
                  sort: MarketSortOption.priceDesc,
                  isSelected: state.selectedSort == MarketSortOption.priceDesc,
                  onTap: () => notifier.setSort(MarketSortOption.priceDesc),
                ),
              ],
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildCategoryChip({
    required Key key,
    required String label,
    required MarketCategory category,
    required bool isSelected,
    required VoidCallback onTap,
  }) {
    return InkWell(
      key: key,
      onTap: onTap,
      borderRadius: BorderRadius.circular(10),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 180),
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
        decoration: BoxDecoration(
          color: isSelected
              ? DaiChainColors.gold.withValues(alpha: 0.2)
              : DaiChainColors.slate.withValues(alpha: 0.5),
          borderRadius: BorderRadius.circular(10),
          border: Border.all(
            color: isSelected
                ? DaiChainColors.gold
                : Colors.white.withValues(alpha: 0.08),
            width: 1,
          ),
        ),
        child: Text(
          label,
          style: GoogleFonts.outfit(
            fontSize: 12,
            fontWeight: isSelected ? FontWeight.bold : FontWeight.w500,
            color: isSelected ? DaiChainColors.gold : DaiChainColors.mist,
          ),
        ),
      ),
    );
  }

  Widget _buildSortPill({
    required Key key,
    required String label,
    required MarketSortOption sort,
    required bool isSelected,
    required VoidCallback onTap,
  }) {
    return InkWell(
      key: key,
      onTap: onTap,
      borderRadius: BorderRadius.circular(8),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
        decoration: BoxDecoration(
          color: isSelected
              ? Colors.white.withValues(alpha: 0.12)
              : Colors.transparent,
          borderRadius: BorderRadius.circular(8),
        ),
        child: Text(
          label,
          style: GoogleFonts.outfit(
            fontSize: 11,
            fontWeight: isSelected ? FontWeight.bold : FontWeight.normal,
            color: isSelected ? Colors.white : DaiChainColors.mist,
          ),
        ),
      ),
    );
  }

  Widget _buildMarketRow(BuildContext context, MarketTickerItem item) {
    final pairKey = item.pair.replaceAll('/', '_');
    final isUp = item.isPositive;
    final changeColor = isUp ? DaiChainColors.success : DaiChainColors.danger;
    final isDesktop = MediaQuery.of(context).size.width >= 720;

    return Container(
      key: Key('market_row_$pairKey'),
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      decoration: BoxDecoration(
        color: DaiChainColors.slate.withValues(alpha: 0.4),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: Colors.white.withValues(alpha: 0.05)),
      ),
      child: isDesktop
          ? Row(
              children: [
                _buildAssetInfo(item),
                const SizedBox(width: 16),
                Expanded(
                  child: Row(
                    mainAxisAlignment: MainAxisAlignment.end,
                    children: [
                      _buildPriceAndChange(item, changeColor, isUp),
                      const SizedBox(width: 20),
                      _buildVolumeInfo(item),
                      const SizedBox(width: 16),
                      if (item.sparkline.isNotEmpty)
                        SparklineChart(
                          data: item.sparkline,
                          width: 48,
                          height: 24,
                        ),
                    ],
                  ),
                ),
                const SizedBox(width: 16),
                _buildActionButtons(item, pairKey),
              ],
            )
          : Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    _buildAssetInfo(item),
                    _buildPriceAndChange(item, changeColor, isUp),
                  ],
                ),
                const SizedBox(height: 10),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    _buildVolumeInfo(item),
                    if (item.sparkline.isNotEmpty)
                      SparklineChart(
                        data: item.sparkline,
                        width: 50,
                        height: 20,
                      ),
                    _buildActionButtons(item, pairKey),
                  ],
                ),
              ],
            ),
    );
  }

  Widget _buildAssetInfo(MarketTickerItem item) {
    final avatarColor = switch (item.category) {
      MarketCategory.dtc => DaiChainColors.gold,
      MarketCategory.l1Defi => Colors.cyanAccent,
      MarketCategory.stablecoin => DaiChainColors.success,
      _ => Colors.white,
    };

    return InkWell(
      onTap: () => widget.onSelectMarket?.call(item),
      borderRadius: BorderRadius.circular(8),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            width: 36,
            height: 36,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: avatarColor.withValues(alpha: 0.15),
              border: Border.all(
                color: avatarColor.withValues(alpha: 0.35),
                width: 1.5,
              ),
            ),
            alignment: Alignment.center,
            child: Text(
              item.baseAsset.substring(0, min(3, item.baseAsset.length)),
              style: GoogleFonts.spaceGrotesk(
                fontSize: 10,
                fontWeight: FontWeight.bold,
                color: avatarColor,
              ),
            ),
          ),
          const SizedBox(width: 10),
          Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                item.pair,
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 14,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
              Text(
                item.displayName,
                style: GoogleFonts.outfit(
                  fontSize: 11,
                  color: DaiChainColors.mist,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildPriceAndChange(
      MarketTickerItem item, Color changeColor, bool isUp) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.end,
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(
          item.formattedPrice,
          style: GoogleFonts.spaceGrotesk(
            fontSize: 14,
            fontWeight: FontWeight.bold,
            color: Colors.white,
          ),
        ),
        const SizedBox(height: 2),
        Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(
              isUp ? Icons.arrow_drop_up_rounded : Icons.arrow_drop_down_rounded,
              size: 16,
              color: changeColor,
            ),
            Text(
              item.formattedChange,
              style: GoogleFonts.outfit(
                fontSize: 11,
                fontWeight: FontWeight.bold,
                color: changeColor,
              ),
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildVolumeInfo(MarketTickerItem item) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.end,
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(
          'Vol 24h',
          style: GoogleFonts.outfit(
            fontSize: 10,
            color: DaiChainColors.mist,
          ),
        ),
        Text(
          item.formattedVolume,
          style: GoogleFonts.outfit(
            fontSize: 12,
            fontWeight: FontWeight.w600,
            color: Colors.white.withValues(alpha: 0.9),
          ),
        ),
      ],
    );
  }

  Widget _buildActionButtons(MarketTickerItem item, String pairKey) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        // Botão Comprar (AC Sprint 21: Navegação para buy)
        ElevatedButton(
          key: Key('market_buy_btn_$pairKey'),
          onPressed: () => widget.onBuy?.call(item),
          style: ElevatedButton.styleFrom(
            backgroundColor: DaiChainColors.success.withValues(alpha: 0.2),
            foregroundColor: DaiChainColors.success,
            elevation: 0,
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
            minimumSize: Size.zero,
            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(8),
              side: BorderSide(
                color: DaiChainColors.success.withValues(alpha: 0.5),
              ),
            ),
          ),
          child: Text(
            'Comprar',
            style: GoogleFonts.outfit(
              fontSize: 11,
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
        const SizedBox(width: 6),

        // Botão Vender (AC Sprint 21: Navegação para sell)
        ElevatedButton(
          key: Key('market_sell_btn_$pairKey'),
          onPressed: () => widget.onSell?.call(item),
          style: ElevatedButton.styleFrom(
            backgroundColor: DaiChainColors.danger.withValues(alpha: 0.2),
            foregroundColor: DaiChainColors.danger,
            elevation: 0,
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
            minimumSize: Size.zero,
            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(8),
              side: BorderSide(
                color: DaiChainColors.danger.withValues(alpha: 0.5),
              ),
            ),
          ),
          child: Text(
            'Vender',
            style: GoogleFonts.outfit(
              fontSize: 11,
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
        const SizedBox(width: 4),

        // Botão Gráfico
        IconButton(
          key: Key('market_chart_btn_$pairKey'),
          icon: const Icon(
            Icons.show_chart_rounded,
            size: 18,
            color: DaiChainColors.gold,
          ),
          tooltip: 'Ver gráfico de ${item.pair}',
          onPressed: () => widget.onSelectMarket?.call(item),
        ),
      ],
    );
  }

  Widget _buildEmptyState(MarketState state, MarketNotifier notifier) {
    return Container(
      key: const Key('market_catalog_empty_state'),
      padding: const EdgeInsets.symmetric(vertical: 36, horizontal: 20),
      alignment: Alignment.center,
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          const Icon(
            Icons.search_off_rounded,
            size: 48,
            color: DaiChainColors.mist,
          ),
          const SizedBox(height: 12),
          Text(
            'Nenhum mercado encontrado',
            style: GoogleFonts.spaceGrotesk(
              fontSize: 16,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 6),
          Text(
            'Nenhum ativo corresponde à busca "${state.searchQuery}".',
            style: GoogleFonts.outfit(
              fontSize: 13,
              color: DaiChainColors.mist,
            ),
            textAlign: TextAlign.center,
          ),
          const SizedBox(height: 16),
          OutlinedButton(
            key: const Key('market_clear_filter_btn'),
            onPressed: () {
              _searchController.clear();
              notifier.setSearchQuery('');
              notifier.setCategory(MarketCategory.all);
              setState(() {});
            },
            style: OutlinedButton.styleFrom(
              foregroundColor: DaiChainColors.gold,
              side: const BorderSide(color: DaiChainColors.gold),
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(10),
              ),
            ),
            child: Text(
              'Limpar filtros',
              style: GoogleFonts.outfit(fontSize: 12),
            ),
          ),
        ],
      ),
    );
  }
}
