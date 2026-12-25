import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../data/repositories/market_repository.dart';
import '../../../ui/components/glass_panel.dart';
import '../../../ui/components/lab_mock_badge.dart';
import '../../../ui/theme/daichain_theme.dart';
import '../../market/widgets/sparkline_chart.dart';
import '../dashboard_module.dart';

/// Módulo de Cotações e Ticker de Mercado (Sprint 17 • D01).
class MarketTickerModule implements DashboardModule {
  const MarketTickerModule();

  @override
  String get id => 'market_ticker';

  @override
  String get title => 'Mercado & Cotações';

  @override
  int get priority => 40;

  @override
  DashboardColumn get preferredColumn => DashboardColumn.side;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final marketState = ref.watch(marketStateProvider);

    return Column(
      children: [
        GlassPanel(
          key: const ValueKey('market_ticker_card'),
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Wrap(
                alignment: WrapAlignment.spaceBetween,
                crossAxisAlignment: WrapCrossAlignment.center,
                spacing: 8,
                runSpacing: 6,
                children: [
                  Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const Icon(
                        Icons.trending_up_rounded,
                        color: DaiChainColors.gold,
                        size: 20,
                      ),
                      const SizedBox(width: 8),
                      Flexible(
                        child: Text(
                          'Mercado & Cotações',
                          overflow: TextOverflow.ellipsis,
                          style: GoogleFonts.outfit(
                            fontSize: 16,
                            fontWeight: FontWeight.bold,
                            color: Colors.white,
                          ),
                        ),
                      ),
                    ],
                  ),
                  Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const LabMockBadge(isCompact: true),
                      const SizedBox(width: 6),
                      Container(
                        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                        decoration: BoxDecoration(
                          color: DaiChainColors.slate.withValues(alpha: 0.8),
                          borderRadius: BorderRadius.circular(8),
                          border: Border.all(
                            color: Colors.white.withValues(alpha: 0.08),
                          ),
                        ),
                        child: Text(
                          '24h',
                          style: GoogleFonts.outfit(
                            fontSize: 11,
                            fontWeight: FontWeight.bold,
                            color: DaiChainColors.mist,
                          ),
                        ),
                      ),
                      const SizedBox(width: 4),
                      IconButton(
                        key: const ValueKey('market_ticker_refresh_button'),
                        icon: marketState.isLoading
                            ? const SizedBox(
                                width: 14,
                                height: 14,
                                child: CircularProgressIndicator(
                                  strokeWidth: 2,
                                  color: DaiChainColors.gold,
                                ),
                              )
                            : const Icon(
                                Icons.refresh_rounded,
                                size: 16,
                                color: DaiChainColors.gold,
                              ),
                        onPressed: () =>
                            ref.read(marketStateProvider.notifier).refresh(),
                        tooltip: 'Atualizar cotações',
                      ),
                    ],
                  ),
                ],
              ),
              const SizedBox(height: 14),
              if (marketState.isLoading && marketState.items.isEmpty)
                const Center(
                  child: Padding(
                    padding: EdgeInsets.symmetric(vertical: 20),
                    child: CircularProgressIndicator(color: DaiChainColors.gold),
                  ),
                )
              else
                ...marketState.items.map((item) => _buildTickerRow(item)),
            ],
          ),
        ),
        const SizedBox(height: 16),
        _buildNetworkStatusCard(context),
      ],
    );
  }

  Widget _buildTickerRow(MarketTickerItem item) {
    final isUp = item.isPositive;
    final changeColor = isUp ? DaiChainColors.success : DaiChainColors.danger;

    return Container(
      key: ValueKey('market_ticker_item_${item.pair.replaceAll('/', '_')}'),
      margin: const EdgeInsets.only(bottom: 10),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
      decoration: BoxDecoration(
        color: DaiChainColors.slate.withValues(alpha: 0.5),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: Colors.white.withValues(alpha: 0.05)),
      ),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Expanded(
            child: Row(
              children: [
                Container(
                  width: 28,
                  height: 28,
                  decoration: BoxDecoration(
                    color: DaiChainColors.gold.withValues(alpha: 0.15),
                    shape: BoxShape.circle,
                  ),
                  alignment: Alignment.center,
                  child: Text(
                    item.baseAsset.substring(0, 1),
                    style: GoogleFonts.outfit(
                      fontWeight: FontWeight.bold,
                      color: DaiChainColors.gold,
                      fontSize: 12,
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        item.pair,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.outfit(
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                          fontSize: 13,
                        ),
                      ),
                      Text(
                        '${item.baseAsset} Token',
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.outfit(
                          fontSize: 10,
                          color: DaiChainColors.mist,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
          if (item.sparkline.isNotEmpty)
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 4),
              child: SparklineChart(
                data: item.sparkline,
                width: 38,
                height: 20,
              ),
            ),
          const SizedBox(width: 4),
          Column(
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              Text(
                item.formattedPrice,
                style: GoogleFonts.outfit(
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                  fontSize: 13,
                ),
              ),
              const SizedBox(height: 2),
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(
                    isUp ? Icons.arrow_drop_up_rounded : Icons.arrow_drop_down_rounded,
                    color: changeColor,
                    size: 16,
                  ),
                  Text(
                    item.formattedChange,
                    style: GoogleFonts.outfit(
                      fontWeight: FontWeight.bold,
                      color: changeColor,
                      fontSize: 11,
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

  Widget _buildNetworkStatusCard(BuildContext context) {
    return GlassPanel(
      key: const ValueKey('network_status_summary_card'),
      padding: const EdgeInsets.all(18),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Container(
                width: 8,
                height: 8,
                decoration: const BoxDecoration(
                  shape: BoxShape.circle,
                  color: DaiChainColors.success,
                ),
              ),
              const SizedBox(width: 8),
              Text(
                'Rede DAI Chain (0xAE7)',
                style: GoogleFonts.outfit(
                  fontSize: 13,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
            ],
          ),
          const SizedBox(height: 10),
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                'Consenso:',
                style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
              ),
              const SizedBox(width: 8),
              Flexible(
                child: Text(
                  'Galileu Akka.NET',
                  textAlign: TextAlign.end,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.outfit(
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: DaiChainColors.goldSoft,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                'Tempo de Bloco:',
                style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
              ),
              const SizedBox(width: 8),
              Flexible(
                child: Text(
                  '~1.2s (Finality imediata)',
                  textAlign: TextAlign.end,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.outfit(
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: DaiChainColors.success,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          InkWell(
            key: const ValueKey('view_network_details_button'),
            onTap: () => context.push('/network'),
            borderRadius: BorderRadius.circular(8),
            child: Container(
              width: double.infinity,
              padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 10),
              decoration: BoxDecoration(
                color: DaiChainColors.gold.withValues(alpha: 0.1),
                borderRadius: BorderRadius.circular(8),
                border: Border.all(color: DaiChainColors.gold.withValues(alpha: 0.3)),
              ),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Flexible(
                    child: Text(
                      'Ver Topologia & Grafo da Rede',
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.outfit(
                        fontSize: 12,
                        fontWeight: FontWeight.bold,
                        color: DaiChainColors.gold,
                      ),
                    ),
                  ),
                  const SizedBox(width: 6),
                  const Icon(Icons.arrow_forward_rounded, size: 14, color: DaiChainColors.gold),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
