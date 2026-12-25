import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../data/repositories/balance_repository.dart';
import '../../data/repositories/market_repository.dart';
import '../../data/repositories/wallet_repository.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/lab_mock_badge.dart';
import '../../ui/theme/daichain_theme.dart';
import '../market/widgets/candlestick_chart.dart';
import 'widgets/order_ticket_panel.dart';

/// Trading Shell UI avançado (Layout Watchlist + Gráfico + Ticket Spot) (F01 • Sprint 27).
/// Gated por FEATURE_FOREX_SHELL conforme ADR_FOREX_SCOPE.md (Sprint 26).
/// REGRAS INEGOCIÁVEIS DE COMPLIANCE:
/// - Zero alavancagem (sem 2x, 5x, 10x, 100x).
/// - Zero margem ou posições descobertas (CFD/Short).
/// - Ordens Limit/Stop desabilitadas com aviso transparente.
/// - Execução restrita a Spot On-Chain via MarketplaceController.
class TradingShellPage extends ConsumerStatefulWidget {
  const TradingShellPage({super.key});

  @override
  ConsumerState<TradingShellPage> createState() => _TradingShellPageState();
}

class _TradingShellPageState extends ConsumerState<TradingShellPage> {
  String _selectedPair = 'DTC/USD';
  int _selectedTimeframe = 60; // 60 minutos

  final List<int> _timeframes = [15, 60, 240, 1440];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      ref.read(marketStateProvider.notifier).refresh();
      ref.read(marketStateProvider.notifier).setTimeframe(_selectedTimeframe);
    });
  }

  String _formatTimeframe(int minutes) {
    switch (minutes) {
      case 15:
        return '15m';
      case 60:
        return '1h';
      case 240:
        return '4h';
      case 1440:
        return '1d';
      default:
        return '${minutes}m';
    }
  }

  @override
  Widget build(BuildContext context) {
    final marketState = ref.watch(marketStateProvider);
    final walletState = ref.watch(walletStateProvider);
    final portfolioState = ref.watch(portfolioStateProvider);

    final activeItem = marketState.items.firstWhere(
      (item) => item.pair == _selectedPair,
      orElse: () => const MarketTickerItem(
        pair: 'DTC/USD',
        baseAsset: 'DTC',
        quoteAsset: 'USD',
        price: 1.45,
        changePercent24h: 2.45,
      ),
    );

    // Obtém saldo disponível de DTC e endereço do usuário
    final dtc = portfolioState.assets.where((a) => a.symbol == 'DTC').firstOrNull;
    final dtcBalance = dtc != null ? '${dtc.availableDisplay} DTC' : portfolioState.totalAvailableDisplay;
    final userAddress = walletState.address ?? '0x71C634C2447934366130ef50c1E21980327f3B29';

    return Scaffold(
      key: const Key('trading_shell_page'),
      backgroundColor: DaiChainColors.slate,
      body: Container(
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: LayoutBuilder(
            builder: (context, constraints) {
              final isDesktop = constraints.maxWidth >= 1080;

              return Column(
                children: [
                  _buildHeader(activeItem),
                  Expanded(
                    child: isDesktop
                        ? _buildDesktopLayout(activeItem, marketState, dtcBalance, userAddress)
                        : _buildMobileTabletLayout(activeItem, marketState, dtcBalance, userAddress),
                  ),
                ],
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _buildHeader(MarketTickerItem activeItem) {
    final isPositive = activeItem.changePercent24h >= 0;

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
      decoration: BoxDecoration(
        color: DaiChainColors.slateMid.withValues(alpha: 0.8),
        border: Border(
          bottom: BorderSide(color: Colors.white.withValues(alpha: 0.08)),
        ),
      ),
      child: Row(
        children: [
          IconButton(
            key: const Key('trading_back_button'),
            icon: const Icon(Icons.arrow_back_rounded, color: Colors.white, size: 20),
            onPressed: () {
              if (context.canPop()) {
                context.pop();
              } else {
                context.go('/trade');
              }
            },
            tooltip: 'Voltar para Negociação Regular',
          ),
          const SizedBox(width: 8),
          Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Row(
                children: [
                  Text(
                    'Terminal Spot',
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 16,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                  const SizedBox(width: 8),
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                    decoration: BoxDecoration(
                      color: DaiChainColors.success.withValues(alpha: 0.15),
                      borderRadius: BorderRadius.circular(4),
                      border: Border.all(color: DaiChainColors.success.withValues(alpha: 0.4)),
                    ),
                    child: Text(
                      'SPOT ONLY',
                      key: const Key('trading_spot_only_badge'),
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 10,
                        fontWeight: FontWeight.bold,
                        letterSpacing: 0.8,
                        color: DaiChainColors.success,
                      ),
                    ),
                  ),
                  const SizedBox(width: 6),
                  const LabMockBadge(isCompact: true),
                ],
              ),
              Text(
                'Ambiente Profissional Spot • 100% On-Chain • Estritamente À Vista (ADR 26)',
                style: GoogleFonts.outfit(
                  fontSize: 11,
                  color: DaiChainColors.mist,
                ),
              ),
            ],
          ),
          const Spacer(),
          // Cotação em Destaque no Header
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
            decoration: BoxDecoration(
              color: DaiChainColors.slate.withValues(alpha: 0.6),
              borderRadius: BorderRadius.circular(8),
              border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  activeItem.pair,
                  key: const Key('trading_active_pair_title'),
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 14,
                    fontWeight: FontWeight.bold,
                    color: DaiChainColors.gold,
                  ),
                ),
                const SizedBox(width: 10),
                Text(
                  '\$ ${activeItem.price.toStringAsFixed(4)}',
                  key: const Key('trading_active_price_text'),
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 15,
                    fontWeight: FontWeight.bold,
                    color: Colors.white,
                  ),
                ),
                const SizedBox(width: 8),
                Text(
                  '${isPositive ? '+' : ''}${activeItem.changePercent24h.toStringAsFixed(2)}%',
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: isPositive ? DaiChainColors.success : DaiChainColors.danger,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildDesktopLayout(
    MarketTickerItem activeItem,
    MarketState marketState,
    String dtcBalance,
    String walletAddress,
  ) {
    return Padding(
      padding: const EdgeInsets.all(16),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          // Painel Esquerdo: Watchlist
          SizedBox(
            width: 260,
            child: _buildWatchlistPanel(marketState),
          ),
          const SizedBox(width: 16),
          // Painel Central: Gráfico de Velas & Estatísticas
          Expanded(
            flex: 65,
            child: _buildChartPanel(activeItem, marketState),
          ),
          const SizedBox(width: 16),
          // Painel Direito: Ticket de Ordem Spot
          SizedBox(
            width: 360,
            child: _buildOrderTicketPanel(activeItem, dtcBalance, walletAddress),
          ),
        ],
      ),
    );
  }

  Widget _buildMobileTabletLayout(
    MarketTickerItem activeItem,
    MarketState marketState,
    String dtcBalance,
    String walletAddress,
  ) {
    return SingleChildScrollView(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _buildWatchlistPanel(marketState, isCompact: true),
          const SizedBox(height: 16),
          _buildChartPanel(activeItem, marketState),
          const SizedBox(height: 16),
          _buildOrderTicketPanel(activeItem, dtcBalance, walletAddress),
        ],
      ),
    );
  }

  Widget _buildWatchlistPanel(MarketState marketState, {bool isCompact = false}) {
    return GlassPanel(
      key: const Key('trading_watchlist_panel'),
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                'Mercados Spot',
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 14,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
              const Icon(Icons.show_chart_rounded, size: 16, color: DaiChainColors.gold),
            ],
          ),
          const SizedBox(height: 10),
          Text(
            'Ativos nativos da DAI Chain com liquidação spot.',
            style: GoogleFonts.outfit(fontSize: 11, color: DaiChainColors.mist),
          ),
          const Divider(color: Colors.white12, height: 20),
          // Lista de Pares
          ...marketState.items.map((item) {
            final isSelected = item.pair == _selectedPair;
            final isPositive = item.changePercent24h >= 0;

            return InkWell(
              key: Key('trading_watchlist_item_${item.pair.replaceAll('/', '_')}'),
              onTap: () {
                setState(() {
                  _selectedPair = item.pair;
                });
                ref.read(marketStateProvider.notifier).selectPair(item.pair);
              },
              borderRadius: BorderRadius.circular(8),
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 10),
                margin: const EdgeInsets.only(bottom: 6),
                decoration: BoxDecoration(
                  color: isSelected ? DaiChainColors.gold.withValues(alpha: 0.12) : Colors.transparent,
                  borderRadius: BorderRadius.circular(8),
                  border: Border.all(
                    color: isSelected ? DaiChainColors.gold.withValues(alpha: 0.4) : Colors.transparent,
                  ),
                ),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            item.pair,
                            style: GoogleFonts.spaceGrotesk(
                              fontSize: 13,
                              fontWeight: FontWeight.bold,
                              color: isSelected ? DaiChainColors.gold : Colors.white,
                            ),
                          ),
                          Text(
                            'Spot',
                            style: GoogleFonts.outfit(fontSize: 10, color: DaiChainColors.mist),
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(width: 8),
                    FittedBox(
                      fit: BoxFit.scaleDown,
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.end,
                        children: [
                          Text(
                            item.formattedPrice,
                            style: GoogleFonts.spaceGrotesk(
                              fontSize: 13,
                              fontWeight: FontWeight.w600,
                              color: Colors.white,
                            ),
                          ),
                          Text(
                            '${isPositive ? '+' : ''}${item.changePercent24h.toStringAsFixed(2)}%',
                            style: GoogleFonts.spaceGrotesk(
                              fontSize: 11,
                              color: isPositive ? DaiChainColors.success : DaiChainColors.danger,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
            );
          }),
        ],
      ),
    );
  }

  Widget _buildChartPanel(MarketTickerItem activeItem, MarketState marketState) {
    return GlassPanel(
      key: const Key('trading_chart_panel'),
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          // Toolbar do Gráfico (Timeframes)
          Wrap(
            alignment: WrapAlignment.spaceBetween,
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 8,
            runSpacing: 8,
            children: [
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(
                    'Gráfico (OHLCV)',
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 14,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                  const SizedBox(width: 8),
                  const LabMockBadge(isCompact: true),
                ],
              ),
              Row(
                mainAxisSize: MainAxisSize.min,
                children: _timeframes.map((tf) {
                  final isSelected = tf == _selectedTimeframe;
                  return InkWell(
                    key: Key('trading_tf_${_formatTimeframe(tf)}'),
                    onTap: () {
                      setState(() {
                        _selectedTimeframe = tf;
                      });
                      ref.read(marketStateProvider.notifier).setTimeframe(tf);
                    },
                    borderRadius: BorderRadius.circular(6),
                    child: Container(
                      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                      margin: const EdgeInsets.only(left: 4),
                      decoration: BoxDecoration(
                        color: isSelected ? DaiChainColors.gold.withValues(alpha: 0.2) : Colors.white10,
                        borderRadius: BorderRadius.circular(6),
                        border: Border.all(
                          color: isSelected ? DaiChainColors.gold : Colors.white12,
                        ),
                      ),
                      child: Text(
                        _formatTimeframe(tf),
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 11,
                          fontWeight: FontWeight.bold,
                          color: isSelected ? DaiChainColors.gold : Colors.white70,
                        ),
                      ),
                    ),
                  );
                }).toList(),
              ),
            ],
          ),
          const SizedBox(height: 12),
          // Gráfico de Velas Reutilizado
          Expanded(
            child: marketState.candles.isEmpty
                ? const Center(
                    child: CircularProgressIndicator(color: DaiChainColors.gold),
                  )
                : CandlestickChart(
                    key: const Key('trading_candlestick_chart'),
                    candles: marketState.candles,
                    height: 380,
                    showVolume: true,
                    showMa: true,
                  ),
          ),
          const SizedBox(height: 12),
          // Resumo estatístico 24h
          Container(
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: DaiChainColors.slateMid.withValues(alpha: 0.5),
              borderRadius: BorderRadius.circular(8),
              border: Border.all(color: Colors.white.withValues(alpha: 0.05)),
            ),
            child: Wrap(
              alignment: WrapAlignment.spaceAround,
              spacing: 16,
              runSpacing: 8,
              children: [
                _buildStatItem('Máxima 24h', '\$ ${(activeItem.price * 1.04).toStringAsFixed(4)}'),
                _buildStatItem('Mínima 24h', '\$ ${(activeItem.price * 0.96).toStringAsFixed(4)}'),
                _buildStatItem('Volume 24h (DTC)', '128.450 DTC'),
                _buildStatItem('Taxa de Rede', 'Isenta (Dyson)'),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildStatItem(String label, String value) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          label,
          style: GoogleFonts.outfit(fontSize: 10, color: DaiChainColors.mist),
        ),
        Text(
          value,
          style: GoogleFonts.spaceGrotesk(
            fontSize: 12,
            fontWeight: FontWeight.bold,
            color: Colors.white,
          ),
        ),
      ],
    );
  }

  Widget _buildOrderTicketPanel(
    MarketTickerItem activeItem,
    String dtcBalance,
    String walletAddress,
  ) {
    return OrderTicketPanel(
      activeItem: activeItem,
      dtcBalance: dtcBalance,
      walletAddress: walletAddress,
    );
  }
}
