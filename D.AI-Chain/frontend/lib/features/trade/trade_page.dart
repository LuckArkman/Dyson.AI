import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../data/repositories/market_repository.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/lab_mock_badge.dart';
import '../../ui/theme/daichain_theme.dart';
import '../market/widgets/candlestick_chart.dart';
import '../market/widgets/market_catalog_table.dart';
import 'widgets/trade_history_table.dart';

/// Página de Negociação, Hub de Mercados e Catálogo (D04 • Sprint 20 & T01/T02 • Sprint 21).
class TradePage extends ConsumerStatefulWidget {
  const TradePage({
    super.key,
    this.initialPair,
    this.initialAction,
    this.initialTab,
  });

  final String? initialPair;
  final String? initialAction;
  final String? initialTab;

  @override
  ConsumerState<TradePage> createState() => _TradePageState();
}

class _TradePageState extends ConsumerState<TradePage> {
  late String _selectedTab;
  late String _currentPair;
  String? _currentAction;
  final _buyController = TextEditingController();
  final _sellController = TextEditingController();
  String? _simulatedOrderFeedback;

  @override
  void initState() {
    super.initState();
    _currentPair = widget.initialPair ?? 'DTC/USD';
    _currentAction = widget.initialAction;
    _selectedTab = widget.initialTab ?? 'chart';
    if (_currentAction != null) {
      _selectedTab = 'chart';
    }
  }

  @override
  void didUpdateWidget(covariant TradePage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.initialPair != null && widget.initialPair != oldWidget.initialPair) {
      _currentPair = widget.initialPair!;
    }
    if (widget.initialAction != null &&
        widget.initialAction != oldWidget.initialAction) {
      _currentAction = widget.initialAction;
      _selectedTab = 'chart';
    }
    if (widget.initialTab != null && widget.initialTab != oldWidget.initialTab) {
      _selectedTab = widget.initialTab!;
    }
  }

  @override
  void dispose() {
    _buyController.dispose();
    _sellController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final marketState = ref.watch(marketStateProvider);
    final notifier = ref.read(marketStateProvider.notifier);
    final isDesktop = MediaQuery.of(context).size.width >= 1050;

    final activeItem = marketState.items.firstWhere(
      (i) => i.pair == _currentPair,
      orElse: () => MarketTickerItem(
        pair: _currentPair,
        baseAsset: _currentPair.split('/').first,
        quoteAsset: _currentPair.split('/').last,
        price: 1.45,
        changePercent24h: 2.45,
        volume24h: 124500.0,
      ),
    );

    return Scaffold(
      backgroundColor: Colors.transparent,
      body: SingleChildScrollView(
        padding: EdgeInsets.symmetric(
          horizontal: isDesktop ? 32 : 16,
          vertical: isDesktop ? 28 : 16,
        ),
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 1200),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                _buildHeader(),
                const SizedBox(height: 16),
                _buildPriceHero(activeItem, marketState, notifier),
                const SizedBox(height: 16),
                _buildViewTabs(),
                const SizedBox(height: 16),
                if (_selectedTab == 'catalog')
                  MarketCatalogTable(
                    onSelectMarket: (item) {
                      setState(() {
                        _currentPair = item.pair;
                        _selectedTab = 'chart';
                      });
                    },
                    onBuy: (item) => _handleNavigateToBuy(item.pair),
                    onSell: (item) => _handleNavigateToSell(item.pair),
                  )
                else if (_selectedTab == 'history')
                  const TradeHistoryTable()
                else ...[
                  if (isDesktop)
                    Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Expanded(
                          flex: 65,
                          child: _buildChartCard(activeItem, marketState, notifier),
                        ),
                        const SizedBox(width: 16),
                        Expanded(
                          flex: 35,
                          child: _buildTradingSimulationPanel(activeItem),
                        ),
                      ],
                    )
                  else ...[
                    _buildChartCard(activeItem, marketState, notifier),
                    const SizedBox(height: 16),
                    _buildTradingSimulationPanel(activeItem),
                  ],
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }

  void _handleNavigateToBuy(String pair) {
    try {
      context.go('/trade/buy?pair=$pair');
    } catch (_) {
      setState(() {
        _currentPair = pair;
        _currentAction = 'buy';
        _selectedTab = 'chart';
      });
    }
  }

  void _handleNavigateToSell(String pair) {
    try {
      context.go('/trade/sell?pair=$pair');
    } catch (_) {
      setState(() {
        _currentPair = pair;
        _currentAction = 'sell';
        _selectedTab = 'chart';
      });
    }
  }

  Widget _buildHeader() {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Wrap(
          crossAxisAlignment: WrapCrossAlignment.center,
          spacing: 12,
          runSpacing: 8,
          children: [
            Text(
              'Negociação & Marketplace',
              style: GoogleFonts.spaceGrotesk(
                fontSize: 26,
                fontWeight: FontWeight.bold,
                color: Colors.white,
              ),
            ),
            // CRITÉRIO DE ACEITAÇÃO: Nunca omitir aviso mock
            const LabMockBadge(customText: 'LAB / MOCK'),
          ],
        ),
        const SizedBox(height: 6),
        Text(
          'Catálogo de mercados DTC, livro simulado e análise técnica de velas da DAI Chain.',
          style: GoogleFonts.outfit(
            fontSize: 14,
            color: DaiChainColors.mist,
          ),
        ),
      ],
    );
  }

  Widget _buildViewTabs() {
    return Wrap(
      spacing: 8,
      runSpacing: 8,
      children: [
        _buildTabButton(
          key: const Key('trade_tab_chart'),
          label: 'Gráfico & Terminal',
          icon: Icons.candlestick_chart_rounded,
          isSelected: _selectedTab == 'chart',
          onTap: () => setState(() => _selectedTab = 'chart'),
        ),
        _buildTabButton(
          key: const Key('trade_tab_catalog'),
          label: 'Hub & Catálogo de Mercados',
          icon: Icons.list_alt_rounded,
          isSelected: _selectedTab == 'catalog',
          onTap: () => setState(() => _selectedTab = 'catalog'),
        ),
        _buildTabButton(
          key: const Key('trade_tab_history'),
          label: 'Histórico de Trades',
          icon: Icons.history_rounded,
          isSelected: _selectedTab == 'history',
          onTap: () => setState(() => _selectedTab = 'history'),
        ),
        _buildTabButton(
          key: const Key('trade_tab_swap'),
          label: 'DEX Swap (Fase G)',
          icon: Icons.swap_horiz_rounded,
          isSelected: false,
          onTap: () => context.go('/swap'),
        ),
      ],
    );
  }

  Widget _buildTabButton({
    required Key key,
    required String label,
    required IconData icon,
    required bool isSelected,
    required VoidCallback onTap,
  }) {
    return InkWell(
      key: key,
      onTap: onTap,
      borderRadius: BorderRadius.circular(10),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 180),
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
        decoration: BoxDecoration(
          color: isSelected
              ? DaiChainColors.gold.withValues(alpha: 0.15)
              : DaiChainColors.slate.withValues(alpha: 0.5),
          borderRadius: BorderRadius.circular(10),
          border: Border.all(
            color: isSelected
                ? DaiChainColors.gold
                : Colors.white.withValues(alpha: 0.08),
          ),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(
              icon,
              size: 18,
              color: isSelected ? DaiChainColors.gold : DaiChainColors.mist,
            ),
            const SizedBox(width: 8),
            Text(
              label,
              style: GoogleFonts.outfit(
                fontSize: 13,
                fontWeight: isSelected ? FontWeight.bold : FontWeight.w500,
                color: isSelected ? Colors.white : DaiChainColors.mist,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildPriceHero(
    MarketTickerItem item,
    MarketState state,
    MarketNotifier notifier,
  ) {
    final isUp = item.isPositive;
    final changeColor = isUp ? DaiChainColors.success : DaiChainColors.danger;

    return GlassPanel(
      padding: const EdgeInsets.all(18),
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
                width: 42,
                height: 42,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: DaiChainColors.gold.withValues(alpha: 0.15),
                  border: Border.all(color: DaiChainColors.gold),
                ),
                child: Center(
                  child: Text(
                    item.baseAsset.substring(0, 1),
                    style: GoogleFonts.spaceGrotesk(
                      color: DaiChainColors.gold,
                      fontWeight: FontWeight.bold,
                      fontSize: 14,
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 12),
              Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Text(
                        item.pair == 'DTC/USD' ? 'DTC / USD' : item.pair,
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 16,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                      ),
                      const SizedBox(width: 8),
                      const LabMockBadge(isCompact: true),
                    ],
                  ),
                  Text(
                    'Simulação Lab • Cotação Mock',
                    style: GoogleFonts.outfit(
                      fontSize: 12,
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
                    item.formattedPrice,
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 22,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                  Row(
                    children: [
                      Icon(
                        isUp
                            ? Icons.arrow_drop_up_rounded
                            : Icons.arrow_drop_down_rounded,
                        color: changeColor,
                        size: 20,
                      ),
                      Text(
                        item.formattedChange,
                        style: GoogleFonts.outfit(
                          fontSize: 13,
                          fontWeight: FontWeight.bold,
                          color: changeColor,
                        ),
                      ),
                      const SizedBox(width: 8),
                      Text(
                        '24h',
                        style: GoogleFonts.outfit(
                          fontSize: 11,
                          color: DaiChainColors.mist,
                        ),
                      ),
                    ],
                  ),
                ],
              ),
              const SizedBox(width: 14),
              IconButton(
                key: const Key('trade_refresh_button'),
                icon: state.isLoading
                    ? const SizedBox(
                        width: 16,
                        height: 16,
                        child: CircularProgressIndicator(
                          strokeWidth: 2,
                          color: DaiChainColors.gold,
                        ),
                      )
                    : const Icon(
                        Icons.refresh_rounded,
                        color: DaiChainColors.gold,
                      ),
                onPressed: () => notifier.refresh(),
                tooltip: 'Atualizar cotações e velas',
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildChartCard(
    MarketTickerItem item,
    MarketState state,
    MarketNotifier notifier,
  ) {
    return GlassPanel(
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Wrap(
            alignment: WrapAlignment.spaceBetween,
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 8,
            runSpacing: 8,
            children: [
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  const Icon(
                    Icons.candlestick_chart_rounded,
                    color: DaiChainColors.gold,
                    size: 20,
                  ),
                  const SizedBox(width: 8),
                  Text(
                    'Gráfico de Velas (${item.pair})',
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 16,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                ],
              ),
              _buildTimeframeSelector(state, notifier),
            ],
          ),
          const SizedBox(height: 16),
          CandlestickChart(
            candles: state.candles,
            height: 320,
          ),
          const SizedBox(height: 12),
          _buildChartLegend(),
        ],
      ),
    );
  }

  Widget _buildTimeframeSelector(MarketState state, MarketNotifier notifier) {
    const timeframes = [
      {'label': '15m', 'key': 'timeframe_btn_15m', 'minutes': 15},
      {'label': '1h', 'key': 'timeframe_btn_1h', 'minutes': 60},
      {'label': '4h', 'key': 'timeframe_btn_4h', 'minutes': 240},
      {'label': '1d', 'key': 'timeframe_btn_1d', 'minutes': 1440},
    ];

    return Wrap(
      spacing: 6,
      runSpacing: 6,
      children: timeframes.map((tf) {
        final isSelected = state.selectedTimeframeMinutes == tf['minutes'];
        return InkWell(
          key: Key(tf['key'] as String),
          onTap: () => notifier.setTimeframe(tf['minutes'] as int),
          borderRadius: BorderRadius.circular(6),
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
            decoration: BoxDecoration(
              color: isSelected
                  ? DaiChainColors.gold.withValues(alpha: 0.25)
                  : DaiChainColors.slate.withValues(alpha: 0.5),
              borderRadius: BorderRadius.circular(6),
              border: Border.all(
                color: isSelected
                    ? DaiChainColors.gold
                    : Colors.white.withValues(alpha: 0.08),
              ),
            ),
            child: Text(
              tf['label'] as String,
              style: GoogleFonts.outfit(
                fontSize: 11,
                fontWeight: isSelected ? FontWeight.bold : FontWeight.normal,
                color: isSelected ? DaiChainColors.gold : DaiChainColors.mist,
              ),
            ),
          ),
        );
      }).toList(),
    );
  }

  Widget _buildChartLegend() {
    return Wrap(
      alignment: WrapAlignment.spaceBetween,
      crossAxisAlignment: WrapCrossAlignment.center,
      spacing: 12,
      runSpacing: 6,
      children: [
        Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(width: 8, height: 8, color: DaiChainColors.success),
            const SizedBox(width: 4),
            Text(
              'Alta',
              style: GoogleFonts.outfit(fontSize: 11, color: DaiChainColors.mist),
            ),
            const SizedBox(width: 12),
            Container(width: 8, height: 8, color: DaiChainColors.danger),
            const SizedBox(width: 4),
            Text(
              'Baixa',
              style: GoogleFonts.outfit(fontSize: 11, color: DaiChainColors.mist),
            ),
            const SizedBox(width: 12),
            Container(width: 12, height: 2, color: Colors.cyanAccent),
            const SizedBox(width: 4),
            Text(
              'MA(5)',
              style: GoogleFonts.outfit(fontSize: 11, color: DaiChainColors.mist),
            ),
            const SizedBox(width: 12),
            Container(width: 12, height: 2, color: DaiChainColors.gold),
            const SizedBox(width: 4),
            Text(
              'MA(10)',
              style: GoogleFonts.outfit(fontSize: 11, color: DaiChainColors.mist),
            ),
          ],
        ),
        Text(
          'Barras inferiores: Volume',
          style: GoogleFonts.outfit(
            fontSize: 11,
            color: DaiChainColors.mist,
          ),
        ),
      ],
    );
  }

  Widget _buildTradingSimulationPanel(MarketTickerItem item) {
    return GlassPanel(
      padding: const EdgeInsets.all(18),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Wrap(
            alignment: WrapAlignment.spaceBetween,
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 8,
            runSpacing: 6,
            children: [
              Text(
                'Simulação de Trade',
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 16,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
              const LabMockBadge(isCompact: true),
            ],
          ),
          const SizedBox(height: 8),
          Text(
            'Ambiente sandbox de teste para operações com o par ${item.pair}.',
            style: GoogleFonts.outfit(
              fontSize: 12,
              color: DaiChainColors.mist,
            ),
          ),
          if (_currentAction != null) ...[
            const SizedBox(height: 10),
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
              decoration: BoxDecoration(
                color: _currentAction == 'buy'
                    ? DaiChainColors.success.withValues(alpha: 0.15)
                    : DaiChainColors.danger.withValues(alpha: 0.15),
                borderRadius: BorderRadius.circular(8),
                border: Border.all(
                  color: _currentAction == 'buy'
                      ? DaiChainColors.success.withValues(alpha: 0.4)
                      : DaiChainColors.danger.withValues(alpha: 0.4),
                ),
              ),
              child: Row(
                children: [
                  Icon(
                    _currentAction == 'buy'
                        ? Icons.arrow_upward_rounded
                        : Icons.arrow_downward_rounded,
                    size: 16,
                    color: _currentAction == 'buy'
                        ? DaiChainColors.success
                        : DaiChainColors.danger,
                  ),
                  const SizedBox(width: 6),
                  Text(
                    'Ação rápida: ${_currentAction == 'buy' ? 'Comprar' : 'Vender'} ${item.baseAsset}',
                    style: GoogleFonts.outfit(
                      fontSize: 12,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                ],
              ),
            ),
          ],
          const SizedBox(height: 16),
          // Form de Compra
          Text(
            'Comprar ${item.baseAsset}',
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.bold,
              color: DaiChainColors.success,
            ),
          ),
          const SizedBox(height: 6),
          Row(
            children: [
              Expanded(
                child: TextField(
                  key: const Key('trade_buy_amount_input'),
                  controller: _buyController,
                  keyboardType: TextInputType.number,
                  style: GoogleFonts.outfit(color: Colors.white, fontSize: 13),
                  decoration: InputDecoration(
                    hintText: 'Quantidade (${item.baseAsset})',
                    hintStyle: GoogleFonts.outfit(
                      color: DaiChainColors.mist,
                      fontSize: 12,
                    ),
                    filled: true,
                    fillColor: DaiChainColors.slate.withValues(alpha: 0.6),
                    contentPadding:
                        const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(8),
                      borderSide: BorderSide(
                        color: Colors.white.withValues(alpha: 0.08),
                      ),
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 8),
              ElevatedButton(
                key: const Key('trade_buy_submit_button'),
                onPressed: () {
                  final amount = _buyController.text.trim();
                  if (amount.isEmpty) return;
                  setState(() {
                    _simulatedOrderFeedback =
                        'Ordem simulada de compra de $amount ${item.baseAsset} executada no lab.';
                  });
                  _buyController.clear();
                },
                style: ElevatedButton.styleFrom(
                  backgroundColor: DaiChainColors.success,
                  foregroundColor: Colors.black,
                  padding:
                      const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(8),
                  ),
                ),
                child: Text(
                  'Comprar',
                  style: GoogleFonts.outfit(fontWeight: FontWeight.bold),
                ),
              ),
            ],
          ),
          const SizedBox(height: 16),
          // Form de Venda
          Text(
            'Vender ${item.baseAsset}',
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.bold,
              color: DaiChainColors.danger,
            ),
          ),
          const SizedBox(height: 6),
          Row(
            children: [
              Expanded(
                child: TextField(
                  key: const Key('trade_sell_amount_input'),
                  controller: _sellController,
                  keyboardType: TextInputType.number,
                  style: GoogleFonts.outfit(color: Colors.white, fontSize: 13),
                  decoration: InputDecoration(
                    hintText: 'Quantidade (${item.baseAsset})',
                    hintStyle: GoogleFonts.outfit(
                      color: DaiChainColors.mist,
                      fontSize: 12,
                    ),
                    filled: true,
                    fillColor: DaiChainColors.slate.withValues(alpha: 0.6),
                    contentPadding:
                        const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(8),
                      borderSide: BorderSide(
                        color: Colors.white.withValues(alpha: 0.08),
                      ),
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 8),
              ElevatedButton(
                key: const Key('trade_sell_submit_button'),
                onPressed: () {
                  final amount = _sellController.text.trim();
                  if (amount.isEmpty) return;
                  setState(() {
                    _simulatedOrderFeedback =
                        'Ordem simulada de venda de $amount ${item.baseAsset} executada no lab.';
                  });
                  _sellController.clear();
                },
                style: ElevatedButton.styleFrom(
                  backgroundColor: DaiChainColors.danger,
                  foregroundColor: Colors.white,
                  padding:
                      const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(8),
                  ),
                ),
                child: Text(
                  'Vender',
                  style: GoogleFonts.outfit(fontWeight: FontWeight.bold),
                ),
              ),
            ],
          ),
          if (_simulatedOrderFeedback != null) ...[
            const SizedBox(height: 12),
            Container(
              padding: const EdgeInsets.all(10),
              decoration: BoxDecoration(
                color: DaiChainColors.gold.withValues(alpha: 0.1),
                borderRadius: BorderRadius.circular(8),
                border: Border.all(
                  color: DaiChainColors.gold.withValues(alpha: 0.3),
                ),
              ),
              child: Text(
                _simulatedOrderFeedback!,
                style: GoogleFonts.outfit(
                  fontSize: 12,
                  color: DaiChainColors.gold,
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }
}
