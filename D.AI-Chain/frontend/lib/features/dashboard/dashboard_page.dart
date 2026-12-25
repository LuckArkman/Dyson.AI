import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../core/config/app_config.dart';
import '../../data/repositories/auth_repository.dart';
import '../../ui/theme/daichain_theme.dart';
import 'dashboard_module.dart';
import 'modules/balance_hero_module.dart';
import 'modules/market_ticker_module.dart';
import 'modules/quick_actions_module.dart';
import 'modules/recent_tx_module.dart';

/// Provider que registra todos os módulos plugáveis do Dashboard (Sprint 17 • D01).
final dashboardModulesProvider = Provider<List<DashboardModule>>((ref) {
  return const [
    BalanceHeroModule(),
    QuickActionsModule(),
    RecentTxModule(),
    MarketTickerModule(),
  ];
});

/// Página inicial modular do Dashboard (Sprint 17 • D01).
/// Implementa layout responsivo com 2 colunas no Desktop (>=900px) e stack vertical no Mobile (<900px).
class DashboardPage extends ConsumerWidget {
  const DashboardPage({super.key});

  static const double desktopBreakpoint = 900.0;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final cfg = AppConfig.current;
    final authState = ref.watch(authStateProvider);
    final modules = ref.watch(dashboardModulesProvider);

    final userName = authState.user?['Name'] ??
        authState.user?['name'] ??
        authState.user?['Email']?.toString().split('@').first ??
        'Usuário';

    return Scaffold(
      backgroundColor: Colors.transparent,
      body: Container(
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: LayoutBuilder(
            builder: (context, constraints) {
              final isDesktop = constraints.maxWidth >= desktopBreakpoint;

              return SingleChildScrollView(
                padding: EdgeInsets.symmetric(
                  horizontal: isDesktop ? 32 : 16,
                  vertical: 24,
                ),
                child: Center(
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 1200),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        _buildHeader(userName, cfg),
                        const SizedBox(height: 24),
                        if (isDesktop)
                          _buildDesktopLayout(context, ref, modules)
                        else
                          _buildMobileLayout(context, ref, modules),
                      ],
                    ),
                  ),
                ),
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _buildHeader(String userName, AppConfig cfg) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Olá, $userName',
                    style: GoogleFonts.outfit(
                      fontSize: 26,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    '${cfg.appName} / ${cfg.productLine} — Centro de operações e liquidação',
                    style: GoogleFonts.outfit(
                      fontSize: 13,
                      color: DaiChainColors.mist,
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ],
              ),
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildDesktopLayout(
    BuildContext context,
    WidgetRef ref,
    List<DashboardModule> modules,
  ) {
    final sorted = List<DashboardModule>.from(modules)
      ..sort((a, b) => a.priority.compareTo(b.priority));

    final mainModules = sorted
        .where((m) => m.preferredColumn == DashboardColumn.main)
        .toList();
    final sideModules = sorted
        .where((m) => m.preferredColumn == DashboardColumn.side)
        .toList();

    return Row(
      key: const ValueKey('dashboard_desktop_layout'),
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        // Coluna Principal (60%)
        Expanded(
          flex: 6,
          child: Column(
            children: [
              for (int i = 0; i < mainModules.length; i++) ...[
                if (i > 0) const SizedBox(height: 20),
                mainModules[i].build(context, ref),
              ],
            ],
          ),
        ),
        const SizedBox(width: 24),
        // Coluna Lateral (40%)
        Expanded(
          flex: 4,
          child: Column(
            children: [
              for (int i = 0; i < sideModules.length; i++) ...[
                if (i > 0) const SizedBox(height: 20),
                sideModules[i].build(context, ref),
              ],
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildMobileLayout(
    BuildContext context,
    WidgetRef ref,
    List<DashboardModule> modules,
  ) {
    final sorted = List<DashboardModule>.from(modules)
      ..sort((a, b) => a.priority.compareTo(b.priority));

    return Column(
      key: const ValueKey('dashboard_mobile_layout'),
      children: [
        for (int i = 0; i < sorted.length; i++) ...[
          if (i > 0) const SizedBox(height: 16),
          sorted[i].build(context, ref),
        ],
      ],
    );
  }
}
