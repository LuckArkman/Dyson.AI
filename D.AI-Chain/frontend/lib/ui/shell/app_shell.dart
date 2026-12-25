import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../core/config/app_config.dart';
import '../../core/network/chain_id_guard.dart';
import '../../data/repositories/auth_repository.dart';
import '../../data/repositories/connection_status_repository.dart';
import '../../features/legal/legal_footer.dart';
import '../../features/notifications/notification_badge_button.dart';
import '../../features/onboarding/onboarding_tour_dialog.dart';
import '../components/connection_status_banner.dart';
import '../components/network_mismatch_banner.dart';
import '../theme/daichain_theme.dart';

class AppShell extends ConsumerWidget {
  const AppShell({
    super.key,
    required this.child,
    required this.currentLocation,
  });

  final Widget child;
  final String currentLocation;

  static const _paths = ['/', '/wallet', '/trade', '/settings'];

  int _calculateSelectedIndex() {
    if (currentLocation.startsWith('/wallet') ||
        currentLocation.startsWith('/contacts')) {
      return 1;
    }
    if (currentLocation.startsWith('/trade') ||
        currentLocation.startsWith('/trading') ||
        currentLocation.startsWith('/swap')) {
      return 2;
    }
    if (currentLocation.startsWith('/settings') ||
        currentLocation.startsWith('/design-system') ||
        currentLocation.startsWith('/profile')) {
      return 3;
    }
    return 0; // Default: Dashboard
  }

  void _onDestinationSelected(BuildContext context, int index) {
    if (index >= 0 && index < _paths.length) {
      context.go(_paths[index]);
    }
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final selectedIndex = _calculateSelectedIndex();
    final cfg = AppConfig.current;
    final chainGuardState = ref.watch(chainGuardStateProvider);
    final connectionState = ref.watch(connectionStatusProvider);
    final authState = ref.watch(authStateProvider);

    Widget buildBodyWithBanner() {
      return Column(
        children: [
          if (connectionState.hasIssue)
            ConnectionStatusBanner(
              isOnline: connectionState.isOnline,
              isApiReachable: connectionState.isApiReachable,
              isChecking: connectionState.isChecking,
              errorMessage: connectionState.errorMessage,
              onRetry: () =>
                  ref.read(connectionStatusProvider.notifier).checkConnection(),
              onDismiss: () =>
                  ref.read(connectionStatusProvider.notifier).dismissBanner(),
            ),
          if (chainGuardState.isMismatch)
            NetworkMismatchBanner(
              expectedChainId: chainGuardState.expectedChainId,
              detectedChainId: chainGuardState.detectedChainId,
              onRetry: () =>
                  ref.read(chainGuardStateProvider.notifier).checkNetwork(),
            ),
          Expanded(child: child),
          const Padding(
            padding: EdgeInsets.symmetric(vertical: 8),
            child: LegalFooter(),
          ),
        ],
      );
    }

    String getUserInitial() {
      final user = authState.user;
      final name = (user?['PersonalName'] ?? user?['name'] ?? user?['email'] ?? 'U').toString();
      return name.isNotEmpty ? name[0].toUpperCase() : 'U';
    }

    String getUserLabel() {
      final user = authState.user;
      return (user?['PersonalName'] ?? user?['name'] ?? user?['email'] ?? 'Conta').toString();
    }

    return LayoutBuilder(
      builder: (context, constraints) {
        final isDesktop = constraints.maxWidth >= 800;

        if (isDesktop) {
          return Scaffold(
            body: Container(
              decoration: DaiChainTheme.atmosphere,
              child: Row(
                children: [
                  NavigationRail(
                    selectedIndex: selectedIndex,
                    onDestinationSelected: (idx) =>
                        _onDestinationSelected(context, idx),
                    extended: constraints.maxWidth >= 1100,
                    minExtendedWidth: 200,
                    leading: Padding(
                      padding: const EdgeInsets.symmetric(
                        vertical: 24,
                        horizontal: 16,
                      ),
                      child: Column(
                        children: [
                          Container(
                            width: 44,
                            height: 44,
                            decoration: BoxDecoration(
                              shape: BoxShape.circle,
                              gradient: const LinearGradient(
                                colors: [
                                  DaiChainColors.gold,
                                  DaiChainColors.deepTeal,
                                ],
                              ),
                              boxShadow: [
                                BoxShadow(
                                  color: DaiChainColors.gold
                                      .withValues(alpha: 0.25),
                                  blurRadius: 12,
                                ),
                              ],
                            ),
                            child: Center(
                              child: Text(
                                'A',
                                style: GoogleFonts.spaceGrotesk(
                                  fontSize: 22,
                                  fontWeight: FontWeight.bold,
                                  color: DaiChainColors.slate,
                                ),
                              ),
                            ),
                          ),
                          if (constraints.maxWidth >= 1100) ...[
                            const SizedBox(height: 12),
                            Text(
                              cfg.appName,
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 18,
                                fontWeight: FontWeight.bold,
                                color: DaiChainColors.goldSoft,
                              ),
                            ),
                            Text(
                              cfg.productLine,
                              style: GoogleFonts.outfit(
                                fontSize: 12,
                                color: DaiChainColors.mist,
                              ),
                            ),
                          ],
                        ],
                      ),
                    ),
                    destinations: const [
                      NavigationRailDestination(
                        icon: Icon(Icons.dashboard_outlined),
                        selectedIcon: Icon(Icons.dashboard),
                        label: Text('Dashboard'),
                      ),
                      NavigationRailDestination(
                        icon: Icon(Icons.account_balance_wallet_outlined),
                        selectedIcon: Icon(Icons.account_balance_wallet),
                        label: Text('Carteira'),
                      ),
                      NavigationRailDestination(
                        icon: Icon(Icons.candlestick_chart_outlined),
                        selectedIcon: Icon(Icons.candlestick_chart),
                        label: Text('Negociação'),
                      ),
                      NavigationRailDestination(
                        icon: Icon(Icons.settings_outlined),
                        selectedIcon: Icon(Icons.settings),
                        label: Text('Configurações'),
                      ),
                    ],
                    trailing: Expanded(
                      child: Align(
                        alignment: Alignment.bottomCenter,
                        child: Padding(
                          padding: const EdgeInsets.only(bottom: 24),
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              const NotificationBadgeButton(),
                              const SizedBox(height: 12),
                              authState.isAuthenticated
                                  ? InkWell(
                                      key: const Key('shell_user_profile_button'),
                                      borderRadius: BorderRadius.circular(12),
                                      onTap: () => context.go('/profile'),
                                      child: Padding(
                                        padding: const EdgeInsets.symmetric(
                                          horizontal: 12,
                                          vertical: 8,
                                        ),
                                        child: Row(
                                          mainAxisSize: MainAxisSize.min,
                                          children: [
                                            CircleAvatar(
                                              radius: 16,
                                              backgroundColor: DaiChainColors.gold,
                                              child: Text(
                                                getUserInitial(),
                                                style: const TextStyle(
                                                  color: DaiChainColors.slate,
                                                  fontWeight: FontWeight.bold,
                                                  fontSize: 13,
                                                ),
                                              ),
                                            ),
                                            if (constraints.maxWidth >= 1100) ...[
                                              const SizedBox(width: 8),
                                              Flexible(
                                                child: Text(
                                                  getUserLabel(),
                                                  maxLines: 1,
                                                  overflow: TextOverflow.ellipsis,
                                                  style: GoogleFonts.outfit(
                                                    fontSize: 12,
                                                    color: Colors.white,
                                                  ),
                                                ),
                                              ),
                                            ],
                                          ],
                                        ),
                                      ),
                                    )
                                  : TextButton.icon(
                                      key: const Key('shell_login_button'),
                                      onPressed: () => context.go('/auth/login'),
                                      icon: const Icon(
                                        Icons.login,
                                        size: 16,
                                        color: DaiChainColors.goldSoft,
                                      ),
                                      label: constraints.maxWidth >= 1100
                                          ? const Text(
                                              'Entrar',
                                              style: TextStyle(
                                                color: DaiChainColors.goldSoft,
                                              ),
                                            )
                                          : const SizedBox.shrink(),
                                    ),
                            ],
                          ),
                        ),
                      ),
                    ),
                  ),
                  const VerticalDivider(
                    thickness: 1,
                    width: 1,
                    color: DaiChainColors.glassBorder,
                  ),
                  Expanded(
                    child: SafeArea(
                      child: buildBodyWithBanner(),
                    ),
                  ),
                ],
              ),
            ),
          );
        }

        // Mobile Layout (< 800px)
        return Scaffold(
          appBar: AppBar(
            centerTitle: true,
            title: Text.rich(
              TextSpan(
                text: cfg.appName,
                style: GoogleFonts.spaceGrotesk(
                  fontWeight: FontWeight.bold,
                  color: DaiChainColors.goldSoft,
                  fontSize: 18,
                ),
                children: [
                  TextSpan(
                    text: ' / ${cfg.productLine}',
                    style: GoogleFonts.outfit(
                      fontSize: 15,
                      fontWeight: FontWeight.normal,
                      color: DaiChainColors.mist,
                    ),
                  ),
                ],
              ),
              overflow: TextOverflow.ellipsis,
            ),
            actions: [
              IconButton(
                icon: const Icon(Icons.palette_outlined),
                tooltip: 'Design System Story',
                onPressed: () => context.go('/design-system'),
              ),
              IconButton(
                key: const Key('shell_tour_button'),
                icon: const Icon(Icons.help_outline),
                tooltip: 'Tour de Apresentação',
                onPressed: () => OnboardingTourDialog.show(context),
              ),
              const NotificationBadgeButton(),
              if (authState.isAuthenticated) ...[
                IconButton(
                  key: const Key('mobile_profile_button'),
                  icon: CircleAvatar(
                    radius: 14,
                    backgroundColor: DaiChainColors.gold,
                    child: Text(
                      getUserInitial(),
                      style: const TextStyle(
                        color: DaiChainColors.slate,
                        fontWeight: FontWeight.bold,
                        fontSize: 12,
                      ),
                    ),
                  ),
                  tooltip: 'Meu Perfil',
                  onPressed: () => context.go('/profile'),
                ),
              ] else ...[
                TextButton(
                  key: const Key('mobile_login_button'),
                  onPressed: () => context.go('/auth/login'),
                  child: const Text(
                    'Entrar',
                    style: TextStyle(color: DaiChainColors.goldSoft),
                  ),
                ),
              ],
            ],
          ),
          body: Container(
            width: double.infinity,
            height: double.infinity,
            decoration: DaiChainTheme.atmosphere,
            child: SafeArea(child: buildBodyWithBanner()),
          ),
          bottomNavigationBar: NavigationBar(
            selectedIndex: selectedIndex,
            onDestinationSelected: (idx) =>
                _onDestinationSelected(context, idx),
            destinations: const [
              NavigationDestination(
                icon: Icon(Icons.dashboard_outlined),
                selectedIcon: Icon(Icons.dashboard),
                label: 'Dashboard',
              ),
              NavigationDestination(
                icon: Icon(Icons.account_balance_wallet_outlined),
                selectedIcon: Icon(Icons.account_balance_wallet),
                label: 'Carteira',
              ),
              NavigationDestination(
                icon: Icon(Icons.candlestick_chart_outlined),
                selectedIcon: Icon(Icons.candlestick_chart),
                label: 'Negociação',
              ),
              NavigationDestination(
                icon: Icon(Icons.settings_outlined),
                selectedIcon: Icon(Icons.settings),
                label: 'Ajustes',
              ),
            ],
          ),
        );
      },
    );
  }
}
