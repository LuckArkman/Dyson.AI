import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';

import '../core/config/maintenance_mode.dart';
import '../core/config/trading_feature_flags.dart';
import '../data/repositories/auth_repository.dart';
import '../features/auth/login_page.dart';
import '../features/auth/register_page.dart';
import '../features/common/feature_unavailable_page.dart';
import '../features/common/maintenance_page.dart';
import '../features/common/not_found_page.dart';
import '../features/common/server_error_page.dart';
import '../features/contacts/contacts_page.dart';
import '../features/contracts/contracts_lab_page.dart' deferred as contracts_lab;
import '../features/dashboard/dashboard_page.dart';
import '../features/design_system/design_system_page.dart' deferred as design_system;
import '../features/help/help_page.dart';
import '../features/history/history_page.dart';
import '../features/history/tx_detail_page.dart';
import '../features/legal/legal_page.dart' deferred as legal;
import '../features/network/network_page.dart';
import '../features/nft/nft_gallery_page.dart' deferred as nft_gallery;
import '../features/notifications/notifications_page.dart';
import '../features/payments/payment_requests_page.dart';
import '../features/payments/pay_request_page.dart';
import '../features/profile/profile_page.dart';
import '../features/settings/settings_page.dart';
import '../features/trade/buy_page.dart';
import '../features/trade/sell_page.dart';
import '../features/trade/trade_page.dart';
import '../features/trading/trading_shell_page.dart' deferred as trading_shell;
import '../features/wallet/receive_page.dart';
import '../features/wallet/send_page.dart';
import '../features/wallet/wallet_page.dart';
import '../ui/components/deferred_route_loader.dart';
import '../ui/shell/app_shell.dart';

/// Notificador que escuta alterações em [authStateProvider] e [maintenanceModeProvider]
/// para reavaliar rotas no GoRouter.
class RouterRefreshNotifier extends ChangeNotifier {
  RouterRefreshNotifier(Ref ref) {
    ref.listen(authStateProvider, (previous, next) {
      notifyListeners();
    });
    ref.listen(maintenanceModeProvider, (previous, next) {
      notifyListeners();
    });
  }
}

final routerRefreshListenableProvider = Provider<RouterRefreshNotifier>((ref) {
  final notifier = RouterRefreshNotifier(ref);
  ref.onDispose(notifier.dispose);
  return notifier;
});

/// Provedor principal do GoRouter com guarda de rotas, manutenção e redirecionamento de sessão.
final appRouterProvider = Provider<GoRouter>((ref) {
  final refreshListenable = ref.watch(routerRefreshListenableProvider);

  return GoRouter(
    initialLocation: '/',
    refreshListenable: refreshListenable,
    errorBuilder: (context, state) => NotFoundPage(
      targetUri: state.uri.toString(),
    ),
    redirect: (context, state) {
      final uri = state.uri;

      // 1. Verificação prioritária de Modo de Manutenção
      final maintenanceState = ref.read(maintenanceModeProvider);
      if (maintenanceState.isUnderMaintenance) {
        if (uri.path != '/maintenance') {
          return '/maintenance';
        }
        return null;
      } else if (uri.path == '/maintenance') {
        return '/';
      }

      final authState = ref.read(authStateProvider);
      final isAuthenticated = authState.isAuthenticated;
      final isAuthEntryRoute =
          uri.path == '/auth/login' || uri.path == '/auth/register';
      final isAuthGapRoute =
          uri.path == '/auth/recovery' || uri.path == '/auth/mfa';
      final isLegalRoute = uri.path.startsWith('/legal');
      final isPayRoute = uri.path.startsWith('/pay/r/');
      final isErrorRoute =
          uri.path == '/404' || uri.path == '/500' || uri.path == '/maintenance';
      final isHelpRoute = uri.path == '/help' || uri.path == '/faq';
      final isPublicRoute = isAuthEntryRoute ||
          isAuthGapRoute ||
          isLegalRoute ||
          isPayRoute ||
          isErrorRoute ||
          isHelpRoute ||
          uri.path == '/design-system';

      // 2. Não autenticado tentando acessar rota protegida
      if (!isAuthenticated && !isPublicRoute) {
        final from = uri.toString();
        return '/auth/login?from=${Uri.encodeComponent(from)}';
      }

      // 3. Já autenticado tentando acessar telas de entrada (login/register)
      if (isAuthenticated && isAuthEntryRoute) {
        final from = uri.queryParameters['from'];
        if (from != null && from.isNotEmpty && !from.startsWith('/auth/')) {
          return from;
        }
        return '/';
      }

      return null;
    },
    routes: [
      // Rotas de Erro e Sistema Públicas
      GoRoute(
        path: '/maintenance',
        builder: (context, state) => const MaintenancePage(),
      ),
      GoRoute(
        path: '/404',
        builder: (context, state) => NotFoundPage(
          targetUri: state.uri.queryParameters['uri'],
        ),
      ),
      GoRoute(
        path: '/500',
        builder: (context, state) => ServerErrorPage(
          errorMessage: state.uri.queryParameters['message'],
        ),
      ),

      // Rotas de Autenticação
      GoRoute(
        path: '/auth/login',
        builder: (context, state) => const LoginPage(),
      ),
      GoRoute(
        path: '/auth/register',
        builder: (context, state) => const RegisterPage(),
      ),
      GoRoute(
        path: '/auth/recovery',
        builder: (context, state) => FeatureUnavailablePage.passwordRecovery(),
      ),
      GoRoute(
        path: '/auth/mfa',
        builder: (context, state) => FeatureUnavailablePage.mfa(),
      ),

      // Rotas Legais e Pagamentos Públicos
      GoRoute(
        path: '/legal',
        builder: (context, state) => DeferredRouteLoader(
          loader: () => legal.loadLibrary(),
          builder: () => legal.LegalPage(initialSlug: 'terms'),
        ),
      ),
      GoRoute(
        path: '/legal/:slug',
        builder: (context, state) => DeferredRouteLoader(
          loader: () => legal.loadLibrary(),
          builder: () =>
              legal.LegalPage(initialSlug: state.pathParameters['slug']),
        ),
      ),
      GoRoute(
        path: '/pay/r/:id',
        builder: (context, state) => PayRequestPage(
          requestId: state.pathParameters['id'] ?? '',
        ),
      ),

      // Shell Principal da Aplicação
      ShellRoute(
        builder: (context, state, child) {
          return AppShell(
            currentLocation: state.uri.path,
            child: child,
          );
        },
        routes: [
          GoRoute(
            path: '/',
            builder: (context, state) => const DashboardPage(),
          ),
          GoRoute(
            path: '/wallet',
            builder: (context, state) => const WalletPage(),
          ),
          GoRoute(
            path: '/wallet/send',
            builder: (context, state) => SendPage(
              initialUri: state.uri.queryParameters['uri'],
              initialToAddress: state.uri.queryParameters['to'] ??
                  (state.extra is Map && (state.extra as Map).containsKey('address')
                      ? (state.extra as Map)['address'] as String?
                      : null),
            ),
          ),
          GoRoute(
            path: '/pay/send',
            builder: (context, state) => SendPage(
              initialUri: state.uri.queryParameters['uri'],
              initialToAddress: state.uri.queryParameters['to'] ??
                  (state.extra is Map && (state.extra as Map).containsKey('address')
                      ? (state.extra as Map)['address'] as String?
                      : null),
            ),
          ),
          GoRoute(
            path: '/contacts',
            builder: (context, state) => const ContactsPage(),
          ),
          GoRoute(
            path: '/wallet/receive',
            builder: (context, state) => const ReceivePage(),
          ),
          GoRoute(
            path: '/wallet/payments',
            builder: (context, state) => const PaymentRequestsPage(),
          ),
          GoRoute(
            path: '/wallet/history',
            builder: (context, state) => const HistoryPage(),
          ),
          GoRoute(
            path: '/wallet/history/:txId',
            builder: (context, state) => TxDetailPage(
              txId: state.pathParameters['txId'] ?? '',
            ),
          ),
          GoRoute(
            path: '/trade',
            builder: (context, state) => TradePage(
              initialPair: state.uri.queryParameters['pair'],
              initialAction: state.uri.queryParameters['action'],
              initialTab: state.uri.queryParameters['tab'],
            ),
          ),
          GoRoute(
            path: '/trade/history',
            builder: (context, state) => const TradePage(
              initialTab: 'history',
            ),
          ),
          GoRoute(
            path: '/trade/buy',
            builder: (context, state) => BuyPage(
              initialPair: state.uri.queryParameters['pair'] ?? 'DTC/USD',
              initialAmount: double.tryParse(state.uri.queryParameters['amount'] ?? ''),
            ),
          ),
          GoRoute(
            path: '/trade/sell',
            builder: (context, state) => SellPage(
              initialPair: state.uri.queryParameters['pair'] ?? 'DTC/USD',
              initialAmount: double.tryParse(state.uri.queryParameters['amount'] ?? ''),
            ),
          ),
          GoRoute(
            path: '/trade/swap',
            builder: (context, state) => FeatureUnavailablePage.swap(),
          ),
          GoRoute(
            path: '/swap',
            builder: (context, state) => FeatureUnavailablePage.swap(),
          ),
          GoRoute(
            path: '/trading',
            builder: (context, state) {
              final flags = ref.watch(tradingFeatureFlagsProvider);
              if (flags.enableForexShell) {
                return DeferredRouteLoader(
                  loader: () => trading_shell.loadLibrary(),
                  builder: () => trading_shell.TradingShellPage(),
                );
              }
              return FeatureUnavailablePage.forexTrading();
            },
          ),
          GoRoute(
            path: '/network',
            builder: (context, state) => const NetworkPage(),
          ),
          GoRoute(
            path: '/notifications',
            builder: (context, state) => const NotificationsPage(),
          ),
          GoRoute(
            path: '/settings',
            builder: (context, state) => const SettingsPage(),
          ),
          GoRoute(
            path: '/profile',
            builder: (context, state) => const ProfilePage(),
          ),
          GoRoute(
            path: '/design-system',
            builder: (context, state) => DeferredRouteLoader(
              loader: () => design_system.loadLibrary(),
              builder: () => design_system.DesignSystemPage(),
            ),
          ),
          GoRoute(
            path: '/help',
            builder: (context, state) => const HelpPage(),
          ),
          GoRoute(
            path: '/faq',
            builder: (context, state) => const HelpPage(),
          ),
          GoRoute(
            path: '/wallet/nfts',
            builder: (context, state) => DeferredRouteLoader(
              loader: () => nft_gallery.loadLibrary(),
              builder: () => nft_gallery.NftGalleryPage(
                initialAddress: state.uri.queryParameters['address'],
              ),
            ),
          ),
          GoRoute(
            path: '/nfts',
            builder: (context, state) => DeferredRouteLoader(
              loader: () => nft_gallery.loadLibrary(),
              builder: () => nft_gallery.NftGalleryPage(
                initialAddress: state.uri.queryParameters['address'],
              ),
            ),
          ),
          GoRoute(
            path: '/contracts',
            builder: (context, state) => DeferredRouteLoader(
              loader: () => contracts_lab.loadLibrary(),
              builder: () => contracts_lab.ContractsLabPage(),
            ),
          ),
          GoRoute(
            path: '/lab/contracts',
            builder: (context, state) => DeferredRouteLoader(
              loader: () => contracts_lab.loadLibrary(),
              builder: () => contracts_lab.ContractsLabPage(),
            ),
          ),
        ],
      ),
    ],
  );
});
