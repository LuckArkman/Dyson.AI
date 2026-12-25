import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../data/repositories/notification_repository.dart';
import '../../ui/theme/daichain_theme.dart';

/// Botão com sino e contador numérico de notificações não lidas.
class NotificationBadgeButton extends ConsumerWidget {
  const NotificationBadgeButton({
    super.key,
    this.color = DaiChainColors.goldSoft,
  });

  final Color color;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final unreadCount = ref.watch(unreadNotificationCountProvider);

    return Stack(
      alignment: Alignment.center,
      children: [
        IconButton(
          key: const Key('shell_notifications_button'),
          icon: Icon(
            unreadCount > 0 ? Icons.notifications_active : Icons.notifications_outlined,
            color: color,
            size: 22,
          ),
          tooltip: 'Central de Notificações',
          onPressed: () => context.go('/notifications'),
        ),
        if (unreadCount > 0)
          Positioned(
            top: 6,
            right: 6,
            child: IgnorePointer(
              child: Container(
                padding: const EdgeInsets.all(3),
                decoration: BoxDecoration(
                  color: DaiChainColors.danger,
                  shape: BoxShape.circle,
                  border: Border.all(color: DaiChainColors.slate, width: 1.5),
                  boxShadow: [
                    BoxShadow(
                      color: DaiChainColors.danger.withValues(alpha: 0.5),
                      blurRadius: 4,
                    ),
                  ],
                ),
                constraints: const BoxConstraints(
                  minWidth: 16,
                  minHeight: 16,
                ),
                child: Center(
                  child: Text(
                    unreadCount > 9 ? '9+' : '$unreadCount',
                    style: GoogleFonts.spaceGrotesk(
                      color: Colors.white,
                      fontSize: 9,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ),
              ),
            ),
          ),
      ],
    );
  }
}
