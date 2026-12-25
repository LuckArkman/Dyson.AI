import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:intl/intl.dart';

import '../../data/repositories/notification_repository.dart';
import '../../domain/notifications/app_notification.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página principal da Central de Notificações (D05 - Inbox de Notificações).
class NotificationsPage extends ConsumerWidget {
  const NotificationsPage({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final notifState = ref.watch(notificationStateProvider);
    final notifier = ref.read(notificationStateProvider.notifier);
    final isDesktop = MediaQuery.of(context).size.width >= 900;

    return Scaffold(
      backgroundColor: Colors.transparent,
      body: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 1000),
          child: Padding(
            padding: EdgeInsets.symmetric(
              horizontal: isDesktop ? 32 : 16,
              vertical: isDesktop ? 28 : 16,
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                _buildHeader(context, ref, notifState, notifier),
                const SizedBox(height: 16),
                _buildFilterChips(notifState, notifier),
                const SizedBox(height: 16),
                Expanded(
                  child: notifState.isLoading
                      ? const Center(child: CircularProgressIndicator())
                      : notifState.filteredItems.isEmpty
                          ? _buildEmptyState(context, ref, notifState, notifier)
                          : _buildNotificationsList(
                              context, ref, notifState.filteredItems, notifier),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildHeader(
    BuildContext context,
    WidgetRef ref,
    NotificationState state,
    NotificationNotifier notifier,
  ) {
    final unreadCount = state.unreadCount;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          crossAxisAlignment: CrossAxisAlignment.center,
          children: [
            Expanded(
              child: Wrap(
                crossAxisAlignment: WrapCrossAlignment.center,
                spacing: 8,
                runSpacing: 4,
                children: [
                  Text(
                    'Central de Notificações',
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 22,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                  if (unreadCount > 0)
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 8,
                        vertical: 2,
                      ),
                      decoration: BoxDecoration(
                        color: DaiChainColors.danger,
                        borderRadius: BorderRadius.circular(12),
                      ),
                      child: Text(
                        '$unreadCount nova${unreadCount > 1 ? 's' : ''}',
                        style: GoogleFonts.outfit(
                          fontSize: 12,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                      ),
                    ),
                ],
              ),
            ),
            if (state.items.isNotEmpty) ...[
              if (unreadCount > 0)
                TextButton.icon(
                  key: const Key('mark_all_read_button'),
                  icon: const Icon(Icons.done_all_rounded, size: 16),
                  label: const Text('Marcar lidas'),
                  style: TextButton.styleFrom(
                    foregroundColor: DaiChainColors.goldSoft,
                  ),
                  onPressed: () => notifier.markAllAsRead(),
                ),
              IconButton(
                key: const Key('clear_all_notifications_button'),
                icon: const Icon(Icons.delete_sweep_outlined, size: 20),
                tooltip: 'Limpar todas as notificações',
                color: DaiChainColors.mist,
                onPressed: () => _confirmClearAll(context, notifier),
              ),
            ],
          ],
        ),
        const SizedBox(height: 4),
        Text(
          'Inbox local com alertas da carteira, transações e estado do nó.',
          style: GoogleFonts.outfit(
            fontSize: 13,
            color: DaiChainColors.mist,
          ),
        ),
      ],
    );
  }

  Widget _buildFilterChips(
    NotificationState state,
    NotificationNotifier notifier,
  ) {
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: Row(
        children: NotificationFilter.values.map((filter) {
          final isSelected = state.filter == filter;
          return Padding(
            padding: const EdgeInsets.only(right: 8),
            child: ChoiceChip(
              key: Key('filter_chip_${filter.name}'),
              label: Text(filter.label),
              selected: isSelected,
              onSelected: (selected) {
                if (selected) {
                  notifier.setFilter(filter);
                }
              },
              labelStyle: GoogleFonts.outfit(
                fontSize: 13,
                fontWeight: isSelected ? FontWeight.bold : FontWeight.normal,
                color: isSelected ? Colors.white : DaiChainColors.mist,
              ),
              selectedColor: DaiChainColors.gold.withValues(alpha: 0.25),
              backgroundColor: DaiChainColors.slate.withValues(alpha: 0.5),
              side: BorderSide(
                color: isSelected
                    ? DaiChainColors.gold
                    : DaiChainColors.glassBorder,
              ),
            ),
          );
        }).toList(),
      ),
    );
  }

  Widget _buildNotificationsList(
    BuildContext context,
    WidgetRef ref,
    List<AppNotification> items,
    NotificationNotifier notifier,
  ) {
    return ListView.separated(
      itemCount: items.length,
      separatorBuilder: (_, _) => const SizedBox(height: 10),
      itemBuilder: (context, index) {
        final item = items[index];
        return _buildNotificationCard(context, item, notifier);
      },
    );
  }

  Widget _buildNotificationCard(
    BuildContext context,
    AppNotification item,
    NotificationNotifier notifier,
  ) {
    final iconData = _iconForType(item.type);
    final iconColor = _colorForType(item.type);
    final formattedTime = _formatTimestamp(item.timestamp);

    return InkWell(
      key: Key('notification_card_${item.id}'),
      onTap: () {
        if (!item.isRead) {
          notifier.markAsRead(item.id);
        }
        if (item.actionUrl != null && item.actionUrl!.isNotEmpty) {
          context.go(item.actionUrl!);
        }
      },
      borderRadius: BorderRadius.circular(12),
      child: Container(
        padding: const EdgeInsets.all(14),
        decoration: BoxDecoration(
          color: item.isRead
              ? DaiChainColors.slateMid.withValues(alpha: 0.3)
              : DaiChainColors.gold.withValues(alpha: 0.08),
          borderRadius: BorderRadius.circular(12),
          border: Border.all(
            color: item.isRead
                ? DaiChainColors.glassBorder
                : DaiChainColors.gold.withValues(alpha: 0.4),
            width: item.isRead ? 1 : 1.5,
          ),
        ),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Container(
              width: 38,
              height: 38,
              decoration: BoxDecoration(
                color: iconColor.withValues(alpha: 0.15),
                shape: BoxShape.circle,
                border: Border.all(
                  color: iconColor.withValues(alpha: 0.3),
                ),
              ),
              child: Icon(iconData, color: iconColor, size: 20),
            ),
            const SizedBox(width: 14),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      if (!item.isRead) ...[
                        Container(
                          width: 8,
                          height: 8,
                          margin: const EdgeInsets.only(right: 6),
                          decoration: const BoxDecoration(
                            color: DaiChainColors.gold,
                            shape: BoxShape.circle,
                          ),
                        ),
                      ],
                      Expanded(
                        child: Text(
                          item.title,
                          style: GoogleFonts.outfit(
                            fontSize: 15,
                            fontWeight: item.isRead
                                ? FontWeight.w600
                                : FontWeight.bold,
                            color: Colors.white,
                          ),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Text(
                        formattedTime,
                        style: GoogleFonts.outfit(
                          fontSize: 12,
                          color: DaiChainColors.mist,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  Text(
                    item.message,
                    style: GoogleFonts.outfit(
                      fontSize: 13,
                      color: DaiChainColors.mist,
                      height: 1.35,
                    ),
                  ),
                  if (item.actionUrl != null) ...[
                    const SizedBox(height: 8),
                    Row(
                      children: [
                        Text(
                          'Ver detalhes',
                          style: GoogleFonts.outfit(
                            fontSize: 12,
                            fontWeight: FontWeight.bold,
                            color: DaiChainColors.goldSoft,
                          ),
                        ),
                        const SizedBox(width: 4),
                        const Icon(
                          Icons.arrow_forward_rounded,
                          size: 13,
                          color: DaiChainColors.goldSoft,
                        ),
                      ],
                    ),
                  ],
                ],
              ),
            ),
            const SizedBox(width: 8),
            IconButton(
              key: Key('delete_notification_${item.id}'),
              icon: const Icon(Icons.close_rounded, size: 16),
              color: DaiChainColors.mist,
              tooltip: 'Excluir notificação',
              onPressed: () => notifier.deleteNotification(item.id),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildEmptyState(
    BuildContext context,
    WidgetRef ref,
    NotificationState state,
    NotificationNotifier notifier,
  ) {
    return Center(
      child: GlassPanel(
        padding: const EdgeInsets.symmetric(horizontal: 32, vertical: 40),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              width: 64,
              height: 64,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: DaiChainColors.gold.withValues(alpha: 0.1),
                border: Border.all(
                  color: DaiChainColors.gold.withValues(alpha: 0.25),
                ),
              ),
              child: const Icon(
                Icons.notifications_none_rounded,
                size: 32,
                color: DaiChainColors.goldSoft,
              ),
            ),
            const SizedBox(height: 18),
            Text(
              state.filter == NotificationFilter.all
                  ? 'Nenhuma notificação por enquanto'
                  : 'Nenhuma notificação neste filtro',
              style: GoogleFonts.spaceGrotesk(
                fontSize: 18,
                fontWeight: FontWeight.bold,
                color: Colors.white,
              ),
            ),
            const SizedBox(height: 8),
            Text(
              'Avisos de transferências, pagamentos e eventos de rede aparecerão aqui.',
              textAlign: TextAlign.center,
              style: GoogleFonts.outfit(
                fontSize: 13,
                color: DaiChainColors.mist,
              ),
            ),
            const SizedBox(height: 20),
            ElevatedButton.icon(
              key: const Key('create_test_notification_button'),
              icon: const Icon(Icons.add_alert_rounded, size: 16),
              label: const Text('Gerar Notificação de Teste'),
              style: ElevatedButton.styleFrom(
                backgroundColor: DaiChainColors.gold.withValues(alpha: 0.2),
                foregroundColor: DaiChainColors.gold,
                side: const BorderSide(color: DaiChainColors.gold),
              ),
              onPressed: () {
                notifier.addNotification(
                  AppNotification(
                    id: 'notif-${DateTime.now().millisecondsSinceEpoch}',
                    title: 'Notificação Local de Teste',
                    message:
                        'Esta notificação foi criada no Inbox local para validar a persistência da Sprint 19.',
                    timestamp: DateTime.now(),
                    type: NotificationType.general,
                    actionUrl: '/wallet',
                  ),
                );
              },
            ),
          ],
        ),
      ),
    );
  }

  void _confirmClearAll(BuildContext context, NotificationNotifier notifier) {
    showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: DaiChainColors.slate,
        title: const Text(
          'Limpar Notificações',
          style: TextStyle(color: Colors.white),
        ),
        content: const Text(
          'Deseja excluir todas as notificações do armazenamento local deste navegador?',
          style: TextStyle(color: DaiChainColors.mist),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(),
            child: const Text('Cancelar'),
          ),
          ElevatedButton(
            key: const Key('confirm_clear_notifications_button'),
            style: ElevatedButton.styleFrom(
              backgroundColor: DaiChainColors.danger,
              foregroundColor: Colors.white,
            ),
            onPressed: () {
              Navigator.of(ctx).pop();
              notifier.clearAll();
            },
            child: const Text('Limpar Tudo'),
          ),
        ],
      ),
    );
  }

  IconData _iconForType(NotificationType type) {
    switch (type) {
      case NotificationType.transfer:
        return Icons.swap_horiz_rounded;
      case NotificationType.paymentRequest:
        return Icons.receipt_long_rounded;
      case NotificationType.network:
        return Icons.hub_rounded;
      case NotificationType.security:
        return Icons.security_rounded;
      case NotificationType.general:
        return Icons.notifications_rounded;
    }
  }

  Color _colorForType(NotificationType type) {
    switch (type) {
      case NotificationType.transfer:
        return DaiChainColors.gold;
      case NotificationType.paymentRequest:
        return DaiChainColors.deepTeal;
      case NotificationType.network:
        return Colors.lightBlueAccent;
      case NotificationType.security:
        return Colors.deepPurpleAccent;
      case NotificationType.general:
        return Colors.amber;
    }
  }

  String _formatTimestamp(DateTime dt) {
    final now = DateTime.now();
    final diff = now.difference(dt);

    if (diff.inSeconds < 60) {
      return 'Agora';
    } else if (diff.inMinutes < 60) {
      return 'há ${diff.inMinutes}m';
    } else if (diff.inHours < 24) {
      return 'há ${diff.inHours}h';
    } else if (diff.inDays < 7) {
      return 'há ${diff.inDays}d';
    } else {
      return DateFormat('dd/MM HH:mm').format(dt);
    }
  }
}
