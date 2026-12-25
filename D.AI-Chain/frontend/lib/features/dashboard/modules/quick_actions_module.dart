import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../ui/components/glass_panel.dart';
import '../../../ui/theme/daichain_theme.dart';
import '../dashboard_module.dart';

/// Módulo de Ações Rápidas da Home (Sprint 17 • D01).
class QuickActionsModule implements DashboardModule {
  const QuickActionsModule();

  @override
  String get id => 'quick_actions';

  @override
  String get title => 'Ações Rápidas';

  @override
  int get priority => 20;

  @override
  DashboardColumn get preferredColumn => DashboardColumn.main;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    return GlassPanel(
      key: const ValueKey('quick_actions_card'),
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 18),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceAround,
        children: [
          Expanded(
            child: _ActionButton(
              key: const ValueKey('quick_action_send'),
              label: 'Enviar',
              icon: Icons.arrow_upward_rounded,
              color: DaiChainColors.gold,
              onTap: () => context.go('/wallet/send'),
            ),
          ),
          Expanded(
            child: _ActionButton(
              key: const ValueKey('quick_action_receive'),
              label: 'Receber',
              icon: Icons.arrow_downward_rounded,
              color: DaiChainColors.goldSoft,
              onTap: () => context.go('/wallet/receive'),
            ),
          ),
          Expanded(
            child: _ActionButton(
              key: const ValueKey('quick_action_payments'),
              label: 'Cobranças',
              icon: Icons.receipt_long_rounded,
              color: DaiChainColors.success,
              onTap: () => context.go('/wallet/payments'),
            ),
          ),
          Expanded(
            child: _ActionButton(
              key: const ValueKey('quick_action_history'),
              label: 'Histórico',
              icon: Icons.history_rounded,
              color: Colors.white,
              onTap: () => context.go('/wallet/history'),
            ),
          ),
        ],
      ),
    );
  }
}

class _ActionButton extends StatelessWidget {
  const _ActionButton({
    super.key,
    required this.label,
    required this.icon,
    required this.color,
    required this.onTap,
  });

  final String label;
  final IconData icon;
  final Color color;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(16),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 8),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              width: 48,
              height: 48,
              decoration: BoxDecoration(
                color: color.withValues(alpha: 0.14),
                shape: BoxShape.circle,
                border: Border.all(
                  color: color.withValues(alpha: 0.35),
                  width: 1.5,
                ),
              ),
              child: Icon(icon, color: color, size: 22),
            ),
            const SizedBox(height: 8),
            Text(
              label,
              style: GoogleFonts.outfit(
                fontSize: 12,
                fontWeight: FontWeight.w600,
                color: Colors.white,
                letterSpacing: 0.2,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
