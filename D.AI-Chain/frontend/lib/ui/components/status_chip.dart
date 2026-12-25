import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../domain/tx/transaction_status.dart';

/// Chip visual representativo do status da transação (Sprint 15 • W08/W09).
/// Exibe ícone semântico, cor temática e rótulo legível em pt-BR.
class StatusChip extends StatelessWidget {
  const StatusChip({
    super.key,
    required this.status,
    this.compact = false,
  });

  final TransactionStatus status;
  final bool compact;

  @override
  Widget build(BuildContext context) {
    final color = status.color;

    return Container(
      key: ValueKey('tx_status_chip_${status.name}'),
      padding: EdgeInsets.symmetric(
        horizontal: compact ? 8 : 12,
        vertical: compact ? 3 : 5,
      ),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.12),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(
          color: color.withValues(alpha: 0.35),
          width: 1,
        ),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.center,
        children: [
          Icon(
            status.icon,
            size: compact ? 12 : 14,
            color: color,
          ),
          const SizedBox(width: 5),
          Text(
            status.label,
            style: GoogleFonts.outfit(
              fontSize: compact ? 11 : 12,
              fontWeight: FontWeight.w600,
              color: color,
              letterSpacing: 0.2,
            ),
          ),
        ],
      ),
    );
  }
}
