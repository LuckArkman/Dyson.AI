import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../data/repositories/history_repository.dart';
import '../../../data/repositories/wallet_repository.dart';
import '../../../domain/tx/wallet_transaction.dart';
import '../../../ui/components/glass_panel.dart';
import '../../../ui/components/status_chip.dart';
import '../../../ui/theme/daichain_theme.dart';
import '../dashboard_module.dart';

/// Módulo de Transações Recentes da Home (Sprint 17 • D01).
class RecentTxModule implements DashboardModule {
  const RecentTxModule();

  @override
  String get id => 'recent_tx';

  @override
  String get title => 'Transações Recentes';

  @override
  int get priority => 30;

  @override
  DashboardColumn get preferredColumn => DashboardColumn.main;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final historyState = ref.watch(historyStateProvider);
    final walletState = ref.watch(walletStateProvider);
    final currentAddress = walletState.address ?? '';

    // Filtra até as 4 mais recentes
    final recent = historyState.transactions.take(4).toList();

    return GlassPanel(
      key: const ValueKey('recent_tx_card'),
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Flexible(
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    const Icon(
                      Icons.schedule_rounded,
                      color: DaiChainColors.gold,
                      size: 20,
                    ),
                    const SizedBox(width: 8),
                    Flexible(
                      child: Text(
                        'Atividades Recentes',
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
              ),
              const SizedBox(width: 8),
              TextButton(
                key: const ValueKey('recent_tx_view_all_button'),
                style: TextButton.styleFrom(
                  foregroundColor: DaiChainColors.gold,
                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                ),
                onPressed: () => context.go('/wallet/history'),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(
                      'Ver todas',
                      style: GoogleFonts.outfit(
                        fontSize: 13,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    const SizedBox(width: 4),
                    const Icon(Icons.arrow_forward_ios_rounded, size: 12),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          if (historyState.isLoading)
            const Center(
              child: Padding(
                padding: EdgeInsets.symmetric(vertical: 24),
                child: CircularProgressIndicator(color: DaiChainColors.gold),
              ),
            )
          else if (recent.isEmpty)
            _buildEmptyState(context)
          else
            ListView.separated(
              shrinkWrap: true,
              physics: const NeverScrollableScrollPhysics(),
              itemCount: recent.length,
              separatorBuilder: (context, index) => Divider(
                color: Colors.white.withValues(alpha: 0.06),
                height: 16,
              ),
              itemBuilder: (context, index) {
                final tx = recent[index];
                return _buildTransactionTile(context, tx, currentAddress);
              },
            ),
        ],
      ),
    );
  }

  Widget _buildEmptyState(BuildContext context) {
    return Container(
      key: const ValueKey('recent_tx_empty_state'),
      padding: const EdgeInsets.symmetric(vertical: 20, horizontal: 16),
      decoration: BoxDecoration(
        color: DaiChainColors.slate.withValues(alpha: 0.4),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: Colors.white.withValues(alpha: 0.06)),
      ),
      child: Column(
        children: [
          const Icon(
            Icons.receipt_long_outlined,
            color: DaiChainColors.mist,
            size: 32,
          ),
          const SizedBox(height: 8),
          Text(
            'Nenhuma transação recente registrada',
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.w500,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 4),
          Text(
            'Envie ou receba tokens DTC na rede para ver seu histórico aqui.',
            textAlign: TextAlign.center,
            style: GoogleFonts.outfit(
              fontSize: 12,
              color: DaiChainColors.mist,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildTransactionTile(
    BuildContext context,
    WalletTransaction tx,
    String currentAddress,
  ) {
    final isIncoming = tx.isIncoming;
    final amountColor = isIncoming ? DaiChainColors.success : DaiChainColors.goldSoft;
    final iconColor = isIncoming ? DaiChainColors.success : DaiChainColors.warning;

    return InkWell(
      onTap: () => context.push('/wallet/history/${tx.id}'),
      borderRadius: BorderRadius.circular(8),
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 6, horizontal: 4),
        child: Row(
          children: [
            Container(
              padding: const EdgeInsets.all(8),
              decoration: BoxDecoration(
                color: iconColor.withValues(alpha: 0.12),
                shape: BoxShape.circle,
              ),
              child: Icon(
                isIncoming ? Icons.arrow_downward_rounded : Icons.arrow_upward_rounded,
                color: iconColor,
                size: 16,
              ),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    isIncoming ? 'Recebido de' : 'Enviado para',
                    style: GoogleFonts.outfit(
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                      color: Colors.white,
                    ),
                  ),
                  Text(
                    isIncoming ? tx.truncatedFrom : tx.truncatedTo,
                    style: GoogleFonts.sourceCodePro(
                      fontSize: 11,
                      color: DaiChainColors.mist,
                    ),
                  ),
                ],
              ),
            ),
            Column(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                Text(
                  tx.amountDisplay,
                  style: GoogleFonts.outfit(
                    fontSize: 13,
                    fontWeight: FontWeight.bold,
                    color: amountColor,
                  ),
                ),
                const SizedBox(height: 4),
                StatusChip(status: tx.status, compact: true),
              ],
            ),
          ],
        ),
      ),
    );
  }
}
