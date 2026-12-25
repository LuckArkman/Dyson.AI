import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../data/repositories/history_repository.dart';
import '../../domain/tx/wallet_transaction.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/status_chip.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página de Histórico de Transações (W08 • Sprint 15).
/// Exibe lista densa e responsiva com filtros, StatusChip e atalho para detalhes.
class HistoryPage extends ConsumerWidget {
  const HistoryPage({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final historyState = ref.watch(historyStateProvider);
    final notifier = ref.read(historyStateProvider.notifier);

    return SingleChildScrollView(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 32),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 880),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Barra Superior: Título + Botão Voltar + Refresh
              Row(
                children: [
                  IconButton(
                    key: const Key('history_back_button'),
                    icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                    tooltip: 'Voltar para a Carteira',
                    onPressed: () => context.go('/wallet'),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'Histórico de Transações',
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 22,
                            fontWeight: FontWeight.bold,
                            color: Colors.white,
                          ),
                        ),
                        const SizedBox(height: 2),
                        Text(
                          'Registro auditável de transferências liquidadas na DAI Chain (0xAE7)',
                          style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
                        ),
                      ],
                    ),
                  ),
                  IconButton(
                    key: const Key('history_refresh_button'),
                    icon: historyState.isLoading
                        ? const SizedBox(
                            width: 18,
                            height: 18,
                            child: CircularProgressIndicator(
                              strokeWidth: 2,
                              color: DaiChainColors.goldSoft,
                            ),
                          )
                        : const Icon(Icons.refresh_rounded, color: DaiChainColors.goldSoft),
                    tooltip: 'Atualizar Histórico',
                    onPressed: historyState.isLoading ? null : () => notifier.refresh(),
                  ),
                ],
              ),
              const SizedBox(height: 20),

              // Barra de Filtros Rápidos (Todas, Recebidas, Enviadas)
              SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                child: Row(
                  children: [
                    _FilterChip(
                      label: 'Todas as Transações',
                      isSelected: historyState.filter == HistoryFilter.all,
                      onSelected: () => notifier.setFilter(HistoryFilter.all),
                    ),
                    const SizedBox(width: 8),
                    _FilterChip(
                      label: 'Recebidas',
                      icon: Icons.arrow_downward_rounded,
                      iconColor: DaiChainColors.success,
                      isSelected: historyState.filter == HistoryFilter.incoming,
                      onSelected: () => notifier.setFilter(HistoryFilter.incoming),
                    ),
                    const SizedBox(width: 8),
                    _FilterChip(
                      label: 'Enviadas',
                      icon: Icons.arrow_upward_rounded,
                      iconColor: DaiChainColors.warning,
                      isSelected: historyState.filter == HistoryFilter.outgoing,
                      onSelected: () => notifier.setFilter(HistoryFilter.outgoing),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 20),

              // Banner de Erro, se houver
              if (historyState.errorMessage != null) ...[
                Container(
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: DaiChainColors.danger.withValues(alpha: 0.15),
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(color: DaiChainColors.danger.withValues(alpha: 0.4)),
                  ),
                  child: Row(
                    children: [
                      const Icon(Icons.error_outline_rounded, color: DaiChainColors.danger),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Text(
                          historyState.errorMessage!,
                          style: GoogleFonts.outfit(color: Colors.white, fontSize: 13),
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 16),
              ],

              // Estado: Carregamento Inicial
              if (historyState.isLoading && historyState.transactions.isEmpty) ...[
                const Center(
                  child: Padding(
                    padding: EdgeInsets.all(48),
                    child: CircularProgressIndicator(color: DaiChainColors.goldSoft),
                  ),
                ),
              ] else if (historyState.isEmpty) ...[
                // Estado: Lista Vazia
                Container(
                  padding: const EdgeInsets.all(40),
                  decoration: BoxDecoration(
                    color: DaiChainColors.slate.withValues(alpha: 0.4),
                    borderRadius: BorderRadius.circular(16),
                    border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
                  ),
                  child: Column(
                    children: [
                      const Icon(
                        Icons.receipt_long_outlined,
                        size: 48,
                        color: DaiChainColors.mist,
                      ),
                      const SizedBox(height: 12),
                      Text(
                        'Nenhuma transação encontrada',
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 18,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                      ),
                      const SizedBox(height: 6),
                      Text(
                        'As transferências enviadas ou recebidas por esta carteira aparecerão aqui.',
                        textAlign: TextAlign.center,
                        style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
                      ),
                    ],
                  ),
                ),
              ] else ...[
                // Lista Densa de Transações
                ListView.separated(
                  shrinkWrap: true,
                  physics: const NeverScrollableScrollPhysics(),
                  itemCount: historyState.filteredTransactions.length,
                  separatorBuilder: (_, _) => const SizedBox(height: 10),
                  itemBuilder: (context, index) {
                    final tx = historyState.filteredTransactions[index];
                    return _TransactionListTile(
                      tx: tx,
                      onTap: () {
                        notifier.selectTransaction(tx);
                        context.go('/wallet/history/${tx.id}');
                      },
                    );
                  },
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

class _FilterChip extends StatelessWidget {
  const _FilterChip({
    required this.label,
    required this.isSelected,
    required this.onSelected,
    this.icon,
    this.iconColor,
  });

  final String label;
  final bool isSelected;
  final VoidCallback onSelected;
  final IconData? icon;
  final Color? iconColor;

  @override
  Widget build(BuildContext context) {
    return ChoiceChip(
      selected: isSelected,
      onSelected: (_) => onSelected(),
      selectedColor: DaiChainColors.gold.withValues(alpha: 0.25),
      backgroundColor: DaiChainColors.slate.withValues(alpha: 0.5),
      side: BorderSide(
        color: isSelected ? DaiChainColors.goldSoft : Colors.white.withValues(alpha: 0.1),
      ),
      avatar: icon != null
          ? Icon(
              icon,
              size: 16,
              color: isSelected ? DaiChainColors.goldSoft : (iconColor ?? Colors.white),
            )
          : null,
      label: Text(
        label,
        style: GoogleFonts.spaceGrotesk(
          fontSize: 13,
          fontWeight: isSelected ? FontWeight.bold : FontWeight.normal,
          color: isSelected ? DaiChainColors.goldSoft : Colors.white,
        ),
      ),
    );
  }
}

/// Item de lista denso e responsivo de transação
class _TransactionListTile extends StatelessWidget {
  const _TransactionListTile({
    required this.tx,
    required this.onTap,
  });

  final WalletTransaction tx;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final (iconColor, iconBg) = tx.isIncoming
        ? (DaiChainColors.success, DaiChainColors.success.withValues(alpha: 0.15))
        : (DaiChainColors.warning, DaiChainColors.warning.withValues(alpha: 0.15));

    final counterparty = tx.isIncoming ? tx.truncatedFrom : tx.truncatedTo;
    final directionLabel = tx.isIncoming ? 'De: $counterparty' : 'Para: $counterparty';

    return GlassPanel(
      key: ValueKey('history_item_${tx.id}'),
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(12),
        child: Row(
          children: [
            // Ícone Direcional
            Container(
              padding: const EdgeInsets.all(10),
              decoration: BoxDecoration(
                color: iconBg,
                shape: BoxShape.circle,
                border: Border.all(color: iconColor.withValues(alpha: 0.3)),
              ),
              child: Icon(
                tx.isIncoming ? Icons.arrow_downward_rounded : Icons.arrow_upward_rounded,
                color: iconColor,
                size: 20,
              ),
            ),
            const SizedBox(width: 14),

            // Informações Centrais (Destinatário/Origem + Data)
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Text(
                        tx.isIncoming ? 'Recebido' : 'Enviado',
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 15,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                      ),
                      const SizedBox(width: 8),
                      StatusChip(status: tx.status, compact: true),
                    ],
                  ),
                  const SizedBox(height: 3),
                  Text(
                    '$directionLabel • ${tx.formattedDate}',
                    style: GoogleFonts.outfit(
                      fontSize: 12,
                      color: DaiChainColors.mist,
                    ),
                  ),
                ],
              ),
            ),

            // Valor Formatado + Seta
            Column(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                Text(
                  tx.amountDisplay,
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 15,
                    fontWeight: FontWeight.bold,
                    color: tx.isIncoming ? DaiChainColors.success : Colors.white,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  tx.truncatedHash,
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 11,
                    color: DaiChainColors.mist,
                  ),
                ),
              ],
            ),
            const SizedBox(width: 8),
            const Icon(
              Icons.chevron_right_rounded,
              color: DaiChainColors.mist,
              size: 20,
            ),
          ],
        ),
      ),
    );
  }
}
