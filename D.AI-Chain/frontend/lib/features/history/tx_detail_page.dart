import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../data/repositories/history_repository.dart';
import '../../domain/tx/wallet_transaction.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/components/status_chip.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página de Detalhe de Transação (W09 • Sprint 15).
/// Exibe ID, status, valor, hashes, de/para, notas e link para Block Explorer.
class TxDetailPage extends ConsumerWidget {
  const TxDetailPage({super.key, required this.txId});

  final String txId;

  void _copyToClipboard(BuildContext context, String text, {String message = 'Copiado para a área de transferência!'}) {
    Clipboard.setData(ClipboardData(text: text));
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Row(
          children: [
            const Icon(Icons.check_circle_rounded, color: DaiChainColors.success, size: 20),
            const SizedBox(width: 10),
            Expanded(
              child: Text(
                message,
                style: GoogleFonts.outfit(color: Colors.white),
              ),
            ),
          ],
        ),
        backgroundColor: DaiChainColors.slateMid,
        duration: const Duration(seconds: 2),
      ),
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final historyState = ref.watch(historyStateProvider);

    // Tenta encontrar a transação na lista do histórico ou usa o selectedTx
    WalletTransaction? tx;
    if (historyState.selectedTx != null && historyState.selectedTx!.id == txId) {
      tx = historyState.selectedTx;
    } else {
      final matches = historyState.transactions.where(
        (t) => t.id == txId || t.txHash == txId,
      );
      if (matches.isNotEmpty) {
        tx = matches.first;
      }
    }

    return SingleChildScrollView(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 32),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 680),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Barra de navegação superior
              Row(
                children: [
                  IconButton(
                    key: const Key('tx_detail_back_button'),
                    icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                    tooltip: 'Voltar ao Histórico',
                    onPressed: () => context.go('/wallet/history'),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    'Detalhes da Transação',
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 22,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 24),

              if (tx == null) ...[
                // Transação não encontrada no cache
                GlassPanel(
                  padding: const EdgeInsets.all(32),
                  child: Column(
                    children: [
                      const Icon(Icons.search_off_rounded, size: 48, color: DaiChainColors.mist),
                      const SizedBox(height: 12),
                      Text(
                        'Transação não encontrada',
                        style: GoogleFonts.spaceGrotesk(fontSize: 18, color: Colors.white, fontWeight: FontWeight.bold),
                      ),
                      const SizedBox(height: 6),
                      Text(
                        'Identificador: $txId',
                        style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
                      ),
                      const SizedBox(height: 20),
                      PrimaryButton(
                        label: 'Voltar ao Histórico',
                        icon: Icons.history_rounded,
                        onPressed: () => context.go('/wallet/history'),
                      ),
                    ],
                  ),
                ),
              ] else ...[
                GlassPanel(
                  padding: const EdgeInsets.all(28),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      // Cabeçalho com Valor Destacado e StatusChip
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                tx.isIncoming ? 'VALOR RECEBIDO' : 'VALOR ENVIADO',
                                style: GoogleFonts.outfit(
                                  fontSize: 12,
                                  fontWeight: FontWeight.bold,
                                  color: DaiChainColors.mist,
                                  letterSpacing: 0.5,
                                ),
                              ),
                              const SizedBox(height: 6),
                              Text(
                                tx.amountDisplay,
                                key: const Key('tx_detail_amount_text'),
                                style: GoogleFonts.spaceGrotesk(
                                  fontSize: 32,
                                  fontWeight: FontWeight.bold,
                                  color: tx.isIncoming ? DaiChainColors.success : Colors.white,
                                ),
                              ),
                            ],
                          ),
                          StatusChip(status: tx.status),
                        ],
                      ),
                      const SizedBox(height: 24),
                      const Divider(color: DaiChainColors.glassBorder),
                      const SizedBox(height: 16),

                      // Tabela de Detalhes
                      _DetailRow(
                        label: 'ID Interno',
                        value: tx.id,
                        valueKey: const Key('tx_detail_id_text'),
                      ),
                      const SizedBox(height: 14),

                      _DetailRow(
                        label: 'Hash da Transação (txHash)',
                        value: tx.txHash,
                        valueKey: const Key('tx_detail_hash_text'),
                        isMonospace: true,
                        onCopy: () => _copyToClipboard(context, tx!.txHash, message: 'Hash copiado!'),
                        copyKey: const Key('tx_detail_copy_hash_button'),
                      ),
                      const SizedBox(height: 14),

                      _DetailRow(
                        label: 'Origem (De)',
                        value: tx.fromAddress,
                        valueKey: const Key('tx_detail_from_text'),
                        isMonospace: true,
                        onCopy: () => _copyToClipboard(context, tx!.fromAddress, message: 'Endereço copiado!'),
                      ),
                      const SizedBox(height: 14),

                      _DetailRow(
                        label: 'Destino (Para)',
                        value: tx.toAddress,
                        valueKey: const Key('tx_detail_to_text'),
                        isMonospace: true,
                        onCopy: () => _copyToClipboard(context, tx!.toAddress, message: 'Endereço copiado!'),
                      ),
                      const SizedBox(height: 14),

                      _DetailRow(
                        label: 'Data e Hora',
                        value: tx.formattedDate,
                        valueKey: const Key('tx_detail_date_text'),
                      ),
                      const SizedBox(height: 14),

                      _DetailRow(
                        label: 'Rede',
                        value: 'DAI Chain (Chain ID: 0xAE7)',
                      ),

                      if (tx.notes != null && tx.notes!.isNotEmpty) ...[
                        const SizedBox(height: 14),
                        _DetailRow(
                          label: 'Nota / Memo',
                          value: tx.notes!,
                          valueKey: const Key('tx_detail_notes_text'),
                        ),
                      ],
                      const SizedBox(height: 28),

                      // Link para Block Explorer Placeholder (W08/W09)
                      Container(
                        padding: const EdgeInsets.all(16),
                        decoration: BoxDecoration(
                          color: DaiChainColors.slate.withValues(alpha: 0.4),
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(color: DaiChainColors.goldSoft.withValues(alpha: 0.25)),
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                const Icon(Icons.travel_explore_rounded, color: DaiChainColors.goldSoft, size: 20),
                                const SizedBox(width: 8),
                                Text(
                                  'Verificação On-Chain (Block Explorer)',
                                  style: GoogleFonts.spaceGrotesk(
                                    fontSize: 14,
                                    fontWeight: FontWeight.bold,
                                    color: Colors.white,
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 6),
                            SelectableText(
                              tx.explorerUrl,
                              key: const Key('tx_detail_explorer_url_text'),
                              style: const TextStyle(
                                fontFamily: 'monospace',
                                fontSize: 12,
                                color: DaiChainColors.goldSoft,
                              ),
                            ),
                            const SizedBox(height: 12),
                            OutlinedButton.icon(
                              key: const Key('tx_detail_explorer_button'),
                              style: OutlinedButton.styleFrom(
                                padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                                side: const BorderSide(color: DaiChainColors.goldSoft),
                                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
                              ),
                              icon: const Icon(Icons.open_in_new_rounded, size: 16, color: DaiChainColors.goldSoft),
                              label: Text(
                                'Abrir no DAI Explorer',
                                style: GoogleFonts.outfit(
                                  color: DaiChainColors.goldSoft,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                              onPressed: () {
                                _copyToClipboard(
                                  context,
                                  tx!.explorerUrl,
                                  message: 'Link do Explorer copiado para a área de transferência!',
                                );
                              },
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

class _DetailRow extends StatelessWidget {
  const _DetailRow({
    required this.label,
    required this.value,
    this.valueKey,
    this.copyKey,
    this.isMonospace = false,
    this.onCopy,
  });

  final String label;
  final String value;
  final Key? valueKey;
  final Key? copyKey;
  final bool isMonospace;
  final VoidCallback? onCopy;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          label,
          style: GoogleFonts.outfit(
            fontSize: 12,
            fontWeight: FontWeight.w600,
            color: DaiChainColors.mist,
          ),
        ),
        const SizedBox(height: 4),
        Row(
          children: [
            Expanded(
              child: SelectableText(
                value,
                key: valueKey,
                style: isMonospace
                    ? const TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 13,
                        color: Colors.white,
                      )
                    : GoogleFonts.spaceGrotesk(
                        fontSize: 14,
                        fontWeight: FontWeight.w500,
                        color: Colors.white,
                      ),
              ),
            ),
            if (onCopy != null) ...[
              const SizedBox(width: 8),
              IconButton(
                key: copyKey,
                icon: const Icon(Icons.copy_rounded, size: 16, color: DaiChainColors.goldSoft),
                tooltip: 'Copiar',
                onPressed: onCopy,
              ),
            ],
          ],
        ),
      ],
    );
  }
}
