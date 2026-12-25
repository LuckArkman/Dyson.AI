import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../core/errors/trade_error_mapper.dart';
import '../../../ui/components/glass_panel.dart';
import '../../../ui/theme/daichain_theme.dart';

/// Card moderno de tratamento de exceção de negociação (Sprint 25 • T07+).
/// Exibe severidade semântica, código de erro, mensagem amigável, sugestão de ação e botões contextuais.
class TradeErrorCard extends StatelessWidget {
  const TradeErrorCard({
    super.key,
    required this.error,
    this.onRetry,
    this.onRecalculate,
    this.onBack,
    this.isBuy = true,
    this.customTitle,
    this.cardKey,
    this.messageKey,
    this.backButtonKey,
    this.primaryButtonKey,
  });

  final TradeErrorInfo error;
  final VoidCallback? onRetry;
  final VoidCallback? onRecalculate;
  final VoidCallback? onBack;
  final bool isBuy;
  final String? customTitle;
  final Key? cardKey;
  final Key? messageKey;
  final Key? backButtonKey;
  final Key? primaryButtonKey;

  @override
  Widget build(BuildContext context) {
    final effectiveCardKey = cardKey ?? const Key('trade_error_card');
    final effectiveMessageKey = messageKey ?? const Key('trade_error_message');
    final effectiveBackButtonKey = backButtonKey ?? const Key('trade_error_back_button');
    final effectivePrimaryButtonKey = primaryButtonKey ?? const Key('trade_error_primary_button');

    final accentColor = error.isWarning
        ? Colors.orangeAccent
        : error.isInfo
            ? DaiChainColors.gold
            : DaiChainColors.danger;

    final icon = error.isWarning
        ? Icons.warning_amber_rounded
        : error.isInfo
            ? Icons.info_outline_rounded
            : Icons.error_outline_rounded;

    return GlassPanel(
      key: effectiveCardKey,
      padding: const EdgeInsets.all(28),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          // Ícone de Severidade
          Center(
            child: Container(
              width: 64,
              height: 64,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: accentColor.withValues(alpha: 0.15),
                border: Border.all(color: accentColor, width: 2),
              ),
              child: Icon(icon, size: 34, color: accentColor),
            ),
          ),
          const SizedBox(height: 16),

          // Badge do Código de Erro
          Center(
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
              decoration: BoxDecoration(
                color: Colors.white.withValues(alpha: 0.05),
                borderRadius: BorderRadius.circular(6),
                border: Border.all(color: Colors.white12),
              ),
              child: Text(
                '[${error.codeString.toUpperCase()}]',
                key: const Key('trade_error_code_badge'),
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 11,
                  fontWeight: FontWeight.bold,
                  letterSpacing: 1.1,
                  color: accentColor,
                ),
              ),
            ),
          ),
          const SizedBox(height: 12),

          // Título Geral da Operação
          Text(
            isBuy ? 'Falha na Execução da Compra' : 'Falha na Execução da Venda',
            textAlign: TextAlign.center,
            style: GoogleFonts.spaceGrotesk(
              fontSize: 20,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 6),

          // Título Semântico do Erro Mapeado
          Text(
            customTitle ?? error.title,
            key: const Key('trade_error_title'),
            textAlign: TextAlign.center,
            style: GoogleFonts.outfit(
              fontSize: 14,
              fontWeight: FontWeight.w600,
              color: accentColor,
            ),
          ),
          const SizedBox(height: 8),

          // Mensagem Explicativa em Linguagem Natural
          Text(
            error.userMessage,
            key: effectiveMessageKey,
            textAlign: TextAlign.center,
            style: GoogleFonts.outfit(
              fontSize: 14,
              color: Colors.white70,
              height: 1.4,
            ),
          ),
          const SizedBox(height: 20),

          // Caixa de Ação Sugerida
          Container(
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: DaiChainColors.slate.withValues(alpha: 0.5),
              borderRadius: BorderRadius.circular(10),
              border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
            ),
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Icon(
                  Icons.lightbulb_outline_rounded,
                  size: 18,
                  color: DaiChainColors.gold,
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'O que você pode fazer:',
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 12,
                          fontWeight: FontWeight.bold,
                          color: DaiChainColors.gold,
                        ),
                      ),
                      const SizedBox(height: 2),
                      Text(
                        error.suggestedAction,
                        key: const Key('trade_error_suggestion'),
                        style: GoogleFonts.outfit(
                          fontSize: 12,
                          color: DaiChainColors.mist,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 24),

          // Botões de Ação
          Row(
            children: [
              if (onBack != null)
                Expanded(
                  child: OutlinedButton(
                    key: effectiveBackButtonKey,
                    onPressed: onBack,
                    style: OutlinedButton.styleFrom(
                      foregroundColor: Colors.white,
                      side: const BorderSide(color: Colors.white24),
                      padding: const EdgeInsets.symmetric(vertical: 16),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    child: Text(
                      'Tentar Novamente',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 14,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                ),
              if (onBack != null && (onRetry != null || onRecalculate != null))
                const SizedBox(width: 12),
              if (onRecalculate != null &&
                  error.code == TradeErrorCode.quoteExpired)
                Expanded(
                  flex: onBack != null ? 2 : 1,
                  child: ElevatedButton(
                    key: const Key('trade_error_recalculate_button'),
                    onPressed: onRecalculate,
                    style: ElevatedButton.styleFrom(
                      backgroundColor: DaiChainColors.gold,
                      foregroundColor: Colors.black,
                      padding: const EdgeInsets.symmetric(vertical: 16),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    child: Text(
                      error.retryActionLabel ?? 'Atualizar Cotação',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 15,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  ),
                )
              else if (onRetry != null && error.isRetryable)
                Expanded(
                  flex: onBack != null ? 2 : 1,
                  child: ElevatedButton(
                    key: effectivePrimaryButtonKey,
                    onPressed: onRetry,
                    style: ElevatedButton.styleFrom(
                      backgroundColor:
                          isBuy ? DaiChainColors.gold : Colors.orangeAccent,
                      foregroundColor: Colors.black,
                      padding: const EdgeInsets.symmetric(vertical: 16),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    child: Text(
                      error.retryActionLabel ?? 'Tentar Novamente',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 15,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  ),
                ),
            ],
          ),
        ],
      ),
    );
  }
}
