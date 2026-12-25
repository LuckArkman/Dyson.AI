import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../theme/daichain_theme.dart';

/// Badge visual indicativo de simulação laboratorial / mock (D04 • Sprint 20).
/// CRITÉRIO DE ACEITAÇÃO: Nunca omitir aviso mock nos widgets de mercado e velas.
class LabMockBadge extends StatelessWidget {
  const LabMockBadge({
    super.key,
    this.isCompact = false,
    this.customText,
  });

  final bool isCompact;
  final String? customText;

  @override
  Widget build(BuildContext context) {
    final text = customText ??
        (isCompact ? 'Lab / Mock' : 'Simulação Lab • Cotação Mock');

    return Tooltip(
      message:
          'Cotações e velas geradas em ambiente de teste/laboratório (random walk).\n'
          'A DAI Chain ainda não possui AMM descentralizado em produção.',
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: BoxDecoration(
        color: DaiChainColors.slate,
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: DaiChainColors.gold.withValues(alpha: 0.5)),
        boxShadow: [
          BoxShadow(
            color: Colors.black.withValues(alpha: 0.5),
            blurRadius: 10,
          ),
        ],
      ),
      textStyle: GoogleFonts.outfit(
        fontSize: 12,
        color: Colors.white,
      ),
      child: Semantics(
        label: 'lab_mock_badge',
        container: true,
        child: Container(
          padding: EdgeInsets.symmetric(
            horizontal: isCompact ? 6 : 10,
            vertical: isCompact ? 3 : 5,
          ),
          decoration: BoxDecoration(
            color: Colors.amber.shade900.withValues(alpha: 0.25),
            borderRadius: BorderRadius.circular(6),
            border: Border.all(
              color: Colors.amber.shade600.withValues(alpha: 0.6),
              width: 1,
            ),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(
                Icons.science_outlined,
                size: isCompact ? 12 : 14,
                color: Colors.amber.shade300,
              ),
              const SizedBox(width: 5),
              Text(
                text,
                style: GoogleFonts.spaceGrotesk(
                  fontSize: isCompact ? 10 : 11,
                  fontWeight: FontWeight.bold,
                  letterSpacing: 0.4,
                  color: Colors.amber.shade200,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
