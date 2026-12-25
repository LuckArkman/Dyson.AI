import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../theme/daichain_theme.dart';

class NetworkMismatchBanner extends StatelessWidget {
  const NetworkMismatchBanner({
    super.key,
    required this.expectedChainId,
    required this.detectedChainId,
    this.onDismiss,
    this.onRetry,
  });

  final String expectedChainId;
  final String? detectedChainId;
  final VoidCallback? onDismiss;
  final VoidCallback? onRetry;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      label: 'network_mismatch_banner',
      container: true,
      child: Container(
        width: double.infinity,
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
        decoration: BoxDecoration(
          color: DaiChainColors.danger.withValues(alpha: 0.92),
          border: const Border(
            bottom: BorderSide(
              color: Colors.white24,
              width: 1,
            ),
          ),
        ),
        child: Row(
          children: [
            const Icon(
              Icons.warning_amber_rounded,
              color: Colors.white,
              size: 20,
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Text(
                'Rede incorreta: detectado ${detectedChainId ?? "desconhecido"} — esperado $expectedChainId (Aethos / DAI Chain)',
                style: GoogleFonts.outfit(
                  fontSize: 13,
                  fontWeight: FontWeight.w600,
                  color: Colors.white,
                ),
              ),
            ),
            if (onRetry != null) ...[
              TextButton(
                onPressed: onRetry,
                style: TextButton.styleFrom(
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(horizontal: 8),
                ),
                child: const Text('Reverificar'),
              ),
            ],
            if (onDismiss != null) ...[
              IconButton(
                icon: const Icon(Icons.close, size: 16, color: Colors.white),
                tooltip: 'Dispensar',
                onPressed: onDismiss,
              ),
            ],
          ],
        ),
      ),
    );
  }
}
