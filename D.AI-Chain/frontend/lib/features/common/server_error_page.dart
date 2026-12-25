import 'package:flutter/material.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página 500 para falhas inesperadas de servidor ou infraestrutura (C05 • Sprint 32).
class ServerErrorPage extends StatelessWidget {
  const ServerErrorPage({
    super.key,
    this.errorMessage,
    this.onRetry,
  });

  final String? errorMessage;
  final VoidCallback? onRetry;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: DaiChainColors.slate,
      body: Container(
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: Center(
            child: SingleChildScrollView(
              padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 32),
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 640),
                child: GlassPanel(
                  padding: const EdgeInsets.all(36),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Container(
                        padding: const EdgeInsets.all(20),
                        decoration: BoxDecoration(
                          color: DaiChainColors.danger.withValues(alpha: 0.15),
                          shape: BoxShape.circle,
                          border: Border.all(
                            color: DaiChainColors.danger.withValues(alpha: 0.35),
                            width: 1.5,
                          ),
                        ),
                        child: const Icon(
                          Icons.dns_rounded,
                          color: DaiChainColors.danger,
                          size: 54,
                        ),
                      ),
                      const SizedBox(height: 24),
                      Text(
                        '500',
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 48,
                          fontWeight: FontWeight.w800,
                          color: DaiChainColors.danger,
                          letterSpacing: 2,
                        ),
                      ),
                      const SizedBox(height: 6),
                      Text(
                        'Instabilidade no Servidor',
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 24,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                        textAlign: TextAlign.center,
                      ),
                      const SizedBox(height: 12),
                      Text(
                        'Houve uma falha na comunicação com o nó de liquidação ou os serviços de consenso da rede. Nossa equipe técnica já foi alertada.',
                        style: GoogleFonts.outfit(
                          fontSize: 14,
                          color: DaiChainColors.mist,
                          height: 1.5,
                        ),
                        textAlign: TextAlign.center,
                      ),
                      if (errorMessage != null && errorMessage!.isNotEmpty) ...[
                        const SizedBox(height: 20),
                        Container(
                          padding: const EdgeInsets.all(12),
                          decoration: BoxDecoration(
                            color: DaiChainColors.slate.withValues(alpha: 0.6),
                            borderRadius: BorderRadius.circular(10),
                            border: Border.all(
                              color: DaiChainColors.danger.withValues(alpha: 0.25),
                            ),
                          ),
                          child: Text(
                            errorMessage!,
                            style: GoogleFonts.spaceGrotesk(
                              fontSize: 12,
                              color: DaiChainColors.mist,
                            ),
                            textAlign: TextAlign.center,
                          ),
                        ),
                      ],
                      const SizedBox(height: 32),
                      Row(
                        children: [
                          if (onRetry != null) ...[
                            Expanded(
                              child: OutlinedButton.icon(
                                style: OutlinedButton.styleFrom(
                                  padding: const EdgeInsets.symmetric(vertical: 14),
                                  side: BorderSide(
                                    color: Colors.white.withValues(alpha: 0.2),
                                  ),
                                  shape: RoundedRectangleBorder(
                                    borderRadius: BorderRadius.circular(12),
                                  ),
                                ),
                                icon: const Icon(Icons.refresh_rounded, size: 18, color: Colors.white),
                                label: Text(
                                  'Tentar Novamente',
                                  style: GoogleFonts.spaceGrotesk(
                                    color: Colors.white,
                                    fontWeight: FontWeight.bold,
                                  ),
                                ),
                                onPressed: onRetry,
                              ),
                            ),
                            const SizedBox(width: 14),
                          ],
                          Expanded(
                            child: PrimaryButton(
                              label: 'Voltar ao Início',
                              icon: Icons.home_rounded,
                              onPressed: () => context.go('/'),
                            ),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
