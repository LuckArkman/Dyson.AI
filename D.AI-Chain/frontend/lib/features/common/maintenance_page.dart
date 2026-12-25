import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../core/config/maintenance_mode.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/theme/daichain_theme.dart';

/// Tela de Modo Manutenção Institucional (C05 • Sprint 32).
class MaintenancePage extends ConsumerWidget {
  const MaintenancePage({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final state = ref.watch(maintenanceModeProvider);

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
                      // Ícone de Manutenção / Chave
                      Container(
                        padding: const EdgeInsets.all(22),
                        decoration: BoxDecoration(
                          color: DaiChainColors.warning.withValues(alpha: 0.15),
                          shape: BoxShape.circle,
                          border: Border.all(
                            color: DaiChainColors.warning.withValues(alpha: 0.35),
                            width: 1.5,
                          ),
                        ),
                        child: const Icon(
                          Icons.engineering_rounded,
                          color: DaiChainColors.warning,
                          size: 54,
                        ),
                      ),
                      const SizedBox(height: 24),

                      // Título
                      Text(
                        state.title,
                        key: const Key('maintenance_title_text'),
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 24,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                        textAlign: TextAlign.center,
                      ),
                      const SizedBox(height: 14),

                      // Mensagem
                      Text(
                        state.message,
                        key: const Key('maintenance_message_text'),
                        style: GoogleFonts.outfit(
                          fontSize: 14,
                          color: DaiChainColors.mist,
                          height: 1.5,
                        ),
                        textAlign: TextAlign.center,
                      ),
                      const SizedBox(height: 24),

                      // Previsão de Retorno
                      Container(
                        padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 12),
                        decoration: BoxDecoration(
                          color: DaiChainColors.slate.withValues(alpha: 0.6),
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(color: DaiChainColors.warning.withValues(alpha: 0.3)),
                        ),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            const Icon(
                              Icons.access_time_rounded,
                              size: 18,
                              color: DaiChainColors.warning,
                            ),
                            const SizedBox(width: 8),
                            Text(
                              state.estimatedReturn,
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 13,
                                fontWeight: FontWeight.w600,
                                color: DaiChainColors.goldSoft,
                              ),
                            ),
                          ],
                        ),
                      ),
                      const SizedBox(height: 28),

                      // Canal de Suporte
                      Row(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          const Icon(Icons.email_outlined, size: 16, color: DaiChainColors.mist),
                          const SizedBox(width: 6),
                          Text(
                            'Dúvidas urgentes: ${state.supportContact}',
                            style: GoogleFonts.outfit(
                              fontSize: 13,
                              color: DaiChainColors.mist,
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
