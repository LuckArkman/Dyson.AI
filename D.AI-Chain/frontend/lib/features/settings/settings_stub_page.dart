import 'package:flutter/material.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';

class SettingsStubPage extends StatelessWidget {
  const SettingsStubPage({super.key});

  @override
  Widget build(BuildContext context) {
    return SingleChildScrollView(
      padding: const EdgeInsets.all(24),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 960),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                'Configurações',
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 32,
                  fontWeight: FontWeight.w700,
                  color: Colors.white,
                ),
              ),
              const SizedBox(height: 8),
              Text(
                'Preferências de rede, tema e idioma (Sprint 31).',
                style: GoogleFonts.outfit(
                  fontSize: 15,
                  color: DaiChainColors.mist,
                ),
              ),
              const SizedBox(height: 24),
              GlassPanel(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        const Icon(
                          Icons.security_rounded,
                          color: DaiChainColors.goldSoft,
                          size: 22,
                        ),
                        const SizedBox(width: 10),
                        Text(
                          'Segurança e Segundo Fator (MFA / 2FA)',
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 18,
                            fontWeight: FontWeight.w600,
                            color: DaiChainColors.goldSoft,
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 8),
                    Text(
                      'Verifique o status da autenticação multifator para sua conta de acesso do Orquestrador.',
                      style: GoogleFonts.outfit(
                        fontSize: 14,
                        color: DaiChainColors.mist,
                      ),
                    ),
                    const SizedBox(height: 16),
                    PrimaryButton(
                      key: const Key('settings_mfa_button'),
                      label: 'Gerenciar Autenticação em Dois Fatores',
                      expanded: false,
                      icon: Icons.shield_outlined,
                      onPressed: () => context.go('/auth/mfa'),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 24),
              GlassPanel(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Laboratório de Componentes (Design System Story)',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 18,
                        fontWeight: FontWeight.w600,
                        color: DaiChainColors.goldSoft,
                      ),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      'Visualize a galeria completa dos componentes atômicos construídos na Sprint 02.',
                      style: GoogleFonts.outfit(
                        fontSize: 14,
                        color: DaiChainColors.mist,
                      ),
                    ),
                    const SizedBox(height: 16),
                    PrimaryButton(
                      label: 'Abrir Showroom do Design System',
                      expanded: false,
                      icon: Icons.palette_outlined,
                      onPressed: () => context.go('/design-system'),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
