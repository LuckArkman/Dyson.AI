import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../ui/components/glass_panel.dart';
import '../../ui/theme/daichain_theme.dart';

class WalletStubPage extends StatelessWidget {
  const WalletStubPage({super.key});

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
                'Carteira Web3',
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 32,
                  fontWeight: FontWeight.w700,
                  color: Colors.white,
                ),
              ),
              const SizedBox(height: 8),
              Text(
                'Gestão de chaves, saldos e transferências on-chain (Sprint 11–16).',
                style: GoogleFonts.outfit(
                  fontSize: 15,
                  color: DaiChainColors.mist,
                ),
              ),
              const SizedBox(height: 24),
              const GlassPanel(
                child: Padding(
                  padding: EdgeInsets.symmetric(vertical: 24),
                  child: Center(
                    child: Text(
                      'Slot Carteira Web3 — Disponível na Fase C',
                      style: TextStyle(color: DaiChainColors.goldSoft),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
