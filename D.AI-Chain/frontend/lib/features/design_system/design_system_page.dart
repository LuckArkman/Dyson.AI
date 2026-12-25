import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../domain/tx/transaction_status.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/components/status_chip.dart';
import '../../ui/theme/daichain_theme.dart';

class DesignSystemPage extends StatefulWidget {
  const DesignSystemPage({super.key});

  @override
  State<DesignSystemPage> createState() => _DesignSystemPageState();
}

class _DesignSystemPageState extends State<DesignSystemPage> {
  bool _isLoading = false;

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
                'Design System & Story',
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 32,
                  fontWeight: FontWeight.w700,
                  color: Colors.white,
                ),
              ),
              const SizedBox(height: 8),
              Text(
                'Showroom de componentes atômicos, tokens e estados (Sprint 02).',
                style: GoogleFonts.outfit(
                  fontSize: 15,
                  color: DaiChainColors.mist,
                ),
              ),
              const SizedBox(height: 24),

              // Seção 1: Cores & Tokens
              GlassPanel(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '1. Paleta de Cores e Tokens Aethom / DaiChain',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 18,
                        fontWeight: FontWeight.w600,
                        color: DaiChainColors.goldSoft,
                      ),
                    ),
                    const SizedBox(height: 16),
                    Wrap(
                      spacing: 12,
                      runSpacing: 12,
                      children: const [
                        _ColorTile(name: 'Deep Teal', color: DaiChainColors.deepTeal),
                        _ColorTile(name: 'Slate', color: DaiChainColors.slate),
                        _ColorTile(name: 'Slate Mid', color: DaiChainColors.slateMid),
                        _ColorTile(name: 'Mist', color: DaiChainColors.mist, textColor: Colors.black),
                        _ColorTile(name: 'Gold', color: DaiChainColors.gold, textColor: Colors.black),
                        _ColorTile(name: 'Gold Soft', color: DaiChainColors.goldSoft, textColor: Colors.black),
                        _ColorTile(name: 'Success', color: DaiChainColors.success),
                        _ColorTile(name: 'Warning', color: DaiChainColors.warning, textColor: Colors.black),
                        _ColorTile(name: 'Danger', color: DaiChainColors.danger),
                      ],
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 24),

              // Seção 2: Botões e Estados
              GlassPanel(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '2. PrimaryButton (Estados: Normal, Loading, Disabled)',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 18,
                        fontWeight: FontWeight.w600,
                        color: DaiChainColors.goldSoft,
                      ),
                    ),
                    const SizedBox(height: 16),
                    Row(
                      children: [
                        Expanded(
                          child: PrimaryButton(
                            label: 'Normal com Ícone',
                            icon: Icons.send_rounded,
                            onPressed: () {},
                          ),
                        ),
                        const SizedBox(width: 12),
                        Expanded(
                          child: PrimaryButton(
                            label: 'Alternar Loading',
                            loading: _isLoading,
                            onPressed: () {
                              setState(() => _isLoading = !_isLoading);
                            },
                          ),
                        ),
                        const SizedBox(width: 12),
                        const Expanded(
                          child: PrimaryButton(
                            label: 'Desabilitado',
                            onPressed: null,
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 24),

              // Seção 3: Status Chips
              GlassPanel(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '3. StatusChip (Mapeamento de Estados On-Chain)',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 18,
                        fontWeight: FontWeight.w600,
                        color: DaiChainColors.goldSoft,
                      ),
                    ),
                    const SizedBox(height: 16),
                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      children: TransactionStatus.values
                          .map((s) => StatusChip(status: s))
                          .toList(),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 24),

              // Seção 4: GlassPanel
              GlassPanel(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '4. GlassPanel (BackdropFilter Blur 12px & Borda Transparente)',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 18,
                        fontWeight: FontWeight.w600,
                        color: DaiChainColors.goldSoft,
                      ),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      'O container GlassPanel aplica desfoque gaussiano de 12px com borda semi-transparente para profundidade premium e contraste estrito em relação ao gradiente de fundo da atmosfera.',
                      style: GoogleFonts.outfit(
                        fontSize: 14,
                        color: DaiChainColors.mist,
                      ),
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

class _ColorTile extends StatelessWidget {
  const _ColorTile({
    required this.name,
    required this.color,
    this.textColor = Colors.white,
  });

  final String name;
  final Color color;
  final Color textColor;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: 130,
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 12),
      decoration: BoxDecoration(
        color: color,
        borderRadius: BorderRadius.circular(10),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            name,
            style: GoogleFonts.outfit(
              fontSize: 12,
              fontWeight: FontWeight.w600,
              color: textColor,
            ),
          ),
          const SizedBox(height: 4),
          Text(
            '#${color.toARGB32().toRadixString(16).padLeft(8, '0').toUpperCase().substring(2)}',
            style: GoogleFonts.spaceGrotesk(
              fontSize: 11,
              color: textColor.withValues(alpha: 0.8),
            ),
          ),
        ],
      ),
    );
  }
}
