import 'package:flutter/material.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../ui/theme/daichain_theme.dart';

class LegalFooter extends StatelessWidget {
  const LegalFooter({super.key});

  @override
  Widget build(BuildContext context) {
    return Center(
      child: Wrap(
        alignment: WrapAlignment.center,
        crossAxisAlignment: WrapCrossAlignment.center,
        spacing: 12,
        runSpacing: 6,
        children: [
          Text(
            '© 2026 Aethom / DAI Chain',
            style: GoogleFonts.outfit(
              fontSize: 12,
              color: DaiChainColors.mist.withValues(alpha: 0.7),
            ),
          ),
          _FooterLink(
            key: const Key('footer_link_terms'),
            label: 'Termos de Uso',
            route: '/legal/terms',
          ),
          Text(
            '•',
            style: TextStyle(
              color: DaiChainColors.mist.withValues(alpha: 0.4),
              fontSize: 12,
            ),
          ),
          _FooterLink(
            key: const Key('footer_link_privacy'),
            label: 'Privacidade',
            route: '/legal/privacy',
          ),
          Text(
            '•',
            style: TextStyle(
              color: DaiChainColors.mist.withValues(alpha: 0.4),
              fontSize: 12,
            ),
          ),
          _FooterLink(
            key: const Key('footer_link_risk'),
            label: 'Aviso de Riscos',
            route: '/legal/risk',
          ),
          Text(
            '•',
            style: TextStyle(
              color: DaiChainColors.mist.withValues(alpha: 0.4),
              fontSize: 12,
            ),
          ),
          _FooterLink(
            key: const Key('footer_link_help'),
            label: 'Ajuda & FAQ',
            route: '/help',
          ),
          Text(
            '•',
            style: TextStyle(
              color: DaiChainColors.mist.withValues(alpha: 0.4),
              fontSize: 12,
            ),
          ),
          Text(
            'Versão Legal v0',
            style: GoogleFonts.outfit(
              fontSize: 11,
              fontWeight: FontWeight.bold,
              color: DaiChainColors.goldSoft,
            ),
          ),
        ],
      ),
    );
  }
}

class _FooterLink extends StatelessWidget {
  const _FooterLink({
    super.key,
    required this.label,
    required this.route,
  });

  final String label;
  final String route;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      borderRadius: BorderRadius.circular(4),
      onTap: () => context.go(route),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 2),
        child: Text(
          label,
          style: GoogleFonts.outfit(
            fontSize: 12,
            color: DaiChainColors.mist,
            decoration: TextDecoration.underline,
            decorationColor: DaiChainColors.mist.withValues(alpha: 0.4),
          ),
        ),
      ),
    );
  }
}
