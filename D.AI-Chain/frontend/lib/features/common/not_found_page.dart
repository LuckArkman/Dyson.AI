import 'package:flutter/material.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página 404 Amigável para rotas e deep links inexistentes (C05 • Sprint 32).
class NotFoundPage extends StatelessWidget {
  const NotFoundPage({
    super.key,
    this.targetUri,
  });

  /// URI que o usuário tentou acessar.
  final String? targetUri;

  @override
  Widget build(BuildContext context) {
    final uriDisplay = targetUri != null && targetUri!.trim().isNotEmpty
        ? targetUri!.trim()
        : 'rota-desconhecida';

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
                      // Ícone de Alerta / Bússola
                      Container(
                        padding: const EdgeInsets.all(20),
                        decoration: BoxDecoration(
                          color: DaiChainColors.gold.withValues(alpha: 0.15),
                          shape: BoxShape.circle,
                          border: Border.all(
                            color: DaiChainColors.gold.withValues(alpha: 0.35),
                            width: 1.5,
                          ),
                        ),
                        child: const Icon(
                          Icons.explore_off_rounded,
                          color: DaiChainColors.goldSoft,
                          size: 54,
                        ),
                      ),
                      const SizedBox(height: 24),

                      // Código 404
                      Text(
                        '404',
                        key: const Key('not_found_code_text'),
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 48,
                          fontWeight: FontWeight.w800,
                          color: DaiChainColors.goldSoft,
                          letterSpacing: 2,
                        ),
                      ),
                      const SizedBox(height: 6),

                      // Título
                      Text(
                        'Página Não Encontrada',
                        key: const Key('not_found_title_text'),
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 24,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                        textAlign: TextAlign.center,
                      ),
                      const SizedBox(height: 12),

                      // Mensagem Amigável
                      Text(
                        'O endereço ou deep link que você tentou acessar não existe, foi alterado ou está temporariamente indisponível no ecossistema DAI Chain.',
                        style: GoogleFonts.outfit(
                          fontSize: 14,
                          color: DaiChainColors.mist,
                          height: 1.5,
                        ),
                        textAlign: TextAlign.center,
                      ),
                      const SizedBox(height: 20),

                      // Exibição do Caminho Solicitado
                      Container(
                        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                        decoration: BoxDecoration(
                          color: DaiChainColors.slate.withValues(alpha: 0.6),
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(color: Colors.white.withValues(alpha: 0.1)),
                        ),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            const Icon(
                              Icons.link_off_rounded,
                              size: 16,
                              color: DaiChainColors.mist,
                            ),
                            const SizedBox(width: 8),
                            Flexible(
                              child: Text(
                                uriDisplay,
                                key: const Key('not_found_uri_text'),
                                style: GoogleFonts.spaceGrotesk(
                                  fontSize: 13,
                                  color: DaiChainColors.goldSoft,
                                ),
                                overflow: TextOverflow.ellipsis,
                              ),
                            ),
                          ],
                        ),
                      ),
                      const SizedBox(height: 32),

                      // Botões de Navegação e Recuperação
                      Row(
                        children: [
                          Expanded(
                            child: OutlinedButton.icon(
                              key: const Key('not_found_wallet_button'),
                              style: OutlinedButton.styleFrom(
                                padding: const EdgeInsets.symmetric(vertical: 14),
                                side: BorderSide(color: Colors.white.withValues(alpha: 0.2)),
                                shape: RoundedRectangleBorder(
                                  borderRadius: BorderRadius.circular(12),
                                ),
                              ),
                              icon: const Icon(Icons.wallet_rounded, size: 18, color: Colors.white),
                              label: Text(
                                'Ir para Carteira',
                                style: GoogleFonts.spaceGrotesk(
                                  color: Colors.white,
                                  fontWeight: FontWeight.bold,
                                ),
                              ),
                              onPressed: () => context.go('/wallet'),
                            ),
                          ),
                          const SizedBox(width: 14),
                          Expanded(
                            child: PrimaryButton(
                              key: const Key('not_found_home_button'),
                              label: 'Voltar ao Início',
                              icon: Icons.home_rounded,
                              onPressed: () => context.go('/'),
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 14),

                      // Link para Central de Ajuda
                      TextButton.icon(
                        key: const Key('not_found_help_button'),
                        icon: const Icon(Icons.help_outline_rounded, size: 16, color: DaiChainColors.goldSoft),
                        label: Text(
                          'Precisa de ajuda? Acesse a Central de Suporte & FAQ',
                          style: GoogleFonts.outfit(
                            fontSize: 13,
                            color: DaiChainColors.goldSoft,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                        onPressed: () => context.go('/help'),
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
