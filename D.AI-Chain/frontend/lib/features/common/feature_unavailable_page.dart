import 'package:flutter/material.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página de transparência técnica para funcionalidades com lacunas (gaps) no backend (A09/A10).
/// Segue a diretriz canônica: "Sem endpoint = sem promessas falsas ou telas que fingem enviar e-mails".
class FeatureUnavailablePage extends StatelessWidget {
  const FeatureUnavailablePage({
    super.key,
    required this.featureCode,
    required this.title,
    required this.subtitle,
    required this.description,
    required this.backendReason,
    required this.backlogTicket,
    required this.plannedEndpoint,
    required this.alternativeGuidance,
    required this.icon,
    this.primaryActionLabel = 'Voltar para Login',
    this.primaryActionRoute = '/auth/login',
  });

  factory FeatureUnavailablePage.passwordRecovery({Key? key}) {
    return FeatureUnavailablePage(
      key: key ?? const Key('feature_unavailable_recovery'),
      featureCode: 'A09',
      title: 'Recuperação de Senha Não Disponível',
      subtitle: 'Lacuna arquitetural identificada na API do Orquestrador',
      description:
          'O ecossistema DAI Chain atualmente não possui serviço de envio de e-mails '
          'transacionais nem endpoints de redefinição de credenciais ativados no backend.',
      backendReason:
          'O controlador SessionController.cs expõe apenas /register, /login, /me (GET/PUT). '
          'Não há fluxo de token temporário ou integração SMTP/SendGrid no nó central.',
      backlogTicket: 'DAICHAIN-BACKEND-A09',
      plannedEndpoint: 'POST /api/Session/recovery',
      alternativeGuidance:
          'Se você perdeu o acesso à sua conta custodial de login/senha, entre em contato '
          'diretamente com a equipe de suporte através de suporte@daichain.io. '
          'Caso esteja utilizando sua carteira descentralizada (Web3), lembre-se de que seus fundos '
          'e chaves são independentes desta conta e recuperáveis exclusivamente via Seed Phrase (12/24 palavras).',
      icon: Icons.lock_reset_rounded,
      primaryActionLabel: 'Voltar ao Login',
      primaryActionRoute: '/auth/login',
    );
  }

  factory FeatureUnavailablePage.mfa({Key? key}) {
    return FeatureUnavailablePage(
      key: key ?? const Key('feature_unavailable_mfa'),
      featureCode: 'A10',
      title: 'Autenticação em Dois Fatores (MFA / 2FA)',
      subtitle: 'Funcionalidade em fase de especificação e desenvolvimento',
      description:
          'O suporte a autenticação de segundo fator (TOTP Authenticator apps ou chaves WebAuthn/FIDO2) '
          'ainda não está disponível no backend do Orquestrador.',
      backendReason:
          'A infraestrutura atual não armazena segredos TOTP compartilhados nem possui rotinas '
          'de validação de códigos descartáveis durante o ciclo de autenticação JWT.',
      backlogTicket: 'DAICHAIN-BACKEND-A10',
      plannedEndpoint: 'POST /api/Session/mfa/setup & POST /api/Session/mfa/verify',
      alternativeGuidance:
          'Para proteger sua conta, utilize uma senha forte e exclusiva. '
          'Recomendamos manter seu dispositivo e navegador atualizados com bloqueio biométrico ativo.',
      icon: Icons.security_rounded,
      primaryActionLabel: 'Voltar às Configurações',
      primaryActionRoute: '/settings',
    );
  }

  factory FeatureUnavailablePage.forexTrading({Key? key}) {
    return FeatureUnavailablePage(
      key: key ?? const Key('feature_unavailable_forex_trading'),
      featureCode: 'F01',
      title: 'Terminal de Negociação Avançado (Gated)',
      subtitle: 'Ambiente restrito conforme deliberação do ADR_FOREX_SCOPE (Sprint 26)',
      description:
          'O ecossistema DAI Chain opera exclusivamente com liquidação spot de ativos nativos '
          '(DTC/USD). O layout de Trading Shell profissional está temporariamente restrito e '
          'requer ativação explícita via feature flag FEATURE_FOREX_SHELL neste ambiente.',
      backendReason:
          'Inexistência de motor de margem/alavancagem e conformidade estrita com normas '
          'regulatórias de derivativos (CVM Parecer 40, Bacen e MiCA). Sem execução de CFDs ou Forex tradicional.',
      backlogTicket: 'DAICHAIN-F01-FOREX-SHELL',
      plannedEndpoint: 'FEATURE_FOREX_SHELL=true (Spot Only)',
      alternativeGuidance:
          'Para negociar tokens DTC com liquidação spot instantânea e sem alavancagem, '
          'acesse o Mercado Spot oficial da DAI Chain.',
      icon: Icons.candlestick_chart_rounded,
      primaryActionLabel: 'Ir para Negociação Spot',
      primaryActionRoute: '/trade',
    );
  }

  factory FeatureUnavailablePage.swap({Key? key}) {
    return FeatureUnavailablePage(
      key: key ?? const Key('feature_unavailable_swap'),
      featureCode: 'T08/T09',
      title: 'DEX Swap & Pools de Liquidez',
      subtitle: 'Módulo AMM descentralizado em especificação e backlog (Fase G)',
      description:
          'O protocolo DAI Chain atualmente não possui Automated Market Maker (AMM) '
          'nem pools de liquidez bilateral (x * y = k) ativas no backend. '
          'Todas as negociações da rede são liquidadas à vista (Spot) via Marketplace oficial.',
      backendReason:
          'Inexistência de contratos AMM Router/Factory e ausência de oráculos descentralizados '
          'no nó RPC EVM (:5097) ou Orquestrador (:5001). Nenhum swap simulado ou fake é executado.',
      backlogTicket: 'DAICHAIN-AMM-F02',
      plannedEndpoint: 'EVM AMM Router Contract (Fase G)',
      alternativeGuidance:
          'Para negociar ou converter seus tokens DTC com liquidação garantida, '
          'utilize o Mercado Spot da DAI Chain.',
      icon: Icons.swap_horizontal_circle_rounded,
      primaryActionLabel: 'Ir para Mercado Spot',
      primaryActionRoute: '/trade',
    );
  }

  final String featureCode;
  final String title;
  final String subtitle;
  final String description;
  final String backendReason;
  final String backlogTicket;
  final String plannedEndpoint;
  final String alternativeGuidance;
  final IconData icon;
  final String primaryActionLabel;
  final String primaryActionRoute;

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
                constraints: const BoxConstraints(maxWidth: 680),
                child: GlassPanel(
                  padding: const EdgeInsets.all(32),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      // Header com Badge e Ícone
                      Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Container(
                            padding: const EdgeInsets.all(14),
                            decoration: BoxDecoration(
                              color: DaiChainColors.warning.withValues(alpha: 0.15),
                              borderRadius: BorderRadius.circular(16),
                              border: Border.all(
                                color: DaiChainColors.warning.withValues(alpha: 0.4),
                              ),
                            ),
                            child: Icon(
                              icon,
                              size: 32,
                              color: DaiChainColors.warning,
                            ),
                          ),
                          const SizedBox(width: 16),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Wrap(
                                  spacing: 8,
                                  runSpacing: 6,
                                  children: [
                                    _Badge(
                                      label: 'STATUS: GAP $featureCode',
                                      color: DaiChainColors.warning,
                                    ),
                                    const _Badge(
                                      label: 'EM BACKLOG',
                                      color: DaiChainColors.mist,
                                    ),
                                  ],
                                ),
                                const SizedBox(height: 8),
                                Text(
                                  title,
                                  style: GoogleFonts.spaceGrotesk(
                                    fontSize: 22,
                                    fontWeight: FontWeight.bold,
                                    color: Colors.white,
                                  ),
                                ),
                                const SizedBox(height: 4),
                                Text(
                                  subtitle,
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
                      const SizedBox(height: 24),
                      Divider(color: Colors.white.withValues(alpha: 0.1)),
                      const SizedBox(height: 20),

                      // Explicação honesta
                      Text(
                        'Transparência com o Usuário',
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 16,
                          fontWeight: FontWeight.w600,
                          color: DaiChainColors.goldSoft,
                        ),
                      ),
                      const SizedBox(height: 8),
                      Text(
                        description,
                        style: GoogleFonts.outfit(
                          fontSize: 14,
                          color: DaiChainColors.mist,
                          height: 1.5,
                        ),
                      ),
                      const SizedBox(height: 20),

                      // Detalhes Técnicos e Backlog
                      Container(
                        padding: const EdgeInsets.all(16),
                        decoration: BoxDecoration(
                          color: DaiChainColors.slateMid.withValues(alpha: 0.7),
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(
                            color: DaiChainColors.glassBorder,
                          ),
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                const Icon(
                                  Icons.developer_mode_rounded,
                                  size: 18,
                                  color: DaiChainColors.goldSoft,
                                ),
                                const SizedBox(width: 8),
                                Text(
                                  'Registro de Engenharia & Roadmap',
                                  style: GoogleFonts.spaceGrotesk(
                                    fontSize: 14,
                                    color: DaiChainColors.goldSoft,
                                    fontWeight: FontWeight.bold,
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 12),
                            _TechnicalField(
                              label: 'Ticket Backend:',
                              value: backlogTicket,
                            ),
                            const SizedBox(height: 6),
                            _TechnicalField(
                              label: 'Endpoint Previsto:',
                              value: plannedEndpoint,
                            ),
                            const SizedBox(height: 6),
                            _TechnicalField(
                              label: 'Motivo Técnico:',
                              value: backendReason,
                            ),
                          ],
                        ),
                      ),
                      const SizedBox(height: 20),

                      // Orientações Alternativas
                      Container(
                        padding: const EdgeInsets.all(16),
                        decoration: BoxDecoration(
                          color: DaiChainColors.gold.withValues(alpha: 0.1),
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(
                            color: DaiChainColors.gold.withValues(alpha: 0.3),
                          ),
                        ),
                        child: Row(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            const Icon(
                              Icons.info_outline_rounded,
                              size: 20,
                              color: DaiChainColors.goldSoft,
                            ),
                            const SizedBox(width: 12),
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(
                                    'O que fazer agora:',
                                    style: GoogleFonts.spaceGrotesk(
                                      fontSize: 14,
                                      color: DaiChainColors.goldSoft,
                                      fontWeight: FontWeight.bold,
                                    ),
                                  ),
                                  const SizedBox(height: 4),
                                  Text(
                                    alternativeGuidance,
                                    style: GoogleFonts.outfit(
                                      fontSize: 13,
                                      color: Colors.white.withValues(alpha: 0.9),
                                      height: 1.4,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ],
                        ),
                      ),
                      const SizedBox(height: 32),

                      // Botões de Ação
                      Wrap(
                        spacing: 12,
                        runSpacing: 12,
                        crossAxisAlignment: WrapCrossAlignment.center,
                        children: [
                          PrimaryButton(
                            label: primaryActionLabel,
                            icon: Icons.arrow_back_rounded,
                            expanded: false,
                            onPressed: () {
                              try {
                                context.go(primaryActionRoute);
                              } catch (_) {
                                // Fallback em testes unitários sem GoRouter
                              }
                            },
                          ),
                          OutlinedButton(
                            style: OutlinedButton.styleFrom(
                              foregroundColor: DaiChainColors.mist,
                              side: const BorderSide(
                                color: DaiChainColors.glassBorder,
                              ),
                              padding: const EdgeInsets.symmetric(
                                horizontal: 18,
                                vertical: 16,
                              ),
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(12),
                              ),
                            ),
                            onPressed: () {
                              try {
                                context.go('/legal/terms');
                              } catch (_) {
                                // Fallback em testes unitários sem GoRouter
                              }
                            },
                            child: Text(
                              'Termos de Uso',
                              style: GoogleFonts.outfit(
                                fontSize: 13,
                                fontWeight: FontWeight.w500,
                              ),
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

class _Badge extends StatelessWidget {
  const _Badge({
    required this.label,
    required this.color,
  });

  final String label;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.18),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: color.withValues(alpha: 0.45)),
      ),
      child: Text(
        label,
        style: GoogleFonts.outfit(
          fontSize: 11,
          fontWeight: FontWeight.w600,
          color: color,
        ),
      ),
    );
  }
}

class _TechnicalField extends StatelessWidget {
  const _TechnicalField({
    required this.label,
    required this.value,
  });

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    return Text.rich(
      TextSpan(
        style: GoogleFonts.outfit(
          fontSize: 13,
          color: DaiChainColors.mist,
        ),
        children: [
          TextSpan(
            text: '$label ',
            style: const TextStyle(
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          TextSpan(text: value),
        ],
      ),
    );
  }
}
