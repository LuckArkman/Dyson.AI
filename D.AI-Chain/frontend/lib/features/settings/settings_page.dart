import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../data/repositories/settings_repository.dart';
import '../../domain/settings/user_preferences.dart';
import '../../l10n/app_localizations.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página de Configurações, Preferências de Tema e Idioma (C02 • Sprint 31).
class SettingsPage extends ConsumerWidget {
  const SettingsPage({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final prefs = ref.watch(settingsStateProvider);
    final notifier = ref.read(settingsStateProvider.notifier);
    final l10n = AppLocalizations.of(context);

    // Fallbacks seguros caso l10n não esteja montado em algum sub-árvore de teste
    final settingsTitle = l10n?.settingsTitle ?? 'Configurações';
    final settingsSubtitle = l10n?.settingsSubtitle ?? 'Preferências de rede, tema e idioma.';
    final languageLabel = l10n?.languageLabel ?? 'Idioma do Sistema';
    final themeLabel = l10n?.themeLabel ?? 'Tema Visual';
    final walletNavLabel = l10n?.walletNavLabel ?? 'Carteira';
    final tradeNavLabel = l10n?.tradeNavLabel ?? 'Negociação';
    final securityTitle = l10n?.securityTitle ?? 'Segurança & Segundo Fator (MFA / 2FA)';
    final contactsTitle = l10n?.contactsTitle ?? 'Catálogo de Contatos';

    return Scaffold(
      backgroundColor: DaiChainColors.slate,
      body: Container(
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: SingleChildScrollView(
            padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 24),
            child: Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 960),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    // Cabeçalho da Página
                    Row(
                      children: [
                        Container(
                          padding: const EdgeInsets.all(12),
                          decoration: BoxDecoration(
                            color: DaiChainColors.gold.withValues(alpha: 0.15),
                            borderRadius: BorderRadius.circular(16),
                            border: Border.all(color: DaiChainColors.gold.withValues(alpha: 0.3)),
                          ),
                          child: const Icon(
                            Icons.tune_rounded,
                            color: DaiChainColors.goldSoft,
                            size: 28,
                          ),
                        ),
                        const SizedBox(width: 16),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                settingsTitle,
                                key: const Key('settings_title_text'),
                                style: GoogleFonts.spaceGrotesk(
                                  fontSize: 28,
                                  fontWeight: FontWeight.w700,
                                  color: Colors.white,
                                ),
                              ),
                              const SizedBox(height: 4),
                              Text(
                                settingsSubtitle,
                                key: const Key('settings_subtitle_text'),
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

                    // 1. Painel de Idioma do Sistema (i18n bootstrap • AC Sprint 31)
                    _buildLanguageSection(context, prefs, notifier, languageLabel),
                    const SizedBox(height: 20),

                    // 2. Painel de Tema Visual (Dark / Light)
                    _buildThemeSection(context, prefs, notifier, themeLabel),
                    const SizedBox(height: 20),

                    // 3. Painel de Resumo de Navegação Localizada (Comprova as 5 chaves do AC)
                    _buildLocalizedKeysSummary(
                      context,
                      walletNavLabel,
                      tradeNavLabel,
                      contactsTitle,
                    ),
                    const SizedBox(height: 20),

                    // 4. Painel de Moeda Fiduciária de Display
                    _buildFiatCurrencySection(context, prefs, notifier),
                    const SizedBox(height: 20),

                    // 5. Painel de Segurança e MFA
                    _buildSecuritySection(context, securityTitle),
                    const SizedBox(height: 20),

                    // 6. Painel de Atalhos & Ferramentas do Desenvolvedor
                    _buildDeveloperAndToolsSection(context, prefs, notifier),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildLanguageSection(
    BuildContext context,
    UserPreferences prefs,
    SettingsNotifier notifier,
    String label,
  ) {
    final isPt = prefs.languageCode == 'pt';

    return GlassPanel(
      padding: const EdgeInsets.all(22),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Icon(Icons.language_rounded, color: DaiChainColors.goldSoft, size: 22),
              const SizedBox(width: 10),
              Text(
                label,
                key: const Key('language_section_label'),
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 18,
                  fontWeight: FontWeight.w600,
                  color: DaiChainColors.goldSoft,
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          Text(
            'Selecione o idioma padrão da interface. O português (pt-BR) é o idioma nativo institucional.',
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 16),
          Row(
            children: [
              Expanded(
                child: _buildSelectableCard(
                  key: const Key('language_option_pt'),
                  title: 'Português (Brasil)',
                  subtitle: 'pt-BR (Padrão)',
                  icon: Icons.check_circle_rounded,
                  isSelected: isPt,
                  onTap: () => notifier.setLocale(const Locale('pt')),
                ),
              ),
              const SizedBox(width: 14),
              Expanded(
                child: _buildSelectableCard(
                  key: const Key('language_option_en'),
                  title: 'English (US)',
                  subtitle: 'en-US (International)',
                  icon: Icons.public_rounded,
                  isSelected: !isPt,
                  onTap: () => notifier.setLocale(const Locale('en')),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildThemeSection(
    BuildContext context,
    UserPreferences prefs,
    SettingsNotifier notifier,
    String label,
  ) {
    final isDark = prefs.themeMode == ThemeMode.dark;

    return GlassPanel(
      padding: const EdgeInsets.all(22),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Icon(Icons.palette_rounded, color: DaiChainColors.goldSoft, size: 22),
              const SizedBox(width: 10),
              Text(
                label,
                key: const Key('theme_section_label'),
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 18,
                  fontWeight: FontWeight.w600,
                  color: DaiChainColors.goldSoft,
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          Text(
            'Escolha a paleta de cores. A paleta padrão combina o teal profundo e o slate com acentos em ouro institucional.',
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 16),
          Row(
            children: [
              Expanded(
                child: _buildSelectableCard(
                  key: const Key('theme_option_dark'),
                  title: 'Escuro Institucional',
                  subtitle: 'Deep Teal & Gold Slate',
                  icon: Icons.dark_mode_rounded,
                  isSelected: isDark,
                  onTap: () => notifier.setThemeMode(ThemeMode.dark),
                ),
              ),
              const SizedBox(width: 14),
              Expanded(
                child: _buildSelectableCard(
                  key: const Key('theme_option_light'),
                  title: 'Claro (Em breve)',
                  subtitle: 'High Contrast Clean',
                  icon: Icons.light_mode_rounded,
                  isSelected: !isDark,
                  onTap: () {
                    ScaffoldMessenger.of(context).showSnackBar(
                      const SnackBar(
                        content: Text('Tema claro planejado para o design system da Fase G.'),
                        duration: Duration(seconds: 2),
                      ),
                    );
                  },
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildLocalizedKeysSummary(
    BuildContext context,
    String walletLabel,
    String tradeLabel,
    String contactsLabel,
  ) {
    return GlassPanel(
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Icon(Icons.translate_rounded, color: DaiChainColors.goldSoft, size: 20),
              const SizedBox(width: 8),
              Text(
                'Demonstração de Strings Chave Ativas (AC Sprint 31)',
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 15,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          Wrap(
            spacing: 10,
            runSpacing: 8,
            children: [
              _buildBadgePill('Carteira / Wallet:', walletLabel, const Key('key_wallet_nav')),
              _buildBadgePill('Negociação / Trade:', tradeLabel, const Key('key_trade_nav')),
              _buildBadgePill('Contatos / Address Book:', contactsLabel, const Key('key_contacts_nav')),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildBadgePill(String prefix, String value, Key key) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: BoxDecoration(
        color: DaiChainColors.slate.withValues(alpha: 0.6),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: Colors.white.withValues(alpha: 0.1)),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(
            prefix,
            style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
          ),
          const SizedBox(width: 6),
          Text(
            value,
            key: key,
            style: GoogleFonts.spaceGrotesk(
              fontSize: 13,
              fontWeight: FontWeight.bold,
              color: DaiChainColors.goldSoft,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildFiatCurrencySection(
    BuildContext context,
    UserPreferences prefs,
    SettingsNotifier notifier,
  ) {
    final isUsd = prefs.fiatCurrency == 'USD';

    return GlassPanel(
      padding: const EdgeInsets.all(22),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Icon(Icons.attach_money_rounded, color: DaiChainColors.goldSoft, size: 22),
              const SizedBox(width: 10),
              Text(
                'Moeda Fiduciária de Referência',
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 18,
                  fontWeight: FontWeight.w600,
                  color: DaiChainColors.goldSoft,
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          Text(
            'Moeda usada para converter saldos de tokens e estimativas de livros de ofertas na interface.',
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 14),
          Row(
            children: [
              ChoiceChip(
                key: const Key('fiat_option_usd'),
                label: const Text('USD (\$)'),
                selected: isUsd,
                selectedColor: DaiChainColors.gold.withValues(alpha: 0.25),
                backgroundColor: DaiChainColors.slate.withValues(alpha: 0.5),
                labelStyle: GoogleFonts.spaceGrotesk(
                  color: isUsd ? DaiChainColors.goldSoft : Colors.white,
                  fontWeight: isUsd ? FontWeight.bold : FontWeight.normal,
                ),
                side: BorderSide(
                  color: isUsd ? DaiChainColors.goldSoft : Colors.white.withValues(alpha: 0.1),
                ),
                onSelected: (_) => notifier.setFiatCurrency('USD'),
              ),
              const SizedBox(width: 10),
              ChoiceChip(
                key: const Key('fiat_option_brl'),
                label: const Text('BRL (R\$)'),
                selected: !isUsd,
                selectedColor: DaiChainColors.gold.withValues(alpha: 0.25),
                backgroundColor: DaiChainColors.slate.withValues(alpha: 0.5),
                labelStyle: GoogleFonts.spaceGrotesk(
                  color: !isUsd ? DaiChainColors.goldSoft : Colors.white,
                  fontWeight: !isUsd ? FontWeight.bold : FontWeight.normal,
                ),
                side: BorderSide(
                  color: !isUsd ? DaiChainColors.goldSoft : Colors.white.withValues(alpha: 0.1),
                ),
                onSelected: (_) => notifier.setFiatCurrency('BRL'),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildSecuritySection(BuildContext context, String title) {
    return GlassPanel(
      padding: const EdgeInsets.all(22),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Icon(Icons.security_rounded, color: DaiChainColors.goldSoft, size: 22),
              const SizedBox(width: 10),
              Text(
                title,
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
            'Verifique e configure a autenticação multifator para sua conta de acesso do Orquestrador de Liquidez.',
            style: GoogleFonts.outfit(fontSize: 14, color: DaiChainColors.mist),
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
    );
  }

  Widget _buildDeveloperAndToolsSection(
    BuildContext context,
    UserPreferences prefs,
    SettingsNotifier notifier,
  ) {
    return GlassPanel(
      padding: const EdgeInsets.all(22),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            'Atalhos & Laboratório de Desenvolvimento',
            style: GoogleFonts.spaceGrotesk(
              fontSize: 18,
              fontWeight: FontWeight.w600,
              color: DaiChainColors.goldSoft,
            ),
          ),
          const SizedBox(height: 12),
          Wrap(
            spacing: 12,
            runSpacing: 10,
            children: [
              OutlinedButton.icon(
                key: const Key('settings_contacts_button'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: Colors.white,
                  side: BorderSide(color: Colors.white.withValues(alpha: 0.2)),
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                ),
                icon: const Icon(Icons.contacts_rounded, size: 18, color: DaiChainColors.goldSoft),
                label: const Text('Catálogo de Contatos (C01)'),
                onPressed: () => context.go('/contacts'),
              ),
              OutlinedButton.icon(
                key: const Key('settings_design_system_button'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: Colors.white,
                  side: BorderSide(color: Colors.white.withValues(alpha: 0.2)),
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                ),
                icon: const Icon(Icons.palette_outlined, size: 18, color: DaiChainColors.goldSoft),
                label: const Text('Design System Gallery'),
                onPressed: () => context.go('/design-system'),
              ),
              OutlinedButton.icon(
                key: const Key('settings_network_button'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: Colors.white,
                  side: BorderSide(color: Colors.white.withValues(alpha: 0.2)),
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                ),
                icon: const Icon(Icons.lan_outlined, size: 18, color: DaiChainColors.goldSoft),
                label: const Text('Diagnóstico de Rede (W04)'),
                onPressed: () => context.go('/network'),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildSelectableCard({
    required Key key,
    required String title,
    required String subtitle,
    required IconData icon,
    required bool isSelected,
    required VoidCallback onTap,
  }) {
    return Material(
      color: Colors.transparent,
      child: InkWell(
        key: key,
        borderRadius: BorderRadius.circular(14),
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.all(16),
          decoration: BoxDecoration(
            color: DaiChainColors.slate.withValues(alpha: 0.6),
            borderRadius: BorderRadius.circular(14),
            border: Border.all(
              color: isSelected
                  ? DaiChainColors.goldSoft
                  : Colors.white.withValues(alpha: 0.1),
              width: isSelected ? 1.8 : 1.0,
            ),
          ),
          child: Row(
            children: [
              Icon(
                icon,
                color: isSelected ? DaiChainColors.goldSoft : DaiChainColors.mist,
                size: 24,
              ),
              const SizedBox(width: 14),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      title,
                      style: GoogleFonts.outfit(
                        fontWeight: FontWeight.bold,
                        fontSize: 15,
                        color: Colors.white,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      subtitle,
                      style: GoogleFonts.outfit(
                        fontSize: 12,
                        color: DaiChainColors.mist,
                      ),
                    ),
                  ],
                ),
              ),
              if (isSelected)
                const Icon(
                  Icons.radio_button_checked_rounded,
                  color: DaiChainColors.goldSoft,
                  size: 20,
                )
              else
                Icon(
                  Icons.radio_button_off_rounded,
                  color: DaiChainColors.mist.withValues(alpha: 0.5),
                  size: 20,
                ),
            ],
          ),
        ),
      ),
    );
  }
}
