import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../core/storage/onboarding_store.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/theme/daichain_theme.dart';

class OnboardingStepItem {
  const OnboardingStepItem({
    required this.title,
    required this.description,
    required this.icon,
    required this.tag,
  });

  final String title;
  final String description;
  final IconData icon;
  final String tag;
}

class OnboardingTourDialog extends ConsumerStatefulWidget {
  const OnboardingTourDialog({
    super.key,
    this.onDismissed,
  });

  final VoidCallback? onDismissed;

  static const List<OnboardingStepItem> steps = [
    OnboardingStepItem(
      title: 'Bem-vindo ao Ecossistema DAI Chain',
      description:
          'Uma plataforma soberana que integra inteligência artificial descentralizada, alta performance de liquidação e governança transparente.',
      icon: Icons.auto_awesome,
      tag: 'VISÃO GERAL',
    ),
    OnboardingStepItem(
      title: 'Dashboard e Métricas em Tempo Real',
      description:
          'Acompanhe a integridade da rede, status dos nós validadores, cotação dos tokens e o resumo consolidado dos seus ativos Web3.',
      icon: Icons.dashboard_outlined,
      tag: 'DASHBOARD',
    ),
    OnboardingStepItem(
      title: 'Custódia Segregada e Segurança Web3',
      description:
          'Sua conta opera no modelo Client-Custody: nenhuma chave privada é armazenada no navegador ou transmitida pela rede, garantindo blindagem contra ataques XSS.',
      icon: Icons.security_rounded,
      tag: 'SEGURANÇA',
    ),
    OnboardingStepItem(
      title: 'Negociação & Marketplace de DTC',
      description:
          'Execute operações seguras de compra e venda de tokens DTC diretamente contra a rede descentralizada, com histórico auditável de ordens.',
      icon: Icons.candlestick_chart_outlined,
      tag: 'MERCADO',
    ),
    OnboardingStepItem(
      title: 'Perfil Editável & Identidade Pessoal',
      description:
          'Personalize seu nome de exibição, username e apelido em Configurações > Perfil para identificar suas transações de forma amigável no ecossistema.',
      icon: Icons.badge_outlined,
      tag: 'IDENTIDADE',
    ),
  ];

  static Future<void> show(BuildContext context) {
    return showDialog(
      context: context,
      barrierDismissible: true,
      builder: (ctx) => const Dialog(
        backgroundColor: Colors.transparent,
        elevation: 0,
        child: OnboardingTourDialog(),
      ),
    );
  }

  @override
  ConsumerState<OnboardingTourDialog> createState() =>
      _OnboardingTourDialogState();
}

class _OnboardingTourDialogState extends ConsumerState<OnboardingTourDialog> {
  int _currentIndex = 0;

  void _next() {
    if (_currentIndex < OnboardingTourDialog.steps.length - 1) {
      setState(() => _currentIndex++);
    } else {
      _finish();
    }
  }

  void _previous() {
    if (_currentIndex > 0) {
      setState(() => _currentIndex--);
    }
  }

  void _finish() {
    ref.read(onboardingStateProvider.notifier).completeTour();
    widget.onDismissed?.call();
    Navigator.of(context, rootNavigator: true).pop();
  }

  @override
  Widget build(BuildContext context) {
    final step = OnboardingTourDialog.steps[_currentIndex];
    final isLast = _currentIndex == OnboardingTourDialog.steps.length - 1;

    return Semantics(
      label: 'Tour guiado de apresentação do sistema. Passo ${_currentIndex + 1} de ${OnboardingTourDialog.steps.length}',
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 560),
        child: GlassPanel(
          padding: const EdgeInsets.all(28),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Barra Superior: Tag e Botão Fechar
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 10,
                      vertical: 4,
                    ),
                    decoration: BoxDecoration(
                      color: DaiChainColors.gold.withValues(alpha: 0.15),
                      borderRadius: BorderRadius.circular(6),
                      border: Border.all(
                        color: DaiChainColors.gold.withValues(alpha: 0.4),
                      ),
                    ),
                    child: Text(
                      step.tag,
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 11,
                        fontWeight: FontWeight.bold,
                        color: DaiChainColors.goldSoft,
                        letterSpacing: 0.8,
                      ),
                    ),
                  ),
                  IconButton(
                    key: const Key('tour_close_button'),
                    icon: const Icon(Icons.close, color: DaiChainColors.mist),
                    tooltip: 'Dispensar apresentação',
                    onPressed: _finish,
                  ),
                ],
              ),
              const SizedBox(height: 20),

              // Ícone animado / destaque
              Center(
                child: Container(
                  width: 64,
                  height: 64,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    gradient: const LinearGradient(
                      colors: [DaiChainColors.gold, DaiChainColors.deepTeal],
                    ),
                    boxShadow: [
                      BoxShadow(
                        color: DaiChainColors.gold.withValues(alpha: 0.3),
                        blurRadius: 18,
                      ),
                    ],
                  ),
                  child: Icon(step.icon, size: 32, color: DaiChainColors.slate),
                ),
              ),
              const SizedBox(height: 20),

              // Título
              Text(
                step.title,
                textAlign: TextAlign.center,
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 20,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
              const SizedBox(height: 12),

              // Descrição
              Text(
                step.description,
                textAlign: TextAlign.center,
                style: GoogleFonts.outfit(
                  fontSize: 14,
                  height: 1.5,
                  color: DaiChainColors.mist,
                ),
              ),
              const SizedBox(height: 24),

              // Indicador de Passos (Dots)
              Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: List.generate(
                  OnboardingTourDialog.steps.length,
                  (index) => AnimatedContainer(
                    duration: const Duration(milliseconds: 250),
                    margin: const EdgeInsets.symmetric(horizontal: 4),
                    width: index == _currentIndex ? 22 : 8,
                    height: 8,
                    decoration: BoxDecoration(
                      borderRadius: BorderRadius.circular(4),
                      color: index == _currentIndex
                          ? DaiChainColors.gold
                          : DaiChainColors.mist.withValues(alpha: 0.25),
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 28),

              // Barra de Ações: Pular, Anterior e Próximo/Concluir
              Row(
                children: [
                  TextButton(
                    key: const Key('tour_skip_button'),
                    onPressed: _finish,
                    child: Text(
                      'Pular',
                      style: GoogleFonts.outfit(
                        color: DaiChainColors.mist,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  const Spacer(),
                  if (_currentIndex > 0) ...[
                    TextButton(
                      key: const Key('tour_previous_button'),
                      onPressed: _previous,
                      child: Text(
                        'Anterior',
                        style: GoogleFonts.outfit(color: Colors.white),
                      ),
                    ),
                    const SizedBox(width: 8),
                  ],
                  FilledButton(
                    key: const Key('tour_next_button'),
                    style: FilledButton.styleFrom(
                      backgroundColor: DaiChainColors.gold,
                      foregroundColor: DaiChainColors.slate,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 20,
                        vertical: 10,
                      ),
                    ),
                    onPressed: _next,
                    child: Text(
                      isLast ? 'Concluir Tour' : 'Próximo',
                      style: GoogleFonts.outfit(
                        fontWeight: FontWeight.bold,
                        color: DaiChainColors.slate,
                      ),
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }
}
