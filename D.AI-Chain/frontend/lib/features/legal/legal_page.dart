import 'package:flutter/material.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../ui/components/glass_panel.dart';
import '../../ui/theme/daichain_theme.dart';
import 'legal_document.dart';
import 'legal_footer.dart';

class LegalPage extends StatefulWidget {
  const LegalPage({
    super.key,
    this.initialSlug,
  });

  final String? initialSlug;

  @override
  State<LegalPage> createState() => _LegalPageState();
}

class _LegalPageState extends State<LegalPage> {
  late String _activeSlug;

  @override
  void initState() {
    super.initState();
    _activeSlug = widget.initialSlug ?? 'terms';
  }

  @override
  void didUpdateWidget(covariant LegalPage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.initialSlug != null && widget.initialSlug != _activeSlug) {
      setState(() => _activeSlug = widget.initialSlug!);
    }
  }

  @override
  Widget build(BuildContext context) {
    final doc = LegalDocument.fromSlug(_activeSlug);

    return Scaffold(
      body: Container(
        width: double.infinity,
        height: double.infinity,
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: Column(
            children: [
              // Barra de navegação superior
              Padding(
                padding:
                    const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                child: Row(
                  children: [
                    IconButton(
                      key: const Key('legal_back_button'),
                      icon: const Icon(Icons.arrow_back, color: Colors.white),
                      tooltip: 'Voltar',
                      onPressed: () {
                        if (context.canPop()) {
                          context.pop();
                        } else {
                          context.go('/');
                        }
                      },
                    ),
                    const SizedBox(width: 8),
                    Text(
                      'Documentação Legal',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 18,
                        fontWeight: FontWeight.bold,
                        color: Colors.white,
                      ),
                    ),
                    const Spacer(),
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 10,
                        vertical: 4,
                      ),
                      decoration: BoxDecoration(
                        color: DaiChainColors.gold.withValues(alpha: 0.15),
                        borderRadius: BorderRadius.circular(6),
                        border: Border.all(
                          color: DaiChainColors.gold.withValues(alpha: 0.35),
                        ),
                      ),
                      child: Text(
                        doc.version,
                        style: GoogleFonts.outfit(
                          fontSize: 12,
                          fontWeight: FontWeight.bold,
                          color: DaiChainColors.goldSoft,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              const Divider(height: 1, color: DaiChainColors.glassBorder),

              // Seletor de Documentos (Tabs/Chips)
              SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                padding:
                    const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
                child: Row(
                  children: LegalDocument.all.map((item) {
                    final isSelected = item.slug == _activeSlug;
                    return Padding(
                      padding: const EdgeInsets.only(right: 8),
                      child: ChoiceChip(
                        key: Key('legal_tab_${item.slug}'),
                        label: Text(item.shortTitle),
                        selected: isSelected,
                        selectedColor: DaiChainColors.gold,
                        backgroundColor: DaiChainColors.slateMid,
                        labelStyle: GoogleFonts.outfit(
                          fontWeight:
                              isSelected ? FontWeight.bold : FontWeight.normal,
                          color: isSelected ? DaiChainColors.slate : Colors.white,
                        ),
                        onSelected: (selected) {
                          if (selected) {
                            setState(() => _activeSlug = item.slug);
                          }
                        },
                      ),
                    );
                  }).toList(),
                ),
              ),

              // Conteúdo do Documento
              Expanded(
                child: SingleChildScrollView(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 20,
                    vertical: 12,
                  ),
                  child: Center(
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 860),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          GlassPanel(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  doc.title,
                                  style: GoogleFonts.spaceGrotesk(
                                    fontSize: 26,
                                    fontWeight: FontWeight.bold,
                                    color: Colors.white,
                                  ),
                                ),
                                const SizedBox(height: 6),
                                Text(
                                  'Versão: ${doc.version} • Última revisão: ${doc.lastUpdated}',
                                  style: GoogleFonts.outfit(
                                    fontSize: 13,
                                    color: DaiChainColors.goldSoft,
                                  ),
                                ),
                                const SizedBox(height: 16),
                                Container(
                                  padding: const EdgeInsets.all(14),
                                  decoration: BoxDecoration(
                                    color: DaiChainColors.slate
                                        .withValues(alpha: 0.7),
                                    borderRadius: BorderRadius.circular(8),
                                    border: Border.all(
                                      color: DaiChainColors.glassBorder,
                                    ),
                                  ),
                                  child: Text(
                                    doc.summary,
                                    style: GoogleFonts.outfit(
                                      fontSize: 14,
                                      fontStyle: FontStyle.italic,
                                      color: DaiChainColors.mist,
                                    ),
                                  ),
                                ),
                                const Divider(
                                  height: 32,
                                  color: DaiChainColors.glassBorder,
                                ),
                                ...doc.sections.map((section) {
                                  return Padding(
                                    padding: const EdgeInsets.only(bottom: 22),
                                    child: Column(
                                      crossAxisAlignment:
                                          CrossAxisAlignment.start,
                                      children: [
                                        Text(
                                          section.title,
                                          style: GoogleFonts.spaceGrotesk(
                                            fontSize: 17,
                                            fontWeight: FontWeight.w600,
                                            color: Colors.white,
                                          ),
                                        ),
                                        const SizedBox(height: 8),
                                        Text(
                                          section.content,
                                          style: GoogleFonts.outfit(
                                            fontSize: 14.5,
                                            height: 1.6,
                                            color: DaiChainColors.mist,
                                          ),
                                        ),
                                      ],
                                    ),
                                  );
                                }),
                              ],
                            ),
                          ),
                          const SizedBox(height: 24),
                          const LegalFooter(),
                          const SizedBox(height: 24),
                        ],
                      ),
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
