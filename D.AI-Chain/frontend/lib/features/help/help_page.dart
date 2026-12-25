import 'package:flutter/material.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';
import 'faq_data.dart';

/// Página institucional de Ajuda, FAQ e Suporte Técnico (C04 • Sprint 32).
class HelpPage extends StatefulWidget {
  const HelpPage({super.key});

  @override
  State<HelpPage> createState() => _HelpPageState();
}

class _HelpPageState extends State<HelpPage> {
  final TextEditingController _searchController = TextEditingController();
  String _selectedCategory = 'Todas';
  String _searchQuery = '';

  @override
  void dispose() {
    _searchController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final filteredFaqs = FaqCatalog.filter(
      query: _searchQuery,
      category: _selectedCategory,
    );

    return Scaffold(
      backgroundColor: DaiChainColors.slate,
      body: Container(
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: Column(
            children: [
              // Cabeçalho Interno
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 16),
                child: Row(
                  children: [
                    IconButton(
                      tooltip: 'Voltar',
                      icon: const Icon(Icons.arrow_back, color: DaiChainColors.mist),
                      onPressed: () {
                        if (context.canPop()) {
                          context.pop();
                        } else {
                          context.go('/');
                        }
                      },
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'Central de Ajuda & FAQ',
                            style: GoogleFonts.outfit(
                              fontSize: 22,
                              fontWeight: FontWeight.bold,
                              color: DaiChainColors.mist,
                            ),
                          ),
                          Text(
                            'Dúvidas frequentes, segurança, conformidade e suporte na DAI Chain',
                            style: GoogleFonts.outfit(
                              fontSize: 13,
                              color: DaiChainColors.mist.withValues(alpha: 0.7),
                            ),
                          ),
                        ],
                      ),
                    ),
                    IconButton(
                      tooltip: 'Ir para Carteira',
                      icon: const Icon(Icons.account_balance_wallet_outlined, color: DaiChainColors.gold),
                      onPressed: () => context.go('/wallet'),
                    ),
                  ],
                ),
              ),
              Expanded(
                child: SingleChildScrollView(
                  padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 8),
                  child: Center(
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 860),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          // Card de Busca e Categorias
                          GlassPanel(
                            padding: const EdgeInsets.all(24),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  'Como podemos ajudar?',
                                  style: GoogleFonts.outfit(
                                    fontSize: 18,
                                    fontWeight: FontWeight.bold,
                                    color: DaiChainColors.gold,
                                  ),
                                ),
                                const SizedBox(height: 6),
                                Text(
                                  'Pesquise por termos como "seed phrase", "gás", "404", "taxas" ou filtre pelas categorias.',
                                  style: GoogleFonts.outfit(
                                    fontSize: 13,
                                    color: DaiChainColors.mist.withValues(alpha: 0.8),
                                  ),
                                ),
                                const SizedBox(height: 16),
                                TextField(
                                  key: const Key('help_search_field'),
                                  controller: _searchController,
                                  onChanged: (val) {
                                    setState(() {
                                      _searchQuery = val;
                                    });
                                  },
                                  style: const TextStyle(color: DaiChainColors.mist),
                                  decoration: InputDecoration(
                                    hintText: 'Buscar tópicos de ajuda...',
                                    hintStyle: TextStyle(
                                      color: DaiChainColors.mist.withValues(alpha: 0.5),
                                    ),
                                    prefixIcon: const Icon(Icons.search, color: DaiChainColors.gold),
                                    suffixIcon: _searchQuery.isNotEmpty
                                        ? IconButton(
                                            icon: const Icon(Icons.clear, color: DaiChainColors.mist),
                                            onPressed: () {
                                              _searchController.clear();
                                              setState(() {
                                                _searchQuery = '';
                                              });
                                            },
                                          )
                                        : null,
                                    filled: true,
                                    fillColor: DaiChainColors.slateMid.withValues(alpha: 0.5),
                                    border: OutlineInputBorder(
                                      borderRadius: BorderRadius.circular(12),
                                      borderSide: BorderSide(
                                        color: DaiChainColors.mist.withValues(alpha: 0.15),
                                      ),
                                    ),
                                    enabledBorder: OutlineInputBorder(
                                      borderRadius: BorderRadius.circular(12),
                                      borderSide: BorderSide(
                                        color: DaiChainColors.mist.withValues(alpha: 0.15),
                                      ),
                                    ),
                                    focusedBorder: OutlineInputBorder(
                                      borderRadius: BorderRadius.circular(12),
                                      borderSide: const BorderSide(color: DaiChainColors.gold),
                                    ),
                                  ),
                                ),
                                const SizedBox(height: 16),
                                // Chips de Categoria
                                SingleChildScrollView(
                                  scrollDirection: Axis.horizontal,
                                  child: Row(
                                    children: FaqCatalog.categories.map((cat) {
                                      final isSelected = _selectedCategory == cat;
                                      return Padding(
                                        padding: const EdgeInsets.only(right: 8),
                                        child: ChoiceChip(
                                          key: Key('category_chip_$cat'),
                                          label: Text(cat),
                                          selected: isSelected,
                                          selectedColor: DaiChainColors.deepTeal,
                                          backgroundColor: DaiChainColors.slateMid.withValues(alpha: 0.6),
                                          labelStyle: GoogleFonts.outfit(
                                            color: isSelected ? DaiChainColors.gold : DaiChainColors.mist.withValues(alpha: 0.8),
                                            fontWeight: isSelected ? FontWeight.bold : FontWeight.normal,
                                            fontSize: 13,
                                          ),
                                          shape: RoundedRectangleBorder(
                                            borderRadius: BorderRadius.circular(20),
                                            side: BorderSide(
                                              color: isSelected
                                                  ? DaiChainColors.gold
                                                  : DaiChainColors.mist.withValues(alpha: 0.15),
                                            ),
                                          ),
                                          onSelected: (selected) {
                                            if (selected) {
                                              setState(() {
                                                _selectedCategory = cat;
                                              });
                                            }
                                          },
                                        ),
                                      );
                                    }).toList(),
                                  ),
                                ),
                              ],
                            ),
                          ),
                          const SizedBox(height: 20),

                          // Lista de Perguntas
                          if (filteredFaqs.isEmpty)
                            GlassPanel(
                              padding: const EdgeInsets.symmetric(vertical: 40, horizontal: 24),
                              child: Column(
                                children: [
                                  const Icon(Icons.search_off_rounded, size: 48, color: DaiChainColors.mist),
                                  const SizedBox(height: 16),
                                  Text(
                                    'Nenhum artigo encontrado',
                                    style: GoogleFonts.outfit(
                                      fontSize: 18,
                                      fontWeight: FontWeight.bold,
                                      color: DaiChainColors.mist,
                                    ),
                                  ),
                                  const SizedBox(height: 8),
                                  Text(
                                    'Tente buscar por termos mais genéricos ou selecionar outra categoria.',
                                    style: GoogleFonts.outfit(
                                      fontSize: 13,
                                      color: DaiChainColors.mist.withValues(alpha: 0.7),
                                    ),
                                    textAlign: TextAlign.center,
                                  ),
                                ],
                              ),
                            )
                          else
                            ...filteredFaqs.map((faq) {
                              return Padding(
                                padding: const EdgeInsets.only(bottom: 12),
                                child: GlassPanel(
                                  padding: EdgeInsets.zero,
                                  child: Material(
                                    color: Colors.transparent,
                                    child: Theme(
                                      data: Theme.of(context).copyWith(
                                        dividerColor: Colors.transparent,
                                      ),
                                      child: ExpansionTile(
                                      key: Key('faq_tile_${faq.id}'),
                                      tilePadding: const EdgeInsets.symmetric(horizontal: 20, vertical: 8),
                                      leading: CircleAvatar(
                                        radius: 18,
                                        backgroundColor: DaiChainColors.gold.withValues(alpha: 0.12),
                                        child: const Icon(Icons.help_outline, size: 20, color: DaiChainColors.gold),
                                      ),
                                      title: Text(
                                        faq.question,
                                        style: GoogleFonts.outfit(
                                          fontWeight: FontWeight.w600,
                                          fontSize: 15,
                                          color: DaiChainColors.mist,
                                        ),
                                      ),
                                      subtitle: Padding(
                                        padding: const EdgeInsets.only(top: 4),
                                        child: Text(
                                          faq.category,
                                          style: GoogleFonts.outfit(
                                            color: DaiChainColors.goldSoft,
                                            fontSize: 11,
                                            fontWeight: FontWeight.w600,
                                          ),
                                        ),
                                      ),
                                      children: [
                                        Container(
                                          width: double.infinity,
                                          padding: const EdgeInsets.fromLTRB(20, 0, 20, 20),
                                          decoration: BoxDecoration(
                                            border: Border(
                                              top: BorderSide(
                                                color: DaiChainColors.mist.withValues(alpha: 0.1),
                                              ),
                                            ),
                                          ),
                                          child: Padding(
                                            padding: const EdgeInsets.only(top: 14),
                                            child: Text(
                                              faq.answer,
                                              style: GoogleFonts.outfit(
                                                color: DaiChainColors.mist.withValues(alpha: 0.85),
                                                fontSize: 13,
                                                height: 1.6,
                                              ),
                                            ),
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                ),
                              ),
                            );
                            }),

                          const SizedBox(height: 24),

                          // Card de Suporte e Contato
                          GlassPanel(
                            padding: const EdgeInsets.all(24),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Row(
                                  children: [
                                    const Icon(Icons.headset_mic_outlined, color: DaiChainColors.gold, size: 26),
                                    const SizedBox(width: 12),
                                    Text(
                                      'Ainda precisa de ajuda?',
                                      style: GoogleFonts.outfit(
                                        fontSize: 18,
                                        fontWeight: FontWeight.bold,
                                        color: DaiChainColors.mist,
                                      ),
                                    ),
                                  ],
                                ),
                                const SizedBox(height: 8),
                                Text(
                                  'Nossa equipe de suporte técnico e engenharia de consenso está à disposição para incidentes na rede ou problemas com a carteira.',
                                  style: GoogleFonts.outfit(
                                    fontSize: 13,
                                    color: DaiChainColors.mist.withValues(alpha: 0.8),
                                  ),
                                ),
                                const SizedBox(height: 20),
                                Wrap(
                                  spacing: 12,
                                  runSpacing: 12,
                                  children: [
                                    PrimaryButton(
                                      label: 'Status da Rede',
                                      icon: Icons.lan_outlined,
                                      onPressed: () => context.go('/network'),
                                    ),
                                    OutlinedButton.icon(
                                      style: OutlinedButton.styleFrom(
                                        foregroundColor: DaiChainColors.mist,
                                        side: BorderSide(color: DaiChainColors.mist.withValues(alpha: 0.3)),
                                        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                                        shape: RoundedRectangleBorder(
                                          borderRadius: BorderRadius.circular(10),
                                        ),
                                      ),
                                      icon: const Icon(Icons.gavel_outlined, size: 18),
                                      label: Text(
                                        'Termos & Políticas',
                                        style: GoogleFonts.outfit(fontSize: 13),
                                      ),
                                      onPressed: () => context.go('/legal'),
                                    ),
                                    OutlinedButton.icon(
                                      style: OutlinedButton.styleFrom(
                                        foregroundColor: DaiChainColors.mist,
                                        side: BorderSide(color: DaiChainColors.mist.withValues(alpha: 0.3)),
                                        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                                        shape: RoundedRectangleBorder(
                                          borderRadius: BorderRadius.circular(10),
                                        ),
                                      ),
                                      icon: const Icon(Icons.email_outlined, size: 18),
                                      label: Text(
                                        'suporte@daichain.org',
                                        style: GoogleFonts.outfit(fontSize: 13),
                                      ),
                                      onPressed: () {
                                        ScaffoldMessenger.of(context).showSnackBar(
                                          const SnackBar(
                                            content: Text('E-mail de suporte: suporte@daichain.org'),
                                            duration: Duration(seconds: 3),
                                          ),
                                        );
                                      },
                                    ),
                                  ],
                                ),
                              ],
                            ),
                          ),
                          const SizedBox(height: 32),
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
