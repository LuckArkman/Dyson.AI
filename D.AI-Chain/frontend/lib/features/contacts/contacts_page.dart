import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../data/repositories/contacts_repository.dart';
import '../../domain/contacts/contact.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/theme/daichain_theme.dart';
import 'widgets/contact_form_dialog.dart';

/// Página de Gerenciamento de Contatos / Address Book (C01 • Sprint 30).
class ContactsPage extends ConsumerWidget {
  const ContactsPage({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final contactsState = ref.watch(contactsStateProvider);
    final notifier = ref.read(contactsStateProvider.notifier);
    final displayed = contactsState.displayedContacts;
    final totalCount = contactsState.contacts.length;
    final favCount = contactsState.contacts.where((c) => c.favorite).length;

    return Scaffold(
      backgroundColor: DaiChainColors.slate,
      body: Container(
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: Column(
            children: [
              // Barra de Navegação Superior
              _buildTopBar(context, ref),

              // Conteúdo Principal
              Expanded(
                child: SingleChildScrollView(
                  padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 20),
                  child: Center(
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 1040),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          // Painel de Cabeçalho / Estatísticas
                          _buildHeaderBanner(context, totalCount, favCount),
                          const SizedBox(height: 20),

                          // Barra de Filtros e Busca
                          _buildFilterBar(context, ref, contactsState, notifier),
                          const SizedBox(height: 20),

                          // Lista de Contatos ou Estados
                          if (contactsState.isLoading) ...[
                            const SizedBox(height: 100),
                            const Center(
                              child: CircularProgressIndicator(color: DaiChainColors.gold),
                            ),
                          ] else if (displayed.isEmpty) ...[
                            _buildEmptyState(context, contactsState.searchQuery, contactsState.showOnlyFavorites),
                          ] else ...[
                            ListView.separated(
                              shrinkWrap: true,
                              physics: const NeverScrollableScrollPhysics(),
                              itemCount: displayed.length,
                              separatorBuilder: (_, _) => const SizedBox(height: 12),
                              itemBuilder: (context, index) {
                                final contact = displayed[index];
                                return _buildContactCard(context, ref, contact);
                              },
                            ),
                          ],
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

  Widget _buildTopBar(BuildContext context, WidgetRef ref) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 14),
      decoration: BoxDecoration(
        color: DaiChainColors.slateMid.withValues(alpha: 0.9),
        border: Border(
          bottom: BorderSide(color: Colors.white.withValues(alpha: 0.1)),
        ),
      ),
      child: Row(
        children: [
          IconButton(
            icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
            tooltip: 'Voltar',
            onPressed: () {
              if (Navigator.of(context).canPop()) {
                Navigator.of(context).pop();
              } else {
                context.go('/wallet');
              }
            },
          ),
          const SizedBox(width: 8),
          Text(
            'Catálogo de Contatos (Address Book)',
            style: GoogleFonts.spaceGrotesk(
              fontSize: 18,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const Spacer(),
          ElevatedButton.icon(
            key: const Key('add_contact_button'),
            style: ElevatedButton.styleFrom(
              backgroundColor: DaiChainColors.gold,
              foregroundColor: DaiChainColors.slate,
              elevation: 0,
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
            ),
            icon: const Icon(Icons.add_rounded, size: 20),
            label: Text(
              'Novo Contato',
              style: GoogleFonts.outfit(fontWeight: FontWeight.bold),
            ),
            onPressed: () => ContactFormDialog.show(context),
          ),
        ],
      ),
    );
  }

  Widget _buildHeaderBanner(BuildContext context, int total, int favorites) {
    return GlassPanel(
      padding: const EdgeInsets.all(24),
      child: Row(
        children: [
          Container(
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: DaiChainColors.gold.withValues(alpha: 0.15),
              borderRadius: BorderRadius.circular(16),
              border: Border.all(color: DaiChainColors.gold.withValues(alpha: 0.3)),
            ),
            child: const Icon(
              Icons.perm_contact_calendar_rounded,
              color: DaiChainColors.goldSoft,
              size: 32,
            ),
          ),
          const SizedBox(width: 20),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Endereços Salvos & Favoritos',
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 20,
                    fontWeight: FontWeight.bold,
                    color: Colors.white,
                  ),
                ),
                const SizedBox(height: 4),
                Text(
                  'Gerencie com segurança os endereços EVM frequentes para transferências instantâneas e sem erro de digitação.',
                  style: GoogleFonts.outfit(
                    fontSize: 13,
                    color: DaiChainColors.mist,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(width: 16),
          _buildStatPill('Total', total.toString(), Icons.people_outline_rounded),
          const SizedBox(width: 12),
          _buildStatPill('Favoritos', favorites.toString(), Icons.star_rounded, isGold: true),
        ],
      ),
    );
  }

  Widget _buildStatPill(String label, String value, IconData icon, {bool isGold = false}) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
      decoration: BoxDecoration(
        color: DaiChainColors.slate.withValues(alpha: 0.6),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(
          color: isGold ? DaiChainColors.gold.withValues(alpha: 0.3) : Colors.white.withValues(alpha: 0.08),
        ),
      ),
      child: Column(
        children: [
          Row(
            children: [
              Icon(icon, size: 14, color: isGold ? DaiChainColors.gold : DaiChainColors.mist),
              const SizedBox(width: 4),
              Text(
                label,
                style: GoogleFonts.outfit(fontSize: 11, color: DaiChainColors.mist),
              ),
            ],
          ),
          const SizedBox(height: 2),
          Text(
            value,
            style: GoogleFonts.spaceGrotesk(
              fontSize: 18,
              fontWeight: FontWeight.bold,
              color: isGold ? DaiChainColors.goldSoft : Colors.white,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildFilterBar(
    BuildContext context,
    WidgetRef ref,
    ContactsState state,
    ContactsNotifier notifier,
  ) {
    return GlassPanel(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
      child: Row(
        children: [
          Expanded(
            child: TextField(
              key: const Key('contacts_search_input'),
              style: GoogleFonts.outfit(color: Colors.white, fontSize: 14),
              decoration: InputDecoration(
                hintText: 'Pesquisar por nome, endereço EVM ou notas...',
                hintStyle: GoogleFonts.outfit(color: DaiChainColors.mist.withValues(alpha: 0.5)),
                prefixIcon: const Icon(Icons.search_rounded, color: DaiChainColors.mist, size: 20),
                suffixIcon: state.searchQuery.isNotEmpty
                    ? IconButton(
                        icon: const Icon(Icons.clear_rounded, size: 18, color: DaiChainColors.mist),
                        onPressed: () => notifier.setSearchQuery(''),
                      )
                    : null,
                filled: true,
                fillColor: DaiChainColors.slate.withValues(alpha: 0.5),
                contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(10),
                  borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.1)),
                ),
              ),
              onChanged: notifier.setSearchQuery,
            ),
          ),
          const SizedBox(width: 12),
          FilterChip(
            key: const Key('filter_favorites_chip'),
            label: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(
                  state.showOnlyFavorites ? Icons.star_rounded : Icons.star_outline_rounded,
                  size: 16,
                  color: state.showOnlyFavorites ? DaiChainColors.gold : DaiChainColors.mist,
                ),
                const SizedBox(width: 6),
                const Text('Apenas Favoritos'),
              ],
            ),
            selected: state.showOnlyFavorites,
            selectedColor: DaiChainColors.gold.withValues(alpha: 0.25),
            backgroundColor: DaiChainColors.slate.withValues(alpha: 0.5),
            labelStyle: GoogleFonts.outfit(
              color: state.showOnlyFavorites ? DaiChainColors.goldSoft : Colors.white,
              fontWeight: state.showOnlyFavorites ? FontWeight.bold : FontWeight.normal,
            ),
            side: BorderSide(
              color: state.showOnlyFavorites
                  ? DaiChainColors.gold.withValues(alpha: 0.4)
                  : Colors.white.withValues(alpha: 0.1),
            ),
            onSelected: (_) => notifier.toggleFilterFavorites(),
          ),
        ],
      ),
    );
  }

  Widget _buildContactCard(BuildContext context, WidgetRef ref, Contact contact) {
    return GlassPanel(
      padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 16),
      child: Row(
        children: [
          // Avatar
          CircleAvatar(
            radius: 22,
            backgroundColor: contact.favorite
                ? DaiChainColors.gold.withValues(alpha: 0.25)
                : DaiChainColors.slateMid,
            child: Text(
              contact.name.isNotEmpty ? contact.name[0].toUpperCase() : '?',
              style: GoogleFonts.spaceGrotesk(
                fontSize: 16,
                fontWeight: FontWeight.bold,
                color: contact.favorite ? DaiChainColors.goldSoft : Colors.white,
              ),
            ),
          ),
          const SizedBox(width: 16),

          // Informações do Contato
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Flexible(
                      child: Text(
                        contact.name,
                        style: GoogleFonts.outfit(
                          fontSize: 16,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    IconButton(
                      icon: Icon(
                        contact.favorite ? Icons.star_rounded : Icons.star_outline_rounded,
                        color: contact.favorite ? DaiChainColors.gold : DaiChainColors.mist.withValues(alpha: 0.5),
                        size: 20,
                      ),
                      tooltip: contact.favorite ? 'Remover dos favoritos' : 'Adicionar aos favoritos',
                      onPressed: () {
                        ref.read(contactsStateProvider.notifier).toggleFavorite(contact.id);
                      },
                    ),
                  ],
                ),
                const SizedBox(height: 4),
                Row(
                  children: [
                    SelectableText(
                      contact.address,
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 13,
                        color: DaiChainColors.mist,
                      ),
                    ),
                    const SizedBox(width: 8),
                    IconButton(
                      icon: const Icon(Icons.copy_rounded, size: 16, color: DaiChainColors.goldSoft),
                      tooltip: 'Copiar Endereço',
                      padding: EdgeInsets.zero,
                      constraints: const BoxConstraints(),
                      onPressed: () {
                        Clipboard.setData(ClipboardData(text: contact.address));
                        ScaffoldMessenger.of(context).showSnackBar(
                          SnackBar(
                            content: Text('Endereço copiado: ${contact.shortAddress}'),
                            duration: const Duration(seconds: 2),
                          ),
                        );
                      },
                    ),
                  ],
                ),
                if (contact.notes != null && contact.notes!.isNotEmpty) ...[
                  const SizedBox(height: 6),
                  Text(
                    contact.notes!,
                    style: GoogleFonts.outfit(
                      fontSize: 12,
                      color: DaiChainColors.mist.withValues(alpha: 0.7),
                      fontStyle: FontStyle.italic,
                    ),
                  ),
                ],
              ],
            ),
          ),
          const SizedBox(width: 16),

          // Botões de Ação
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              OutlinedButton.icon(
                key: Key('edit_contact_${contact.id}'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: DaiChainColors.mist,
                  side: BorderSide(color: Colors.white.withValues(alpha: 0.15)),
                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                ),
                icon: const Icon(Icons.edit_outlined, size: 16),
                label: const Text('Editar'),
                onPressed: () => ContactFormDialog.show(context, existingContact: contact),
              ),
              const SizedBox(width: 8),
              ElevatedButton.icon(
                key: Key('send_to_contact_${contact.id}'),
                style: ElevatedButton.styleFrom(
                  backgroundColor: DaiChainColors.gold.withValues(alpha: 0.2),
                  foregroundColor: DaiChainColors.goldSoft,
                  elevation: 0,
                  side: BorderSide(color: DaiChainColors.gold.withValues(alpha: 0.4)),
                  padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                ),
                icon: const Icon(Icons.send_rounded, size: 16),
                label: Text(
                  'Enviar',
                  style: GoogleFonts.outfit(fontWeight: FontWeight.bold),
                ),
                onPressed: () {
                  // Redireciona para /wallet/send com o endereço pré-preenchido
                  context.push('/wallet/send?to=${Uri.encodeComponent(contact.address)}');
                },
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildEmptyState(BuildContext context, String query, bool onlyFavs) {
    return Center(
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 40),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Icon(
              Icons.contacts_outlined,
              size: 56,
              color: DaiChainColors.mist.withValues(alpha: 0.4),
            ),
            const SizedBox(height: 16),
            Text(
              onlyFavs
                  ? 'Nenhum contato marcado como favorito.'
                  : query.isNotEmpty
                      ? 'Nenhum contato encontrado para "$query".'
                      : 'Nenhum contato cadastrado no momento.',
              style: GoogleFonts.outfit(
                color: Colors.white,
                fontSize: 16,
                fontWeight: FontWeight.w500,
              ),
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 8),
            Text(
              'Salve os endereços dos destinatários para agilizar envios futuros.',
              style: GoogleFonts.outfit(
                color: DaiChainColors.mist,
                fontSize: 13,
              ),
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 20),
            ElevatedButton.icon(
              style: ElevatedButton.styleFrom(
                backgroundColor: DaiChainColors.gold,
                foregroundColor: DaiChainColors.slate,
                padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
              ),
              icon: const Icon(Icons.person_add_rounded),
              label: const Text('Adicionar Primeiro Contato'),
              onPressed: () => ContactFormDialog.show(context),
            ),
          ],
        ),
      ),
    );
  }
}
