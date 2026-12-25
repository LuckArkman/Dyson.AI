import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../data/repositories/contacts_repository.dart';
import '../../../domain/contacts/contact.dart';
import '../../../ui/theme/daichain_theme.dart';
import 'contact_form_dialog.dart';

/// Diálogo seletor de contatos para fluxos de envio e pagamento (C01 • Sprint 30).
class ContactPickerDialog extends ConsumerStatefulWidget {
  const ContactPickerDialog({super.key});

  /// Abre o modal de seleção e retorna o contato escolhido (ou null se cancelado).
  static Future<Contact?> show(BuildContext context) {
    return showDialog<Contact>(
      context: context,
      barrierDismissible: true,
      builder: (ctx) => const ContactPickerDialog(),
    );
  }

  @override
  ConsumerState<ContactPickerDialog> createState() => _ContactPickerDialogState();
}

class _ContactPickerDialogState extends ConsumerState<ContactPickerDialog> {
  final _searchController = TextEditingController();
  String _query = '';

  @override
  void dispose() {
    _searchController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final contactsState = ref.watch(contactsStateProvider);
    final allContacts = contactsState.contacts;

    final filtered = _query.trim().isEmpty
        ? allContacts
        : allContacts.where((c) {
            final q = _query.trim().toLowerCase();
            return c.name.toLowerCase().contains(q) ||
                c.address.toLowerCase().contains(q) ||
                (c.notes?.toLowerCase().contains(q) ?? false);
          }).toList();

    return Dialog(
      backgroundColor: DaiChainColors.slateMid,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(20),
        side: BorderSide(color: Colors.white.withValues(alpha: 0.15)),
      ),
      insetPadding: const EdgeInsets.symmetric(horizontal: 20, vertical: 24),
      child: Container(
        width: 520,
        height: 560,
        padding: const EdgeInsets.all(24),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Cabeçalho
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Row(
                  children: [
                    Container(
                      padding: const EdgeInsets.all(10),
                      decoration: BoxDecoration(
                        color: DaiChainColors.gold.withValues(alpha: 0.15),
                        borderRadius: BorderRadius.circular(12),
                      ),
                      child: const Icon(
                        Icons.contacts_rounded,
                        color: DaiChainColors.goldSoft,
                        size: 24,
                      ),
                    ),
                    const SizedBox(width: 12),
                    Text(
                      'Selecionar Contato',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 20,
                        fontWeight: FontWeight.bold,
                        color: Colors.white,
                      ),
                    ),
                  ],
                ),
                IconButton(
                  icon: const Icon(Icons.close_rounded, color: DaiChainColors.mist),
                  onPressed: () => Navigator.of(context).pop(),
                ),
              ],
            ),
            const SizedBox(height: 16),

            // Barra de busca + botão Adicionar
            Row(
              children: [
                Expanded(
                  child: TextField(
                    key: const Key('contact_picker_search_input'),
                    controller: _searchController,
                    style: GoogleFonts.outfit(color: Colors.white, fontSize: 14),
                    decoration: InputDecoration(
                      hintText: 'Buscar por nome ou endereço...',
                      hintStyle: GoogleFonts.outfit(color: DaiChainColors.mist.withValues(alpha: 0.5)),
                      prefixIcon: const Icon(Icons.search_rounded, color: DaiChainColors.mist, size: 20),
                      suffixIcon: _query.isNotEmpty
                          ? IconButton(
                              icon: const Icon(Icons.clear_rounded, size: 18),
                              onPressed: () {
                                _searchController.clear();
                                setState(() => _query = '');
                              },
                            )
                          : null,
                      filled: true,
                      fillColor: DaiChainColors.slate.withValues(alpha: 0.6),
                      contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                      border: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(12),
                        borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.12)),
                      ),
                    ),
                    onChanged: (val) {
                      setState(() => _query = val);
                    },
                  ),
                ),
                const SizedBox(width: 10),
                IconButton(
                  key: const Key('contact_picker_add_new_button'),
                  tooltip: 'Adicionar novo contato',
                  style: IconButton.styleFrom(
                    backgroundColor: DaiChainColors.gold.withValues(alpha: 0.2),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                    padding: const EdgeInsets.all(12),
                  ),
                  icon: const Icon(Icons.person_add_alt_1_rounded, color: DaiChainColors.goldSoft),
                  onPressed: () async {
                    final navigator = Navigator.of(context);
                    final created = await ContactFormDialog.show(context);
                    if (created != null && mounted) {
                      navigator.pop(created);
                    }
                  },
                ),
              ],
            ),
            const SizedBox(height: 16),

            // Lista de contatos
            Expanded(
              child: contactsState.isLoading
                  ? const Center(
                      child: CircularProgressIndicator(color: DaiChainColors.gold),
                    )
                  : filtered.isEmpty
                      ? Center(
                          child: Column(
                            mainAxisAlignment: MainAxisAlignment.center,
                            children: [
                              Icon(
                                Icons.person_search_rounded,
                                size: 48,
                                color: DaiChainColors.mist.withValues(alpha: 0.4),
                              ),
                              const SizedBox(height: 12),
                              Text(
                                _query.isEmpty
                                    ? 'Nenhum contato cadastrado ainda.'
                                    : 'Nenhum contato encontrado para "$_query".',
                                style: GoogleFonts.outfit(
                                  color: DaiChainColors.mist,
                                  fontSize: 14,
                                ),
                                textAlign: TextAlign.center,
                              ),
                              const SizedBox(height: 16),
                              ElevatedButton.icon(
                                style: ElevatedButton.styleFrom(
                                  backgroundColor: DaiChainColors.gold,
                                  foregroundColor: DaiChainColors.slate,
                                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                                ),
                                icon: const Icon(Icons.add_rounded),
                                label: const Text('Cadastrar Contato'),
                                onPressed: () async {
                                  final navigator = Navigator.of(context);
                                  final created = await ContactFormDialog.show(context);
                                  if (created != null && mounted) {
                                    navigator.pop(created);
                                  }
                                },
                              ),
                            ],
                          ),
                        )
                      : ListView.separated(
                          itemCount: filtered.length,
                          separatorBuilder: (_, _) => const SizedBox(height: 8),
                          itemBuilder: (context, index) {
                            final contact = filtered[index];
                            return Material(
                              color: Colors.transparent,
                              child: InkWell(
                                key: Key('contact_item_${contact.id}'),
                                borderRadius: BorderRadius.circular(14),
                                hoverColor: Colors.white.withValues(alpha: 0.05),
                                onTap: () {
                                  Navigator.of(context).pop(contact);
                                },
                                child: Container(
                                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                                  decoration: BoxDecoration(
                                    color: DaiChainColors.slate.withValues(alpha: 0.45),
                                    borderRadius: BorderRadius.circular(14),
                                    border: Border.all(
                                      color: contact.favorite
                                          ? DaiChainColors.gold.withValues(alpha: 0.4)
                                          : Colors.white.withValues(alpha: 0.08),
                                    ),
                                  ),
                                  child: Row(
                                    children: [
                                      CircleAvatar(
                                        radius: 20,
                                        backgroundColor: contact.favorite
                                            ? DaiChainColors.gold.withValues(alpha: 0.25)
                                            : DaiChainColors.slateMid,
                                        child: Text(
                                          contact.name.isNotEmpty
                                              ? contact.name[0].toUpperCase()
                                              : '?',
                                          style: GoogleFonts.spaceGrotesk(
                                            color: contact.favorite
                                                ? DaiChainColors.goldSoft
                                                : Colors.white,
                                            fontWeight: FontWeight.bold,
                                          ),
                                        ),
                                      ),
                                      const SizedBox(width: 14),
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
                                                      color: Colors.white,
                                                      fontWeight: FontWeight.w600,
                                                      fontSize: 15,
                                                    ),
                                                    overflow: TextOverflow.ellipsis,
                                                  ),
                                                ),
                                                if (contact.favorite) ...[
                                                  const SizedBox(width: 6),
                                                  const Icon(
                                                    Icons.star_rounded,
                                                    color: DaiChainColors.gold,
                                                    size: 16,
                                                  ),
                                                ],
                                              ],
                                            ),
                                            const SizedBox(height: 4),
                                            Text(
                                              contact.shortAddress,
                                              style: GoogleFonts.spaceGrotesk(
                                                color: DaiChainColors.mist,
                                                fontSize: 13,
                                              ),
                                            ),
                                            if (contact.notes != null && contact.notes!.isNotEmpty) ...[
                                              const SizedBox(height: 2),
                                              Text(
                                                contact.notes!,
                                                style: GoogleFonts.outfit(
                                                  color: DaiChainColors.mist.withValues(alpha: 0.7),
                                                  fontSize: 12,
                                                ),
                                                maxLines: 1,
                                                overflow: TextOverflow.ellipsis,
                                              ),
                                            ],
                                          ],
                                        ),
                                      ),
                                      const Icon(
                                        Icons.arrow_forward_ios_rounded,
                                        color: DaiChainColors.goldSoft,
                                        size: 16,
                                      ),
                                    ],
                                  ),
                                ),
                              ),
                            );
                          },
                        ),
            ),
          ],
        ),
      ),
    );
  }
}
