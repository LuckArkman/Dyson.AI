import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../data/repositories/contacts_repository.dart';
import '../../../domain/contacts/contact.dart';
import '../../../domain/wallet/transfer_models.dart';
import '../../../ui/components/primary_button.dart';
import '../../../ui/theme/daichain_theme.dart';

/// Modal para criar ou editar um Contato no Address Book (C01).
class ContactFormDialog extends ConsumerStatefulWidget {
  const ContactFormDialog({
    super.key,
    this.existingContact,
    this.initialAddress,
  });

  final Contact? existingContact;
  final String? initialAddress;

  /// Exibe o diálogo de formulário de contato.
  static Future<Contact?> show(
    BuildContext context, {
    Contact? existingContact,
    String? initialAddress,
  }) {
    return showDialog<Contact>(
      context: context,
      barrierDismissible: true,
      builder: (ctx) => ContactFormDialog(
        existingContact: existingContact,
        initialAddress: initialAddress,
      ),
    );
  }

  @override
  ConsumerState<ContactFormDialog> createState() => _ContactFormDialogState();
}

class _ContactFormDialogState extends ConsumerState<ContactFormDialog> {
  final _formKey = GlobalKey<FormState>();
  late final TextEditingController _nameController;
  late final TextEditingController _addressController;
  late final TextEditingController _notesController;
  late bool _favorite;
  bool _isSubmitting = false;
  String? _errorBanner;

  @override
  void initState() {
    super.initState();
    final existing = widget.existingContact;
    _nameController = TextEditingController(text: existing?.name ?? '');
    _addressController = TextEditingController(
      text: existing?.address ?? widget.initialAddress ?? '',
    );
    _notesController = TextEditingController(text: existing?.notes ?? '');
    _favorite = existing?.favorite ?? false;
  }

  @override
  void dispose() {
    _nameController.dispose();
    _addressController.dispose();
    _notesController.dispose();
    super.dispose();
  }

  Future<void> _handleSave() async {
    setState(() {
      _errorBanner = null;
    });

    if (!_formKey.currentState!.validate()) {
      return;
    }

    final name = _nameController.text.trim();
    final address = _addressController.text.trim();
    final notes = _notesController.text.trim().isEmpty ? null : _notesController.text.trim();

    setState(() {
      _isSubmitting = true;
    });

    try {
      final id = widget.existingContact?.id ?? generateIdempotencyKey();
      final contact = Contact(
        id: id,
        name: name,
        address: address,
        notes: notes,
        favorite: _favorite,
        createdAt: widget.existingContact?.createdAt,
      );

      await ref.read(contactsStateProvider.notifier).saveContact(contact);
      if (mounted) {
        Navigator.of(context).pop(contact);
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _errorBanner = 'Erro ao salvar contato: $e';
          _isSubmitting = false;
        });
      }
    }
  }

  Future<void> _handleDelete() async {
    final existing = widget.existingContact;
    if (existing == null) return;

    final confirmed = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: DaiChainColors.slateMid,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
        title: Text(
          'Remover Contato',
          style: GoogleFonts.spaceGrotesk(color: Colors.white, fontWeight: FontWeight.bold),
        ),
        content: Text(
          'Deseja realmente remover o contato "${existing.name}" do seu catálogo?',
          style: GoogleFonts.outfit(color: DaiChainColors.mist),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(false),
            child: const Text('Cancelar', style: TextStyle(color: DaiChainColors.mist)),
          ),
          ElevatedButton(
            key: const Key('confirm_delete_contact_button'),
            style: ElevatedButton.styleFrom(
              backgroundColor: DaiChainColors.danger,
              foregroundColor: Colors.white,
            ),
            onPressed: () => Navigator.of(ctx).pop(true),
            child: const Text('Excluir'),
          ),
        ],
      ),
    );

    if (confirmed != true || !mounted) return;

    setState(() {
      _isSubmitting = true;
    });

    try {
      await ref.read(contactsStateProvider.notifier).deleteContact(existing.id);
      if (mounted) {
        Navigator.of(context).pop();
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _errorBanner = 'Erro ao excluir contato: $e';
          _isSubmitting = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final isEditing = widget.existingContact != null;

    return Dialog(
      backgroundColor: DaiChainColors.slateMid,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(20),
        side: BorderSide(color: Colors.white.withValues(alpha: 0.15)),
      ),
      insetPadding: const EdgeInsets.symmetric(horizontal: 20, vertical: 24),
      child: Container(
        width: 520,
        padding: const EdgeInsets.all(28),
        child: SingleChildScrollView(
          child: Form(
            key: _formKey,
            child: Column(
              mainAxisSize: MainAxisSize.min,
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
                            Icons.contact_mail_rounded,
                            color: DaiChainColors.goldSoft,
                            size: 24,
                          ),
                        ),
                        const SizedBox(width: 14),
                        Text(
                          isEditing ? 'Editar Contato' : 'Novo Contato',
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
                const SizedBox(height: 20),

                if (_errorBanner != null) ...[
                  Container(
                    padding: const EdgeInsets.all(12),
                    margin: const EdgeInsets.only(bottom: 16),
                    decoration: BoxDecoration(
                      color: DaiChainColors.danger.withValues(alpha: 0.15),
                      borderRadius: BorderRadius.circular(10),
                      border: Border.all(color: DaiChainColors.danger.withValues(alpha: 0.4)),
                    ),
                    child: Text(
                      _errorBanner!,
                      style: GoogleFonts.outfit(color: DaiChainColors.danger, fontSize: 13),
                    ),
                  ),
                ],

                // Campo Nome
                Text(
                  'Nome ou Identificador *',
                  style: GoogleFonts.outfit(
                    fontSize: 13,
                    fontWeight: FontWeight.w600,
                    color: DaiChainColors.mist,
                  ),
                ),
                const SizedBox(height: 8),
                TextFormField(
                  key: const Key('contact_name_input'),
                  controller: _nameController,
                  style: GoogleFonts.outfit(color: Colors.white, fontSize: 15),
                  decoration: InputDecoration(
                    hintText: 'Ex: Alice Nakamoto, Tesouraria, etc.',
                    hintStyle: GoogleFonts.outfit(color: DaiChainColors.mist.withValues(alpha: 0.4)),
                    prefixIcon: const Icon(Icons.person_outline_rounded, color: DaiChainColors.mist),
                    filled: true,
                    fillColor: DaiChainColors.slate.withValues(alpha: 0.6),
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(12),
                      borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.15)),
                    ),
                  ),
                  validator: (value) {
                    if (value == null || value.trim().isEmpty) {
                      return 'O nome do contato é obrigatório.';
                    }
                    return null;
                  },
                ),
                const SizedBox(height: 18),

                // Campo Endereço EVM
                Text(
                  'Endereço EVM (0x...) *',
                  style: GoogleFonts.outfit(
                    fontSize: 13,
                    fontWeight: FontWeight.w600,
                    color: DaiChainColors.mist,
                  ),
                ),
                const SizedBox(height: 8),
                TextFormField(
                  key: const Key('contact_address_input'),
                  controller: _addressController,
                  style: GoogleFonts.spaceGrotesk(color: Colors.white, fontSize: 14),
                  decoration: InputDecoration(
                    hintText: '0x1234...5678 (42 caracteres hexadecimais)',
                    hintStyle: GoogleFonts.spaceGrotesk(color: DaiChainColors.mist.withValues(alpha: 0.4)),
                    prefixIcon: const Icon(Icons.wallet_rounded, color: DaiChainColors.mist),
                    suffixIcon: IconButton(
                      icon: const Icon(Icons.paste_rounded, color: DaiChainColors.goldSoft, size: 20),
                      tooltip: 'Colar da área de transferência',
                      onPressed: () async {
                        final data = await Clipboard.getData(Clipboard.kTextPlain);
                        if (data?.text != null) {
                          _addressController.text = data!.text!.trim();
                        }
                      },
                    ),
                    filled: true,
                    fillColor: DaiChainColors.slate.withValues(alpha: 0.6),
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(12),
                      borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.15)),
                    ),
                  ),
                  validator: (value) {
                    if (value == null || value.trim().isEmpty) {
                      return 'O endereço EVM é obrigatório.';
                    }
                    if (!isValidEvmAddress(value.trim())) {
                      return 'Endereço EVM inválido (deve iniciar com 0x seguido de 40 dígitos hexadecimais).';
                    }
                    return null;
                  },
                ),
                const SizedBox(height: 18),

                // Campo Notas Opcionais
                Text(
                  'Notas ou Descrição (Opcional)',
                  style: GoogleFonts.outfit(
                    fontSize: 13,
                    fontWeight: FontWeight.w600,
                    color: DaiChainColors.mist,
                  ),
                ),
                const SizedBox(height: 8),
                TextFormField(
                  key: const Key('contact_notes_input'),
                  controller: _notesController,
                  maxLines: 2,
                  style: GoogleFonts.outfit(color: Colors.white, fontSize: 14),
                  decoration: InputDecoration(
                    hintText: 'Ex: Carteira de poupança, nó de staking...',
                    hintStyle: GoogleFonts.outfit(color: DaiChainColors.mist.withValues(alpha: 0.4)),
                    prefixIcon: const Icon(Icons.note_alt_outlined, color: DaiChainColors.mist),
                    filled: true,
                    fillColor: DaiChainColors.slate.withValues(alpha: 0.6),
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(12),
                      borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.15)),
                    ),
                  ),
                ),
                const SizedBox(height: 16),

                // Switch Favorito
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                  decoration: BoxDecoration(
                    color: DaiChainColors.slate.withValues(alpha: 0.4),
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
                  ),
                  child: Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Row(
                        children: [
                          Icon(
                            _favorite ? Icons.star_rounded : Icons.star_outline_rounded,
                            color: _favorite ? DaiChainColors.gold : DaiChainColors.mist,
                            size: 24,
                          ),
                          const SizedBox(width: 10),
                          Text(
                            'Marcar como Favorito',
                            style: GoogleFonts.outfit(
                              color: Colors.white,
                              fontWeight: FontWeight.w500,
                              fontSize: 14,
                            ),
                          ),
                        ],
                      ),
                      Switch(
                        key: const Key('contact_favorite_switch'),
                        value: _favorite,
                        activeThumbColor: DaiChainColors.gold,
                        onChanged: (val) {
                          setState(() {
                            _favorite = val;
                          });
                        },
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 24),

                // Botões de Ação
                Row(
                  children: [
                    if (isEditing) ...[
                      OutlinedButton.icon(
                        key: const Key('contact_delete_button'),
                        style: OutlinedButton.styleFrom(
                          foregroundColor: DaiChainColors.danger,
                          side: BorderSide(color: DaiChainColors.danger.withValues(alpha: 0.5)),
                          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
                          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                        ),
                        icon: const Icon(Icons.delete_outline_rounded, size: 18),
                        label: const Text('Excluir'),
                        onPressed: _isSubmitting ? null : _handleDelete,
                      ),
                      const SizedBox(width: 12),
                    ],
                    Expanded(
                      child: PrimaryButton(
                        key: const Key('contact_save_button'),
                        label: isEditing ? 'Atualizar Contato' : 'Salvar Contato',
                        loading: _isSubmitting,
                        onPressed: _isSubmitting ? null : _handleSave,
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
