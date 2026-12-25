import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:qr_flutter/qr_flutter.dart';

import '../../core/money/amount_cents.dart';
import '../../data/repositories/wallet_repository.dart';
import '../../domain/wallet/transfer_models.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página de Recebimento de Criptoativos com QR Code e URI compartilhável (W06 • Sprint 14).
/// Suporta valor dinâmico solicitado embutido na URI `daichain:`.
class ReceivePage extends ConsumerStatefulWidget {
  const ReceivePage({super.key});

  @override
  ConsumerState<ReceivePage> createState() => _ReceivePageState();
}

class _ReceivePageState extends ConsumerState<ReceivePage> {
  final _amountController = TextEditingController();
  final _notesController = TextEditingController();

  int? _requestedAmountCents;
  String? _requestedNotes;

  @override
  void dispose() {
    _amountController.dispose();
    _notesController.dispose();
    super.dispose();
  }

  void _copyToClipboard(String text, {String message = 'Copiado para a área de transferência!'}) {
    Clipboard.setData(ClipboardData(text: text));
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Row(
          children: [
            const Icon(Icons.check_circle_rounded, color: DaiChainColors.success, size: 20),
            const SizedBox(width: 10),
            Expanded(
              child: Text(
                message,
                style: GoogleFonts.outfit(color: Colors.white),
              ),
            ),
          ],
        ),
        backgroundColor: DaiChainColors.slateMid,
        duration: const Duration(seconds: 2),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final walletState = ref.watch(walletStateProvider);
    final address = walletState.address ?? '';

    final daiChainUri = DaiChainUri(
      address: address,
      amountCents: _requestedAmountCents,
      notes: _requestedNotes,
    );
    final uriString = daiChainUri.toUriString();
    final shareUrl = daiChainUri.toShareUrl();

    return SingleChildScrollView(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 32),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 580),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Barra de navegação superior
              Row(
                children: [
                  IconButton(
                    key: const Key('receive_back_button'),
                    icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                    tooltip: 'Voltar para a Carteira',
                    onPressed: () => context.go('/wallet'),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    'Receber Criptoativos',
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 22,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 24),

              GlassPanel(
                padding: const EdgeInsets.all(28),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.center,
                  children: [
                    // Badge da Rede
                    Container(
                      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
                      decoration: BoxDecoration(
                        color: DaiChainColors.gold.withValues(alpha: 0.15),
                        borderRadius: BorderRadius.circular(20),
                        border: Border.all(color: DaiChainColors.gold.withValues(alpha: 0.35)),
                      ),
                      child: Text(
                        'REDE DAI CHAIN (Chain ID: 0xAE7)',
                        style: GoogleFonts.outfit(
                          fontSize: 12,
                          fontWeight: FontWeight.bold,
                          color: DaiChainColors.goldSoft,
                        ),
                      ),
                    ),
                    const SizedBox(height: 20),

                    // QR Code renderizado via qr_flutter
                    Container(
                      padding: const EdgeInsets.all(16),
                      decoration: BoxDecoration(
                        color: Colors.white,
                        borderRadius: BorderRadius.circular(20),
                        boxShadow: [
                          BoxShadow(
                            color: Colors.black.withValues(alpha: 0.25),
                            blurRadius: 16,
                            offset: const Offset(0, 6),
                          ),
                        ],
                      ),
                      child: QrImageView(
                        key: ValueKey('receive_qr_$uriString'),
                        data: uriString,
                        semanticsLabel: uriString,
                        version: QrVersions.auto,
                        size: 220,
                        backgroundColor: Colors.white,
                        eyeStyle: const QrEyeStyle(
                          eyeShape: QrEyeShape.square,
                          color: Color(0xFF0F172A),
                        ),
                        dataModuleStyle: const QrDataModuleStyle(
                          dataModuleShape: QrDataModuleShape.square,
                          color: Color(0xFF0F172A),
                        ),
                      ),
                    ),
                    const SizedBox(height: 20),

                    // Endereço público com botão de cópia
                    Text(
                      'Seu Endereço Público',
                      style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
                    ),
                    const SizedBox(height: 8),
                    Container(
                      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                      decoration: BoxDecoration(
                        color: DaiChainColors.slate.withValues(alpha: 0.5),
                        borderRadius: BorderRadius.circular(12),
                        border: Border.all(color: Colors.white.withValues(alpha: 0.1)),
                      ),
                      child: Row(
                        children: [
                          Expanded(
                            child: Text(
                              address.isEmpty ? 'Nenhuma carteira ativa' : address,
                              key: const Key('receive_address_text'),
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 13,
                                color: Colors.white,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ),
                          const SizedBox(width: 8),
                          IconButton(
                            key: const Key('receive_copy_address_button'),
                            icon: const Icon(Icons.copy_rounded, color: DaiChainColors.goldSoft, size: 20),
                            tooltip: 'Copiar Endereço',
                            onPressed: address.isEmpty
                                ? null
                                : () => _copyToClipboard(address, message: 'Endereço copiado!'),
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(height: 24),

                    // Seção Expansível: Solicitar Valor Específico
                    Material(
                      type: MaterialType.transparency,
                      child: Theme(
                        data: Theme.of(context).copyWith(dividerColor: Colors.transparent),
                        child: ExpansionTile(
                          title: Text(
                            'Solicitar Valor Específico (Opcional)',
                            style: GoogleFonts.outfit(
                              fontSize: 14,
                              fontWeight: FontWeight.w600,
                              color: DaiChainColors.goldSoft,
                            ),
                          ),
                          leading: const Icon(Icons.attach_money_rounded, color: DaiChainColors.goldSoft),
                        children: [
                          Padding(
                            padding: const EdgeInsets.only(top: 8, bottom: 16),
                            child: Column(
                              children: [
                                TextField(
                                  key: const Key('receive_amount_input'),
                                  controller: _amountController,
                                  keyboardType: const TextInputType.numberWithOptions(decimal: true),
                                  style: GoogleFonts.spaceGrotesk(color: Colors.white, fontSize: 14),
                                  decoration: InputDecoration(
                                    labelText: 'Valor Solicitado (DTC)',
                                    labelStyle: GoogleFonts.outfit(color: DaiChainColors.mist),
                                    hintText: 'Ex: 100,50',
                                    filled: true,
                                    fillColor: DaiChainColors.slate.withValues(alpha: 0.4),
                                    border: OutlineInputBorder(
                                      borderRadius: BorderRadius.circular(12),
                                    ),
                                  ),
                                  onChanged: (text) {
                                    setState(() {
                                      _requestedAmountCents =
                                          text.trim().isEmpty ? null : AmountCents.parseToCents(text);
                                    });
                                  },
                                ),
                                const SizedBox(height: 12),
                                TextField(
                                  key: const Key('receive_notes_input'),
                                  controller: _notesController,
                                  style: GoogleFonts.outfit(color: Colors.white, fontSize: 14),
                                  decoration: InputDecoration(
                                    labelText: 'Descrição / Motivo',
                                    labelStyle: GoogleFonts.outfit(color: DaiChainColors.mist),
                                    hintText: 'Ex: Almoço de negócios',
                                    filled: true,
                                    fillColor: DaiChainColors.slate.withValues(alpha: 0.4),
                                    border: OutlineInputBorder(
                                      borderRadius: BorderRadius.circular(12),
                                    ),
                                  ),
                                  onChanged: (text) {
                                    setState(() {
                                      _requestedNotes = text.trim().isEmpty ? null : text.trim();
                                    });
                                  },
                                ),
                              ],
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                    const SizedBox(height: 16),

                    // Botão Copiar Link de Pagamento / URI
                    PrimaryButton(
                      key: const Key('receive_copy_link_button'),
                      label: 'Copiar Link / URI de Pagamento',
                      icon: Icons.link_rounded,
                      onPressed: address.isEmpty
                          ? null
                          : () => _copyToClipboard(
                                shareUrl,
                                message: 'Link de pagamento copiado com sucesso!',
                              ),
                    ),
                    const SizedBox(height: 16),

                    // Disclaimer de Segurança
                    Container(
                      padding: const EdgeInsets.all(12),
                      decoration: BoxDecoration(
                        color: DaiChainColors.slate.withValues(alpha: 0.3),
                        borderRadius: BorderRadius.circular(10),
                      ),
                      child: Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          const Icon(Icons.info_outline_rounded, size: 16, color: DaiChainColors.mist),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              'Envie exclusivamente ativos suportados (DTC nativo, ETH, USDT, USDC) nesta rede. O envio para redes incorretas pode resultar em perda permanente.',
                              style: GoogleFonts.outfit(fontSize: 11, color: DaiChainColors.mist),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
