import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../core/money/amount_cents.dart';
import '../../data/repositories/balance_repository.dart';
import '../../data/repositories/transfer_repository.dart';
import '../../data/repositories/wallet_repository.dart';
import '../../domain/wallet/portfolio_state.dart';
import '../../domain/wallet/transfer_models.dart';
import '../../l10n/app_localizations.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';
import '../contacts/widgets/contact_picker_dialog.dart';

/// Página de Envio de Ativos (W05 • Sprint 14 & C01 • Sprint 30).
/// Implementa fluxo guiado em 2 passos (Formulário -> Revisão) com duplicate submit lock,
/// seleção rápida de contatos e tela de recibo com hash da transação.
class SendPage extends ConsumerStatefulWidget {
  const SendPage({
    super.key,
    this.initialUri,
    this.initialToAddress,
  });

  final String? initialUri;
  final String? initialToAddress;

  @override
  ConsumerState<SendPage> createState() => _SendPageState();
}

class _SendPageState extends ConsumerState<SendPage> {
  final _toAddressController = TextEditingController();
  final _amountController = TextEditingController();
  final _notesController = TextEditingController();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      _applyInitialUri();
    });
  }

  void _applyInitialUri() {
    if (widget.initialToAddress != null && widget.initialToAddress!.trim().isNotEmpty) {
      final addr = widget.initialToAddress!.trim();
      _toAddressController.text = addr;
      ref.read(sendStateProvider.notifier).setToAddress(addr);
      return;
    }

    if (widget.initialUri != null && widget.initialUri!.isNotEmpty) {
      final raw = widget.initialUri!.trim();
      if (isValidEvmAddress(raw)) {
        _toAddressController.text = raw;
        ref.read(sendStateProvider.notifier).setToAddress(raw);
        return;
      }
      final parsed = DaiChainUri.tryParse(raw);
      if (parsed != null) {
        _toAddressController.text = parsed.address;
        ref.read(sendStateProvider.notifier).setToAddress(parsed.address);

        if (parsed.amountCents != null && parsed.amountCents! > 0) {
          final formatted = AmountCents.formatFromCents(parsed.amountCents!);
          _amountController.text = formatted;
          ref.read(sendStateProvider.notifier).setAmountCents(parsed.amountCents!);
        }

        if (parsed.notes != null) {
          _notesController.text = parsed.notes!;
          ref.read(sendStateProvider.notifier).setNotes(parsed.notes);
        }
      }
    }
  }

  @override
  void dispose() {
    _toAddressController.dispose();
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
    final sendState = ref.watch(sendStateProvider);
    final walletState = ref.watch(walletStateProvider);
    final portfolioState = ref.watch(portfolioStateProvider);
    final l10n = AppLocalizations.of(context);
    final sendTitle = l10n?.sendTitle ?? 'Enviar Criptoativos';
    final backTooltip = l10n?.backToWallet ?? 'Voltar para a Carteira';

    return SingleChildScrollView(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 32),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 680),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Barra de navegação superior (Voltar para carteira)
              Row(
                children: [
                  IconButton(
                    icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                    tooltip: backTooltip,
                    onPressed: () {
                      if (sendState.step == SendStep.review) {
                        ref.read(sendStateProvider.notifier).backToForm();
                      } else {
                        context.go('/wallet');
                      }
                    },
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      sendTitle,
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 22,
                        fontWeight: FontWeight.bold,
                        color: Colors.white,
                      ),
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  const SizedBox(width: 8),
                  // Indicador de Etapas
                  _StepIndicator(currentStep: sendState.step),
                ],
              ),
              const SizedBox(height: 24),

              // Banner de Erro, se houver
              if (sendState.errorMessage != null) ...[
                Container(
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: DaiChainColors.danger.withValues(alpha: 0.15),
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(color: DaiChainColors.danger.withValues(alpha: 0.45)),
                  ),
                  child: Row(
                    children: [
                      const Icon(Icons.error_outline_rounded, color: DaiChainColors.danger),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Text(
                          sendState.errorMessage!,
                          style: GoogleFonts.outfit(color: Colors.white, fontSize: 13),
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 16),
              ],

              // Exibição do Passo Atual
              switch (sendState.step) {
                SendStep.form => _SendFormStep(
                    sendState: sendState,
                    portfolio: portfolioState,
                    toAddressController: _toAddressController,
                    amountController: _amountController,
                    notesController: _notesController,
                  ),
                SendStep.review => _SendReviewStep(
                    sendState: sendState,
                    fromAddress: walletState.address ?? '',
                    onCopy: _copyToClipboard,
                  ),
                SendStep.receipt => _SendReceiptStep(
                    result: sendState.txResult!,
                    onCopy: _copyToClipboard,
                    onNewSend: () {
                      _toAddressController.clear();
                      _amountController.clear();
                      _notesController.clear();
                      ref.read(sendStateProvider.notifier).reset();
                    },
                  ),
              },
            ],
          ),
        ),
      ),
    );
  }
}

/// Indicador visual do progresso do fluxo (1. Formulário -> 2. Revisão -> 3. Recibo)
class _StepIndicator extends StatelessWidget {
  const _StepIndicator({required this.currentStep});

  final SendStep currentStep;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final text = switch (currentStep) {
      SendStep.form => l10n?.stepAmount ?? 'Passo 1 de 2: Dados',
      SendStep.review => l10n?.stepReview ?? 'Passo 2 de 2: Revisão',
      SendStep.receipt => l10n?.stepResult ?? 'Comprovante',
    };

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
      decoration: BoxDecoration(
        color: DaiChainColors.slate.withValues(alpha: 0.5),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: Colors.white.withValues(alpha: 0.1)),
      ),
      child: Text(
        text,
        style: GoogleFonts.outfit(
          fontSize: 12,
          fontWeight: FontWeight.w600,
          color: DaiChainColors.goldSoft,
        ),
      ),
    );
  }
}

/// Passo 1: Formulário de Preenchimento
class _SendFormStep extends ConsumerWidget {
  const _SendFormStep({
    required this.sendState,
    required this.portfolio,
    required this.toAddressController,
    required this.amountController,
    required this.notesController,
  });

  final SendState sendState;
  final PortfolioState portfolio;
  final TextEditingController toAddressController;
  final TextEditingController amountController;
  final TextEditingController notesController;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final notifier = ref.read(sendStateProvider.notifier);
    final selected = sendState.selectedAsset;
    final l10n = AppLocalizations.of(context);
    final selectAssetLabel = l10n?.selectAssetLabel ?? 'Selecione o Ativo';
    final recipientLabel = l10n?.recipientLabel ?? 'Endereço de Destino (EVM)';
    final amountLabel = l10n?.amountLabel ?? 'Valor a Enviar';
    final notesLabel = l10n?.notesLabel ?? 'Nota / Descrição (Opcional)';
    final networkFeeLabel = l10n?.networkFee ?? 'Taxa de Rede Estimada';
    final continueButton = l10n?.reviewButton ?? 'Continuar para Revisão';
    final destinationSemantics = l10n != null && l10n.localeName == 'en'
        ? 'EVM recipient address for sending'
        : 'Endereço EVM de destino para o envio';
    final continueSemantics = l10n != null && l10n.localeName == 'en'
        ? 'Proceed to Transfer Review'
        : 'Continuar para Revisão do Envio';

    return GlassPanel(
      padding: const EdgeInsets.all(28),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          // 1. Seleção de Ativo
          Text(
            selectAssetLabel,
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.w600,
              color: DaiChainColors.mist,
            ),
          ),
          const SizedBox(height: 8),
          if (portfolio.assets.isEmpty) ...[
            Text(
              'Nenhum ativo disponível na carteira.',
              style: GoogleFonts.outfit(color: DaiChainColors.warning, fontSize: 13),
            ),
          ] else ...[
            SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: Row(
                children: portfolio.assets.map((asset) {
                  final isChosen = selected?.symbol == asset.symbol;
                  return Padding(
                    padding: const EdgeInsets.only(right: 8),
                    child: Semantics(
                      button: true,
                      selected: isChosen,
                      label: 'Ativo ${asset.symbol}, saldo disponível ${asset.availableDisplay}',
                      child: ChoiceChip(
                        label: Text('${asset.symbol} (${asset.availableDisplay})'),
                        selected: isChosen,
                        selectedColor: DaiChainColors.gold.withValues(alpha: 0.25),
                        backgroundColor: DaiChainColors.slate.withValues(alpha: 0.5),
                        labelStyle: GoogleFonts.spaceGrotesk(
                          color: isChosen ? DaiChainColors.goldSoft : Colors.white,
                          fontWeight: isChosen ? FontWeight.bold : FontWeight.normal,
                        ),
                        side: BorderSide(
                          color: isChosen ? DaiChainColors.goldSoft : Colors.white.withValues(alpha: 0.1),
                        ),
                        onSelected: (_) => notifier.selectAsset(asset),
                      ),
                    ),
                  );
                }).toList(),
              ),
            ),
          ],
          const SizedBox(height: 20),

          // 2. Endereço de Destino EVM
          Text(
            recipientLabel,
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.w600,
              color: DaiChainColors.mist,
            ),
          ),
          const SizedBox(height: 8),
          Semantics(
            textField: true,
            label: destinationSemantics,
            child: TextField(
              key: const Key('send_to_address_input'),
              controller: toAddressController,
              textInputAction: TextInputAction.next,
              style: GoogleFonts.spaceGrotesk(color: Colors.white, fontSize: 14),
              decoration: InputDecoration(
                hintText: '0x...',
                hintStyle: GoogleFonts.spaceGrotesk(color: DaiChainColors.mist.withValues(alpha: 0.7)),
                filled: true,
                fillColor: DaiChainColors.slate.withValues(alpha: 0.5),
                prefixIcon: const Icon(Icons.wallet_rounded, color: DaiChainColors.mist, size: 20),
                suffixIcon: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Semantics(
                      button: true,
                      label: 'Selecionar endereço a partir da lista de contatos',
                      child: IconButton(
                        key: const Key('send_select_contact_button'),
                        icon: const Icon(Icons.contacts_rounded, color: DaiChainColors.goldSoft, size: 20),
                        tooltip: 'Selecionar dos Contatos',
                        onPressed: () async {
                          final chosen = await ContactPickerDialog.show(context);
                          if (chosen != null) {
                            toAddressController.text = chosen.address;
                            notifier.setToAddress(chosen.address);
                          }
                        },
                      ),
                    ),
                    Semantics(
                      button: true,
                      label: 'Colar endereço da área de transferência',
                      child: IconButton(
                        icon: const Icon(Icons.paste_rounded, color: DaiChainColors.mist, size: 20),
                        tooltip: 'Colar da área de transferência',
                        onPressed: () async {
                          final data = await Clipboard.getData(Clipboard.kTextPlain);
                          if (data?.text != null) {
                            toAddressController.text = data!.text!.trim();
                            notifier.setToAddress(data.text!.trim());
                          }
                        },
                      ),
                    ),
                  ],
                ),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(12),
                  borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.15)),
                ),
              ),
              onChanged: notifier.setToAddress,
            ),
          ),
          const SizedBox(height: 20),

          // 3. Montante a Enviar + Botão Máximo
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                amountLabel,
                style: GoogleFonts.outfit(
                  fontSize: 13,
                  fontWeight: FontWeight.w600,
                  color: DaiChainColors.mist,
                ),
              ),
              if (selected != null)
                Semantics(
                  button: true,
                  label: 'Usar saldo máximo disponível: ${selected.availableDisplay} ${selected.symbol}',
                  child: InkWell(
                    key: const Key('send_max_button'),
                    onTap: () {
                      notifier.useMaxAmount();
                      final updatedState = ref.read(sendStateProvider);
                      amountController.text = AmountCents.formatFromCents(updatedState.amountCents);
                    },
                    child: Text(
                      'Saldo Máx: ${selected.availableDisplay} ${selected.symbol}',
                      style: GoogleFonts.outfit(
                        fontSize: 12,
                        fontWeight: FontWeight.w600,
                        color: DaiChainColors.goldSoft,
                      ),
                    ),
                  ),
                ),
            ],
          ),
          const SizedBox(height: 8),
          Semantics(
            textField: true,
            label: 'Quantidade a enviar em ${selected?.symbol ?? "DTC"}',
            child: TextField(
              key: const Key('send_amount_input'),
              controller: amountController,
              keyboardType: const TextInputType.numberWithOptions(decimal: true),
              textInputAction: TextInputAction.next,
              style: GoogleFonts.spaceGrotesk(color: Colors.white, fontSize: 18, fontWeight: FontWeight.bold),
              decoration: InputDecoration(
                hintText: '0,00',
                hintStyle: GoogleFonts.spaceGrotesk(color: DaiChainColors.mist.withValues(alpha: 0.7)),
                filled: true,
                fillColor: DaiChainColors.slate.withValues(alpha: 0.5),
                prefixIcon: Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
                  child: Text(
                    selected?.symbol ?? 'DTC',
                    style: GoogleFonts.spaceGrotesk(color: DaiChainColors.goldSoft, fontWeight: FontWeight.bold),
                  ),
                ),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(12),
                  borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.15)),
                ),
              ),
              onChanged: notifier.setAmountFromText,
            ),
          ),
          const SizedBox(height: 20),

          // 4. Nota ou Memo Opcional
          Text(
            notesLabel,
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.w600,
              color: DaiChainColors.mist,
            ),
          ),
          const SizedBox(height: 8),
          Semantics(
            textField: true,
            label: 'Nota ou descrição opcional do envio',
            child: TextField(
              key: const Key('send_notes_input'),
              controller: notesController,
              textInputAction: TextInputAction.done,
              onSubmitted: (_) => notifier.proceedToReview(),
              style: GoogleFonts.outfit(color: Colors.white, fontSize: 14),
              decoration: InputDecoration(
                hintText: 'Ex: Pagamento serviço de consultoria',
                hintStyle: GoogleFonts.outfit(color: DaiChainColors.mist.withValues(alpha: 0.7)),
                filled: true,
                fillColor: DaiChainColors.slate.withValues(alpha: 0.5),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(12),
                  borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.15)),
                ),
              ),
              onChanged: notifier.setNotes,
            ),
          ),
          const SizedBox(height: 24),

          // 5. Preview da Taxa Estimada de Rede (Network Fee Preview)
          Container(
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: DaiChainColors.slate.withValues(alpha: 0.35),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
            ),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Row(
                  children: [
                    const Icon(Icons.local_gas_station_rounded, size: 18, color: DaiChainColors.goldSoft),
                    const SizedBox(width: 8),
                    Text(
                      networkFeeLabel,
                      style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
                    ),
                  ],
                ),
                Text(
                  '~ 0.00021 DTC (< 2s)',
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 13,
                    fontWeight: FontWeight.w600,
                    color: Colors.white,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 28),

          // Botão Continuar para Revisão
          PrimaryButton(
            key: const Key('send_continue_button'),
            label: continueButton,
            semanticsLabel: continueSemantics,
            icon: Icons.arrow_forward_rounded,
            onPressed: notifier.proceedToReview,
          ),
        ],
      ),
    );
  }
}

/// Passo 2: Tela de Revisão (Review Screen) com Duplicate Submit Lock
class _SendReviewStep extends ConsumerWidget {
  const _SendReviewStep({
    required this.sendState,
    required this.fromAddress,
    required this.onCopy,
  });

  final SendState sendState;
  final String fromAddress;
  final void Function(String text, {String message}) onCopy;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final notifier = ref.read(sendStateProvider.notifier);
    final asset = sendState.selectedAsset;
    final symbol = asset?.symbol ?? 'DTC';
    final amountFormatted = AmountCents.formatFromCents(sendState.amountCents, symbol: symbol);

    return GlassPanel(
      padding: const EdgeInsets.all(28),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              const Icon(Icons.verified_outlined, color: DaiChainColors.goldSoft, size: 24),
              const SizedBox(width: 10),
              Text(
                'Revisar Detalhes do Envio',
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 20,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Text(
            'Verifique os dados com atenção. Transações na rede DAI Chain são irreversíveis.',
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 24),

          // Card de Quantia Destacada
          Container(
            padding: const EdgeInsets.all(20),
            decoration: BoxDecoration(
              color: DaiChainColors.gold.withValues(alpha: 0.1),
              borderRadius: BorderRadius.circular(16),
              border: Border.all(color: DaiChainColors.gold.withValues(alpha: 0.3)),
            ),
            child: Column(
              children: [
                Text(
                  'Você está enviando',
                  style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
                ),
                const SizedBox(height: 6),
                Text(
                  amountFormatted,
                  key: const Key('send_review_amount_text'),
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 28,
                    fontWeight: FontWeight.bold,
                    color: Colors.white,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 20),

          // Tabela de Parâmetros
          _ReviewRow(
            label: 'Origem (De)',
            value: fromAddress.length > 12
                ? '${fromAddress.substring(0, 8)}...${fromAddress.substring(fromAddress.length - 6)}'
                : fromAddress,
            onCopy: () => onCopy(fromAddress, message: 'Endereço de origem copiado!'),
          ),
          const Divider(color: DaiChainColors.glassBorder, height: 24),
          _ReviewRow(
            label: 'Destino (Para)',
            value: sendState.toAddress.length > 12
                ? '${sendState.toAddress.substring(0, 8)}...${sendState.toAddress.substring(sendState.toAddress.length - 6)}'
                : sendState.toAddress,
            onCopy: () => onCopy(sendState.toAddress, message: 'Endereço de destino copiado!'),
          ),
          const Divider(color: DaiChainColors.glassBorder, height: 24),
          _ReviewRow(
            label: 'Rede',
            value: 'DAI Chain (Chain ID: 0xAE7)',
          ),
          const Divider(color: DaiChainColors.glassBorder, height: 24),
          _ReviewRow(
            label: 'Taxa de Rede (Estimada)',
            value: '~ 0.00021 DTC',
          ),
          if (sendState.notes != null && sendState.notes!.isNotEmpty) ...[
            const Divider(color: DaiChainColors.glassBorder, height: 24),
            _ReviewRow(
              label: 'Nota / Memo',
              value: sendState.notes!,
            ),
          ],
          const SizedBox(height: 32),

          // Botões de Ação com Duplicate Submit Lock
          Row(
            children: [
              Expanded(
                child: Semantics(
                  button: true,
                  label: 'Voltar para o formulário e editar dados',
                  child: OutlinedButton(
                    key: const Key('send_back_button'),
                    style: OutlinedButton.styleFrom(
                      padding: const EdgeInsets.symmetric(vertical: 16),
                      side: BorderSide(color: Colors.white.withValues(alpha: 0.2)),
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                    ),
                    onPressed: sendState.isSubmitting ? null : notifier.backToForm,
                    child: Text(
                      'Editar Dados',
                      style: GoogleFonts.outfit(color: Colors.white, fontWeight: FontWeight.w600),
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 14),
              Expanded(
                flex: 2,
                child: PrimaryButton(
                  key: const Key('send_confirm_button'),
                  label: sendState.isSubmitting ? 'Submetendo...' : 'Confirmar e Enviar',
                  semanticsLabel: 'Confirmar e Transmitir Envio on-chain',
                  loading: sendState.isSubmitting,
                  icon: Icons.send_rounded,
                  onPressed: sendState.isSubmitting ? null : notifier.confirmSend,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _ReviewRow extends StatelessWidget {
  const _ReviewRow({
    required this.label,
    required this.value,
    this.onCopy,
  });

  final String label;
  final String value;
  final VoidCallback? onCopy;

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        Text(
          label,
          style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
        ),
        Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              value,
              style: GoogleFonts.spaceGrotesk(
                fontSize: 13,
                fontWeight: FontWeight.w600,
                color: Colors.white,
              ),
            ),
            if (onCopy != null) ...[
              const SizedBox(width: 6),
              InkWell(
                onTap: onCopy,
                child: const Icon(Icons.copy_rounded, size: 14, color: DaiChainColors.goldSoft),
              ),
            ],
          ],
        ),
      ],
    );
  }
}

/// Passo 3: Recibo e Comprovante de Envio
class _SendReceiptStep extends StatelessWidget {
  const _SendReceiptStep({
    required this.result,
    required this.onCopy,
    required this.onNewSend,
  });

  final TransferResult result;
  final void Function(String text, {String message}) onCopy;
  final VoidCallback onNewSend;

  @override
  Widget build(BuildContext context) {
    final amountFormatted = AmountCents.formatFromCents(result.amountCents, symbol: result.symbol);

    return GlassPanel(
      padding: const EdgeInsets.all(32),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.center,
        children: [
          Container(
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: DaiChainColors.success.withValues(alpha: 0.15),
              shape: BoxShape.circle,
              border: Border.all(color: DaiChainColors.success.withValues(alpha: 0.4)),
            ),
            child: const Icon(
              Icons.check_circle_rounded,
              color: DaiChainColors.success,
              size: 48,
            ),
          ),
          const SizedBox(height: 18),
          Text(
            'Transferência Submetida!',
            key: const Key('send_receipt_badge'),
            style: GoogleFonts.spaceGrotesk(
              fontSize: 22,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 6),
          Text(
            'Sua transação foi aceita e propagada na rede DAI Chain.',
            style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 24),

          Container(
            padding: const EdgeInsets.all(18),
            decoration: BoxDecoration(
              color: DaiChainColors.slate.withValues(alpha: 0.4),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
            ),
            child: Column(
              children: [
                _ReceiptRow(label: 'Valor Enviado', value: amountFormatted),
                const Divider(color: DaiChainColors.glassBorder, height: 20),
                _ReceiptRow(
                  label: 'Destinatário',
                  value: result.toAddress.length > 14
                      ? '${result.toAddress.substring(0, 8)}...${result.toAddress.substring(result.toAddress.length - 6)}'
                      : result.toAddress,
                ),
                const Divider(color: DaiChainColors.glassBorder, height: 20),
                _ReceiptRow(
                  label: 'Status',
                  value: result.status.toUpperCase(),
                  valueColor: DaiChainColors.success,
                ),
                const Divider(color: DaiChainColors.glassBorder, height: 20),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Text(
                      'Hash da Transação',
                      style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
                    ),
                    Row(
                      children: [
                        Text(
                          result.truncatedTxHash,
                          key: const Key('send_tx_hash_text'),
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 13,
                            fontWeight: FontWeight.bold,
                            color: DaiChainColors.goldSoft,
                          ),
                        ),
                        const SizedBox(width: 8),
                        IconButton(
                          icon: const Icon(Icons.copy_rounded, size: 16, color: DaiChainColors.goldSoft),
                          tooltip: 'Copiar Hash',
                          onPressed: () => onCopy(result.txHash, message: 'Hash copiado!'),
                        ),
                      ],
                    ),
                  ],
                ),
              ],
            ),
          ),
          const SizedBox(height: 28),

          Row(
            children: [
              Expanded(
                child: OutlinedButton(
                  key: const Key('send_new_tx_button'),
                  style: OutlinedButton.styleFrom(
                    padding: const EdgeInsets.symmetric(vertical: 16),
                    side: BorderSide(color: Colors.white.withValues(alpha: 0.2)),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                  onPressed: onNewSend,
                  child: Text(
                    'Novo Envio',
                    style: GoogleFonts.outfit(color: Colors.white, fontWeight: FontWeight.w600),
                  ),
                ),
              ),
              const SizedBox(width: 14),
              Expanded(
                child: PrimaryButton(
                  key: const Key('send_back_to_wallet_button'),
                  label: 'Ver Carteira',
                  icon: Icons.account_balance_wallet_rounded,
                  onPressed: () => context.go('/wallet'),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _ReceiptRow extends StatelessWidget {
  const _ReceiptRow({
    required this.label,
    required this.value,
    this.valueColor,
  });

  final String label;
  final String value;
  final Color? valueColor;

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        Text(
          label,
          style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
        ),
        Text(
          value,
          style: GoogleFonts.spaceGrotesk(
            fontSize: 13,
            fontWeight: FontWeight.w600,
            color: valueColor ?? Colors.white,
          ),
        ),
      ],
    );
  }
}
