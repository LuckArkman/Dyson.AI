import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:qr_flutter/qr_flutter.dart';

import '../../data/repositories/payment_requests_repository.dart';
import '../../data/repositories/wallet_repository.dart';
import '../../domain/payments/payment_request_model.dart';
import '../../domain/wallet/transfer_models.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página unificada de Gestão de Cobranças e Chaves de Pagamento (W10 & W11 • Sprint 16).
class PaymentRequestsPage extends ConsumerStatefulWidget {
  const PaymentRequestsPage({super.key});

  @override
  ConsumerState<PaymentRequestsPage> createState() => _PaymentRequestsPageState();
}

class _PaymentRequestsPageState extends ConsumerState<PaymentRequestsPage>
    with SingleTickerProviderStateMixin {
  late TabController _tabController;

  // Controllers W10 (Payment Request)
  final _amountController = TextEditingController();
  final _memoController = TextEditingController();
  final _payeeAddressController = TextEditingController();

  // Controllers W11 (Payment Keys)
  final _keyLabelController = TextEditingController();
  final _keyMaxAmountController = TextEditingController();
  final _keyResolveController = TextEditingController();

  String? _amountError;
  String? _payeeError;

  @override
  void initState() {
    super.initState();
    _tabController = TabController(length: 2, vsync: this);

    WidgetsBinding.instance.addPostFrameCallback((_) {
      final walletState = ref.read(walletStateProvider);
      if (walletState.hasWallet && walletState.address != null) {
        _payeeAddressController.text = walletState.address!;
      }
    });
  }

  @override
  void dispose() {
    _tabController.dispose();
    _amountController.dispose();
    _memoController.dispose();
    _payeeAddressController.dispose();
    _keyLabelController.dispose();
    _keyMaxAmountController.dispose();
    _keyResolveController.dispose();
    super.dispose();
  }

  void _copyToClipboard(String text, String message) {
    Clipboard.setData(ClipboardData(text: text));
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(message),
        backgroundColor: DaiChainColors.slate,
        behavior: SnackBarBehavior.floating,
        duration: const Duration(seconds: 2),
      ),
    );
  }

  Future<void> _handleCreatePaymentRequest() async {
    setState(() {
      _amountError = null;
      _payeeError = null;
    });

    final payee = _payeeAddressController.text.trim();
    if (payee.isEmpty || !isValidEvmAddress(payee)) {
      setState(() => _payeeError = 'Informe um endereço EVM válido (0x...)');
      return;
    }

    final amount = double.tryParse(_amountController.text.replaceAll(',', '.'));
    if (amount == null || amount <= 0) {
      setState(() => _amountError = 'Informe um valor válido maior que 0');
      return;
    }

    final memo = _memoController.text.trim();

    final req = await ref.read(paymentRequestsStateProvider.notifier).createRequest(
          payeeAddress: payee,
          amount: amount,
          memo: memo.isEmpty ? null : memo,
          currency: 'DTC',
        );

    if (req != null && mounted) {
      _amountController.clear();
      _memoController.clear();
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Solicitação de cobrança criada com sucesso!'),
          backgroundColor: DaiChainColors.success,
        ),
      );
    }
  }

  Future<void> _handleCreatePaymentKey() async {
    final walletState = ref.read(walletStateProvider);
    final dest = walletState.address;
    final label = _keyLabelController.text.trim();
    final maxAmountStr = _keyMaxAmountController.text.trim();
    final maxAmount = maxAmountStr.isEmpty
        ? null
        : double.tryParse(maxAmountStr.replaceAll(',', '.'));

    final key = await ref.read(paymentRequestsStateProvider.notifier).createKey(
          label: label.isEmpty ? null : label,
          destinationAddress: dest,
          maxAmount: maxAmount,
        );

    if (key != null && mounted) {
      _keyLabelController.clear();
      _keyMaxAmountController.clear();
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Payment key de uso único gerada com sucesso!'),
          backgroundColor: DaiChainColors.success,
        ),
      );
    }
  }

  Future<void> _handleResolvePaymentKey() async {
    final rawKey = _keyResolveController.text.trim();
    if (rawKey.isEmpty) return;

    await ref.read(paymentRequestsStateProvider.notifier).resolveKey(rawKey);
  }

  @override
  Widget build(BuildContext context) {
    final state = ref.watch(paymentRequestsStateProvider);

    return Scaffold(
      backgroundColor: Colors.transparent,
      body: Container(
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: Column(
            children: [
              _buildTopBar(),
              _buildTabBar(),
              Expanded(
                child: TabBarView(
                  controller: _tabController,
                  children: [
                    _buildPaymentRequestsTab(state),
                    _buildPaymentKeysTab(state),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildTopBar() {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
      decoration: BoxDecoration(
        color: DaiChainColors.slateMid.withValues(alpha: 0.6),
        border: Border(
          bottom: BorderSide(
            color: Colors.white.withValues(alpha: 0.08),
          ),
        ),
      ),
      child: Row(
        children: [
          IconButton(
            key: const ValueKey('payment_requests_back_button'),
            icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
            onPressed: () => context.go('/wallet'),
            tooltip: 'Voltar para Carteira',
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Cobranças & Chaves',
                  style: GoogleFonts.outfit(
                    fontSize: 20,
                    fontWeight: FontWeight.bold,
                    color: Colors.white,
                  ),
                ),
                Text(
                  'Solicitações de pagamento (W10) e chaves públicas (W11)',
                  style: GoogleFonts.outfit(
                    fontSize: 12,
                    color: DaiChainColors.mist,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildTabBar() {
    return Container(
      color: DaiChainColors.slateMid.withValues(alpha: 0.4),
      child: TabBar(
        controller: _tabController,
        indicatorColor: DaiChainColors.gold,
        indicatorWeight: 3,
        labelColor: DaiChainColors.gold,
        unselectedLabelColor: DaiChainColors.mist,
        labelStyle: GoogleFonts.outfit(fontWeight: FontWeight.w600, fontSize: 13),
        tabs: const [
          Tab(
            icon: Icon(Icons.receipt_long_rounded, size: 18),
            text: 'Cobranças (W10)',
          ),
          Tab(
            icon: Icon(Icons.key_rounded, size: 18),
            text: 'Payment Keys (W11)',
          ),
        ],
      ),
    );
  }

  // ——— TAB 1: Payment Requests (W10) ———

  Widget _buildPaymentRequestsTab(PaymentRequestsState state) {
    return ListView(
      padding: const EdgeInsets.all(20),
      children: [
        if (state.errorMessage != null) _buildErrorBanner(state.errorMessage!),
        _buildCreateRequestCard(state),
        if (state.lastCreatedRequest != null) ...[
          const SizedBox(height: 24),
          _buildCreatedRequestCard(state.lastCreatedRequest!),
        ],
        if (state.requests.isNotEmpty) ...[
          const SizedBox(height: 24),
          _buildRecentRequestsSection(state),
        ],
      ],
    );
  }

  Widget _buildCreateRequestCard(PaymentRequestsState state) {
    return GlassPanel(
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Container(
                padding: const EdgeInsets.all(8),
                decoration: BoxDecoration(
                  color: DaiChainColors.gold.withValues(alpha: 0.15),
                  borderRadius: BorderRadius.circular(10),
                ),
                child: const Icon(
                  Icons.add_card_rounded,
                  color: DaiChainColors.gold,
                  size: 20,
                ),
              ),
              const SizedBox(width: 12),
              Text(
                'Criar Nova Cobrança',
                style: GoogleFonts.outfit(
                  fontSize: 18,
                  fontWeight: FontWeight.w600,
                  color: Colors.white,
                ),
              ),
            ],
          ),
          const SizedBox(height: 16),
          // Endereço do recebedor
          Text(
            'Endereço de Recebimento',
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.w500,
              color: DaiChainColors.mist,
            ),
          ),
          const SizedBox(height: 6),
          TextField(
            key: const ValueKey('payment_request_payee_input'),
            controller: _payeeAddressController,
            style: GoogleFonts.sourceCodePro(color: Colors.white, fontSize: 13),
            decoration: InputDecoration(
              hintText: '0x...',
              errorText: _payeeError,
              filled: true,
              fillColor: DaiChainColors.slateMid.withValues(alpha: 0.8),
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(12),
                borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.1)),
              ),
            ),
          ),
          const SizedBox(height: 14),
          // Valor
          Text(
            'Valor da Cobrança (DTC)',
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.w500,
              color: DaiChainColors.mist,
            ),
          ),
          const SizedBox(height: 6),
          TextField(
            key: const ValueKey('payment_request_amount_input'),
            controller: _amountController,
            keyboardType: const TextInputType.numberWithOptions(decimal: true),
            style: GoogleFonts.outfit(
              color: Colors.white,
              fontSize: 16,
              fontWeight: FontWeight.w600,
            ),
            decoration: InputDecoration(
              hintText: '0.00',
              errorText: _amountError,
              suffixText: 'DTC',
              suffixStyle: GoogleFonts.outfit(
                color: DaiChainColors.gold,
                fontWeight: FontWeight.bold,
              ),
              filled: true,
              fillColor: DaiChainColors.slateMid.withValues(alpha: 0.8),
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(12),
                borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.1)),
              ),
            ),
          ),
          const SizedBox(height: 14),
          // Memo
          Text(
            'Descrição / Referência (Opcional)',
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.w500,
              color: DaiChainColors.mist,
            ),
          ),
          const SizedBox(height: 6),
          TextField(
            key: const ValueKey('payment_request_memo_input'),
            controller: _memoController,
            style: GoogleFonts.outfit(color: Colors.white, fontSize: 14),
            decoration: InputDecoration(
              hintText: 'Ex.: Serviço prestado, Fatura #1024',
              filled: true,
              fillColor: DaiChainColors.slateMid.withValues(alpha: 0.8),
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(12),
                borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.1)),
              ),
            ),
          ),
          const SizedBox(height: 20),
          PrimaryButton(
            key: const ValueKey('payment_request_submit_button'),
            label: 'Criar Solicitação de Cobrança',
            loading: state.isLoading,
            onPressed: _handleCreatePaymentRequest,
          ),
        ],
      ),
    );
  }

  Widget _buildCreatedRequestCard(PaymentRequestModel req) {
    final statusColor = req.isCompleted
        ? DaiChainColors.success
        : (req.isCancelled ? DaiChainColors.danger : DaiChainColors.warning);

    return GlassPanel(
      key: const ValueKey('payment_request_created_card'),
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                'Solicitação Ativa',
                style: GoogleFonts.outfit(
                  fontSize: 16,
                  fontWeight: FontWeight.bold,
                  color: DaiChainColors.gold,
                ),
              ),
              Container(
                key: const ValueKey('payment_request_status_badge'),
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                decoration: BoxDecoration(
                  color: statusColor.withValues(alpha: 0.15),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: statusColor.withValues(alpha: 0.4)),
                ),
                child: Text(
                  req.statusLabel,
                  style: GoogleFonts.outfit(
                    color: statusColor,
                    fontSize: 12,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 16),
          Center(
            child: Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(16),
              ),
              child: QrImageView(
                data: req.deepLinkUri,
                version: QrVersions.auto,
                size: 140,
                backgroundColor: Colors.white,
              ),
            ),
          ),
          const SizedBox(height: 16),
          Center(
            child: Text(
              req.formattedAmount,
              key: const ValueKey('payment_request_amount_text'),
              style: GoogleFonts.outfit(
                fontSize: 24,
                fontWeight: FontWeight.bold,
                color: Colors.white,
              ),
            ),
          ),
          const SizedBox(height: 8),
          Center(
            child: Text(
              'ID: ${req.id}',
              key: const ValueKey('payment_request_id_text'),
              style: GoogleFonts.sourceCodePro(
                fontSize: 12,
                color: DaiChainColors.mist,
              ),
            ),
          ),
          if (req.memo != null && req.memo!.isNotEmpty) ...[
            const SizedBox(height: 8),
            Center(
              child: Text(
                'Memo: "${req.memo}"',
                style: GoogleFonts.outfit(
                  fontSize: 13,
                  fontStyle: FontStyle.italic,
                  color: DaiChainColors.mist,
                ),
              ),
            ),
          ],
          const SizedBox(height: 16),
          // Share Link Box
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
            decoration: BoxDecoration(
              color: DaiChainColors.slateMid.withValues(alpha: 0.9),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: Colors.white.withValues(alpha: 0.1)),
            ),
            child: Row(
              children: [
                Expanded(
                  child: Text(
                    req.shareUrl(),
                    style: GoogleFonts.sourceCodePro(
                      fontSize: 12,
                      color: DaiChainColors.gold,
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                IconButton(
                  key: const ValueKey('payment_request_copy_link_button'),
                  icon: const Icon(Icons.copy_rounded, size: 18, color: DaiChainColors.gold),
                  onPressed: () => _copyToClipboard(
                    req.shareUrl(),
                    'Link de cobrança copiado!',
                  ),
                  tooltip: 'Copiar Link',
                ),
              ],
            ),
          ),
          const SizedBox(height: 16),
          Row(
            children: [
              Expanded(
                child: OutlinedButton.icon(
                  key: const ValueKey('payment_request_refresh_status_button'),
                  icon: const Icon(Icons.sync_rounded, size: 16),
                  label: const Text('Verificar Status'),
                  style: OutlinedButton.styleFrom(
                    foregroundColor: Colors.white,
                    side: BorderSide(color: Colors.white.withValues(alpha: 0.3)),
                    padding: const EdgeInsets.symmetric(vertical: 12),
                  ),
                  onPressed: () => ref
                      .read(paymentRequestsStateProvider.notifier)
                      .refreshStatus(req.id),
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: FilledButton.icon(
                  key: const ValueKey('payment_request_open_pay_button'),
                  icon: const Icon(Icons.open_in_new_rounded, size: 16),
                  label: const Text('Abrir /pay/r'),
                  style: FilledButton.styleFrom(
                    backgroundColor: DaiChainColors.slate,
                    foregroundColor: Colors.white,
                    padding: const EdgeInsets.symmetric(vertical: 12),
                  ),
                  onPressed: () => context.push('/pay/r/${req.id}'),
                ),
              ),
            ],
          ),
          if (req.isPending) ...[
            const SizedBox(height: 8),
            SizedBox(
              width: double.infinity,
              child: TextButton.icon(
                key: const ValueKey('payment_request_cancel_button'),
                icon: const Icon(Icons.cancel_outlined, size: 16, color: DaiChainColors.danger),
                label: Text(
                  'Cancelar Solicitação',
                  style: GoogleFonts.outfit(color: DaiChainColors.danger),
                ),
                onPressed: () => ref
                    .read(paymentRequestsStateProvider.notifier)
                    .cancelRequest(req.id),
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildRecentRequestsSection(PaymentRequestsState state) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          'Solicitações Recentes (${state.requests.length})',
          style: GoogleFonts.outfit(
            fontSize: 16,
            fontWeight: FontWeight.bold,
            color: Colors.white,
          ),
        ),
        const SizedBox(height: 12),
        ...state.requests.map((r) => _buildRequestListItem(r)),
      ],
    );
  }

  Widget _buildRequestListItem(PaymentRequestModel r) {
    final statusColor = r.isCompleted
        ? DaiChainColors.success
        : (r.isCancelled ? DaiChainColors.danger : DaiChainColors.warning);

    return Container(
      margin: const EdgeInsets.only(bottom: 8),
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      decoration: BoxDecoration(
        color: DaiChainColors.slateMid.withValues(alpha: 0.5),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
      ),
      child: Row(
        children: [
          Container(
            width: 8,
            height: 8,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: statusColor,
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  r.formattedAmount,
                  style: GoogleFonts.outfit(
                    fontWeight: FontWeight.w600,
                    color: Colors.white,
                    fontSize: 14,
                  ),
                ),
                Text(
                  'ID: ${r.id.substring(0, 8)}... • Para: ${r.truncatedPayee}',
                  style: GoogleFonts.sourceCodePro(
                    fontSize: 11,
                    color: DaiChainColors.mist,
                  ),
                ),
              ],
            ),
          ),
          Text(
            r.statusLabel,
            style: GoogleFonts.outfit(
              fontSize: 12,
              fontWeight: FontWeight.bold,
              color: statusColor,
            ),
          ),
          const SizedBox(width: 8),
          IconButton(
            icon: const Icon(Icons.arrow_forward_ios_rounded, size: 14, color: DaiChainColors.mist),
            onPressed: () => context.push('/pay/r/${r.id}'),
          ),
        ],
      ),
    );
  }

  // ——— TAB 2: Payment Keys (W11) ———

  Widget _buildPaymentKeysTab(PaymentRequestsState state) {
    return ListView(
      padding: const EdgeInsets.all(20),
      children: [
        if (state.errorMessage != null) _buildErrorBanner(state.errorMessage!),
        _buildCreatePaymentKeyCard(state),
        if (state.lastCreatedKey != null) ...[
          const SizedBox(height: 24),
          _buildCreatedKeyCard(state.lastCreatedKey!),
        ],
        const SizedBox(height: 28),
        _buildResolvePaymentKeySection(state),
      ],
    );
  }

  Widget _buildCreatePaymentKeyCard(PaymentRequestsState state) {
    return GlassPanel(
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Container(
                padding: const EdgeInsets.all(8),
                decoration: BoxDecoration(
                  color: DaiChainColors.gold.withValues(alpha: 0.15),
                  borderRadius: BorderRadius.circular(10),
                ),
                child: const Icon(
                  Icons.vpn_key_rounded,
                  color: DaiChainColors.gold,
                  size: 20,
                ),
              ),
              const SizedBox(width: 12),
              Text(
                'Gerar Payment Key de Uso Único',
                style: GoogleFonts.outfit(
                  fontSize: 18,
                  fontWeight: FontWeight.w600,
                  color: Colors.white,
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Text(
            'Uma Payment Key permite receber transferências sem divulgar previamente seu endereço público principal.',
            style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 16),
          Text(
            'Rótulo / Descrição (Opcional)',
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.w500,
              color: DaiChainColors.mist,
            ),
          ),
          const SizedBox(height: 6),
          TextField(
            key: const ValueKey('payment_key_label_input'),
            controller: _keyLabelController,
            style: GoogleFonts.outfit(color: Colors.white, fontSize: 14),
            decoration: InputDecoration(
              hintText: 'Ex.: Chave para cliente X',
              filled: true,
              fillColor: DaiChainColors.slateMid.withValues(alpha: 0.8),
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(12),
                borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.1)),
              ),
            ),
          ),
          const SizedBox(height: 14),
          Text(
            'Limite Máximo de Recebimento (DTC - Opcional)',
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.w500,
              color: DaiChainColors.mist,
            ),
          ),
          const SizedBox(height: 6),
          TextField(
            key: const ValueKey('payment_key_max_amount_input'),
            controller: _keyMaxAmountController,
            keyboardType: const TextInputType.numberWithOptions(decimal: true),
            style: GoogleFonts.outfit(color: Colors.white, fontSize: 14),
            decoration: InputDecoration(
              hintText: 'Ex.: 500.00',
              suffixText: 'DTC',
              filled: true,
              fillColor: DaiChainColors.slateMid.withValues(alpha: 0.8),
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(12),
                borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.1)),
              ),
            ),
          ),
          const SizedBox(height: 20),
          PrimaryButton(
            key: const ValueKey('payment_key_submit_button'),
            label: 'Gerar Payment Key',
            loading: state.isLoading,
            onPressed: _handleCreatePaymentKey,
          ),
        ],
      ),
    );
  }

  Widget _buildCreatedKeyCard(PaymentKeyModel key) {
    return GlassPanel(
      key: const ValueKey('payment_key_created_card'),
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Icon(Icons.check_circle_rounded, color: DaiChainColors.success, size: 20),
              const SizedBox(width: 8),
              Text(
                'Payment Key Criada com Sucesso!',
                style: GoogleFonts.outfit(
                  fontSize: 16,
                  fontWeight: FontWeight.bold,
                  color: DaiChainColors.success,
                ),
              ),
            ],
          ),
          const SizedBox(height: 14),
          Container(
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: DaiChainColors.slateMid.withValues(alpha: 0.9),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: DaiChainColors.gold.withValues(alpha: 0.3)),
            ),
            child: Row(
              children: [
                Expanded(
                  child: Text(
                    key.key,
                    key: const ValueKey('payment_key_value_text'),
                    style: GoogleFonts.sourceCodePro(
                      fontSize: 14,
                      fontWeight: FontWeight.bold,
                      color: DaiChainColors.gold,
                    ),
                  ),
                ),
                IconButton(
                  key: const ValueKey('payment_key_copy_button'),
                  icon: const Icon(Icons.copy_rounded, color: DaiChainColors.gold, size: 18),
                  onPressed: () => _copyToClipboard(key.key, 'Payment Key copiada!'),
                  tooltip: 'Copiar Chave',
                ),
              ],
            ),
          ),
          const SizedBox(height: 12),
          Text(
            'Destino: ${key.destinationAddress}',
            style: GoogleFonts.sourceCodePro(fontSize: 12, color: DaiChainColors.mist),
          ),
          if (key.maxAmount != null)
            Text(
              'Limite máximo: ${key.maxAmount} DTC',
              style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
            ),
        ],
      ),
    );
  }

  Widget _buildResolvePaymentKeySection(PaymentRequestsState state) {
    final resolution = state.lastResolution;

    return GlassPanel(
      key: const ValueKey('payment_key_resolve_section'),
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Icon(Icons.find_in_page_rounded, color: DaiChainColors.gold, size: 20),
              const SizedBox(width: 8),
              Text(
                'Resolver Chave Pública (AllowAnonymous)',
                style: GoogleFonts.outfit(
                  fontSize: 16,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          Text(
            'Consulte qualquer payment key para descobrir o endereço de destino e limites de forma transparente.',
            style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
          ),
          const SizedBox(height: 14),
          TextField(
            key: const ValueKey('payment_key_resolve_input'),
            controller: _keyResolveController,
            style: GoogleFonts.sourceCodePro(color: Colors.white, fontSize: 14),
            decoration: InputDecoration(
              hintText: 'Cole a payment key aqui...',
              filled: true,
              fillColor: DaiChainColors.slateMid.withValues(alpha: 0.8),
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(12),
                borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.1)),
              ),
            ),
          ),
          const SizedBox(height: 14),
          PrimaryButton(
            key: const ValueKey('payment_key_resolve_button'),
            label: 'Resolver Chave',
            loading: state.isLoading,
            onPressed: _handleResolvePaymentKey,
          ),
          if (resolution != null) ...[
            const SizedBox(height: 16),
            Container(
              key: const ValueKey('payment_key_resolution_card'),
              padding: const EdgeInsets.all(14),
              decoration: BoxDecoration(
                color: DaiChainColors.slateMid.withValues(alpha: 0.9),
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: DaiChainColors.success.withValues(alpha: 0.4)),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Chave Resolvida com Sucesso',
                    style: GoogleFonts.outfit(
                      fontWeight: FontWeight.bold,
                      color: DaiChainColors.success,
                      fontSize: 14,
                    ),
                  ),
                  const SizedBox(height: 8),
                  Text(
                    'Endereço de Destino: ${resolution.destinationAddress}',
                    key: const ValueKey('payment_key_resolved_destination'),
                    style: GoogleFonts.sourceCodePro(
                      color: Colors.white,
                      fontSize: 12,
                    ),
                  ),
                  if (resolution.maxAmount != null)
                    Text(
                      'Limite Máximo: ${resolution.maxAmount} DTC',
                      key: const ValueKey('payment_key_resolved_max_amount'),
                      style: GoogleFonts.outfit(color: DaiChainColors.mist, fontSize: 12),
                    ),
                  Text(
                    'Status: ${resolution.redeemed ? 'Já resgatada / utilizada' : 'Ativa (disponível)'}',
                    key: const ValueKey('payment_key_resolved_redeemed'),
                    style: GoogleFonts.outfit(
                      color: resolution.redeemed ? DaiChainColors.danger : DaiChainColors.success,
                      fontSize: 12,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  const SizedBox(height: 12),
                  SizedBox(
                    width: double.infinity,
                    child: FilledButton.icon(
                      key: const ValueKey('payment_key_transfer_button'),
                      icon: const Icon(Icons.send_rounded, size: 16),
                      label: const Text('Transferir para este endereço'),
                      style: FilledButton.styleFrom(
                        backgroundColor: DaiChainColors.gold,
                        foregroundColor: DaiChainColors.slate,
                      ),
                      onPressed: () {
                        final uri = 'daichain:${resolution.destinationAddress}${resolution.maxAmount != null ? '?amount=${resolution.maxAmount}' : ''}';
                        context.push('/wallet/send?uri=${Uri.encodeComponent(uri)}');
                      },
                    ),
                  ),
                ],
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildErrorBanner(String message) {
    return Container(
      margin: const EdgeInsets.only(bottom: 16),
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: DaiChainColors.danger.withValues(alpha: 0.15),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: DaiChainColors.danger.withValues(alpha: 0.3)),
      ),
      child: Row(
        children: [
          const Icon(Icons.error_outline_rounded, color: DaiChainColors.danger, size: 20),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              message,
              style: GoogleFonts.outfit(color: DaiChainColors.danger, fontSize: 13),
            ),
          ),
        ],
      ),
    );
  }
}
