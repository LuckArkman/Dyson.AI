import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:qr_flutter/qr_flutter.dart';

import '../../data/repositories/payment_requests_repository.dart';
import '../../data/repositories/wallet_repository.dart';
import '../../domain/payments/payment_request_model.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página de destino para Deep Link Web `/pay/r/:id` (Sprint 16 • W10).
/// Exibe a cobrança, status em tempo real, QR code e atalho de pagamento.
class PayRequestPage extends ConsumerStatefulWidget {
  const PayRequestPage({
    super.key,
    required this.requestId,
  });

  final String requestId;

  @override
  ConsumerState<PayRequestPage> createState() => _PayRequestPageState();
}

class _PayRequestPageState extends ConsumerState<PayRequestPage> {
  PaymentRequestModel? _request;
  bool _loading = true;
  String? _errorMessage;

  @override
  void initState() {
    super.initState();
    _loadRequest();
  }

  Future<void> _loadRequest() async {
    setState(() {
      _loading = true;
      _errorMessage = null;
    });

    try {
      final repo = ref.read(paymentRequestsRepositoryProvider);
      final req = await repo.getPaymentRequest(widget.requestId);
      if (mounted) {
        setState(() {
          _request = req;
          _loading = false;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _errorMessage = e.toString().replaceFirst('Exception: ', '');
          _loading = false;
        });
      }
    }
  }

  Future<void> _cancelRequest() async {
    if (_request == null) return;
    try {
      final repo = ref.read(paymentRequestsRepositoryProvider);
      final updated = await repo.cancelPaymentRequest(_request!.id);
      if (mounted) {
        setState(() => _request = updated);
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Solicitação cancelada com sucesso.'),
            backgroundColor: DaiChainColors.danger,
          ),
        );
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text('Falha ao cancelar: $e'),
            backgroundColor: DaiChainColors.danger,
          ),
        );
      }
    }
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

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.transparent,
      body: Container(
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: Column(
            children: [
              _buildTopBar(),
              Expanded(
                child: Center(
                  child: SingleChildScrollView(
                    padding: const EdgeInsets.all(20),
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 500),
                      child: _buildBody(),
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
            key: const ValueKey('pay_request_back_button'),
            icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
            onPressed: () {
              if (context.canPop()) {
                context.pop();
              } else {
                context.go('/wallet');
              }
            },
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              'Cobrança DAI Chain',
              style: GoogleFonts.outfit(
                fontSize: 18,
                fontWeight: FontWeight.bold,
                color: Colors.white,
              ),
            ),
          ),
          IconButton(
            key: const ValueKey('pay_request_refresh_button'),
            icon: const Icon(Icons.refresh_rounded, color: DaiChainColors.gold),
            onPressed: _loadRequest,
            tooltip: 'Atualizar',
          ),
        ],
      ),
    );
  }

  Widget _buildBody() {
    if (_loading) {
      return const Center(
        child: CircularProgressIndicator(color: DaiChainColors.gold),
      );
    }

    if (_errorMessage != null || _request == null) {
      return GlassPanel(
        key: const ValueKey('pay_request_not_found_card'),
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(Icons.search_off_rounded, color: DaiChainColors.danger, size: 48),
            const SizedBox(height: 16),
            Text(
              'Solicitação de Cobrança Não Encontrada',
              textAlign: TextAlign.center,
              style: GoogleFonts.outfit(
                fontSize: 18,
                fontWeight: FontWeight.bold,
                color: Colors.white,
              ),
            ),
            const SizedBox(height: 8),
            Text(
              _errorMessage ?? 'O identificador informado não existe ou foi removido.',
              textAlign: TextAlign.center,
              style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
            ),
            const SizedBox(height: 20),
            PrimaryButton(
              label: 'Voltar para a Carteira',
              onPressed: () => context.go('/wallet'),
            ),
          ],
        ),
      );
    }

    final req = _request!;
    final walletState = ref.watch(walletStateProvider);
    final isPayee = walletState.hasWallet &&
        walletState.address != null &&
        walletState.address!.toLowerCase() == req.payeeAddress.toLowerCase();

    final statusColor = req.isCompleted
        ? DaiChainColors.success
        : (req.isCancelled ? DaiChainColors.danger : DaiChainColors.warning);

    return GlassPanel(
      key: const ValueKey('pay_request_card'),
      padding: const EdgeInsets.all(24),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.center,
        children: [
          // Status Badge
          Container(
            key: const ValueKey('pay_request_status_badge'),
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
            decoration: BoxDecoration(
              color: statusColor.withValues(alpha: 0.15),
              borderRadius: BorderRadius.circular(16),
              border: Border.all(color: statusColor.withValues(alpha: 0.4)),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(
                  req.isCompleted
                      ? Icons.check_circle_rounded
                      : (req.isCancelled ? Icons.cancel_rounded : Icons.pending_rounded),
                  color: statusColor,
                  size: 14,
                ),
                const SizedBox(width: 6),
                Text(
                  req.statusLabel,
                  style: GoogleFonts.outfit(
                    color: statusColor,
                    fontSize: 13,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 18),
          // Amount
          Text(
            req.formattedAmount,
            key: const ValueKey('pay_request_amount_display'),
            style: GoogleFonts.outfit(
              fontSize: 32,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 6),
          Text(
            'Cobrança ID: ${req.id}',
            key: const ValueKey('pay_request_id_display'),
            style: GoogleFonts.sourceCodePro(fontSize: 12, color: DaiChainColors.mist),
          ),
          if (req.memo != null && req.memo!.isNotEmpty) ...[
            const SizedBox(height: 10),
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
              decoration: BoxDecoration(
                color: DaiChainColors.slateMid.withValues(alpha: 0.6),
                borderRadius: BorderRadius.circular(10),
              ),
              child: Text(
                'Memo: ${req.memo}',
                key: const ValueKey('pay_request_memo_display'),
                style: GoogleFonts.outfit(fontSize: 13, color: Colors.white),
              ),
            ),
          ],
          const SizedBox(height: 20),
          // QR Code
          Container(
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: Colors.white,
              borderRadius: BorderRadius.circular(16),
            ),
            child: QrImageView(
              data: req.deepLinkUri,
              version: QrVersions.auto,
              size: 160,
              backgroundColor: Colors.white,
            ),
          ),
          const SizedBox(height: 20),
          // Payee info
          Container(
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: DaiChainColors.slateMid.withValues(alpha: 0.9),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: Colors.white.withValues(alpha: 0.1)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Beneficiário (Destino)',
                  style: GoogleFonts.outfit(fontSize: 11, color: DaiChainColors.mist),
                ),
                const SizedBox(height: 4),
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        req.payeeAddress,
                        key: const ValueKey('pay_request_payee_address'),
                        style: GoogleFonts.sourceCodePro(
                          fontSize: 12,
                          color: DaiChainColors.gold,
                        ),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    IconButton(
                      key: const ValueKey('pay_request_copy_payee_button'),
                      icon: const Icon(Icons.copy_rounded, size: 16, color: DaiChainColors.gold),
                      onPressed: () => _copyToClipboard(
                        req.payeeAddress,
                        'Endereço do beneficiário copiado!',
                      ),
                      tooltip: 'Copiar Endereço',
                    ),
                  ],
                ),
              ],
            ),
          ),
          const SizedBox(height: 20),
          // Botão Compartilhar Link
          OutlinedButton.icon(
            key: const ValueKey('pay_request_share_button'),
            icon: const Icon(Icons.share_rounded, size: 16),
            label: const Text('Copiar Link de Pagamento'),
            style: OutlinedButton.styleFrom(
              foregroundColor: Colors.white,
              side: BorderSide(color: Colors.white.withValues(alpha: 0.25)),
              padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
            ),
            onPressed: () => _copyToClipboard(
              req.shareUrl(),
              'Link de pagamento copiado!',
            ),
          ),
          const SizedBox(height: 16),
          // Botão Pagar
          if (req.isPending) ...[
            PrimaryButton(
              key: const ValueKey('pay_request_pay_button'),
              label: 'Pagar com Carteira Conectada',
              icon: Icons.send_rounded,
              onPressed: () {
                final uri = 'daichain:${req.payeeAddress}?amount=${req.amount}${req.memo != null ? '&notes=${Uri.encodeComponent(req.memo!)}' : ''}';
                context.push('/wallet/send?uri=${Uri.encodeComponent(uri)}');
              },
            ),
            if (isPayee) ...[
              const SizedBox(height: 8),
              TextButton.icon(
                key: const ValueKey('pay_request_cancel_button'),
                icon: const Icon(Icons.cancel_outlined, size: 16, color: DaiChainColors.danger),
                label: Text(
                  'Cancelar Solicitação (Sou o Beneficiário)',
                  style: GoogleFonts.outfit(color: DaiChainColors.danger, fontSize: 13),
                ),
                onPressed: _cancelRequest,
              ),
            ],
          ] else if (req.isCompleted) ...[
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: DaiChainColors.success.withValues(alpha: 0.15),
                borderRadius: BorderRadius.circular(10),
              ),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  const Icon(Icons.verified_rounded, color: DaiChainColors.success, size: 18),
                  const SizedBox(width: 8),
                  Text(
                    'Esta cobrança já foi liquidada com sucesso.',
                    style: GoogleFonts.outfit(color: DaiChainColors.success, fontSize: 13),
                  ),
                ],
              ),
            ),
          ] else if (req.isCancelled) ...[
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: DaiChainColors.danger.withValues(alpha: 0.15),
                borderRadius: BorderRadius.circular(10),
              ),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  const Icon(Icons.block_rounded, color: DaiChainColors.danger, size: 18),
                  const SizedBox(width: 8),
                  Text(
                    'Esta cobrança foi cancelada pelo beneficiário.',
                    style: GoogleFonts.outfit(color: DaiChainColors.danger, fontSize: 13),
                  ),
                ],
              ),
            ),
          ],
        ],
      ),
    );
  }
}
