import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../core/config/wallet_feature_flags.dart';
import '../../core/money/amount_cents.dart';
import '../../data/repositories/balance_repository.dart';
import '../../data/repositories/wallet_repository.dart';
import '../../domain/wallet/asset_balance.dart';
import '../../domain/wallet/portfolio_state.dart';
import '../../domain/wallet/wallet_state.dart';
import '../../ui/components/balance_skeleton.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página principal de Carteira Web (W01 • Sprint 11 & 12).
/// Suporta criação custodial via Orquestrador, conexão manual de endereço (watch-only)
/// e conexão direta via provedor injetado no navegador (MetaMask/Rabby via EIP-1193 com PoC de assinatura).
/// NUNCA expõe ou armazena chaves privadas ou seed phrase no cliente.
class WalletPage extends ConsumerStatefulWidget {
  const WalletPage({super.key});

  @override
  ConsumerState<WalletPage> createState() => _WalletPageState();
}

class _WalletPageState extends ConsumerState<WalletPage> {
  final _connectAddressController = TextEditingController();
  final _formKey = GlobalKey<FormState>();

  @override
  void dispose() {
    _connectAddressController.dispose();
    super.dispose();
  }

  void _copyToClipboard(String text, {String message = 'Endereço copiado para a área de transferência!'}) {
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

  void _onConnectAddress() {
    if (_formKey.currentState?.validate() ?? false) {
      final success = ref
          .read(walletStateProvider.notifier)
          .connectExternalAddress(_connectAddressController.text);
      if (success) {
        _connectAddressController.clear();
      }
    }
  }

  void _onSignMessagePoC() {
    const message =
        'DAI Chain Authentication Challenge (Sprint 12 PoC)\nTimestamp: 2026-10-26T11:00:00Z\nChainId: 0xAE7';
    ref.read(walletStateProvider.notifier).signMessage(message);
  }

  @override
  Widget build(BuildContext context) {
    final walletState = ref.watch(walletStateProvider);
    final featureFlags = ref.watch(walletFeatureFlagsProvider);
    final portfolioState = ref.watch(portfolioStateProvider);

    return SingleChildScrollView(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 32),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 880),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Cabeçalho da Página
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Container(
                    padding: const EdgeInsets.all(12),
                    decoration: BoxDecoration(
                      color: DaiChainColors.gold.withValues(alpha: 0.15),
                      borderRadius: BorderRadius.circular(16),
                      border: Border.all(
                        color: DaiChainColors.gold.withValues(alpha: 0.35),
                      ),
                    ),
                    child: const Icon(
                      Icons.account_balance_wallet_rounded,
                      color: DaiChainColors.goldSoft,
                      size: 32,
                    ),
                  ),
                  const SizedBox(width: 16),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'Carteira Web3',
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 28,
                            fontWeight: FontWeight.bold,
                            color: Colors.white,
                          ),
                        ),
                        const SizedBox(height: 4),
                        Text(
                          'Gestão de chaves públicas, conexões e custódia segura na rede DAI Chain (0xAE7).',
                          style: GoogleFonts.outfit(
                            fontSize: 14,
                            color: DaiChainColors.mist,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 24),

              // Banners de Erro ou Sucesso
              if (walletState.errorMessage != null) ...[
                Container(
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: DaiChainColors.danger.withValues(alpha: 0.15),
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(
                      color: DaiChainColors.danger.withValues(alpha: 0.45),
                    ),
                  ),
                  child: Row(
                    children: [
                      const Icon(Icons.error_outline_rounded, color: DaiChainColors.danger),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Text(
                          walletState.errorMessage!,
                          style: GoogleFonts.outfit(color: Colors.white, fontSize: 13),
                        ),
                      ),
                      Semantics(
                        button: true,
                        label: 'Fechar alerta de erro',
                        child: IconButton(
                          icon: const Icon(Icons.close, size: 18, color: DaiChainColors.mist),
                          tooltip: 'Fechar mensagem',
                          onPressed: () => ref.read(walletStateProvider.notifier).clearMessages(),
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 16),
              ],

              if (walletState.successMessage != null) ...[
                Container(
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: DaiChainColors.success.withValues(alpha: 0.15),
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(
                      color: DaiChainColors.success.withValues(alpha: 0.45),
                    ),
                  ),
                  child: Row(
                    children: [
                      const Icon(Icons.check_circle_outline_rounded, color: DaiChainColors.success),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Text(
                          walletState.successMessage!,
                          style: GoogleFonts.outfit(color: Colors.white, fontSize: 13),
                        ),
                      ),
                      Semantics(
                        button: true,
                        label: 'Fechar mensagem de sucesso',
                        child: IconButton(
                          icon: const Icon(Icons.close, size: 18, color: DaiChainColors.mist),
                          tooltip: 'Fechar mensagem',
                          onPressed: () => ref.read(walletStateProvider.notifier).clearMessages(),
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 16),
              ],

              // Estado: CARTEIRA ATIVA
              if (walletState.hasWallet) ...[
                _ActiveWalletCard(
                  state: walletState,
                  onCopy: () => _copyToClipboard(walletState.address!),
                  onCopySignature: (sig) => _copyToClipboard(sig, message: 'Assinatura copiada!'),
                  onDisconnect: () =>
                      ref.read(walletStateProvider.notifier).disconnectWallet(),
                  onSignMessage: _onSignMessagePoC,
                  onSend: () => context.go('/wallet/send'),
                  onReceive: () => context.go('/wallet/receive'),
                  onHistory: () => context.go('/wallet/history'),
                  onPayments: () => context.go('/wallet/payments'),
                  onContacts: () => context.go('/contacts'),
                  onNfts: () => context.go('/wallet/nfts'),
                  onContractsLab: () => context.go('/lab/contracts'),
                ),
                const SizedBox(height: 24),
                _PortfolioSection(
                  portfolio: portfolioState,
                  onRefresh: () => ref.read(portfolioStateProvider.notifier).refresh(),
                ),
              ] else ...[
                // Estado: SEM CARTEIRA ATIVA (Criar, Conectar ou Injetada)
                _WalletSetupPanel(
                  isLoading: walletState.isLoading,
                  enableInjectedProvider: featureFlags.enableInjectedProvider,
                  onCreateCustodial: () =>
                      ref.read(walletStateProvider.notifier).createCustodialWallet(),
                  onConnectInjected: () =>
                      ref.read(walletStateProvider.notifier).connectInjectedWallet(),
                  connectController: _connectAddressController,
                  formKey: _formKey,
                  onConnectAddress: _onConnectAddress,
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

/// Card de exibição da carteira ativa com endereço truncado, badges e PoC de assinatura
class _ActiveWalletCard extends StatelessWidget {
  const _ActiveWalletCard({
    required this.state,
    required this.onCopy,
    required this.onCopySignature,
    required this.onDisconnect,
    required this.onSignMessage,
    required this.onSend,
    required this.onReceive,
    required this.onHistory,
    required this.onPayments,
    required this.onContacts,
    required this.onNfts,
    required this.onContractsLab,
  });

  final WalletState state;
  final VoidCallback onCopy;
  final ValueChanged<String> onCopySignature;
  final VoidCallback onDisconnect;
  final VoidCallback onSignMessage;
  final VoidCallback onSend;
  final VoidCallback onReceive;
  final VoidCallback onHistory;
  final VoidCallback onPayments;
  final VoidCallback onContacts;
  final VoidCallback onNfts;
  final VoidCallback onContractsLab;

  @override
  Widget build(BuildContext context) {
    final (badgeLabel, badgeColor) = switch (state.mode) {
      WalletMode.custodial => ('CUSTÓDIA GERENCIADA (NÓ)', DaiChainColors.warning),
      WalletMode.injected => ('EXTENSÃO WEB3 (METAMASK)', DaiChainColors.goldSoft),
      WalletMode.connected => ('ENDEREÇO CONECTADO (WATCH-ONLY)', DaiChainColors.success),
      WalletMode.none => ('SEM CARTEIRA', DaiChainColors.mist),
    };

    return GlassPanel(
      padding: const EdgeInsets.all(28),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Expanded(
                child: Wrap(
                  spacing: 8,
                  runSpacing: 6,
                  children: [
                    const _BadgeChip(
                      label: 'REDE: 0xAE7 (DAI CHAIN)',
                      color: DaiChainColors.goldSoft,
                    ),
                    _BadgeChip(
                      label: badgeLabel,
                      color: badgeColor,
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 8),
              IconButton(
                key: const Key('wallet_disconnect_button'),
                icon: const Icon(Icons.logout_rounded, color: DaiChainColors.mist),
                tooltip: 'Desconectar carteira',
                onPressed: onDisconnect,
              ),
            ],
          ),
          const SizedBox(height: 20),
          Text(
            'Endereço Público Ativo',
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.w500,
              color: DaiChainColors.mist,
            ),
          ),
          const SizedBox(height: 8),

          // Endereço Truncado em Destaque
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
            decoration: BoxDecoration(
              color: DaiChainColors.slateMid.withValues(alpha: 0.8),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: DaiChainColors.glassBorder),
            ),
            child: Row(
              children: [
                const Icon(
                  Icons.shield_outlined,
                  color: DaiChainColors.goldSoft,
                  size: 22,
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        state.truncatedAddress,
                        key: const Key('wallet_truncated_address_text'),
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 18,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                          letterSpacing: 0.5,
                        ),
                      ),
                      const SizedBox(height: 2),
                      SelectableText(
                        state.address ?? '',
                        key: const Key('wallet_full_address_text'),
                        style: GoogleFonts.outfit(
                          fontSize: 12,
                          color: DaiChainColors.mist,
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 8),
                IconButton(
                  key: const Key('wallet_copy_address_button'),
                  icon: const Icon(Icons.copy_rounded, color: DaiChainColors.goldSoft),
                  tooltip: 'Copiar Endereço Completo',
                  onPressed: onCopy,
                ),
              ],
            ),
          ),
          const SizedBox(height: 20),

          // Botões de Ação Rápida: Enviar, Receber e Histórico (W05 / W06 / W08 • Sprint 14 & 15)
          Row(
            children: [
              Expanded(
                child: PrimaryButton(
                  key: const Key('wallet_send_button'),
                  label: 'Enviar',
                  icon: Icons.arrow_upward_rounded,
                  onPressed: onSend,
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: OutlinedButton.icon(
                  key: const Key('wallet_receive_button'),
                  style: OutlinedButton.styleFrom(
                    padding: const EdgeInsets.symmetric(vertical: 16),
                    side: const BorderSide(color: DaiChainColors.goldSoft),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                  icon: const Icon(Icons.arrow_downward_rounded, color: DaiChainColors.goldSoft, size: 18),
                  label: Text(
                    'Receber',
                    style: GoogleFonts.spaceGrotesk(
                      color: DaiChainColors.goldSoft,
                      fontWeight: FontWeight.bold,
                      fontSize: 14,
                    ),
                  ),
                  onPressed: onReceive,
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: OutlinedButton.icon(
                  key: const Key('wallet_history_button'),
                  style: OutlinedButton.styleFrom(
                    padding: const EdgeInsets.symmetric(vertical: 16),
                    side: BorderSide(color: Colors.white.withValues(alpha: 0.2)),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                  icon: const Icon(Icons.history_rounded, color: Colors.white, size: 18),
                  label: Text(
                    'Histórico',
                    style: GoogleFonts.spaceGrotesk(
                      color: Colors.white,
                      fontWeight: FontWeight.bold,
                      fontSize: 14,
                    ),
                  ),
                  onPressed: onHistory,
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          Row(
            children: [
              Expanded(
                child: OutlinedButton.icon(
                  key: const Key('wallet_payments_button'),
                  style: OutlinedButton.styleFrom(
                    padding: const EdgeInsets.symmetric(vertical: 14),
                    side: BorderSide(color: DaiChainColors.gold.withValues(alpha: 0.3)),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                  icon: const Icon(Icons.receipt_long_rounded, color: DaiChainColors.gold, size: 18),
                  label: Text(
                    'Cobranças & Chaves',
                    style: GoogleFonts.spaceGrotesk(
                      color: DaiChainColors.gold,
                      fontWeight: FontWeight.bold,
                      fontSize: 13,
                    ),
                  ),
                  onPressed: onPayments,
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: OutlinedButton.icon(
                  key: const Key('wallet_contacts_button'),
                  style: OutlinedButton.styleFrom(
                    padding: const EdgeInsets.symmetric(vertical: 14),
                    side: BorderSide(color: DaiChainColors.goldSoft.withValues(alpha: 0.3)),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                  icon: const Icon(Icons.contacts_rounded, color: DaiChainColors.goldSoft, size: 18),
                  label: Text(
                    'Contatos (C01)',
                    style: GoogleFonts.spaceGrotesk(
                      color: DaiChainColors.goldSoft,
                      fontWeight: FontWeight.bold,
                      fontSize: 13,
                    ),
                  ),
                  onPressed: onContacts,
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          Row(
            children: [
              Expanded(
                child: OutlinedButton.icon(
                  key: const Key('wallet_nfts_button'),
                  style: OutlinedButton.styleFrom(
                    padding: const EdgeInsets.symmetric(vertical: 14),
                    side: BorderSide(color: DaiChainColors.gold.withValues(alpha: 0.3)),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                  icon: const Icon(Icons.collections_bookmark_rounded, color: DaiChainColors.gold, size: 18),
                  label: Text(
                    'NFTs (C08)',
                    style: GoogleFonts.spaceGrotesk(
                      color: DaiChainColors.gold,
                      fontWeight: FontWeight.bold,
                      fontSize: 13,
                    ),
                  ),
                  onPressed: onNfts,
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: OutlinedButton.icon(
                  key: const Key('wallet_contracts_lab_button'),
                  style: OutlinedButton.styleFrom(
                    padding: const EdgeInsets.symmetric(vertical: 14),
                    side: BorderSide(color: DaiChainColors.warning.withValues(alpha: 0.3)),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                  icon: const Icon(Icons.science_rounded, color: DaiChainColors.warning, size: 18),
                  label: Text(
                    'AI Lab (C09)',
                    style: GoogleFonts.spaceGrotesk(
                      color: DaiChainColors.warning,
                      fontWeight: FontWeight.bold,
                      fontSize: 13,
                    ),
                  ),
                  onPressed: onContractsLab,
                ),
              ),
            ],
          ),
          const SizedBox(height: 20),

          // Seção Específica para Injected Provider: PoC de Assinatura (Sprint 12)
          if (state.isInjected) ...[
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: DaiChainColors.deepTeal.withValues(alpha: 0.25),
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: DaiChainColors.goldSoft.withValues(alpha: 0.3)),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      const Icon(Icons.draw_rounded, color: DaiChainColors.goldSoft, size: 20),
                      const SizedBox(width: 8),
                      Text(
                        'PoC de Assinatura de Mensagem (EIP-191)',
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 14,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  Text(
                    'Demonstração da capacidade de assinar mensagens criptográficas de desafio através '
                    'da extensão MetaMask/Rabby sem envio de transação ou gasto de gás.',
                    style: GoogleFonts.outfit(
                      fontSize: 12,
                      color: DaiChainColors.mist,
                    ),
                  ),
                  const SizedBox(height: 12),
                  PrimaryButton(
                    key: const Key('wallet_sign_message_button'),
                    label: 'Assinar Mensagem de Desafio',
                    icon: Icons.edit_note_rounded,
                    loading: state.isSigning,
                    expanded: false,
                    onPressed: onSignMessage,
                  ),
                  if (state.lastSignature != null) ...[
                    const SizedBox(height: 12),
                    Container(
                      padding: const EdgeInsets.all(10),
                      decoration: BoxDecoration(
                        color: DaiChainColors.slate.withValues(alpha: 0.7),
                        borderRadius: BorderRadius.circular(8),
                      ),
                      child: Row(
                        children: [
                          Expanded(
                            child: SelectableText(
                              state.lastSignature!,
                              key: const Key('wallet_signature_result_text'),
                              style: const TextStyle(
                                fontFamily: 'monospace',
                                fontSize: 11,
                                color: DaiChainColors.goldSoft,
                              ),
                            ),
                          ),
                          IconButton(
                            icon: const Icon(Icons.copy, size: 16, color: DaiChainColors.mist),
                            tooltip: 'Copiar assinatura',
                            onPressed: () => onCopySignature(state.lastSignature!),
                          ),
                        ],
                      ),
                    ),
                  ],
                ],
              ),
            ),
            const SizedBox(height: 20),
          ],

          // Transparência de Segurança e Custódia
          Container(
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: DaiChainColors.slate.withValues(alpha: 0.5),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
            ),
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Icon(
                  Icons.lock_outline_rounded,
                  size: 18,
                  color: DaiChainColors.goldSoft,
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: Text(
                    state.isInjected
                        ? 'Modo Provedor Injetado (MetaMask / Rabby): As chaves privadas permanecem isoladas '
                            'com total segurança dentro da sua extensão de carteira. O frontend nunca tem acesso aos '
                            'seus segredos ou chaves privadas.'
                        : state.mode == WalletMode.custodial
                            ? 'Modelo de Custódia Segura: Esta carteira é operada pelo Orquestrador central. '
                                'Em conformidade com as diretrizes de segurança da Web, nenhuma chave privada é armazenada '
                                'ou exposta no navegador cliente, eliminando riscos de vazamento por extensões maliciosas ou XSS.'
                            : 'Modo Watch-Only: O endereço público está conectado para acompanhamento de saldos e transações. '
                                'Nenhuma assinatura ou movimentação de fundos ocorre sem validação explícita.',
                    style: GoogleFonts.outfit(
                      fontSize: 12,
                      color: DaiChainColors.mist,
                      height: 1.4,
                    ),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

/// Painel para configuração inicial da carteira com suporte a Injected Provider
class _WalletSetupPanel extends StatelessWidget {
  const _WalletSetupPanel({
    required this.isLoading,
    required this.enableInjectedProvider,
    required this.onCreateCustodial,
    required this.onConnectInjected,
    required this.connectController,
    required this.formKey,
    required this.onConnectAddress,
  });

  final bool isLoading;
  final bool enableInjectedProvider;
  final VoidCallback onCreateCustodial;
  final VoidCallback onConnectInjected;
  final TextEditingController connectController;
  final GlobalKey<FormState> formKey;
  final VoidCallback onConnectAddress;

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        // Opção Spike Sprint 12: Conectar via Extensão Web3 (MetaMask)
        if (enableInjectedProvider) ...[
          GlassPanel(
            padding: const EdgeInsets.all(24),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const Icon(
                      Icons.extension_rounded,
                      color: DaiChainColors.goldSoft,
                      size: 22,
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Text(
                        'Conectar Extensão Web3 (MetaMask / Rabby / Brave)',
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 18,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                Text(
                  'Conecte sua carteira externa via provedor injetado no navegador (EIP-1193). '
                  'Suas chaves privadas permanecem 100% protegidas dentro da sua extensão e você autoriza '
                  'assinaturas diretamente pelo popup.',
                  style: GoogleFonts.outfit(
                    fontSize: 13,
                    color: DaiChainColors.mist,
                    height: 1.4,
                  ),
                ),
                const SizedBox(height: 20),
                PrimaryButton(
                  key: const Key('wallet_connect_injected_button'),
                  label: 'Conectar MetaMask / Extensão',
                  icon: Icons.link_rounded,
                  loading: isLoading,
                  expanded: false,
                  onPressed: onConnectInjected,
                ),
              ],
            ),
          ),
          const SizedBox(height: 20),
          _SectionDivider(label: 'OU'),
          const SizedBox(height: 20),
        ],

        // Opção 1: Criar via Orquestrador
        GlassPanel(
          padding: const EdgeInsets.all(24),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  const Icon(
                    Icons.auto_awesome_rounded,
                    color: DaiChainColors.goldSoft,
                    size: 22,
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      'Criar Carteira via Orquestrador (Server-side)',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 18,
                        fontWeight: FontWeight.bold,
                        color: Colors.white,
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Text(
                'Gera uma nova carteira on-chain no nó central com custódia gerenciada. '
                'O Orquestrador gera o par de chaves e o frontend descarta quaisquer segredos na recepção '
                'através de sanitização profunda, mantendo no navegador apenas seu endereço público.',
                style: GoogleFonts.outfit(
                  fontSize: 13,
                  color: DaiChainColors.mist,
                  height: 1.4,
                ),
              ),
              const SizedBox(height: 20),
              PrimaryButton(
                key: const Key('wallet_create_button'),
                label: 'Criar Carteira Gerenciada',
                icon: Icons.add_circle_outline_rounded,
                loading: isLoading,
                expanded: false,
                onPressed: onCreateCustodial,
              ),
            ],
          ),
        ),
        const SizedBox(height: 20),
        _SectionDivider(label: 'OU'),
        const SizedBox(height: 20),

        // Opção 2: Conectar Endereço Existente
        GlassPanel(
          padding: const EdgeInsets.all(24),
          child: Form(
            key: formKey,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const Icon(
                      Icons.link_rounded,
                      color: DaiChainColors.goldSoft,
                      size: 22,
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Text(
                        'Conectar Endereço Existente (Watch-Only)',
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 18,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                Text(
                  'Informe seu endereço público Ethereum ou DAI Chain (0x...) para acompanhar saldos e históricos. '
                  'Nunca informe sua seed phrase ou chave privada.',
                  style: GoogleFonts.outfit(
                    fontSize: 13,
                    color: DaiChainColors.mist,
                  ),
                ),
                const SizedBox(height: 16),
                TextFormField(
                  key: const Key('wallet_connect_address_input'),
                  controller: connectController,
                  style: GoogleFonts.outfit(color: Colors.white, fontSize: 14),
                  decoration: InputDecoration(
                    hintText: '0x71C634C2447934366130ef50c1E21980327f3B29',
                    hintStyle: GoogleFonts.outfit(
                      color: DaiChainColors.mist.withValues(alpha: 0.4),
                      fontSize: 13,
                    ),
                    prefixIcon: const Icon(
                      Icons.tag_rounded,
                      color: DaiChainColors.mist,
                      size: 18,
                    ),
                  ),
                  validator: (value) {
                    final clean = value?.trim() ?? '';
                    if (clean.isEmpty) {
                      return 'Informe o endereço público da carteira';
                    }
                    if (!RegExp(r'^0x[a-fA-F0-9]{40}$').hasMatch(clean)) {
                      return 'Endereço inválido. Deve começar com 0x e conter 40 caracteres hexadecimais';
                    }
                    return null;
                  },
                ),
                const SizedBox(height: 16),
                PrimaryButton(
                  key: const Key('wallet_connect_address_button'),
                  label: 'Conectar Endereço',
                  icon: Icons.check_circle_outline_rounded,
                  expanded: false,
                  onPressed: onConnectAddress,
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }
}

class _SectionDivider extends StatelessWidget {
  const _SectionDivider({required this.label});

  final String label;

  @override
  Widget build(BuildContext context) {
    return Row(
      children: [
        Expanded(child: Divider(color: Colors.white.withValues(alpha: 0.1))),
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 16),
          child: Text(
            label,
            style: GoogleFonts.spaceGrotesk(
              fontSize: 12,
              fontWeight: FontWeight.bold,
              color: DaiChainColors.mist,
            ),
          ),
        ),
        Expanded(child: Divider(color: Colors.white.withValues(alpha: 0.1))),
      ],
    );
  }
}

class _BadgeChip extends StatelessWidget {
  const _BadgeChip({
    required this.label,
    required this.color,
  });

  final String label;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.15),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: color.withValues(alpha: 0.4)),
      ),
      child: Text(
        label,
        style: GoogleFonts.outfit(
          fontSize: 11,
          fontWeight: FontWeight.w600,
          color: color,
        ),
      ),
    );
  }
}

/// Seção visual de saldos e portfólio (W03 • Sprint 13)
class _PortfolioSection extends StatelessWidget {
  const _PortfolioSection({
    required this.portfolio,
    required this.onRefresh,
  });

  final PortfolioState portfolio;
  final VoidCallback onRefresh;

  @override
  Widget build(BuildContext context) {
    final sourceBadgeLabel = switch (portfolio.source) {
      'orchestrator' => 'FONTE: ORQUESTRADOR PROXY',
      'chain' => 'FONTE: ON-CHAIN RPC (0xAE7)',
      'fallback_zero' => 'FONTE: FALLBACK LOCAL',
      _ => 'PORTFÓLIO',
    };

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        // Cabeçalho da Seção de Portfólio
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          crossAxisAlignment: CrossAxisAlignment.center,
          children: [
            Row(
              children: [
                const Icon(
                  Icons.pie_chart_outline_rounded,
                  color: DaiChainColors.goldSoft,
                  size: 22,
                ),
                const SizedBox(width: 10),
                Text(
                  'Saldos e Portfólio',
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 20,
                    fontWeight: FontWeight.bold,
                    color: Colors.white,
                  ),
                ),
              ],
            ),
            Row(
              children: [
                _BadgeChip(
                  label: sourceBadgeLabel,
                  color: DaiChainColors.goldSoft,
                ),
                const SizedBox(width: 8),
                IconButton(
                  key: const Key('portfolio_refresh_button'),
                  icon: portfolio.isRefreshing
                      ? const SizedBox(
                          width: 16,
                          height: 16,
                          child: CircularProgressIndicator(
                            strokeWidth: 2,
                            color: DaiChainColors.goldSoft,
                          ),
                        )
                      : const Icon(Icons.refresh_rounded, color: DaiChainColors.goldSoft),
                  tooltip: 'Atualizar saldos',
                  onPressed: portfolio.isRefreshing ? null : onRefresh,
                ),
              ],
            ),
          ],
        ),
        const SizedBox(height: 12),

        // Estado: Loading inicial (Skeleton)
        if (portfolio.isLoading) ...[
          const BalanceSkeleton(key: Key('portfolio_skeleton_loading')),
        ] else ...[
          // Card de Saldo Consolidado Total
          GlassPanel(
            padding: const EdgeInsets.all(24),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Saldo Disponível Consolidado',
                  style: GoogleFonts.outfit(
                    fontSize: 13,
                    fontWeight: FontWeight.w500,
                    color: DaiChainColors.mist,
                  ),
                ),
                const SizedBox(height: 6),
                Text(
                  portfolio.totalAvailableDisplay,
                  key: const Key('portfolio_total_balance_text'),
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 32,
                    fontWeight: FontWeight.bold,
                    color: Colors.white,
                  ),
                ),
                if (portfolio.totalCommittedOutgoingCents > 0 ||
                    portfolio.totalPendingIncomingCents > 0) ...[
                  const SizedBox(height: 12),
                  const Divider(color: DaiChainColors.glassBorder),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 16,
                    runSpacing: 8,
                    children: [
                      if (portfolio.totalCommittedOutgoingCents > 0)
                        Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            const Icon(
                              Icons.arrow_upward_rounded,
                              size: 14,
                              color: DaiChainColors.warning,
                            ),
                            const SizedBox(width: 4),
                            Text(
                              'Saídas em voo: - ${AmountCents.formatFromCents(portfolio.totalCommittedOutgoingCents, symbol: 'DTC')}',
                              style: GoogleFonts.outfit(
                                fontSize: 12,
                                color: DaiChainColors.warning,
                                fontWeight: FontWeight.w500,
                              ),
                            ),
                          ],
                        ),
                      if (portfolio.totalPendingIncomingCents > 0)
                        Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            const Icon(
                              Icons.arrow_downward_rounded,
                              size: 14,
                              color: DaiChainColors.success,
                            ),
                            const SizedBox(width: 4),
                            Text(
                              'Entradas pendentes: + ${AmountCents.formatFromCents(portfolio.totalPendingIncomingCents, symbol: 'DTC')}',
                              style: GoogleFonts.outfit(
                                fontSize: 12,
                                color: DaiChainColors.success,
                                fontWeight: FontWeight.w500,
                              ),
                            ),
                          ],
                        ),
                    ],
                  ),
                ],
              ],
            ),
          ),
          const SizedBox(height: 16),

          // Lista de Ativos Individuais
          if (portfolio.isEmpty) ...[
            Container(
              padding: const EdgeInsets.all(24),
              decoration: BoxDecoration(
                color: DaiChainColors.slate.withValues(alpha: 0.5),
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
              ),
              child: Center(
                child: Column(
                  children: [
                    const Icon(
                      Icons.account_balance_wallet_outlined,
                      color: DaiChainColors.mist,
                      size: 32,
                    ),
                    const SizedBox(height: 8),
                    Text(
                      'Carteira sem saldo ativo',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 16,
                        fontWeight: FontWeight.w600,
                        color: Colors.white,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      'Nenhum ativo detectado nesta carteira. Utilize o endereço público acima para receber tokens na rede DAI Chain.',
                      textAlign: TextAlign.center,
                      style: GoogleFonts.outfit(
                        fontSize: 13,
                        color: DaiChainColors.mist,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ] else ...[
            for (final asset in portfolio.assets) ...[
              _AssetCard(asset: asset),
              const SizedBox(height: 10),
            ],
          ],
        ],
      ],
    );
  }
}

/// Card individual para cada ativo do portfólio (DTC, ETH, USDT, USDC)
class _AssetCard extends StatelessWidget {
  const _AssetCard({required this.asset});

  final AssetBalance asset;

  @override
  Widget build(BuildContext context) {
    final (iconColor, iconData) = switch (asset.symbol) {
      'DTC' || 'DAI' => (DaiChainColors.goldSoft, Icons.toll_rounded),
      'ETH' => (const Color(0xFF627EEA), Icons.diamond_outlined),
      'USDT' => (DaiChainColors.success, Icons.attach_money_rounded),
      'USDC' => (const Color(0xFF2775CA), Icons.monetization_on_outlined),
      _ => (DaiChainColors.mist, Icons.token_rounded),
    };

    return GlassPanel(
      padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 16),
      child: Row(
        children: [
          Container(
            padding: const EdgeInsets.all(10),
            decoration: BoxDecoration(
              color: iconColor.withValues(alpha: 0.15),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: iconColor.withValues(alpha: 0.35)),
            ),
            child: Icon(iconData, color: iconColor, size: 22),
          ),
          const SizedBox(width: 16),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Text(
                      asset.symbol,
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 16,
                        fontWeight: FontWeight.bold,
                        color: Colors.white,
                      ),
                    ),
                    if (asset.isNative) ...[
                      const SizedBox(width: 8),
                      const _BadgeChip(
                        label: 'NATIVO',
                        color: DaiChainColors.goldSoft,
                      ),
                    ],
                  ],
                ),
                const SizedBox(height: 2),
                Text(
                  asset.name,
                  style: GoogleFonts.outfit(
                    fontSize: 12,
                    color: DaiChainColors.mist,
                  ),
                ),
              ],
            ),
          ),
          Column(
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              Text(
                '${asset.symbol} ${asset.availableDisplay}',
                key: ValueKey('asset_balance_${asset.symbol}'),
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 16,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
              if (asset.hasCommitted) ...[
                const SizedBox(height: 2),
                Text(
                  'Pendentes: - ${asset.committedDisplay}',
                  style: GoogleFonts.outfit(
                    fontSize: 11,
                    color: DaiChainColors.warning,
                  ),
                ),
              ],
            ],
          ),
        ],
      ),
    );
  }
}

