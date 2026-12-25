import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../data/repositories/auth_repository.dart';
import '../../data/repositories/nft_repository.dart';
import '../../data/repositories/wallet_repository.dart';
import '../../domain/nft/nft_item.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página de Galeria de NFTs e Colecionáveis da Carteira (C08 • Sprint 33).
class NftGalleryPage extends ConsumerStatefulWidget {
  const NftGalleryPage({super.key, this.initialAddress});

  final String? initialAddress;

  @override
  ConsumerState<NftGalleryPage> createState() => _NftGalleryPageState();
}

class _NftGalleryPageState extends ConsumerState<NftGalleryPage> {
  final TextEditingController _addressController = TextEditingController();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      _initWalletAddress();
    });
  }

  void _initWalletAddress() {
    final walletState = ref.read(walletStateProvider);
    final authState = ref.read(authStateProvider);

    String? target = widget.initialAddress;
    if (target == null || target.isEmpty) {
      target = walletState.address;
    }
    if (target == null || target.isEmpty) {
      target = (authState.user?['WalletAddress'] ??
              authState.user?['walletAddress'] ??
              authState.user?['wallet_address'] ??
              '')
          .toString();
    }
    final finalTarget = target.isEmpty
        ? '0x71C634C2447934366130ef50c1E21980327f3B29'
        : target;

    _addressController.text = finalTarget;
    ref.read(nftGalleryProvider.notifier).loadWalletNfts(finalTarget);
  }

  @override
  void dispose() {
    _addressController.dispose();
    super.dispose();
  }

  void _searchAddress() {
    final addr = _addressController.text.trim();
    if (addr.isNotEmpty) {
      ref.read(nftGalleryProvider.notifier).loadWalletNfts(addr);
    }
  }

  @override
  Widget build(BuildContext context) {
    final state = ref.watch(nftGalleryProvider);

    return Scaffold(
      backgroundColor: DaiChainColors.slate,
      body: Container(
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: Column(
            children: [
              // Barra Superior
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 16),
                child: Row(
                  children: [
                    IconButton(
                      tooltip: 'Voltar à Carteira',
                      icon: const Icon(Icons.arrow_back, color: DaiChainColors.mist),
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
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Row(
                            children: [
                              Text(
                                'Galeria de NFTs',
                                style: GoogleFonts.outfit(
                                  fontSize: 22,
                                  fontWeight: FontWeight.bold,
                                  color: DaiChainColors.mist,
                                ),
                              ),
                              const SizedBox(width: 10),
                              Container(
                                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                                decoration: BoxDecoration(
                                  color: DaiChainColors.gold.withValues(alpha: 0.15),
                                  borderRadius: BorderRadius.circular(6),
                                  border: Border.all(
                                    color: DaiChainColors.gold.withValues(alpha: 0.3),
                                  ),
                                ),
                                child: Text(
                                  'ERC-721 / ERC-1155',
                                  style: GoogleFonts.spaceGrotesk(
                                    fontSize: 11,
                                    fontWeight: FontWeight.w600,
                                    color: DaiChainColors.goldSoft,
                                  ),
                                ),
                              ),
                            ],
                          ),
                          Text(
                            'Colecionáveis e tokens não-fungíveis emitidos na DAI Chain',
                            style: GoogleFonts.outfit(
                              fontSize: 13,
                              color: DaiChainColors.mist.withValues(alpha: 0.7),
                            ),
                          ),
                        ],
                      ),
                    ),
                    IconButton(
                      key: const Key('btn_refresh_nfts'),
                      tooltip: 'Recarregar NFTs',
                      icon: const Icon(Icons.refresh, color: DaiChainColors.gold),
                      onPressed: () => ref.read(nftGalleryProvider.notifier).refresh(),
                    ),
                  ],
                ),
              ),

              // Barra de Endereço / Carteira
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 8),
                child: Center(
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 960),
                    child: GlassPanel(
                      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                      child: Row(
                        children: [
                          const Icon(Icons.account_balance_wallet_outlined,
                              size: 20, color: DaiChainColors.gold),
                          const SizedBox(width: 12),
                          Expanded(
                            child: TextField(
                              key: const Key('nft_wallet_address_field'),
                              controller: _addressController,
                              onSubmitted: (_) => _searchAddress(),
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 13,
                                color: DaiChainColors.mist,
                              ),
                              decoration: InputDecoration(
                                isDense: true,
                                border: InputBorder.none,
                                hintText: 'Insira o endereço da carteira (0x...)',
                                hintStyle: GoogleFonts.spaceGrotesk(
                                  color: DaiChainColors.mist.withValues(alpha: 0.4),
                                  fontSize: 13,
                                ),
                              ),
                            ),
                          ),
                          TextButton.icon(
                            key: const Key('btn_search_nft_wallet'),
                            style: TextButton.styleFrom(
                              foregroundColor: DaiChainColors.gold,
                              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                            ),
                            icon: const Icon(Icons.search, size: 18),
                            label: const Text('Consultar'),
                            onPressed: _searchAddress,
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),

              // Conteúdo da Galeria
              Expanded(
                child: Center(
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 960),
                    child: _buildGalleryBody(context, state),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildGalleryBody(BuildContext context, NftGalleryState state) {
    if (state.isLoading) {
      return const Center(
        child: CircularProgressIndicator(color: DaiChainColors.gold),
      );
    }

    // AC Sprint 33: A galeria NÃO crasha se a API (:5097) estiver down
    if (state.isApiDown) {
      return Center(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(24),
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 540),
            child: GlassPanel(
              padding: const EdgeInsets.all(32),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Container(
                    padding: const EdgeInsets.all(18),
                    decoration: BoxDecoration(
                      color: DaiChainColors.warning.withValues(alpha: 0.15),
                      shape: BoxShape.circle,
                      border: Border.all(
                        color: DaiChainColors.warning.withValues(alpha: 0.4),
                      ),
                    ),
                    child: const Icon(
                      Icons.cloud_off_rounded,
                      color: DaiChainColors.warning,
                      size: 48,
                    ),
                  ),
                  const SizedBox(height: 20),
                  Text(
                    'Nó da Rede Indisponível',
                    key: const Key('api_down_title'),
                    style: GoogleFonts.outfit(
                      fontSize: 20,
                      fontWeight: FontWeight.bold,
                      color: DaiChainColors.mist,
                    ),
                  ),
                  const SizedBox(height: 10),
                  Text(
                    'Não foi possível estabelecer comunicação com o nó da DAI Chain (:5097). Seus colecionáveis permanecem 100% seguros na blockchain.',
                    style: GoogleFonts.outfit(
                      fontSize: 13,
                      color: DaiChainColors.mist.withValues(alpha: 0.8),
                      height: 1.5,
                    ),
                    textAlign: TextAlign.center,
                  ),
                  const SizedBox(height: 24),
                  PrimaryButton(
                    key: const Key('btn_retry_nft_gallery'),
                    label: 'Tentar Novamente',
                    icon: Icons.refresh_rounded,
                    onPressed: () => ref.read(nftGalleryProvider.notifier).refresh(),
                  ),
                ],
              ),
            ),
          ),
        ),
      );
    }

    if (state.hasError && !state.isApiDown) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(Icons.error_outline_rounded, size: 44, color: DaiChainColors.danger),
              const SizedBox(height: 12),
              Text(
                state.errorMessage ?? 'Ocorreu um erro ao consultar NFTs.',
                style: GoogleFonts.outfit(color: DaiChainColors.mist),
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 16),
              PrimaryButton(
                label: 'Tentar Novamente',
                icon: Icons.refresh,
                onPressed: () => ref.read(nftGalleryProvider.notifier).refresh(),
              ),
            ],
          ),
        ),
      );
    }

    if (state.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: GlassPanel(
            padding: const EdgeInsets.symmetric(horizontal: 36, vertical: 40),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(
                  Icons.collections_bookmark_outlined,
                  size: 56,
                  color: DaiChainColors.goldSoft,
                ),
                const SizedBox(height: 16),
                Text(
                  'Nenhum NFT Encontrado',
                  key: const Key('empty_wallet_nfts_title'),
                  style: GoogleFonts.outfit(
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                    color: DaiChainColors.mist,
                  ),
                ),
                const SizedBox(height: 8),
                Text(
                  'A carteira informada não possui tokens NFT cunhados ou recebidos nesta rede.',
                  style: GoogleFonts.outfit(
                    fontSize: 13,
                    color: DaiChainColors.mist.withValues(alpha: 0.7),
                  ),
                  textAlign: TextAlign.center,
                ),
              ],
            ),
          ),
        ),
      );
    }

    // Grid responsivo de NFTs
    return GridView.builder(
      padding: const EdgeInsets.all(24),
      gridDelegate: const SliverGridDelegateWithMaxCrossAxisExtent(
        maxCrossAxisExtent: 300,
        mainAxisSpacing: 20,
        crossAxisSpacing: 20,
        childAspectRatio: 0.76,
      ),
      itemCount: state.items.length,
      itemBuilder: (context, index) {
        final nft = state.items[index];
        return _buildNftCard(context, nft);
      },
    );
  }

  Widget _buildNftCard(BuildContext context, NftItem nft) {
    return GlassPanel(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          // Espaço Visual do NFT
          Expanded(
            child: ClipRRect(
              borderRadius: BorderRadius.circular(12),
              child: Container(
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    colors: [
                      DaiChainColors.deepTeal.withValues(alpha: 0.6),
                      DaiChainColors.slateMid,
                    ],
                    begin: Alignment.topLeft,
                    end: Alignment.bottomRight,
                  ),
                  border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
                ),
                child: Stack(
                  children: [
                    Center(
                      child: Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          Icon(
                            Icons.auto_awesome_rounded,
                            size: 48,
                            color: DaiChainColors.gold.withValues(alpha: 0.8),
                          ),
                          const SizedBox(height: 8),
                          Text(
                            nft.name,
                            style: GoogleFonts.outfit(
                              fontSize: 14,
                              fontWeight: FontWeight.bold,
                              color: DaiChainColors.goldSoft,
                            ),
                            textAlign: TextAlign.center,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                          ),
                        ],
                      ),
                    ),
                    Positioned(
                      top: 8,
                      right: 8,
                      child: Container(
                        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                        decoration: BoxDecoration(
                          color: DaiChainColors.slate.withValues(alpha: 0.8),
                          borderRadius: BorderRadius.circular(6),
                          border: Border.all(
                            color: DaiChainColors.gold.withValues(alpha: 0.3),
                          ),
                        ),
                        child: Text(
                          'Qtd: ${nft.amountOwned}',
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 11,
                            fontWeight: FontWeight.bold,
                            color: DaiChainColors.gold,
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
          const SizedBox(height: 12),

          // Título e Token ID
          Text(
            nft.name,
            style: GoogleFonts.outfit(
              fontSize: 16,
              fontWeight: FontWeight.bold,
              color: DaiChainColors.mist,
            ),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
          const SizedBox(height: 4),
          if (nft.description.isNotEmpty)
            Text(
              nft.description,
              style: GoogleFonts.outfit(
                fontSize: 12,
                color: DaiChainColors.mist.withValues(alpha: 0.7),
              ),
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
            ),
          const SizedBox(height: 8),

          // Rodapé do Card com TokenId e Copiar
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Flexible(
                child: Text(
                  nft.shortTokenId,
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 11,
                    color: DaiChainColors.mist.withValues(alpha: 0.6),
                  ),
                  overflow: TextOverflow.ellipsis,
                ),
              ),
              IconButton(
                tooltip: 'Copiar Token ID',
                icon: const Icon(Icons.copy_rounded, size: 14, color: DaiChainColors.mist),
                onPressed: () {
                  Clipboard.setData(ClipboardData(text: nft.tokenId));
                  ScaffoldMessenger.of(context).showSnackBar(
                    const SnackBar(
                      content: Text('Token ID copiado para a área de transferência!'),
                      duration: Duration(seconds: 2),
                    ),
                  );
                },
              ),
            ],
          ),
        ],
      ),
    );
  }
}
