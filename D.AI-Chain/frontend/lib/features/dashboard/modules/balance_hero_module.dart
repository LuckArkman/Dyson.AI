import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../core/money/amount_cents.dart';
import '../../../data/repositories/balance_repository.dart';
import '../../../data/repositories/market_repository.dart';
import '../../../data/repositories/wallet_repository.dart';
import '../../../ui/components/glass_panel.dart';
import '../../../ui/theme/daichain_theme.dart';
import '../dashboard_module.dart';

/// Provider para controle da visibilidade do saldo (ocultar/mostrar).
final balanceVisibilityProvider = StateProvider<bool>((ref) => true);

/// Módulo Hero de Saldo Consolidado (Sprint 17 • D01).
class BalanceHeroModule implements DashboardModule {
  const BalanceHeroModule();

  @override
  String get id => 'balance_hero';

  @override
  String get title => 'Saldo Consolidado';

  @override
  int get priority => 10;

  @override
  DashboardColumn get preferredColumn => DashboardColumn.main;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final portfolioState = ref.watch(portfolioStateProvider);
    final walletState = ref.watch(walletStateProvider);
    final marketState = ref.watch(marketStateProvider);
    final isVisible = ref.watch(balanceVisibilityProvider);

    final totalCents = portfolioState.totalAvailableCents;
    final totalDtcFormatted = AmountCents.formatFromCents(totalCents);

    // Estimativa fiduciária em BRL
    final dtcBrlTicker = marketState.items.firstWhere(
      (t) => t.pair == 'DTC/BRL',
      orElse: () => const MarketTickerItem(
        pair: 'DTC/BRL',
        baseAsset: 'DTC',
        quoteAsset: 'BRL',
        price: 8.19,
        changePercent24h: 2.45,
      ),
    );

    final dtcNumeric = totalCents / 100.0;
    final estimatedBrl = dtcNumeric * dtcBrlTicker.price;

    return GlassPanel(
      key: const ValueKey('balance_hero_card'),
      padding: const EdgeInsets.all(24),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Wrap(
            alignment: WrapAlignment.spaceBetween,
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 8,
            runSpacing: 8,
            children: [
              Wrap(
                spacing: 8,
                runSpacing: 4,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                    decoration: BoxDecoration(
                      color: DaiChainColors.gold.withValues(alpha: 0.15),
                      borderRadius: BorderRadius.circular(12),
                      border: Border.all(
                        color: DaiChainColors.gold.withValues(alpha: 0.35),
                      ),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Container(
                          width: 6,
                          height: 6,
                          decoration: const BoxDecoration(
                            shape: BoxShape.circle,
                            color: DaiChainColors.gold,
                          ),
                        ),
                        const SizedBox(width: 6),
                        Text(
                          '0xAE7 (DAI CHAIN)',
                          style: GoogleFonts.outfit(
                            fontSize: 11,
                            fontWeight: FontWeight.bold,
                            color: DaiChainColors.gold,
                            letterSpacing: 0.4,
                          ),
                        ),
                      ],
                    ),
                  ),
                  if (walletState.hasWallet)
                    InkWell(
                      onTap: () {
                        Clipboard.setData(ClipboardData(text: walletState.address!));
                        ScaffoldMessenger.of(context).showSnackBar(
                          const SnackBar(
                            content: Text('Endereço da carteira copiado!'),
                            duration: Duration(seconds: 2),
                          ),
                        );
                      },
                      borderRadius: BorderRadius.circular(8),
                      child: Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Text(
                              walletState.truncatedAddress,
                              key: const ValueKey('balance_hero_address_text'),
                              style: GoogleFonts.sourceCodePro(
                                fontSize: 11,
                                color: DaiChainColors.mist,
                              ),
                            ),
                            const SizedBox(width: 4),
                            const Icon(
                              Icons.copy_rounded,
                              size: 12,
                              color: DaiChainColors.mist,
                            ),
                          ],
                        ),
                      ),
                    ),
                ],
              ),
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  IconButton(
                    key: const ValueKey('balance_hero_visibility_button'),
                    icon: Icon(
                      isVisible ? Icons.visibility_outlined : Icons.visibility_off_outlined,
                      size: 18,
                      color: DaiChainColors.mist,
                    ),
                    tooltip: isVisible ? 'Ocultar saldo' : 'Exibir saldo',
                    onPressed: () {
                      ref.read(balanceVisibilityProvider.notifier).state = !isVisible;
                    },
                  ),
                  IconButton(
                    key: const ValueKey('balance_hero_refresh_button'),
                    icon: portfolioState.isLoading
                        ? const SizedBox(
                            width: 14,
                            height: 14,
                            child: CircularProgressIndicator(
                              strokeWidth: 2,
                              color: DaiChainColors.gold,
                            ),
                          )
                        : const Icon(Icons.refresh_rounded, size: 18, color: DaiChainColors.gold),
                    tooltip: 'Atualizar saldos',
                    onPressed: () {
                      ref.read(portfolioStateProvider.notifier).refresh();
                      ref.read(marketStateProvider.notifier).refresh();
                    },
                  ),
                ],
              ),
            ],
          ),
          const SizedBox(height: 16),
          Text(
            'Saldo Total Estimado',
            style: GoogleFonts.outfit(
              fontSize: 13,
              fontWeight: FontWeight.w500,
              color: DaiChainColors.mist,
            ),
          ),
          const SizedBox(height: 4),
          Row(
            crossAxisAlignment: CrossAxisAlignment.baseline,
            textBaseline: TextBaseline.alphabetic,
            children: [
              Text(
                isVisible ? totalDtcFormatted : '••••••••',
                key: const ValueKey('balance_hero_amount_text'),
                style: GoogleFonts.outfit(
                  fontSize: 36,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                  letterSpacing: -0.5,
                ),
              ),
              const SizedBox(width: 8),
              Text(
                'DTC',
                style: GoogleFonts.outfit(
                  fontSize: 18,
                  fontWeight: FontWeight.bold,
                  color: DaiChainColors.gold,
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          Text(
            isVisible
                ? '≈ R\$ ${estimatedBrl.toStringAsFixed(2)} • \$ ${(dtcNumeric * 1.45).toStringAsFixed(2)} USD'
                : '≈ R\$ ••••••',
            key: const ValueKey('balance_hero_fiat_text'),
            style: GoogleFonts.outfit(
              fontSize: 13,
              color: DaiChainColors.mist,
              fontWeight: FontWeight.w500,
            ),
          ),
        ],
      ),
    );
  }
}
