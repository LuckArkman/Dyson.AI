import 'package:flutter_riverpod/flutter_riverpod.dart';

/// Configuração de Feature Flags para integrações com carteiras externas Web3 (Sprint 12).
class WalletFeatureFlags {
  const WalletFeatureFlags({
    this.enableInjectedProvider = true,
    this.enableWalletConnect = false, // Spike Sprint 12: NO-GO / Adiado para fase futura
  });

  /// Habilita ou desabilita a integração com provedores injetados no navegador (MetaMask, Rabby, Brave).
  final bool enableInjectedProvider;

  /// Habilita ou desabilita o modal de conexão WalletConnect v2 Cloud Relay.
  final bool enableWalletConnect;

  WalletFeatureFlags copyWith({
    bool? enableInjectedProvider,
    bool? enableWalletConnect,
  }) {
    return WalletFeatureFlags(
      enableInjectedProvider: enableInjectedProvider ?? this.enableInjectedProvider,
      enableWalletConnect: enableWalletConnect ?? this.enableWalletConnect,
    );
  }
}

/// Provedor global das feature flags de carteira.
final walletFeatureFlagsProvider = Provider<WalletFeatureFlags>((ref) {
  return const WalletFeatureFlags();
});
