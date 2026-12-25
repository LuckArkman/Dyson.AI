import 'package:flutter_riverpod/flutter_riverpod.dart';

/// Configuração de Feature Flags para o módulo de Trading Avançado e Expansão (Fase F • Sprints 26–29).
/// Controla o acesso ao Trading Shell e futuras integrações conforme o ADR_FOREX_SCOPE.md.
class TradingFeatureFlags {
  const TradingFeatureFlags({
    this.enableForexShell = const bool.fromEnvironment(
      'FEATURE_FOREX_SHELL',
      defaultValue: false,
    ),
    this.enableDexSwap = const bool.fromEnvironment(
      'FEATURE_DEX',
      defaultValue: false,
    ),
  });

  /// Habilita ou desabilita o Trading Shell profissional na rota `/trading` (Sprint 26/27).
  /// Por padrão `false` em produção até validação e liberação de produto.
  final bool enableForexShell;

  /// Habilita ou desabilita a interface de DEX Swap (Sprint 29).
  final bool enableDexSwap;

  TradingFeatureFlags copyWith({
    bool? enableForexShell,
    bool? enableDexSwap,
  }) {
    return TradingFeatureFlags(
      enableForexShell: enableForexShell ?? this.enableForexShell,
      enableDexSwap: enableDexSwap ?? this.enableDexSwap,
    );
  }
}

/// Provedor global das feature flags de negociação.
final tradingFeatureFlagsProvider = Provider<TradingFeatureFlags>((ref) {
  return const TradingFeatureFlags();
});
