import 'package:flutter_riverpod/flutter_riverpod.dart';

/// Gerenciador de persistência do estado de conclusão do tour de onboarding (A07).
/// Mantém o estado da flag [onboardingComplete] em memória volátil durante a execução da aba,
/// com suporte à redefinição manual ("Reiniciar Tour") a qualquer momento.
class OnboardingStore {
  OnboardingStore({bool initialCompleted = false})
      : _isCompleted = initialCompleted;

  bool _isCompleted;

  /// Retorna se o usuário já concluiu ou dispensou o tour de onboarding.
  bool get isCompleted => _isCompleted;

  /// Marca o tour como concluído/dispensado.
  void complete() {
    _isCompleted = true;
  }

  /// Reinicia o tour de onboarding permitindo que o usuário o reveja.
  void reset() {
    _isCompleted = false;
  }
}

/// Notifier Riverpod para controle reativo do tour guiado.
class OnboardingNotifier extends StateNotifier<bool> {
  OnboardingNotifier(this._store) : super(_store.isCompleted);

  final OnboardingStore _store;

  /// Conclui o tour e persiste a flag.
  void completeTour() {
    _store.complete();
    state = true;
  }

  /// Reinicia o tour e notifica a UI para exibi-lo novamente.
  void restartTour() {
    _store.reset();
    state = false;
  }
}

final onboardingStoreProvider = Provider<OnboardingStore>((ref) {
  return OnboardingStore();
});

final onboardingStateProvider =
    StateNotifierProvider<OnboardingNotifier, bool>((ref) {
  final store = ref.watch(onboardingStoreProvider);
  return OnboardingNotifier(store);
});
