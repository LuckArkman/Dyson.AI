import 'package:daichain_web/app/daichain_web_app.dart';
import 'package:daichain_web/core/network/chain_id_guard.dart';
import 'package:daichain_web/data/repositories/auth_repository.dart';
import 'package:daichain_web/domain/auth/auth_state.dart';
import 'package:daichain_web/ui/components/network_mismatch_banner.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeAuthNotifier extends StateNotifier<AuthState>
    implements AuthNotifier {
  _FakeAuthNotifier()
      : super(const AuthState(
          status: AuthStatus.authenticated,
          token: 'mock_token',
          user: {'PersonalName': 'Test User', 'Email': 'test@daichain.io'},
        ));

  @override
  void clearError() {}

  @override
  Future<bool> fetchProfile() async => true;

  @override
  Future<bool> login(String email, String password) async => true;

  @override
  void logout() {}

  @override
  Future<bool> register({
    required String name,
    required String email,
    required String password,
    String? walletAddress,
  }) async =>
      true;

  @override
  Future<bool> updateProfile({
    required String personalName,
    String? userName,
    String? nickname,
  }) async =>
      true;
}

void main() {
  testWidgets('NetworkMismatchBanner exibe IDs esperado e detectado',
      (tester) async {
    var retryCalled = false;
    var dismissCalled = false;

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: NetworkMismatchBanner(
            expectedChainId: '0xAE7',
            detectedChainId: '0x270F',
            onRetry: () => retryCalled = true,
            onDismiss: () => dismissCalled = true,
          ),
        ),
      ),
    );

    expect(
        find.textContaining('Rede incorreta: detectado 0x270F'), findsOneWidget);
    expect(find.textContaining('esperado 0xAE7'), findsOneWidget);

    await tester.tap(find.text('Reverificar'));
    expect(retryCalled, isTrue);

    await tester.tap(find.byIcon(Icons.close));
    expect(dismissCalled, isTrue);
  });

  testWidgets('AppShell renderiza NetworkMismatchBanner quando há mismatch',
      (tester) async {
    final container = ProviderContainer(
      overrides: [
        chainGuardStateProvider.overrideWith((ref) {
          final notifier = ChainGuardNotifier(ChainIdGuard());
          notifier.setManualState(
            const ChainGuardState(
              status: ChainNetworkStatus.mismatch,
              expectedChainId: '0xAE7',
              detectedChainId: '0x270F',
              errorMessage: 'Rede incompatível',
            ),
          );
          return notifier;
        }),
        authStateProvider.overrideWith((ref) => _FakeAuthNotifier()),
      ],
    );

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const DaiChainWebApp(),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.byType(NetworkMismatchBanner), findsOneWidget);
    expect(
        find.textContaining('Rede incorreta: detectado 0x270F'), findsOneWidget);
  });
}
