import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:daichain_web/data/network/chain_api.dart';
import 'package:daichain_web/domain/contracts/contract_model.dart';
import 'package:daichain_web/features/contracts/contracts_lab_page.dart';

class _FakeLabChainApi extends ChainApi {
  @override
  Future<ContractDebugInfo> getContractDebugInfo(String address) async {
    return const ContractDebugInfo(
      contractAddress: '0xAC4b98c321019028aa89104fae1098230000',
      health: 'Healthy',
      lstmActivationsThisEpoch: 15,
      divergenceFlags: 0,
      stateHash: '0x8a92fb99887766554433221100',
    );
  }

  @override
  Future<Map<String, dynamic>> executeContractSimulation({
    required String contractAddress,
    required String method,
    List<dynamic> payload = const [],
  }) async {
    return {
      'message': 'Execution finished via Deterministic L2 Engine',
      'transactionHash': '0x99998888777766665555',
    };
  }
}

void main() {
  group('ContractsLabPage Tests (C09 • Sprint 33)', () {
    testWidgets('renders Warning Lab banner and registered neural contracts list',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            chainApiProvider.overrideWithValue(_FakeLabChainApi()),
          ],
          child: const MaterialApp(
            home: ContractsLabPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Warning Lab banner
      expect(find.byKey(const Key('contracts_lab_warning_banner')), findsOneWidget);
      expect(find.text('Aviso de Ambiente Experimental'), findsOneWidget);
      expect(
        find.textContaining('Este módulo é de acesso experimental para validação de modelos de inferência'),
        findsOneWidget,
      );

      // Contratos de teste listados
      expect(find.text('NeuralNetCore_v1'), findsAtLeastNWidgets(1));
      expect(find.text('AutonomousRiskEvaluator_PoA'), findsAtLeastNWidgets(1));
      expect(find.text('ForexRateSanitizer_Stub'), findsAtLeastNWidgets(1));

      // Botões de ação
      expect(find.byKey(const Key('btn_debug_contract')), findsOneWidget);
      expect(find.byKey(const Key('btn_simulate_contract')), findsOneWidget);
    });

    testWidgets('switches selected contract on click', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            chainApiProvider.overrideWithValue(_FakeLabChainApi()),
          ],
          child: const MaterialApp(
            home: ContractsLabPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final riskContractTile = find.byKey(
        const Key('contract_item_AutonomousRiskEvaluator_PoA'),
      );
      expect(riskContractTile, findsOneWidget);

      await tester.tap(riskContractTile);
      await tester.pumpAndSettle();

      final nameWidget = find.byKey(const Key('selected_contract_name'));
      expect(nameWidget, findsOneWidget);
      expect(tester.widget<Text>(nameWidget).data, 'AutonomousRiskEvaluator_PoA');
    });

    testWidgets('fetches L2 debug telemetry and displays metrics', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            chainApiProvider.overrideWithValue(_FakeLabChainApi()),
          ],
          child: const MaterialApp(
            home: ContractsLabPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final debugBtn = find.byKey(const Key('btn_debug_contract'));
      expect(debugBtn, findsOneWidget);
      await tester.tap(debugBtn);
      await tester.pumpAndSettle();

      expect(find.textContaining('Telemetria do Motor L2 (Healthy)'), findsOneWidget);
      expect(find.textContaining('Ativações LSTM nesta Época: 15'), findsOneWidget);
      expect(find.textContaining('Divergence Flags: 0'), findsOneWidget);
    });

    testWidgets('executes contract simulation and displays result', (tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            chainApiProvider.overrideWithValue(_FakeLabChainApi()),
          ],
          child: const MaterialApp(
            home: ContractsLabPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final simulateBtn = find.byKey(const Key('btn_simulate_contract'));
      expect(simulateBtn, findsOneWidget);
      await tester.tap(simulateBtn);
      await tester.pumpAndSettle();

      expect(find.text('Resultado da Simulação'), findsOneWidget);
      expect(
        find.textContaining('Execution finished via Deterministic L2 Engine'),
        findsOneWidget,
      );
    });
  });
}
