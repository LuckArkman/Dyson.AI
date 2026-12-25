import 'package:equatable/equatable.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/errors/app_exception.dart';
import '../../core/logging/app_logger.dart';
import '../../domain/contracts/contract_model.dart';
import '../network/chain_api.dart';

/// Estado do Smart & AI Contracts Lab (C09 • Sprint 33).
class ContractsLabState extends Equatable {
  const ContractsLabState({
    this.isLoading = false,
    this.contracts = const [],
    this.selectedContract,
    this.isDebugging = false,
    this.simulationResult,
    this.errorMessage,
    this.isApiDown = false,
  });

  final bool isLoading;
  final List<AiContractSummary> contracts;
  final AiContractSummary? selectedContract;
  final bool isDebugging;
  final Map<String, dynamic>? simulationResult;
  final String? errorMessage;
  final bool isApiDown;

  ContractsLabState copyWith({
    bool? isLoading,
    List<AiContractSummary>? contracts,
    AiContractSummary? selectedContract,
    bool? isDebugging,
    Map<String, dynamic>? simulationResult,
    String? errorMessage,
    bool? isApiDown,
  }) {
    return ContractsLabState(
      isLoading: isLoading ?? this.isLoading,
      contracts: contracts ?? this.contracts,
      selectedContract: selectedContract ?? this.selectedContract,
      isDebugging: isDebugging ?? this.isDebugging,
      simulationResult: simulationResult ?? this.simulationResult,
      errorMessage: errorMessage,
      isApiDown: isApiDown ?? this.isApiDown,
    );
  }

  @override
  List<Object?> get props => [
        isLoading,
        contracts,
        selectedContract,
        isDebugging,
        simulationResult,
        errorMessage,
        isApiDown,
      ];
}

/// Contratos de demonstração canônicos cadastrados na rede para exploração e laboratório.
final List<AiContractSummary> defaultLabContracts = [
  const AiContractSummary(
    contractAddress: '0xAC4b98c321019028aa89104fae1098230000',
    contractName: 'NeuralNetCore_v1',
    neuralModelUri: 'ipfs://QmZtmD2qtQgXU6BumA1A9A4XkQ7wN5nS5X47',
    deployerAddress: '0x71C634C2447934366130ef50c1E21980327f3B29',
    status: 'active',
  ),
  const AiContractSummary(
    contractAddress: '0xAC9812bc8910298a00293847fae998120000',
    contractName: 'AutonomousRiskEvaluator_PoA',
    neuralModelUri: 'ipfs://QmYwAPJzv5CZsnA625s3Xf2nemtYgPpHdWEz79ojWnPbdG',
    deployerAddress: '0x0000000000000000000000000000000000000001',
    status: 'active',
  ),
  const AiContractSummary(
    contractAddress: '0xACf902318491823901928471abcdef010000',
    contractName: 'ForexRateSanitizer_Stub',
    neuralModelUri: 'ipfs://QmbFMke1KXqnYyBBWxB74N4c5SBnJMVAiMNRC56ko29g',
    deployerAddress: '0x0000000000000000000000000000000000000002',
    status: 'experimental',
  ),
];

class ContractsLabNotifier extends StateNotifier<ContractsLabState> {
  ContractsLabNotifier({
    required this.api,
    AppLogger? logger,
  })  : _logger = logger ?? AppLogger(name: 'ContractsLabNotifier'),
        super(ContractsLabState(
          contracts: defaultLabContracts,
          selectedContract: defaultLabContracts.first,
        ));

  final ChainApi api;
  final AppLogger _logger;

  void selectContract(AiContractSummary contract) {
    state = state.copyWith(selectedContract: contract);
  }

  /// Consulta telemetria de depuração do contrato na rede (:5097).
  Future<void> fetchDebugInfo(String contractAddress) async {
    state = state.copyWith(isDebugging: true, errorMessage: null);

    try {
      final debugInfo = await api.getContractDebugInfo(contractAddress);
      final updatedList = state.contracts.map((c) {
        if (c.contractAddress == contractAddress) {
          return c.copyWith(debugInfo: debugInfo);
        }
        return c;
      }).toList();

      final updatedSelected = state.selectedContract?.contractAddress == contractAddress
          ? state.selectedContract?.copyWith(debugInfo: debugInfo)
          : state.selectedContract;

      state = state.copyWith(
        isDebugging: false,
        contracts: updatedList,
        selectedContract: updatedSelected,
        isApiDown: false,
      );
    } on NetworkException catch (e) {
      _logger.warning('Nó indisponível ao obter debug do contrato: ${e.message}');
      state = state.copyWith(
        isDebugging: false,
        isApiDown: true,
        errorMessage: 'Nó da rede DAI Chain offline para telemetria em tempo real.',
      );
    } catch (e) {
      state = state.copyWith(
        isDebugging: false,
        errorMessage: 'Não foi possível depurar o contrato: $e',
      );
    }
  }

  /// Executa simulação determinística de inferência no motor L2.
  Future<void> simulateInference({
    required String contractAddress,
    required String method,
    List<dynamic> payload = const [0.15, 0.45, 0.92],
  }) async {
    state = state.copyWith(isLoading: true, errorMessage: null);

    try {
      final result = await api.executeContractSimulation(
        contractAddress: contractAddress,
        method: method,
        payload: payload,
      );
      state = state.copyWith(isLoading: false, simulationResult: result, isApiDown: false);
    } on NetworkException {
      state = state.copyWith(
        isLoading: false,
        isApiDown: true,
        errorMessage: 'Nó da rede offline para simulação L2.',
      );
    } catch (e) {
      state = state.copyWith(isLoading: false, errorMessage: 'Erro na simulação: $e');
    }
  }
}

/// Provedor global para o estado do Contracts Lab.
final contractsLabProvider =
    StateNotifierProvider<ContractsLabNotifier, ContractsLabState>((ref) {
  final api = ref.watch(chainApiProvider);
  return ContractsLabNotifier(api: api);
});
