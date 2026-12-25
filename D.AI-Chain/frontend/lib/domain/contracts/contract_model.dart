import 'package:equatable/equatable.dart';

/// Informações de depuração e estado de um AI Contract na L2 (C09 • Sprint 33).
class ContractDebugInfo extends Equatable {
  const ContractDebugInfo({
    required this.contractAddress,
    this.health = 'Healthy',
    this.lstmActivationsThisEpoch = 0,
    this.divergenceFlags = 0,
    this.stateHash = '',
  });

  final String contractAddress;
  final String health;
  final int lstmActivationsThisEpoch;
  final int divergenceFlags;
  final String stateHash;

  String get shortStateHash {
    if (stateHash.length <= 16) return stateHash;
    return '${stateHash.substring(0, 10)}...${stateHash.substring(stateHash.length - 8)}';
  }

  factory ContractDebugInfo.fromJson(Map<String, dynamic> json) {
    return ContractDebugInfo(
      contractAddress: (json['contractAddress'] ?? '').toString(),
      health: (json['health'] ?? 'Unknown').toString(),
      lstmActivationsThisEpoch: (json['lstmActivationsThisEpoch'] ?? 0) as int,
      divergenceFlags: (json['divergenceFlags'] ?? 0) as int,
      stateHash: (json['stateHash'] ?? '').toString(),
    );
  }

  @override
  List<Object?> get props => [
        contractAddress,
        health,
        lstmActivationsThisEpoch,
        divergenceFlags,
        stateHash,
      ];
}

/// Representação de um Contrato Inteligente / Neural registrado no laboratório.
class AiContractSummary extends Equatable {
  const AiContractSummary({
    required this.contractAddress,
    required this.contractName,
    required this.neuralModelUri,
    this.deployerAddress = '0x0000000000000000000000000000000000000000',
    this.status = 'deployed',
    this.debugInfo,
  });

  final String contractAddress;
  final String contractName;
  final String neuralModelUri;
  final String deployerAddress;
  final String status;
  final ContractDebugInfo? debugInfo;

  String get shortAddress {
    if (contractAddress.length <= 16) return contractAddress;
    return '${contractAddress.substring(0, 8)}...${contractAddress.substring(contractAddress.length - 6)}';
  }

  AiContractSummary copyWith({
    String? contractAddress,
    String? contractName,
    String? neuralModelUri,
    String? deployerAddress,
    String? status,
    ContractDebugInfo? debugInfo,
  }) {
    return AiContractSummary(
      contractAddress: contractAddress ?? this.contractAddress,
      contractName: contractName ?? this.contractName,
      neuralModelUri: neuralModelUri ?? this.neuralModelUri,
      deployerAddress: deployerAddress ?? this.deployerAddress,
      status: status ?? this.status,
      debugInfo: debugInfo ?? this.debugInfo,
    );
  }

  @override
  List<Object?> get props => [
        contractAddress,
        contractName,
        neuralModelUri,
        deployerAddress,
        status,
        debugInfo,
      ];
}
