import 'package:equatable/equatable.dart';

/// Status do nó local na rede Gossip/P2P (Sprint 18 • D02).
/// Mapeia o retorno de `GET /api/node/status`.
class NodeStatus extends Equatable {
  const NodeStatus({
    required this.id,
    required this.address,
    required this.peerCount,
    required this.knownPeers,
    this.isLabFallback = false,
  });

  final String id;
  final String address;
  final int peerCount;
  final List<String> knownPeers;
  final bool isLabFallback;

  String get truncatedId => id.length > 16 ? '${id.substring(0, 8)}...${id.substring(id.length - 4)}' : id;

  factory NodeStatus.fromJson(Map<String, dynamic> json, {bool isLabFallback = false}) {
    final rawPeers = json['knownPeers'] ?? json['KnownPeers'];
    final peersList = (rawPeers is List)
        ? rawPeers.map((e) => e.toString()).toList()
        : <String>[];

    final pCount = json['peerCount'] ?? json['PeerCount'];
    final peerCount = (pCount is num)
        ? pCount.toInt()
        : (int.tryParse(pCount?.toString() ?? '') ?? peersList.length);

    return NodeStatus(
      id: json['id']?.toString() ?? json['Id']?.toString() ?? 'node-local',
      address: json['address']?.toString() ?? json['Address']?.toString() ?? '127.0.0.1:8472',
      peerCount: peerCount,
      knownPeers: peersList,
      isLabFallback: isLabFallback,
    );
  }

  factory NodeStatus.labFallback() {
    return const NodeStatus(
      id: 'node-0xAE7-galileu-local',
      address: '127.0.0.1:8472',
      peerCount: 3,
      knownPeers: [
        '192.168.1.101:8472',
        '10.0.0.45:8472',
        'node-peer-remote.daichain.io:8472',
      ],
      isLabFallback: true,
    );
  }

  @override
  List<Object?> get props => [id, address, peerCount, knownPeers, isLabFallback];
}
