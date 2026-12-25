import 'package:equatable/equatable.dart';

/// Nó da topologia / grafo de conhecimento P2P (Sprint 18 • D03).
class NetworkNode extends Equatable {
  const NetworkNode({
    required this.id,
    required this.type,
    this.label,
    this.capacity = 0,
    this.tasks = 0,
  });

  final String id;
  final String type; // 'AiNode', 'Skill', 'Orchestrator'
  final String? label;
  final int capacity;
  final int tasks;

  String get displayLabel => label ?? (id.length > 20 ? '${id.substring(0, 8)}...${id.substring(id.length - 6)}' : id);
  bool get isAiNode => type.toLowerCase() == 'ainode';
  bool get isSkill => type.toLowerCase() == 'skill';
  bool get isOrchestrator => type.toLowerCase() == 'orchestrator';

  factory NetworkNode.fromJson(Map<String, dynamic> json) {
    int parseInt(dynamic val) {
      if (val is int) return val;
      if (val is num) return val.toInt();
      if (val is String) return int.tryParse(val) ?? 0;
      return 0;
    }

    return NetworkNode(
      id: json['id']?.toString() ?? '',
      type: json['type']?.toString() ?? 'AiNode',
      label: json['label']?.toString() ?? json['name']?.toString(),
      capacity: parseInt(json['capacity']),
      tasks: parseInt(json['tasks']),
    );
  }

  Map<String, dynamic> toJson() => {
        'id': id,
        'type': type,
        if (label != null) 'label': label,
        if (capacity > 0) 'capacity': capacity,
        if (tasks > 0) 'tasks': tasks,
      };

  @override
  List<Object?> get props => [id, type, label, capacity, tasks];
}

/// Aresta / conexão entre nós na topologia P2P (Sprint 18 • D03).
class NetworkLink extends Equatable {
  const NetworkLink({
    required this.source,
    required this.target,
    this.weight = 1.0,
    this.type = 'SPECIALIZES_IN',
  });

  final String source;
  final String target;
  final double weight;
  final String type;

  String get truncatedSource =>
      source.length > 16 ? '${source.substring(0, 6)}...${source.substring(source.length - 4)}' : source;

  factory NetworkLink.fromJson(Map<String, dynamic> json) {
    double parseDouble(dynamic val) {
      if (val is double) return val;
      if (val is num) return val.toDouble();
      if (val is String) return double.tryParse(val) ?? 1.0;
      return 1.0;
    }

    return NetworkLink(
      source: json['source']?.toString() ?? '',
      target: json['target']?.toString() ?? '',
      weight: parseDouble(json['weight']),
      type: json['type']?.toString() ?? 'SPECIALIZES_IN',
    );
  }

  Map<String, dynamic> toJson() => {
        'source': source,
        'target': target,
        'weight': weight,
        'type': type,
      };

  @override
  List<Object?> get props => [source, target, weight, type];
}

/// Dados consolidados do grafo da rede P2P (Sprint 18 • D03).
class NetworkGraphData extends Equatable {
  const NetworkGraphData({
    required this.nodes,
    required this.links,
    this.isLabFallback = false,
  });

  final List<NetworkNode> nodes;
  final List<NetworkLink> links;
  final bool isLabFallback;

  bool get isEmpty => nodes.isEmpty && links.isEmpty;
  int get totalNodes => nodes.length;
  int get aiNodesCount => nodes.where((n) => n.isAiNode).length;
  int get skillsCount => nodes.where((n) => n.isSkill).length;
  int get totalLinks => links.length;

  factory NetworkGraphData.fromJson(Map<String, dynamic> json, {bool isLabFallback = false}) {
    final rawNodes = json['nodes'];
    final rawLinks = json['links'];

    final nodesList = (rawNodes is List)
        ? rawNodes
            .whereType<Map>()
            .map((e) => NetworkNode.fromJson(Map<String, dynamic>.from(e)))
            .toList()
        : <NetworkNode>[];

    final linksList = (rawLinks is List)
        ? rawLinks
            .whereType<Map>()
            .map((e) => NetworkLink.fromJson(Map<String, dynamic>.from(e)))
            .toList()
        : <NetworkLink>[];

    return NetworkGraphData(
      nodes: nodesList,
      links: linksList,
      isLabFallback: isLabFallback,
    );
  }

  /// Dados de contingência com topologia de laboratório DAI Chain.
  factory NetworkGraphData.labFallback() {
    return const NetworkGraphData(
      nodes: [
        NetworkNode(id: 'orchestrator-root', type: 'Orchestrator', label: 'Orquestrador Raiz (Akka)', capacity: 1000, tasks: 48),
        NetworkNode(id: '0x71C634C2447934366130ef50c1E21980327f3B29', type: 'AiNode', label: 'Validador Alpha', capacity: 256, tasks: 12),
        NetworkNode(id: '0x4A6b9C1d8E8f1234567890abcdef1234567890ab', type: 'AiNode', label: 'Worker GPU Beta', capacity: 512, tasks: 34),
        NetworkNode(id: '0x9999999999999999999999999999999999999999', type: 'AiNode', label: 'Nó Especializado Gamma', capacity: 128, tasks: 8),
        NetworkNode(id: 'NLP-Transformers', type: 'Skill', label: 'Processamento NLP'),
        NetworkNode(id: 'zk-SNARK-Proof', type: 'Skill', label: 'Provas Criptográficas ZK'),
        NetworkNode(id: 'Consensus-Validation', type: 'Skill', label: 'Consenso Akka.NET'),
      ],
      links: [
        NetworkLink(source: '0x71C634C2447934366130ef50c1E21980327f3B29', target: 'Consensus-Validation', weight: 0.98),
        NetworkLink(source: '0x4A6b9C1d8E8f1234567890abcdef1234567890ab', target: 'NLP-Transformers', weight: 0.95),
        NetworkLink(source: '0x9999999999999999999999999999999999999999', target: 'zk-SNARK-Proof', weight: 0.99),
        NetworkLink(source: 'orchestrator-root', target: '0x71C634C2447934366130ef50c1E21980327f3B29', weight: 1.0, type: 'COORDINATES'),
      ],
      isLabFallback: true,
    );
  }

  Map<String, dynamic> toJson() => {
        'nodes': nodes.map((n) => n.toJson()).toList(),
        'links': links.map((l) => l.toJson()).toList(),
      };

  @override
  List<Object?> get props => [nodes, links, isLabFallback];
}
