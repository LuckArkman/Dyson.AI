import 'package:equatable/equatable.dart';

/// Métricas de saúde e qualidade da rede P2P (Sprint 18 • D02).
/// Mapeia o retorno de `GET /api/node/health`.
class NetworkHealth extends Equatable {
  const NetworkHealth({
    required this.totalNodes,
    required this.onlineNodes,
    required this.offlineNodes,
    required this.uptime,
    required this.latencyMs,
    required this.churnRate,
    required this.packetDeliveryPercent,
    required this.globalThroughput,
    required this.knowledgeAreasTotal,
    required this.specializedAreas,
    required this.ourSpecializedNodes,
    this.statusLabel = 'Saudável',
    this.isLabFallback = false,
  });

  final int totalNodes;
  final int onlineNodes;
  final int offlineNodes;
  final double uptime;
  final int latencyMs;
  final double churnRate;
  final double packetDeliveryPercent;
  final String globalThroughput;
  final int knowledgeAreasTotal;
  final int specializedAreas;
  final int ourSpecializedNodes;
  final String statusLabel;
  final bool isLabFallback;

  bool get isHealthy => onlineNodes > 0 && packetDeliveryPercent >= 95.0;

  factory NetworkHealth.fromJson(Map<String, dynamic> json, {bool isLabFallback = false}) {
    int parseInt(dynamic val, int fallback) {
      if (val is int) return val;
      if (val is num) return val.toInt();
      if (val is String) return int.tryParse(val) ?? fallback;
      return fallback;
    }

    double parseDouble(dynamic val, double fallback) {
      if (val is double) return val;
      if (val is num) return val.toDouble();
      if (val is String) return double.tryParse(val) ?? fallback;
      return fallback;
    }

    final total = parseInt(json['totalNodes'], 0);
    final online = parseInt(json['onlineNodes'], total);
    final offline = parseInt(json['offlineNodes'], 0);

    return NetworkHealth(
      totalNodes: total,
      onlineNodes: online,
      offlineNodes: offline,
      uptime: parseDouble(json['uptime'], 99.98),
      latencyMs: parseInt(json['latency'], 42),
      churnRate: parseDouble(json['churnRate'], 1.2),
      packetDeliveryPercent: parseDouble(json['packetDelivery'], 99.99),
      globalThroughput: json['globalThroughput']?.toString() ?? '1.4 PB/s',
      knowledgeAreasTotal: parseInt(json['knowledgeAreasTotal'], 0),
      specializedAreas: parseInt(json['specializedAreas'], 0),
      ourSpecializedNodes: parseInt(json['ourSpecializedNodes'], 0),
      statusLabel: (online > 0 && parseDouble(json['packetDelivery'], 99.9) >= 95.0)
          ? 'Saudável'
          : 'Atenção / Degradado',
      isLabFallback: isLabFallback,
    );
  }

  /// Dados de contingência simulados para ambiente de laboratório/testes.
  factory NetworkHealth.labFallback() {
    return const NetworkHealth(
      totalNodes: 128,
      onlineNodes: 124,
      offlineNodes: 4,
      uptime: 99.98,
      latencyMs: 38,
      churnRate: 1.15,
      packetDeliveryPercent: 99.95,
      globalThroughput: '1.4 PB/s',
      knowledgeAreasTotal: 48,
      specializedAreas: 42,
      ourSpecializedNodes: 86,
      statusLabel: 'Saudável (Lab)',
      isLabFallback: true,
    );
  }

  @override
  List<Object?> get props => [
        totalNodes,
        onlineNodes,
        offlineNodes,
        uptime,
        latencyMs,
        churnRate,
        packetDeliveryPercent,
        globalThroughput,
        knowledgeAreasTotal,
        specializedAreas,
        ourSpecializedNodes,
        statusLabel,
        isLabFallback,
      ];
}
