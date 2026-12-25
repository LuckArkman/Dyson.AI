import 'package:daichain_web/domain/network/network_graph.dart';
import 'package:daichain_web/domain/network/network_health.dart';
import 'package:daichain_web/domain/network/node_status.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Network Domain Models Tests (Sprint 18 • D02/D03)', () {
    test('NetworkHealth.fromJson desserializa resposta completa de /api/node/health', () {
      final json = {
        'totalNodes': 64,
        'onlineNodes': 62,
        'offlineNodes': 2,
        'uptime': 99.97,
        'latency': 35,
        'churnRate': 0.85,
        'packetDelivery': 99.98,
        'globalThroughput': '2.1 PB/s',
        'knowledgeAreasTotal': 36,
        'specializedAreas': 30,
        'ourSpecializedNodes': 54,
      };

      final health = NetworkHealth.fromJson(json);

      expect(health.totalNodes, 64);
      expect(health.onlineNodes, 62);
      expect(health.offlineNodes, 2);
      expect(health.uptime, 99.97);
      expect(health.latencyMs, 35);
      expect(health.churnRate, 0.85);
      expect(health.packetDeliveryPercent, 99.98);
      expect(health.globalThroughput, '2.1 PB/s');
      expect(health.knowledgeAreasTotal, 36);
      expect(health.specializedAreas, 30);
      expect(health.ourSpecializedNodes, 54);
      expect(health.isHealthy, isTrue);
      expect(health.statusLabel, 'Saudável');
      expect(health.isLabFallback, isFalse);
    });

    test('NetworkHealth.labFallback fornece métricas realistas para contingência', () {
      final fallback = NetworkHealth.labFallback();

      expect(fallback.totalNodes, greaterThan(0));
      expect(fallback.onlineNodes, greaterThan(0));
      expect(fallback.isHealthy, isTrue);
      expect(fallback.isLabFallback, isTrue);
      expect(fallback.statusLabel, contains('Lab'));
    });

    test('NetworkGraphData.fromJson desserializa nós e links do grafo Neo4j', () {
      final json = {
        'nodes': [
          {'id': '0x71C634C2447934366130ef50c1E21980327f3B29', 'type': 'AiNode', 'capacity': 512, 'tasks': 10},
          {'id': '0x4A6b9C1d8E8f1234567890abcdef1234567890ab', 'type': 'AiNode', 'capacity': 256, 'tasks': 4},
          {'id': 'Quantum-Encryption', 'type': 'Skill'},
          {'id': 'Risk-Scoring', 'type': 'Skill'},
        ],
        'links': [
          {
            'source': '0x71C634C2447934366130ef50c1E21980327f3B29',
            'target': 'Quantum-Encryption',
            'weight': 0.94,
          },
          {
            'source': '0x4A6b9C1d8E8f1234567890abcdef1234567890ab',
            'target': 'Risk-Scoring',
            'weight': 0.88,
          },
        ],
      };

      final graph = NetworkGraphData.fromJson(json);

      expect(graph.totalNodes, 4);
      expect(graph.aiNodesCount, 2);
      expect(graph.skillsCount, 2);
      expect(graph.totalLinks, 2);
      expect(graph.isLabFallback, isFalse);

      final firstNode = graph.nodes.first;
      expect(firstNode.isAiNode, isTrue);
      expect(firstNode.isSkill, isFalse);
      expect(firstNode.capacity, 512);

      final firstLink = graph.links.first;
      expect(firstLink.target, 'Quantum-Encryption');
      expect(firstLink.weight, 0.94);
    });

    test('NetworkGraphData.labFallback fornece topologia completa com nós e arestas', () {
      final graph = NetworkGraphData.labFallback();

      expect(graph.nodes.length, greaterThanOrEqualTo(5));
      expect(graph.links.length, greaterThanOrEqualTo(3));
      expect(graph.aiNodesCount, greaterThan(0));
      expect(graph.skillsCount, greaterThan(0));
      expect(graph.isLabFallback, isTrue);
    });

    test('NodeStatus.fromJson desserializa status da rede Gossip', () {
      final json = {
        'id': 'node-daichain-99',
        'address': '10.0.0.2:8472',
        'peerCount': 2,
        'knownPeers': ['10.0.0.3:8472', '10.0.0.4:8472'],
      };

      final status = NodeStatus.fromJson(json);

      expect(status.id, 'node-daichain-99');
      expect(status.address, '10.0.0.2:8472');
      expect(status.peerCount, 2);
      expect(status.knownPeers.length, 2);
    });
  });
}
